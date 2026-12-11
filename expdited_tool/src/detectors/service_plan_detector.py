"""Job-Aid Service Type x Member Plan Expedited Detector (Zero-AI)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any
import yaml

from src.models import OCRLine, PageFinding
from src.phi_masker import mask_phi


DEFAULT_MATRIX_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "service_matrix.yaml"


@dataclass
class ServiceRule:
    id: str
    name: str
    keywords: list[str]
    plans: dict[str, bool]
    require_any_context: list[str]
    exclude_if_line_contains: list[str]
    exclude_if_doc_contains: list[str]


@dataclass
class ServiceMatrixConfig:
    plans: list[str]
    plan_aliases: dict[str, list[str]]
    services: list[ServiceRule]


def load_service_matrix(path: Path | str | None = None) -> ServiceMatrixConfig:
    matrix_path = Path(path) if path else DEFAULT_MATRIX_PATH
    with matrix_path.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}

    services: list[ServiceRule] = []
    for item in raw.get("services", []):
        services.append(
            ServiceRule(
                id=str(item["id"]),
                name=str(item["name"]),
                keywords=[str(k).strip().lower() for k in item.get("keywords", []) if str(k).strip()],
                plans={str(k): bool(v) for k, v in (item.get("plans") or {}).items()},
                require_any_context=[str(x).strip().lower() for x in item.get("require_any_context", [])],
                exclude_if_line_contains=[str(x).strip().lower() for x in item.get("exclude_if_line_contains", [])],
                exclude_if_doc_contains=[str(x).strip().lower() for x in item.get("exclude_if_doc_contains", [])],
            )
        )

    return ServiceMatrixConfig(
        plans=[str(p) for p in raw.get("plans", [])],
        plan_aliases={
            str(plan): [str(a).strip().lower() for a in aliases]
            for plan, aliases in (raw.get("plan_aliases") or {}).items()
        },
        services=services,
    )


def _contains_phrase(text: str, phrase: str) -> bool:
    pattern = rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])"
    return re.search(pattern, text) is not None


def detect_plan_from_text(
    all_pages_lines: list[tuple[int, list[OCRLine]]],
    matrix: ServiceMatrixConfig,
) -> str | None:
    """Detect Member Plan/LOB if a single unambiguous plan name appears in the document."""
    full_text = " ".join(
        line.masked_text.lower() for _, lines in all_pages_lines for line in lines
    )
    matched_plans: list[str] = []
    for plan, aliases in matrix.plan_aliases.items():
        if any(_contains_phrase(full_text, alias) for alias in aliases):
            matched_plans.append(plan)

    if len(matched_plans) == 1:
        return matched_plans[0]
    return None


def detect_service_matrix_findings(
    all_pages_lines: list[tuple[int, list[OCRLine]]],
    selected_plan: str | None = None,
    matrix: ServiceMatrixConfig | None = None,
) -> tuple[list[PageFinding], str | None]:
    """Evaluate Service Type x Plan Job Aid rules across all pages.

    Returns:
        findings: PageFinding items pinned to the exact line where a qualifying service appears.
        resolved_plan: User-selected plan or unambiguously auto-detected plan (None if unknown).
    """
    active_matrix = matrix or load_service_matrix()
    resolved_plan = (
        selected_plan
        if selected_plan and selected_plan in active_matrix.plans
        else detect_plan_from_text(all_pages_lines, active_matrix)
    )

    doc_text_lower = " ".join(
        line.masked_text.lower() for _, lines in all_pages_lines for line in lines
    )

    findings: list[PageFinding] = []
    for page_num, lines in all_pages_lines:
        for line in lines:
            norm = re.sub(r"\s+", " ", line.masked_text.lower()).strip()
            if not norm:
                continue

            for svc in active_matrix.services:
                matched_kw = next((kw for kw in svc.keywords if _contains_phrase(norm, kw)), None)
                if not matched_kw:
                    continue

                if svc.exclude_if_line_contains and any(
                    _contains_phrase(norm, ex) for ex in svc.exclude_if_line_contains
                ):
                    continue

                if svc.exclude_if_doc_contains and any(
                    _contains_phrase(doc_text_lower, ex) for ex in svc.exclude_if_doc_contains
                ):
                    continue

                if svc.require_any_context and not (
                    any(_contains_phrase(norm, ctx) for ctx in svc.require_any_context)
                    or any(_contains_phrase(doc_text_lower, ctx) for ctx in svc.require_any_context)
                ):
                    continue

                yes_plans = [p for p, ok in svc.plans.items() if ok]
                # Case 1: Service is NO for every plan -> never auto-expedite from service matrix
                if not yes_plans:
                    continue

                # Case 2: Plan is known -> exact lookup
                if resolved_plan:
                    if svc.plans.get(resolved_plan, False):
                        findings.append(
                            PageFinding(
                                page_num=page_num,
                                category="EXPEDITED",
                                detector="service_matrix",
                                label=f"EXPEDITED (SERVICE: {svc.id.upper()} | {resolved_plan})",
                                masked_snippet=mask_phi(line.masked_text),
                                bbox=line.bbox,
                                confidence=0.98,
                            )
                        )
                    break  # matched rule on this line

                # Case 3: Plan unknown, but Service is YES across ALL 7 plans
                if len(yes_plans) == len(active_matrix.plans):
                    findings.append(
                        PageFinding(
                            page_num=page_num,
                            category="EXPEDITED",
                            detector="service_matrix",
                            label=f"EXPEDITED (SERVICE: {svc.name[:34]})",
                            masked_snippet=mask_phi(line.masked_text),
                            bbox=line.bbox,
                            confidence=0.95,
                        )
                    )
                    break

                # Case 4: Plan unknown and plan-dependent service -> NEEDS REVIEW (Zero-Miss!)
                findings.append(
                    PageFinding(
                        page_num=page_num,
                        category="NEEDS_REVIEW",
                        detector="service_matrix",
                        label=f"NEEDS REVIEW (VERIFY PLAN: {svc.id.upper()})",
                        masked_snippet=f"Service '{svc.name}' is expedited for: {', '.join(yes_plans)} | Line: {mask_phi(line.masked_text)}",
                        bbox=line.bbox,
                        confidence=0.82,
                    )
                )
                break

    return findings, resolved_plan
