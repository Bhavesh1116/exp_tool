"""Configuration and dictionary loader for the Expedited Appeal Triage tool."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import yaml


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "dictionary.yaml"


@dataclass
class CheckboxConfig:
    min_box_px: int = 16
    max_box_px: int = 65
    max_aspect_deviation: float = 0.35
    checked_fill_ratio_min: float = 0.20
    unchecked_fill_ratio_max: float = 0.09
    max_horizontal_distance_px: int = 600
    max_vertical_distance_px: int = 45


@dataclass
class HandwritingConfig:
    low_conf_threshold: int = 48
    min_low_conf_cluster_words: int = 3
    residual_ink_min_area: int = 90
    residual_ink_max_area: int = 18000
    min_handwriting_cluster_blobs: int = 5


@dataclass
class TriageConfig:
    dpi: int = 300
    fuzzy_threshold: int = 86
    life_risk_triggers_expedited: bool = True
    min_appeal_words: int = 20
    min_appeal_markers: int = 1
    tesseract_cmd: str = ""
    checkbox: CheckboxConfig = field(default_factory=CheckboxConfig)
    handwriting: HandwritingConfig = field(default_factory=HandwritingConfig)

    expedited_short_words: list[str] = field(default_factory=list)
    expedited_phrases: list[str] = field(default_factory=list)
    ny_court_short_words: list[str] = field(default_factory=list)
    ny_court_phrases: list[str] = field(default_factory=list)
    life_risk_short_words: list[str] = field(default_factory=list)
    life_risk_phrases: list[str] = field(default_factory=list)
    negation_phrases: list[str] = field(default_factory=list)
    form_instruction_phrases: list[str] = field(default_factory=list)
    appeal_content_markers: list[str] = field(default_factory=list)
    checkbox_expedited_labels: list[str] = field(default_factory=list)
    checkbox_standard_labels: list[str] = field(default_factory=list)


def _normalize_list(items: list[Any] | None) -> list[str]:
    if not items:
        return []
    return [str(x).strip().lower() for x in items if str(x).strip()]


def load_config(path: Path | str | None = None) -> TriageConfig:
    """Load YAML dictionary and operational thresholds into a typed TriageConfig."""
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with config_path.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}

    settings = raw.get("settings", {})
    cb_raw = settings.get("checkbox", {})
    hw_raw = settings.get("handwriting", {})

    cb_cfg = CheckboxConfig(
        min_box_px=int(cb_raw.get("min_box_px", 16)),
        max_box_px=int(cb_raw.get("max_box_px", 65)),
        max_aspect_deviation=float(cb_raw.get("max_aspect_deviation", 0.35)),
        checked_fill_ratio_min=float(cb_raw.get("checked_fill_ratio_min", 0.20)),
        unchecked_fill_ratio_max=float(cb_raw.get("unchecked_fill_ratio_max", 0.09)),
        max_horizontal_distance_px=int(cb_raw.get("max_horizontal_distance_px", 600)),
        max_vertical_distance_px=int(cb_raw.get("max_vertical_distance_px", 45)),
    )

    hw_cfg = HandwritingConfig(
        low_conf_threshold=int(hw_raw.get("low_conf_threshold", 48)),
        min_low_conf_cluster_words=int(hw_raw.get("min_low_conf_cluster_words", 3)),
        residual_ink_min_area=int(hw_raw.get("residual_ink_min_area", 90)),
        residual_ink_max_area=int(hw_raw.get("residual_ink_max_area", 18000)),
        min_handwriting_cluster_blobs=int(hw_raw.get("min_handwriting_cluster_blobs", 5)),
    )

    exp_raw = raw.get("expedited_direct", {})
    ny_court_raw = raw.get("ny_or_federal_court", {})
    life_raw = raw.get("life_threat_risk", {})

    return TriageConfig(
        dpi=int(settings.get("dpi", 300)),
        fuzzy_threshold=int(settings.get("fuzzy_threshold", 86)),
        life_risk_triggers_expedited=bool(settings.get("life_risk_triggers_expedited", True)),
        min_appeal_words=int(settings.get("min_appeal_words", 20)),
        min_appeal_markers=int(settings.get("min_appeal_markers", 1)),
        tesseract_cmd=str(settings.get("tesseract_cmd", "")).strip(),
        checkbox=cb_cfg,
        handwriting=hw_cfg,
        expedited_short_words=_normalize_list(exp_raw.get("exact_short_words")),
        expedited_phrases=_normalize_list(exp_raw.get("phrases")),
        ny_court_short_words=_normalize_list(ny_court_raw.get("exact_short_words")),
        ny_court_phrases=_normalize_list(ny_court_raw.get("phrases")),
        life_risk_short_words=_normalize_list(life_raw.get("exact_short_words")),
        life_risk_phrases=_normalize_list(life_raw.get("phrases")),
        negation_phrases=_normalize_list(raw.get("negation_phrases")),
        form_instruction_phrases=_normalize_list(raw.get("form_instruction_phrases")),
        appeal_content_markers=_normalize_list(raw.get("appeal_content_markers")),
        checkbox_expedited_labels=_normalize_list(raw.get("checkbox_expedited_labels")),
        checkbox_standard_labels=_normalize_list(raw.get("checkbox_standard_labels")),
    )
