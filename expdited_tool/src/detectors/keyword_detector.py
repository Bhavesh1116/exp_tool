"""Rule-based & fuzzy keyword/phrase detector for Expedited and Life-Risk triggers."""

from __future__ import annotations

import re
from rapidfuzz import fuzz

from src.config_loader import TriageConfig
from src.models import OCRLine, PageFinding
from src.phi_masker import mask_phi


_CLEAN_RE = re.compile(r"[^a-z0-9\s\-/]")
_MULTI_SPACE_RE = re.compile(r"\s+")


def _normalize(text: str) -> str:
    cleaned = _CLEAN_RE.sub(" ", text.lower())
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


def _contains_whole_word(normalized_text: str, word: str) -> bool:
    pattern = rf"(?<![a-z0-9]){re.escape(word)}(?![a-z0-9])"
    return re.search(pattern, normalized_text) is not None


def _fuzzy_phrase_match(
    normalized_line: str,
    phrase: str,
    threshold: int,
) -> tuple[bool, float]:
    """Check exact substring or fuzzy sliding-window match for a phrase."""
    if not normalized_line or not phrase:
        return False, 0.0

    # Exact word-bounded phrase match first
    pattern = rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])"
    if re.search(pattern, normalized_line):
        return True, 1.0

    # Skip fuzzy matching for very short tokens (< 6 chars) to prevent false positives
    if len(phrase) < 6:
        return False, 0.0

    line_tokens = normalized_line.split()
    phrase_tokens = phrase.split()
    n = len(phrase_tokens)
    if len(line_tokens) < n:
        return False, 0.0

    best_score = 0.0
    for i in range(len(line_tokens) - n + 1):
        window = " ".join(line_tokens[i : i + n])
        # Quick length sanity check so short junk doesn't fuzzy-match long phrases
        if abs(len(window) - len(phrase)) > max(3, len(phrase) // 3):
            continue
        score = fuzz.ratio(window, phrase)
        if score > best_score:
            best_score = score

    if best_score >= threshold:
        return True, round(best_score / 100.0, 2)
    return False, 0.0


def detect_keywords_on_page(
    page_num: int,
    lines: list[OCRLine],
    cfg: TriageConfig,
    unchecked_option_lines: set[int] | None = None,
) -> list[PageFinding]:
    """Scan PHI-masked OCR lines for EXPEDITED and LIFE_RISK keywords/phrases."""
    findings: list[PageFinding] = []
    unchecked_option_lines = unchecked_option_lines or set()

    for idx, line in enumerate(lines):
        # Match against PHI-masked text so member identifiers never trigger or leak
        norm = _normalize(line.masked_text)
        if not norm:
            continue

        # 1. Always check LIFE_THREAT_RISK first (never suppressed by checkbox state)
        life_matched: tuple[str, float] | None = None
        for short_w in cfg.life_risk_short_words:
            if _contains_whole_word(norm, short_w):
                life_matched = (short_w, 1.0)
                break
        if not life_matched:
            for phrase in cfg.life_risk_phrases:
                hit, score = _fuzzy_phrase_match(norm, phrase, cfg.fuzzy_threshold)
                if hit:
                    life_matched = (phrase, score)
                    break

        if life_matched:
            term, conf = life_matched
            findings.append(
                PageFinding(
                    page_num=page_num,
                    category="LIFE_RISK",
                    detector="keyword",
                    label=f"LIFE/DEATH RISK: {term}",
                    masked_snippet=mask_phi(line.masked_text),
                    bbox=line.bbox,
                    confidence=conf,
                )
            )

        # 1B. Check Rule 2: State of NY or Federal government court (always EXPEDITED)
        ny_court_matched: tuple[str, float] | None = None
        for short_w in cfg.ny_court_short_words:
            if _contains_whole_word(norm, short_w):
                ny_court_matched = (short_w, 1.0)
                break
        if not ny_court_matched:
            for phrase in cfg.ny_court_phrases:
                hit, score = _fuzzy_phrase_match(norm, phrase, cfg.fuzzy_threshold)
                if hit:
                    ny_court_matched = (phrase, score)
                    break

        if ny_court_matched:
            term, conf = ny_court_matched
            findings.append(
                PageFinding(
                    page_num=page_num,
                    category="EXPEDITED",
                    detector="keyword",
                    label=f"EXPEDITED (NY/FED COURT): {term}",
                    masked_snippet=mask_phi(line.masked_text),
                    bbox=line.bbox,
                    confidence=conf,
                )
            )
            continue

        # 2. Check negation guard for expedited keywords
        if any(neg in norm for neg in cfg.negation_phrases):
            continue

        # 3. Check EXPEDITED_DIRECT triggers
        exp_matched: tuple[str, float] | None = None
        for short_w in cfg.expedited_short_words:
            if _contains_whole_word(norm, short_w):
                exp_matched = (short_w, 1.0)
                break
        if not exp_matched:
            for phrase in cfg.expedited_phrases:
                hit, score = _fuzzy_phrase_match(norm, phrase, cfg.fuzzy_threshold)
                if hit:
                    exp_matched = (phrase, score)
                    break

        if not exp_matched:
            continue

        term, conf = exp_matched

        # Suppress ONLY if this line is an explicitly confirmed UNCHECKED option label
        # AND does not look like a narrative request sentence
        if idx in unchecked_option_lines:
            is_narrative = any(
                verb in norm for verb in ("request", "please", "must", "need", "patient", "member", "doctor")
            )
            if not is_narrative:
                continue

        # Also suppress pure template instruction lines like "Select appeal type: Standard or Expedited"
        if any(instr in norm for instr in cfg.form_instruction_phrases) and "standard" in norm:
            continue

        findings.append(
            PageFinding(
                page_num=page_num,
                category="EXPEDITED",
                detector="keyword",
                label=f"EXPEDITED: {term}",
                masked_snippet=mask_phi(line.masked_text),
                bbox=line.bbox,
                confidence=conf,
            )
        )

    return findings
