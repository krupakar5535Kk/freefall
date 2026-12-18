"""Text normalization, WER/CER scoring, Telugu script checks, and stop-word evaluation."""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Sequence

from freefall.audio.utterance import clean_transcript, is_stop

_TELUGU_START = "\u0c00"
_TELUGU_END = "\u0c7f"
_DEVANAGARI_START = "\u0900"
_DEVANAGARI_END = "\u097f"
_TAMIL_START = "\u0b80"
_TAMIL_END = "\u0bff"

# Protect numeric decimals/times like 3.5 or 3:30 before punctuation replacement.
_INTERNAL_NUM_SEP = re.compile(r"(?<=\d)([.:])(?=\d)")


def levenshtein_distance(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    """Compute Levenshtein edit distance over sequences of tokens or characters."""
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    if not seq_b:
        return len(seq_a)
    prev = list(range(len(seq_b) + 1))
    for i, tok_a in enumerate(seq_a, start=1):
        curr = [i]
        for j, tok_b in enumerate(seq_b, start=1):
            cost = 0 if tok_a == tok_b else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def normalize_for_eval(text: str) -> str:
    """Normalize transcript for fair WER/CER comparison across Latin and Telugu scripts.

    Uses NFC normalization so Telugu consonant+matra syllables stay canonical,
    preserves Unicode letter/number/mark categories (`L`, `N`, `M`) and internal
    numeric separators (`3.5`, `3:30`), drops invisible format characters such as
    ZWJ/ZWNJ without splitting words, and folds punctuation/symbols to spaces.
    """
    nfc = unicodedata.normalize("NFC", text or "")
    nfc = nfc.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", " ").replace("\u201d", " ")
    # Temporarily guard numeric dot/colon separators with control sentinels.
    guarded = _INTERNAL_NUM_SEP.sub(lambda m: "\x00" if m.group(1) == "." else "\x01", nfc)
    out: list[str] = []
    for ch in guarded:
        if ch in ("\x00", "\x01"):
            out.append("." if ch == "\x00" else ":")
            continue
        cat = unicodedata.category(ch)
        if cat == "Cf":
            continue
        if cat[0] in ("L", "N", "M"):
            out.append(ch.lower() if "LATIN" in unicodedata.name(ch, "") else ch)
        elif ch in ("'", "-"):
            out.append(ch)
        else:
            out.append(" ")
    collapsed = " ".join("".join(out).split())
    # Strip dangling leading/trailing apostrophes or hyphens on words.
    words = [w.strip("'-") for w in collapsed.split()]
    return " ".join(w for w in words if w)


def word_error_rate(reference: str, hypothesis: str) -> dict[str, Any]:
    """Compute Word Error Rate (WER) on evaluation-normalized words."""
    ref_norm = normalize_for_eval(reference)
    hyp_norm = normalize_for_eval(hypothesis)
    ref_words = ref_norm.split()
    hyp_words = hyp_norm.split()
    edits = levenshtein_distance(ref_words, hyp_words)
    wer = (edits / len(ref_words)) if ref_words else (0.0 if not hyp_words else 1.0)
    return {
        "wer": round(wer, 4),
        "edits": edits,
        "ref_words": len(ref_words),
        "hyp_words": len(hyp_words),
        "exact_normalized": ref_norm == hyp_norm,
        "ref_normalized": ref_norm,
        "hyp_normalized": hyp_norm,
    }


def char_error_rate(reference: str, hypothesis: str) -> dict[str, Any]:
    """Compute Character Error Rate (CER) both with normalized spaces and without spaces."""
    ref_norm = normalize_for_eval(reference)
    hyp_norm = normalize_for_eval(hypothesis)
    ref_chars = list(ref_norm)
    hyp_chars = list(hyp_norm)
    edits = levenshtein_distance(ref_chars, hyp_chars)
    cer = (edits / len(ref_chars)) if ref_chars else (0.0 if not hyp_chars else 1.0)

    ref_ns = [ch for ch in ref_norm if not ch.isspace()]
    hyp_ns = [ch for ch in hyp_norm if not ch.isspace()]
    edits_ns = levenshtein_distance(ref_ns, hyp_ns)
    cer_ns = (edits_ns / len(ref_ns)) if ref_ns else (0.0 if not hyp_ns else 1.0)

    return {
        "cer": round(cer, 4),
        "edits": edits,
        "ref_chars": len(ref_chars),
        "hyp_chars": len(hyp_chars),
        "cer_no_spaces": round(cer_ns, 4),
        "edits_no_spaces": edits_ns,
        "ref_chars_no_spaces": len(ref_ns),
    }


def classify_script_chars(text: str) -> dict[str, int]:
    """Count script characters relevant to Telugu, English, and common misdetections."""
    nfc = unicodedata.normalize("NFC", text or "")
    counts = {
        "telugu": 0,
        "latin": 0,
        "devanagari": 0,
        "tamil": 0,
        "other_alpha": 0,
        "digits": 0,
        "replacement_chars": 0,
    }
    for ch in nfc:
        if ch == "\ufffd":
            counts["replacement_chars"] += 1
        elif _TELUGU_START <= ch <= _TELUGU_END:
            counts["telugu"] += 1
        elif _DEVANAGARI_START <= ch <= _DEVANAGARI_END:
            counts["devanagari"] += 1
        elif _TAMIL_START <= ch <= _TAMIL_END:
            counts["tamil"] += 1
        elif unicodedata.category(ch)[0] == "N":
            counts["digits"] += 1
        elif unicodedata.category(ch)[0] == "L":
            if "LATIN" in unicodedata.name(ch, ""):
                counts["latin"] += 1
            else:
                counts["other_alpha"] += 1
    counts["total_alpha"] = (
        counts["telugu"] + counts["latin"] + counts["devanagari"] + counts["tamil"] + counts["other_alpha"]
    )
    return counts


def telugu_script_metrics(hypothesis: str, reference: str, expected_script: str) -> dict[str, Any]:
    """Evaluate Telugu script preservation and detect wrong-script or UTF-8 corruption."""
    hyp_counts = classify_script_chars(hypothesis)
    ref_counts = classify_script_chars(reference)
    total_alpha = hyp_counts["total_alpha"]
    wrong_script_chars = hyp_counts["devanagari"] + hyp_counts["tamil"] + hyp_counts["other_alpha"]
    telugu_ratio = (hyp_counts["telugu"] / total_alpha) if total_alpha else 0.0

    # For Telugu/mixed utterances, count how much Telugu script survived relative to reference Telugu share.
    ref_alpha = ref_counts["total_alpha"]
    ref_telugu_ratio = (ref_counts["telugu"] / ref_alpha) if ref_alpha else 0.0

    if expected_script == "telugu":
        preserved = (
            hyp_counts["telugu"] > 0
            and wrong_script_chars == 0
            and hyp_counts["latin"] == 0
            and hyp_counts["replacement_chars"] == 0
        )
    elif expected_script == "mixed":
        preserved = (
            hyp_counts["telugu"] > 0
            and hyp_counts["latin"] > 0
            and wrong_script_chars == 0
            and hyp_counts["replacement_chars"] == 0
        )
    elif expected_script == "latin":
        preserved = (
            hyp_counts["latin"] > 0
            and hyp_counts["telugu"] == 0
            and wrong_script_chars == 0
            and hyp_counts["replacement_chars"] == 0
        )
    else:
        raise ValueError(f"unknown expected_script {expected_script!r}")

    return {
        "expected_script": expected_script,
        "script_preserved": preserved,
        "telugu_char_count": hyp_counts["telugu"],
        "latin_char_count": hyp_counts["latin"],
        "devanagari_char_count": hyp_counts["devanagari"],
        "tamil_char_count": hyp_counts["tamil"],
        "other_alpha_char_count": hyp_counts["other_alpha"],
        "wrong_script_chars": wrong_script_chars,
        "replacement_chars": hyp_counts["replacement_chars"],
        "telugu_alpha_ratio": round(telugu_ratio, 4),
        "ref_telugu_alpha_ratio": round(ref_telugu_ratio, 4),
    }


def score_transcript(
    ground_truth: str,
    raw_hypothesis: str,
    *,
    expected_script: str,
    expected_is_stop: bool | None = None,
) -> dict[str, Any]:
    """Score one transcribed utterance using Freefall's utterance cleaner and stop detector."""
    cleaned = clean_transcript(raw_hypothesis)
    wer_info = word_error_rate(ground_truth, cleaned)
    cer_info = char_error_rate(ground_truth, cleaned)
    script_info = telugu_script_metrics(cleaned, ground_truth, expected_script)
    detected_stop = is_stop(cleaned) if cleaned else False
    raw_exact = unicodedata.normalize("NFC", ground_truth).strip() == unicodedata.normalize("NFC", cleaned).strip()

    out: dict[str, Any] = {
        "cleaned_hypothesis": cleaned,
        "exact_raw": raw_exact,
        "exact_normalized": wer_info["exact_normalized"],
        "wer": wer_info["wer"],
        "wer_edits": wer_info["edits"],
        "ref_words": wer_info["ref_words"],
        "hyp_words": wer_info["hyp_words"],
        "cer": cer_info["cer"],
        "cer_edits": cer_info["edits"],
        "ref_chars": cer_info["ref_chars"],
        "hyp_chars": cer_info["hyp_chars"],
        "cer_no_spaces": cer_info["cer_no_spaces"],
        "ref_normalized": wer_info["ref_normalized"],
        "hyp_normalized": wer_info["hyp_normalized"],
        "script": script_info,
        "detected_is_stop": detected_stop,
    }
    if expected_is_stop is not None:
        out["expected_is_stop"] = bool(expected_is_stop)
        out["stop_match"] = detected_stop == bool(expected_is_stop)
    return out
