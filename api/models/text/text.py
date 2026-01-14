"""
Orchestration utilities for text confidence scoring.

Provides sentence splitting and scoring helpers used by the Flask routes.
"""

from __future__ import annotations

import re
from statistics import fmean
from typing import Dict, List, Optional

from . import text2


def split_into_sentences(text: str) -> List[str]:
    """Split text into sentences.

    Prefers nltk.sent_tokenize if available, otherwise falls back to a regex.
    """
    s = (text or "").strip()
    if not s:
        return []

    # Try nltk first without downloading resources at runtime
    try:
        from nltk.tokenize import sent_tokenize  # type: ignore

        try:
            parts = sent_tokenize(s)
        except LookupError:
            # Punkt model missing; fall back
            parts = []
    except Exception:
        parts = []

    if not parts:
        # Keep punctuation at sentence end; split on whitespace following . ! ?
        parts = re.split(r"(?<=[.!?])\s+", s)

    # Normalise whitespace and drop empties
    return [p.strip() for p in parts if p and p.strip()]


def score_text_block(text: str, batch_size: int = 64) -> List[Dict[str, object]]:
    """Split text and score each sentence."""
    sentences = split_into_sentences(text)
    return text2.predict_confidence_0_to_1(sentences, batch_size=batch_size)


def score_transcript_id(transcript_id: str, batch_size: int = 64) -> Dict[str, object]:
    """Fetch transcript by id, split, score, and build response with aggregates."""
    # Import here to avoid cycles
    from api.models.text.text1 import get_transcript_by_id

    t = get_transcript_by_id(transcript_id)
    full_text: str = t.get("text") or ""
    duration = t.get("audio_duration")
    items = score_text_block(full_text, batch_size=batch_size)

    aggregates = {
        "num_sentences": len(items),
        "mean_score_0_1": (round(fmean([it["score_0_1"] for it in items]), 3) if items else None),
    }

    return {
        "transcript_id": t.get("id"),
        "duration_s": float(duration) if isinstance(duration, (int, float)) else None,
        "items": items,
        "aggregates": aggregates,
    }


def compute_text_confidence(
    sentence_confidences: List[float],
    transcript: str,
    filler_count: int,
    hedge_count: int,
    total_words: int,
    content_words: int,
    flesch_reading_ease: float,
    avg_sentence_length: float,
    sentence_count: int,
) -> tuple[float, Dict[str, float]]:
    """Compute overall 0–1 text confidence with interpretable components.

    Parameters mirror the app context; most features are pre-computed upstream.

    Returns (text_confidence_0_1, component_scores) where `component_scores` contains
    intermediate 0–1 components and gates for debugging/visualisation.
    """

    def clamp(x: float, min_val: float = 0.0, max_val: float = 1.0) -> float:
        return max(min_val, min(max_val, float(x)))

    # Step 1: sentence-based score (mean of 0..1 sentence confidences)
    s_vals: List[float] = [float(x) for x in (sentence_confidences or []) if x is not None]
    S = float(fmean(s_vals)) if s_vals else 0.0

    # Step 2: heuristic features (scale to 0..1)
    total = int(total_words) if isinstance(total_words, (int, float)) else 0
    rf = (float(filler_count) / total) * 100.0 if total > 0 else 0.0  # fillers per 100 words
    rh = (float(hedge_count) / total) * 100.0 if total > 0 else 0.0   # hedges per 100 words

    alpha_f = 0.0125
    alpha_h = 0.01
    fillers_0_1 = clamp(1.0 - alpha_f * rf)
    hedges_0_1 = clamp(1.0 - alpha_h * rh)
    fluency_0_1 = 0.5 * fillers_0_1 + 0.5 * hedges_0_1

    # Readability (Flesch Reading Ease) scaled from [30, 90] to [0, 1]
    readability_0_1 = clamp((float(flesch_reading_ease) - 30.0) / 60.0)

    # Lexical density target ~0.55 (triangular preference, width 0.10)
    d = (float(content_words) / total) if total > 0 else 0.0
    lexical_density_0_1 = clamp(1.0 - abs(d - 0.55) / 0.10)

    # Average sentence length target ~18.5 tokens (triangular, width 6.5)
    sentence_length_0_1 = clamp(1.0 - abs(float(avg_sentence_length) - 18.5) / 6.5)

    # Step 3: weighted combination
    w_S, w_F, w_R, w_D, w_L = 0.65, 0.15, 0.10, 0.05, 0.05
    base_text_0_1 = (
        w_S * S
        + w_F * fluency_0_1
        + w_R * readability_0_1
        + w_D * lexical_density_0_1
        + w_L * sentence_length_0_1
    )

    # Step 4: reliability gates
    g_len = clamp(float(sentence_count) / 3.0)
    g_disfl = clamp(0.5 if (rf + rh) > 20.0 else 1.0)

    text_confidence_0_1 = clamp(base_text_0_1 * g_len * g_disfl)

    component_scores: Dict[str, float] = {
        "sentence_avg": round(S, 3),
        "fillers_0_1": round(fillers_0_1, 3),
        "hedges_0_1": round(hedges_0_1, 3),
        "fluency_0_1": round(fluency_0_1, 3),
        "readability_0_1": round(readability_0_1, 3),
        "lexical_density_0_1": round(lexical_density_0_1, 3),
        "sentence_length_0_1": round(sentence_length_0_1, 3),
        "base_text_0_1": round(base_text_0_1, 3),
        "g_len": round(g_len, 3),
        "g_disfl": round(g_disfl, 3),
        "final_text_confidence_0_1": round(text_confidence_0_1, 3),
    }

    return text_confidence_0_1, component_scores


__all__ = [
    "split_into_sentences",
    "score_text_block",
    "score_transcript_id",
    "compute_text_confidence",
]
