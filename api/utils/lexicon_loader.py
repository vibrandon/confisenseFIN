"""
Lexicon loader and fluency analyser for filler and hedging terms.

Loads lexicons once at import, compiles phrase matchers, and exposes:
  - FILLERS: set[str]
  - HEDGES: set[str]
  - MATCHER: PhraseMatcher instance
  - build_fluency_metrics(text: Optional[str], include_note_if_missing: bool = False) -> dict

Normalisation rules:
  - lower-case matching
  - strip punctuation at word boundaries but keep inner apostrophes (e.g., y'know)
  - multi-word phrases are matched as whole phrases
  - do not stem or lemmatise
  - longest-match wins; no overlapping/double counts within each category
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


class LexiconLoadError(RuntimeError):
    pass


_LEXICON_PATH = Path(__file__).resolve().parent.parent / "config" / "lexicons.json"


def _load_lexicons() -> Tuple[List[str], List[str]]:
    try:
        with _LEXICON_PATH.open("r", encoding="utf-8") as f:
            data = json.load(f)
        fillers = [str(x).strip().lower() for x in data.get("filler_words", [])]
        hedges = [str(x).strip().lower() for x in data.get("hedging_words", [])]
        # Filter empties and deduplicate while preserving order for determinism
        def _dedup(seq: Iterable[str]) -> List[str]:
            seen = set()
            out: List[str] = []
            for s in seq:
                if s and s not in seen:
                    seen.add(s)
                    out.append(s)
            return out

        return _dedup(fillers), _dedup(hedges)
    except Exception as e:
        raise LexiconLoadError("Failed to load filler/hedging lists") from e


# Preload at import time (single read)
_FILLER_LIST, _HEDGE_LIST = _load_lexicons()

# Public sets (determinism of the analysis does not depend on set ordering)
FILLERS = set(_FILLER_LIST)
HEDGES = set(_HEDGE_LIST)


_TOKEN_SPLIT = re.compile(r"\s+")
# Strip leading/trailing punctuation; keep inner apostrophes
_BND_PUNCT = re.compile(r"(^[^A-Za-z0-9']+|[^A-Za-z0-9']+$)")


def normalise_token(tok: str) -> str:
    # Normalise curly apostrophes to straight for deterministic matching
    tok = tok.replace("\u2019", "'").replace("\u2018", "'")
    t = _BND_PUNCT.sub("", tok.lower())
    return t


def text_to_tokens(text: str) -> List[str]:
    if not text:
        return []
    # Split on whitespace, then strip boundary punctuation
    raw = _TOKEN_SPLIT.split(text)
    toks = [normalise_token(t) for t in raw]
    return [t for t in toks if t]


def phrase_to_tokens(phrase: str) -> List[str]:
    return text_to_tokens(phrase)


@dataclass
class _Node:
    children: Dict[str, "_Node"]
    terminal: Optional[str]  # canonical phrase when terminal


def _new_node() -> _Node:
    return _Node(children={}, terminal=None)


class PhraseMatcher:
    """Token-trie matcher with longest-match semantics.

    Compiles separate tries for filler and hedge phrase lists.
    """

    def __init__(self, filler_phrases: Iterable[str], hedge_phrases: Iterable[str]):
        self.fillers_trie = _new_node()
        self.hedges_trie = _new_node()
        self._max_filler_len = 1
        self._max_hedge_len = 1

        def _insert(trie: _Node, phrase: str) -> int:
            toks = phrase_to_tokens(phrase)
            if not toks:
                return 0
            node = trie
            for tok in toks:
                node = node.children.setdefault(tok, _new_node())
            node.terminal = " ".join(toks)  # store canonical normalised phrase
            return len(toks)

        for p in filler_phrases:
            self._max_filler_len = max(self._max_filler_len, _insert(self.fillers_trie, p))
        for p in hedge_phrases:
            self._max_hedge_len = max(self._max_hedge_len, _insert(self.hedges_trie, p))

    def _match_from(self, tokens: List[str], i: int, trie: _Node, max_len: int) -> Tuple[int, Optional[str]]:
        """Return (length, phrase) of the longest match starting at i, or (0, None)."""
        node = trie
        best_len = 0
        best_phrase: Optional[str] = None
        j = i
        steps = 0
        while j < len(tokens) and steps < max_len:
            tok = tokens[j]
            node = node.children.get(tok)  # type: ignore[assignment]
            if node is None:
                break
            steps += 1
            if node.terminal is not None:
                best_len = steps
                best_phrase = node.terminal
            j += 1
        return best_len, best_phrase

    def match_fillers(self, tokens: List[str]) -> List[Tuple[int, int, str]]:
        return self._match_category(tokens, self.fillers_trie, self._max_filler_len)

    def match_hedges(self, tokens: List[str]) -> List[Tuple[int, int, str]]:
        return self._match_category(tokens, self.hedges_trie, self._max_hedge_len)

    def _match_category(self, tokens: List[str], trie: _Node, max_len: int) -> List[Tuple[int, int, str]]:
        matches: List[Tuple[int, int, str]] = []
        i = 0
        while i < len(tokens):
            length, phrase = self._match_from(tokens, i, trie, max_len)
            if length > 0 and phrase is not None:
                start = i
                end = i + length - 1  # inclusive end index
                matches.append((start, end, phrase))
                i += length
            else:
                i += 1
        return matches


# Compiled matcher instance
MATCHER = PhraseMatcher(_FILLER_LIST, _HEDGE_LIST)


def _clamp(x: float, lo: float, hi: float) -> float:
    if not isfinite(x):
        return lo
    return hi if x > hi else lo if x < lo else x


def build_fluency_metrics(text: Optional[str], include_note_if_missing: bool = False) -> Dict[str, object]:
    """Compute fluency metrics for a transcript string.

    When `text` is None (no transcript available), returns zero counts and a note
    if include_note_if_missing is True.
    """
    # If loader failed earlier, surface a clear error on use
    if 'FILLERS' not in globals() or 'HEDGES' not in globals() or MATCHER is None:  # type: ignore[truthy-function]
        raise LexiconLoadError("Failed to load filler/hedging lists")

    if text is None:
        metrics = {
            "total_words": 0,
            "filler_count": 0,
            "filler_rate_per_100w": 0.0,
            "filler_score_0_10": 10.0,
            "filler_matches": [],
            "hedge_count": 0,
            "hedge_rate_per_100w": 0.0,
            "hedge_score_0_10": 10.0,
            "hedge_matches": [],
        }
        if include_note_if_missing:
            metrics["note"] = "No transcript available for filler/hedge analysis"
        return metrics

    tokens = text_to_tokens(text)
    total_words = len(tokens)

    # Empty transcript => perfect scores by definition
    if total_words == 0:
        return {
            "total_words": 0,
            "filler_count": 0,
            "filler_rate_per_100w": 0.0,
            "filler_score_0_10": 10.0,
            "filler_matches": [],
            "hedge_count": 0,
            "hedge_rate_per_100w": 0.0,
            "hedge_score_0_10": 10.0,
            "hedge_matches": [],
        }

    # Match per category with no overlaps within category
    f_matches_raw = MATCHER.match_fillers(tokens)
    h_matches_raw = MATCHER.match_hedges(tokens)

    filler_matches = [
        {"term": phrase, "start_idx": s, "end_idx": e}
        for (s, e, phrase) in f_matches_raw
    ]
    hedge_matches = [
        {"term": phrase, "start_idx": s, "end_idx": e}
        for (s, e, phrase) in h_matches_raw
    ]

    filler_count = len(filler_matches)
    hedge_count = len(hedge_matches)

    filler_rate = round(100.0 * filler_count / max(total_words, 1), 2)
    hedge_rate = round(100.0 * hedge_count / max(total_words, 1), 2)

    filler_score = _clamp(10.0 - 1.25 * filler_rate, 0.0, 10.0)
    hedge_score = _clamp(10.0 - 1.0 * hedge_rate, 0.0, 10.0)

    return {
        "total_words": total_words,
        "filler_count": filler_count,
        "filler_rate_per_100w": float(filler_rate),
        "filler_score_0_10": float(round(filler_score, 2)),
        "filler_matches": filler_matches,
        "hedge_count": hedge_count,
        "hedge_rate_per_100w": float(hedge_rate),
        "hedge_score_0_10": float(round(hedge_score, 2)),
        "hedge_matches": hedge_matches,
    }


__all__ = [
    "FILLERS",
    "HEDGES",
    "MATCHER",
    "LexiconLoadError",
    "text_to_tokens",
    "build_fluency_metrics",
]
