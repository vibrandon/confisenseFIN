import pytest

from api.utils.lexicon_loader import build_fluency_metrics


def test_basic_counts_filler_and_hedge():
    text = "Um, I think it is, you know, fine."
    m = build_fluency_metrics(text)
    assert m["filler_count"] >= 1, "should count at least one filler (e.g., 'um' or 'you know')"
    assert m["hedge_count"] >= 1, "should count at least one hedge (e.g., 'i think')"


def test_multi_word_detection_curly_apostrophes():
    text = "I’m not sure but it could be seen as a reasonable option."
    m = build_fluency_metrics(text)
    # One for "i'm not sure but" and one for "could be seen as"
    assert m["hedge_count"] >= 2
    terms = {mm["term"] for mm in m["hedge_matches"]}
    assert "i'm not sure but" in terms
    assert "could be seen as" in terms


def test_overlap_rule_longest_match():
    text = "sort of sort of"
    m = build_fluency_metrics(text)
    assert m["hedge_count"] == 2, "multi-word matches should not be split into tokens"

