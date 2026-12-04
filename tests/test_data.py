"""Loading and cleaning the corpus (data.py)."""
import numpy as np
import pytest

import data


def test_corpus_size_and_labels(corpus):
    assert len(corpus) == 3288
    y = data.labels(corpus)
    assert set(np.unique(y)) == {0, 1}
    assert y.mean() == pytest.approx(0.651, abs=5e-4)     # the majority rate in the README


def test_era_coded_terms_are_left_out_of_the_temporal_split(corpus):
    assert data.term_year(corpus).isna().sum() == 57


def test_html_is_stripped_in_both_modes(corpus, corpus_strict):
    for df in (corpus, corpus_strict):
        assert not df["facts"].str.contains(r"<[a-zA-Z/][^>]*>", regex=True).any()


def test_strict_mode_decodes_entities(corpus, corpus_strict):
    # The default mode is kept as entries 01 and 02 ran it, with &amp; left in
    # 110 summaries; strict mode decodes it.
    assert corpus["facts"].str.contains("&amp;", regex=False).sum() == 110
    assert corpus_strict["facts"].str.contains("&amp;", regex=False).sum() == 0


def test_strict_sentence_split_keeps_abbreviations_together():
    text = "In Roe v. Wade the U.S. government appealed. The Court agreed."
    assert data.split_sentences(text, strict=True) == [
        "In Roe v. Wade the U.S. government appealed.", "The Court agreed."]
    assert len(data.split_sentences(text)) == 4          # the default splits at every full stop


@pytest.mark.parametrize("sentence, expected", [
    ("The Court of Appeals affirmed.", True),
    ("The district court held that the statute applied.", True),   # ruling word plus a court
    ("The program supported affirmative action.", False),          # not "affirmed"
    ("He was held in jail for a week.", False),                    # no court named
    ("She decided to move to Ohio.", False),
])
def test_strict_outcome_language(sentence, expected):
    assert data.is_strict_outcome(sentence) is expected


def test_whole_sentences_are_removed():
    text = "The facts were disputed. The Court of Appeals reversed. A new trial followed."
    assert data.strip_sentences(text, [data.OUTCOME_TERMS]) == "The facts were disputed. A new trial followed."


@pytest.mark.parametrize("strict, empty_no_outcome, empty_no_posture", [(False, 1, 13), (True, 4, 25)])
def test_number_of_summaries_emptied_by_each_strip(corpus, corpus_strict, strict, empty_no_outcome, empty_no_posture):
    # The counts documented in data.add_variants.
    v = data.add_variants(corpus_strict if strict else corpus, strict=strict)
    assert (v["text_no_outcome"] == "").sum() == empty_no_outcome
    assert (v["text_no_posture"] == "").sum() == empty_no_posture
