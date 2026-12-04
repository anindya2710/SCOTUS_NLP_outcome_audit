"""The evaluation protocol (evaluation.py)."""
import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

import data
import evaluation as E
import llm_api_baseline as L


@pytest.mark.parametrize("y, rate", [([1, 1, 0], 2 / 3), ([0, 0, 0, 1], 0.75), ([1, 0], 0.5)])
def test_majority_rate(y, rate):
    assert E.majority_rate(np.array(y)) == pytest.approx(rate)


def test_split_is_stratified_and_disjoint():
    y = np.array([1] * 65 + [0] * 35)
    tr, te = E.split(len(y), y, seed=0)
    assert len(te) == 20 and not set(tr) & set(te)
    assert y[te].mean() == pytest.approx(y.mean(), abs=0.05)


def test_vectorizer_sees_only_the_training_fold(monkeypatch):
    # Fitting TF-IDF on the full corpus would leak the test fold's vocabulary.
    fitted = []

    class Spy(TfidfVectorizer):
        def fit_transform(self, raw_documents, y=None):
            fitted.append(len(raw_documents))
            return super().fit_transform(raw_documents, y)

    monkeypatch.setattr(E, "TfidfVectorizer", Spy)
    texts = np.array([f"apple pear {i}" for i in range(50)] + [f"stone brick {i}" for i in range(50)])
    y = np.array([1] * 50 + [0] * 50)
    r = E.evaluate(texts, y, lambda seed: LogisticRegression(), seeds=(0, 1))
    assert fitted == [80, 80]
    assert r["accuracy"] == 1.0 and r["auc"] == 1.0


def test_temporal_test_set_comes_after_every_training_case(corpus_strict):
    test, cutoff = L.temporal_test_set(corpus_strict)
    assert cutoff == 2011 and len(test) == 638
    assert (data.term_year(test) > cutoff).all()
