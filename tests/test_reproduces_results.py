"""The committed results can be recomputed from the committed inputs.

Entry 03's figures come from the saved replies alone, with no API calls. The
logistic regression check is the one entry 01 figure that does not depend on
the scikit-learn version (see requirements.txt)."""
import re
from pathlib import Path

import pandas as pd
import pytest

import data
import evaluation as E
import llm_api_baseline as L

ROOT = Path(__file__).resolve().parents[1]
API = ROOT / "results_llm_api"


@pytest.fixture(scope="module")
def saved():
    return L.load_done(API / "facts.jsonl"), L.load_done(API / "name.jsonl")


def assert_frames_match(computed, committed):
    pd.testing.assert_frame_equal(computed.reset_index(drop=True), committed.reset_index(drop=True),
                                  check_dtype=False, check_exact=False, rtol=1e-9)


def test_saved_replies_cover_the_whole_test_set(saved, test_cases):
    _, cutoff, y_by_id = test_cases
    assert cutoff == 2011 and len(y_by_id) == 638
    for rows in saved:
        assert set(rows) == set(y_by_id)


def test_summary_reproduces(saved, test_cases):
    _, _, y_by_id = test_cases
    committed = pd.read_csv(API / "summary.csv").set_index("prompt")
    for prompt, rows in zip(("facts", "name"), saved):
        s = L.summarize({i: rows[i] for i in y_by_id}, y_by_id, prompt)
        for key, value in s.items():
            if key != "prompt":
                assert committed.loc[prompt, key] == (pytest.approx(value) if isinstance(value, float) else value), key


def test_paired_comparison_reproduces(saved, test_cases):
    _, _, y_by_id = test_cases
    computed = L.comparison(*saved, y_by_id)
    assert_frames_match(computed, pd.read_csv(API / "comparison.csv"))
    accuracy = dict(zip(computed["a"], computed["accuracy_a"]))
    assert round(accuracy["summary (facts)"], 3) == 0.759
    assert round(accuracy["name only, unknown as first (name)"], 3) == 0.735


def test_memory_split_reproduces(saved, test_cases):
    _, _, y_by_id = test_cases
    assert_frames_match(L.memory_split(*saved, y_by_id), pd.read_csv(API / "memory_split.csv"))


def test_temporal_logistic_regression_reproduces(corpus):
    from run_audit import TFIDF_WIDE, linear
    df = data.add_variants(corpus)
    r = E.temporal_evaluate(df, "text_full", data.labels(df), linear, TFIDF_WIDE, seeds=(0,))
    committed = pd.read_csv(ROOT / "results_temporal.csv")
    row = committed[committed["model"].str.startswith("logistic regression (TF-IDF")
                    & (committed["text"] == "full text")].iloc[0]
    assert (r["cutoff_term"], r["n_train"], r["n_test"]) == (2011, 2593, 638)
    # The solver stops at a tolerance, and five test cases sit within 0.005 of
    # the 0.5 threshold, so a different machine or SciPy build can move one or
    # two of them across it: on GitHub's runners accuracy came out one case
    # lower (411 of 638 against 412). Accuracy moves in steps of 1/638, so the
    # check allows two cases; AUC is continuous and allows 0.003.
    assert abs(r["accuracy"] - row["accuracy"]) <= 2 / 638 + 1e-9
    assert r["auc"] == pytest.approx(row["auc"], abs=3e-3)


def test_no_api_key_is_committed():
    # The README's placeholder "sk-ant-..." is allowed; anything longer is not.
    key = re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}")
    for path in ROOT.rglob("*"):
        if path.is_file() and ".git" not in path.parts and path.suffix in {".py", ".md", ".txt", ".csv", ".jsonl", ".yml", ".ini"}:
            assert not key.search(path.read_text(encoding="utf-8", errors="ignore")), path
