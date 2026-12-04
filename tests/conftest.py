"""Shared fixtures. The scripts are top-level modules, so pytest.ini puts the
repository root on the import path."""
from pathlib import Path

import pytest

import data
import llm_api_baseline as L

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def corpus():
    """The corpus as entry 01 loads it."""
    return data.load()


@pytest.fixture(scope="session")
def corpus_strict():
    """The corpus as entry 03 loads it (HTML entities decoded)."""
    return data.load(strict=True)


@pytest.fixture(scope="session")
def test_cases(corpus_strict):
    """Entry 03's temporal test set and its labels, keyed by case ID."""
    test, cutoff = L.temporal_test_set(corpus_strict)
    return test, cutoff, dict(zip(test["ID"], data.labels(test)))
