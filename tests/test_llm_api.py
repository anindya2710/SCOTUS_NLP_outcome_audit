"""Entry 03's API client (llm_api_baseline.py), tested without network access
or an API key: a stand-in client replaces the real one."""
import json
import sys
import types
from types import SimpleNamespace

import pandas as pd
import pytest

import llm_api_baseline as L


# --- a stand-in for the anthropic package -----------------------------------

def reply(text, extra_blocks=()):
    return SimpleNamespace(
        content=[*extra_blocks, SimpleNamespace(type="text", text=text)],
        stop_reason="end_turn",
        usage=SimpleNamespace(input_tokens=120, output_tokens=1),
        model="stand-in-model",
    )


class FakeClient:
    """Records every request and answers with a fixed word."""

    def __init__(self, answer="first"):
        self.answer = answer
        self.calls = []
        self.messages = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return reply(self.answer)


@pytest.fixture
def fake_api(monkeypatch, tmp_path):
    """Install the stand-in client and send every output file to tmp_path."""
    client = FakeClient()
    module = types.ModuleType("anthropic")
    module.Anthropic = lambda **kw: client
    monkeypatch.setitem(sys.modules, "anthropic", module)
    monkeypatch.setattr(L, "OUT_DIR", tmp_path)
    return client


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["llm_api_baseline.py", *args])
    L.main()


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# --- parsing replies ----------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("first", "first"),
    ("Second.", "second"),
    ("  UNKNOWN ", "unknown"),
    ("The first party.", "first"),
    ("first or second", "first"),          # an ambiguous reply takes the first word found
    ("firstly", "unparsed"),               # whole words only
    ("petitioner", "unparsed"),
    ("", "unparsed"),
    (None, "unparsed"),
])
def test_parse(text, expected):
    assert L.parse(text) == expected


# --- one request ----------------------------------------------------------------

def test_ask_sends_a_short_request_and_keeps_only_text_blocks():
    class Client(FakeClient):
        def create(self, **kwargs):
            self.calls.append(kwargs)
            return reply("  second \n", extra_blocks=[SimpleNamespace(type="thinking", thinking="...")])
    client = Client()
    text, response = L.ask(client, "some-model", "Which party won?")
    assert text == "second"
    call = client.calls[0]
    assert call["model"] == "some-model"
    assert call["max_tokens"] == 10
    assert call["system"] == L.SYSTEM
    assert call["messages"] == [{"role": "user", "content": "Which party won?"}]
    assert call["thinking"] == {"type": "disabled"}


def test_name_prompt_does_not_contain_the_summary(test_cases):
    # The name-only prompt is a memory probe, so the case summary must not leak into it.
    test, _, _ = test_cases
    row = test.iloc[0]
    fields = dict(facts=row.facts, name=row["name"], term=row.term, first=row.first_party, second=row.second_party)
    assert row.facts in L.PROMPTS["facts"].format(**fields)
    assert row.facts not in L.PROMPTS["name"].format(**fields)


# --- saved answers ------------------------------------------------------------

def test_load_done(tmp_path):
    assert L.load_done(tmp_path / "missing.jsonl") == {}
    path = tmp_path / "facts.jsonl"
    path.write_text('{"ID": 1, "answer": "first"}\n\n{"ID": 2, "answer": "second"}\n', encoding="utf-8")
    assert L.load_done(path) == {1: {"ID": 1, "answer": "first"}, 2: {"ID": 2, "answer": "second"}}


def test_summarize_counts_each_kind_of_answer():
    rows = {i: {"answer": a, "model": "m", "input_tokens": 10, "output_tokens": 1}
            for i, a in enumerate(["first", "first", "second", "unknown", "unparsed"])}
    y = {0: 1, 1: 0, 2: 0, 3: 1, 4: 1}
    s = L.summarize(rows, y, "facts")
    assert (s["n_cases"], s["n_answered"], s["n_unknown"], s["n_unparsed"]) == (5, 3, 1, 1)
    assert s["accuracy_answered"] == pytest.approx(2 / 3)
    assert s["majority_rate_all"] == pytest.approx(3 / 5)
    assert (s["input_tokens"], s["output_tokens"]) == (50, 5)


@pytest.mark.parametrize("b, c, p", [
    (0, 0, 1.0),
    (5, 5, 1.0),
    (1, 10, 24 / 2048),        # 2 * (C(11,0) + C(11,1)) / 2^11
    (0, 6, 2 / 64),
])
def test_exact_mcnemar(b, c, p):
    assert L.mcnemar_exact(b, c) == pytest.approx(p)
    assert L.mcnemar_exact(c, b) == pytest.approx(p)


# --- whole runs, with the stand-in client ---------------------------------------

def test_a_limited_run_asks_each_case_once_and_saves_every_reply(fake_api, monkeypatch, tmp_path, test_cases):
    run(monkeypatch, "--prompt", "facts", "--limit", "5")
    test, _, _ = test_cases
    assert len(fake_api.calls) == 5
    saved = read_jsonl(tmp_path / "facts.jsonl")
    assert [r["ID"] for r in saved] == list(test["ID"].head(5))
    for r in saved:
        assert r["answer"] == "first" and r["raw"] == "first"
        assert {"stop_reason", "input_tokens", "output_tokens", "model", "date"} <= set(r)
    # A --limit run must not write the results files.
    for name in ("summary.csv", "comparison.csv", "memory_split.csv"):
        assert not (tmp_path / name).exists()


def test_a_finished_run_makes_no_further_calls(fake_api, monkeypatch, tmp_path):
    run(monkeypatch, "--prompt", "facts", "--limit", "5")
    run(monkeypatch, "--prompt", "facts", "--limit", "5")
    assert len(fake_api.calls) == 5
    assert len(read_jsonl(tmp_path / "facts.jsonl")) == 5


def test_an_interrupted_run_resumes_without_asking_again(fake_api, monkeypatch, tmp_path, test_cases):
    test, _, _ = test_cases
    first_two = list(test["ID"].head(2))
    with (tmp_path / "facts.jsonl").open("w", encoding="utf-8") as f:
        for i in first_two:
            f.write(json.dumps({"ID": int(i), "answer": "second", "raw": "second", "stop_reason": "end_turn",
                                "input_tokens": 1, "output_tokens": 1, "model": "m", "date": "2026-11-24"}) + "\n")
    run(monkeypatch, "--prompt", "facts", "--limit", "5")
    assert len(fake_api.calls) == 3
    assert [r["ID"] for r in read_jsonl(tmp_path / "facts.jsonl")] == list(test["ID"].head(5))


def test_full_runs_write_results_and_a_constant_answer_scores_the_majority_rate(fake_api, monkeypatch, tmp_path, test_cases):
    _, _, y_by_id = test_cases
    run(monkeypatch, "--prompt", "facts")
    run(monkeypatch, "--prompt", "name")
    assert len(fake_api.calls) == 2 * 638
    summary = pd.read_csv(tmp_path / "summary.csv").set_index("prompt")
    first_rate = sum(y_by_id.values()) / len(y_by_id)
    # A model that always answers "first" is the constant baseline: 0.671 on these cases.
    assert summary.loc["facts", "accuracy_answered"] == pytest.approx(first_rate)
    assert first_rate == pytest.approx(0.671, abs=5e-4)
    comp = pd.read_csv(tmp_path / "comparison.csv")
    assert (comp["mcnemar_p"] == 1.0).all()            # identical predictions cannot differ
    assert (tmp_path / "memory_split.csv").exists()
