"""Offline tests: scorers on synthetic items, the bootstrap, the base-URL handling, the cost reading, and the result index.
No network, no keys."""
import importlib.util
import io
import json
import pathlib
import re
import sys
import types

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from gaents_evals import build_index, common  # noqa: E402


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str((ROOT / path).parent))
    spec.loader.exec_module(mod)
    return mod


ner_scorer = load("ner_scorer", "packs/ner-conll2003/scorer.py")
ner_data = load("data", "packs/ner-conll2003/data.py")
ner_run = load("ner_run", "packs/ner-conll2003/run.py")
ner_paired = load("ner_paired", "packs/ner-conll2003/paired.py")
tr_paired = load("tr_paired", "packs/transcription-h2h15/paired.py")
tr_scorer = load("tr_scorer", "packs/transcription-h2h15/scorer.py")


# --- common ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("base,url", [
    ("https://api.gaents.com", "https://api.gaents.com/v1/chat/completions"),
    ("https://api.gaents.com/", "https://api.gaents.com/v1/chat/completions"),
    ("https://openrouter.ai/api/v1", "https://openrouter.ai/api/v1/chat/completions"),
    ("http://localhost:8000/v1/chat/completions", "http://localhost:8000/v1/chat/completions"),
])
def test_chat_url(base, url):
    assert common.chat_url(base) == url


def test_base_url_from_env(monkeypatch):
    monkeypatch.delenv("GAENTS_BASE_URL", raising=False)
    assert common.base_url() == common.DEFAULT_BASE_URL
    monkeypatch.setenv("GAENTS_BASE_URL", "https://example.test/v1/")
    assert common.base_url() == "https://example.test/v1"
    assert common.base_url("https://flag.test") == "https://flag.test"


def test_load_key_needs_env(monkeypatch):
    monkeypatch.delenv("GAENTS_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        common.load_key()
    monkeypatch.setenv("GAENTS_API_KEY", "k")
    assert common.load_key() == "k"


def test_reported_cost():
    assert common.reported_cost({"X-Price-Charged-Usd": "0.0012"}, {}) == (0.0012, "X-Price-Charged-Usd header")
    assert common.reported_cost({}, {"usage": {"cost": 0.5}}) == (0.5, "usage.cost in the response body")
    assert common.reported_cost({}, {"usage": {"prompt_tokens": 3}}) == (None, None)


@pytest.mark.parametrize("bad", ["free", "nan", "inf", "-1", "", "\u00b2"])
def test_a_cost_that_is_not_a_number_is_not_reported(bad):
    assert common.reported_cost({"X-Price-Charged-Usd": bad}, {}) == (None, None)
    assert common.reported_cost({"X-Price-Charged-Usd": bad}, {"usage": {"cost": 0.5}})[0] == 0.5
    assert common.reported_cost({}, {"usage": {"cost": float("nan")}}) == (None, None)


@pytest.mark.parametrize("header,wait", [("1.2.3", 2), ("\u00b2", 2), ("-5", 2), (None, 2), ("0", 0), ("0.5", 0.5), ("999", 60)])
def test_retry_after(tmp_path, monkeypatch, header, wait):
    monkeypatch.setenv("GAENTS_EVALS_RUNS", str(tmp_path))
    answers = [(503, {"Retry-After": header} if header else {}, {}, 1), (200, {"X-Price-Charged-Usd": "oops"}, {}, 1)]
    monkeypatch.setattr(common, "_post", lambda *a: answers.pop(0))
    slept = []
    monkeypatch.setattr(common.time, "sleep", slept.append)
    assert common.call_chat("k", "t", "m", [], 5)["status"] == 200
    assert slept == [wait]
    assert len((tmp_path / "spend.jsonl").read_text().splitlines()) == 2        # every call is logged, whatever its headers say


def test_spend_log(tmp_path, monkeypatch):
    monkeypatch.setenv("GAENTS_EVALS_RUNS", str(tmp_path))
    assert common.spent_usd() == 0.0
    common._log({"task": "a", "cost_usd": 0.25})
    common._log({"task": "b", "cost_usd": None})
    common._log({"task": "a", "cost_usd": 0.5})
    assert common.spent_usd("a") == 0.75 and common.spent_usd() == 0.75


def test_bootstrap_is_deterministic():
    clusters = [{"x": i % 3} for i in range(20)]
    stat = lambda cs: sum(c["x"] for c in cs) / len(cs)  # noqa: E731
    assert common.cluster_bootstrap(clusters, stat) == common.cluster_bootstrap(clusters, stat)
    lo, hi = common.cluster_bootstrap(clusters, stat)
    assert lo <= stat(clusters) <= hi


def test_max_usd_is_per_run(tmp_path, monkeypatch, capsys):
    """Past spend in the log does not use up a new run's cap; the run's own cost does."""
    monkeypatch.setenv("GAENTS_EVALS_RUNS", str(tmp_path))
    monkeypatch.setenv("GAENTS_API_KEY", "not-a-real-key")
    common._log({"task": ner_run.TASK, "cost_usd": 50})
    rows = [{"idx": i, "doc": i, "tokens": ["Bonn"], "gold": [[0, 1, "LOC"]]} for i in range(4)]
    monkeypatch.setattr(ner_run.data, "load_all", lambda: rows)
    monkeypatch.setattr(ner_run.data, "ensure_inputs", lambda: [ner_run.data.input_row(r) for r in rows])
    monkeypatch.setattr(ner_run.scorer, "RESULTS", ROOT / "runs" / "never-written")
    seen = {}
    monkeypatch.setattr(ner_run.scorer, "score", lambda raw: seen.update(ner_run.scorer.score_rows(
        [json.loads(l) for l in raw.read_text().splitlines()])) or {**seen, "result_file": None})

    def post(*a):
        return 200, {"X-Price-Charged-Usd": "0.4"}, {"choices": [{"message": {"content": '{"1": [["Bonn", "LOC"]]}'}}]}, 1
    monkeypatch.setattr(common, "_post", post)
    monkeypatch.setattr(sys, "argv", ["run.py", "--model", "m", "--batch", "1", "--workers", "1", "--max-usd", "0.8"])
    ner_run.main()
    assert (seen["calls"], seen["calls_failed"], seen["cost_usd"]) == (4, 2, 0.8)       # 2 calls made, then the cap


@pytest.mark.parametrize("flag", ["--n", "--batch", "--workers", "--max-tokens"])
@pytest.mark.parametrize("value", ["0", "-5", "x", "1.5"])
def test_counts_must_be_positive(monkeypatch, capsys, flag, value):
    monkeypatch.setattr(sys, "argv", ["run.py", "--model", "m", f"{flag}={value}"])
    with pytest.raises(SystemExit) as e:
        ner_run.main()
    assert e.value.code == 2 and "whole number of 1 or more" in capsys.readouterr().err


# --- NER --------------------------------------------------------------------------------------------------------------

def test_spans_iob1_and_iob2_agree():
    assert ner_data.spans(["I-PER", "I-PER", "O", "I-LOC"]) == [[0, 2, "PER"], [3, 4, "LOC"]]
    assert ner_data.spans(["B-PER", "I-PER", "O", "B-LOC"]) == [[0, 2, "PER"], [3, 4, "LOC"]]
    assert ner_data.spans(["I-ORG", "B-ORG"]) == [[0, 1, "ORG"], [1, 2, "ORG"]]


def test_parse_and_to_spans():
    assert ner_run.parse('<think>x</think> ok {"1": [["Bonn", "LOC"]]} end') == {"1": [["Bonn", "LOC"]]}
    assert ner_run.parse("no json") is None
    toks = "Bonn and bonn host German teams".split()
    spans, unmapped = ner_run.to_spans(toks, [["Bonn", "location"], ["bonn", "LOC"], ["German", "MISC"], ["Paris", "LOC"], "bad"])
    assert spans == [[0, 1, "LOC"], [2, 3, "LOC"], [4, 5, "MISC"]] and unmapped == 2


def test_prompt_sha_matches_published_runs():
    shas = {json.loads(f.read_text()).get("prompt_sha256") for f in (ROOT / "results/ner-conll2003").glob("2*.json")}
    assert ner_run.PROMPT_SHA256 in shas


def synthetic_log(fail_second=False):
    rows = [{"kind": "meta", "model": "m", "date": "2026-01-01", "n_population": 4, "route": "example.test", "prompt_sha256": "p"}]
    rows.append({"kind": "call", "status": 200, "cost_usd": 0.01, "cost_source": "X-Price-Charged-Usd header", "parsed": True,
                 "latency_ms": 100})
    rows.append({"kind": "item", "id": "a", "doc": 0, "gold": [[0, 1, "PER"], [2, 3, "LOC"]], "pred": [[0, 1, "PER"], [2, 3, "ORG"]]})
    rows.append({"kind": "item", "id": "b", "doc": 0, "gold": [], "pred": [], "unmapped": 1})
    rows.append({"kind": "call", "status": 503 if fail_second else 200, "cost_usd": None if fail_second else 0.01,
                 "parsed": not fail_second, "latency_ms": 300})
    rows.append({"kind": "item", "id": "c", "doc": 1, "gold": [[0, 2, "ORG"]], "pred": [] if fail_second else [[0, 2, "ORG"]]})
    rows.append({"kind": "item", "id": "d", "doc": 1, "gold": [[1, 2, "MISC"]], "pred": [] if fail_second else [[1, 2, "MISC"]]})
    return rows


def test_ner_scorer_counts_and_fields():
    o = ner_scorer.score_rows(synthetic_log())
    assert o["counts"] == {"tp": 3, "fp": 2, "fn": 1}  # wrong type = fp + fn; unmapped string = fp
    assert o["score"] == round(2 * 0.6 * 0.75 / 1.35, 4)
    assert o["complete"] and not o["partial"] and o["n_items"] == 4
    assert o["cost_per_1k_items_usd"] == 5.0 and o["cost_kind"].startswith("reported by the endpoint")
    assert o["by_type"]["LOC"]["fn"] == 1 and o["by_type"]["ORG"]["fp"] == 1
    for k, t in build_index.REQUIRED.items():
        assert isinstance(o[k], t), k


def test_ner_scorer_failed_call_is_a_miss():
    o = ner_scorer.score_rows(synthetic_log(fail_second=True))
    assert not o["complete"] and o["calls_failed"] == 1
    assert o["counts"]["fn"] == 3 and "1 of 2 calls failed" in o["note"]
    assert o["delivered_only"]["n_sentences"] == 2


def test_ner_scorer_no_reported_cost_is_null():
    rows = [r if r.get("kind") != "call" else {**r, "cost_usd": None, "cost_source": None} for r in synthetic_log()]
    o = ner_scorer.score_rows(rows)
    assert o["cost_per_1k_items_usd"] is None and o["cost_kind"] == "not reported by the endpoint"


def test_ner_paired():
    a = {0: {"tp": 5, "fp": 0, "fn": 0}, 1: {"tp": 4, "fp": 1, "fn": 0}, 2: {"tp": 3, "fp": 0, "fn": 1}}
    b = {0: {"tp": 3, "fp": 2, "fn": 2}, 1: {"tp": 2, "fp": 1, "fn": 2}, 2: {"tp": 3, "fp": 0, "fn": 1}}
    o = ner_paired.paired({"a": a, "b": b}, b=200)
    assert o["best"] == "a" and o["vs"]["b"]["diff"] > 0 and o["vs"]["b"]["ci95"][0] <= o["vs"]["b"]["diff"]


def test_manifest_pins_inputs():
    m = json.loads((ROOT / "packs/ner-conll2003/inputs.manifest.json").read_text())
    assert re.fullmatch(r"[0-9a-f]{64}", m["inputs_sha256"])
    assert m["sample"]["n"] == 500 and m["sample"]["seed"] == 20261121
    for s in m["sources"].values():
        assert re.fullmatch(r"[0-9a-f]{64}", s["sha256"]) and s["url"].startswith("https://")


def test_fetch_replaces_a_broken_download(tmp_path, monkeypatch):
    monkeypatch.setattr(ner_data, "CACHE", tmp_path)
    monkeypatch.setattr(ner_data, "SOURCES", {"f": {"url": "https://example.test/f", "sha256": ner_data.sha256(b"whole")}})
    served = []
    monkeypatch.setattr(ner_data.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(served.pop(0)))
    served[:] = [b"who"]
    with pytest.raises(SystemExit):
        ner_data.fetch("f")
    assert not (tmp_path / "f").exists()                    # a bad download is never cached
    (tmp_path / "f").write_bytes(b"wh")                     # one left by an older version is fetched again
    served[:] = [b"whole"]
    assert ner_data.fetch("f") == b"whole" and ner_data.fetch("f") == b"whole" and not served


def test_no_conll_data_shipped():
    tracked = [p for p in ROOT.rglob("*") if p.is_file() and ".git" not in p.parts]
    assert not any(p.name in ("eng.testb", "test.json") for p in tracked)
    gi = (ROOT / ".gitignore").read_text()
    assert "packs/ner-conll2003/inputs.jsonl" in gi and "runs/" in gi


# --- transcription -----------------------------------------------------------------------------------------------------

def test_transcription_paired():
    cluster = {"a": "x", "b": "y", "c": "z"}
    good = {"a": {"errors": 1, "ref_words": 10}, "b": {"errors": 0, "ref_words": 10}, "c": {"errors": 1, "ref_words": 10}}
    bad = {"a": {"errors": 3, "ref_words": 10}, "b": {"errors": 2, "ref_words": 10}, "c": {"errors": 1, "ref_words": 10}}
    o = tr_paired.paired({"good": good, "bad": bad}, cluster, b=200)
    assert o["best"] == "good" and o["vs"]["bad"]["diff"] == pytest.approx(4 / 30, abs=1e-4)


def test_transcription_paired_keeps_two_runs_of_one_arm(tmp_path):
    files = []
    for name, arm, e in (("d-a", "a", 1), ("d-a-2", "a", 2), ("d-b", "b", 3)):
        files.append(tmp_path / f"{name}.json")
        files[-1].write_text(json.dumps({"arm": arm, "per_clip": {"c": {"errors": e, "ref_words": 9}}}))
    runs = tr_paired.load_runs(files)
    assert {k: v["c"]["errors"] for k, v in runs.items()} == {"a [d-a]": 1, "a [d-a-2]": 2, "b": 3}


def test_cost_per_correct_word_ignores_insertions(monkeypatch):
    """jiwer is not needed here: a stand-in returns 2 substitutions, 1 deletion and 30 insertions on every clip."""
    monkeypatch.setattr(tr_scorer, "norm", lambda t, lang: t)

    def process(ref, hyp):
        n = len(ref.split())
        return types.SimpleNamespace(substitutions=2, deletions=1, insertions=30, hits=n - 3)
    monkeypatch.setitem(sys.modules, "jiwer", types.SimpleNamespace(process_words=process))
    per = [{"id": c, **tr_scorer.score_clip(c, "x"), "cost_usd": 0.1} for c in tr_scorer.INPUTS]
    o = tr_scorer.summarise(per, {})
    assert o["cost_per_correct_usd"] == round(1.5 / (o["ref_words"] - 45), 8)
    assert o["score"] == round(33 * 15 / o["ref_words"], 4)
    assert tr_scorer.score_clip(next(iter(tr_scorer.INPUTS)), None)["hits"] == 0


def test_transcription_inputs_have_urls_and_shas():
    rows = [json.loads(l) for l in (ROOT / "packs/transcription-h2h15/inputs.jsonl").read_text().splitlines() if l.strip()]
    assert len(rows) == 15 and len({r["cluster"] for r in rows}) == 7
    assert all(r["url"].startswith("https://") and re.fullmatch(r"[0-9a-f]{64}", r["sha256"]) for r in rows)


# --- results index -----------------------------------------------------------------------------------------------------

def test_every_result_file_passes_the_schema():
    rows, errors = build_index.load_results()
    assert not errors, errors
    assert rows


def test_outputs_are_up_to_date():
    """The README table, rows.jsonl and index.json are exactly what build_index.py makes from the result files."""
    assert build_index.main(["--check"]) == 0


def test_readme_table_rows_match_result_files():
    rows, _ = build_index.load_results()
    readme = (ROOT / "README.md").read_text()
    block = readme[readme.index(build_index.BEGIN):readme.index(build_index.END)]
    assert sum(1 for l in block.splitlines() if l.startswith("| ") and not l.startswith("| task")) == len(rows)


def test_no_keys_in_results():
    for f in (ROOT / "results").rglob("*.json*"):
        t = f.read_text()
        assert not re.search(r"(sk-[A-Za-z0-9]{16,}|nvapi-|Bearer\s+\S{10,})", t), f
