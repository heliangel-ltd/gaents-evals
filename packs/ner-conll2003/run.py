#!/usr/bin/env python3
"""Run one model on the NER task and score it, against any OpenAI-compatible endpoint.

  GAENTS_API_KEY=<key> python3 -I run.py --model gaents/grok
  GAENTS_BASE_URL=https://openrouter.ai/api/v1 GAENTS_API_KEY=<key> python3 -I run.py --model <model id>

Builds inputs.jsonl on first use (prepare.py) and checks every sentence against its sha256, sends --batch sentences per call
to <base>/v1/chat/completions (temperature 0, the fixed prompt below), maps each returned entity string back to a token
span, writes the raw log to runs/ner-conll2003/<date>-<model>.jsonl (one meta row, one row per call, one row per sentence;
not committed) and then scorer.py writes results/ner-conll2003/<date>-<model>.json.

Stops before a call once the cost reported for this task since the run started (spend log) reaches --max-usd; up to --workers
calls already in flight still finish. Cost is what the endpoint reports
(X-Price-Charged-Usd header, or usage.cost); an endpoint that reports nothing gives cost null, never an estimate.
Unparseable replies are NOT retried (a retry would select on the test); they score as "no entities".
"""
import argparse
import hashlib
import json
import pathlib
import re
import sys
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))
import data  # noqa: E402
import scorer  # noqa: E402
from gaents_evals.common import base_url, call_chat, load_key, logged_calls, positive_int, runs_dir, spent_usd  # noqa: E402

TASK = "ner-conll2003"
PROMPT = """Tag the named entities in each numbered sentence, following the CoNLL-2003 guidelines.
Types:
PER = people (names of persons, including surnames alone)
ORG = organisations (companies, sports teams and clubs, political parties, government bodies, institutions, agencies)
LOC = locations (countries, cities, regions, states, rivers, mountains, other places)
MISC = other names (nationalities and other adjectives or nouns derived from names, e.g. "German"; events; languages; titles of works; products; other proper names)
The sentences are already tokenised: tokens are separated by single spaces.
Return ONLY a JSON object mapping each sentence number to a list of [entity_text, TYPE] pairs, e.g.
{"1": [["Takuya Takagi", "PER"], ["Syrian", "MISC"]], "2": []}
Rules: copy entity_text exactly as it appears, token for token, with single spaces; list every mention in order of appearance, repeats included; a sentence with no entities gets [].

Sentences:
"""
PROMPT_SHA256 = hashlib.sha256(PROMPT.encode()).hexdigest()
TYPE_MAP = {"PERSON": "PER", "PER": "PER", "ORGANIZATION": "ORG", "ORGANISATION": "ORG", "ORG": "ORG",
            "LOCATION": "LOC", "LOC": "LOC", "MISC": "MISC", "MISCELLANEOUS": "MISC"}


def slug(model):
    return re.sub(r"[^A-Za-z0-9._-]+", "-", model)


def parse(text):
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j < i:
        return None
    try:
        d = json.loads(t[i:j + 1])
    except Exception:
        return None
    return d if isinstance(d, dict) else None


def to_spans(tokens, ents):
    """Each [text, type] -> first unused occurrence of its token sequence (exact, then case-insensitive)."""
    used, out, unmapped = set(), [], 0
    for e in ents or []:
        if not isinstance(e, (list, tuple)) or len(e) < 2 or not isinstance(e[0], str):
            unmapped += 1
            continue
        et = e[0].split()
        typ = TYPE_MAP.get(str(e[1]).strip().upper(), str(e[1]).strip().upper())
        hit = None
        for fold in (False, True):
            for s in range(len(tokens) - len(et) + 1):
                seg = tokens[s:s + len(et)]
                if (s, typ) not in used and et and (seg == et if not fold else [x.lower() for x in seg] == [x.lower() for x in et]):
                    hit = s
                    break
            if hit is not None:
                break
        if hit is None:
            unmapped += 1
            continue
        used.add((hit, typ))
        out.append([hit, hit + len(et), typ])
    return out, unmapped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="the model id your endpoint expects, e.g. gaents/grok")
    ap.add_argument("--base-url", help="OpenAI-compatible base URL (default: env GAENTS_BASE_URL, else https://api.gaents.com)")
    ap.add_argument("--key-env", default="GAENTS_API_KEY", help="name of the env variable holding the bearer key")
    ap.add_argument("--served-host", help="who served the model, for the results table (default: the base URL's host)")
    ap.add_argument("--n", type=positive_int, default=None, help="first N rows of inputs.jsonl (default all; a subset is marked partial)")
    ap.add_argument("--batch", type=positive_int, default=10)
    ap.add_argument("--max-tokens", type=positive_int, default=4096)
    ap.add_argument("--workers", type=positive_int, default=4)
    ap.add_argument("--max-usd", type=float, default=1.0, help="stop when this run's reported cost reaches this")
    a = ap.parse_args()
    key = load_key(a.key_env)
    base = base_url(a.base_url)

    inputs = data.ensure_inputs()
    n_all = len(inputs)
    if a.n:
        inputs = inputs[:a.n]
    rows = data.load_all()
    for it in inputs:
        r = rows[it["idx"]]
        if data.tok_sha(r["tokens"]) != it["tokens_sha256"] or r["gold"] != it["gold"]:
            raise SystemExit(f"{it['id']}: source sentence or gold differs from inputs.jsonl")
        it["tokens"] = r["tokens"]
    date = time.strftime("%Y-%m-%d", time.gmtime())
    rawdir = runs_dir() / TASK
    rawdir.mkdir(parents=True, exist_ok=True)
    raw = rawdir / f"{date}-{slug(a.model)}.jsonl"
    batches = [inputs[i:i + a.batch] for i in range(0, len(inputs), a.batch)]
    host = urllib.parse.urlparse(base).hostname or base
    meta = {"kind": "meta", "task": TASK, "model": a.model, "date": date, "n": len(inputs), "n_population": n_all,
            "batch_size": a.batch, "max_tokens": a.max_tokens, "temperature": 0, "prompt_sha256": PROMPT_SHA256,
            "route": host, "served_host": a.served_host}

    earlier = logged_calls()                # the spend log keeps every past run; the cap is for this one

    def one(bi):
        b = batches[bi]
        if spent_usd(TASK, skip=earlier) >= a.max_usd:
            return bi, {"status": "skipped_budget", "cost_usd": 0}, None
        body = PROMPT + "\n".join(f"{k + 1}. {' '.join(it['tokens'])}" for k, it in enumerate(b))
        res = call_chat(key, TASK, a.model, [{"role": "user", "content": body}], a.max_tokens, base=base)
        return bi, res, parse(res["text"]) if res["status"] == 200 else None

    with ThreadPoolExecutor(a.workers) as ex:
        results = sorted(ex.map(one, range(len(batches))), key=lambda x: x[0])
    with raw.open("w") as f:
        f.write(json.dumps(meta) + "\n")
        for bi, res, parsed in results:
            f.write(json.dumps({"kind": "call", "batch": bi, "status": res["status"], "cost_usd": res.get("cost_usd"),
                                "cost_source": res.get("cost_source"), "proof": res.get("proof"), "usage": res.get("usage"),
                                "model_reported": res.get("model_reported"), "provider": res.get("provider"),
                                "latency_ms": res.get("latency_ms"), "parsed": parsed is not None, "error": res.get("error"),
                                "reply": (res.get("text") or "")[:4000]}) + "\n")
            for k, it in enumerate(batches[bi]):
                ents = (parsed or {}).get(str(k + 1), [])
                pred, unmapped = to_spans(it["tokens"], ents)
                f.write(json.dumps({"kind": "item", "id": it["id"], "doc": it["doc"], "gold": it["gold"], "pred": pred,
                                    "unmapped": unmapped}) + "\n")
    o = scorer.score(raw)
    print(json.dumps({k: o[k] for k in ("arm", "n_items", "score", "ci95", "cost_usd", "cost_per_1k_items_usd",
                                         "calls_failed", "batches_unparsed", "unmapped_predictions", "result_file")}))


if __name__ == "__main__":
    main()
