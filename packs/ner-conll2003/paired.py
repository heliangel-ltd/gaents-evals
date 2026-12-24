#!/usr/bin/env python3
"""Paired comparison of your own runs: F1(best) - F1(arm) on the SAME sentences, with a 95% percentile bootstrap that
resamples whole documents (2,000 resamples, seed 20261121), the same resample applied to both arms.

Needs the raw logs, so it compares runs made on this machine (runs/ner-conll2003/*.jsonl); the published result files do
not carry per-sentence predictions. Only complete runs on the full sample are compared; the latest run per model is used.

  python3 -I paired.py [--out results/ner-conll2003/paired-<date>.json]
"""
import argparse
import json
import pathlib
import random
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))
import scorer  # noqa: E402
from gaents_evals.common import runs_dir  # noqa: E402


def per_doc(rows):
    d = {}
    for r in rows:
        if r.get("kind") == "item":
            c = scorer.counts(r["gold"], r["pred"], r.get("unmapped", 0))
            d[r["doc"]] = scorer.add(d.get(r["doc"], {"tp": 0, "fp": 0, "fn": 0}), c)
    return d


def f1_of(d, ks):
    acc = {"tp": 0, "fp": 0, "fn": 0}
    for k in ks:
        acc = scorer.add(acc, d[k])
    return scorer.prf(acc)[2]


def paired(docs, b=2000, seed=20261121):
    """docs: {arm: {doc: counts}} over the same documents. Returns the comparison dict."""
    f1 = {m: f1_of(d, list(d)) for m, d in docs.items()}
    best = max(f1, key=f1.get)
    keys = sorted(docs[best])
    rng = random.Random(seed)
    samples = [[keys[rng.randrange(len(keys))] for _ in keys] for _ in range(b)]
    lo, hi = int(0.025 * b), int(0.975 * b) - 1
    out = {"task": scorer.TASK, "best": best, "method": f"paired percentile bootstrap over documents, {b} resamples, seed {seed}",
           "vs": {}}
    for m in docs:
        if m == best:
            continue
        diffs = sorted(f1_of(docs[best], s) - f1_of(docs[m], s) for s in samples)
        out["vs"][m] = {"diff": round(f1[best] - f1[m], 4), "ci95": [round(diffs[lo], 4), round(diffs[hi], 4)],
                        "share_of_resamples_best_ahead": round(sum(1 for x in diffs if x > 0) / len(diffs), 4)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    a = ap.parse_args()
    runs, date = {}, None
    for f in sorted((runs_dir() / scorer.TASK).glob("*.jsonl")):
        rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        r = scorer.score_rows(rows)
        if r["complete"]:
            runs[r["arm"]] = rows  # later file name (date first) replaces earlier
            date = max(date or r["date"], r["date"])
    if len(runs) < 2:
        raise SystemExit("need at least two complete local runs in runs/ner-conll2003/")
    out = {**paired({m: per_doc(rows) for m, rows in runs.items()}), "date": date}
    dest = pathlib.Path(a.out) if a.out else scorer.RESULTS / f"paired-{date}.json"
    dest.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
