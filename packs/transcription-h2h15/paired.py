#!/usr/bin/env python3
"""Paired comparison: WER(arm) - WER(best) on the same 15 clips, 95% percentile bootstrap over the 7 clusters (2,000
resamples, seed 20261121, the same resample for both arms). Stdlib only: reads the per_clip counts in the result files.

  python3 -I paired.py [--date 2026-11-21]     -> results/transcription-h2h15/paired-<date>.json
"""
import argparse
import json
import pathlib
import random

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE.parent.parent / "results" / "transcription-h2h15"


def wer(pc, cluster, ks):
    e = n = 0
    for k in ks:
        for cid, c in pc.items():
            if cluster[cid] == k:
                e += c["errors"]
                n += c["ref_words"]
    return e / n


def paired(runs, cluster, b=2000, seed=20261121):
    keys = sorted(set(cluster.values()))
    best = min(runs, key=lambda m: wer(runs[m], cluster, keys))
    rng = random.Random(seed)
    samples = [[keys[rng.randrange(len(keys))] for _ in keys] for _ in range(b)]
    lo, hi = int(0.025 * b), int(0.975 * b) - 1
    out = {"task": "transcription-h2h15", "best": best, "direction": "arm WER minus best WER (positive = best ahead)",
           "method": f"paired percentile bootstrap over {len(keys)} clusters, {b} resamples, seed {seed}", "vs": {}}
    for m in runs:
        if m == best:
            continue
        diffs = sorted(wer(runs[m], cluster, s) - wer(runs[best], cluster, s) for s in samples)
        out["vs"][m] = {"diff": round(wer(runs[m], cluster, keys) - wer(runs[best], cluster, keys), 4),
                        "ci95": [round(diffs[lo], 4), round(diffs[hi], 4)],
                        "share_of_resamples_best_ahead": round(sum(1 for x in diffs if x > 0) / len(diffs), 4)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="2026-11-21")
    a = ap.parse_args()
    cluster = {r["id"]: r["cluster"] for r in (json.loads(l) for l in (HERE / "inputs.jsonl").read_text().splitlines() if l.strip())}
    runs = {}
    for f in sorted(RESULTS.glob(f"{a.date}-*.json")):
        r = json.loads(f.read_text())
        runs[r["arm"]] = r["per_clip"]
    out = {**paired(runs, cluster), "date": a.date}
    (RESULTS / f"paired-{a.date}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["vs"]))


if __name__ == "__main__":
    main()
