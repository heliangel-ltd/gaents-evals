#!/usr/bin/env python3
"""Scorer for the NER task. No model judges anything.

Metric: entity-level micro F1, the CoNLL-2003 convention: a predicted entity is correct only if its token span AND type
both equal a gold entity (types PER, ORG, LOC, MISC). A prediction whose text cannot be found in the sentence counts as a
false positive. A batch whose reply could not be parsed counts as "no entities" for its sentences (all gold = misses).
Also reported: precision, recall, per-type F1.

CI: 95% percentile bootstrap, 2,000 resamples, resampling whole DOCUMENTS (the 500 sampled sentences sit in 185 of the
231 test documents), seed 20261121. F1 is recomputed from pooled tp/fp/fn on each resample.

Cost per 1k items = cost the endpoint reported (summed over calls) / sentences x 1000; null when the endpoint reported none.

  python3 -I scorer.py runs/ner-conll2003/<date>-<model>.jsonl   -> writes results/ner-conll2003/<date>-<model>.json
"""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
from gaents_evals.common import cluster_bootstrap  # noqa: E402

TASK = "ner-conll2003"
TYPES = ("PER", "ORG", "LOC", "MISC")
RESULTS = ROOT / "results" / TASK


def counts(gold, pred, unmapped=0):
    g = {tuple(x) for x in gold}
    p = [tuple(x) for x in pred]
    tp = len(g & set(p))
    return {"tp": tp, "fp": len(p) - tp + unmapped, "fn": len(g) - tp}


def prf(c):
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def add(a, b):
    return {k: a[k] + b[k] for k in ("tp", "fp", "fn")}


def score_rows(rows):
    """rows: the raw log's dicts (meta, call, item). Returns the result dict (not written)."""
    items, delivered = [], True
    for r in rows:  # item rows follow the call row of their batch
        if r.get("kind") == "call":
            delivered = r.get("status") == 200
        elif r.get("kind") == "item":
            r["_delivered"] = delivered
            items.append(r)
    calls = [r for r in rows if r.get("kind") == "call"]
    meta = next((r for r in rows if r.get("kind") == "meta"), {})
    tot = {"tp": 0, "fp": 0, "fn": 0}
    by_type = {t: {"tp": 0, "fp": 0, "fn": 0} for t in TYPES}
    by_doc = {}
    for it in items:
        c = counts(it["gold"], it["pred"], it.get("unmapped", 0))
        it["_c"] = c
        tot = add(tot, c)
        by_doc[it["doc"]] = add(by_doc.get(it["doc"], {"tp": 0, "fp": 0, "fn": 0}), c)
        for t in TYPES:
            by_type[t] = add(by_type[t], counts([g for g in it["gold"] if g[2] == t], [p for p in it["pred"] if p[2] == t]))
    p, r, f = prf(tot)
    clusters = list(by_doc.values())

    def pooled(ix):
        def s(cs):
            acc = {"tp": 0, "fp": 0, "fn": 0}
            for c in cs:
                acc = add(acc, c)
            return prf(acc)[ix]
        return s

    reported = [c.get("cost_usd") for c in calls if c.get("cost_usd") is not None]
    cost = round(sum(reported), 6) if reported else None
    sources = sorted({c.get("cost_source") for c in calls if c.get("cost_source")})
    failed = sum(1 for c in calls if c.get("status") != 200)
    n_pop = meta.get("n_population") or len(items)
    providers = sorted({str(c["provider"]) for c in calls if c.get("provider")})
    lat = sorted(c["latency_ms"] for c in calls if c.get("status") == 200 and c.get("latency_ms"))
    out = {
        "schema": "gaents-evals-result/1",
        "task": TASK,
        "date": meta.get("date"),
        "arm": meta.get("model"),
        "route": meta.get("route"),
        "served_host": meta.get("served_host") or ", ".join(providers) or meta.get("route"),
        "metric": "entity_f1_micro",
        "higher_is_better": True,
        "score": round(f, 4),
        "ci95": list(cluster_bootstrap(clusters, pooled(2))),
        "ci_method": "percentile bootstrap, 2000 resamples of whole documents (cluster), seed 20261121",
        "n_items": len(items),
        "n_runs": 1,
        "complete": failed == 0 and len(items) == n_pop,
        "partial": len(items) < n_pop,
        "cost_per_1k_items_usd": round(cost / len(items) * 1000, 6) if cost is not None and items else None,
        "cost_kind": ("reported by the endpoint (" + "; ".join(sources) + ")") if sources else "not reported by the endpoint",
        "latency_ms_p50_per_call": lat[len(lat) // 2] if lat else None,
        "source": "run.py + scorer.py",
        "note": None,
        "n_documents": len(by_doc),
        "n_gold_entities": tot["tp"] + tot["fn"],
        "precision": round(p, 4), "precision_ci95": list(cluster_bootstrap(clusters, pooled(0))),
        "recall": round(r, 4), "recall_ci95": list(cluster_bootstrap(clusters, pooled(1))),
        "counts": tot,
        "by_type": {t: {**c, "f1": round(prf(c)[2], 4)} for t, c in by_type.items()},
        "calls": len(calls),
        "calls_failed": failed,
        "batches_unparsed": sum(1 for c in calls if c.get("status") == 200 and not c.get("parsed")),
        "unmapped_predictions": sum(it.get("unmapped", 0) for it in items),
        "cost_usd": cost,
        "prompt_sha256": meta.get("prompt_sha256"),
        "batch_size": meta.get("batch_size"),
        "max_tokens": meta.get("max_tokens"),
        "proofs": [c.get("proof") for c in calls if c.get("proof")],
    }
    notes = []
    if out["partial"]:
        notes.append(f"first {len(items)} of the {n_pop} sentences (not a random subset)")
    if failed:
        notes.append(f"{failed} of {len(calls)} calls failed (scored as misses)")
        d = {"tp": 0, "fp": 0, "fn": 0}
        for it in items:
            if it["_delivered"]:
                d = add(d, it["_c"])
        dp, dr, df = prf(d)
        out["delivered_only"] = {"n_sentences": sum(1 for it in items if it["_delivered"]), "score": round(df, 4),
                                 "precision": round(dp, 4), "recall": round(dr, 4), "counts": d,
                                 "note": "sentences whose call failed are dropped; NOT a random subset, not comparable"}
    if out["batches_unparsed"]:
        notes.append(f"{out['batches_unparsed']} replies unparseable (scored as misses, not retried)")
    out["note"] = "; ".join(notes) or None
    return out


def score(raw_path):
    raw_path = pathlib.Path(raw_path).resolve()
    rows = [json.loads(l) for l in raw_path.read_text().splitlines() if l.strip()]
    out = score_rows(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    dest = RESULTS / (raw_path.stem + ".json")
    out["result_file"] = str(dest.relative_to(ROOT))
    dest.write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    for p in sys.argv[1:]:
        o = score(p)
        print(json.dumps({k: o[k] for k in ("arm", "n_items", "score", "ci95", "precision", "recall",
                                             "cost_usd", "cost_per_1k_items_usd", "calls_failed", "batches_unparsed")}))
