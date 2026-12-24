#!/usr/bin/env python3
"""Scorer for the transcription task. No model judges anything.

Metric: pooled word error rate = (substitutions + deletions + insertions) / reference words, summed over the 15 clips, after
Whisper's text normalisers (English normaliser for en clips, basic normaliser for de/fr/es; curly quotes folded first). A clip
with no transcript counts as all words deleted. Lower is better.

CI: 95% percentile bootstrap, 2,000 resamples of whole CLUSTERS (7 clusters: clips that share a script or poem; see
inputs.jsonl 'cluster'), seed 20261121; pooled WER recomputed on each resample. With 7 clusters the interval is wide, and
honest about it.

Cost per 1k items = total cost / clips x 1000 (an item here is one clip; cost per audio-minute is reported too).

  pip install jiwer whisper_normalizer
  python3 -I scorer.py runs/transcription-h2h15/<date>-<arm>.jsonl   (rows: {"kind": "item", "id": clip, "text": transcript, "cost_usd": x})
"""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
from gaents_evals.common import cluster_bootstrap  # noqa: E402

TASK = "transcription-h2h15"
RESULTS = ROOT / "results" / TASK
INPUTS = {r["id"]: r for r in (json.loads(l) for l in (HERE / "inputs.jsonl").read_text().splitlines() if l.strip())}


def norm(t, lang):
    from whisper_normalizer.basic import BasicTextNormalizer
    from whisper_normalizer.english import EnglishTextNormalizer
    t = (t or "").replace("\u2019", "'").replace("\u2018", "'")
    return " ".join((EnglishTextNormalizer()(t) if lang == "en" else BasicTextNormalizer()(t)).split())


def score_clip(cid, text):
    import jiwer
    c = INPUTS[cid]
    ref = norm(c["reference"], c["language"])
    n_ref = len(ref.split())
    if not text:
        return {"errors": n_ref, "ref_words": n_ref, "hits": 0, "wer": 1.0}
    o = jiwer.process_words(ref, norm(text, c["language"]))
    e = o.substitutions + o.deletions + o.insertions
    return {"errors": e, "ref_words": n_ref, "hits": o.hits, "wer": round(e / n_ref, 4)}


def pooled_of(rows):
    n = sum(r["ref_words"] for r in rows)
    return sum(r["errors"] for r in rows) / n if n else None


def summarise(per, meta):
    """per: list of dicts id, errors, ref_words, hits (reference words transcribed correctly), cost_usd. meta: arm, date, route, served_host, cost_kind, source, note."""
    by_cl = {}
    for r in per:
        by_cl.setdefault(INPUTS[r["id"]]["cluster"], []).append(r)
    clusters = list(by_cl.values())
    flat = lambda cs: pooled_of([r for c in cs for r in c])  # noqa: E731
    sub = lambda f: [r for r in per if f(INPUTS[r["id"]])]  # noqa: E731
    cost = [r.get("cost_usd") for r in per]
    cost_total = round(sum(cost), 6) if all(c is not None for c in cost) else None
    correct = sum(r["hits"] for r in per)       # not ref_words - errors: an inserted word does not make a correct one wrong
    audio_min = sum(INPUTS[r["id"]]["seconds"] for r in per) / 60
    return {
        "schema": "gaents-evals-result/1", "task": TASK, "date": meta.get("date"), "arm": meta.get("arm"),
        "route": meta.get("route"), "served_host": meta.get("served_host") or meta.get("route"),
        "metric": "pooled_wer", "higher_is_better": False,
        "score": round(pooled_of(per), 4),
        "ci95": list(cluster_bootstrap(clusters, flat)),
        "ci_method": "percentile bootstrap, 2000 resamples of whole clusters (7 source scripts/poems/speakers), seed 20261121",
        "n_items": len(per), "n_runs": 1, "n_failed": meta.get("n_failed", 0),
        "complete": len(per) == len(INPUTS) and not meta.get("n_failed"),
        "partial": len(per) < len(INPUTS) or bool(meta.get("n_failed")),
        "cost_per_1k_items_usd": round(cost_total / len(per) * 1000, 6) if cost_total is not None and per else None,
        "cost_kind": meta.get("cost_kind"), "source": meta.get("source"), "note": meta.get("note"),
        "label": meta.get("label"),
        "n_clusters": len(by_cl), "ref_words": sum(r["ref_words"] for r in per),
        "wer_en": round(pooled_of(sub(lambda c: c["language"] == "en")), 4),
        "wer_non_en": round(pooled_of(sub(lambda c: c["language"] != "en")), 4),
        "cost_usd_total": cost_total,
        "cost_per_audio_min_usd": round(cost_total / audio_min, 6) if cost_total is not None else None,
        "cost_per_correct_usd": round(cost_total / correct, 8) if cost_total is not None and correct else None,
        "correct_unit": "correctly transcribed reference word",
        "per_clip": {r["id"]: {k: r[k] for k in ("errors", "ref_words")} for r in per},
    }


def score_raw(raw_path):
    raw_path = pathlib.Path(raw_path).resolve()
    rows = [json.loads(l) for l in raw_path.read_text().splitlines() if l.strip()]
    meta = next((r for r in rows if r.get("kind") == "meta"), {})
    items = {r["id"]: r for r in rows if r.get("kind") == "item"}
    per = []
    for cid in INPUTS:
        it = items.get(cid, {})
        per.append({"id": cid, **score_clip(cid, it.get("text")), "cost_usd": it.get("cost_usd")})
    out = summarise(per, {"arm": meta.get("model"), "date": meta.get("date"), "route": meta.get("route"),
                          "n_failed": sum(1 for cid in INPUTS if items.get(cid, {}).get("status") != 200),
                          "cost_kind": "reported by the endpoint (X-Price-Charged-Usd)", "source": "run.py + scorer.py"})
    RESULTS.mkdir(parents=True, exist_ok=True)
    dest = RESULTS / (raw_path.stem + ".json")
    out["result_file"] = str(dest.relative_to(ROOT))
    dest.write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    for p in sys.argv[1:]:
        o = score_raw(p)
        print(json.dumps({k: o[k] for k in ("arm", "n_items", "score", "ci95", "cost_usd_total")}))
