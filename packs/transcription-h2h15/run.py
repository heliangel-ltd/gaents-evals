#!/usr/bin/env python3
"""Run one gaents transcription job on the 15 public clips and score it.

  GAENTS_API_KEY=<your key> python3 -I run.py --model job:transcribe-premium      (or job:transcribe)

Each clip's public URL (inputs.jsonl, sha256 recorded) is sent as media_url to POST <base>/v1/jobs/<slug> (base: env
GAENTS_BASE_URL, default https://api.gaents.com). The transcript (the items' texts joined, else their segment texts joined) and the
charged price (X-Price-Charged-Usd, else the body's charged_usd) are written to runs/transcription-h2h15/<date>-job-<slug>.jsonl
(not committed), then scorer.py writes results/transcription-h2h15/<date>-job-<slug>.json.
Needs `pip install jiwer whisper_normalizer` for the scorer. Price today: job:transcribe-premium $0.1003/audio-min and
job:transcribe $0.06/audio-min (GET /v1/jobs, 2026-11-21), so one full run is about $1.32 / $0.79 for 13.2 audio-min.
Stops before a clip once this run's reported cost (runs/spend.jsonl) reaches --max-usd.
"""
import argparse
import json
import pathlib
import re
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))
from gaents_evals.common import base_url, call_job, load_key, logged_calls, runs_dir, spent_usd  # noqa: E402

TASK = "transcription-h2h15"


def transcript(body):
    items = (body or {}).get("items") or []
    texts = [i.get("text") for i in items if isinstance(i, dict) and i.get("text")]
    if texts:
        return " ".join(texts)
    segs = [s.get("text", "") for i in items if isinstance(i, dict) for s in (i.get("segments") or []) if isinstance(s, dict)]
    return " ".join(segs) or None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="job:transcribe-premium or job:transcribe (GET /v1/jobs)")
    ap.add_argument("--max-usd", type=float, default=1.5)
    ap.add_argument("--base-url", help="default: env GAENTS_BASE_URL, else https://api.gaents.com")
    ap.add_argument("--key-env", default="GAENTS_API_KEY", help="name of the env variable holding the bearer key")
    a = ap.parse_args()
    if not a.model.startswith("job:"):
        raise SystemExit("this task runs transcription jobs: --model job:<slug>")
    slug = a.model[4:]
    key = load_key(a.key_env)
    base = base_url(a.base_url)
    inputs = [json.loads(l) for l in (HERE / "inputs.jsonl").read_text().splitlines() if l.strip()]
    date = time.strftime("%Y-%m-%d", time.gmtime())
    rawdir = runs_dir() / TASK
    rawdir.mkdir(parents=True, exist_ok=True)
    raw = rawdir / f"{date}-{re.sub(r'[^A-Za-z0-9._-]+', '-', a.model)}.jsonl"
    earlier = logged_calls()                # the spend log keeps every past run; the cap is for this one
    with raw.open("w") as f:
        f.write(json.dumps({"kind": "meta", "task": TASK, "model": a.model, "date": date, "route": base.split("//")[-1].split("/")[0]}) + "\n")
        for c in inputs:
            if spent_usd(TASK, skip=earlier) >= a.max_usd:
                f.write(json.dumps({"kind": "item", "id": c["id"], "text": None, "cost_usd": 0.0, "status": "skipped_budget"}) + "\n")
                continue
            res = call_job(key, TASK, slug, {"media_url": c["url"]}, base=base)
            f.write(json.dumps({"kind": "item", "id": c["id"], "text": transcript(res["body"]) if res["status"] == 200 else None,
                                "cost_usd": res["cost_usd"], "status": res["status"], "proof": res["proof"],
                                "latency_ms": res["latency_ms"], "error": res["error"]}) + "\n")
            f.flush()
    import scorer
    o = scorer.score_raw(raw)
    print(json.dumps({k: o[k] for k in ("arm", "n_items", "n_failed", "score", "ci95", "cost_usd_total")}))


if __name__ == "__main__":
    main()
