#!/usr/bin/env python3
"""Build inputs.jsonl (the fixed-seed sample: index, document, token sha256, gold spans; no sentence text) on your machine
from the pinned public sources, and check it against the sha256 pinned in inputs.manifest.json.

  python3 -I prepare.py                 the published sample (n and seed from the manifest)
  python3 -I prepare.py --n 100 --seed 1 --out my-sample.jsonl     any other sample (not checked against the pin)
  python3 -I prepare.py --cross-check   also compare the primary source with the Hugging Face copy
"""
import argparse
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data  # noqa: E402

man = json.loads(data.MANIFEST.read_text())
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=man["sample"]["n"])
ap.add_argument("--seed", type=int, default=man["sample"]["seed"])
ap.add_argument("--out", default=str(data.INPUTS))
ap.add_argument("--cross-check", action="store_true")
a = ap.parse_args()

rows = data.load_all()
s = data.write_inputs(a.n, a.seed, rows, a.out)
got = data.sha256(pathlib.Path(a.out).read_bytes())
pinned = (a.n, a.seed) == (man["sample"]["n"], man["sample"]["seed"])
out = {"n": len(s), "seed": a.seed, "documents": len({r["doc"] for r in s}), "gold_entities": sum(len(r["gold"]) for r in s),
       "sha256": got, "matches_pin": got == man["inputs_sha256"] if pinned else None}
if a.cross_check:
    out["cross_check_hf"] = data.cross_check(rows)
print(json.dumps(out))
if pinned and got != man["inputs_sha256"]:
    sys.exit(1)
