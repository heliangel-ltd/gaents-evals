#!/usr/bin/env python3
"""Write inputs.jsonl for the transcription task from the public manifest (served at gaents.com), with each clip's URL, the
sha256 of the served bytes, its reference text and its CLUSTER (the source script or recording it shares with other clips).

  python3 -I prepare.py          (downloads the manifest and the 15 clips, ~6 MB, and hashes them)

Clusters (from each clip's own 'recipe' in the manifest): clips made from the same script or poem are not independent, so
the CI resamples clusters: tts_a = clean_tts_a + noisy_pink_0db + noisy_phone; tts_b = clean_tts_b + noisy_music_10db;
tech = clean_tech_names; sonnet130 = the five LibriVox readers + noisy_reader_pink_5db (same poem); de, fr, es = one MLS
speaker each. 15 clips, 7 clusters.
"""
import hashlib
import json
import pathlib
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
BASE = "https://gaents.com/static/testdata/transcriber-h2h-2026-11-18/"
CLUSTER = {"clean_tts_a": "tts_a", "noisy_pink_0db": "tts_a", "noisy_phone": "tts_a",
           "clean_tts_b": "tts_b", "noisy_music_10db": "tts_b", "clean_tech_names": "tech",
           "reader_sonnet_db": "sonnet130", "reader_sonnet_gw": "sonnet130", "reader_sonnet_jtm": "sonnet130",
           "reader_sonnet_ks": "sonnet130", "reader_sonnet_mac": "sonnet130", "noisy_reader_pink_5db": "sonnet130",
           "nonen_de": "de", "nonen_fr": "fr", "nonen_es": "es"}
LICENCE = {"clean": "synthetic: Kokoro TTS (Apache-2.0 model) reading our own script",
           "noisy": "derived from the clean/LibriVox clips + generated noise",
           "accented": "LibriVox recording, public domain",
           "non-English": "Multilingual LibriSpeech test (CC BY 4.0, https://www.openslr.org/94/), from LibriVox (public domain)"}


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "gaents-evals/0.1"}), timeout=120) as r:
        return r.read()


man_raw = get(BASE + "manifest.json")
man = json.loads(man_raw)
with (HERE / "inputs.jsonl").open("w") as f:
    for c in man["clips"]:
        b = get(BASE + c["id"] + ".mp3")
        f.write(json.dumps({"id": c["id"], "url": BASE + c["id"] + ".mp3", "sha256": hashlib.sha256(b).hexdigest(),
                            "bytes": len(b), "language": c["language"], "category": c["category"], "seconds": c["seconds"],
                            "cluster": CLUSTER[c["id"]], "recipe": c["recipe"],
                            "licence": LICENCE[c["category"]] if c["id"] != "noisy_reader_pink_5db" else LICENCE["accented"] + " + generated noise",
                            "reference": c["reference"]}) + "\n")
(HERE / "inputs.manifest.json").write_text(json.dumps({
    "task": "transcription-h2h15", "manifest_url": BASE + "manifest.json",
    "manifest_sha256": hashlib.sha256(man_raw).hexdigest(), "about": man.get("_about"),
    "clips": len(man["clips"]), "clusters": len(set(CLUSTER.values())),
    "audio_seconds": round(sum(c["seconds"] for c in man["clips"]), 2),
    "answer_key": "references: our own scripts (TTS clips, exact by construction), the public-domain text of Shakespeare's "
                  "Sonnet 130 (LibriVox readers, trimmed to the poem), and MLS's own transcripts (non-English).",
}, indent=1) + "\n")
print("ok", len(man["clips"]))
