# Pack: transcription on 15 public clips (`transcription-h2h15`)

**What it measures:** how many words a speech-to-text arm gets wrong on 15 short public clips (790.8 s of audio): 3 clean
synthetic, 5 accented human readers, 4 noisy, and 1 clip each in German, French and Spanish.

**Metric:** pooled word error rate (WER): total substitutions + deletions + insertions divided by total reference words.
Text is normalised first with Whisper's normalisers (the English one for en clips, the basic one for de/fr/es). A clip with
no transcript counts as every word deleted. Lower is better.

## Data and licence

- **Clips:** served at `https://gaents.com/static/testdata/transcriber-h2h-2026-11-18/<id>.mp3`. `inputs.jsonl` lists each
  clip's URL, the sha256 of the served bytes, its language, category, reference text and cluster.
- **Licences:** the synthetic clips are Kokoro TTS (Apache-2.0 model) reading our own scripts; the accented clips are
  LibriVox recordings (public domain); the non-English clips come from the Multilingual LibriSpeech test split (CC BY 4.0,
  https://www.openslr.org/94/); the noisy clips are those sources with generated noise added.
- **Answer key:** our scripts for the TTS clips (exact by construction), the public-domain text of Shakespeare's Sonnet 130
  for the readers, MLS's own transcripts for the non-English clips.

## Run

```
pip install jiwer whisper_normalizer
GAENTS_API_KEY=<key> python3 -I run.py --model job:transcribe-premium
```

This sends each clip URL to `POST <base>/v1/jobs/<slug>` (a gaents transcription job). To score transcripts from any other
system, write `{"kind": "item", "id": "<clip>", "text": "..."}` lines (plus a `{"kind": "meta", "model": ..., "date": ...}`
line) and run `python3 -I scorer.py <file>`.

## CI method

95% percentile bootstrap with 2,000 resamples and seed 20261121. **It resamples clusters, not clips**, because several clips
share a source: `tts_a` (3 clips, one script), `tts_b` (2), `tech` (1), `sonnet130` (the 5 readers plus one noisy reader,
one poem), and `de`, `fr`, `es` (one speaker each): 15 clips in 7 clusters. With 7 clusters the interval is wide, which is
the honest answer for this set. `paired.py` gives arm-minus-best WER on the same cluster resamples (stdlib only).

## Published rows

The rows in `../../results/transcription-h2h15/` were measured on 2026-11-18/21 outside the gaents gateway (Cloudflare
Workers AI, and a local CPU build of Whisper turbo) and scored with this scorer. `cf_workers_ai_turbo_vad_nocond` is the best
of 3 configs tried on these same clips, so it was selected on the test set and needs a hold-out run. Their
`cost_per_correct_usd` counts reference words minus all errors, insertions included (`correct_unit` says so); the scorer now
counts the reference words transcribed correctly.

## Files

- `prepare.py` (rebuilds `inputs.jsonl` from the served manifest), `inputs.jsonl`, `inputs.manifest.json`.
- `run.py`, `scorer.py`, `paired.py`.
