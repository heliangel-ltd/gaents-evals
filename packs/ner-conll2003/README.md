# Pack: named-entity recognition on CoNLL-2003 (`ner-conll2003`)

**What it measures:** whether a model finds the people (PER), organisations (ORG), locations (LOC) and other names (MISC)
in English newswire sentences. Each entity must have exactly the right token span and type.

**Metric:** entity-level micro F1, the CoNLL-2003 convention. A predicted entity is correct only if both its span and its
type equal a gold entity. Also reported: precision, recall, F1 per type. Higher is better.

## Data and licence

- **Split:** CoNLL-2003 English test (`eng.testb`): 3,453 sentences, 231 documents, 5,648 gold entities.
- **Primary source:** `synalp/NER` on GitHub at commit `c0ea07c8`, `corpus/CoNLL-2003/eng.testb` (keeps the `-DOCSTART-`
  document lines). **Cross-check:** Hugging Face `tner/conll2003` at revision `b18612de`. Both are pinned by URL and
  sha256 in `data.py`; no account is needed. `prepare.py --cross-check` compares them sentence by sentence.
- **Sample:** 500 sentences, `random.Random(20261121).sample(range(3453), 500)`, sorted: 185 documents, 872 gold entities.
- **Not shipped here:** the sentence text (Reuters newswire) and the gold annotations. The Hugging Face card gives the
  licence as "other" and the shared-task page did not answer when we checked, so this repo ships only the sampling recipe
  and sha256 pins (`inputs.manifest.json`). `prepare.py` builds `inputs.jsonl` on your machine (index, document id, token
  sha256, gold spans as token offsets) and checks it against the pinned sha256; `run.py` does this on first use.
- **Answer key:** the human CoNLL-2003 gold. It is known to contain errors: CleanCoNLL (Rücker & Akbik, EMNLP 2023)
  relabelled about 7% of labels. Scores here are agreement with the original gold.

## Run

```
GAENTS_API_KEY=<key> python3 -I run.py --model gaents/glm-flash
GAENTS_BASE_URL=https://openrouter.ai/api/v1 GAENTS_API_KEY=<key> python3 -I run.py --model <model id> --served-host <who served it>
```

- Each call sends 10 sentences in the fixed zero-shot prompt in `run.py` (its sha256 is recorded in every result), with
  temperature 0 and max_tokens 4096.
- Each returned entity string is mapped to the first unused matching token span. A string that matches no span counts as a
  false positive.
- A reply that can't be parsed is **not retried**, because a retry would select on the test. Its sentences score as
  "no entities found".
- Cost is what the endpoint reports: the `X-Price-Charged-Usd` header, else `usage.cost` in the body; if it reports
  neither, the cost is null and the cap below cannot work. `--max-usd` (default 1.0) is per run: no new call starts once the
  run's reported cost reaches it, and up to `--workers` (default 4) calls already in flight still finish.
- `--n 80` runs the first 80 sentences only; such a run is marked partial.

## CI method

- **Per run:** 95% percentile bootstrap with 2,000 resamples of **whole documents**, because the sentences are clustered in
  185 documents. Seed 20261121. F1 is recomputed from pooled tp/fp/fn on every resample.
- **Paired (`paired.py`):** F1(best) - F1(arm) on the same sentences, with the same document resamples applied to both arms.
  It needs raw logs, so it compares runs made on your machine.

## Files

- `data.py`, `prepare.py`, `inputs.manifest.json`: sources, sampling, the pinned sha256 of `inputs.jsonl`.
- `run.py`, `scorer.py`, `paired.py`.
- Results: `../../results/ner-conll2003/`.
