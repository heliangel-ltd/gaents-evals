"""Public inputs for the NER task: CoNLL-2003 English test split (eng.testb: 3,453 sentences, 231 documents, 5,648 gold
entities over PER / ORG / LOC / MISC).

Sources (public, no account; each pinned to a commit and sha256-checked on every load):
  PRIMARY   The original eng.testb (CoNLL IOB1 columns, with -DOCSTART- document lines), copy in github.com/synalp/NER.
            Tokens, gold tags and document ids all come from here.
  CROSS-CHECK  Hugging Face dataset tner/conll2003, dataset/test.json (+ label.json). `cross_check()` compares it with the
            primary sentence by sentence. Measured 2026-11-21: same 3,453 sentences in the same order; 3,444 identical in
            tokens (after mapping tner's -LPR-/-RPR- back to brackets); 7 differ because the HF copy dropped tokens that read
            "None", 2 because it glued -RPR- onto a neighbour ("Austria-RPR-118"). That is why the HF copy is not the primary.
            Gold spans on the identical sentences are compared too (count in the inputs manifest).

Sample: `sample(n, seed)` = random.Random(seed).sample(range(3453), n), then sorted. inputs.jsonl is that sample: sentence
index, document id, sha256 of the space-joined tokens, and gold spans as token offsets [start, end) + type. Neither the
sentence text (Reuters newswire) nor the gold annotations are shipped in this repo: prepare.py builds inputs.jsonl on your
machine from the pinned sources, and `ensure_inputs()` checks it against the sha256 pinned in inputs.manifest.json.
"""
import hashlib
import json
import os
import pathlib
import random
import urllib.request

SOURCES = {
    "eng.testb": {"url": "https://raw.githubusercontent.com/synalp/NER/c0ea07c81ec3512b5047dcd804b0ac2b10a3bdfc/corpus/CoNLL-2003/eng.testb",
                  "sha256": "0632f32c090ef31c223135b7fee3187a7cf8e65c4015c7866bb7783428cdd9a6", "role": "primary"},
    "hf_test.json": {"url": "https://huggingface.co/datasets/tner/conll2003/resolve/b18612dee0007b1f7129731dbf2f5f2ed4039ad3/dataset/test.json",
                     "sha256": "543d6ca831ff823113839b26408666baf55a4ae8a4964afafd1b1e4f40a66dc2", "role": "cross-check"},
    "hf_label.json": {"url": "https://huggingface.co/datasets/tner/conll2003/resolve/b18612dee0007b1f7129731dbf2f5f2ed4039ad3/dataset/label.json",
                      "sha256": "b83e3bdcbd457065a263bc5fc14d524d80dfb0c95442261a01dccd5cac5ac235", "role": "cross-check"},
}
HERE = pathlib.Path(__file__).resolve().parent
INPUTS = HERE / "inputs.jsonl"
MANIFEST = HERE / "inputs.manifest.json"
CACHE = pathlib.Path(os.environ.get("GAENTS_EVALS_CACHE", pathlib.Path.home() / ".cache/gaents-evals")) / "ner-conll2003"
BRACKETS = {"-LPR-": "(", "-RPR-": ")", "-LCB-": "{", "-RCB-": "}", "-LSB-": "[", "-RSB-": "]"}
TYPES = ("PER", "ORG", "LOC", "MISC")
DEFAULT_N = 500
DEFAULT_SEED = 20261121


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def fetch(name):
    src = SOURCES[name]
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / name
    if p.exists():
        b = p.read_bytes()
        if sha256(b) == src["sha256"]:
            return b                        # anything else in the cache (e.g. a cut-off download) is fetched again
    req = urllib.request.Request(src["url"], headers={"User-Agent": "gaents-evals/0.1"})
    with urllib.request.urlopen(req, timeout=120) as r:
        b = r.read()
    if sha256(b) != src["sha256"]:
        raise SystemExit(f"sha256 mismatch for {src['url']}: got {sha256(b)}, want {src['sha256']}; nothing cached, run again")
    p.write_bytes(b)
    return b


def spans(tags):
    """IOB1 or IOB2 tag strings -> list of [start, end_exclusive, type]. A span starts at B-, or at I- after O or after a
    different type (IOB1 rule); IOB2 input gives the same spans."""
    out, start, typ = [], None, None
    for i, t in enumerate(list(tags) + ["O"]):
        if t == "O" or t.startswith("B-") or t[2:] != typ:
            if start is not None:
                out.append([start, i, typ])
                start, typ = None, None
            if t != "O":
                start, typ = i, t[2:]
    return out


def load_all():
    """Every test sentence from the primary: dicts idx, doc, tokens, gold."""
    rows, d, toks, tags = [], -1, [], []
    for line in fetch("eng.testb").decode().splitlines() + [""]:
        if line.startswith("-DOCSTART-"):
            d += 1
            continue
        if not line.strip():
            if toks:
                rows.append({"idx": len(rows), "doc": d, "tokens": toks, "gold": spans(tags)})
                toks, tags = [], []
            continue
        parts = line.split()
        toks.append(parts[0])
        tags.append(parts[-1])
    return rows


def cross_check(rows=None):
    rows = rows or load_all()
    id2lab = {v: k for k, v in json.loads(fetch("hf_label.json")).items()}
    hf = [json.loads(l) for l in fetch("hf_test.json").decode().splitlines() if l.strip()]
    same_tok = same_gold = 0
    for r, h in zip(rows, hf):
        if [BRACKETS.get(t, t) for t in h["tokens"]] == r["tokens"]:
            same_tok += 1
            if spans([id2lab[t] for t in h["tags"]]) == r["gold"]:
                same_gold += 1
    return {"primary_sentences": len(rows), "hf_sentences": len(hf), "tokens_identical": same_tok,
            "gold_identical_where_tokens_identical": same_gold}


def sample(n=DEFAULT_N, seed=DEFAULT_SEED, rows=None):
    rows = rows or load_all()
    pick = sorted(random.Random(seed).sample(range(len(rows)), n))
    return [rows[i] for i in pick]


def tok_sha(tokens):
    return sha256(" ".join(tokens).encode())


def input_row(r):
    return {"id": f"conll-test-{r['idx']:04d}", "idx": r["idx"], "doc": r["doc"], "n_tokens": len(r["tokens"]),
            "tokens_sha256": tok_sha(r["tokens"]), "gold": r["gold"]}


def write_inputs(n=DEFAULT_N, seed=DEFAULT_SEED, rows=None, path=None):
    path = path or INPUTS
    s = sample(n, seed, rows)
    with open(path, "w") as f:
        for r in s:
            f.write(json.dumps(input_row(r)) + "\n")
    return s


def ensure_inputs():
    """Build inputs.jsonl on first use (downloads ~1 MB) and check it against the manifest's pinned sha256."""
    man = json.loads(MANIFEST.read_text())
    if not INPUTS.exists():
        write_inputs(man["sample"]["n"], man["sample"]["seed"])
    got = sha256(INPUTS.read_bytes())
    if got != man["inputs_sha256"]:
        raise SystemExit(f"inputs.jsonl sha256 {got} != pinned {man['inputs_sha256']}; delete it and re-run prepare.py")
    return [json.loads(l) for l in INPUTS.read_text().splitlines() if l.strip()]
