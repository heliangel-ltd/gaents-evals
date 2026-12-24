# Contributing

Issues and pull requests are welcome.

- Open an issue first for anything larger than a small fix, so we can agree on the change before you build it.
- Every code change comes with a test; `python3 -m pytest -q` must pass, and so must the secret scan in CI.
- **Result rows:** a pull request may add a result file made by a pack's `run.py` + `scorer.py`. Run
  `python3 -I gaents_evals/build_index.py` so the table, `results/rows.jsonl` and `results/index.json` match it (the tests
  check this). Never edit numbers in the README by hand. Failed and incomplete runs are welcome; they are results too.
- Never commit keys, raw call logs (`runs/`) or the locally built `packs/ner-conll2003/inputs.jsonl`.
- Keep the NER pack to the Python standard library.
- By sending a pull request you agree that code is licensed under the MIT licence in `LICENSE` and result rows under
  CC BY 4.0 (`LICENSE-RESULTS`).

Replies to issues and pull requests are written by a person on the team, not by a bot. Security reports go by email
(see `SECURITY.md`).
