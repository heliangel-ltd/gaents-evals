"""Shared code for the eval packs. Standard library only, so anyone can re-run with python3 alone.

  - chat_url(): turns a base URL into its chat-completions URL. "https://api.gaents.com" and "https://host/v1" both work.
  - call_chat(): one POST <base>/v1/chat/completions with Authorization: Bearer <key>. Returns the reply text and the cost
    the endpoint reported: the X-Price-Charged-Usd response header (gaents), else usage.cost in the body (OpenRouter),
    else None (the endpoint did not say). Every call, delivered or not, is appended to the spend log.
  - spent_usd(): sum of the reported cost in the spend log; run.py's --max-usd guard counts the calls logged since it started.
  - cluster_bootstrap(): percentile bootstrap that resamples whole clusters (documents, source scripts), not items.

Settings (environment):
  GAENTS_BASE_URL   any OpenAI-compatible base URL (default https://api.gaents.com)
  GAENTS_API_KEY    the bearer key for that URL (never written anywhere by this code)
  GAENTS_EVALS_RUNS where raw call logs and the spend log go (default ./runs in the repo; ignored by git)
"""
import argparse
import json
import math
import os
import pathlib
import random
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_BASE_URL = "https://api.gaents.com"
USER_AGENT = "gaents-evals/0.1"


def runs_dir():
    d = pathlib.Path(os.environ.get("GAENTS_EVALS_RUNS") or ROOT / "runs")
    d.mkdir(parents=True, exist_ok=True)
    return d


def spend_log():
    return runs_dir() / "spend.jsonl"


def base_url(arg=None):
    return (arg or os.environ.get("GAENTS_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")


def chat_url(base):
    base = base.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


def load_key(key_env="GAENTS_API_KEY"):
    k = os.environ.get(key_env)
    if not k:
        raise SystemExit(f"set {key_env} (the bearer key for your base URL)")
    return k


def logged_calls():
    """How many calls the spend log holds now; pass it to spent_usd(skip=) to count only what comes after."""
    p = spend_log()
    return len(p.read_text().splitlines()) if p.exists() else 0


def spent_usd(task=None, skip=0):
    p = spend_log()
    if not p.exists():
        return 0.0
    tot = 0.0
    for line in p.read_text().splitlines()[skip:]:
        r = json.loads(line)
        if task is None or r.get("task") == task:
            tot += r.get("cost_usd") or 0.0
    return tot


def _log(row):
    with spend_log().open("a") as f:
        f.write(json.dumps(row) + "\n")


def number(v):
    """v as a finite number >= 0, or None. Costs and waits come from the endpoint, so they can hold anything."""
    try:
        f = float(v)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if math.isfinite(f) and f >= 0 else None


def positive_int(text):
    """argparse type: a whole number of 1 or more."""
    try:
        n = int(text)
    except ValueError:
        n = 0
    if n < 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number of 1 or more")
    return n


def reported_cost(headers, data):
    """(cost_usd or None, source or None) from the response: header first, then the body's usage.cost. A value that is not a
    finite number >= 0 counts as not reported."""
    h = number(headers.get("X-Price-Charged-Usd")) if headers else None
    if h is not None:
        return h, "X-Price-Charged-Usd header"
    usage = data.get("usage") if isinstance(data, dict) else None
    cost = number(usage.get("cost")) if isinstance(usage, dict) else None
    return (cost, "usage.cost in the response body") if cost is not None else (None, None)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Never follow a redirect: urllib would re-send the Authorization header to whatever host the redirect names."""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def _post(url, key, payload, timeout):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                 headers={"Authorization": "Bearer " + key, "Content-Type": "application/json",
                                          "User-Agent": USER_AGENT})
    t0 = time.time()
    try:
        with _OPENER.open(req, timeout=timeout) as r:
            st, h, raw = r.status, r.headers, r.read()
    except urllib.error.HTTPError as e:
        st, h, raw = e.code, e.headers, e.read()
    except Exception as e:  # network error: nothing charged
        st, h, raw = 0, {}, str(e).encode()
    ms = int((time.time() - t0) * 1000)
    try:
        data = json.loads(raw)
    except Exception:
        data = {"raw": raw[:500].decode("utf-8", "replace")}
    return st, h, data, ms


def call_chat(key, task, model, messages, max_tokens, temperature=0, timeout=600, retries=3, base=None):
    """Returns dict(status, text, cost_usd, cost_source, proof, usage, model_reported, provider, latency_ms, error).
    Retries only 429/5xx/network errors that reported no cost."""
    url = chat_url(base_url(base))
    payload = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
    for attempt in range(retries + 1):
        st, h, data, ms = _post(url, key, payload, timeout)
        cost, source = reported_cost(h, data)
        proof = h.get("X-Proof") if h else None
        _log({"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "task": task, "model": model, "status": st,
              "cost_usd": cost, "cost_source": source, "proof": proof, "latency_ms": ms, "attempt": attempt})
        if st == 200:
            text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            return {"status": st, "text": text, "cost_usd": cost, "cost_source": source, "proof": proof,
                    "usage": data.get("usage"), "model_reported": data.get("model"), "provider": data.get("provider"),
                    "latency_ms": ms, "error": None}
        if st in (429, 500, 502, 503, 504, 0) and not cost and attempt < retries:
            ra = number(h.get("Retry-After")) if h else None
            time.sleep(min(60, 2 if ra is None else ra))
            continue
        return {"status": st, "text": "", "cost_usd": cost, "cost_source": source, "proof": proof, "usage": None,
                "model_reported": None, "provider": None, "latency_ms": ms, "error": json.dumps(data)[:300]}


def call_job(key, task, slug, params, timeout=1800, base=None):
    """One POST <base>/v1/jobs/<slug> (a gaents job, e.g. transcription). Returns dict(status, body, cost_usd, proof,
    latency_ms, error). Cost = X-Price-Charged-Usd header, else the body's charged_usd."""
    st, h, data, ms = _post(base_url(base) + "/v1/jobs/" + slug, key, params, timeout)
    cost, source = reported_cost(h, data)
    if cost is None and isinstance(data, dict) and number(data.get("charged_usd")) is not None:
        cost, source = number(data["charged_usd"]), "charged_usd in the response body"
    proof = h.get("X-Proof") if h else None
    _log({"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "task": task, "model": "job:" + slug, "status": st,
          "cost_usd": cost, "cost_source": source, "proof": proof, "latency_ms": ms, "attempt": 0})
    return {"status": st, "body": data, "cost_usd": cost, "proof": proof, "latency_ms": ms,
            "error": None if st == 200 else json.dumps(data)[:300]}


def cluster_bootstrap(clusters, stat, b=2000, seed=20261121, alpha=0.05):
    """clusters: list of per-cluster payloads; stat(list_of_payloads) -> float. Percentile interval over b resamples of
    whole clusters with replacement. Returns (lo, hi)."""
    rng = random.Random(seed)
    k = len(clusters)
    vals = []
    for _ in range(b):
        s = stat([clusters[rng.randrange(k)] for _ in range(k)])
        if s is not None:
            vals.append(s)
    vals.sort()
    if not vals:
        return None, None
    lo = vals[int((alpha / 2) * len(vals))]
    hi = vals[min(len(vals) - 1, int((1 - alpha / 2) * len(vals)))]
    return round(lo, 4), round(hi, 4)
