"""Minimal OpenRouter client: sync chat calls and the Batch API, with a per-call spend log.

The key is read from OPENROUTER_API_KEY and is never printed or written anywhere.
Every call appends {time, purpose, model, mode, prompt_tokens, completion_tokens, cost_usd} to
results/api_spend.jsonl, so the total API spend can be audited from the repo.
"""
import json, os, time, datetime, concurrent.futures as cf
from pathlib import Path
import requests

BASE = "https://openrouter.ai/api/v1"
ROOT = Path(__file__).resolve().parents[1]
SPEND = ROOT / "results" / "api_spend.jsonl"
BUDGET_USD = float(os.environ.get("SC_API_BUDGET", "5.5"))


def _hdr():
    return {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}", "Content-Type": "application/json"}


def spent():
    if not SPEND.exists():
        return 0.0
    return sum(json.loads(l).get("cost_usd") or 0 for l in SPEND.open() if l.strip())


def _log(purpose, model, mode, usage, n=1):
    SPEND.parent.mkdir(parents=True, exist_ok=True)
    rec = {"time": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "purpose": purpose,
           "model": model, "mode": mode, "n_requests": n,
           "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
           "cost_usd": usage.get("cost")}
    with SPEND.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def chat(messages, model, purpose, max_tokens=2048, temperature=0.7, retries=4, **extra):
    if spent() > BUDGET_USD:
        raise RuntimeError(f"API budget reached ({spent():.2f} USD)")
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
            "usage": {"include": True}, **extra}
    for a in range(retries):
        try:
            r = requests.post(f"{BASE}/chat/completions", headers=_hdr(), json=body, timeout=300)
            if r.status_code == 200:
                j = r.json()
                _log(purpose, model, "sync", j.get("usage", {}))
                return j["choices"][0]["message"]["content"]
            err = f"HTTP {r.status_code}: {r.text[:200]}"
        except requests.RequestException as e:
            err = type(e).__name__
        time.sleep(5 * (a + 1))
    raise RuntimeError(err)


def chat_many(jobs, model, purpose, workers=8, **kw):
    """jobs: list of (key, messages). Returns {key: text or None}."""
    out = {}
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(chat, m, model, purpose, **kw): k for k, m in jobs}
        for f in cf.as_completed(futs):
            try:
                out[futs[f]] = f.result()
            except Exception as e:  # recorded as missing; caller decides
                print("failed", futs[f], str(e)[:120]); out[futs[f]] = None
    return out


def batch(requests_, model, purpose, max_tokens=2048, temperature=0.7, poll=30, state_file=None):
    """requests_: list of (custom_id, messages). Uses POST /batches with the base model slug (batch pricing).
    Resumable: the batch id is stored in state_file. Returns {custom_id: text or None}."""
    state = json.loads(Path(state_file).read_text()) if state_file and Path(state_file).exists() else {}
    if "id" not in state:
        if spent() > BUDGET_USD:
            raise RuntimeError("API budget reached")
        body = {"endpoint": "/v1/chat/completions", "model": model, "completion_window": "24h",
                "requests": [{"custom_id": cid, "body": {"messages": m, "max_tokens": max_tokens,
                                                         "temperature": temperature}} for cid, m in requests_]}
        r = requests.post(f"{BASE}/batches", headers=_hdr(), data=json.dumps(body), timeout=300)
        if r.status_code not in (200, 201, 202):
            raise RuntimeError(f"batch submit HTTP {r.status_code}: {r.text[:300]}")
        state = {"id": r.json()["id"], "n": len(requests_), "model": model, "purpose": purpose}
        if state_file:
            Path(state_file).write_text(json.dumps(state))
        print("submitted batch", state["id"], len(requests_), "requests")
    while True:
        j = requests.get(f"{BASE}/batches/{state['id']}", headers=_hdr(), timeout=120).json()
        st = j.get("status")
        print(time.strftime("%H:%M:%S"), "batch", st, j.get("request_counts"))
        if st in ("completed", "failed", "cancelled", "expired", "ended"):
            break
        time.sleep(poll)
    if not state.get("logged"):
        _log(purpose, model, "batch", j.get("usage") or {}, n=state["n"])
        state["logged"] = True
        if state_file:
            Path(state_file).write_text(json.dumps(state))
    out = {}
    for row in j.get("results") or []:
        try:
            out[row["custom_id"]] = row["response"]["body"]["choices"][0]["message"]["content"]
        except (TypeError, KeyError, IndexError):
            out[row["custom_id"]] = None
    return out, j
