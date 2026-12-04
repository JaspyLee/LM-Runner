"""Head-to-head prefill + decode speed benchmark for any local OpenAI-compatible runner."""
from __future__ import annotations

import json
import sys
import time
import urllib.request


def bench_endpoint(base_url: str, label: str, prompt_words: int = 2800, max_tokens: int = 200) -> dict:
    with urllib.request.urlopen(f"{base_url}/models", timeout=5) as r:
        mid = json.loads(r.read())["data"][0]["id"]

    # Deterministic ~4K-token code/text context for fresh prefill measurement
    filler = (
        "def process_record(idx: int, payload: dict[str, float]) -> float:\n"
        "    acc = 0.0\n"
        "    for k, v in payload.items():\n"
        "        acc += (idx + 1) * float(v) / (len(k) + 1.0)\n"
        "    return round(acc, 6)\n\n"
    )
    repeats = max(10, prompt_words // 35)
    prompt = (
        f"Bench tag {int(time.time() * 1000)}. Analyze the repeated Python functions below and then write a concise "
        f"200-word technical summary of Python AST optimization techniques and token-bucket rate limiters.\n\n"
        + "".join(f"# block {i}\n{filler}" for i in range(repeats))
    )
    body = {
        "model": mid,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=240) as r:
        j = json.loads(r.read().decode("utf-8", errors="replace"))
    wall = time.perf_counter() - t0
    u = j.get("usage") or {}
    tm = j.get("timings") or {}
    ptok = int(u.get("prompt_tokens") or 0)
    ctok = int(u.get("completion_tokens") or 0)
    pp_tps = tm.get("prompt_per_second") or (round(ptok / (tm["prompt_ms"] / 1000.0), 1) if tm.get("prompt_ms") else None)
    tg_tps = tm.get("predicted_per_second") or (round(ctok / (tm["predicted_ms"] / 1000.0), 1) if tm.get("predicted_ms") else None)
    res = {
        "label": label,
        "url": base_url,
        "model": mid,
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "wall_s": round(wall, 2),
        "prefill_tok_s": round(float(pp_tps), 1) if pp_tps else None,
        "decode_tok_s": round(float(tg_tps), 1) if tg_tps else None,
        "raw_timings": tm,
    }
    print(json.dumps(res, indent=2), flush=True)
    return res


if __name__ == "__main__":
    url = sys.argv[1]
    lbl = sys.argv[2] if len(sys.argv) > 2 else url
    words = int(sys.argv[3]) if len(sys.argv) > 3 else 2800
    bench_endpoint(url, lbl, prompt_words=words)
