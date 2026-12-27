#!/usr/bin/env python3
"""Single-stream prose/code generation speed check.

Streams one prose prompt (700 output tokens) and one code prompt (900 output tokens),
then reports decode tok/s = completion_tokens / (total_time - time_to_first_token).

Usage: python3 hy4_speed_quick.py [BASE_URL] [LABEL]
  BASE_URL defaults to http://127.0.0.1:8000
"""
import json
import sys
import time
import urllib.request

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")
LABEL = sys.argv[2] if len(sys.argv) > 2 else "run"
URL = BASE + "/v1/chat/completions"
MODEL = "hy4.1-flash"
TASKS = {
    "prose": ("Write a vivid 500-word scene about a lighthouse keeper on the last night of the season. "
              "Continuous prose, no headings, no lists.", 700),
    "code": ("Write a complete Python module `lru_ttl.py` implementing a thread-safe LRU cache with "
             "per-entry TTL, plus 4 pytest tests. Include docstrings and type hints. Code only.", 900),
}


def run(prompt, max_tokens):
    body = {"model": MODEL, "stream": True, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
            "stream_options": {"include_usage": True}}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    first = None
    usage = None
    with urllib.request.urlopen(req, timeout=300) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            p = line[5:].strip()
            if p == "[DONE]":
                break
            try:
                ev = json.loads(p)
            except Exception:
                continue
            if ev.get("usage"):
                usage = ev["usage"]
            d = ((ev.get("choices") or [{}])[0].get("delta") or {})
            c = d.get("content") or d.get("reasoning_content") or ""
            if c and first is None:
                first = time.time() - t0
    total = time.time() - t0
    gen = total - (first or 0)
    ntok = (usage or {}).get("completion_tokens") or 0
    return {"ttft": round(first or 0, 2), "total": round(total, 2),
            "gen_s": round(gen, 2), "tokens": ntok,
            "tok_s": round(ntok / gen, 2) if gen > 0 and ntok else 0}


out = {"at": time.strftime("%F %T %z"), "label": LABEL, "model": MODEL,
       "harness": "prose/code 700/900 streaming"}
for name, (prompt, mx) in TASKS.items():
    r = run(prompt, mx)
    out[name] = r
    print(name, r, flush=True)
with open("hy4_speed_" + LABEL + ".json", "w") as f:
    f.write(json.dumps(out, indent=1))
