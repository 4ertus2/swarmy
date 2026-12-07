#!/usr/bin/env python3
"""Build a local llama.cpp chat() function that keeps prompt-cache state.

The slot is reset once per solve via ``chat.reset_context``. Individual role
calls never erase it, so llama.cpp can restore the previous role's checkpoint
or host-RAM prompt-cache entry when that role runs again.

No GVS5H imports: wiring the chat function into GVS5H is the caller's job.
"""
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_URL = "http://127.0.0.1:9931"
ATTEMPTS = 2


def make_chat(base_url=DEFAULT_URL, max_tokens=4096, timeout=900, call_log=None):
    """Build a chat() closure configured entirely by explicit parameters."""
    base = base_url.rstrip("/")
    log_path = Path(call_log).resolve() if call_log else None
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)

    def get(path, timeout_s=10):
        with urllib.request.urlopen(urllib.request.Request(base + path),
                                    timeout=timeout_s) as r:
            return r.read().decode()

    def post(path, payload, timeout_s=60):
        req = urllib.request.Request(base + path, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            return json.loads(r.read().decode())

    def metrics():
        out = {}
        for line in get("/metrics").splitlines():
            if line.startswith("#") or " " not in line:
                continue
            key, value = line.rsplit(" ", 1)
            try:
                out[key] = float(value)
            except ValueError:
                pass
        return out

    def reset_context():
        erased = None
        for _ in range(3):
            try:
                erased = post("/slots/0?action=erase", {}, timeout_s=30).get("n_erased")
                break
            except Exception:
                time.sleep(1)
        deadline = time.time() + 60
        while time.time() < deadline:
            try:
                if metrics().get("llamacpp:requests_processing", 0) == 0:
                    return erased
            except Exception:
                pass
            time.sleep(0.5)
        return erased

    def role(messages):
        for m in messages:
            if m.get("role") == "system":
                first = (m.get("content") or "").strip().splitlines()
                return (first[0] if first else "system")[:80]
        return "no-system"

    def one_request(payload, box):
        try:
            box["out"] = post("/v1/chat/completions", payload, timeout_s=timeout + 30)
        except urllib.error.HTTPError as e:
            box["code"] = e.code
            box["body"] = e.read().decode()[:400]
            box["error"] = str(e)
        except Exception as e:
            box["error"] = f"{type(e).__name__}: {e}"

    def log(rec):
        if log_path:
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")

    def chat(model, messages, temperature=0.2, num_ctx=None, meta=None):
        limit = max_tokens
        payload = {
            "model": "local-qwen",
            "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
            "temperature": temperature, "top_p": 0.9,
            "max_tokens": limit, "stream": False,
            "cache_prompt": True,
        }
        t0 = time.time()
        last_error = ""
        for attempt in range(1, ATTEMPTS + 1):
            box = {}
            th = threading.Thread(target=one_request, args=(payload, box), daemon=True)
            th.start()
            th.join(timeout)
            if th.is_alive():
                last_error = f"hard timeout >{timeout}s"
            else:
                out = box.get("out")
                if out is not None:
                    choices = out.get("choices") or []
                    if not choices:
                        last_error = f"no choices: {str(out.get('error'))[:200]}"
                    else:
                        choice = choices[0]
                        msg = choice.get("message") or {}
                        content = msg.get("content") or msg.get("reasoning_content") or ""
                        content = re.sub(r"<think>.*?</think>", "", content,
                                         flags=re.DOTALL).strip()
                        usage, tm = out.get("usage") or {}, out.get("timings") or {}
                        if meta is not None:
                            meta.update({
                                "finish_reason": choice.get("finish_reason"),
                                "completion_tokens": usage.get("completion_tokens", tm.get("predicted_n")),
                                "prompt_tokens": usage.get("prompt_tokens", tm.get("prompt_n")),
                                "prompt_n": tm.get("prompt_n"),
                                "cache_n": tm.get("cache_n"),
                                "prompt_ms": tm.get("prompt_ms"),
                                "predicted_n": tm.get("predicted_n"),
                                "predicted_ms": tm.get("predicted_ms"),
                                "provider": "local-llama.cpp", "attempts": attempt,
                                "server_tps": tm.get("predicted_per_second"),
                            })
                        log({"t": round(time.time() - t0, 2), "role": role(messages),
                             "attempt": attempt, "finish_reason": choice.get("finish_reason"),
                             "completion_tokens": meta.get("completion_tokens") if meta else None,
                             "prompt_tokens": meta.get("prompt_tokens") if meta else None,
                             "prompt_n": meta.get("prompt_n") if meta else None,
                             "cache_n": meta.get("cache_n") if meta else None,
                             "context_depth": meta.get("context_depth") if meta else None,
                             "common_leading_messages":
                                 meta.get("common_leading_messages") if meta else None})
                        return content
                else:
                    code = box.get("code")
                    last_error = f"{code or ''} {box.get('error') or ''} {box.get('body') or ''}".strip()
                    if code == 400 and "context" in (box.get("body") or "").lower():
                        limit = max(256, limit // 2)
                        payload["max_tokens"] = limit
            if meta is not None:
                meta.setdefault("discarded", []).append(
                    {"attempt": attempt, "why": last_error[:300], "role": role(messages)})
            print(f"[local] retry {attempt}: {last_error[:200]}", file=sys.stderr, flush=True)
            time.sleep(2)
        if meta is not None:
            meta["infra_exhausted"] = True
        log({"t": round(time.time() - t0, 2), "role": role(messages), "error": last_error[:300]})
        return ""

    # multiagent_solve() calls this once at the start of a solve. Role calls
    # themselves never erase the slot: doing so would discard the checkpoints
    # and host prompt-cache state that make cross-role reuse possible.
    chat.reset_context = reset_context
    return chat
