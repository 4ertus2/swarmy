#!/usr/bin/env python3
"""Run the local GVS5H-derived multi-agent loop in a fresh timestamped directory."""
import argparse
import json
import os
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
RUN = ROOT / ("run-" + datetime.now().strftime("%Y%m%dT%H%M%S-%f"))
sys.path[:0] = [str(ROOT)]

import make_chat  # noqa: E402
from spec import CODE_SPEC  # noqa: E402


def install_chat(chat, roles_path=None):
    """Inject chat and load the declarative roles into the local loop."""
    import multiagent
    multiagent.chat = chat
    multiagent.configure_roles(roles_path or ROOT / "roles.json")
    return multiagent


def wait_ready(base_url, timeout=180):
    until = time.time() + timeout
    while time.time() < until:
        try:
            with urllib.request.urlopen(base_url + "/health", timeout=5) as r:
                if "ok" in r.read().decode().lower():
                    return True
        except Exception:
            time.sleep(3)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, help="path to task.md")
    ap.add_argument("--public", help="path to public cases JSON")
    ap.add_argument("--private", help="path to private cases JSONL")
    ap.add_argument("--llm-url", "--url", dest="llm_url",
                    default=make_chat.DEFAULT_URL, help="llama.cpp server base URL")
    ap.add_argument("--max-tokens", type=int, default=4096, help="tokens per role call")
    ap.add_argument("--timeout", type=int, default=900, help="seconds per role call")
    ap.add_argument("--model-label", default=os.environ.get("MULTIAGENT_MODEL", "local-llama.cpp"),
                    help="label exported as MULTIAGENT_MODEL and recorded in result.json")
    ap.add_argument("--roles", default=str(ROOT / "roles.json"),
                    help="path to the roles JSON array")
    args = ap.parse_args()

    os.environ.setdefault("MULTIAGENT_WS", str(RUN / "ws"))
    os.environ.setdefault("MULTIAGENT_MAX_ITERS", "4")
    os.environ.setdefault("MULTIAGENT_STRICT_FORMAT", "1")
    os.environ["MULTIAGENT_MODEL"] = args.model_label

    roles_path = Path(args.roles).resolve()
    if not roles_path.exists():
        raise SystemExit(f"roles file not found: {roles_path}")
    os.environ.setdefault("MULTIAGENT_ROLES", str(roles_path))

    base_url = args.llm_url.rstrip("/")
    chat = make_chat.make_chat(base_url, args.max_tokens, args.timeout)
    multiagent = install_chat(chat, roles_path)
    task = Path(args.task).resolve()
    public = Path(args.public).resolve() if args.public else None
    private = Path(args.private).resolve() if args.private else None
    if not task.exists():
        raise SystemExit(f"task file not found: {task}")

    RUN.mkdir(parents=True, exist_ok=True)
    print(f"[solve] {RUN}  task={task}  llm={base_url}  model={args.model_label}  "
          f"roles={roles_path}", flush=True)
    if not wait_ready(base_url):
        raise SystemExit("llama-server is not ready")

    tests = ([SimpleNamespace(testtype="stdin", **c)
              for c in json.loads(public.read_text())]
             if public and public.exists() else [])

    status, t0 = {}, time.time()
    multiagent.multiagent_solve(task.read_text().strip(), CODE_SPEC,
                                log=lambda m: print(f"[multi] {m}", flush=True),
                                status_out=status, tests=tests)

    rec = {
        "run_dir": str(RUN), "task": str(task),
        "model": args.model_label,
        "roles": str(roles_path),
        "llm_url": base_url, "max_tokens": args.max_tokens, "timeout": args.timeout,
        "public": str(public) if public else None,
        "private": str(private) if private else None,
        "wall_s": round(time.time() - t0, 1),
        "calls": status.get("n_calls"),
        "finish_reason": status.get("finish_reason"),
        "truncated_calls": status.get("truncated_calls"),
        "infra_exhausted": bool(status.get("infra_fail")),
        "ws": status["ws"],
    }
    if private and private.exists():
        import grade  # optional: only used when labelled tests exist
        graded = grade.grade(status["ws"] + "/solution.py",
                             "all" if public and public.exists() else "private",
                             quiet=True, public_path=public, private_path=private)
        rec.update(passed=graded["passed"], total=graded["total"],
                   first_failures=graded["failures"][:5])
    else:
        print("[solve] grading skipped: no --private file", flush=True)
    (RUN / "result.json").write_text(json.dumps(rec, indent=2))  # only file solve.py writes
    print(json.dumps(rec, indent=2), flush=True)


if __name__ == "__main__":
    main()
