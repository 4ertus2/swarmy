#!/usr/bin/env python3
"""Run the local GVS5H-derived multi-agent loop in a fresh timestamped directory."""
import argparse
import json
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


def install_chat(chat, config_path=None, roles_path=None, model_label=None):
    """Inject chat, load config/roles, and apply CLI overrides."""
    import multiagent
    multiagent.chat = chat
    cfg = multiagent.configure(config_path, roles_path)
    if model_label is not None:
        cfg.model = model_label
    return multiagent, cfg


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
    ap.add_argument("--model-label", help="override multiagent.json model label")
    ap.add_argument("--fn-name", help="call-based grader method for functional LCB tasks")
    ap.add_argument("--config", default=str(ROOT / "multiagent.json"),
                    help="path to the multiagent JSON config")
    ap.add_argument("--roles", help="override multiagent.json roles path")
    ap.add_argument("--run-dir", help="explicit run directory (default: timestamped)")
    args = ap.parse_args()

    global RUN
    if args.run_dir:
        RUN = Path(args.run_dir).resolve()

    config_path = Path(args.config).resolve()
    if not config_path.exists():
        raise SystemExit(f"config file not found: {config_path}")
    roles_path = Path(args.roles).resolve() if args.roles else None
    if roles_path and not roles_path.exists():
        raise SystemExit(f"roles file not found: {roles_path}")

    base_url = args.llm_url.rstrip("/")
    chat = make_chat.make_chat(base_url, args.max_tokens, args.timeout)
    multiagent, cfg = install_chat(chat, config_path, roles_path, args.model_label)
    task = Path(args.task).resolve()
    public = Path(args.public).resolve() if args.public else None
    private = Path(args.private).resolve() if args.private else None
    if not task.exists():
        raise SystemExit(f"task file not found: {task}")

    RUN.mkdir(parents=True, exist_ok=True)
    print(f"[solve] {RUN}  task={task}  llm={base_url}  model={cfg.model}  "
          f"config={cfg.path}  roles={cfg.roles}", flush=True)
    if not wait_ready(base_url):
        raise SystemExit("llama-server is not ready")

    tests = []
    if public and public.exists():
        for case in json.loads(public.read_text()):
            case = dict(case)
            case.setdefault("testtype", "stdin")
            tests.append(SimpleNamespace(**case))

    status, t0 = {}, time.time()
    multiagent.multiagent_solve(task.read_text().strip(), CODE_SPEC,
                                log=lambda m: print(f"[multi] {m}", flush=True),
                                status_out=status, tests=tests, ws_root=RUN / "ws",
                                fn_name=args.fn_name)

    rec = {
        "run_dir": str(RUN), "task": str(task),
        "model": cfg.model,
        "config": str(cfg.path),
        "roles": str(cfg.roles),
        "llm_url": base_url, "max_tokens": args.max_tokens, "timeout": args.timeout,
        "fn_name": args.fn_name,
        "public": str(public) if public else None,
        "private": str(private) if private else None,
        "wall_s": round(time.time() - t0, 1),
        "calls": status.get("n_calls"),
        "finish_reason": status.get("finish_reason"),
        "truncated_calls": status.get("truncated_calls"),
        "truncated_roles": status.get("truncated_roles"),
        "compacted_handoffs": status.get("compacted_handoffs"),
        "max_revisions": status.get("max_revisions"),
        "status": status.get("status"),
        "iters": status.get("iters"),
        "revision_rounds": status.get("revision_rounds"),
        "revision_needs_work": status.get("revision_needs_work"),
        "revision_solved": status.get("revision_solved"),
        "finalize_revisions": status.get("finalize_revisions"),
        "handoff_budgets": status.get("handoff_budgets"),
        "infra_exhausted": bool(status.get("infra_fail")),
        "ws": status["ws"],
    }
    if private and private.exists():
        import grade  # optional: only used when labelled tests exist
        graded = grade.grade(status["ws"] + "/solution.py",
                             "all" if public and public.exists() else "private",
                             quiet=True, public_path=public, private_path=private,
                             fn_name=args.fn_name)
        rec.update(passed=graded["passed"], total=graded["total"],
                   first_failures=graded["failures"][:5])
    else:
        print("[solve] grading skipped: no --private file", flush=True)
    (RUN / "result.json").write_text(json.dumps(rec, indent=2))  # only file solve.py writes
    print(json.dumps(rec, indent=2), flush=True)


if __name__ == "__main__":
    main()
