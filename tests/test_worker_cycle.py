#!/usr/bin/env python3
"""Fake-chat end-to-end check for the manager/worker revision cycle."""
import json
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

import multiagent  # noqa: E402
from spec import CODE_SPEC  # noqa: E402

WRONG = "class Solution:\n    def add(self, a, b):\n        return a - b\n"
RIGHT = "class Solution:\n    def add(self, a, b):\n        return a + b\n"
SECRET = "PRIVATE_ORACLE_SECRET_4f9a"

state = {"manager": 0, "worker": 0, "worker_prompts": [], "worker_prefixes": [],
         "worker_suffixes": [], "worker_layouts": [], "keep_context": []}
MODE = "happy"


def fake_chat(_model, messages, temperature=0.0, meta=None):
    sysmsg = messages[0]["content"]
    user = messages[-1]["content"]
    full = "\n".join(m["content"] for m in messages)
    if meta is not None:
        meta["finish_reason"] = "stop"
        meta["completion_tokens"] = 1
    if "FIRST WORKER" in sysmsg:
        return "### NOTES\nAdd the two numbers.\n### NEXT\n- call add"
    if "PRIMARY orchestrator and manager" in sysmsg and "CURRENT TASK LIST" in user:
        state["manager"] += 1
        if state["manager"] == 1:
            return ("### STATUS\ncontinue\n### NEXT\nImplement add\n"
                    "### TASKS\n- [todo] Implement add")
        return ("### STATUS\ndone\n### NEXT\n\n"
                "### TASKS\n- [done] Implement add")
    if "PRIMARY orchestrator (manager)" in sysmsg:
        return "### PLAN\nImplement add.\n### TASKS\n- Implement add"
    if "WORKER" in sysmsg:
        state["worker"] += 1
        state["worker_prompts"].append(user)
        state["worker_prefixes"].append(messages[1]["content"] if len(messages) > 2 else "")
        state["worker_suffixes"].append(user)
        state["worker_layouts"].append([m["role"] for m in messages])
        state["keep_context"].append(bool((meta or {}).get("keep_context")))
        if MODE == "never_solved":
            return (f"### CODE\n```python\n{WRONG}```\n### NOTES\n- add\n"
                    "### NEXT\nnone\n### REVIEW\nStill subtracts.\n"
                    "### STATUS\ncontinue")
        if "DEFINITIVE" in full:
            code = RIGHT
        elif "There is NO current solution" in full:
            code = WRONG
        else:
            code = RIGHT
        return (f"### CODE\n```python\n{code}```\n### NOTES\n- add\n"
                "### NEXT\nnone\n### REVIEW\nthe first version subtracted\n"
                "### STATUS\nsolved")
    if "compress oversized context" in sysmsg:
        return "summary"
    if "CUT OFF" in sysmsg:
        return "summary"
    raise AssertionError(f"unexpected role system: {sysmsg[:120]}")


def run(tmp, tests, logs=None):
    global WS
    WS = tmp / "ws"
    status = {}
    out = multiagent.multiagent_solve(
        "TEST PROBLEM add two ints", CODE_SPEC,
        log=(logs.append if logs is not None else None),
        status_out=status, tests=tests, ws_root=WS, fn_name="add")
    return status, out, Path(status["ws"])


def main():
    global MODE, state
    (ROOT / ".cache").mkdir(exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="worker-cycle-", dir=ROOT / ".cache"))
    try:
        multiagent.chat = fake_chat
        cfg = multiagent.configure()
        assert cfg.max_revisions == 2, cfg.max_revisions
        assert "review" not in {r["stage"] for r in multiagent._roles().all}
        private = tmp / "private.jsonl"
        private.write_text(json.dumps({"name": "p", "input": "0\n0", "output": SECRET}) + "\n")
        tests = [
            SimpleNamespace(name="a", testtype="functional", input="1\n2", output="3"),
            SimpleNamespace(name="b", testtype="functional", input="4\n5", output="9"),
        ]

        status, out, ws = run(tmp, tests)
        sol = (ws / "solution.py").read_text()
        transcript = (ws / "transcript.jsonl").read_text()

        # First round wrote because there was no solution; second round reviewed
        # and improved it. The prefix is its own user turn and is identical
        # across rounds, so llama.cpp can checkpoint at the suffix boundary.
        assert state["worker_layouts"][0] == ["system", "user", "user"]
        assert state["worker_layouts"][1] == ["system", "user", "user"]
        assert state["worker_prefixes"][0] == state["worker_prefixes"][1]
        assert state["worker_suffixes"][0] != state["worker_suffixes"][1]
        assert "There is NO current solution" in state["worker_suffixes"][0]
        assert "There IS an intermediate solution" in state["worker_suffixes"][1]
        assert "KNOWN ISSUES TO FIX" in state["worker_suffixes"][1]
        assert state["keep_context"][0] is False
        assert state["keep_context"][1] is True

        assert sol.strip() == RIGHT.strip(), sol
        assert status["max_revisions"] == 2
        assert status["revision_rounds"] == 2, status["revision_rounds"]
        assert status["revision_needs_work"] == 1, status["revision_needs_work"]
        assert status["revision_solved"] == 1, status["revision_solved"]
        assert status["finalize_revisions"] == 0, status["finalize_revisions"]
        assert status["status"] == "done", status["status"]
        assert not (ws / "review.md").exists()
        assert "middle omitted" not in transcript.lower()
        assert SECRET not in transcript
        assert multiagent._run_samples(str(ws), tests, "add")["passed"] == 2
        assert "```python" in out
        print("PASS worker write/improve cycle")
        print(json.dumps({k: status[k] for k in (
            "revision_rounds", "revision_needs_work", "revision_solved",
            "finalize_revisions")}))

        # Hard-block scenario: the worker never marks the work solved and the
        # samples keep failing; a manager 'done' must be overridden and both the
        # per-task and finalize revision budgets must be respected.
        MODE = "never_solved"
        state = {"manager": 0, "worker": 0, "worker_prompts": [], "worker_prefixes": [],
                 "worker_suffixes": [], "worker_layouts": [], "keep_context": []}
        tmp2 = Path(tempfile.mkdtemp(prefix="worker-cycle-reject-", dir=ROOT / ".cache"))
        try:
            logs = []
            status2, _, _ = run(tmp2, tests, logs)
            assert status2["status"] == "continue", status2["status"]
            assert status2["iters"] == 2, status2["iters"]
            assert status2["revision_rounds"] == 4, status2["revision_rounds"]
            assert status2["revision_needs_work"] == 4, status2["revision_needs_work"]
            assert status2["revision_solved"] == 0, status2["revision_solved"]
            assert status2["finalize_revisions"] == 2, status2["finalize_revisions"]
            assert any("overriding 'done' -- worker did not mark the work solved" in m
                       for m in logs), logs
            print("PASS worker hard-block")
            print(json.dumps({k: status2[k] for k in (
                "status", "iters", "revision_rounds", "revision_needs_work",
                "revision_solved", "finalize_revisions")}))
        finally:
            shutil.rmtree(tmp2, ignore_errors=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
