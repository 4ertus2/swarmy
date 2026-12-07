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
MODE = "happy"


def new_state():
    return {"manager": 0, "worker": 0, "resets": 0, "worker_calls": [],
            "finalize_calls": [], "manager_calls": []}


state = new_state()


def fake_chat(_model, messages, temperature=0.0, meta=None):
    sysmsg = messages[0]["content"]
    full = "\n".join(m["content"] for m in messages)
    call = {"messages": [dict(m) for m in messages], "meta": dict(meta or {})}
    if meta is not None:
        meta["finish_reason"] = "stop"
        meta["completion_tokens"] = 1
    if "FIRST WORKER" in sysmsg:
        return "### NOTES\nAdd the two numbers.\n### NEXT\n- call add"
    if "PRIMARY orchestrator and manager" in sysmsg:
        state["manager"] += 1
        state["manager_calls"].append(call)
        if state["manager"] == 1:
            return ("### STATUS\ncontinue\n### NEXT\nImplement add\n"
                    "### TASKS\n- [todo] Implement add")
        return ("### STATUS\ndone\n### NEXT\n\n"
                "### TASKS\n- [done] Implement add")
    if "PRIMARY orchestrator (manager)" in sysmsg:
        return "### PLAN\nImplement add.\n### TASKS\n- Implement add"
    if "WORKER" in sysmsg:
        state["worker"] += 1
        finalize = "DEFINITIVE final solution" in full
        (state["finalize_calls"] if finalize else state["worker_calls"]).append(call)
        if MODE == "never_solved":
            return (f"### CODE\n```python\n{WRONG}```\n### NOTES\n- add\n"
                    "### NEXT\nnone\n### REVIEW\nStill subtracts.\n"
                    "### STATUS\ncontinue")
        if finalize:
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
    raise AssertionError(f"unexpected role system: {sysmsg[:120]}")


fake_chat.reset_context = lambda: state.__setitem__("resets", state["resets"] + 1)


def run(tmp, tests, logs=None):
    status = {}
    out = multiagent.multiagent_solve(
        "TEST PROBLEM add two ints", CODE_SPEC,
        log=(logs.append if logs is not None else None),
        status_out=status, tests=tests, ws_root=tmp / "ws", fn_name="add")
    return status, out, Path(status["ws"])


def roles_meta():
    return {r["id"]: r for r in multiagent._roles().all}


def main():
    global MODE, state
    (ROOT / ".cache").mkdir(exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="worker-cycle-", dir=ROOT / ".cache"))
    try:
        multiagent.chat = fake_chat
        cfg = multiagent.configure()
        assert cfg.max_revisions == 2, cfg.max_revisions
        assert "review" not in {r["stage"] for r in multiagent._roles().all}
        roles = roles_meta()
        assert "cutoff_summary" not in roles
        assert roles["primary_manage"].get("context") == {"depth": 2}
        assert roles["worker"].get("context") == {"depth": 3}
        assert roles["finalize"].get("context") == {"depth": 3}
        assert "context" not in roles["primary_plan"]

        private = tmp / "private.jsonl"
        private.write_text(json.dumps({"name": "p", "input": "0\n0", "output": SECRET}) + "\n")
        tests = [
            SimpleNamespace(name="a", testtype="functional", input="1\n2", output="3"),
            SimpleNamespace(name="b", testtype="functional", input="4\n5", output="9"),
        ]

        status, out, ws = run(tmp, tests)
        sol = (ws / "solution.py").read_text()
        transcript = (ws / "transcript.jsonl").read_text()

        # The slot is reset once at solve start; no role call erases it.
        assert state["resets"] == 1, state["resets"]

        # Worker layout: system + frozen problem/plan + frozen task/notes +
        # volatile current work. Round 2 reuses all three leading messages.
        wc = state["worker_calls"]
        assert len(wc) == 2, len(wc)
        assert [m["role"] for m in wc[0]["messages"]] == ["system", "user", "user", "user"]
        assert [m["role"] for m in wc[1]["messages"]] == ["system", "user", "user", "user"]
        assert wc[0]["messages"][1]["content"] == wc[1]["messages"][1]["content"]
        assert wc[0]["messages"][2]["content"] == wc[1]["messages"][2]["content"]
        assert wc[0]["messages"][3]["content"] != wc[1]["messages"][3]["content"]
        assert "PROBLEM:" in wc[0]["messages"][1]["content"]
        assert "PLAN:" in wc[0]["messages"][1]["content"]
        assert "YOUR TASK:" in wc[0]["messages"][2]["content"]
        assert "NOTES:" in wc[0]["messages"][2]["content"]
        assert "There is NO current solution" in wc[0]["messages"][3]["content"]
        assert "There IS an intermediate solution" in wc[1]["messages"][3]["content"]
        assert "KNOWN ISSUES TO FIX" in wc[1]["messages"][3]["content"]
        assert wc[0]["meta"]["context_depth"] == 3
        assert wc[0]["meta"]["common_leading_messages"] == 0
        assert wc[1]["meta"]["common_leading_messages"] == 3

        # Manager layout: system + shared problem/plan + volatile progress.
        mc = state["manager_calls"]
        assert len(mc) == 2, len(mc)
        assert [m["role"] for m in mc[0]["messages"]] == ["system", "user", "user"]
        assert mc[0]["messages"][1]["content"] == mc[1]["messages"][1]["content"]
        assert mc[0]["messages"][1]["content"] == wc[0]["messages"][1]["content"]
        assert mc[0]["messages"][2]["content"] != mc[1]["messages"][2]["content"]
        assert mc[0]["meta"]["context_depth"] == 2
        assert mc[0]["meta"]["common_leading_messages"] == 0
        assert mc[1]["meta"]["common_leading_messages"] == 2

        # Finalize shares the worker's system and problem/plan block, but has
        # its own task/notes cycle and therefore a fresh reuse sequence.
        fc = state["finalize_calls"]
        assert len(fc) == 1, len(fc)
        assert [m["role"] for m in fc[0]["messages"]] == ["system", "user", "user", "user"]
        assert fc[0]["messages"][1]["content"] == wc[0]["messages"][1]["content"]
        assert fc[0]["messages"][2]["content"] != wc[0]["messages"][2]["content"]
        assert "DEFINITIVE" in fc[0]["messages"][2]["content"]
        assert fc[0]["meta"]["context_depth"] == 3
        assert fc[0]["meta"]["common_leading_messages"] == 0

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
        # per-task and finalize revision budgets must be respected. The second
        # manager-assigned task also shows the general-cycle reuse depth (2)
        # versus the in-cycle depth (3).
        MODE = "never_solved"
        state = new_state()
        tmp2 = Path(tempfile.mkdtemp(prefix="worker-cycle-reject-", dir=ROOT / ".cache"))
        try:
            logs = []
            status2, _, _ = run(tmp2, tests, logs)
            assert state["resets"] == 1, state["resets"]

            wc = state["worker_calls"]
            assert len(wc) == 4, len(wc)
            assert wc[0]["messages"][1]["content"] == wc[1]["messages"][1]["content"]
            assert wc[0]["messages"][2]["content"] == wc[1]["messages"][2]["content"]
            assert wc[1]["meta"]["common_leading_messages"] == 3
            assert wc[1]["messages"][1]["content"] == wc[2]["messages"][1]["content"]
            assert wc[1]["messages"][2]["content"] != wc[2]["messages"][2]["content"]
            assert wc[2]["meta"]["common_leading_messages"] == 2
            assert wc[3]["meta"]["common_leading_messages"] == 3

            mc = state["manager_calls"]
            assert len(mc) == 3, len(mc)
            assert [m["meta"]["common_leading_messages"] for m in mc] == [0, 2, 2]

            fc = state["finalize_calls"]
            assert len(fc) == 3, len(fc)
            assert [m["meta"]["common_leading_messages"] for m in fc] == [0, 3, 3]
            assert fc[0]["messages"][1]["content"] == wc[0]["messages"][1]["content"]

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
