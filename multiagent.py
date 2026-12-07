"""
Multi-agent collaborative solver: a primary manager plus worker subagents, coordinating over a shared workspace. 

Every role is the same model invoked in a fresh context.
"""

import os
import re
import sys
import time
import json
import hashlib
import subprocess

import config as agent_config
import roles as role_config

# Chat transport is injected by solve.py; this loop has no provider dependencies.
chat = None

CONFIG = None
ROLES = None
DEFAULT_CONFIG_PATH = agent_config.DEFAULT_PATH
DEFAULT_ROLES_PATH = role_config.DEFAULT_PATH

# Reset at the start of every solve(); surfaced in status/result metadata so a
# crop regression is visible without reading transcripts by hand.
HANDOFF = {"compacted": 0, "truncated_roles": 0}
HANDOFF_CACHE = {}
# Previous request per role, used only for context-reuse diagnostics.
_PREV_PROMPTS = {}


def configure(config_path=None, roles_path=None):
    """Load runtime config plus its roles; returns the config."""
    global CONFIG
    CONFIG = agent_config.load_config(config_path or DEFAULT_CONFIG_PATH)
    configure_roles(roles_path or CONFIG.roles)
    return CONFIG


def configure_roles(path=None):
    """Load the declarative roles file; array order defines execution order."""
    global ROLES
    ROLES = role_config.load_roles(path or DEFAULT_ROLES_PATH)
    return ROLES


def _config():
    global CONFIG
    if CONFIG is None:
        configure()
    return CONFIG


def _roles():
    global ROLES
    if ROLES is None:
        configure_roles()
    return ROLES


def _role(role_id):
    return _roles().get(role_id)


def _strict():
    strict = _config().strict_format
    if strict == "auto":
        return any(s in _config().model.lower() for s in ("muse", "glimmer"))
    return bool(strict)


def _role_system(role, spec):
    return role_config.render_system(role, spec, _strict())


# --- workspace helpers -----------------------------------------------------

def _slug(text):
    return hashlib.md5(text.encode()).hexdigest()[:12]


def _read(ws, name):
    p = os.path.join(ws, name)
    return open(p).read() if os.path.exists(p) else ""


def _write(ws, name, content):
    with open(os.path.join(ws, name), "w") as f:
        f.write(content)


def _append(ws, name, content):
    with open(os.path.join(ws, name), "a") as f:
        f.write(content)


# --- transcript logging ----------------------------------------------------
# every agent call for a problem is appended to <ws>/transcript.jsonl
def _record(ws, rec):
    with open(os.path.join(ws, "transcript.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")


def _common_leading(prev, cur):
    """Count byte-identical leading messages in two role requests."""
    n = 0
    for a, b in zip(prev or [], cur or []):
        if a.get("role") != b.get("role") or (a.get("content") or "") != (b.get("content") or ""):
            break
        n += 1
    return n


def _chat(ws, role, messages, temperature, meta=None):
    m = meta if meta is not None else {}
    reuse_key = m.get("reuse_key") or role
    common = _common_leading(_PREV_PROMPTS.get(reuse_key), messages)
    depth = m.get("context_depth", 0) or 0
    m["common_leading_messages"] = common
    m["reused_leading_messages"] = min(common, depth) if depth else 0
    _PREV_PROMPTS[reuse_key] = [
        {"role": x.get("role"), "content": x.get("content")} for x in messages]
    resp = chat(_config().model, messages, temperature=temperature, meta=m)
    _record(ws, {"t": time.time(), "role": role, "request": messages, "response": resp,
                 "reasoning": m.get("reasoning"), "thinking_blocks": m.get("thinking_blocks"),
                 # Anthropic returns a SUMMARY of the thinking; vLLM/DashScope return the real
                 # chain of thought in the same `reasoning` field. Without this flag the two are
                 # indistinguishable on disk, and any later analysis of thinking length or
                 # content would silently compare a summary against a transcript.
                 "reasoning_is_summary": m.get("reasoning_is_summary"),
                 "finish_reason": m.get("finish_reason"), "completion_tokens": m.get("completion_tokens"),
                 "prompt_tokens": m.get("prompt_tokens"), "prompt_n": m.get("prompt_n"),
                 "cache_n": m.get("cache_n"), "prompt_ms": m.get("prompt_ms"),
                 "predicted_n": m.get("predicted_n"), "predicted_ms": m.get("predicted_ms"),
                 "provider": m.get("provider"),
                 "attempts": m.get("attempts"), "discarded": m.get("discarded"),
                 "infra_exhausted": m.get("infra_exhausted"),
                 "reuse_key": reuse_key, "context_depth": depth,
                 "common_leading_messages": common,
                 "reused_leading_messages": m["reused_leading_messages"]})
    return resp


# --- parsing helpers -------------------------------------------------------

def _strip_think(text):
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _strip_code(text):
    return re.sub(r"```.*?```", "[code omitted -- approach only]", text, flags=re.DOTALL).strip()


def _complete_lines(text):
    """Drop a final line from a token-limited reply: it may be a half-sentence."""
    lines = (text or "").splitlines()
    return "\n".join(lines[:-1]).strip() if lines else ""


def _summarize_context(ws, text, purpose, limit=None):
    """Deterministic fallback: compress an oversized artifact before another role sees it.

    Only called when a handoff exceeds its budget, so the normal path pays no
    extra model call. The helper returns a bounded, self-contained summary rather
    than a head/tail excerpt with a literal omission marker.
    """
    limit = _summary_budget() if limit is None else limit
    key = (hashlib.sha256((text or "").encode()).hexdigest(), purpose, limit)
    if key in HANDOFF_CACHE:
        return HANDOFF_CACHE[key]
    role = _roles().first("summarize_context")
    sysmsg = _role_system(role, {})
    src = _strip_think(text) or text
    if len(src) > MAX_SUMMARY_INPUT_CHARS:
        lines = src.splitlines()
        half = MAX_SUMMARY_INPUT_CHARS // 2
        head = "\n".join(lines[:len(lines) // 2])[:half]
        tail = "\n".join(lines[len(lines) // 2:])[-half:]
        src = head + "\n" + tail
    s = _chat(ws, role["id"], [
        {"role": "system", "content": sysmsg},
        {"role": "user", "content": f"PURPOSE: {purpose}\n\nTEXT TO COMPRESS:\n{src}"},
    ], temperature=role["temperature"])
    out = _strip_think(s).strip() or "(context could not be compressed)"
    if len(out) > limit:
        out = _complete_lines(out) or out
    out = out[:limit]
    HANDOFF["compacted"] += 1
    HANDOFF_CACHE[key] = out
    return out


def _bounded_handoff(ws, text, limit, purpose, log=None):
    """Return text for the next role, compressing only when it is over budget.

    The summary is bounded by the same ``limit`` that triggered it; using the
    (much smaller) summarizer output limit here would silently crop a handoff
    that was only slightly over budget.
    """
    txt = text or ""
    if len(txt) <= limit:
        return txt
    if log:
        log(f"    [handoff] compacting {purpose}: {len(txt)} chars -> <={limit}")
    out = _summarize_context(ws, txt, purpose, limit)
    if log:
        log(f"    [handoff] {purpose}: now {len(out)} chars")
    return out


def _work_handoff(ws, cur, log=None):
    """Keep current solution/answer intact unless it is genuinely oversized."""
    txt = cur or ""
    if len(txt) <= MAX_WORK_HANDOFF_CHARS:
        return txt
    stripped = "\n".join(line.rstrip() for line in txt.splitlines()
                         if line.strip() and not line.lstrip().startswith("#"))
    if len(stripped) <= MAX_WORK_HANDOFF_CHARS:
        return stripped
    if log:
        log(f"    [handoff] current work too large to pass verbatim ({len(txt)} chars)")
    return _summarize_context(ws, stripped, "current solution", _summary_budget() * 2)


def _sections(text):
    out, cur, buf = {}, None, []
    for line in _strip_think(text).splitlines():
        s = line.strip()
        m = (re.match(r"^#{1,3}\s*([A-Za-z_]+)\s*$", s)
             or re.match(r"^\*\*([A-Za-z_]+)\*\*\s*:?\s*$", s)
             or re.match(r"^([A-Z_]{3,})\s*:\s*$", s))
        if m:
            if cur is not None:
                out[cur] = "\n".join(buf).strip()
            cur, buf = m.group(1).upper(), []
        else:
            buf.append(line)
    if cur is not None:
        out[cur] = "\n".join(buf).strip()
    return out


def _bullets(text):
    items = []
    for line in text.splitlines():
        m = re.match(r"^\s*(?:[-*]|\d+[.)])\s+(.*\S)", line)
        if m:
            items.append(m.group(1).strip())
    return items


def _extract_py(text):
    m = re.search(r"```(?:python)?\s*\n(.*?)```", _strip_think(text), re.DOTALL)
    return m.group(1).strip() if m else ""


def _parse_tasks(text):
    out = []
    for b in _bullets(text):
        m = re.match(r"\[\s*([a-z_ ]+?)\s*\]\s*(.*)", b, re.I)
        if m:
            raw = m.group(1).lower().replace(" ", "").replace("_", "")
            desc = m.group(2).strip()
            status = "done" if raw == "done" else ("in_progress" if raw in ("wip", "inprogress") else "pending")
        else:
            desc, status = b, "pending"
        if desc:
            out.append({"id": len(out) + 1, "desc": desc, "status": status, "result": ""})
    return out[:_config().max_tasks]


ANS_RE = re.compile(r"ANSWER:\s*\S", re.I)
# Safety ceilings and fallback budgets for artifacts that are not summarized.
MAX_ANSWER_CHARS = 20000
MAX_WORK_HANDOFF_CHARS = 24000
MAX_SUMMARY_INPUT_CHARS = 24000
MAX_SUMMARY_DIGEST_CHARS = 900

# Prompt limits are soft targets; a role may legitimately overrun them to keep
# detail. Handoffs use a headroom multiplier so the budget controls compaction
# without throwing away work that is merely a little longer than requested.
HANDOFF_HEADROOM = 3
# Fallbacks for roles that do not declare the matching limit.
MAX_PLAN_CHARS = 8000
MAX_NOTES_HANDOFF_CHARS = 10000
MAX_SUMMARY_CHARS = 600


def _role_target(role_id, key, default):
    """Read a positive-integer soft limit from a role, or return ``default``."""
    try:
        role = _roles().get(role_id)
    except ValueError:
        return default
    value = (role.get("limits") or {}).get(key)
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return default


def _plan_budget(role=None):
    """Handoff budget for plan.md, driven by the role that writes the plan."""
    if role is None:
        try:
            role = _roles().first("plan")
        except ValueError:
            role = None
    role_id = (role or {}).get("id", "primary_plan")
    return _role_target(role_id, "plan_chars", MAX_PLAN_CHARS) * HANDOFF_HEADROOM


def _notes_budget(role_id):
    """Budget for one role's rewritten notes section."""
    return _role_target(role_id, "notes_chars", MAX_NOTES_HANDOFF_CHARS) * HANDOFF_HEADROOM


def _team_notes_budget():
    """Budget for the shared notes.md, sized to its largest writer."""
    budgets = [_notes_budget(r["id"]) for r in _roles().all
               if r.get("behavior") in ("ideate", "implement") and r.get("enabled", True)]
    return max(budgets, default=MAX_NOTES_HANDOFF_CHARS)


def _summary_budget(role_id=None):
    """Output budget for a summarizer role; summaries are already compact."""
    if role_id is None:
        try:
            role_id = _roles().first("summarize_context")["id"]
        except ValueError:
            role_id = "context_summary"
    return _role_target(role_id, "summary_chars", MAX_SUMMARY_CHARS)


def _answer_budget(role):
    """Maximum whole-reply fallback accepted as a math answer."""
    return _role_target(role["id"], "reply_chars", MAX_ANSWER_CHARS)


def _issue_budget(role_id="worker"):
    """Handoff budget for the worker's own issue report across revision rounds."""
    return _role_target(role_id, "feedback_chars", 1200) * HANDOFF_HEADROOM


def _has_answer(ws, spec):
    """True if the workspace already holds a usable final artifact."""
    if spec["kind"] == "code":
        return bool(_read(ws, "solution.py").strip())
    return bool(ANS_RE.search(_read(ws, "answer.md")))


# --- roles -----------------------------------------------------------------

def _save_tasks(ws, tasks):
    _write(ws, "tasks.json", json.dumps(tasks, indent=2))


def _add_tasks(tasks, descs):
    have = {t["desc"].lower() for t in tasks}
    nid = max([t["id"] for t in tasks], default=0)
    for d in descs:
        d = d.strip()
        if d and d.lower() not in have and len(tasks) < _config().max_tasks:
            nid += 1
            tasks.append({"id": nid, "desc": d, "status": "pending", "result": ""})
            have.add(d.lower())


def _primary_plan(problem, spec, ws, log, role=None):
    role = role or _role("primary_plan")
    sys = _role_system(role, spec)
    wmeta = {}
    reply = _chat(ws, role["id"], [
        {"role": "system", "content": sys},
        {"role": "user", "content": problem},
    ], temperature=role["temperature"], meta=wmeta)
    sec = _sections(reply)
    if wmeta.get("finish_reason") == "length":
        # A half-written plan or task list is worse than no plan: later roles
        # would treat a partial sentence as an instruction. Use a safe default.
        HANDOFF["truncated_roles"] += 1
        log("    [primary] plan hit token limit; using conservative default plan")
        _write(ws, "plan.md", "Implement a complete solution from the problem statement, "
                             "then test it on the public samples.")
        tasks = []
    else:
        plan = _bounded_handoff(ws, sec.get("PLAN") or reply.strip(),
                                _plan_budget(role), "initial plan", log)
        _write(ws, "plan.md", plan)
        tasks = []
        _add_tasks(tasks, _bullets(sec.get("TASKS", "")))
    if not tasks:
        _add_tasks(tasks, ["Implement the most promising complete approach and test it."])
    log(f"    [primary] plan + {len(tasks)} initial tasks")
    return tasks


def _ideation_worker(problem, spec, ws, log, role=None):
    role = role or _role("ideation")
    sys = _role_system(role, spec)
    wmeta = {}
    reply = _chat(ws, role["id"], [
        {"role": "system", "content": sys},
        {"role": "user", "content": (
            f"PROBLEM:\n{_bounded_handoff(ws, problem, MAX_WORK_HANDOFF_CHARS, 'problem', log)}\n\n"
            f"PLAN:\n{_bounded_handoff(ws, _read(ws, 'plan.md'), _plan_budget(), 'plan', log)}"
        )},
    ], temperature=role["temperature"], meta=wmeta)
    sec = _sections(reply)
    notes = sec.get("NOTES") or reply.strip()
    proposals = []
    if wmeta.get("finish_reason") == "length":
        HANDOFF["truncated_roles"] += 1
        notes = _complete_lines(notes)
        log("    [worker:ideate] hit token limit; keeping complete lines only")
    else:
        proposals = [_strip_code(p) for p in _bullets(sec.get("NEXT", ""))]
    if not notes:
        notes = "Ideation was cut off; start with a direct implementation from the plan."
    if not proposals:
        proposals = ["Implement the simplest complete approach from the plan and test it."]
    notes = _bounded_handoff(ws, _strip_code(notes), _notes_budget(role["id"]),
                             "ideation notes", log)
    _append(ws, "notes.md", f"\n## {role['id']}\n{notes}\n")
    log(f"    [worker:ideate] proposed {len(proposals)} approaches")
    return proposals


def _primary_manage(problem, spec, ws, tasks, proposals, last_summary, log, role=None,
                    prefix=None):
    role = role or _role("primary_manage")
    kind = spec["kind"]
    cur = _work_handoff(ws, _read(ws, "solution.py" if kind == "code" else "answer.md").strip(), log)
    notes = _bounded_handoff(ws, _read(ws, "notes.md"), _team_notes_budget(),
                             "team notes", log)
    task_lines = "\n".join(
        f"- [{'done' if t['status'] == 'done' else 'todo'}] {t['desc']}" for t in tasks
    ) or "(none)"
    prop_lines = "\n".join(f"- {p}" for p in proposals) or "(none)"
    sys = _role_system(role, spec)
    stable = prefix if prefix is not None else _stable_prefix(problem, spec, ws, log)
    volatile = (
        f"CURRENT {'SOLUTION' if kind == 'code' else 'ANSWER'}:\n"
        f"{cur or '(none yet)'}\n\nNOTES:\n{notes}\n\n"
        f"CURRENT TASK LIST:\n{task_lines}\n\nLATEST WORKER RESULT: {last_summary}\n\n"
        f"PROPOSED NEW STEPS:\n{prop_lines}"
    )
    depth = role_config.context_depth(role)
    wmeta = {"reuse_key": role["id"], "context_depth": depth}
    reply = _chat(ws, role["id"],
                  _context_messages(sys, [stable], volatile, depth),
                  temperature=role["temperature"], meta=wmeta)
    if wmeta.get("finish_reason") == "length":
        # Never parse a half-written task list or a partial status line.
        HANDOFF["truncated_roles"] += 1
        log("    [primary-manage] hit token limit; keeping the existing task list")
        todo = [t for t in tasks if t["status"] != "done"]
        nxt = todo[0]["desc"] if todo else "Implement and test the full solution."
        return "continue", nxt, tasks
    sec = _sections(reply)
    curated = _parse_tasks(sec.get("TASKS", "")) or tasks
    status = "done" if sec.get("STATUS", "").strip().lower().startswith("done") else "continue"
    if status == "done" and not cur:  # invariant: can't be done with no answer produced yet
        status = "continue"
    nxt = (_bullets(sec.get("NEXT", ""))[:1] or [sec.get("NEXT", "").strip()])[0]
    nxt = re.sub(r"^[-*]\s*", "", nxt).strip()
    if status == "continue" and not nxt:  # manager wants to continue but named no task
        todo = [t for t in curated if t["status"] != "done"]
        nxt = todo[0]["desc"] if todo else ""
    if not cur and not nxt:
        status, nxt = "continue", "Implement the full working solution for the most promising approach in the notes."
    log(f"    [primary-manage] {status}" + (f", next: {nxt[:60]}" if status == "continue" else ""))
    return status, nxt, curated


def _stable_prefix(problem, spec, ws, log):
    """Stable problem+plan block, frozen once per solve.

    This block is byte-identical for the manager, the worker and finalize, so
    llama.cpp can restore their saved state whenever another role has run in
    between. Task, notes, the current solution and feedback stay out of it.
    """
    return (
        f"PROBLEM:\n{_bounded_handoff(ws, problem, MAX_WORK_HANDOFF_CHARS, 'problem', log)}\n\n"
        f"PLAN:\n{_bounded_handoff(ws, _read(ws, 'plan.md'), _plan_budget(), 'plan', log)}"
    )


def _work_cycle(ws, task, log, finalize=False):
    """Task goal plus notes snapshot, frozen for one worker revision cycle."""
    goal = (
        "Produce the DEFINITIVE final solution now, using all notes and current work."
        if finalize else f"Complete this task: {task['desc']}"
    )
    return (
        f"YOUR TASK: {_bounded_handoff(ws, goal, MAX_SUMMARY_DIGEST_CHARS, 'worker task', log)}\n\n"
        f"NOTES:\n{_bounded_handoff(ws, _read(ws, 'notes.md'), _team_notes_budget(), 'team notes', log)}"
    )


def _context_messages(sys, segments, volatile, depth):
    """Build a prompt whose first ``depth`` messages may be reused.

    ``segments`` are the stable user turns in order and ``volatile`` is the
    part that changes every round. Messages beyond the configured depth are
    folded into the volatile turn, so the longest common prefix shrinks when
    one of the stable turns changes (for example when a new task is assigned).
    """
    keep = max(0, int(depth or 0) - 1)
    stable = [s for s in segments[:keep] if s]
    merged = [s for s in segments[keep:] if s]
    if volatile:
        merged.append(volatile)
    out = [{"role": "system", "content": sys}]
    out.extend({"role": "user", "content": s} for s in stable)
    out.append({"role": "user", "content": "\n\n".join(merged)})
    return out


def _worker(problem, spec, ws, task, log, role=None, finalize=False,
            feedback=None, round_no=1, total_rounds=1, prefix=None, cycle=None):
    """Write a solution when none exists, or review and improve the current one.

    A single worker role does both jobs. With an empty workspace it writes a
    fresh solution; once a solution exists it reviews that solution, reports
    concrete defects in REVIEW, and outputs a complete improved version.

    ``prefix`` is the solve-wide problem+plan block and ``cycle`` is the task
    plus notes snapshot for this revision cycle. Both are passed in frozen so
    every round shares a byte-identical leading context; only the final
    current-work/feedback turn changes.
    """
    role = role or _role("finalize" if finalize else "worker")
    kind = spec["kind"]
    art = "solution.py" if kind == "code" else "answer.md"
    if prefix is None:
        prefix = _stable_prefix(problem, spec, ws, log)
    if cycle is None:
        cycle = _work_cycle(ws, task, log, finalize=finalize)
    cur = _work_handoff(ws, _read(ws, art), log)
    known = ""
    if (feedback or "").strip():
        known = (f"\n\nKNOWN ISSUES TO FIX (from the previous round; address every one, "
                 f"then replace the current solution with a complete improved version):\n"
                 f"{_bounded_handoff(ws, feedback, _issue_budget(role['id']), 'work issues', log)}")
    if not cur.strip():
        instruction = ("There is NO current solution. Write a complete fresh solution; "
                       "do not merely describe an approach.")
    else:
        instruction = ("There IS an intermediate solution above. First review it for "
                       "correctness and edge cases, then output a COMPLETE improved "
                       "solution. Do not leave the current solution unchanged unless it is "
                       "certainly correct.")
    suffix = (
        f"\n\nCURRENT WORK:\n{cur or '(none yet)'}\n\n"
        f"REVISION ROUND {round_no}/{total_rounds}. {instruction} "
        f"Put the concrete defects you found in REVIEW ('none' if the current work is "
        f"correct). Return STATUS 'solved' only if the solution you output is complete and "
        f"correct; otherwise return 'continue'." + known
    )
    sys = _role_system(role, spec)
    depth = role_config.context_depth(role)
    wmeta = {"reuse_key": role["id"], "context_depth": depth}
    call_id = role.get("transcript", role["id"]).format(task_id=task["id"])
    reply = _chat(ws, call_id,
                  _context_messages(sys, [prefix, cycle], suffix, depth),
                  temperature=role["temperature"], meta=wmeta)
    if depth:
        log(f"    [context:{role['id']}] round {round_no}: reused "
            f"{wmeta.get('reused_leading_messages', 0)}/{depth} leading messages, "
            f"cache {wmeta.get('cache_n')}/{wmeta.get('prompt_n')} tokens")
    sec = _sections(reply)
    truncated = wmeta.get("finish_reason") == "length"
    wrote = False
    if kind == "code":
        code = _extract_py(sec.get("CODE", "")) or _extract_py(reply)
        if code:
            _write(ws, art, code)
            wrote = True
    else:
        ans = sec.get("ANSWER", "").strip()
        if not ans and ANS_RE.search(reply) and len(reply) < _answer_budget(role):
            ans = _strip_think(reply).strip()
        if ans and (ANS_RE.search(ans) or not _read(ws, art).strip()):
            _write(ws, art, ans)
            wrote = True
    if sec.get("NOTES") and not truncated:
        notes = _bounded_handoff(ws, sec["NOTES"].strip(), _notes_budget(role["id"]),
                                 "worker notes", log)
        _write(ws, "notes.md", notes + "\n")
    nexts = [b for b in _bullets(sec.get("NEXT", "")) if b.lower() != "none"] if not truncated else []
    status = sec.get("STATUS", "continue").strip().lower()
    if truncated and not finalize:
        HANDOFF["truncated_roles"] += 1
        # The revision cycle can retry with feedback, so a separate summary call
        # is unnecessary. Keep only complete lines and bound them deterministically.
        partial = _complete_lines(sec.get("REVIEW", "")) or _complete_lines(_strip_think(reply))
        partial = partial[:MAX_SUMMARY_DIGEST_CHARS]
        summary = (f"worker EXCEEDED THE TOKEN LIMIT and was cut off before finishing task: "
                   f"{task['desc']}. No complete solution was produced -- the approach was "
                   f"too long to finish in one call, so prefer a simpler or different approach "
                   f"next." + (f" Partial review: {partial}" if partial else ""))
        issues = ("The previous attempt was cut off at the token limit. Use a simpler "
                  "approach and finish within the output budget."
                  + (f" Partial review: {partial}" if partial else ""))
        log(f"    [worker] task {task['id']} -> CUT OFF at token limit; retrying with feedback")
        return "continue", nexts, summary, wrote, False, issues
    note_bits = _bullets(sec.get("NOTES", ""))[:2]
    digest = " ".join(note_bits)
    if len(digest) > MAX_SUMMARY_DIGEST_CHARS:
        digest = _summarize_context(ws, digest, "worker notes")
    review_bits = _bullets(sec.get("REVIEW", ""))[:3] or [_complete_lines(sec.get("REVIEW", ""))]
    issues = " ".join(b for b in review_bits if b and b.lower() != "none").strip()
    summary = f"worker reported '{status}' on: {task['desc']}. {digest}"
    log(f"    [worker] task {task['id']} round {round_no}/{total_rounds} -> {status}, "
        f"+{len(nexts)} next steps")
    return status, nexts, summary, wrote, status.startswith("solved"), issues


def _run_samples(ws, tests, fn_name=None):
    code = _read(ws, "solution.py")
    if not code.strip():
        return {"ran": False}
    stdin_tests = [t for t in (tests or [])
                   if "stdin" in str(getattr(t, "testtype", "")).lower()]
    functional_tests = [t for t in (tests or [])
                        if "functional" in str(getattr(t, "testtype", "")).lower()]
    if not stdin_tests and not (functional_tests and fn_name):
        return {"ran": False}
    sol = os.path.join(ws, "solution.py")
    passed, total, fail = 0, 0, None
    for t in stdin_tests:
        inp = getattr(t, "input", "") or ""
        exp = (getattr(t, "output", "") or "").strip()
        total += 1
        try:
            r = subprocess.run([sys.executable, sol], input=inp, capture_output=True,
                               text=True, timeout=10)
            got = (r.stdout or "").strip()
            if r.returncode != 0 and not got:
                got = f"<runtime error: {(r.stderr or '')[:200]}>"
        except subprocess.TimeoutExpired:
            got = "<timed out (>10s)>"
        except Exception as e:
            got = f"<error: {e}>"
        if got == exp:
            passed += 1
        elif fail is None:
            fail = {"input": inp[:600], "expected": exp[:400], "got": got[:400]}
    if functional_tests and fn_name:
        # Only the public cases the caller supplied are visible here; private
        # tests never reach _run_samples().
        import grade
        cases = [{"name": getattr(t, "name", "?"),
                  "input": getattr(t, "input", "") or "",
                  "output": getattr(t, "output", "") or ""} for t in functional_tests]
        by_name = {c["name"]: c for c in cases}
        try:
            failures = grade.grade_functional(sol, cases, fn_name)
        except Exception as e:
            failures = [{"name": c["name"], "expected": str(c["output"])[:160],
                         "got": f"<grader error: {e}>", "stderr": ""} for c in cases]
        total += len(cases)
        if failures and failures[0].get("name") == "compile":
            # One import/compile error means every functional case failed.
            f = failures[0]
            fail = {"input": "(all functional cases)",
                    "expected": f"callable {fn_name}",
                    "got": str(f.get("got", ""))[:400]}
        else:
            passed += len(cases) - len(failures)
            if failures and fail is None:
                f = failures[0]
                case = by_name.get(f.get("name"), {})
                fail = {"input": (case.get("input") or "")[:600],
                        "expected": str(f.get("expected", ""))[:400],
                        "got": str(f.get("got", ""))[:400]}
    return {"ran": True, "passed": passed, "total": total, "fail": fail}


def _sample_feedback(res):
    if not res or not res.get("ran"):
        return ""
    if res["passed"] == res["total"]:
        return f"[SAMPLE TESTS: PASSED all {res['total']} public samples -- the solution looks correct.] "
    f = res.get("fail") or {}
    return ("[SAMPLE TESTS: FAILED -- passed {p}/{t}. The current solution is WRONG. First failing "
            "case: input={i!r} expected={e!r} got={g!r}. Fix the bug or, if this approach keeps "
            "failing, switch to a DIFFERENT approach.] ").format(
                p=res["passed"], t=res["total"], i=f.get("input", ""),
                e=f.get("expected", ""), g=f.get("got", ""))


# --- public entry point ----------------------------------------------------

def multiagent_solve(problem_text, spec, log=None, status_out=None, tests=None,
                     ws_root=None, fn_name=None):
    log = log or (lambda *a, **k: None)
    cfg = _config()
    rs = _roles()
    HANDOFF.update(compacted=0, truncated_roles=0)
    HANDOFF_CACHE.clear()
    _PREV_PROMPTS.clear()
    # The slot is reset once per solve. Every role call after this relies on
    # llama.cpp's checkpoint/host prompt cache instead of erasing in between.
    reset = getattr(chat, "reset_context", None)
    if reset is not None:
        reset()
    bootstrap = rs.ordered("bootstrap")
    managers = rs.ordered("manage")
    loop_workers = rs.ordered("loop")
    finalizers = rs.ordered("finalize")
    if not (bootstrap and managers and loop_workers and finalizers):
        raise ValueError("roles.json needs a role in each of bootstrap, manage, loop, finalize")
    revision_stats = {"rounds": 0, "needs_work": 0, "solved": 0, "finalize_revisions": 0}

    ws = os.path.join(ws_root or cfg.workspace, _slug(problem_text))
    os.makedirs(ws, exist_ok=True)
    for f in ("task.md", "notes.md", "transcript.jsonl", "plan.md",
              "solution.py", "answer.md", "tasks.json"):
        _write(ws, f, "")
    _write(ws, "task.md", problem_text)
    _record(ws, {"_meta": True, "t": time.time(), "model": cfg.model,
                 "kind": spec["kind"], "max_iters": cfg.max_iters,
                 "max_revisions": cfg.max_revisions, "problem": problem_text,
                 "config_path": str(cfg.path), "roles_path": str(rs.path),
                 "roles": [r["id"] for r in rs.all],
                 "handoff_budgets": {
                     "plan": _plan_budget(),
                     "notes": _team_notes_budget(),
                     "summary": _summary_budget(),
                     "work": MAX_WORK_HANDOFF_CHARS,
                 }})

    tasks, proposals = [], []
    for role in bootstrap:
        if role["behavior"] == "plan":
            tasks = _primary_plan(problem_text, spec, ws, log, role=role)
        elif role["behavior"] == "ideate":
            proposals.extend(_ideation_worker(problem_text, spec, ws, log, role=role))
        else:
            raise ValueError(f"bootstrap role {role['id']}: bad behavior {role['behavior']}")

    status, next_desc = "continue", ""
    # The problem+plan block is frozen once for the whole solve and shared by
    # manager, worker and finalize. Their system prompts differ, so llama.cpp
    # keeps one saved KV state per role while restoring this common prefix.
    stable = _stable_prefix(problem_text, spec, ws, log)
    for role in managers:
        status, next_desc, tasks = _primary_manage(
            problem_text, spec, ws, tasks, proposals, "ideation complete", log,
            role=role, prefix=stable)
    _save_tasks(ws, tasks)

    art_name = "solution.py" if spec["kind"] == "code" else "answer.md"
    iters, prev_desc = 0, None
    while status == "continue" and next_desc and iters < cfg.max_iters:
        if prev_desc is not None and next_desc.strip().lower() == prev_desc.strip().lower():
            log(f"    [primary] reissued the same task; no progress, stopping after {iters} iters")
            break
        prev_desc = next_desc
        iters += 1
        task = {"id": iters, "desc": next_desc, "status": "in_progress", "result": ""}
        feedback, approved, solved = "", False, False
        summary, res = "", None
        # One worker role runs up to max_revisions rounds on this task: the
        # first round writes (or rewrites) a solution, later rounds review and
        # improve it. The stable block and this cycle's task/notes snapshot are
        # frozen, so a revise round drops the stale solution while reusing the
        # full leading context; a new task drops only the cycle snapshot.
        cycle = _work_cycle(ws, task, log)
        for round_no in range(1, cfg.max_revisions + 1):
            nexts, summaries, wrote = [], [], False
            solved, issues = False, ""
            revision_stats["rounds"] += 1
            for role in loop_workers:
                _, these_nexts, worker_summary, did_write, did_solve, work_issues = _worker(
                    problem_text, spec, ws, task, log, role=role,
                    feedback=feedback, round_no=round_no,
                    total_rounds=cfg.max_revisions, prefix=stable, cycle=cycle)
                for n in these_nexts:
                    if n not in nexts:
                        nexts.append(n)
                summaries.append(worker_summary)
                wrote = wrote or did_write
                solved = solved or did_solve
                if work_issues:
                    issues = (issues + "\n" + work_issues).strip()
            summary = _bounded_handoff(ws, "\n".join(summaries),
                                       MAX_SUMMARY_DIGEST_CHARS * 2, "worker results", log)
            res = None
            if (spec["kind"] == "code" and tests
                    and _read(ws, "solution.py").strip()):
                res = _run_samples(ws, tests, fn_name)
                if res.get("ran"):
                    summary = _sample_feedback(res) + summary
                    log(f"    [samples] {res['passed']}/{res['total']} public tests passed")
            has_art = bool(_read(ws, art_name).strip())
            samples_ok = not (res and res.get("ran") and res["passed"] < res["total"])
            approved = solved and has_art and samples_ok
            if approved:
                revision_stats["solved"] += 1
                log(f"    [worker] task {task['id']} solved after {round_no} round(s)")
                break
            revision_stats["needs_work"] += 1
            feedback = issues
            if not samples_ok:
                feedback = (_sample_feedback(res) + feedback).strip()
            if not feedback:
                feedback = ("The worker did not mark the current work solved; review it "
                            "again and fix any remaining correctness or edge-case problems.")
        verdict_line = ("worker solved the current work" if approved
                        else "worker did NOT mark the current work solved. Issues: "
                             + (feedback or "(none stated)"))
        summary = f"[WORK: {verdict_line}] " + summary
        for role in managers:
            status, next_desc, tasks = _primary_manage(
                problem_text, spec, ws, tasks, nexts, summary, log,
                role=role, prefix=stable)
        samples_ok = not (res and res.get("ran") and res["passed"] < res["total"])
        if status == "done" and not approved:
            status = "continue"
            if not next_desc:
                next_desc = (feedback or
                             "Revise the solution to address the remaining issues.")
            log("    [primary-manage] overriding 'done' -- worker did not mark the work solved")
        if status == "done" and not samples_ok:
            status = "continue"
            if not next_desc:
                next_desc = "The solution fails the public sample tests; fix it or try a different approach."
            log("    [primary-manage] overriding 'done' -- sample tests still failing")
        _save_tasks(ws, tasks)

    # Always produce a definitive final artifact, then let the worker review
    # and revise it. For code we use the public samples as the gate; for math
    # we use the worker's own solved verdict. Both are bounded by max_revisions.
    pre_art = _read(ws, art_name)
    pre_res = None
    if spec["kind"] == "code" and tests and pre_art.strip():
        pre_res = _run_samples(ws, tests, fn_name)
    final_task = {"id": 0, "desc": "finalize"}
    final_cycle = _work_cycle(ws, final_task, log, finalize=True)

    def _finalize_round(round_no, feedback=""):
        solved_any, issues = False, ""
        for role in finalizers:
            _, _, _, _, did_solve, work_issues = _worker(
                problem_text, spec, ws, final_task, log, role=role, finalize=True,
                feedback=feedback, round_no=round_no,
                total_rounds=cfg.max_revisions + 1,
                prefix=stable, cycle=final_cycle)
            solved_any = solved_any or did_solve
            if work_issues:
                issues = (issues + "\n" + work_issues).strip()
        return solved_any, issues

    final_solved, final_issues = _finalize_round(1)
    for eval_round in range(1, cfg.max_revisions + 2):
        res = None
        if spec["kind"] == "code" and tests and _read(ws, "solution.py").strip():
            res = _run_samples(ws, tests, fn_name)
        samples_ok = not (res and res.get("ran") and res["passed"] < res["total"])
        if spec["kind"] == "code" and tests:
            ok = bool(res and res.get("ran")) and samples_ok
        else:
            ok = final_solved
        if ok:
            if eval_round > 1:
                log(f"    [finalize] accepted after {eval_round - 1} revision round(s)")
            break
        feedback = ""
        if not samples_ok:
            feedback = _sample_feedback(res)
        feedback = (feedback + "\n" + final_issues).strip()
        if not feedback:
            feedback = "Review the current final solution again and fix any remaining defects."
        if eval_round > cfg.max_revisions:
            log("    [finalize] revision budget exhausted; keeping the revised artifact")
            break
        log(f"    [finalize] revision round {eval_round + 1}/{cfg.max_revisions + 1}")
        revision_stats["finalize_revisions"] += 1
        final_solved, final_issues = _finalize_round(eval_round + 1, feedback)
    # A finalize rewrite must not lose an artifact that already passed every
    # public sample; restore the pre-finalize version if it regressed.
    if (spec["kind"] == "code" and pre_res and pre_res.get("ran")
            and pre_res["passed"] == pre_res["total"] and pre_art.strip()):
        post_res = _run_samples(ws, tests, fn_name)
        if not post_res.get("ran") or post_res["passed"] < post_res["total"]:
            _write(ws, "solution.py", pre_art)
            log("    [finalize] restored the pre-finalize solution (public samples regressed)")

    if status_out is not None:
        status_out["ws"] = ws
        recs = []
        for ln in open(os.path.join(ws, "transcript.jsonl")):
            r = json.loads(ln)
            if not r.get("_meta"):
                recs.append(r)
        status_out["finish_reason"] = recs[-1].get("finish_reason") if recs else None
        status_out["truncated_calls"] = sum(1 for r in recs if r.get("finish_reason") == "length")
        status_out["truncated_roles"] = HANDOFF["truncated_roles"]
        status_out["compacted_handoffs"] = HANDOFF["compacted"]
        status_out["max_revisions"] = cfg.max_revisions
        status_out["status"] = status
        status_out["iters"] = iters
        status_out["revision_rounds"] = revision_stats["rounds"]
        status_out["revision_needs_work"] = revision_stats["needs_work"]
        status_out["revision_solved"] = revision_stats["solved"]
        status_out["finalize_revisions"] = revision_stats["finalize_revisions"]
        status_out["handoff_budgets"] = {
            "plan": _plan_budget(),
            "notes": _team_notes_budget(),
            "summary": _summary_budget(),
            "work": MAX_WORK_HANDOFF_CHARS,
        }
        status_out["n_calls"] = len(recs)
        final_empty = (not _read(ws, "solution.py").strip() if spec["kind"] == "code"
                       else not ANS_RE.search(_read(ws, "answer.md")))
        if final_empty and any(r.get("infra_exhausted") for r in recs):
            status_out["infra_fail"] = True

    if spec["kind"] == "code":
        code = _read(ws, "solution.py")
        return f"```python\n{code}\n```" if code else ""
    return _read(ws, "answer.md")


def single_solve(problem_text, spec, log=None, status_out=None, tests=None, ws_root=None):
    log = log or (lambda *a, **k: None)
    cfg = _config()
    _PREV_PROMPTS.clear()
    reset = getattr(chat, "reset_context", None)
    if reset is not None:
        reset()
    ws = os.path.join(ws_root or cfg.workspace, _slug(problem_text))
    os.makedirs(ws, exist_ok=True)
    _write(ws, "task.md", problem_text)
    _write(ws, "transcript.jsonl", "")
    _record(ws, {"_meta": True, "t": time.time(), "model": cfg.model,
                 "kind": spec["kind"], "engine": "single", "problem": problem_text,
                 "config_path": str(cfg.path)})
    meta = {}
    answer = _chat(ws, "single", [
        {"role": "system", "content": spec["solver_system"]},
        {"role": "user", "content": problem_text},
    ], temperature=0.2, meta=meta)
    if status_out is not None:
        status_out.update(meta)
        status_out["ws"] = ws
    log(f"    [single] {len(answer)} chars  finish={meta.get('finish_reason')}")
    return answer
