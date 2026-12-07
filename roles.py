"""Declarative role configuration for the swarmy runner.

``roles.json`` is a JSON array. Array order is execution order within each
stage; see README.md. This module only loads, validates and renders that data.
All parsing, workspace writes and loop control stay in multiagent.py.
"""

import copy
import json
import re
from pathlib import Path

DEFAULT_PATH = Path(__file__).with_name("roles.json")
STAGES = ("bootstrap", "manage", "loop", "helper", "finalize")
BEHAVIORS = ("plan", "ideate", "manage", "implement", "summarize_context")
_PLACEHOLDER = re.compile(r"{{([A-Za-z_]+)}}")
_BUILTIN_VALUES = ("domain", "solver_system", "sections", "strict_rule")


def format_rule(first, *rest):
    others = "".join(f", then the literal line '### {r}'" for r in rest)
    code_rule = ("Do NOT solve the problem and do NOT write code -- a later worker "
                 "does that. ")
    return ("\n\nTHE FORMAT IS MANDATORY AND YOUR REPLY IS PARSED BY A PROGRAM. "
            f"Begin your reply with the literal line '### {first}'{others}. "
            "Write nothing before the first header and nothing outside these sections. "
            f"{code_rule}"
            "A reply without these exact header lines is discarded.")


def _limit_values(role):
    """Validate and stringify a role's configurable numeric limits."""
    limits = role.get("limits", {})
    if not isinstance(limits, dict):
        raise ValueError(f"role {role['id']}: limits must be an object")
    out = {}
    for key, value in limits.items():
        if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z_]+", key):
            raise ValueError(f"role {role['id']}: invalid limit name {key!r}")
        if key in _BUILTIN_VALUES:
            raise ValueError(f"role {role['id']}: limit {key!r} conflicts with a built-in placeholder")
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"role {role['id']}: limit {key!r} must be a positive integer")
        out[key] = str(value)
    return out


def context_depth(role):
    """Validate and return how many leading messages a role may reuse.

    ``depth`` counts the system message, so ``0`` means no context reuse,
    ``2`` means system plus one stable user turn, and so on. Omitting the
    ``context`` block is the same as ``depth: 0``.
    """
    context = role.get("context")
    if context is None:
        return 0
    if not isinstance(context, dict):
        raise ValueError(f"role {role['id']}: context must be an object")
    unknown = set(context) - {"depth"}
    if unknown:
        raise ValueError(f"role {role['id']}: unknown context keys {sorted(unknown)}")
    depth = context.get("depth", 0)
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < 0:
        raise ValueError(f"role {role['id']}: context.depth must be a non-negative integer")
    return depth


def _render(text, values):
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", value)
    return text


def render_system(role, spec, strict):
    """Render a role's system prompt from its declarative sections and variables."""
    sections = role.get("sections", [])
    if isinstance(sections, dict):
        sections = sections.get(spec.get("kind"), sections.get("default", []))
    section_text = "\n".join(f"### {s['name']}\n{s['body']}" for s in sections)
    strict_rule = (format_rule(*[s["name"] for s in sections])
                   if strict and role.get("strict") else "")
    values = {
        "domain": "competitive programming" if spec.get("kind") == "code" else "olympiad mathematics",
        "solver_system": spec.get("solver_system", ""),
        "strict_rule": strict_rule,
    }
    values.update(_limit_values(role))
    section_text = _render(section_text, values)
    values["sections"] = section_text
    text = _render(role["system"], values)
    unresolved = _PLACEHOLDER.findall(text)
    if unresolved:
        raise ValueError(f"role {role['id']}: unresolved placeholders {unresolved}")
    return text


class Roles:
    def __init__(self, entries, path):
        self.path = Path(path)
        self.all = entries
        self.by_id = {r["id"]: r for r in entries}

    def get(self, role_id):
        try:
            return self.by_id[role_id]
        except KeyError:
            raise ValueError(f"unknown role id: {role_id}") from None

    def first(self, behavior):
        for role in self.all:
            if role.get("behavior") == behavior and role.get("enabled", True):
                return role
        raise ValueError(f"no enabled role with behavior: {behavior}")

    def ordered(self, stage):
        return [r for r in self.all if r["stage"] == stage and r.get("enabled", True)]


def _resolve(item, by_id, seen=None):
    seen = seen or set()
    if "extends" not in item:
        return copy.deepcopy(item)
    parent_id = item["extends"]
    if parent_id in seen:
        raise ValueError(f"cyclic role inheritance: {parent_id}")
    if parent_id not in by_id:
        raise ValueError(f"role {item.get('id')} extends unknown role {parent_id}")
    parent = _resolve(by_id[parent_id], by_id, seen | {parent_id})
    parent.update(copy.deepcopy({k: v for k, v in item.items() if k != "extends"}))
    return parent


def load_roles(path=None):
    p = Path(path or DEFAULT_PATH).resolve()
    doc = json.loads(p.read_text())
    raw = doc["roles"] if isinstance(doc, dict) else doc
    if not isinstance(raw, list):
        raise ValueError(f"roles file must be a JSON array: {p}")
    by_id = {r["id"]: r for r in raw if isinstance(r, dict) and "id" in r}
    resolved = []
    for item in raw:
        role = _resolve(item, by_id)
        for key in ("id", "stage", "behavior", "system", "temperature"):
            if key not in role:
                raise ValueError(f"role missing {key}: {role}")
        if role["stage"] not in STAGES:
            raise ValueError(f"role {role['id']}: unknown stage {role['stage']}")
        if role["behavior"] not in BEHAVIORS:
            raise ValueError(f"role {role['id']}: unknown behavior {role['behavior']}")
        role.setdefault("enabled", True)
        role.setdefault("strict", False)
        role.setdefault("sections", [])
        role.setdefault("limits", {})
        _limit_values(role)
        context_depth(role)
        resolved.append(role)
    ids = [r["id"] for r in resolved]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate role ids: {ids}")
    return Roles(resolved, p)
