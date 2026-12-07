"""Configuration loader for the swarmy multi-agent runner.

``multiagent.json`` holds the non-role settings that used to come from
``MULTIAGENT_*`` environment variables. Relative paths are resolved against the
config file's directory so the runner does not depend on the current cwd.
"""

import json
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PATH = Path(__file__).with_name("multiagent.json")
DEFAULT_MAX_REVISIONS = 2
REQUIRED = ("model", "max_iters", "strict_format", "max_tasks", "workspace", "roles")


@dataclass
class AgentConfig:
    path: Path
    model: str
    max_iters: int
    strict_format: object  # bool, or "auto" for model-name detection
    max_tasks: int
    max_revisions: int
    workspace: Path
    roles: Path


def _resolve_path(value, base):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"path must be a non-empty string, got {value!r}")
    p = Path(value).expanduser()
    return (p if p.is_absolute() else base / p).resolve()


def _positive_int(doc, name):
    value = doc[name]
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _strict_format(value):
    if isinstance(value, bool) or value == "auto":
        return value
    if value in ("1", "0"):
        return value == "1"
    raise ValueError(f"strict_format must be true, false, or 'auto', got {value!r}")


def load_config(path=None):
    p = Path(path or DEFAULT_PATH).resolve()
    doc = json.loads(p.read_text())
    if not isinstance(doc, dict):
        raise ValueError(f"config file must be a JSON object: {p}")
    missing = [key for key in REQUIRED if key not in doc]
    if missing:
        raise ValueError(f"config missing {missing}: {p}")
    if not isinstance(doc["model"], str) or not doc["model"].strip():
        raise ValueError("model must be a non-empty string")
    return AgentConfig(
        path=p,
        model=doc["model"],
        max_iters=_positive_int(doc, "max_iters"),
        strict_format=_strict_format(doc["strict_format"]),
        max_tasks=_positive_int(doc, "max_tasks"),
        max_revisions=(_positive_int(doc, "max_revisions")
                       if "max_revisions" in doc else DEFAULT_MAX_REVISIONS),
        workspace=_resolve_path(doc["workspace"], p.parent),
        roles=_resolve_path(doc["roles"], p.parent),
    )
