"""Task spec for the local multiagent loop.

Extracted verbatim from GVS5H v2-current escalation/orchestrator.py (CODE_SPEC).
Only the fields used by multiagent.py are kept; ``critic_system`` belongs to the
single-model solver/critic ladder, which this harness does not run.
"""

CODE_SPEC = {
    "kind": "code",
    "solver_system": (
        "You are an elite competitive programmer. Solve the given problem in Python. "
        "Think carefully about algorithmic complexity and edge cases. "
        "Output EXACTLY ONE complete, self-contained Python program inside a single "
        "```python ...``` fenced block, and nothing else after it."
    ),
}
