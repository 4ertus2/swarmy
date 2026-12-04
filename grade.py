#!/usr/bin/env python3
"""Deterministic stdin/stdout grader. No LLM judge."""
import argparse
import contextlib
import io
import json
import signal
import subprocess
import sys
import types
from pathlib import Path

TIMEOUT = 5

# Same imports LCB's testing_util.py injects before calling a LeetCode-style solution.
IMPORT_STRING = """from string import *
from re import *
from datetime import *
from collections import *
from heapq import *
from bisect import *
from copy import *
from math import *
from random import *
from statistics import *
from itertools import *
from functools import *
from operator import *
from io import *
from sys import *
from json import *
from builtins import *
from typing import *
import string, re, datetime, collections, heapq, bisect, copy, math, random
import statistics, itertools, functools, operator, io, sys, json
sys.setrecursionlimit(50000)
"""


def _with_timeout(fn, seconds):
    """Run fn() on the main thread with a hard wall-clock limit."""
    def handler(_signum, _frame):
        raise TimeoutError(f"timeout >{seconds}s")

    previous = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return fn()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def load(which, public_path=None, private_path=None):
    out = []
    if which in ("public", "all"):
        if not public_path:
            raise ValueError("public_path is required for public/all grading")
        with open(public_path) as f:
            out += json.load(f)
    if which in ("private", "all"):
        if not private_path:
            raise ValueError("private_path is required for private/all grading")
        with open(private_path) as f:
            out += [json.loads(line) for line in f if line.strip()]
    return out


def run_one(solution, case):
    try:
        r = subprocess.run([sys.executable, solution], input=case["input"],
                           capture_output=True, text=True, timeout=TIMEOUT)
        got = r.stdout.strip()
        err = r.stderr.strip()[:200]
        if r.returncode != 0 and not got:
            got = f"<rc={r.returncode}: {err}>"
    except subprocess.TimeoutExpired:
        got, err = f"<timeout >{TIMEOUT}s>", ""
    return got == case["output"].strip(), got, err


def grade_functional(solution, cases, fn_name):
    """LCB call-based grading: parse JSON args, call Solution.<fn_name>, compare objects."""
    namespace = {}
    code = IMPORT_STRING + "\n\n" + Path(solution).read_text()
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            _with_timeout(lambda: exec(code, namespace), 10)
        obj = namespace["Solution"]() if "Solution" in namespace else types.SimpleNamespace(**namespace)
        method = getattr(obj, fn_name)
        if not callable(method):
            raise TypeError(f"{fn_name} is not callable")
    except Exception as exc:
        return [{"name": "compile", "expected": f"callable {fn_name}",
                 "got": repr(exc)[:200], "stderr": buf.getvalue().strip()[:200]}]

    failures = []
    for case in cases:
        try:
            args = [json.loads(line) for line in str(case["input"]).split("\n") if line.strip()]
            expected = json.loads(case["output"])
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                got = _with_timeout(lambda: method(*args), TIMEOUT)
            if isinstance(got, tuple):
                got = list(got)
            if got != expected:
                failures.append({"name": case.get("name", "?"),
                                 "expected": str(expected)[:160], "got": repr(got)[:160],
                                 "stderr": err.getvalue().strip()[:200]})
        except Exception as exc:
            failures.append({"name": case.get("name", "?"), "expected": case["output"].strip()[:160],
                             "got": f"<{type(exc).__name__}: {exc}>"[:160], "stderr": ""})
    return failures


def grade(solution, which="all", quiet=False, public_path=None, private_path=None, fn_name=None):
    cases = load(which, public_path, private_path)
    if fn_name:
        failures = grade_functional(solution, cases, fn_name)
        # A solution that cannot be imported at all is a total failure, not
        # "all but one case": functional tasks have no per-case output to salvage.
        if failures and failures[0].get("name") == "compile":
            compile_failure = failures[0]
            failures = [{"name": case.get("name", "?"),
                         "expected": str(case.get("output", "")).strip()[:160],
                         "got": "<compile failure>",
                         "stderr": compile_failure.get("stderr", "")[:200]}
                        for case in cases]
    else:
        failures = []
        for case in cases:
            ok, got, err = run_one(solution, case)
            if not ok:
                failures.append({"name": case.get("name", "?"), "expected": case["output"].strip(),
                                 "got": got[:160], "stderr": err})
    result = {"solution": solution, "set": which, "total": len(cases),
              "passed": len(cases) - len(failures), "failures": failures}
    if not quiet:
        print(json.dumps(result, indent=2))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("solution")
    ap.add_argument("--set", choices=("public", "private", "all"), default="all")
    ap.add_argument("--public", help="path to public cases JSON")
    ap.add_argument("--private", help="path to private cases JSONL")
    ap.add_argument("--fn-name", help="call-based grader method (functional LCB tasks)")
    args = ap.parse_args()
    try:
        result = grade(args.solution, args.set, public_path=args.public,
                       private_path=args.private, fn_name=args.fn_name)
    except ValueError as e:
        raise SystemExit(str(e))
    sys.exit(0 if result["passed"] == result["total"] else 1)


if __name__ == "__main__":
    main()
