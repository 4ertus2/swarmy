#!/usr/bin/env python3
"""Deterministic stdin/stdout grader. No LLM judge."""
import argparse
import json
import subprocess
import sys

TIMEOUT = 5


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


def grade(solution, which="all", quiet=False, public_path=None, private_path=None):
    cases = load(which, public_path, private_path)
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
    args = ap.parse_args()
    try:
        result = grade(args.solution, args.set, public_path=args.public,
                       private_path=args.private)
    except ValueError as e:
        raise SystemExit(str(e))
    sys.exit(0 if result["passed"] == result["total"] else 1)


if __name__ == "__main__":
    main()
