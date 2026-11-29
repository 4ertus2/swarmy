#!/usr/bin/env python3
"""Cheap liveness/OOM monitor. No model calls: /health, /metrics, /slots, /proc, cgroup, files."""
import argparse
import glob
import json
import os
import time
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
SERVER_RUN = os.path.join(ROOT, "run")  # legacy dir; holds server.pid
RUN = (os.environ.get("RUN_DIR") or
       (sorted(glob.glob(os.path.join(ROOT, "run-*"))) or [SERVER_RUN])[-1])
STATUS = os.path.join(RUN, "status.jsonl")
BASE = os.environ.get("LLM_URL", "http://127.0.0.1:9931").rstrip("/")


def get(path, timeout=5):
    with urllib.request.urlopen(urllib.request.Request(BASE + path), timeout=timeout) as r:
        return r.read().decode()


def metrics():
    out = {}
    try:
        for line in get("/metrics").splitlines():
            if line.startswith("#") or " " not in line:
                continue
            key, value = line.rsplit(" ", 1)
            try:
                out[key] = float(value)
            except ValueError:
                pass
    except Exception:
        pass
    return out


def pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except Exception:
        return False


def proc_stats(pid):
    out = {"cpu_s": 0.0, "rss_b": 0}
    try:
        parts = open(f"/proc/{pid}/stat").read().rsplit(") ", 1)[1].split()
        ticks = os.sysconf("SC_CLK_TCK")
        out["cpu_s"] = (int(parts[11]) + int(parts[12])) / ticks  # utime + stime
        for line in open(f"/proc/{pid}/status"):
            if line.startswith("VmRSS:"):
                out["rss_b"] = int(line.split()[1]) * 1024
                break
    except Exception:
        pass
    return out


def cgroup():
    out = {"current": None, "max": None, "oom_kill": 0}
    base = "/sys/fs/cgroup"
    try:
        line = next(x for x in open("/proc/self/cgroup") if x.startswith("0::"))
        parts = line.strip().split("::", 1)[1].strip("/").split("/")
    except Exception:
        parts = []

    def read(name):
        for i in range(len(parts), -1, -1):
            p = os.path.join(base, *parts[:i], name)
            if os.path.exists(p):
                return open(p).read().strip()
        return None

    try:
        cur = read("memory.current")
        if cur is not None:
            out["current"] = int(cur)
        mx = read("memory.max")
        if mx is not None and mx != "max":
            out["max"] = int(mx)
        ev = read("memory.events") or ""
        for line in ev.splitlines():
            if line.startswith("oom_kill "):
                out["oom_kill"] = int(line.split()[1])
    except Exception:
        pass
    if out["current"] is None:
        try:
            mem = {}
            for line in open("/proc/meminfo"):
                k, v = line.split(":")[0], line.split()[1]
                mem[k] = int(v) * 1024
            out["current"] = mem["MemTotal"] - mem["MemAvailable"]
            out["max"] = mem["MemTotal"]
        except Exception:
            pass
    return out


def progress():
    total, newest = 0, 0.0
    for p in glob.glob(os.path.join(RUN, "ws", "*", "transcript.jsonl")):
        try:
            with open(p) as f:
                total += sum(1 for _ in f)
            newest = max(newest, os.path.getmtime(p))
        except Exception:
            pass
    return total, newest


def slot_state():
    try:
        slots = json.loads(get("/slots"))
        if isinstance(slots, list) and slots:
            s = slots[0]
            return f"slot={s.get('id')} busy={s.get('is_processing')} spec={s.get('speculative')}"
    except Exception:
        pass
    return "slot=?"


def human(n):
    if n is None:
        return "?"
    for unit in ("B", "K", "M", "G", "T"):
        if abs(n) < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}P"


def tick(prev, interval, arm):
    m = metrics()
    c = cgroup()
    pid = None
    try:
        pid = int(open(os.path.join(SERVER_RUN, "server.pid")).read().strip())
    except Exception:
        pass
    p = proc_stats(pid) if pid and pid_alive(pid) else {"cpu_s": 0.0, "rss_b": 0}
    ntok = m.get("llamacpp:tokens_predicted_total", 0)
    dtok = max(0.0, ntok - prev["ntok"])
    dcpu = max(0.0, p["cpu_s"] - prev["cpu_s"])
    nlines, newest = progress()
    dprog = nlines > prev["nlines"] or newest > prev["newest"] + 0.1
    oom = c["oom_kill"] > prev["oom_kill"]
    dead = pid is None or not pid_alive(pid)
    stall_s = time.time() - prev["activity_ts"] if (dtok <= 0 and dcpu <= 1.0 and not dprog) else 0
    if stall_s == 0:
        activity_ts = time.time()
    else:
        activity_ts = prev["activity_ts"]

    if oom:
        status = "OOM"
    elif dead:
        status = "DEAD"
    elif stall_s >= prev["stall_limit"]:
        status = "STALLED"
    else:
        status = "ALIVE"

    line = (f"{status} arm={arm} up={int(time.time() - prev['start'])}s "
            f"tok/s={dtok / interval:.1f} tok_total={int(ntok)} cpu=+{dcpu:.1f}s "
            f"rss={human(p['rss_b'])} mem={human(c['current'])}/{human(c['max'])} "
            f"oom={c['oom_kill']} transcripts={nlines} {slot_state()} "
            f"idle_s={int(stall_s)}")
    with open(STATUS, "a") as f:
        f.write(json.dumps({"t": time.time(), "status": status, "line": line,
                            "metrics_sample": {k: m[k] for k in (
                                "llamacpp:tokens_predicted_total",
                                "llamacpp:requests_processing",
                                "llamacpp:requests_deferred",
                                "llamacpp:predicted_tokens_seconds") if k in m}}) + "\n")
    return {"ntok": ntok, "cpu_s": p["cpu_s"], "nlines": nlines, "newest": newest,
            "oom_kill": c["oom_kill"], "activity_ts": activity_ts,
            "start": prev["start"], "stall_limit": prev["stall_limit"], "status": status}


def main():
    global BASE
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=int, default=20)
    ap.add_argument("--stall", type=int, default=300)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--url", default=BASE, help="llama.cpp server base URL")
    args = ap.parse_args()
    BASE = args.url.rstrip("/")
    prev = {"ntok": 0.0, "cpu_s": 0.0, "nlines": 0, "newest": 0.0,
            "oom_kill": 0, "activity_ts": time.time(), "start": time.time(),
            "stall_limit": args.stall}
    if args.once:
        print(tick(prev, args.interval, "-")["status"])
        return
    arm = os.environ.get("ARM", "multi")
    while not os.path.exists(os.path.join(RUN, "result.json")):
        prev = tick(prev, args.interval, arm)
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
