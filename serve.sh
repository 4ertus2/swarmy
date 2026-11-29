#!/bin/bash
# One llama.cpp process, one slot. MTP is chosen before startup via MTP=off|on.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")" && pwd)
RUN="$ROOT/run"
BIN="${BIN:-$HOME/src/llama.cpp/_build/bin/llama-server}"
MODEL="${MODEL:-$HOME/llm/Qwen3.8-27B-UD-Q4_K_XL.gguf}"
PORT="${PORT:-9931}"
THREADS="${THREADS:-8}"
CTX="${CTX:-16384}"
MTP="${MTP:-on}"
SPEC_N_MAX="${SPEC_N_MAX:-4}"
SPEC_P_MIN="${SPEC_P_MIN:-0.6}"
PIDFILE="$RUN/server.pid"

mkdir -p "$RUN"

case "${1:-}" in
  start)
    if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      echo "server already running: pid $(cat "$PIDFILE")" >&2
      exit 1
    fi
    LOGFILE="$RUN/server-$(date +%Y%m%dT%H%M%S-%f).log"
    mkdir -p "$RUN/slot-cache"
    FLAGS=(
      --model "$MODEL"
      --port "$PORT"
      --alias local-qwen
      --ctx-size "$CTX"
      --parallel 1
      --threads "$THREADS"
      --temp 0.2
      --top-p 0.9
      --cache-ram 0
      --no-cache-prompt
      --no-cache-idle-slots
      --reasoning off
      --reasoning-format none
      --no-reasoning-preserve
      --no-kv-offload
      --cpu-moe
      --load-mode none
      --metrics
      --slots
      --slot-save-path "$RUN/slot-cache"
    )
    if [ "$MTP" = on ]; then
      FLAGS+=(--spec-type draft-mtp
              --spec-draft-n-max $SPEC_N_MAX
              --spec-draft-p-min $SPEC_P_MIN)
    elif [ "$MTP" != off ]; then
      echo "MTP must be 'on' or 'off', got '$MTP'" >&2
      exit 2
    fi
    echo "starting llama-server MTP=$MTP ctx=$CTX threads=$THREADS port=$PORT" >&2
    nohup "$BIN" "${FLAGS[@]}" >"$LOGFILE" 2>&1 &
    echo $! >"$PIDFILE"
    echo "pid $(cat "$PIDFILE")  log $LOGFILE"
    ;;
  stop)
    if [ -f "$PIDFILE" ]; then
      PID=$(cat "$PIDFILE")
      if kill -0 "$PID" 2>/dev/null; then
        kill "$PID"
        for _ in $(seq 1 60); do
          kill -0 "$PID" 2>/dev/null || break
          sleep 1
        done
      fi
      rm -f "$PIDFILE"
      echo "stopped $PID"
    else
      echo "no pidfile; server may already be stopped" >&2
    fi
    rm -rf "$RUN/slot-cache"
    ;;
  log)
    count="${2:-40}"
    LOG=$(find "$RUN" -maxdepth 1 -type f -name 'server-*.log' -printf '%T@\t%p\n' 2>/dev/null \
          | sort -rn | head -1 | cut -f2-)
    if [ -z "$LOG" ]; then
      echo "no server log found in $RUN" >&2
      exit 1
    fi
    echo "log: $LOG" >&2
    tail -n "$count" "$LOG"
    ;;
  *)
    echo "usage: $0 {start|stop|log [N]}" >&2
    exit 2
    ;;
esac
