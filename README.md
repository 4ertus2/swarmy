# swarmy — local swarm AI runner

One llama.cpp process, one slot, fresh context per role, shared on-disk ledger.
The role loop is derived from [GVS5H](https://github.com/slee-persis/GVS5H)'s multi-agent escalation harness, but this repo
is a standalone runner for swarm-style solving of any task.

The solver reads a task statement directly from wherever you point `--task`,
for example a workspace under GVS5H's `runs/` tree. Only `task.md` is sent to the model;
any solution/oracle files in that directory are ignored.

## Run a task

```bash
cd $HOME/ai/harness/swarmy

MTP=on SPEC_N_MAX=4 ./serve.sh start
GVS=$HOME/src/GVS5H/runs/firstparty-128k-reasoning-on-5pass/ws/q38_multiagent_p1/ad41b86ff37b

python3 solve.py --task "$GVS/task.md" \
                 --llm-url http://127.0.0.1:9931 \
                 --max-tokens 4096 --timeout 900 \
                 --model-label qwen3.8-27b
python3 watch.py --interval 20 --url http://127.0.0.1:9931  # optional
```

With your own deterministic tests, add them explicitly:

```bash
python3 solve.py --task /path/to/task.md \
                 --public /path/to/public.json \
                 --private /path/to/private.jsonl
```

`--task` is required. `--public`, `--private`, `--llm-url`, `--max-tokens`,
`--timeout`, `--model-label`, `--config`, and `--roles` are explicit parameters with
the defaults shown above. `--model-label` overrides `multiagent.json`'s `model` and
is recorded in both `result.json` and the transcript, so runs with different models
stay distinguishable. `--config` selects a runtime config file; `--roles` overrides
that config's `roles` path. Relative test paths are resolved against the current
working directory. `solve.py` creates a fresh
top-level `run-<datetime>/` directory and prints the full result to stdout. It writes
exactly one file there: `result.json`. `multiagent_solve` owns everything under that
directory's `ws/` subtree.

## Configuration

`multiagent.json` holds the runtime settings that used to come from
`MULTIAGENT_*` environment variables:

```json
{
  "model": "local-llama.cpp",
  "max_iters": 4,
  "strict_format": true,
  "max_tasks": 12,
  "workspace": "run/ws",
  "roles": "roles.json"
}
```

`strict_format` may be `true`, `false`, or `"auto"` (detect from the model name).
Relative paths in the config resolve against the config file's directory, so
`workspace` is the project-local `run/ws` scratch directory. `solve.py` still forces
its own `run-<datetime>/ws` per run via `ws_root`; `workspace` is the fallback for
direct API use. Load a different file with `--config`. No `MULTIAGENT_*` variables
are read by the runner anymore.

## Roles

`roles.json` is a JSON array. This is the declarative part of the runner;
`multiagent.py` keeps the imperative parts (parsing, workspace writes, loop).
Array order is execution order within each `stage`:

| stage | when it runs |
|---|---|
| `bootstrap` | before the first manager call, in array order |
| `manage` | after each worker batch, in array order |
| `loop` | each iteration, in array order, on the manager-selected task |
| `helper` | called by id from Python (`cutoff_summary`, `context_summary`) |
| `finalize` | at the end, in array order |

Each role declares `id`, `stage`, `behavior`, `temperature`, `system`, and
`sections`; optional fields are `strict`, `limits`, `transcript`, `extends`, and
`enabled`. `behavior` selects one of the Python handlers: `plan`, `ideate`,
`manage`, `implement`, `summarize_cutoff`, `summarize_context`. Adding or
reordering worker entries therefore changes the run without changing Python, as
long as their behavior is known. `system` and section bodies may use
`{{domain}}`, `{{solver_system}}`, `{{sections}}`, `{{strict_rule}}`, plus any
numeric placeholder declared in the role's `limits` object (for example
`{{plan_chars}}`). Limits are positive integers, and `sections` may be a list or
a `code`/`math` map.

Prompt text treats limits as soft targets rather than hard requirements, so a role
can exceed them when that preserves necessary detail. The same values also size the
handoff budgets: `plan_chars` bounds `plan.md`, `notes_chars` bounds `notes.md`, and
`summary_chars` bounds each summarizer's output. Handoff budgets multiply the
plan/notes targets by `HANDOFF_HEADROOM` (3) so a role that runs slightly long is
passed through intact, and an oversized artifact is summarized *to its own budget*
instead of being silently cropped to the much smaller summary length. `reply_chars`
bounds the whole-reply fallback accepted as a math answer; `next_chars` and
`task_chars` are prompt-only guidance. Budgets only trigger on genuine overruns, so
the normal path makes no extra model calls.

The shipped array reproduces the original role sequence exactly. Use `--roles`
to select a different array for experiments. `result.json` and the transcript meta
record `handoff_budgets`, `compacted_handoffs`, and `truncated_roles` so a crop
regression is visible without reading transcripts by hand.

Grading runs only when `--private` points to an existing JSONL file. Without
`--public`, in-loop sample feedback and public grading are disabled.

`serve.sh start|stop|log [N]` controls the single server. `MTP=on` is selected before
startup; `CTX` defaults to 16384, and `THREADS` is overridable. `--max-tokens` and
`make_chat()` default to 4096. These defaults come from the 16k/4k weak-model run,
which scored 66/66 with zero truncations versus 24/66 at 8192/2048. `make_chat.py`
builds the chat function and calls `POST /slots/0?action=erase` before every role;
`solve.py` injects it into the local `multiagent.py` loop.

The loop is derived from GVS5H `codebase/v2-current/escalation/multiagent.py`:
its prompts and role order live in `roles.json`, its runtime settings in
`multiagent.json`, while parsing, workspace writes and control flow stay in the
local `multiagent.py`. `spec.py` holds the two `CODE_SPEC` fields that loop
actually uses. No GVS5H checkout is needed to run the harness.

The watcher follows the newest
top-level `run-*` directory (override with `RUN_DIR=/abs/path`) and stops when
`result.json` appears. Statuses: `ALIVE`, `STALLED`, `OOM`, `DEAD`.
