# swarmy — local swarm AI runner

One llama.cpp process, one slot, shared on-disk ledger.
The slot is reset once at the start of a solve; role calls after that never erase
it, so llama.cpp can restore a previous role's checkpoint or host-RAM prompt-cache
state. Each role declares a `context.depth` (how many leading messages may be
reused). A worker revision cycle keeps the same problem/plan and task/notes
messages, so it reuses the full depth; a newly manager-assigned task changes the
task/notes message, so the worker falls back to the shared problem/plan prefix.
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
`--timeout`, `--model-label`, `--fn-name`, `--config`, `--roles`, and `--run-dir`
are explicit parameters with the defaults shown above. `--fn-name` names the
Solution method used by call-based (functional) public tests. `--model-label`
overrides `multiagent.json`'s `model` and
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
  "max_revisions": 2,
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

`max_revisions` is the worker revision-cycle limit (default `2`). The manager
assigns a task, and the worker runs up to `max_revisions` rounds on it: the first
round writes a solution when none exists, later rounds review the current
solution, report concrete defects, and rewrite it. That inner cycle is bounded per
manager-assigned task; on the last round the remaining issues are handed to the
manager. `max_iters` remains the outer limit on manager-assigned tasks. A worker
verdict other than `solved` cannot be overridden: `done` is forced back to
`continue` until the worker marks the work solved and the public samples pass.
After the outer loop, `finalize` always runs and gets up to `max_revisions`
worker revise rounds, so the final artifact is self-reviewed without an unbounded
cycle.

## Roles

`roles.json` is a JSON array. This is the declarative part of the runner;
`multiagent.py` keeps the imperative parts (parsing, workspace writes, loop).
Array order is execution order within each `stage`:

| stage | when it runs |
|---|---|
| `bootstrap` | before the first manager call, in array order |
| `manage` | after each worker revision cycle, in array order |
| `loop` | each revision round, in array order, on the manager-selected task |
| `helper` | called by id from Python (`context_summary`) |
| `finalize` | at the end, in array order |

Each role declares `id`, `stage`, `behavior`, `temperature`, `system`, and
`sections`; optional fields are `strict`, `limits`, `transcript`,
`extends`, `enabled`, and `context`. `behavior` selects one of the Python handlers: `plan`,
`ideate`, `manage`, `implement`, `summarize_context`.
Adding or reordering worker entries therefore changes the run without changing
Python, as long as their behavior is known. `system` and section bodies may use
`{{domain}}`, `{{solver_system}}`, `{{sections}}`, `{{strict_rule}}`, plus any
numeric placeholder declared in the role's `limits` object (for example
`{{plan_chars}}`). Limits are positive integers, and `sections` may be a list or
a `code`/`math` map.

The single `worker` role both writes and reviews. With an empty workspace it
produces a complete solution. Once a solution exists it first reviews that
solution, records concrete defects in its `REVIEW` section, and outputs a
complete improved version. The next round receives those defects as
`KNOWN ISSUES TO FIX`; the manager receives a `[WORK: ...]` verdict and the
public-sample result. One role does both jobs, and the worker never receives
private oracle data.

Prompt text treats limits as soft targets rather than hard requirements, so a role
can exceed them when that preserves necessary detail. The same values also size the
handoff budgets: `plan_chars` bounds `plan.md`, `notes_chars` bounds `notes.md`,
`feedback_chars` bounds the worker's issue handoff to the next round, and
`summary_chars` bounds each summarizer's output. Handoff budgets multiply these
targets by `HANDOFF_HEADROOM` (3) so a role that runs slightly long is passed
through intact, and an oversized artifact is summarized *to its own budget*
instead of being silently cropped to the much smaller summary length. `reply_chars`
bounds the whole-reply fallback accepted as a math answer; `next_chars` and
`task_chars` are prompt-only guidance. Budgets only trigger on genuine overruns, so
the normal path makes no extra model calls.

`context.depth` is the max number of leading messages (system included) eligible
for reuse. Omit `context` (or set depth `0`) for roles that should not keep a
stable prefix. The shipped config gives the manager `depth: 2` (system + frozen
problem/plan) and the worker/finalize `depth: 3` (system + frozen problem/plan +
frozen task/notes). When a leading message changes, llama.cpp restores only the
longest common prefix, so a new task naturally drops from depth 3 to 2.

The shipped array reproduces the original role sequence with a single worker
revision cycle. Use `--roles` to select a different array for experiments.
`result.json` and the transcript meta record `handoff_budgets`,
`compacted_handoffs`, `truncated_roles`, `max_revisions`, `revision_rounds`,
`revision_needs_work`, `revision_solved`, and `finalize_revisions` so a crop or
revision regression is visible without reading transcripts by hand. Per-call
context reuse is recorded in the transcript/call log as `context_depth`,
`common_leading_messages`, `reused_leading_messages`, `prompt_n`, and
`cache_n`.

Grading runs only when `--private` points to an existing JSONL file. Without
`--public`, in-loop sample feedback and public grading are disabled. Public cases
with `testtype: stdin` run as standalone programs; `testtype: functional` cases are
graded call-based through `grade.grade_functional()` and require the Solution method
name passed with `--fn-name`. Only the supplied public cases reach the loop; private
oracle data is never placed in a prompt.

`serve.sh start|stop|log [N]` controls the single server and refuses to start a
second `llama-server`. `MTP=on` is always selected before startup; `CTX`
defaults to 16384, and `THREADS` defaults to half of `nproc` (the physical cores,
not the hyper-threads). `CACHE_RAM` defaults to 4096 MiB and `CTX_CHECKPOINTS`
defaults to 8, which is enough to retain the stable message checkpoints across
several worker/manager rounds. `--max-tokens` and `make_chat()` default to 4096.
These defaults come from the 16k/4k weak-model run, which scored 66/66 with zero
truncations versus 24/66 at 8192/2048. `make_chat.py` builds the chat function
and exposes `reset_context()`; `multiagent_solve()` calls it once at solve start
and never erases between role calls. `prompt_n`/`cache_n` from the server
timings and the per-role context-depth fields are recorded in the call log and
`transcript.jsonl` so reuse is visible. `solve.py` injects the chat function into
the local `multiagent.py` loop.

The loop is derived from GVS5H `codebase/v2-current/escalation/multiagent.py`:
its prompts and role order live in `roles.json`, its runtime settings in
`multiagent.json`, while parsing, workspace writes and control flow stay in the
local `multiagent.py`. `spec.py` holds the two `CODE_SPEC` fields that loop
actually uses. No GVS5H checkout is needed to run the harness.

The watcher follows the newest
top-level `run-*` directory (override with `RUN_DIR=/abs/path`) and stops when
`result.json` appears. Statuses: `ALIVE`, `STALLED`, `OOM`, `DEAD`.
