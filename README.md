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
`--timeout`, `--model-label`, and `--roles` are explicit parameters with the defaults
shown above. `--model-label` is exported as `MULTIAGENT_MODEL` and recorded in both
`result.json` and the transcript, so runs with different models stay distinguishable.
Relative test paths are resolved against the current working directory. `solve.py` creates a fresh
top-level `run-<datetime>/` directory and prints the full result to stdout. It writes
exactly one file there: `result.json`. `multiagent_solve` owns everything under that
directory's `ws/` subtree.

## Roles

`roles.json` is a JSON array. This is the declarative part of the runner;
`multiagent.py` keeps the imperative parts (parsing, workspace writes, loop).
Array order is execution order within each `stage`:

| stage | when it runs |
|---|---|
| `bootstrap` | before the first manager call, in array order |
| `manage` | after each worker batch, in array order |
| `loop` | each iteration, in array order, on the manager-selected task |
| `helper` | called by id from Python (`cutoff_summary`) |
| `finalize` | at the end, in array order |

Each role declares `id`, `stage`, `behavior`, `temperature`, `system`, and
`sections`; optional fields are `strict`, `transcript`, `extends`, and `enabled`.
`behavior` selects one of the Python handlers: `plan`, `ideate`, `manage`,
`implement`, `summarize_cutoff`. Adding or reordering worker entries therefore
changes the run without changing Python, as long as their behavior is known.
`system` may use `{{domain}}`, `{{solver_system}}`, `{{sections}}`, and
`{{strict_rule}}`; `sections` may be a list or a `code`/`math` map. The shipped
array reproduces the original role sequence exactly. Use `--roles` to select a
different array for experiments.

Grading runs only when `--private` points to an existing JSONL file. Without
`--public`, in-loop sample feedback and public grading are disabled.

`serve.sh start|stop|log [N]` controls the single server. `MTP=on` is selected before
startup; `CTX` defaults to 16384, and `THREADS` is overridable. `--max-tokens` and
`make_chat()` default to 4096. These defaults come from the 16k/4k weak-model run,
which scored 66/66 with zero truncations versus 24/66 at 8192/2048. `make_chat.py`
builds the chat function and calls `POST /slots/0?action=erase` before every role;
`solve.py` injects it into the local `multiagent.py` loop.

The loop is derived from GVS5H `codebase/v2-current/escalation/multiagent.py`:
its prompts and role order now live in `roles.json`, while parsing, workspace writes
and control flow stay in the local `multiagent.py`. `spec.py` holds the two
`CODE_SPEC` fields that loop actually uses. No GVS5H checkout is needed to run the
harness.

The watcher follows the newest
top-level `run-*` directory (override with `RUN_DIR=/abs/path`) and stops when
`result.json` appears. Statuses: `ALIVE`, `STALLED`, `OOM`, `DEAD`.
