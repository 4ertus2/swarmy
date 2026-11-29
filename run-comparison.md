# Three-run comparison: model strength vs token budget

All runs use the same task (`abc385_e`), the same 66 deterministic tests, the same
loop, and one llama.cpp process with one slot.

| run | model | ctx / cap | passed | calls | truncated | wall |
|---|---|---|---:|---:|---:|---:|
| `run-3.6-35B-MoE` | 3.6-35B-A3B | 8192 / 2048 | 24/66 | 14 | 6 | 1722 s |
| `run-3.8-27B-Q4_K_XL` | 3.8-27B | 8192 / 2048 | 66/66 | 9 | 1 | 2977 s |
| `run-3.6-35B-MoE-16k` | 3.6-35B-A3B | 16384 / 4096 | **66/66** | 5 | **0** | 341 s |

## The decisive new result

The weak model, given enough room to finish its thoughts, solves the task perfectly
in 5 calls — fewer than the strong model needed, and ~9x faster than its own 2048-cap
run. The 24/66 was therefore **not a capability limit of the weak model**.

In the 2048-cap weak run, 6 of 14 calls were truncated. One of them was a
`primary_manage` call that had already derived the correct `deg(v)-1` / sorted-capacity
algorithm; the next fresh-context call lost it and regressed to counting original
leaf-neighbors. In the 16k run, `primary_plan` (1553 tokens) and `ideation` (969 tokens)
both completed and both stated the correct reduction immediately.

## What this does and does not say about role criticality

- The earlier hypothesis that the **manager** was the critical role is **not supported**.
  With an adequate cap, both manager and worker independently produced the right rule;
  neither role was uniquely responsible for the earlier failure.
- The strong model's advantage at 2048 was largely **token efficiency**: it completed
  its reasoning inside the cap (1 truncation, no lost idea), whereas the weak model
  did not. This is a budget effect, not evidence that the manager is smarter.
- We still cannot answer "would upgrading only the manager help?" causally, because
  no mixed-model run exists. But the practical implication is clearer now: raising the
  cap is a much cheaper and larger lever than swapping models.

## Recommended next experiments

1. **Per-role token budget (cheapest, no restarts).** Hold the weak model fixed at
   `CTX=16384` and compare cap 2048 applied only to manager roles versus only to
   worker roles. This isolates which role's truncation actually broke the run without
   changing models. Needs a small harness change: `make_chat()` currently takes one
   global `max_tokens`, so add a per-role override injected from `solve.py` via the
   wrapped `_chat(ws, role, ...)`.
2. **Mixed models, only if the model question still matters.** Two arms at the same
   2048 cap: (A) strong manager / weak workers, (B) weak manager / strong workers.
   Sequential server restarts are required (31.5 GiB RAM; 17 + 18 GiB models cannot
   co-reside). If A passes and B fails, the manager is critical; if A fails, workers
   matter too. Run at 2048 deliberately — at 4096 both models already pass, so there
   is no headroom to observe a difference.
