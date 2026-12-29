# Relay execution engine

A small Python library for running checked tasks with two solvers that share a single accelerator. The default queue uses the standard library. Switchyard routing and decision models are optional. This is an independent experimental project.

A task gets one primary attempt. The controller may dispatch one more after the verifier rejects the first result and the host confirms that its effects were discarded. An uncertain effect stops the queue. A passing answer must have a checkpoint.

## Run a CPU example

Use Python 3.11 or newer from a checkout.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install .
python examples/replay.py
python -m unittest discover -s tests -v
```

On a supported Linux host, add the optional native routing dependency.

```sh
python -m pip install '.[stage]'
python examples/replay.py --all
python -m unittest discover -s tests -v
```

The replay writes and verifies disposable files. Two scripted solvers exercise different failure paths. Its counts test policy behavior and carry no inference-performance claim.

## Choose a policy

| Policy | Initial selection | After verified discard |
| --- | --- | --- |
| `first` | Fast solver `q` | Alternate `m` |
| `stage` | Native Switchyard Stage | Ask Stage again, allowing a repeat |
| `local` | Stage with an owner and transfer check | Try the other solver once |

Every policy honors a pin, checks solver readiness and the free-memory floor, and charges the anticipated transfer against the remaining admission budget. An explicit pin permits just one attempt. Local routing can keep the current solver when the proposed transfer cannot be admitted. The host retains the GPU lock and performs the final readiness check immediately before dispatch.

## Connect a worker

```python
from relay_engine import Engine, Hardware, Outcome

queue = Engine("jobs.db")
queue.submit("task-1", "Produce a validated artifact")

def hardware():
    return Hardware(owner="q", free_mib=1024, switch_s=0.5)

def execute(solver, attempt):
    # Replace this example with a trusted host callback.
    # Unknown state pauses dispatch until the operator reconciles it.
    return Outcome(passed=False, discarded=False)

try:
    queue.run("task-1", "Produce a validated artifact",
              hardware=hardware, execute=execute, budget_s=60)
    print(queue.explain("task-1"))
finally:
    queue.close()
```

Use a private database per project, one dispatcher with its own conversation router and one external device lock. The host owns prompt storage and supplies the exact text again at dispatch. The queue stores its digest. Use opaque task and checkpoint IDs. Keep the ledger, application data, solver answers, credentials and model weights outside the checkout.

- `submit` deduplicates the task ID and rejects a conflicting request. `status`, `explain` and `stream(after=...)` read the persisted tasks, decisions and receipts. The stream is an ordered snapshot of events.
- `pause` prevents new dispatches. `cancel` applies to waiting tasks. The budget controls admission, including the second attempt. The host must enforce timeouts, active cancellation, process isolation, limits and final memory checks.
- Run each attempt on an isolated copy. Allow only trusted checks. Persist the artifact before returning a passing `Outcome`. On failure restore the prior workspace and validate its identity before returning a discard receipt. Never execute untrusted model text as a command.
- On restart acquire the device lock and confirm the prior worker is gone before calling `recover()`. Inspect every unknown operation against durable storage, then call `reconcile` with the actual outcome. Use `resume()` explicitly. An external effect cannot be rolled back by SQLite. The host must preserve or reconstruct the conversation separately.

## Optional classifier

Use one `Stage()` per conversation and pass it as `router` for the two Stage policies. The packaged configuration uses the decision-only runner, a 0.5 confidence threshold and a two-request hold. It makes no solver network calls. Supply an optional scoring function to use the native [Switchyard Stage decision classifier](https://github.com/NVIDIA-NeMo/Switchyard/blob/v0.5.0/docs/routing_algorithms/stage_router_routing.md).

```python
from relay_engine import Engine
from relay_engine.decisions import decision_stage

def score(history, question, options):
    # Illustrative probabilities only. Replace with a local decision adapter.
    return {"probs": [0.7, 0.3], "tokens": 100}

with decision_stage(score, cutoff=0.60) as router:
    queue = Engine("checked.db", policy="local", router=router)
    # Submit and dispatch here while the session is active.
    queue.close()
```

The callback receives the decision input, a question and descriptions in capable/efficient order. It returns two finite probabilities and the measured input token count. Stage requests a verdict on ambiguous histories and applies the cutoff. A probability above 0.60 selects the capable tier in this example. Treat the cutoff as a parameter to validate on your own workload. The local retry rule can override the proposal on the final attempt. An optional external classifier may support Granite or another decision model. No weights are shipped.

The native callback receives the message history as the decision input. A task-only scorer should decode the supplied JSON and select the latest user text block, skipping tool receipts. Keep the same preprocessing for calibration and deployment. To use a simpler task-only callback without a native decision client, pass `classifier=fn` to `Engine` with a plain `Stage()` and `policy="local"`. That callback can return `"q"`, `"m"` or `None` on a first-attempt `fall_open` decision. Choose only one of these two paths.

The adapter uses a temporary authenticated loopback endpoint implementing the two-choice subset of the Decisions protocol. Use it in a trusted, proxy-free process. Disable fail-open fallback during validation to make errors visible. The host owns scorer lifetimes, resource limits and input privacy. A slow synchronous scorer can delay shutdown. Avoid running more than one routing policy per attempt.

## GPU evaluation

Use host callbacks to bind the two model IDs to local workers. Reserve the GPU, verify actual model placement, warm both solvers, then reset ownership between paired projects. Rotate order and preserve both failures and successful retries. Record model and binary hashes, actual owner changes, memory, cache reuse, queue wait, first public content, transfers and independent artifact checks. Compare verified work per reserved hour with equal workloads and deadlines. Keep private evaluations outside the controller.

This package includes neither GPU kernels nor an agent harness. Live token streaming, model switches, permissions, human review and durable workspaces are integration responsibilities. The examples use a single local Python process. There is no distributed lease or multi-user server.

## License

Apache License 2.0. See [LICENSE](LICENSE).
