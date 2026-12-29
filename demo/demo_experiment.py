"""Live demo for resumable experiment runs.

All checkpointing, micro-batching, manifest validation, selective resume, and
aggregation gating run inside the SDK (Langfuse.run_experiment + RunStateBuffer
+ LocalRunStateStore). The helper functions in this file only mock future
server/UI endpoints, the LLM task, and CLI ergonomics for an offline demo.

# Kill manually (Ctrl-C / kill -9 <PID>) and resume
uv run python demo/demo_experiment.py --items 20 --delay 0.5
uv run python demo/demo_experiment.py --items 20 --delay 0.5 --resume

# Micro-batched crash (bounded replay) -> inspect -> resume
uv run python demo/demo_experiment.py --reset
uv run python demo/demo_experiment.py --items 12 --concurrency 1 --delay 0.05 --batch-size 4 --crash-at 6
uv run python demo/demo_experiment.py --inspect
uv run python demo/demo_experiment.py --items 12 --concurrency 1 --delay 0.05 --batch-size 4 --resume

# Transient failures (INCOMPLETE, aggregations skipped) -> resume retries failed only
uv run python demo/demo_experiment.py --reset
uv run python demo/demo_experiment.py --items 6 --delay 0.05 --fail-items 2,5
uv run python demo/demo_experiment.py --items 6 --delay 0.05 --resume
"""

import argparse
import asyncio
import os
import tempfile
from pathlib import Path
from typing import Optional, Sequence

from langfuse import (
    Evaluation,
    ExperimentItemStatus,
    ExperimentRunItemRecord,
    ExperimentRunStatus,
    Langfuse,
    LocalRunStateStore,
)


# Demo-only logging wrapper around the SDK's LocalRunStateStore to print each
# micro-batched flush to stdout. Adds no custom persistence or resume logic.
class VerboseLocalRunStateStore(LocalRunStateStore):
    def upsert_item_records(self, records: Sequence[ExperimentRunItemRecord]) -> None:
        super().upsert_item_records(records)
        if records:
            ids = ", ".join(r.item_id for r in records)
            print(f"[STATE] flushed batch of {len(records)}: {ids}", flush=True)


# Demo CLI convenience: auto-picks demo-run-N for fresh runs or the latest
# incomplete run on --resume. In production, callers pass an explicit run_name
# or experiment_id (or query the server control-plane API).
def resolve_run_name(
    store: LocalRunStateStore, explicit: Optional[str], resume: bool
) -> str:
    if explicit:
        return explicit
    runs = store.list_runs()
    if resume:
        if not runs:
            raise SystemExit("No existing run found in state file to resume.")
        incomplete = [r for r in runs if r.status != ExperimentRunStatus.COMPLETED]
        return (incomplete[-1] if incomplete else runs[-1]).run_name
    taken = {r.run_name for r in runs}
    n = 1
    while f"demo-run-{n}" in taken:
        n += 1
    return f"demo-run-{n}"


# Read-only stand-in for the future Langfuse UI / GET /runs/{id} endpoint that
# displays persisted run status, manifest hash, and sparse item rows.
def inspect_store(store: LocalRunStateStore) -> None:
    runs = store.list_runs()
    if not runs:
        print(f"No runs found in {store.path}")
        return
    for run in runs:
        records = store.get_item_records(run.run_id)
        ok = sum(r.status == ExperimentItemStatus.SUCCEEDED for r in records.values())
        fail = sum(r.status == ExperimentItemStatus.FAILED for r in records.values())
        pending = max(run.total_items - ok - fail, 0)
        print(
            f"Run: {run.run_name} (id={run.run_id}) status={run.status.value} "
            f"manifest={run.manifest_hash[:10]} | "
            f"{ok} SUCCEEDED, {fail} FAILED, {pending} PENDING"
        )

        def sort_key(kv):
            return (
                int(s)
                if (s := kv[0][0].removeprefix("item-")).isdigit()
                else float("inf"),
                kv[0][0],
            )

        for (item_id, _), rec in sorted(records.items(), key=sort_key):
            err = (
                f" error={rec.error_code}: {rec.error_message}"
                if rec.error_message
                else ""
            )
            print(f"  - {item_id}: {rec.status.value:<9} attempt={rec.attempt}{err}")


def exact_match(*, input, output, expected_output=None, **kwargs):
    return Evaluation(
        name="exact_match", value=1.0 if output == expected_output else 0.0
    )


def avg_exact_match(*, item_results, **kwargs):
    scores = [
        ev.value
        for r in item_results
        for ev in r.evaluations
        if ev.name == "exact_match"
    ]
    return Evaluation(
        name="avg_exact_match", value=sum(scores) / len(scores) if scores else 0.0
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", default=None)
    p.add_argument("--items", type=int, default=20)
    p.add_argument("--delay", type=float, default=0.4)
    p.add_argument("--concurrency", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument(
        "--state-file",
        default=str(
            Path(tempfile.gettempdir()) / "langfuse-demo-experiment-state.jsonl"
        ),
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument("--crash-at", type=int, default=None)
    p.add_argument("--fail-items", default="")
    p.add_argument("--inspect", action="store_true")
    p.add_argument("--reset", action="store_true")
    args = p.parse_args()

    state_path = Path(args.state_file)
    if args.reset:
        state_path.unlink(missing_ok=True)
        print(f"Cleared {state_path}")
        if not any((args.inspect, args.resume, args.crash_at, args.fail_items)):
            return

    # Offline Phase 1 stand-in for a live Langfuse server and future RemoteRunStateStore.
    store = VerboseLocalRunStateStore(state_path, batch_size=args.batch_size)
    if args.inspect:
        inspect_store(store)
        return

    run_name = resolve_run_name(store, args.run_name, args.resume)
    fail_items = {
        f"item-{x}" if x.isdigit() else x
        for x in (part.strip() for part in args.fail_items.split(","))
        if x
    }
    data = [
        {"id": f"item-{i}", "input": f"item-{i}", "expected_output": f"ITEM-{i}"}
        for i in range(1, args.items + 1)
    ]
    executed = completed = 0
    langfuse = Langfuse(
        public_key="demo-pk", secret_key="demo-sk", tracing_enabled=False
    )

    print(
        f"PID={os.getpid()} run={run_name} batch={args.batch_size} "
        f"resume={args.resume} state={state_path}",
        flush=True,
    )

    # Mocked LLM task with fault injection (--delay, --crash-at via os._exit(137),
    # and --fail-items) to simulate latency, external kills, and transient errors.
    async def task(*, item, **kwargs):
        nonlocal executed, completed
        item_id = item["id"]
        if args.crash_at is not None and completed >= args.crash_at:
            print(
                f"[CRASH] os._exit(137) after {completed} completed items (at {item_id})",
                flush=True,
            )
            os._exit(137)
        executed += 1
        print(f"[TASK] {item_id}", flush=True)
        await asyncio.sleep(args.delay)
        completed += 1
        if item_id in fail_items:
            message = f"Simulated failure on {item_id}"
            raise RuntimeError(message)
        return item["input"].upper()

    result = langfuse.run_experiment(
        name="demo-experiment",
        run_name=run_name,
        data=data,
        task=task,
        evaluators=[exact_match],
        run_evaluators=[avg_exact_match],
        max_concurrency=args.concurrency,
        state_store=store,
        resume=args.resume,
    )
    print(f"\n{result.format()}\nTask executions in this process: {executed}")


if __name__ == "__main__":
    main()
