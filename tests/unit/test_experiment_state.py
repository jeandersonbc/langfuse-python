"""Unit tests for resumable experiment runs, micro-batching, and LocalRunStateStore."""

import subprocess
import sys
import textwrap
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from langfuse import (
    Evaluation,
    ExperimentItemStatus,
    ExperimentRunItemRecord,
    ExperimentRunStatus,
    Langfuse,
    LocalRunStateStore,
    RunnerContext,
    RunStateBuffer,
)
from langfuse._client.datasets import DatasetClient
from langfuse.api import DatasetItem, DatasetStatus


def _make_client() -> Langfuse:
    return Langfuse(
        public_key="test-pk",
        secret_key="test-sk",
        base_url="http://test-host",
        tracing_enabled=False,
    )


def _exact_match(*, input, output, expected_output=None, **kwargs):
    return Evaluation(
        name="exact_match",
        value=1.0 if output == expected_output else 0.0,
    )


def _dataset_item(*, item_id: str, dataset_id: str, value: str) -> DatasetItem:
    return DatasetItem(
        id=item_id,
        status=DatasetStatus.ACTIVE,
        input=value,
        expected_output=value.upper(),
        metadata=None,
        source_trace_id=None,
        source_observation_id=None,
        dataset_id=dataset_id,
        dataset_name="dataset",
        media_references=[],
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        updated_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )


class TestResumableExperimentRuns:
    def test_subprocess_hard_crash_and_resume_skips_succeeded_items(
        self, tmp_path: Path
    ):
        state_path = tmp_path / "state.jsonl"
        crash_script = textwrap.dedent(
            f"""
            import os
            from langfuse import Evaluation, Langfuse, LocalRunStateStore

            data = [
                {{"id": f"item-{{i}}", "input": f"item-{{i}}", "expected_output": f"ITEM-{{i}}"}}
                for i in range(1, 7)
            ]
            client = Langfuse(public_key="pk", secret_key="sk", base_url="http://test", tracing_enabled=False)

            def _exact_match(*, input, output, expected_output=None, **kwargs):
                return Evaluation(name="exact_match", value=1.0 if output == expected_output else 0.0)

            store = LocalRunStateStore({str(state_path)!r})
            done = 0

            def task(*, item, **kwargs):
                nonlocal_done = done
                if nonlocal_done >= 3:
                    os._exit(137)
                globals()["done"] += 1
                return item["input"].upper()

            client.run_experiment(
                name="crash-exp",
                run_name="run-1",
                data=data,
                task=task,
                evaluators=[_exact_match],
                max_concurrency=1,
                state_store=store,
            )
            """
        )

        proc = subprocess.run(
            [sys.executable, "-c", crash_script],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 137

        data = [
            {
                "id": f"item-{i}",
                "input": f"item-{i}",
                "expected_output": f"ITEM-{i}",
            }
            for i in range(1, 7)
        ]
        run_id = Langfuse._create_local_experiment_id(
            name="crash-exp", run_name="run-1"
        )

        store = LocalRunStateStore(state_path)
        crashed_run = store.get_run(run_id)
        assert crashed_run is not None
        assert crashed_run.status == ExperimentRunStatus.RUNNING
        crashed_records = store.get_item_records(run_id)
        assert (
            sum(
                1
                for rec in crashed_records.values()
                if rec.status == ExperimentItemStatus.SUCCEEDED
            )
            == 3
        )

        executed_ids = []
        captured_run_eval_count = 0

        def resume_task(*, item, **kwargs):
            executed_ids.append(item["id"])
            return item["input"].upper()

        def avg_score(*, item_results, **kwargs):
            nonlocal captured_run_eval_count
            captured_run_eval_count = len(item_results)
            values = [
                ev.value
                for item_result in item_results
                for ev in item_result.evaluations
                if ev.name == "exact_match"
            ]
            return Evaluation(name="avg", value=sum(values) / len(values))

        client = _make_client()
        result = client.run_experiment(
            name="crash-exp",
            run_name="run-1",
            data=data,
            task=resume_task,
            evaluators=[_exact_match],
            run_evaluators=[avg_score],
            max_concurrency=1,
            state_store=store,
            resume=True,
        )

        assert executed_ids == ["item-4", "item-5", "item-6"]
        assert result.status == ExperimentRunStatus.COMPLETED
        assert result.resumed_item_count == 3
        assert result.total_item_count == 6
        assert result.completion_rate == pytest.approx(1.0)
        assert len(result.item_results) == 6
        assert [r.item_id for r in result.item_results] == [
            f"item-{i}" for i in range(1, 7)
        ]
        # Resumed items restore evaluations without storing bulky outputs.
        resumed_by_id = {r.item_id: r for r in result.item_results}
        assert resumed_by_id["item-1"].output is None
        assert resumed_by_id["item-1"].evaluations[0].value == pytest.approx(1.0)
        assert resumed_by_id["item-4"].output == "ITEM-4"
        assert captured_run_eval_count == 6
        assert result.run_evaluations[0].value == pytest.approx(1.0)
        finalized = store.get_run(run_id)
        assert finalized is not None
        assert finalized.status == ExperimentRunStatus.COMPLETED

    def test_micro_batching_bounded_replay_window_on_crash(self, tmp_path: Path):
        state_path = tmp_path / "batched.jsonl"
        crash_script = textwrap.dedent(
            f"""
            import os
            from langfuse import Evaluation, Langfuse, LocalRunStateStore

            data = [
                {{"id": f"item-{{i}}", "input": f"item-{{i}}", "expected_output": f"ITEM-{{i}}"}}
                for i in range(1, 7)
            ]
            client = Langfuse(public_key="pk", secret_key="sk", base_url="http://test", tracing_enabled=False)

            def _exact_match(*, input, output, expected_output=None, **kwargs):
                return Evaluation(name="exact_match", value=1.0 if output == expected_output else 0.0)

            store = LocalRunStateStore({str(state_path)!r}, batch_size=3)
            done = 0

            def task(*, item, **kwargs):
                if done >= 5:
                    os._exit(137)
                globals()["done"] += 1
                return item["input"].upper()

            client.run_experiment(
                name="batch-exp",
                run_name="run-1",
                data=data,
                task=task,
                evaluators=[_exact_match],
                max_concurrency=1,
                state_store=store,
            )
            """
        )

        proc = subprocess.run(
            [sys.executable, "-c", crash_script],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 137

        data = [
            {
                "id": f"item-{i}",
                "input": f"item-{i}",
                "expected_output": f"ITEM-{i}",
            }
            for i in range(1, 7)
        ]
        run_id = Langfuse._create_local_experiment_id(
            name="batch-exp", run_name="run-1"
        )
        store = LocalRunStateStore(state_path, batch_size=3)
        flushed_records = store.get_item_records(run_id)
        assert sorted(item_id for item_id, _ in flushed_records.keys()) == [
            "item-1",
            "item-2",
            "item-3",
        ]

        executed_ids = []

        def resume_task(*, item, **kwargs):
            executed_ids.append(item["id"])
            return item["input"].upper()

        client = _make_client()
        result = client.run_experiment(
            name="batch-exp",
            run_name="run-1",
            data=data,
            task=resume_task,
            evaluators=[_exact_match],
            max_concurrency=1,
            state_store=store,
            resume=True,
        )

        # Only the unflushed tail (items 4-5) and unstarted item 6 execute.
        assert executed_ids == ["item-4", "item-5", "item-6"]
        assert result.resumed_item_count == 3
        assert result.status == ExperimentRunStatus.COMPLETED
        assert len(result.item_results) == 6

    def test_failed_items_skip_aggregations_until_completed_on_resume(
        self, tmp_path: Path
    ):
        state_path = tmp_path / "failures.jsonl"
        data = [
            {"id": f"i{i}", "input": f"v{i}", "expected_output": f"V{i}"}
            for i in range(1, 6)
        ]
        client = _make_client()
        run_eval_calls = []

        def avg_score(*, item_results, **kwargs):
            run_eval_calls.append(len(item_results))
            values = [
                ev.value
                for item_result in item_results
                for ev in item_result.evaluations
                if ev.name == "exact_match"
            ]
            return Evaluation(name="avg_exact_match", value=sum(values) / len(values))

        store = LocalRunStateStore(state_path)
        first_calls = []

        def flaky_task(*, item, **kwargs):
            first_calls.append(item["id"])
            if item["id"] in {"i2", "i4"}:
                raise RuntimeError(f"boom:{item['id']}")
            return item["input"].upper()

        first = client.run_experiment(
            name="flaky",
            run_name="r1",
            data=data,
            task=flaky_task,
            evaluators=[_exact_match],
            run_evaluators=[avg_score],
            max_concurrency=1,
            state_store=store,
        )

        assert first.status == ExperimentRunStatus.INCOMPLETE
        assert len(first.item_results) == 3
        assert [f.item_id for f in first.failed_items] == ["i2", "i4"]
        assert first.total_item_count == 5
        assert first.completion_rate == pytest.approx(0.6)
        assert run_eval_calls == []
        assert first.run_evaluations == []
        formatted = first.format()
        assert "Status: INCOMPLETE" in formatted
        assert "Completion: 3/5 (60.0%)" in formatted
        assert "Failed Items (2):" in formatted
        assert "i2" in formatted
        assert "boom:i4" in formatted
        assert "Average Scores:" not in formatted
        assert "Aggregations: Skipped" in formatted

        second_calls = []

        def healthy_task(*, item, **kwargs):
            second_calls.append(item["id"])
            return item["input"].upper()

        second = client.run_experiment(
            name="flaky",
            run_name="r1",
            data=data,
            task=healthy_task,
            evaluators=[_exact_match],
            run_evaluators=[avg_score],
            max_concurrency=1,
            state_store=store,
            resume=True,
        )

        assert second_calls == ["i2", "i4"]
        assert second.status == ExperimentRunStatus.COMPLETED
        assert second.resumed_item_count == 3
        assert len(second.item_results) == 5
        assert second.failed_items == []
        assert second.completion_rate == pytest.approx(1.0)
        assert run_eval_calls == [5]
        assert second.run_evaluations[0].value == pytest.approx(1.0)
        by_id = {r.item_id: r for r in second.item_results}
        assert by_id["i2"].attempt == 2
        assert by_id["i4"].attempt == 2
        assert by_id["i1"].attempt == 1
        assert by_id["i1"].output is None
        assert by_id["i1"].evaluations[0].value == pytest.approx(1.0)
        second_formatted = second.format()
        assert "Resumed: 3 items" in second_formatted
        assert "Average Scores:" in second_formatted

    def test_failure_visibility_without_state_store(self):
        client = _make_client()

        def failing_task(*, item, **kwargs):
            raise RuntimeError("rate limit")

        result = client.run_experiment(
            name="no-store",
            data=[{"input": "x"}],
            task=failing_task,
        )

        assert len(result.item_results) == 0
        assert len(result.failed_items) == 1
        assert result.failed_items[0].status == ExperimentItemStatus.FAILED
        assert result.failed_items[0].error == "rate limit"
        assert result.status == ExperimentRunStatus.INCOMPLETE
        assert result.completion_rate == pytest.approx(0.0)
        assert "Status: INCOMPLETE" in result.format()

    def test_completed_run_resume_is_idempotent(self, tmp_path: Path):
        state_path = tmp_path / "completed.jsonl"
        data = [{"id": "a", "input": "hello", "expected_output": "HELLO"}]
        client = _make_client()

        store = LocalRunStateStore(state_path)
        client.run_experiment(
            name="done",
            run_name="r1",
            data=data,
            task=lambda *, item, **kwargs: item["input"].upper(),
            evaluators=[_exact_match],
            state_store=store,
        )
        calls = []
        resumed = client.run_experiment(
            name="done",
            run_name="r1",
            data=data,
            task=lambda *, item, **kwargs: calls.append(item["id"]) or "X",
            evaluators=[_exact_match],
            state_store=store,
            resume=True,
        )

        assert calls == []
        assert resumed.status == ExperimentRunStatus.COMPLETED
        assert resumed.resumed_item_count == 1
        assert resumed.item_results[0].output is None
        assert resumed.item_results[0].evaluations[0].value == pytest.approx(1.0)

    def test_duplicate_local_inputs_disambiguated_on_resume(self, tmp_path: Path):
        state_path = tmp_path / "dups.jsonl"
        data = [
            {"input": "same", "expected_output": "ok-1"},
            {"input": "same", "expected_output": "ok-2"},
        ]
        client = _make_client()

        store = LocalRunStateStore(state_path)
        first_seen = []

        def flaky_second(*, item, **kwargs):
            first_seen.append(item["input"])
            if len(first_seen) == 2:
                raise RuntimeError("second duplicate failed")
            return "ok-1"

        first = client.run_experiment(
            name="dups",
            run_name="r1",
            data=data,
            task=flaky_second,
            evaluators=[_exact_match],
            max_concurrency=1,
            state_store=store,
        )
        assert len(first.item_results) == 1
        assert len(first.failed_items) == 1
        assert first.item_results[0].item_id != first.failed_items[0].item_id
        assert first.failed_items[0].item_id.endswith("#2")

        second_calls = []

        def fixed(*, item, **kwargs):
            second_calls.append(item["input"])
            return "ok-2"

        second = client.run_experiment(
            name="dups",
            run_name="r1",
            data=data,
            task=fixed,
            evaluators=[_exact_match],
            max_concurrency=1,
            state_store=store,
            resume=True,
        )
        assert len(second_calls) == 1
        assert second.status == ExperimentRunStatus.COMPLETED
        assert [r.evaluations[0].value for r in second.item_results] == [1.0, 1.0]

    def test_truncated_trailing_jsonl_line_is_ignored_on_resume(self, tmp_path: Path):
        state_path = tmp_path / "truncated.jsonl"
        store = LocalRunStateStore(state_path)
        store.init_or_resume_run(
            run_id="r1",
            name="exp",
            run_name="run",
            dataset_id=None,
            dataset_version=None,
            manifest_hash="h",
            total_items=2,
            resume=False,
        )
        store.upsert_item_records(
            [
                ExperimentRunItemRecord(
                    run_id="r1",
                    item_id="i1",
                    status=ExperimentItemStatus.SUCCEEDED,
                    attempt=1,
                    evaluations_json='[{"name":"exact_match","value":1.0}]',
                )
            ]
        )
        with open(state_path, "a", encoding="utf-8") as handle:
            handle.write('{"event":"item","run_id":"r1","item_id":"i2","stat')

        reloaded = LocalRunStateStore(state_path)
        run = reloaded.get_run("r1")
        assert run is not None
        assert run.status == ExperimentRunStatus.RUNNING
        records = reloaded.get_item_records("r1")
        assert list(records.keys()) == [("i1", 0)]
        assert records[("i1", 0)].status == ExperimentItemStatus.SUCCEEDED
        assert (
            records[("i1", 0)].evaluations_json
            == '[{"name":"exact_match","value":1.0}]'
        )

        # Appending after recovery must remain readable on subsequent reloads.
        reloaded.upsert_item_records(
            [
                ExperimentRunItemRecord(
                    run_id="r1",
                    item_id="i2",
                    status=ExperimentItemStatus.SUCCEEDED,
                    attempt=1,
                    evaluations_json='[{"name":"exact_match","value":0.0}]',
                )
            ]
        )
        reloaded_again = LocalRunStateStore(state_path)
        records_again = reloaded_again.get_item_records("r1")
        assert sorted(records_again.keys()) == [("i1", 0), ("i2", 0)]
        assert records_again[("i2", 0)].status == ExperimentItemStatus.SUCCEEDED

    def test_interrupt_flushes_buffered_records_for_resume(self, tmp_path: Path):
        state_path = tmp_path / "interrupt.jsonl"
        data = [
            {"id": f"item-{i}", "input": f"item-{i}", "expected_output": f"ITEM-{i}"}
            for i in range(1, 5)
        ]
        client = _make_client()
        store = LocalRunStateStore(state_path, batch_size=4)

        def interrupting_task(*, item, **kwargs):
            if item["id"] == "item-3":
                raise KeyboardInterrupt("simulated Ctrl-C")
            return item["input"].upper()

        with pytest.raises(KeyboardInterrupt):
            client.run_experiment(
                name="interrupt-exp",
                run_name="r1",
                data=data,
                task=interrupting_task,
                evaluators=[_exact_match],
                max_concurrency=1,
                state_store=store,
            )

        reloaded = LocalRunStateStore(state_path, batch_size=4)
        run_id = Langfuse._create_local_experiment_id(
            name="interrupt-exp", run_name="r1"
        )
        flushed = reloaded.get_item_records(run_id)
        assert sorted(item_id for item_id, _ in flushed.keys()) == ["item-1", "item-2"]

        executed_ids = []

        def resume_task(*, item, **kwargs):
            executed_ids.append(item["id"])
            return item["input"].upper()

        result = client.run_experiment(
            name="interrupt-exp",
            run_name="r1",
            data=data,
            task=resume_task,
            evaluators=[_exact_match],
            max_concurrency=1,
            state_store=reloaded,
            resume=True,
        )
        assert executed_ids == ["item-3", "item-4"]
        assert result.status == ExperimentRunStatus.COMPLETED
        assert result.resumed_item_count == 2

    def test_blank_item_ids_fall_back_to_input_hash(self):
        resolved = Langfuse._resolve_experiment_item_ids(
            [
                {"id": "", "input": "alpha"},
                {"id": "   ", "input": "beta"},
            ]
        )
        first_id, second_id = resolved[0][0], resolved[1][0]
        assert first_id.strip() != ""
        assert second_id.strip() != ""
        assert first_id != second_id

    def test_no_state_store_format_avoids_contradictory_skipped_message(self):
        client = _make_client()

        def sometimes_fails(*, item, **kwargs):
            if item["input"] == "bad":
                raise RuntimeError("boom")
            return item["input"].upper()

        result = client.run_experiment(
            name="no-store-format",
            data=[
                {"input": "ok", "expected_output": "OK"},
                {"input": "bad", "expected_output": "BAD"},
            ],
            task=sometimes_fails,
            evaluators=[_exact_match],
            run_evaluators=[lambda **kwargs: Evaluation(name="run_score", value=0.5)],
            max_concurrency=1,
        )
        formatted = result.format()
        assert result.status == ExperimentRunStatus.INCOMPLETE
        assert "Aggregations: Skipped" not in formatted
        assert "Average Scores: Skipped (run is INCOMPLETE)" in formatted
        assert "Run Evaluations:" in formatted
        assert "run_score: 0.500" in formatted

    def test_valid_final_line_without_trailing_newline_recovers_before_append(
        self, tmp_path: Path
    ):
        state_path = tmp_path / "no_newline.jsonl"
        store = LocalRunStateStore(state_path)
        store.init_or_resume_run(
            run_id="r1",
            name="exp",
            run_name="run",
            dataset_id=None,
            dataset_version=None,
            manifest_hash="h",
            total_items=2,
            resume=False,
        )
        store.upsert_item_records(
            [
                ExperimentRunItemRecord(
                    run_id="r1",
                    item_id="i1",
                    status=ExperimentItemStatus.SUCCEEDED,
                    attempt=1,
                    evaluations_json='[{"name":"exact_match","value":1.0}]',
                )
            ]
        )
        # Strip final trailing newline to simulate a kill right after '}' before '\n'.
        raw = state_path.read_bytes().rstrip(b"\n")
        state_path.write_bytes(raw)

        reloaded = LocalRunStateStore(state_path)
        reloaded.upsert_item_records(
            [
                ExperimentRunItemRecord(
                    run_id="r1",
                    item_id="i2",
                    status=ExperimentItemStatus.SUCCEEDED,
                    attempt=1,
                    evaluations_json='[{"name":"exact_match","value":0.0}]',
                )
            ]
        )
        reloaded_again = LocalRunStateStore(state_path)
        records = reloaded_again.get_item_records("r1")
        assert sorted(records.keys()) == [("i1", 0), ("i2", 0)]

    @pytest.mark.parametrize(
        "bad_tail", ["{}\n", "null\n", "123\n", '{"event":"item"}\n']
    )
    def test_wrong_shape_trailing_jsonl_line_is_truncated_on_reload(
        self, tmp_path: Path, bad_tail: str
    ):
        state_path = tmp_path / "wrong_shape.jsonl"
        store = LocalRunStateStore(state_path)
        store.init_or_resume_run(
            run_id="r1",
            name="exp",
            run_name="run",
            dataset_id=None,
            dataset_version=None,
            manifest_hash="h",
            total_items=2,
            resume=False,
        )
        store.upsert_item_records(
            [
                ExperimentRunItemRecord(
                    run_id="r1",
                    item_id="i1",
                    status=ExperimentItemStatus.SUCCEEDED,
                    attempt=1,
                    evaluations_json='[{"name":"exact_match","value":1.0}]',
                )
            ]
        )
        with open(state_path, "a", encoding="utf-8") as handle:
            handle.write(bad_tail)

        reloaded = LocalRunStateStore(state_path)
        assert sorted(reloaded.get_item_records("r1").keys()) == [("i1", 0)]

        reloaded.upsert_item_records(
            [
                ExperimentRunItemRecord(
                    run_id="r1",
                    item_id="i2",
                    status=ExperimentItemStatus.SUCCEEDED,
                    attempt=1,
                    evaluations_json='[{"name":"exact_match","value":1.0}]',
                )
            ]
        )
        reloaded_again = LocalRunStateStore(state_path)
        assert sorted(reloaded_again.get_item_records("r1").keys()) == [
            ("i1", 0),
            ("i2", 0),
        ]

    @pytest.mark.parametrize("blank_name", ["", "   "])
    def test_blank_run_name_rejected_on_resume(self, tmp_path: Path, blank_name: str):
        client = _make_client()
        store = LocalRunStateStore(tmp_path / "blank_name.jsonl")
        with pytest.raises(ValueError, match="run_name or experiment_id"):
            client.run_experiment(
                name="exp",
                run_name=blank_name,
                data=[{"input": "a"}],
                task=lambda *, item, **kwargs: "a",
                state_store=store,
                resume=True,
            )

    def test_dataset_item_resume_works_with_project_id_and_rejects_unresolvable_project_id(
        self, tmp_path: Path, monkeypatch
    ):
        items = [
            _dataset_item(item_id="di-1", dataset_id="ds-1", value="a"),
            _dataset_item(item_id="di-2", dataset_id="ds-1", value="b"),
        ]
        # Offline client (tracing_enabled=False -> project_id is None) must fail fast
        # on resume=True without an explicit experiment_id.
        offline_client = _make_client()
        offline_store = LocalRunStateStore(tmp_path / "ds_offline.jsonl")
        with pytest.raises(ValueError, match="project_id or an explicit experiment_id"):
            offline_client.run_experiment(
                name="ds-exp",
                run_name="run-1",
                data=items,
                task=lambda *, item, **kwargs: item.input.upper(),
                state_store=offline_store,
                resume=True,
            )

        # With a resolvable project_id, DatasetItem resume derives a stable ID and
        # retries only failed items.
        client = _make_client()
        monkeypatch.setattr(client, "_tracing_enabled", True)
        monkeypatch.setattr(client, "_get_project_id", lambda: "proj-1")
        monkeypatch.setattr(client, "create_score", MagicMock())
        monkeypatch.setattr(client, "flush", MagicMock())
        store = LocalRunStateStore(tmp_path / "ds_resume.jsonl")

        def flaky(*, item, **kwargs):
            if item.id == "di-2":
                message = "transient error"
                raise RuntimeError(message)
            return item.input.upper()

        first = client.run_experiment(
            name="ds-exp",
            run_name="run-1",
            data=items,
            task=flaky,
            evaluators=[_exact_match],
            max_concurrency=1,
            state_store=store,
        )
        assert first.status == ExperimentRunStatus.INCOMPLETE
        assert [r.item_id for r in first.item_results] == ["di-1"]
        assert [f.item_id for f in first.failed_items] == ["di-2"]

        retried = []

        def fixed(*, item, **kwargs):
            retried.append(item.id)
            return item.input.upper()

        second = client.run_experiment(
            name="ds-exp",
            run_name="run-1",
            data=items,
            task=fixed,
            evaluators=[_exact_match],
            max_concurrency=1,
            state_store=store,
            resume=True,
        )
        assert retried == ["di-2"]
        assert second.experiment_id == first.experiment_id
        assert second.status == ExperimentRunStatus.COMPLETED
        assert second.resumed_item_count == 1
        assert len(second.item_results) == 2


class TestRunStateBuffer:
    def test_run_state_buffer_flushes_by_batch_size_interval_and_explicit_flush(self):
        store = MagicMock()
        buf = RunStateBuffer(store, batch_size=2)
        r1 = ExperimentRunItemRecord(
            run_id="r1", item_id="i1", status=ExperimentItemStatus.SUCCEEDED, attempt=1
        )
        r2 = ExperimentRunItemRecord(
            run_id="r1", item_id="i2", status=ExperimentItemStatus.SUCCEEDED, attempt=1
        )
        r3 = ExperimentRunItemRecord(
            run_id="r1", item_id="i3", status=ExperimentItemStatus.SUCCEEDED, attempt=1
        )

        assert buf.add(r1) == 0
        store.upsert_item_records.assert_not_called()
        assert buf.add(r2) == 2
        store.upsert_item_records.assert_called_once_with([r1, r2])

        assert buf.add(r3) == 0
        assert buf.flush() == 1
        assert store.upsert_item_records.call_count == 2
        assert store.upsert_item_records.call_args.args[0] == [r3]
        assert buf.flush() == 0

        interval_store = MagicMock()
        interval_buf = RunStateBuffer(
            interval_store,
            batch_size=100,
            flush_interval_seconds=0.01,
        )
        time.sleep(0.02)
        assert interval_buf.add(r1) == 1
        interval_store.upsert_item_records.assert_called_once_with([r1])

        with pytest.raises(ValueError, match="batch_size"):
            RunStateBuffer(store, batch_size=0)
        with pytest.raises(ValueError, match="flush_interval_seconds"):
            RunStateBuffer(store, flush_interval_seconds=0)


class TestStateStoreGuardsAndForwarding:
    def test_resume_validation_guards(self, tmp_path: Path):
        client = _make_client()
        with pytest.raises(ValueError, match="state_store"):
            client.run_experiment(
                name="exp",
                run_name="r1",
                data=[{"input": "a"}],
                task=lambda *, item, **kwargs: "a",
                resume=True,
            )

        store = LocalRunStateStore(tmp_path / "guard.jsonl")
        with pytest.raises(ValueError, match="run_name or experiment_id"):
            client.run_experiment(
                name="exp",
                data=[{"input": "a"}],
                task=lambda *, item, **kwargs: "a",
                state_store=store,
                resume=True,
            )

    def test_existing_run_without_resume_raises(self, tmp_path: Path):
        client = _make_client()
        store = LocalRunStateStore(tmp_path / "exists.jsonl")
        client.run_experiment(
            name="exp",
            run_name="r1",
            data=[{"input": "a"}],
            task=lambda *, item, **kwargs: "a",
            state_store=store,
        )
        with pytest.raises(ValueError, match="already exists"):
            client.run_experiment(
                name="exp",
                run_name="r1",
                data=[{"input": "a"}],
                task=lambda *, item, **kwargs: "a",
                state_store=store,
                resume=False,
            )

    def test_manifest_mismatch_raises_on_resume(self, tmp_path: Path):
        client = _make_client()
        store = LocalRunStateStore(tmp_path / "manifest.jsonl")
        client.run_experiment(
            name="exp",
            run_name="r1",
            data=[{"id": "a", "input": "a"}],
            task=lambda *, item, **kwargs: "a",
            state_store=store,
        )
        with pytest.raises(ValueError, match="changed"):
            client.run_experiment(
                name="exp",
                run_name="r1",
                data=[{"id": "a", "input": "a"}, {"id": "b", "input": "b"}],
                task=lambda *, item, **kwargs: "a",
                state_store=store,
                resume=True,
            )

        with pytest.raises(ValueError, match="changed"):
            client.run_experiment(
                name="exp",
                run_name="r1",
                data=[{"id": "a", "input": "a"}],
                task=lambda *, item, **kwargs: "a",
                evaluators=[_exact_match],
                state_store=store,
                resume=True,
            )

    def test_succeeded_item_cannot_be_downgraded(self, tmp_path: Path):
        store = LocalRunStateStore(tmp_path / "state.jsonl")
        store.init_or_resume_run(
            run_id="r1",
            name="exp",
            run_name="run",
            dataset_id=None,
            dataset_version=None,
            manifest_hash="h",
            total_items=1,
            resume=False,
        )
        store.upsert_item_records(
            [
                ExperimentRunItemRecord(
                    run_id="r1",
                    item_id="i1",
                    status=ExperimentItemStatus.SUCCEEDED,
                    attempt=1,
                    evaluations_json='[{"name":"exact_match","value":1.0}]',
                ),
                ExperimentRunItemRecord(
                    run_id="r1",
                    item_id="i1",
                    status=ExperimentItemStatus.FAILED,
                    attempt=2,
                    error_message="stale worker",
                ),
            ]
        )
        rec = store.get_item_records("r1")[("i1", 0)]
        assert rec.status == ExperimentItemStatus.SUCCEEDED
        assert rec.attempt == 1
        assert rec.evaluations_json == '[{"name":"exact_match","value":1.0}]'

    def test_runner_context_and_dataset_client_forward_state_args(self):
        store = MagicMock()
        client = MagicMock(spec=Langfuse)
        ctx = RunnerContext(client=client, data=[{"input": "a"}])
        ctx.run_experiment(
            name="exp",
            task=lambda *, item, **kwargs: "a",
            state_store=store,
            resume=True,
        )
        assert client.run_experiment.call_args.kwargs["state_store"] is store
        assert client.run_experiment.call_args.kwargs["resume"] is True

        dataset_client = MagicMock()
        dataset = DatasetClient(
            dataset=MagicMock(),
            items=[_dataset_item(item_id="i1", dataset_id="d1", value="a")],
            langfuse_client=dataset_client,
        )
        dataset.run_experiment(
            name="exp",
            task=lambda *, item, **kwargs: "a",
            state_store=store,
            resume=True,
        )
        assert dataset_client.run_experiment.call_args.kwargs["state_store"] is store
        assert dataset_client.run_experiment.call_args.kwargs["resume"] is True
