"""可靠性控制与 Shell 场景的 CPU 检查，不启动 NPU 服务。"""

import asyncio
import json
import subprocess
import tempfile
import threading
import unittest
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import test_npu_ft_bench as bench_tests
from test_npu_serving_recovery import make_manager

from sglang.srt.fault_tolerance import npu_recovery
from sglang.srt.fault_tolerance.recovery import RankRecoveryPlan
from sglang.srt.fault_tolerance.request_trace import trace_request
from sglang.srt.managers.io_struct import (
    FaultToleranceCommandReqOutput,
    FaultToleranceRankFaultOutput,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
ROOT = Path(__file__).resolve().parents[4]
BENCH = ROOT / "test/manual/ep"


class TestReliabilityControl(unittest.IsolatedAsyncioTestCase, CustomTestCase):
    async def blocked_prepare(self, manager):
        blocked = asyncio.Event()

        async def command(**kwargs):
            if kwargs["command"] == "recover_poll":
                blocked.set()
                await asyncio.Event().wait()
            return set(kwargs["target_ranks"])

        manager._send_command_collect = AsyncMock(side_effect=command)
        task = asyncio.create_task(
            manager.apply(
                {"instruction": "recover", "params": {"ranks": [2], "timeout": 60}}
            )
        )
        await blocked.wait()
        return task

    async def test_explicit_cancel_interrupts_a_blocked_ack_and_preserves_admission(
        self,
    ):
        manager = make_manager()
        task = await self.blocked_prepare(manager)
        self.assertFalse(manager.should_reject_admission())
        wrong, _ = await manager.apply(
            {"instruction": "cancel_recover", "params": {"membership_epoch": 1}}
        )
        self.assertEqual(wrong, 409)
        self.assertFalse(task.done())
        code, _ = await manager.apply(
            {"instruction": "cancel_recover", "params": {"membership_epoch": 2}}
        )
        self.assertEqual(code, 200)
        result, body = await asyncio.wait_for(task, 1)
        self.assertEqual(result, 409)
        self.assertIn("cancelled", body["message"])
        self.assertFalse(manager.should_reject_admission())
        self.assertEqual(manager.state.serving_membership_epoch, 1)
        self.assertFalse(manager.state.expected_dp_mask[2])
        self.assertTrue(manager.send_to_dpc.await_args.args[1].cancel)
        self.assertFalse(manager.state.ft_operation_in_progress)

    async def test_cancel_clears_actual_pending_commands_and_ignores_late_ack(self):
        manager = make_manager()
        polling = asyncio.Event()
        delayed = []

        async def send(request):
            if request.command == "recover_poll":
                delayed.append(request)
                polling.set()
                return
            for rank in request.target_ranks:
                manager.handle_command_output(
                    FaultToleranceCommandReqOutput(
                        request_id=request.request_id,
                        rank=rank,
                        success=True,
                        message=request.command,
                    )
                )

        manager.send_to_scheduler = AsyncMock(side_effect=send)
        task = asyncio.create_task(
            manager.apply({"instruction": "recover", "params": {"ranks": [2]}})
        )
        await polling.wait()
        self.assertTrue(manager._pending_commands)
        await manager.apply(
            {"instruction": "cancel_recover", "params": {"membership_epoch": 2}}
        )
        self.assertEqual((await asyncio.wait_for(task, 1))[0], 409)
        self.assertFalse(manager._pending_commands)
        manager.handle_command_output(
            FaultToleranceCommandReqOutput(
                request_id=delayed[0].request_id, rank=0, success=True, message="ready"
            )
        )
        self.assertFalse(manager.should_reject_admission())
        self.assertFalse(manager.state.expected_dp_mask[2])

    async def test_survivor_fault_interrupts_a_blocked_ack(self):
        manager = make_manager()
        task = await self.blocked_prepare(manager)
        manager.handle_rank_fault(
            FaultToleranceRankFaultOutput(rank=0, message="test second fault")
        )
        code, body = await asyncio.wait_for(task, 1)
        self.assertEqual(code, 503)
        self.assertIn("invalidated", body["message"])
        self.assertTrue(manager.should_reject_admission())
        self.assertFalse(manager.state.ft_operation_in_progress)
        self.assertEqual(manager.state.serving_membership_epoch, 1)

    async def test_cancel_after_prepare_is_rejected_without_stopping_switch(self):
        manager = make_manager()
        manager._recovering_phase = "switch"
        manager._recovering_epoch = 2
        manager.state.ft_operation_in_progress = True
        manager._prepare_interrupt = None
        code, _ = await manager.apply(
            {"instruction": "cancel_recover", "params": {"membership_epoch": 2}}
        )
        self.assertEqual(code, 409)
        self.assertTrue(manager.state.ft_operation_in_progress)
        self.assertEqual(manager._recovering_phase, "switch")

    async def test_inspection_is_allowed_during_operation_and_failure_is_not_fatal(
        self,
    ):
        manager = make_manager()
        manager.state.ft_operation_in_progress = True
        manager._send_command_collect = AsyncMock(
            return_value={0: {"candidate_state": "preparing"}}
        )
        code, body = await manager.apply(
            {"instruction": "inspect_recovery", "params": {"timeout": 1}}
        )
        self.assertEqual(code, 200)
        self.assertEqual(body["schedulers"][0]["candidate_state"], "preparing")
        manager._send_command_collect.side_effect = TimeoutError("not reachable")
        manager._failstop = Mock(
            side_effect=AssertionError("inspection cannot kill serving")
        )
        self.assertEqual(
            (await manager.apply({"instruction": "inspect_recovery", "params": {}}))[0],
            503,
        )
        manager._failstop.assert_not_called()

    async def test_cancel_requires_an_integer_epoch(self):
        manager = make_manager()
        for epoch in (None, True, 0, -1, 2.0):
            self.assertEqual(
                (
                    await manager.apply(
                        {
                            "instruction": "cancel_recover",
                            "params": {"membership_epoch": epoch},
                        }
                    )
                )[0],
                400,
            )


class TestReliabilityShell(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)

    def shell(self, script, check=True):
        source = f"""set -euo pipefail
SCRIPT_DIR='{BENCH}'
source "$SCRIPT_DIR/npu_ft_bench_lib.sh"
source "$SCRIPT_DIR/npu_ft_reliability.sh"
CASE_DIR='{self.path}'
"""
        result = subprocess.run(
            ["bash", "-c", source + script], text=True, capture_output=True, timeout=15
        )
        if check and result.returncode:
            self.fail(result.stderr)
        return result

    def test_signal_uses_fresh_identity_and_requires_prepare(self):
        # 拦截 kill，不向实际进程发送信号。
        for phase, identity, changed in (
            ("prepare", "yes", True),
            ("switch", "yes", False),
            ("prepare", "no", False),
        ):
            with self.subTest(phase=phase, identity=identity):
                result = self.shell(
                    f"""
FAULT_RANK=1; PREPARE_EPOCH=2
printf '[{{"rank":1,"pid":10,"start_ticks":"a"}}]' > "$CASE_DIR/pids-before.json"
ft_schedulers() {{ printf '[{{"rank":1,"pid":20,"start_ticks":"b"}}]' > "$1"; }}
ft_status() {{ printf '{{"recovery":{{"phase":"{phase}","epoch":2}}}}' > "$1"; }}
ft_identity_matches() {{ [ '{identity}' = yes ]; }}
kill() {{ printf '%s\\n' "$*" > "$CASE_DIR/signal"; }}
ft_event() {{ :; }}
rm -f "$CASE_DIR/signal"
rl_kill_member 1 joiner_killed
""",
                    check=False,
                )
                self.assertEqual(result.returncode == 0, changed)
                self.assertEqual((self.path / "signal").exists(), changed)

    def test_cleanup_pending_must_not_pass_and_cleanup_error_stops(self):
        for state, success in (("cleaned", True), ("cleanup_failed", False)):
            with self.subTest(state=state):
                result = self.shell(
                    f"""
CLEANUP_TIMEOUT=2
rl_inspect() {{ printf '{{"schedulers":{{"0":{{"candidate_state":"{state}","candidate_groups":0,"paused":false}}}}}}' > "$CASE_DIR/$1.json"; }}
rl_wait_cleanup
""",
                    check=False,
                )
                self.assertEqual(result.returncode == 0, success)
        result = self.shell(
            """CLEANUP_TIMEOUT=0
rl_wait_cleanup
""",
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)

    def test_repeat_starts_once_and_advances_all_cycles(self):
        source = bench_tests.TestNpuFtBench.driver_functions()
        self.shell(source + """
REPEAT_CYCLES=3
new_case() { CASE_DIR="$CASE_DIR/repeat"; mkdir -p "$CASE_DIR"; }
server_start() { printf start >> "$CASE_DIR/starts"; SERVER_DIR="$CASE_DIR/server"; mkdir -p "$SERVER_DIR"; touch "$SERVER_DIR/server.log"; }
ft_generation() { :; }; rl_fault_to_three() { rl_snapshot four; rl_snapshot three; }; rl_start_long() { :; }
ft_recover() {
  printf '{"success":true}' > "$CASE_DIR/recover.json"
  printf '%s\\n' '{"event":"recover_started","at":2}' '{"event":"recover_returned","at":3}' > "$CASE_DIR/events.jsonl"
}
rl_finish_long() { mkdir -p "$CASE_DIR/long"; printf '{"sent":1,"ended":4,"outcome":"normal"}' > "$CASE_DIR/long/result.json"; }
rl_snapshot() {
  printf '{"schedulers":{"0":{"rank":0,"memory_allocated_bytes":%s,"memory_reserved_bytes":%s,"retired_objects":%s,"retired_gloo_groups":0,"retired_hccl_groups":%s,"retired_buffers":0,"resource_cleanup_error":null}}}' \
    "$((cycle * 512))" "$((cycle * 1024))" "$cycle" "$cycle" > "$CASE_DIR/$1-inspect.json"
  printf '[{"rank":0,"pid":10,"start_ticks":"a","rss_bytes":%s,"thread_count":12,"fd_count":27,"process_hbm_bytes":%s}]' \
    "$((cycle * 4096))" "$((cycle * 8192))" > "$CASE_DIR/$1-resources.json"
}
server_stop() { touch "$CASE_DIR/stopped"; }
rl_repeat 1
""")
        root = self.path / "repeat"
        self.assertEqual((root / "starts").read_text(), "start")
        result = json.loads((root / "summary.json").read_text())
        self.assertEqual(len(result["cycles"]), 3)
        self.assertEqual(result["resource_growth"][0]["rss_growth_bytes"], 8192)
        self.assertEqual(
            result["resource_growth"][0]["process_hbm_growth_bytes"], 16384
        )
        self.assertTrue(result["resource_growth"][0]["pid_stable"])
        self.assertTrue((root / "stopped").exists())

    def test_snapshot_preserves_raw_resources_and_rejects_reused_pid_identity(self):
        process = self.path / "proc" / "123"
        (process / "fd").mkdir(parents=True)
        (process / "status").write_text(
            "Name:\tscheduler\nVmRSS:\t 256 kB\nThreads:\t12\n"
        )
        (process / "stat").write_text(
            "123 (scheduler) S " + " ".join(["0"] * 18 + ["777"]) + "\n"
        )
        for index in range(3):
            (process / "fd" / str(index)).touch()
        self.shell(f"""
FT_PROC_ROOT="$CASE_DIR/proc"
ft_schedulers() {{ printf '[{{"rank":0,"pid":123,"start_ticks":"777"}}]' > "$1"; }}
rl_inspect() {{ printf '{{"schedulers":[]}}' > "$CASE_DIR/$1.json"; }}
npu-smi() {{ printf '%s\\n' '| NPU Chip | Process id | Process name | Process memory(MB) | Process id in container |' '| 4 0 | 123 | scheduler | 2048 | NA |'; }}
rl_snapshot four
ft_schedulers() {{ printf '[{{"rank":0,"pid":123,"start_ticks":"different"}}]' > "$1"; }}
rl_snapshot stale
""")
        sample = json.loads((self.path / "four-resources.json").read_text())[0]
        self.assertEqual(sample["rss_bytes"], 256 * 1024)
        self.assertEqual(sample["thread_count"], 12)
        self.assertEqual(sample["fd_count"], 3)
        self.assertEqual(sample["process_hbm_bytes"], 2048 * 1024 * 1024)
        self.assertEqual(
            (self.path / "four-resources" / "rank-0.status").is_file(), True
        )
        self.assertEqual((self.path / "four-resources" / "rank-0.stat").is_file(), True)
        self.assertIn("2048", (self.path / "four-npu-smi.txt").read_text())
        stale = json.loads((self.path / "stale-resources.json").read_text())[0]
        for key in ("rss_bytes", "thread_count", "fd_count", "process_hbm_bytes"):
            self.assertIsNone(stale[key])

    def test_npu_memory_parser_uses_headers_and_sums_only_matching_process(self):
        (self.path / "smi.txt").write_text(
            "| Chip Phy-ID | Bus-Id | AICore(%) | Memory-Usage(MB) | HBM-Usage(MB) |\n"
            "| 0 8 | 0000:8D:00.0 | 0 | 0/0 | 3120/65536 |\n"
            "| NPU Chip | Process id | Process name | Process memory(MB) | Process id in container |\n"
            "| 4 0 | 123 | scheduler | 2048 | 55 |\n"
            "| 4 1 | 123 | scheduler | 1024 | 55 |\n"
            "| 5 0 | 456 | other | 8192 | NA |\n"
        )
        for pid in ("123", "55"):
            result = self.shell(f'rl_npu_process_memory "$CASE_DIR/smi.txt" {pid}')
            self.assertEqual(result.stdout.strip(), "3072")
        self.assertNotEqual(
            self.shell(
                'rl_npu_process_memory "$CASE_DIR/smi.txt" 999', check=False
            ).returncode,
            0,
        )
        (self.path / "unknown.txt").write_text("| 8 0 123 | python | 2048 |\n")
        self.assertNotEqual(
            self.shell(
                'rl_npu_process_memory "$CASE_DIR/unknown.txt" 123', check=False
            ).returncode,
            0,
        )

    def test_resource_acceptance_rejects_unknown_hbm(self):
        for hbm, succeeds in ((None, False), (2048, True)):
            (self.path / "sample-resources.json").write_text(
                json.dumps(
                    [
                        {
                            "rss_bytes": 4096,
                            "thread_count": 12,
                            "fd_count": 27,
                            "process_hbm_bytes": hbm,
                        }
                    ]
                )
            )
            result = self.shell("rl_require_resource_samples sample", check=False)
            self.assertEqual(result.returncode == 0, succeeds)

    def test_failed_prepare_modes_clean_before_retry_and_second_fault_shrinks(self):
        for mode, expected in (
            ("joiner-exit", 503),
            ("timeout", 408),
            ("cancel", 409),
            ("survivor-fault", 503),
        ):
            with self.subTest(mode=mode):
                code = (
                    bench_tests.TestNpuFtBench.driver_functions()
                    + f"MODE={mode}; EXPECTED={expected}\n"
                    + r"""
new_case() { CASE_DIR="$CASE_DIR/$MODE"; mkdir -p "$CASE_DIR"; }
server_start() { SERVER_DIR="$CASE_DIR/server"; mkdir -p "$SERVER_DIR"; touch "$SERVER_DIR/server.log"; }
ft_generation() { printf '%s\n' "$1" >> "$CASE_DIR/order"; }
rl_fault_to_three() {
  printf '{"serving_membership_epoch":1}' > "$CASE_DIR/three-inspect.json"
  printf '[{"rank":0,"pid":1,"start_ticks":"a"},{"rank":1,"pid":2,"start_ticks":"b"},{"rank":2,"pid":3,"start_ticks":"c"},{"rank":3,"pid":4,"start_ticks":"d"}]' > "$CASE_DIR/pids-before.json"
}
rl_start_long() {
  mkdir -p "$CASE_DIR/long"; printf 5 > "$CASE_DIR/long/progress"
  local outcome=normal; [ "$MODE" != survivor-fault ] || outcome=aborted
  printf '{"sent":1,"ended":100,"outcome":"%s"}' "$outcome" > "$CASE_DIR/long/result.json"
  ( : ) & TRIGGER_JOB=$!
}
rl_control() {
  local label=$2
  case "$label" in
    attempt) printf '%s' "$EXPECTED" > "$CASE_DIR/attempt.http"
      printf '{"success":false}' > "$CASE_DIR/attempt.json"
      printf '{"event":"attempt_returned","at":20}\n' > "$CASE_DIR/events.jsonl" ;;
    cancel) printf 200 > "$CASE_DIR/cancel.http" ;;
    second-scale-down) printf 200 > "$CASE_DIR/$label.http"
      printf '{"success":true,"removed_ranks":[2]}' > "$CASE_DIR/$label.json" ;;
  esac
}
rl_wait_prepare() { PREPARE_EPOCH=2; }; rl_wait_constructed() { :; }; rl_require_prepare() { :; }
rl_kill_member() { printf killed >> "$CASE_DIR/order"; }; ft_track_job() { :; }
ft_wait_progress() { :; }; rl_wait_mask() { :; }
rl_wait_cleanup() { printf 'cleanup\n' >> "$CASE_DIR/order"; }
rl_snapshot() {
  local generation=3; [ "$1" != aborted ] || generation=1
  printf '{"schedulers":{"0":{"generation":%s}}}' "$generation" > "$CASE_DIR/$1-inspect.json"
  if [ "$MODE" = survivor-fault ]; then
    printf '[{"rank":0,"pid":1,"start_ticks":"a"},{"rank":3,"pid":4,"start_ticks":"d"}]' > "$CASE_DIR/$1-pids.json"
  else
    printf '[{"rank":0,"pid":1,"start_ticks":"a"},{"rank":2,"pid":3,"start_ticks":"c"},{"rank":3,"pid":4,"start_ticks":"d"}]' > "$CASE_DIR/$1-pids.json"
  fi
}
ft_recover() { printf 'retry\n' >> "$CASE_DIR/order"; }
server_stop() { touch "$CASE_DIR/stopped"; }
ft_status() { printf '{"ranks":[{"rank":0,"state":"unhealthy"},{"rank":1,"state":"dead"},{"rank":2,"state":"dead"},{"rank":3,"state":"unhealthy"}]}' > "$1"; }
CONTROL_TIMEOUT=60; PREPARE_TIMEOUT=20; STATUS_TIMEOUT=1
rl_failure 1 "$MODE"
"""
                )
                self.shell(code)
                root = self.path / mode
                self.assertTrue(
                    json.loads((root / "summary.json").read_text())["success"]
                )
                order = (root / "order").read_text()
                if mode != "survivor-fault":
                    self.assertLess(order.index("cleanup"), order.index("retry"))
                else:
                    self.assertNotIn("retry", order)
                self.assertTrue((root / "stopped").exists())

    def test_queue_timings_distinguish_waiting_from_execution(self):
        prefix = "ftbench:" + str(self.path)
        events = [
            {"rid": prefix + "/a", "rank": 0, "event": "queued", "at": 1},
            {"rid": prefix + "/a", "rank": 0, "event": "aborted_waiting", "at": 5},
            {"rid": prefix + "/b", "rank": 2, "event": "queued", "at": 2},
            {"rid": prefix + "/b", "rank": 2, "event": "scheduled", "at": 3},
            {"rid": prefix + "/b", "rank": 2, "event": "first_output", "at": 3.5},
        ]
        (self.path / "server.log").write_text(
            "\n".join("[time] NPU FT request " + json.dumps(x) for x in events)
        )
        self.shell(
            'ft_collect_request_timings "$CASE_DIR/server.log" "$CASE_DIR/timing.json"'
        )
        result = json.loads((self.path / "timing.json").read_text())
        self.assertEqual(result[0]["state"], "cancelled_in_queue")
        self.assertIsNone(result[0]["scheduled"])
        self.assertEqual(result[1]["queue_seconds"], 1)
        self.assertEqual(result[1]["model_seconds_to_first_output"], 0.5)

    def test_suite_summary_rejects_missing_or_failed_cases(self):
        for cases, expected in (
            ([{"success": True}], True),
            ([{"success": False}], False),
            ([], False),
        ):
            with self.subTest(cases=cases):
                (self.path / "summary.json").write_text(json.dumps({"cases": cases}))
                result = self.shell(
                    'OUTPUT="$CASE_DIR"; ROUNDS=1; RELIABILITY_CASE=repeat; rl_finalize',
                    check=False,
                )
                self.assertEqual(result.returncode == 0, expected)
                summary = json.loads((self.path / "summary.json").read_text())
                self.assertEqual(summary["success"], expected)

    def test_trace_is_disabled_by_default_and_does_not_log_payload(self):
        req = SimpleNamespace(
            rid="request", output_ids=[1], input_ids=[999], text="private"
        )
        scheduler = SimpleNamespace(
            ps=SimpleNamespace(dp_rank=0),
            waiting_queue=[],
            running_batch=SimpleNamespace(reqs=[]),
        )
        with patch("sglang.srt.fault_tolerance.request_trace.logger.info") as info:
            trace_request(scheduler, req, "queued")
            info.assert_not_called()
            scheduler._ft_trace_requests = True
            trace_request(scheduler, req, "queued")
            trace_request(scheduler, req, "scheduled")
            trace_request(scheduler, req, "scheduled")
            self.assertEqual(info.call_count, 2)
            value = json.loads(info.call_args.args[1])
            self.assertEqual(value["rid"], "request")
            self.assertNotIn("text", value)
            self.assertNotIn("input_ids", value)


class TestRecoveryInspection(CustomTestCase):
    def test_cleanup_states_are_cpu_only_and_retired_objects_are_counted_once(self):
        plan = RankRecoveryPlan(2, (True, True, False, True), (2,))
        group_a, group_b = object(), object()
        old = npu_recovery.RecoveryGroups(
            Mock(),
            plan,
            0,
            1,
            retired=[group_b],
            retired_kinds={id(group_b): "hccl"},
        )
        context = npu_recovery.RecoveryGroups(
            Mock(),
            plan,
            0,
            1,
            retired=[group_a, group_a, old],
            retired_kinds={id(group_a): "gloo"},
        )
        future = Future()
        future.set_result(None)
        done = threading.Event()
        scheduler = SimpleNamespace(
            ps=SimpleNamespace(dp_rank=0),
            _engine_paused=False,
            _ft_candidate=context,
            _ft_candidate_future=future,
            _ft_candidate_aborted=False,
            _ft_candidate_cleanup_done=done,
            waiting_queue=[],
            running_batch=SimpleNamespace(reqs=[]),
        )
        with (
            patch(
                "sglang.srt.fault_tolerance.npu_communication.get_npu_ft_communication",
                return_value=SimpleNamespace(
                    generation=1,
                    resource_cleanup={
                        "retained_gloo_groups": 99,
                        "retained_hccl_groups": 99,
                        "retained_buffers": 99,
                        "pending_objects": 99,
                    },
                ),
            ),
            patch.object(npu_recovery, "_groups", context),
        ):
            snapshot = npu_recovery.inspect_recovery(scheduler)
            self.assertEqual(snapshot["candidate_state"], "ready")
            self.assertEqual(snapshot["retired_objects"], 2)
            self.assertEqual(snapshot["retired_gloo_groups"], 1)
            self.assertEqual(snapshot["retired_hccl_groups"], 1)
            self.assertEqual(snapshot["resource_cleanup"]["pending_objects"], 2)
            self.assertEqual(snapshot["resource_cleanup"]["retained_gloo_groups"], 1)
            self.assertEqual(snapshot["resource_cleanup"]["retained_hccl_groups"], 1)
            scheduler._ft_candidate_aborted = True
            self.assertEqual(
                npu_recovery.inspect_recovery(scheduler)["candidate_state"],
                "cleanup_pending",
            )
            done.set()
            self.assertEqual(
                npu_recovery.inspect_recovery(scheduler)["candidate_state"], "cleaned"
            )
            scheduler._ft_candidate_cleanup_error = "group cleanup failed"
            self.assertEqual(
                npu_recovery.inspect_recovery(scheduler)["candidate_state"],
                "cleanup_failed",
            )


if __name__ == "__main__":
    unittest.main()
