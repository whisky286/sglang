"""首次全员就绪后才发布ready；回归成员不等待正在服务的成员。"""

import ast
import logging
import signal
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.fault_tolerance import npu_recovery
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
ROOT = Path(__file__).resolve().parents[4]


class TestInitialCohort(CustomTestCase):
    def test_initial_cpu_fence_uses_startup_deadline_not_step_deadline(self):
        group = object()
        comm = SimpleNamespace(original_rank=0, timeout_sec=600, mlp_sync_group=group)
        scheduler = SimpleNamespace(
            server_args=SimpleNamespace(enable_npu_ft_recovery=True)
        )
        with (
            patch(
                "sglang.srt.fault_tolerance.npu_communication.get_npu_ft_communication",
                return_value=comm,
            ),
            patch.object(npu_recovery.dist, "barrier") as barrier,
        ):
            npu_recovery.synchronize_initial_cohort(scheduler)
        barrier.assert_called_once_with(group=group, async_op=True)
        barrier.return_value.wait.assert_called_once_with(
            timeout=timedelta(seconds=600)
        )

    def test_returning_rank_and_non_recovery_service_skip_initial_fence(self):
        for enabled, config in (
            (True, {"plan": {"membership_epoch": 2}}),
            (False, None),
        ):
            with (
                self.subTest(enabled=enabled, config=config),
                patch(
                    "sglang.srt.fault_tolerance.npu_communication.get_npu_ft_communication"
                ) as get_comm,
                patch.object(npu_recovery.dist, "barrier") as barrier,
            ):
                npu_recovery.synchronize_initial_cohort(
                    SimpleNamespace(
                        server_args=SimpleNamespace(
                            enable_npu_ft_recovery=enabled,
                            _npu_ft_recovery=config,
                        )
                    )
                )
            get_comm.assert_not_called()
            barrier.assert_not_called()

    def test_failed_initial_fence_is_not_reported_ready(self):
        comm = SimpleNamespace(
            original_rank=0, timeout_sec=600, mlp_sync_group=object()
        )
        scheduler = SimpleNamespace(
            server_args=SimpleNamespace(enable_npu_ft_recovery=True)
        )
        for result in (False, RuntimeError("startup peer exited")):
            with (
                self.subTest(result=result),
                patch(
                    "sglang.srt.fault_tolerance.npu_communication.get_npu_ft_communication",
                    return_value=comm,
                ),
                patch.object(npu_recovery.dist, "barrier") as barrier,
            ):
                if isinstance(result, Exception):
                    barrier.return_value.wait.side_effect = result
                else:
                    barrier.return_value.wait.return_value = result
                with self.assertRaises((TimeoutError, RuntimeError)):
                    npu_recovery.synchronize_initial_cohort(scheduler)

    def test_scheduler_publishes_ready_and_starts_loop_only_after_initial_fence(self):
        source = ROOT / "python/sglang/srt/managers/scheduler.py"
        function = next(
            n
            for n in ast.parse(source.read_text()).body
            if isinstance(n, ast.FunctionDef) and n.name == "run_scheduler_process"
        )
        for enabled, failed in ((True, False), (True, True), (False, False)):
            with self.subTest(enabled=enabled, failed=failed):
                events = []
                parent = Mock()
                scheduler = SimpleNamespace(
                    get_init_info=lambda: events.append("info") or {"ready": True},
                    run_event_loop=lambda: events.append("loop"),
                    metrics_reporter=Mock(),
                    gracefully_exit=False,
                )

                def fence(_):
                    events.append("fence")
                    if failed:
                        raise RuntimeError("startup peer exited")

                ns = {
                    "load_plugins": Mock(),
                    "configure_scheduler_process": Mock(),
                    "psutil": SimpleNamespace(
                        Process=lambda: SimpleNamespace(parent=lambda: parent)
                    ),
                    "Scheduler": lambda *args: scheduler,
                    "signal": signal,
                    "get_exception_traceback": lambda: "startup peer exited",
                    "logger": logging.getLogger(__name__),
                    "envs": SimpleNamespace(
                        SGLANG_KILLPG_ON_SCHEDULER_EXCEPTION=SimpleNamespace(
                            get=lambda: False
                        )
                    ),
                }
                module = ast.Module(
                    body=[
                        ast.ImportFrom(
                            module="__future__",
                            names=[ast.alias(name="annotations")],
                            level=0,
                        ),
                        function,
                    ],
                    type_ignores=[],
                )
                exec(
                    compile(ast.fix_missing_locations(module), str(source), "exec"), ns
                )
                pipe = SimpleNamespace(send=lambda _: events.append("ready"))
                args = SimpleNamespace(
                    enable_trace=False, enable_npu_ft_recovery=enabled
                )
                with patch.object(
                    npu_recovery, "synchronize_initial_cohort", side_effect=fence
                ):
                    ns["run_scheduler_process"](args, None, 0, 0, 0, 0, 0, 0, 0, pipe)
                if failed:
                    self.assertEqual(events, ["fence"])
                    parent.send_signal.assert_called_once_with(signal.SIGQUIT)
                else:
                    self.assertEqual(
                        events,
                        (["fence"] if enabled else []) + ["info", "ready", "loop"],
                    )
                    parent.send_signal.assert_not_called()
                scheduler.metrics_reporter._shutdown_fpm.assert_called_once()


if __name__ == "__main__":
    unittest.main()
