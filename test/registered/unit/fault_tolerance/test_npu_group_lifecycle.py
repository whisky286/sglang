"""核对后台建销组与设备恢复互斥；不执行真实 NPU 调用。"""

import logging
import sys
import threading
import time
import unittest
from concurrent.futures import Future
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from test_npu_serving_recovery import load_method

from sglang.srt.fault_tolerance import npu_group_lifecycle as lifecycle
from sglang.srt.fault_tolerance import npu_recovery as recovery
from sglang.srt.fault_tolerance.recovery import RankRecoveryPlan
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestNpuGroupLifecycle(CustomTestCase):
    def reset_method(self, backend):
        npu = SimpleNamespace(set_device=Mock(), synchronize=Mock())
        method = load_method(
            "python/sglang/srt/model_executor/model_runner.py",
            "ModelRunner",
            "recover_npu_device_for_fault_tolerance_scale_down",
            {
                "torch": SimpleNamespace(npu=npu, device=Mock()),
                "time": time,
                "logger": logging.getLogger(__name__),
            },
        )
        module = ModuleType("torch_npu")
        module.npu = backend
        module.distributed = SimpleNamespace(reinit_process_group=Mock())
        return method, module, npu

    def worker(self, fn):
        future = Future()

        def run():
            try:
                future.set_result(fn())
            except BaseException as exc:
                future.set_exception(exc)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 3)
        return future

    def candidate(self, future=None):
        context = recovery.RecoveryGroups(
            Mock(), RankRecoveryPlan(2, (True, False, True, True), (1,)), 0, 2
        )
        if future is None:
            future = Future()
            future.set_result(None)
        scheduler = SimpleNamespace(
            _ft_candidate=context,
            _ft_candidate_aborted=False,
            _ft_candidate_future=future,
            _engine_paused=False,
            tp_worker=SimpleNamespace(model_runner=SimpleNamespace()),
        )
        return context, scheduler

    def test_device_registry_iteration_finishes_before_background_destroy(self):
        entered, attempted, release = (threading.Event() for _ in range(3))
        self.addCleanup(release.set)
        candidate, serving = object(), object()
        registry = {candidate: "gloo", serving: "hccl"}
        order = []

        def stop(_):
            # 与实机 stop_device 相同：遍历活字典，设备调用期间允许别的线程运行。
            for _ in registry:
                entered.set()
                if not release.wait(3):
                    raise TimeoutError("device release missing")
            order.append("stop")

        def destroy(group):
            registry.pop(group)
            order.append("destroy")

        @contextmanager
        def cleanup_lock():
            attempted.set()
            with lifecycle.npu_group_lifecycle_lock():
                yield

        backend = SimpleNamespace(stop_device=stop, restart_device=Mock())
        method, module, npu = self.reset_method(backend)
        npu.synchronize.side_effect = lambda: order.append("synchronize")
        context, scheduler = self.candidate()
        context.groups["world", (0, 1, 2, 3), "gloo"] = candidate
        with (
            patch.dict(sys.modules, {"torch_npu": module}),
            patch.object(recovery, "npu_group_lifecycle_lock", cleanup_lock),
            patch.object(
                recovery.dist, "destroy_process_group", side_effect=destroy
            ) as call,
        ):
            reset = self.worker(lambda: method(SimpleNamespace(gpu_id=0)))
            try:
                self.assertTrue(entered.wait(2))
                recovery.abort_survivor(scheduler, SimpleNamespace(membership_epoch=2))
                self.assertTrue(attempted.wait(2))
                call.assert_not_called()
            finally:
                release.set()
            reset.result(timeout=3)
            self.assertTrue(scheduler._ft_candidate_cleanup_done.wait(3))
        self.assertEqual(order, ["stop", "synchronize", "destroy"])
        self.assertEqual(registry, {serving: "hccl"})

    def test_waiting_for_constructor_future_does_not_hold_lifecycle_lock(self):
        constructor = Future()
        context, scheduler = self.candidate(constructor)
        context.groups["world", (0, 1, 2, 3), "gloo"] = object()
        backend = SimpleNamespace(stop_device=Mock(), restart_device=Mock())
        method, module, _ = self.reset_method(backend)
        with (
            patch.dict(sys.modules, {"torch_npu": module}),
            patch.object(recovery.dist, "destroy_process_group"),
        ):
            recovery.abort_survivor(scheduler, SimpleNamespace(membership_epoch=2))
            try:
                reset = self.worker(lambda: method(SimpleNamespace(gpu_id=0)))
                reset.result(timeout=2)
                self.assertFalse(scheduler._ft_candidate_cleanup_done.is_set())
            finally:
                constructor.set_result(None)
                self.assertTrue(scheduler._ft_candidate_cleanup_done.wait(3))
        backend.stop_device.assert_called_once()

    def test_candidate_creation_finishes_before_device_reset_reads_registry(self):
        from torch.distributed.distributed_c10d import _world

        entered, attempted, release = (threading.Event() for _ in range(3))
        self.addCleanup(release.set)
        created = object()

        def create(**_):
            entered.set()
            if not release.wait(3):
                raise TimeoutError("constructor release missing")
            return created

        @contextmanager
        def reset_lock():
            attempted.set()
            with original_lock():
                yield

        original_lock = lifecycle.npu_group_lifecycle_lock
        utils = ModuleType("sglang.srt.utils")
        utils.init_custom_process_group = create
        context, _ = self.candidate()
        backend = SimpleNamespace(stop_device=Mock(), restart_device=Mock())
        method, module, _ = self.reset_method(backend)
        with (
            patch.dict(sys.modules, {"torch_npu": module, utils.__name__: utils}),
            patch.object(
                recovery.dist, "PrefixStore", side_effect=lambda *args: Mock()
            ),
            patch.dict(_world.pg_group_ranks, clear=True),
            patch.object(lifecycle, "npu_group_lifecycle_lock", reset_lock),
        ):
            construction = self.worker(
                lambda: context.group("world", (0, 1, 2, 3), "gloo")
            )
            try:
                self.assertTrue(entered.wait(2))
                reset = self.worker(lambda: method(SimpleNamespace(gpu_id=0)))
                self.assertTrue(attempted.wait(2))
                backend.stop_device.assert_not_called()
            finally:
                release.set()
            self.assertIs(construction.result(timeout=3), created)
            reset.result(timeout=3)
        backend.stop_device.assert_called_once()

    def test_cancelled_candidate_waiting_for_device_lock_does_not_register(self):
        attempted = threading.Event()
        original_lock = lifecycle.npu_group_lifecycle_lock

        @contextmanager
        def candidate_lock():
            attempted.set()
            with original_lock():
                yield

        utils = ModuleType("sglang.srt.utils")
        utils.init_custom_process_group = Mock()
        context, _ = self.candidate()
        with (
            patch.dict(sys.modules, {utils.__name__: utils}),
            patch.object(recovery, "npu_group_lifecycle_lock", candidate_lock),
        ):
            with original_lock():
                construction = self.worker(
                    lambda: context.group("world", (0, 1, 2, 3), "gloo")
                )
                self.assertTrue(attempted.wait(2))
                context.cancelled.set()
            with self.assertRaisesRegex(RuntimeError, "cancelled"):
                construction.result(timeout=3)
        utils.init_custom_process_group.assert_not_called()
        self.assertEqual(context.groups, {})


if __name__ == "__main__":
    unittest.main()
