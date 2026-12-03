"""验证复用MLP交换、边界内切换和迟到消息；不模拟NPU数值正确性。"""

import ast
import asyncio
import logging
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Optional
from unittest.mock import AsyncMock, Mock, patch

import torch
from test_npu_serving_recovery import load_method, make_manager

from sglang.srt.fault_tolerance import npu_recovery as recovery
from sglang.srt.managers.io_struct import (
    FaultToleranceCommandReqInput,
    FaultToleranceCommandReqOutput,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
ROOT = Path(__file__).resolve().parents[4]


def mlp_namespace():
    """执行实际MLP类和函数，仅隔离调度器/加速器导入。"""
    source = ROOT / "python/sglang/srt/managers/scheduler_components/dp_attn.py"
    names = {"MLPSyncBatchInfo", "prepare_mlp_sync_batch_raw"}
    nodes = [
        n
        for n in ast.parse(source.read_text()).body
        if getattr(n, "name", None) in names
    ]
    ns = {
        "torch": torch,
        "dataclass": dataclass,
        "Optional": Optional,
        "Callable": Callable,
        "_ENABLE_METRICS_DP_ATTENTION": False,
        "world_dp_gather_enabled": lambda: False,
        "cuda_graph_fully_disabled": lambda: True,
        "check_cuda_graph_backend": lambda *args: False,
        "Phase": SimpleNamespace(PREFILL=0),
        "Backend": SimpleNamespace(BREAKABLE=0),
        "ForwardMode": SimpleNamespace(
            IDLE=SimpleNamespace(value=0), EXTEND=1, MIXED=2
        ),
        "envs": SimpleNamespace(
            SGLANG_SCHEDULER_SKIP_ALL_GATHER=SimpleNamespace(get=lambda: False)
        ),
        "TboDPAttentionPreparer": lambda: SimpleNamespace(
            prepare_all_gather=lambda batch: (True, 0),
            compute_output=lambda info: (None, 0),
        ),
        "SchedulerRecvSkipper": SimpleNamespace(derive_forward_mode=lambda info: 0),
        "_update_gather_batch": lambda batch, info, *args: setattr(
            batch, "global_num_tokens", info.global_num_tokens
        ),
    }
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            )
        ]
        + nodes,
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(source), "exec"), ns)
    return ns


class TestInbandMLP(CustomTestCase):
    def setUp(self):
        self.ns = mlp_namespace()
        self.comm = SimpleNamespace(
            active_original_ranks=(0, 2, 3), mlp_sync_group="old", generation=1
        )
        self.tp = SimpleNamespace(
            active_ranks_cpu=torch.tensor([1, 0, 1, 1]),
            device_group="device",
            device="cpu",
        )
        self.calls = []
        self.ns["get_tp_group"] = lambda: self.tp
        self.ns["get_npu_ft_communication"] = lambda: self.comm
        self.ns["all_gather_into_tensor_with_timeout"] = self.gather
        self.remote_epochs = (0, 0)

    def gather(self, output, local, **kwargs):
        self.calls.append((kwargs["group"], local.clone()))
        rows = local.repeat(len(self.comm.active_original_ranks), 1)
        if local.numel() == 9:
            rows[:, -2:] = 0
            rows[-1, -2:] = torch.tensor(self.remote_epochs)
        output.copy_(rows.flatten())

    def run_raw(self, epochs, callback):
        mode = SimpleNamespace(
            is_prebuilt=lambda: False,
            is_idle=lambda: False,
            is_decode=lambda: True,
            is_decode_or_idle=lambda: True,
            is_extend=lambda: False,
        )
        batch = SimpleNamespace(
            forward_mode=mode, batch_size=lambda: 2, reqs=[object()], kv=object()
        )
        result = self.ns["prepare_mlp_sync_batch_raw"](
            batch,
            dp_size=4,
            attn_tp_size=1,
            attn_cp_size=1,
            tp_group=self.tp,
            get_idle_batch=Mock(),
            disable_cuda_graph=True,
            require_mlp_tp_gather=True,
            disable_overlap_schedule=True,
            offload_tags=set(),
            recovery_epochs=epochs,
            on_recovery_boundary=callback,
        )
        self.assertIs(result, batch)
        return result

    def test_healthy_step_has_one_collective_and_no_boundary_action(self):
        callback = Mock()
        batch = self.run_raw((0, 0), callback)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.calls[0][1].numel(), 9)
        self.assertEqual(batch.global_num_tokens, [2, 0, 2, 2])
        callback.assert_not_called()

    def test_disabled_recovery_keeps_original_seven_fields_and_one_collective(self):
        self.run_raw(None, None)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.calls[0][1].numel(), 7)

    def test_prepare_from_one_peer_reaches_boundary_without_extra_collective(self):
        self.remote_epochs = (2, 0)
        callback = Mock(return_value=False)
        self.run_raw((0, 0), callback)
        callback.assert_called_once_with((2, 0))
        self.assertEqual(len(self.calls), 1)

    def test_switch_preserves_selected_batch_and_refreshes_full_membership_before_forward(
        self,
    ):
        self.remote_epochs = (0, 2)

        def switch(epochs):
            self.assertEqual(epochs, (0, 2))
            self.comm.active_original_ranks = (0, 1, 2, 3)
            self.comm.mlp_sync_group = "new"
            self.tp.active_ranks_cpu.fill_(1)
            self.remote_epochs = (0, 0)
            return True

        callback = Mock(side_effect=switch)
        batch = self.run_raw((0, 0), callback)
        self.assertEqual([x[0] for x in self.calls], ["old", "new"])
        self.assertEqual(batch.global_num_tokens, [2, 2, 2, 2])
        self.assertEqual(len(batch.reqs), 1)
        callback.assert_called_once()


class TestSwitchBoundary(CustomTestCase):
    def scheduler(self):
        return SimpleNamespace(
            server_args=SimpleNamespace(
                enable_npu_ft_recovery=True, tp_size=4, override=Mock()
            ),
            ps=SimpleNamespace(dp_rank=0),
            device_module=Mock(),
            _engine_paused=False,
            tp_worker=SimpleNamespace(
                model_runner=SimpleNamespace(_npu_ft_preparing=True, eplb_manager=None)
            ),
            _ft_candidate=SimpleNamespace(plan=SimpleNamespace(membership_epoch=2)),
            ipc_channels=Mock(),
        )

    def test_survivor_switches_without_pausing_and_ack_is_after_health_check(self):
        for local in (False, True):
            with self.subTest(local=local):
                scheduler = self.scheduler()
                if local:
                    scheduler._ft_pending_switch = FaultToleranceCommandReqInput(
                        request_id="switch",
                        command="recover_switch",
                        target_ranks=[0],
                        membership_epoch=2,
                    )
                comm = SimpleNamespace(generation=1)
                order = []

                def install(*args):
                    self.assertFalse(scheduler._engine_paused)
                    comm.generation = 2
                    order.append("install")

                def validate(*args):
                    self.assertFalse(scheduler._engine_paused)
                    self.assertEqual(
                        scheduler.ipc_channels.send_to_tokenizer.send_output.call_count,
                        0,
                    )
                    order.append("health")

                with (
                    patch(
                        "sglang.srt.fault_tolerance.npu_communication.get_npu_ft_communication",
                        return_value=comm,
                    ),
                    patch.object(recovery, "install_survivor", side_effect=install),
                    patch.object(recovery, "validate_cohort", side_effect=validate),
                ):
                    self.assertTrue(recovery.apply_recovery_boundary(scheduler, (0, 2)))
                self.assertEqual(order, ["install", "health"])
                self.assertFalse(scheduler._engine_paused)
                self.assertEqual(
                    scheduler.ipc_channels.send_to_tokenizer.send_output.call_count,
                    int(local),
                )
                self.assertEqual(recovery.recovery_epochs(scheduler), (0, 0))

    def test_failed_health_check_never_acks_success_or_unfreezes_preparation(self):
        scheduler = self.scheduler()
        scheduler._ft_pending_switch = FaultToleranceCommandReqInput(
            request_id="switch",
            command="recover_switch",
            target_ranks=[0],
            membership_epoch=2,
        )
        with (
            patch(
                "sglang.srt.fault_tolerance.npu_communication.get_npu_ft_communication",
                return_value=SimpleNamespace(generation=1),
            ),
            patch.object(recovery, "install_survivor"),
            patch.object(
                recovery, "validate_cohort", side_effect=RuntimeError("bad HCCL")
            ),
            self.assertRaisesRegex(RuntimeError, "bad HCCL"),
        ):
            recovery.apply_recovery_boundary(scheduler, (0, 2))
        sender = scheduler.ipc_channels.send_to_tokenizer.send_output
        sender.assert_called_once()
        self.assertFalse(sender.call_args.args[0].success)
        self.assertTrue(scheduler.tp_worker.model_runner._npu_ft_preparing)

    def test_joiner_waits_in_validation_then_joins_scheduling(self):
        scheduler = self.scheduler()
        scheduler.server_args._npu_ft_recovery = {"plan": {"membership_epoch": 2}}
        scheduler._engine_paused = True
        method = load_method(
            "python/sglang/srt/managers/scheduler.py",
            "Scheduler",
            "_handle_npu_recovery_command",
            {
                "logger": logging.getLogger(__name__),
                "FaultToleranceCommandReqOutput": FaultToleranceCommandReqOutput,
            },
        )
        with (
            patch(
                "sglang.srt.fault_tolerance.npu_communication.get_npu_ft_communication",
                return_value=SimpleNamespace(generation=2),
            ),
            patch.object(recovery, "install_survivor") as install,
            patch.object(recovery, "validate_cohort") as validate,
        ):
            result = method(
                scheduler,
                FaultToleranceCommandReqInput(
                    request_id="switch",
                    command="recover_switch",
                    target_ranks=[0],
                    membership_epoch=2,
                ),
            )
        self.assertTrue(result.success)
        self.assertFalse(scheduler._engine_paused)
        validate.assert_called_once()
        install.assert_not_called()

    def test_late_switch_after_prepare_abort_is_rejected_without_pausing(self):
        scheduler = self.scheduler()
        method = load_method(
            "python/sglang/srt/managers/scheduler.py",
            "Scheduler",
            "_handle_npu_recovery_command",
            {
                "logger": logging.getLogger(__name__),
                "FaultToleranceCommandReqOutput": FaultToleranceCommandReqOutput,
            },
        )
        with (
            patch(
                "sglang.srt.fault_tolerance.npu_communication.get_npu_ft_communication",
                return_value=SimpleNamespace(generation=1),
            ),
            patch.object(recovery, "poll_survivor", side_effect=ValueError("aborted")),
        ):
            result = method(
                scheduler,
                FaultToleranceCommandReqInput(
                    request_id="late",
                    command="recover_switch",
                    target_ranks=[0],
                    membership_epoch=2,
                ),
            )
        self.assertFalse(result.success)
        self.assertFalse(scheduler._engine_paused)
        self.assertEqual(recovery.recovery_epochs(scheduler), (0, 0))

    def test_ready_survivor_records_switch_without_pausing_or_acknowledging_early(self):
        scheduler = self.scheduler()
        method = load_method(
            "python/sglang/srt/managers/scheduler.py",
            "Scheduler",
            "_handle_npu_recovery_command",
            {
                "logger": logging.getLogger(__name__),
                "FaultToleranceCommandReqOutput": FaultToleranceCommandReqOutput,
            },
        )
        request = FaultToleranceCommandReqInput(
            request_id="switch",
            command="recover_switch",
            target_ranks=[0],
            membership_epoch=2,
        )
        with (
            patch(
                "sglang.srt.fault_tolerance.npu_communication.get_npu_ft_communication",
                return_value=SimpleNamespace(generation=1),
            ),
            patch.object(recovery, "poll_survivor", return_value="ready"),
        ):
            self.assertIsNone(method(scheduler, request))
        self.assertFalse(scheduler._engine_paused)
        self.assertEqual(recovery.recovery_epochs(scheduler), (0, 2))
        scheduler.ipc_channels.send_to_tokenizer.send_output.assert_not_called()


class TestSwitchFailure(unittest.IsolatedAsyncioTestCase, CustomTestCase):
    async def test_failed_member_does_not_wait_for_other_members_stuck_in_switch(self):
        manager = make_manager()

        async def send(req):
            manager.handle_command_output(
                FaultToleranceCommandReqOutput(
                    request_id=req.request_id,
                    rank=0,
                    success=False,
                    message="bad domain",
                )
            )

        manager.send_to_scheduler = AsyncMock(side_effect=send)
        with self.assertRaisesRegex(RuntimeError, "bad domain"):
            await asyncio.wait_for(
                manager._send_command_collect(
                    command="recover_switch",
                    target_ranks=[0, 1, 2, 3],
                    timeout_sec=5,
                    membership_epoch=2,
                ),
                1,
            )
        self.assertFalse(manager._pending_commands)


if __name__ == "__main__":
    unittest.main()
