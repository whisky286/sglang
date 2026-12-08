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
        self.remote_num_tokens = None

    def gather(self, output, local, **kwargs):
        self.calls.append((kwargs["group"], local.clone()))
        rows = local.repeat(len(self.comm.active_original_ranks), 1)
        if local.numel() == 9:
            rows[-1, -2:] = torch.tensor(self.remote_epochs)
        if self.remote_num_tokens is not None:
            rows[-1, :2] = self.remote_num_tokens
        output.copy_(rows.flatten())

    def run_raw(self, epochs, callback, *, pause_pending=False, attn_tp_size=1):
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
        idle_batch = SimpleNamespace(global_num_tokens=None)
        result = self.ns["prepare_mlp_sync_batch_raw"](
            None if pause_pending else batch,
            dp_size=4,
            attn_tp_size=attn_tp_size,
            attn_cp_size=1,
            tp_group=self.tp,
            get_idle_batch=Mock(return_value=idle_batch),
            disable_cuda_graph=True,
            require_mlp_tp_gather=True,
            disable_overlap_schedule=True,
            offload_tags=set(),
            recovery_epochs=epochs,
            on_recovery_boundary=callback,
        )
        self.assertIs(result, idle_batch if pause_pending else batch)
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
        callback.assert_called_once_with((2, 0), False)
        self.assertEqual(len(self.calls), 1)

    def test_pause_without_consensus_runs_idle_and_does_not_switch(self):
        self.remote_num_tokens = 2
        callback = Mock(return_value=False)
        batch = self.run_raw((0, 2), callback, pause_pending=True)
        callback.assert_called_once_with((0, 2), False)
        self.assertEqual(batch.global_num_tokens, [0, 0, 0, 2])
        self.assertEqual(len(self.calls), 1)

    def test_all_survivors_pause_on_same_epoch_without_switching_groups(self):
        self.remote_epochs = (0, 2)
        callback = Mock(return_value=True)
        # 所有成员都已停止选择真实任务；这次交换只完成暂停，不重建组。
        self.assertIsNone(
            self.ns["prepare_mlp_sync_batch_raw"](
                None,
                dp_size=4,
                attn_tp_size=1,
                attn_cp_size=1,
                tp_group=self.tp,
                get_idle_batch=Mock(),
                disable_cuda_graph=True,
                require_mlp_tp_gather=True,
                disable_overlap_schedule=True,
                offload_tags=set(),
                recovery_epochs=(0, 2),
                on_recovery_boundary=callback,
            )
        )
        callback.assert_called_once_with((0, 2), True)
        self.assertEqual([x[0] for x in self.calls], ["old"])

    def test_different_pause_epochs_do_not_form_consensus(self):
        self.remote_epochs = (0, 4)
        callback = Mock(return_value=False)
        self.run_raw((0, 2), callback)
        callback.assert_called_once_with((0, 4), False)

    def test_pause_consensus_uses_gathered_members_not_padded_slots_or_tp_mask(self):
        for attn_tp_size, mask in (
            (4, [1, 0, 1, 1]),  # 16个任务量槽位，实际只有3个存活成员。
            (1, [1, 1, 1, 1]),  # 原TP组仍含已移除成员。
            (1, [1, 1, 0, 1]),  # 旧mask还可能隐藏真正参加交换的成员。
            (1, [1, 0, 1, 0]),  # 隐藏尚未申请暂停的成员也不能提前判定全员就绪。
        ):
            for remote_epoch in (0, 2, 4):
                with self.subTest(
                    attn_tp_size=attn_tp_size, mask=mask, remote_epoch=remote_epoch
                ):
                    self.tp.active_ranks_cpu = torch.tensor(mask)
                    self.remote_epochs = (0, remote_epoch)
                    callback = Mock(return_value=False)
                    self.calls.clear()
                    self.run_raw((0, 2), callback, attn_tp_size=attn_tp_size)
                    callback.assert_called_once_with(
                        (0, max(2, remote_epoch)), remote_epoch == 2
                    )
                    self.assertEqual(len(self.calls), 1)

    def test_gathered_prepare_marker_is_not_lost_when_tp_mask_is_stale(self):
        self.comm.active_original_ranks = (0, 3)
        self.tp.active_ranks_cpu = torch.tensor([1, 0, 0, 0])
        self.remote_epochs = (4, 0)
        callback = Mock(return_value=False)
        self.run_raw((0, 0), callback)
        callback.assert_called_once_with((4, 0), False)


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
            running_batch=object(),
            last_batch=object(),
        )

    def request(self, command="recover_pause", epoch=2):
        return FaultToleranceCommandReqInput(
            request_id=command,
            command=command,
            target_ranks=[0],
            membership_epoch=epoch,
            active_mask=[True] * 4,
        )

    def command(self, scheduler, request):
        method = load_method(
            "python/sglang/srt/managers/scheduler.py",
            "Scheduler",
            "_handle_npu_recovery_command",
            {
                "logger": logging.getLogger(__name__),
                "FaultToleranceCommandReqOutput": FaultToleranceCommandReqOutput,
            },
        )
        return method(scheduler, request)

    def comm(self, generation=1):
        return patch(
            "sglang.srt.fault_tolerance.npu_communication.get_npu_ft_communication",
            return_value=SimpleNamespace(
                generation=generation, timeout_sec=30, mlp_sync_group="cpu"
            ),
        )

    def test_pause_waits_for_all_peers_without_installing_or_acknowledging(self):
        scheduler = self.scheduler()
        scheduler._ft_pending_pause = self.request()
        with self.comm(), patch.object(recovery, "install_survivor") as install:
            self.assertFalse(recovery.apply_recovery_boundary(scheduler, (0, 2), False))
        self.assertFalse(scheduler._engine_paused)
        install.assert_not_called()
        scheduler.ipc_channels.send_to_tokenizer.send_output.assert_not_called()
        self.assertEqual(recovery.recovery_epochs(scheduler), (0, 2))

    def test_consensus_only_pauses_and_acks_with_batches_and_old_group_retained(self):
        scheduler = self.scheduler()
        scheduler._ft_pending_pause = self.request()
        running, last = scheduler.running_batch, scheduler.last_batch
        with self.comm() as comm, patch.object(recovery, "install_survivor") as install:
            self.assertTrue(recovery.apply_recovery_boundary(scheduler, (0, 2), True))
        self.assertTrue(scheduler._engine_paused)
        self.assertEqual(scheduler._ft_recovery_epoch, 2)
        self.assertEqual(comm.return_value.generation, 1)
        self.assertIs(scheduler.running_batch, running)
        self.assertIs(scheduler.last_batch, last)
        install.assert_not_called()
        sender = scheduler.ipc_channels.send_to_tokenizer.send_output
        sender.assert_called_once()
        self.assertTrue(sender.call_args.args[0].success)
        self.assertEqual(recovery.recovery_epochs(scheduler), (0, 0))

    def test_consensus_requires_a_local_pause_request(self):
        with self.comm(), self.assertRaisesRegex(ValueError, "matching local request"):
            recovery.apply_recovery_boundary(self.scheduler(), (0, 2), True)

    def test_pause_step_runs_idle_and_preserves_request_batches(self):
        scheduler = self.scheduler()
        scheduler._ft_pending_pause = self.request()
        running, last = scheduler.running_batch, scheduler.last_batch
        scheduler.get_next_batch_to_run = Mock()
        idle = object()
        scheduler.dp_attn_adapter = SimpleNamespace(
            prepare_mlp_sync_batch=Mock(return_value=idle)
        )
        scheduler.run_batch = Mock(return_value="idle-result")
        scheduler.process_batch_result = Mock()
        self.assertTrue(recovery.run_recovery_pause_step(scheduler))
        scheduler.get_next_batch_to_run.assert_not_called()
        scheduler.run_batch.assert_called_once_with(idle)
        scheduler.process_batch_result.assert_called_once_with(idle, "idle-result")
        self.assertIs(scheduler.running_batch, running)
        self.assertIs(scheduler.last_batch, last)

    def test_completed_pause_does_not_run_another_model_step(self):
        scheduler = self.scheduler()
        scheduler._ft_pending_pause = self.request()
        scheduler.dp_attn_adapter = SimpleNamespace(
            prepare_mlp_sync_batch=Mock(return_value=None)
        )
        scheduler.run_batch = Mock()
        self.assertTrue(recovery.run_recovery_pause_step(scheduler))
        scheduler.run_batch.assert_not_called()
        scheduler._engine_paused = True
        self.assertFalse(recovery.run_recovery_pause_step(scheduler))

    def test_switch_requires_completed_pause(self):
        with self.assertRaisesRegex(ValueError, "matching completed pause"):
            recovery.complete_recovery_switch(
                self.scheduler(), self.request("recover_switch"), survivor=True
            )

    def test_health_check_does_not_resume_or_unfreeze_before_resume_command(self):
        scheduler = self.scheduler()
        scheduler._engine_paused = True
        scheduler._ft_recovery_epoch = 2
        with (
            patch.object(recovery, "install_survivor"),
            patch.object(recovery, "validate_cohort"),
            patch.object(recovery, "cleanup_retired_resources") as cleanup,
        ):
            recovery.complete_recovery_switch(
                scheduler, self.request("recover_switch"), survivor=True
            )
        cleanup.assert_called_once_with(scheduler)
        self.assertTrue(scheduler._engine_paused)
        self.assertTrue(scheduler._ft_recovery_validated)
        self.assertTrue(scheduler.tp_worker.model_runner._npu_ft_preparing)

    def test_failed_health_check_preserves_pause_and_does_not_ack_success(self):
        scheduler = self.scheduler()
        scheduler._engine_paused = True
        scheduler._ft_recovery_epoch = 2
        with (
            self.comm(),
            patch.object(recovery, "install_survivor"),
            patch.object(
                recovery, "validate_cohort", side_effect=RuntimeError("bad HCCL")
            ),
            patch.object(recovery, "cleanup_retired_resources") as cleanup,
        ):
            result = self.command(scheduler, self.request("recover_switch"))
        cleanup.assert_not_called()
        self.assertFalse(result.success)
        self.assertTrue(scheduler._engine_paused)
        self.assertFalse(getattr(scheduler, "_ft_recovery_validated", False))

    def test_cleanup_failure_does_not_acknowledge_validated_recovery(self):
        scheduler = self.scheduler()
        scheduler._engine_paused = True
        scheduler._ft_recovery_epoch = 2
        with (
            self.comm(),
            patch.object(recovery, "install_survivor"),
            patch.object(recovery, "validate_cohort"),
            patch.object(
                recovery,
                "cleanup_retired_resources",
                side_effect=RuntimeError("old Gloo still owned"),
            ),
        ):
            result = self.command(scheduler, self.request("recover_switch"))
        self.assertFalse(result.success)
        self.assertTrue(scheduler._engine_paused)
        self.assertFalse(getattr(scheduler, "_ft_recovery_validated", False))

    def test_joiner_validates_in_standby_without_resuming_early(self):
        scheduler = self.scheduler()
        scheduler.server_args._npu_ft_recovery = {"plan": {"membership_epoch": 2}}
        scheduler._engine_paused = True
        scheduler._ft_recovery_epoch = 2
        with (
            self.comm(2),
            patch.object(recovery, "install_survivor") as install,
            patch.object(recovery, "validate_cohort") as validate,
            patch.object(recovery, "cleanup_retired_resources"),
        ):
            self.assertTrue(
                self.command(scheduler, self.request("recover_switch")).success
            )
        self.assertTrue(scheduler._engine_paused)
        validate.assert_called_once()
        install.assert_not_called()

    def test_late_pause_after_abort_is_rejected(self):
        scheduler = self.scheduler()
        with (
            self.comm(),
            patch.object(recovery, "poll_survivor", side_effect=ValueError("aborted")),
        ):
            result = self.command(scheduler, self.request())
        self.assertFalse(result.success)
        self.assertFalse(scheduler._engine_paused)
        self.assertEqual(recovery.recovery_epochs(scheduler), (0, 0))

    def test_ready_member_records_pause_without_acknowledging_early(self):
        scheduler = self.scheduler()
        with self.comm(), patch.object(recovery, "poll_survivor", return_value="ready"):
            self.assertIsNone(self.command(scheduler, self.request()))
        self.assertFalse(scheduler._engine_paused)
        self.assertEqual(recovery.recovery_epochs(scheduler), (0, 2))
        scheduler.ipc_channels.send_to_tokenizer.send_output.assert_not_called()

    def test_resume_waits_for_barrier_and_duplicate_does_not_repeat_barrier(self):
        scheduler = self.scheduler()
        scheduler._engine_paused = True
        scheduler._ft_recovery_epoch = 2
        scheduler._ft_recovery_validated = True

        def wait(**kwargs):
            self.assertTrue(scheduler._engine_paused)
            self.assertTrue(scheduler.tp_worker.model_runner._npu_ft_preparing)
            return True

        with self.comm(2), patch.object(recovery.dist, "barrier") as barrier:
            barrier.return_value.wait.side_effect = wait
            recovery.resume_recovery(scheduler, self.request("recover_resume"))
            recovery.resume_recovery(scheduler, self.request("recover_resume"))
        barrier.assert_called_once()
        self.assertFalse(scheduler._engine_paused)
        self.assertFalse(scheduler.tp_worker.model_runner._npu_ft_preparing)
        self.assertEqual(scheduler._ft_recovery_resumed_epoch, 2)

    def test_resume_timeout_or_unvalidated_epoch_keeps_pause(self):
        for valid in (True, False):
            scheduler = self.scheduler()
            scheduler._engine_paused = True
            scheduler._ft_recovery_epoch = 2
            scheduler._ft_recovery_validated = valid
            with self.comm(2), patch.object(recovery.dist, "barrier") as barrier:
                barrier.return_value.wait.return_value = False
                with self.assertRaises((ValueError, TimeoutError)):
                    recovery.resume_recovery(scheduler, self.request("recover_resume"))
                if not valid:
                    barrier.assert_not_called()
            self.assertTrue(scheduler._engine_paused)

    def test_duplicate_pause_after_resume_does_not_pause_again(self):
        scheduler = self.scheduler()
        scheduler._ft_recovery_epoch = 2
        scheduler._ft_recovery_resumed_epoch = 2
        with self.comm(2), patch.object(recovery, "poll_survivor") as poll:
            self.assertTrue(recovery.request_recovery_pause(scheduler, self.request()))
        poll.assert_not_called()
        self.assertFalse(scheduler._engine_paused)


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
