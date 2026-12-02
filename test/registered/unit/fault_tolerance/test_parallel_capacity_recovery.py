"""验证准备期间接入、执行边界、候选隔离和失败清理，不模拟 NPU 数值正确性。"""

import asyncio
import logging
import sys
import threading
import unittest
from concurrent.futures import Future
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import torch
from test_npu_serving_recovery import load_method, make_manager

from sglang.srt.fault_tolerance import npu_recovery as recovery
from sglang.srt.fault_tolerance.recovery import RankRecoveryPlan
from sglang.srt.managers.io_struct import (
    FaultToleranceCommandReqInput,
    FaultToleranceCommandReqOutput,
    ProcessActiveRanksOutput,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="stage-a-test-cpu")


def request(command, epoch=2):
    return FaultToleranceCommandReqInput(
        request_id=command,
        command=command,
        target_ranks=[0, 1, 3],
        membership_epoch=epoch,
        previous_active_mask=[True, True, False, True],
        active_mask=[True] * 4,
    )


class TestParallelControl(unittest.IsolatedAsyncioTestCase, CustomTestCase):
    async def test_prepare_accepts_requests_and_switch_keeps_existing_requests(self):
        manager = make_manager()
        manager.state.serving_membership_epoch = 1
        requests = {"existing": object()}
        manager.pending_requests = lambda: bool(requests)
        preparing = asyncio.Event()
        release = asyncio.Event()
        events = []

        async def command(**kw):
            events.append(kw["command"])
            if kw["command"] == "recover_poll":
                self.assertFalse(manager.should_reject_admission())
                preparing.set()
                await release.wait()
            elif kw["command"] in (
                "recover_pause",
                "recover_install",
                "recover_validate",
                "recover_commit",
            ):
                self.assertTrue(manager.should_reject_admission())
                self.assertIn("existing", requests)
            return set(kw["target_ranks"])

        manager._send_command_collect = AsyncMock(side_effect=command)
        manager._publish_route_dp_mask = AsyncMock()
        task = asyncio.create_task(
            manager.apply({"instruction": "recover", "params": {"ranks": [2]}})
        )
        await preparing.wait()
        self.assertEqual(manager.state.membership_epoch, 2)
        self.assertEqual(manager.state.serving_membership_epoch, 1)
        requests["arrived_during_prepare"] = object()
        self.assertFalse(manager.should_reject_admission())
        self.assertEqual(
            (await manager.apply({"instruction": "recover", "params": {"ranks": [2]}}))[
                0
            ],
            409,
        )
        release.set()
        code, body = await task
        self.assertEqual(code, 200)
        self.assertEqual(manager.state.serving_membership_epoch, 2)
        self.assertEqual(len(requests), 2)
        self.assertNotIn("recover_check_idle", events)
        self.assertEqual(
            events,
            [
                "recover_prepare",
                "recover_poll",
                "recover_pause",
                "recover_install",
                "recover_validate",
                "recover_commit",
            ],
        )
        self.assertGreaterEqual(
            body["recovery_timings"]["total_sec"],
            body["recovery_timings"]["prepare_sec"],
        )

    async def test_prepare_failure_timeout_incident_and_cancel_do_not_failstop(self):
        for mode in (
            "prepare_error",
            "load_error",
            "timeout",
            "joiner_exit",
            "survivor_fault",
            "cancel",
        ):
            with self.subTest(mode=mode):
                manager = make_manager()
                manager._failstop = Mock(
                    side_effect=AssertionError("prepare must keep survivors")
                )
                polling = asyncio.Event()

                async def command(**kw):
                    if kw["command"] == "recover_prepare" and mode == "prepare_error":
                        raise RuntimeError("bad candidate")
                    if kw["command"] == "recover_poll":
                        polling.set()
                        if mode == "load_error":
                            raise RuntimeError("weight load failed")
                        if mode == "joiner_exit":
                            manager.observe_process_active_ranks(
                                ProcessActiveRanksOutput(
                                    ranks=[2], active=False, membership_epoch=2
                                )
                            )
                            return set(kw["target_ranks"])
                        if mode == "survivor_fault":
                            manager.state.observe_rank_fault(0)
                            return set(kw["target_ranks"])
                        await asyncio.Event().wait()
                    return set(kw["target_ranks"])

                manager._send_command_collect = AsyncMock(side_effect=command)
                task = asyncio.create_task(
                    manager.apply(
                        {
                            "instruction": "recover",
                            "params": {"ranks": [2], "timeout": 0.03},
                        }
                    )
                )
                if mode == "cancel":
                    await polling.wait()
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await task
                else:
                    code, _ = await task
                    self.assertEqual(code, 408 if mode == "timeout" else 503)
                self.assertFalse(manager.state.ft_operation_in_progress)
                self.assertEqual(manager.state.membership_epoch, 2)
                self.assertEqual(manager.state.serving_membership_epoch, 1)
                self.assertFalse(manager.state.expected_dp_mask[2])
                self.assertEqual(
                    manager.should_reject_admission(), mode == "survivor_fault"
                )
                self.assertTrue(manager.send_to_dpc.await_args.args[1].cancel)
                self.assertIn(
                    "recover_abort",
                    [
                        c.kwargs["command"]
                        for c in manager._send_command_collect.await_args_list
                    ],
                )
                manager._failstop.assert_not_called()

    async def test_delayed_cancelled_joiner_exit_keeps_admission_open(self):
        manager = make_manager()
        manager.state.cluster_paused = False
        manager.observe_process_active_ranks(
            ProcessActiveRanksOutput(ranks=[2], active=False, membership_epoch=2)
        )
        self.assertFalse(manager.state.has_incident())
        self.assertFalse(manager.should_reject_admission())

    async def test_cancel_after_pause_does_not_claim_rollback(self):
        manager = make_manager()
        paused = asyncio.Event()

        async def command(**kw):
            if kw["command"] == "recover_install":
                paused.set()
                await asyncio.Event().wait()
            return set(kw["target_ranks"])

        manager._send_command_collect = AsyncMock(side_effect=command)
        manager._failstop = Mock(side_effect=RuntimeError("stopped"))
        task = asyncio.create_task(
            manager.apply({"instruction": "recover", "params": {"ranks": [2]}})
        )
        await paused.wait()
        task.cancel()
        with self.assertRaisesRegex(RuntimeError, "stopped"):
            await task
        self.assertTrue(manager.should_reject_admission())
        self.assertTrue(manager.state.ft_operation_in_progress)


class TestParallelRuntime(CustomTestCase):
    def metadata_module(self, metadata):
        module = ModuleType("sglang.srt.eplb.expert_location")
        module.get_global_expert_location_metadata = lambda: metadata
        module.ExpertLocationMetadata = SimpleNamespace(
            init_for_rank_recovery=lambda *a, **kw: metadata
        )
        return module

    def scheduler(self):
        metadata = SimpleNamespace(
            physical_to_logical_map_cpu=torch.tensor([[0, 1, 2, 3]])
        )
        runner = SimpleNamespace(
            server_args=Mock(),
            max_total_num_tokens=64,
            ps=SimpleNamespace(moe_ep_rank=0, gpu_id=0),
        )
        scheduler = SimpleNamespace(tp_worker=SimpleNamespace(model_runner=runner))
        comm = SimpleNamespace(
            active_original_ranks=(0, 1, 3),
            original_rank=0,
            generation=1,
            timeout_sec=1,
            mlp_sync_group=Mock(),
            store=Mock(),
        )
        comm.store.check.return_value = True
        return scheduler, metadata, comm

    def test_background_construction_never_installs_serving_objects(self):
        scheduler, metadata, comm = self.scheduler()
        entered, release = threading.Event(), threading.Event()
        active = object()
        contexts = []

        def group(context, *args):
            contexts.append(context)
            entered.set()
            if not release.wait(2):
                raise TimeoutError("test release missing")
            return Mock()

        with (
            patch.dict(
                sys.modules,
                {"sglang.srt.eplb.expert_location": self.metadata_module(metadata)},
            ),
            patch(
                "sglang.srt.fault_tolerance.npu_communication.get_npu_ft_communication",
                return_value=comm,
            ),
            patch.object(recovery, "_groups", active),
            patch.object(torch, "npu", SimpleNamespace(set_device=Mock()), create=True),
            patch.object(recovery.RecoveryGroups, "group", group),
            patch.object(recovery.RecoveryGroups, "install_default") as install,
        ):
            try:
                recovery.prepare_survivor(scheduler, request("recover_prepare"))
                self.assertTrue(entered.wait(1))
                self.assertFalse(scheduler._ft_candidate_future.done())
                self.assertIs(recovery._groups, active)
                self.assertTrue(scheduler.tp_worker.model_runner._npu_ft_preparing)
                install.assert_not_called()
                self.assertEqual(
                    recovery.poll_survivor(scheduler, request("recover_poll")),
                    "preparing",
                )
            finally:
                release.set()
                scheduler._ft_candidate_future.result(timeout=2)
            scheduler._ft_candidate.snapshot = lambda: {
                "physical_to_logical_map": metadata.physical_to_logical_map_cpu.tolist()
            }
            self.assertEqual(
                recovery.poll_survivor(scheduler, request("recover_poll")), "ready"
            )
            metadata.physical_to_logical_map_cpu[0, 0] = 9
            with self.assertRaisesRegex(ValueError, "mapping changed"):
                recovery.poll_survivor(scheduler, request("recover_poll"))
            install.assert_not_called()

    def test_abort_blocks_late_poll_and_destroys_only_candidate_groups(self):
        scheduler, _, _ = self.scheduler()
        candidate = recovery.RecoveryGroups(
            Mock(), RankRecoveryPlan(2, (True, True, False, True), (2,)), 0, 1
        )
        group = Mock()
        candidate.groups["candidate"] = group
        scheduler._ft_candidate = candidate
        scheduler._ft_candidate_aborted = False
        scheduler._ft_candidate_future = Future()
        with patch.object(recovery.dist, "destroy_process_group") as destroy:
            recovery.abort_survivor(scheduler, request("recover_abort"))
            self.assertFalse(scheduler._ft_candidate_cleanup_done.is_set())
            with self.assertRaisesRegex(ValueError, "aborted"):
                recovery.poll_survivor(scheduler, request("recover_poll"))
            scheduler._ft_candidate_future.set_result(None)
            self.assertTrue(scheduler._ft_candidate_cleanup_done.wait(2))
            destroy.assert_called_once_with(group)
        with self.assertRaisesRegex(ValueError, "stale"):
            recovery.abort_survivor(scheduler, request("recover_abort", 1))
        self.assertFalse(scheduler.tp_worker.model_runner._npu_ft_preparing)

    def test_pause_signal_stops_all_members_at_the_same_execution_boundary(self):
        for received_local in (False, True):
            with self.subTest(received_local=received_local):
                scheduler, _, comm = self.scheduler()
                scheduler.server_args = SimpleNamespace(enable_npu_ft_recovery=True)
                scheduler.ps = SimpleNamespace(dp_rank=0)
                scheduler._engine_paused = False
                scheduler._ft_candidate = SimpleNamespace(
                    plan=SimpleNamespace(membership_epoch=2)
                )
                scheduler.device_module = Mock()
                scheduler.ipc_channels = Mock()
                scheduler.running_batch = object()
                scheduler.req_to_token_pool = object()
                saved = scheduler.running_batch, scheduler.req_to_token_pool
                if received_local:
                    scheduler._ft_pending_pause = request("recover_pause")

                def gather(output, local, **kw):
                    output.copy_(torch.tensor([0, 2, 0, 0, 0, 0]))

                with (
                    patch(
                        "sglang.srt.fault_tolerance.npu_communication.get_npu_ft_communication",
                        return_value=comm,
                    ),
                    patch(
                        "sglang.srt.fault_tolerance.npu_communication.all_gather_into_tensor_with_timeout",
                        side_effect=gather,
                    ),
                ):
                    recovery.pause_at_execution_boundary(scheduler)
                self.assertTrue(scheduler._engine_paused)
                self.assertEqual(scheduler._ft_recovery_epoch, 2)
                self.assertEqual(
                    saved, (scheduler.running_batch, scheduler.req_to_token_pool)
                )
                self.assertEqual(
                    scheduler.ipc_channels.send_to_tokenizer.send_output.call_count,
                    int(received_local),
                )

    def test_health_forward_restores_live_request_table_on_success_and_failure(self):
        distributed = ModuleType("sglang.srt.distributed.parallel_state")
        group = SimpleNamespace(device_group=Mock())
        distributed.get_moe_ep_group = lambda: group
        distributed.get_tp_group = lambda: group
        distributed.get_world_group = lambda: group
        comm = SimpleNamespace(
            generation=2,
            original_rank=0,
            active_original_ranks=(0, 1, 2, 3),
            mlp_sync_group=Mock(),
        )
        for failure in (False, True):
            with self.subTest(failure=failure):
                table = torch.tensor([[7, 8], [9, 10]])
                original = table.clone()

                def forward(mask):
                    self.assertEqual(table[0, 0], 0)
                    if failure:
                        raise RuntimeError("NPU forward failed")
                    return SimpleNamespace(
                        logits_output=SimpleNamespace(
                            next_token_logits=torch.tensor([1.0])
                        )
                    )

                runner = SimpleNamespace(
                    device="cpu",
                    run_npu_fault_tolerance_dummy_batch=forward,
                    synchronize_npu_fault_tolerance_health_gate=Mock(),
                )
                scheduler = SimpleNamespace(
                    tp_worker=SimpleNamespace(model_runner=runner),
                    forward_stream_ctx=nullcontext(),
                    req_to_token_pool=SimpleNamespace(req_to_token=table),
                )
                with (
                    patch.dict(sys.modules, {distributed.__name__: distributed}),
                    patch(
                        "sglang.srt.fault_tolerance.npu_communication.get_npu_ft_communication",
                        return_value=comm,
                    ),
                    patch.object(recovery.dist, "barrier"),
                    patch.object(
                        recovery.dist,
                        "all_reduce",
                        side_effect=lambda tensor, **kw: tensor.fill_(10),
                    ),
                ):
                    if failure:
                        with self.assertRaisesRegex(RuntimeError, "forward failed"):
                            recovery.validate_cohort(
                                scheduler, request("recover_validate")
                            )
                    else:
                        recovery.validate_cohort(scheduler, request("recover_validate"))
                self.assertTrue(torch.equal(table, original))

    def test_stale_control_messages_do_not_pause_current_membership(self):
        method = load_method(
            "python/sglang/srt/managers/scheduler.py",
            "Scheduler",
            "_handle_npu_recovery_command",
            {
                "FaultToleranceCommandReqOutput": FaultToleranceCommandReqOutput,
                "logger": logging.getLogger(__name__),
            },
        )
        scheduler = SimpleNamespace(
            server_args=SimpleNamespace(enable_npu_ft_recovery=True),
            ps=SimpleNamespace(dp_rank=0),
            _engine_paused=False,
        )
        with patch(
            "sglang.srt.fault_tolerance.npu_communication.get_npu_ft_communication",
            return_value=SimpleNamespace(generation=4),
        ):
            for command in (
                "recover_prepare",
                "recover_pause",
                "recover_install",
                "recover_validate",
                "recover_commit",
                "recover_abort",
            ):
                self.assertFalse(method(scheduler, request(command, 2)).success)
                self.assertFalse(scheduler._engine_paused)

    def test_startup_failure_reports_exit_without_stopping_dpc(self):
        fail = Mock()
        method = load_method(
            "python/sglang/srt/managers/data_parallel_controller.py",
            "DataParallelController",
            "poll_npu_recovery_startup",
            {"time": SimpleNamespace(monotonic=lambda: 10)},
        )
        for mode in ("eof", "timeout", "error"):
            with self.subTest(mode=mode):
                reader = Mock()
                reader.poll.return_value = mode != "timeout"
                reader.recv.side_effect = EOFError() if mode == "eof" else None
                reader.recv.return_value = {"status": "failed"}
                dpc = SimpleNamespace(
                    _npu_recovery_readers={2: (reader, 5)},
                    _npu_recovery_startup_failed=fail,
                )
                method(dpc)
                self.assertFalse(dpc._npu_recovery_readers)
                reader.close.assert_called_once()
        self.assertEqual(fail.call_count, 3)


if __name__ == "__main__":
    unittest.main()
