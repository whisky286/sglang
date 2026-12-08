"""验证准备期间接入、执行边界、候选隔离和失败清理，不模拟 NPU 数值正确性。"""

import asyncio
import logging
import os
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

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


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
    async def test_pause_or_resume_failure_stops_service_without_claiming_rollback(self):
        for stage in ("recover_pause", "recover_resume"):
            with self.subTest(stage=stage):
                manager = make_manager()

                async def command(**kw):
                    if kw["command"] == stage:
                        raise RuntimeError("member failed")
                    return set(kw["target_ranks"])

                manager._send_command_collect = AsyncMock(side_effect=command)
                manager._publish_route_dp_mask = AsyncMock()
                manager._failstop = Mock(side_effect=RuntimeError("fail-stop"))
                with self.assertRaisesRegex(RuntimeError, "fail-stop"):
                    await manager.apply(
                        {"instruction": "recover", "params": {"ranks": [2]}}
                    )
                self.assertEqual(manager._recovering_phase, "failed")
                self.assertTrue(manager.should_reject_admission())
                self.assertFalse(manager.state.expected_dp_mask[2])
                self.assertEqual(
                    manager._publish_route_dp_mask.await_count,
                    int(stage == "recover_resume"),
                )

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
            elif kw["command"] == "recover_switch":
                self.assertFalse(manager.should_reject_admission())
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
                "recover_switch",
                "recover_resume",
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

    async def test_cancel_during_switch_does_not_claim_rollback(self):
        manager = make_manager()
        paused = asyncio.Event()

        async def command(**kw):
            if kw["command"] == "recover_switch":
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

    def test_abort_partial_failure_keeps_only_groups_not_destroyed(self):
        scheduler, _, _ = self.scheduler()
        candidate = recovery.RecoveryGroups(
            Mock(), RankRecoveryPlan(2, (True, True, False, True), (2,)), 0, 1
        )
        failed, released = Mock(), Mock()
        candidate.groups = {"failed": failed, "released": released}
        scheduler._ft_candidate = candidate
        scheduler._ft_candidate_aborted = False
        scheduler._ft_candidate_future = Future()

        def destroy(group):
            if group is failed:
                raise RuntimeError("candidate destroy failed")

        with patch.object(
            recovery.dist, "destroy_process_group", side_effect=destroy
        ) as destroy_group:
            recovery.abort_survivor(scheduler, request("recover_abort"))
            scheduler._ft_candidate_future.set_result(None)
            for _ in range(200):
                if scheduler._ft_candidate_cleanup_error:
                    break
                scheduler._ft_candidate_cleanup_done.wait(0.01)
            self.assertIn("candidate destroy failed", scheduler._ft_candidate_cleanup_error)
            self.assertEqual(candidate.groups, {"failed": failed})
            destroy_group.assert_any_call(released)
            destroy_group.assert_any_call(failed)
            recovery.abort_survivor(scheduler, request("recover_abort"))
            self.assertEqual(destroy_group.call_count, 2)

    def test_retired_cleanup_releases_gloo_and_buffers_but_preserves_live_and_hccl(self):
        plan = RankRecoveryPlan(2, (True, True, False, True), (2,))
        context = recovery.RecoveryGroups(Mock(), plan, 0, 1)
        active_gloo, active_hccl = object(), object()
        context.groups = {
            ("world", (0,), "gloo"): active_gloo,
            ("world", (0,), "hccl"): active_hccl,
        }
        previous = recovery.RecoveryGroups(Mock(), plan, 0, 1)
        nested_gloo, nested_hccl = object(), object()
        previous.groups = {
            ("world", (0,), "gloo"): nested_gloo,
            ("world", (0,), "hccl"): nested_hccl,
        }
        direct_gloo, direct_hccl, buffer, scale_down_gloo = (
            object(),
            object(),
            object(),
            object(),
        )
        context.retired.append(previous)
        context.retire_group(direct_gloo, "gloo")
        context.retire_group(direct_hccl, "hccl")
        context.retire_buffer(buffer)
        comm = SimpleNamespace(
            retired_gloo_groups=[scale_down_gloo], resource_cleanup={}
        )
        with (
            patch.object(recovery, "_groups", context),
            patch(
                "sglang.srt.fault_tolerance.npu_communication.get_npu_ft_communication",
                return_value=comm,
            ),
            patch.object(
                recovery,
                "_live_group_ids",
                return_value={id(active_gloo), id(active_hccl)},
            ),
            patch.object(recovery.dist, "destroy_process_group") as destroy,
        ):
            recovery.cleanup_retired_resources(SimpleNamespace())
            destroyed = [call.args[0] for call in destroy.call_args_list]
            self.assertCountEqual(
                destroyed, [nested_gloo, direct_gloo, scale_down_gloo]
            )
            self.assertNotIn(active_gloo, destroyed)
            self.assertNotIn(active_hccl, destroyed)
            recovery.cleanup_retired_resources(SimpleNamespace())
            self.assertEqual(destroy.call_count, 3)
        self.assertEqual(comm.retired_gloo_groups, [])
        self.assertEqual(recovery._retired_counts(context)["gloo"], 0)
        self.assertEqual(recovery._retired_counts(context)["buffer"], 0)
        self.assertEqual(recovery._retired_counts(context)["hccl"], 2)
        self.assertEqual(comm.resource_cleanup["released_buffers"], 1)
        self.assertEqual(context.groups["world", (0,), "gloo"], active_gloo)

    def test_retired_hccl_destroy_requires_explicit_switch_and_never_hits_live_group(self):
        plan = RankRecoveryPlan(2, (True, True, False, True), (2,))
        context = recovery.RecoveryGroups(Mock(), plan, 0, 1)
        live, retired = object(), object()
        context.groups["world", (0,), "hccl"] = live
        context.retire_group(retired, "hccl")
        comm = SimpleNamespace(retired_gloo_groups=[], resource_cleanup={})
        with (
            patch.dict(os.environ, {"SGLANG_NPU_FT_DESTROY_RETIRED_HCCL": "1"}),
            patch.object(recovery, "_groups", context),
            patch(
                "sglang.srt.fault_tolerance.npu_communication.get_npu_ft_communication",
                return_value=comm,
            ),
            patch.object(recovery, "_live_group_ids", return_value={id(live)}),
            patch.object(recovery.dist, "destroy_process_group") as destroy,
        ):
            recovery.cleanup_retired_resources(SimpleNamespace())
        destroy.assert_called_once_with(retired)
        self.assertEqual(recovery._retired_counts(context)["total"], 0)
        self.assertIs(context.groups["world", (0,), "hccl"], live)

    def test_cleanup_failure_retains_failed_owner_and_does_not_redestroy_successes(self):
        plan = RankRecoveryPlan(2, (True, True, False, True), (2,))
        context = recovery.RecoveryGroups(Mock(), plan, 0, 1)
        failed, released = object(), object()
        context.retire_group(failed, "gloo")
        context.retire_group(released, "gloo")
        comm = SimpleNamespace(retired_gloo_groups=[], resource_cleanup={})

        def fail_once(group):
            if group is failed:
                raise RuntimeError("destroy failed")

        common = (
            patch.object(recovery, "_groups", context),
            patch(
                "sglang.srt.fault_tolerance.npu_communication.get_npu_ft_communication",
                return_value=comm,
            ),
            patch.object(recovery, "_live_group_ids", return_value=set()),
        )
        with common[0], common[1], common[2], patch.object(
            recovery.dist, "destroy_process_group", side_effect=fail_once
        ) as destroy:
            with self.assertRaisesRegex(RuntimeError, "ownership retained"):
                recovery.cleanup_retired_resources(SimpleNamespace())
            self.assertEqual(destroy.call_count, 2)
        self.assertEqual(context.retired, [failed])
        self.assertIsNotNone(comm.resource_cleanup["last_error"])
        with common[0], common[1], common[2], patch.object(
            recovery.dist, "destroy_process_group"
        ) as retry:
            recovery.cleanup_retired_resources(SimpleNamespace())
        retry.assert_called_once_with(failed)
        self.assertEqual(context.retired, [])
        self.assertIsNone(comm.resource_cleanup["last_error"])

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
                                scheduler, request("recover_switch")
                            )
                    else:
                        recovery.validate_cohort(scheduler, request("recover_switch"))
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
                "recover_switch",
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
