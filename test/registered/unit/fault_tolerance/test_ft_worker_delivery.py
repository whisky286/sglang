"""用真实 CPU ZeroMQ 连接检查失联成员不会挡住控制入口；不验证设备恢复。"""

import asyncio
import logging
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import zmq
from test_npu_serving_recovery import load_method, make_manager

from sglang.srt.managers.io_struct import (
    FaultToleranceCommandReqInput,
    FaultToleranceCommandReqOutput,
    ProcessActiveRanksOutput,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def controller(workers, output, *, ft=True):
    dpc = SimpleNamespace(
        workers=workers,
        send_to_tokenizer=output,
        server_args=SimpleNamespace(enable_fault_tolerance=ft),
        _active_workers=list(range(len(workers))),
        control_message_step=1,
        status=[True] * len(workers),
        _reject_req=Mock(),
    )
    namespace = {
        "zmq": zmq,
        "logger": logging.getLogger(__name__),
        "sock_send": lambda socket, obj, flags=0: socket.send_pyobj(obj, flags=flags),
        "FaultToleranceCommandReqOutput": FaultToleranceCommandReqOutput,
    }
    for name in (
        "_send_to_worker",
        "_send_work_to_worker",
        "send_fault_tolerance_command",
        "send_control_message",
        "send_to_all_workers",
    ):
        method = load_method(
            "python/sglang/srt/managers/data_parallel_controller.py",
            "DataParallelController",
            name,
            namespace,
        )
        setattr(dpc, name, method.__get__(dpc))
    return dpc


class TestWorkerDelivery(unittest.IsolatedAsyncioTestCase, CustomTestCase):
    def setUp(self):
        self.context = zmq.Context()
        self.sockets = []
        self.workers, self.receivers = [], {}
        for rank in range(3):
            worker = self.socket(zmq.PUSH)
            # 若旧实现阻塞，测试在200ms后报错，不把CI进程永远挂起。
            worker.setsockopt(zmq.SNDTIMEO, 200)
            worker.bind(f"inproc://rank-{rank}")
            self.workers.append(worker)
            if rank != 1:
                peer = self.socket(zmq.PULL)
                peer.connect(f"inproc://rank-{rank}")
                self.receivers[rank] = peer
        self.output = SimpleNamespace(send_pyobj=Mock())
        self.dpc = controller(self.workers, self.output)

    def tearDown(self):
        for socket in self.sockets:
            socket.close(linger=0)
        self.context.term()

    def socket(self, kind):
        socket = self.context.socket(kind)
        self.sockets.append(socket)
        return socket

    def receive(self, rank):
        peer = self.receivers[rank]
        self.assertTrue(peer.poll(timeout=200))
        return peer.recv_pyobj()

    def test_disconnected_member_gets_failure_and_later_survivor_gets_command(self):
        req = FaultToleranceCommandReqInput(
            request_id="old",
            command="recover_abort",
            target_ranks=[0, 1, 2],
            membership_epoch=2,
        )
        self.dpc.send_fault_tolerance_command(req)
        self.assertEqual(self.receive(0).request_id, "old")
        self.assertEqual(self.receive(2).request_id, "old")
        ack = self.output.send_pyobj.call_args.args[0]
        self.assertEqual((ack.rank, ack.request_id, ack.success), (1, "old", False))
        # 重连后不会收到本次未入队的旧控制消息。
        peer = self.socket(zmq.PULL)
        peer.connect("inproc://rank-1")
        self.assertFalse(peer.poll(timeout=20))

    def test_generic_control_and_broadcast_pass_disconnected_member(self):
        for send in (self.dpc.send_control_message, self.dpc.send_to_all_workers):
            req = {"abort": "request"}
            send(req)
            self.assertEqual(self.receive(0), req)
            self.assertEqual(self.receive(2), req)

    def test_work_for_disconnected_worker_is_rejected_once(self):
        req = SimpleNamespace(rid="r")
        self.dpc._send_work_to_worker(1, req)
        self.dpc._reject_req.assert_called_once_with(
            req, "DP rank 1 scheduler connection unavailable"
        )
        self.assertFalse(self.receivers[0].poll(timeout=0))
        self.assertFalse(self.receivers[2].poll(timeout=0))

    def test_each_routing_policy_rejects_disconnected_worker_without_rerouting(self):
        for name in (
            "maybe_external_dp_rank_routing",
            "round_robin_scheduler",
            "follow_bootstrap_room_scheduler",
            "total_requests_scheduler",
            "total_tokens_scheduler",
        ):
            with self.subTest(policy=name):
                method = load_method(
                    "python/sglang/srt/managers/data_parallel_controller.py",
                    "DataParallelController",
                    name,
                    {
                        "logger": logging.getLogger(__name__),
                        "LoadBalanceMethod": SimpleNamespace(
                            TOTAL_REQUESTS=1, TOTAL_TOKENS=2
                        ),
                    },
                )
                self.dpc.maybe_external_dp_rank_routing = Mock(return_value=False)
                self.dpc._active_workers = [1]
                self.dpc.round_robin_counter = 0
                self.dpc.dp_budget = SimpleNamespace(dispatch=Mock(return_value=1))
                self.dpc._reject_req.reset_mock()
                req = SimpleNamespace(
                    rid="r", routed_dp_rank=1, bootstrap_room=1, input_ids=[1]
                )
                method(self.dpc, req)
                self.dpc._reject_req.assert_called_once()
                self.assertFalse(self.receivers[0].poll(timeout=0))
                self.assertFalse(self.receivers[2].poll(timeout=0))

    def test_non_ft_keeps_blocking_send_and_ft_does_not_hide_other_errors(self):
        socket = SimpleNamespace(send_pyobj=Mock())
        dpc = controller([socket], self.output, ft=False)
        dpc._send_to_worker(0, "work")
        socket.send_pyobj.assert_called_once_with("work", flags=0)
        socket.send_pyobj.side_effect = ValueError("invalid serialization")
        dpc.server_args.enable_fault_tolerance = True
        with self.assertRaisesRegex(ValueError, "invalid serialization"):
            dpc._send_to_worker(0, object())

    async def test_failed_poll_does_not_block_next_scale_down_to_survivors(self):
        manager = make_manager()

        async def send(req):
            self.dpc.send_fault_tolerance_command(req)
            for call in self.output.send_pyobj.call_args_list:
                manager.handle_command_output(call.args[0])
            self.output.send_pyobj.reset_mock()
            for rank in (0, 2):
                received = self.receive(rank)
                manager.handle_command_output(
                    FaultToleranceCommandReqOutput(
                        request_id=received.request_id,
                        rank=rank,
                        success=True,
                        message=received.command,
                    )
                )

        manager.send_to_scheduler = AsyncMock(side_effect=send)
        with self.assertRaisesRegex(RuntimeError, "connection unavailable"):
            await asyncio.wait_for(
                manager._send_command_collect(
                    command="recover_poll",
                    target_ranks=[0, 1, 2],
                    timeout_sec=1,
                    membership_epoch=2,
                ),
                1,
            )
        self.assertFalse(manager._pending_commands)
        acked = await asyncio.wait_for(
            manager._send_command_collect(
                command="scale_down",
                target_ranks=[0, 2],
                timeout_sec=1,
                membership_epoch=3,
            ),
            1,
        )
        self.assertEqual(acked, {0, 2})

    async def test_abort_omits_confirmed_dead_survivor_but_keeps_unhealthy_live_one(
        self,
    ):
        manager = make_manager()
        polling = asyncio.Event()

        async def command(**kwargs):
            if kwargs["command"] == "recover_poll":
                polling.set()
                await asyncio.Event().wait()
            return set(kwargs["target_ranks"])

        manager._send_command_collect = AsyncMock(side_effect=command)
        task = asyncio.create_task(
            manager.apply(
                {"instruction": "recover", "params": {"ranks": [2], "timeout": 5}}
            )
        )
        await polling.wait()
        manager.observe_process_active_ranks(
            ProcessActiveRanksOutput(
                ranks=[1],
                active=False,
                membership_epoch=2,
            )
        )
        manager.state.unhealthy_dp_ranks.add(0)
        self.assertEqual((await asyncio.wait_for(task, 1))[0], 503)
        abort = next(
            call
            for call in manager._send_command_collect.call_args_list
            if call.kwargs["command"] == "recover_abort"
        )
        self.assertEqual(abort.kwargs["target_ranks"], [0, 3])


if __name__ == "__main__":
    unittest.main()
