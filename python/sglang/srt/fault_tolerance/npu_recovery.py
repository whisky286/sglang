"""Explicit, fail-closed restoration of the original single-node NPU cohort.

All members use the controller's epoch and an independent TCPStore namespace.
After the replacement cohort is validated, retired Gloo groups are destroyed
and old DeepEP buffer references are dropped at the existing pause boundary.
HCCL groups remain owned unless the explicit experimental destroy switch is
set. No request route is opened by this module; the FT manager commits it after
every scheduler's health ACK.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

import torch
import torch.distributed as dist

from sglang.srt.fault_tolerance.npu_group_lifecycle import npu_group_lifecycle_lock
from sglang.srt.fault_tolerance.recovery import RankRecoveryPlan

logger = logging.getLogger(__name__)


def recovery_config_error(args) -> str | None:
    """The first serving implementation deliberately restores the full cohort."""
    requirements = {
        "requires_npu_mc2_ft": getattr(args, "device", None) == "npu"
        and getattr(args, "enable_fault_tolerance", False)
        and getattr(args, "elastic_ep_backend", None) == "mc2",
        "requires_single_node": getattr(args, "nnodes", 1) == 1,
        "requires_primary_launcher": getattr(args, "ep_join_mode", None) is None,
        "requires_attention_tp1_ep_equals_dp": args.tp_size
        == args.dp_size
        == args.ep_size,
        "requires_cp1_moe_dp1": getattr(args, "attn_cp_size", 1) == 1
        and getattr(args, "moe_dp_size", 1) == 1
        and getattr(args, "dcp_size", 1) == 1,
        "requires_eager": getattr(args, "disable_cuda_graph", False)
        and not getattr(args, "enable_piecewise_cuda_graph", False)
        and not getattr(args, "enable_prefill_cuda_graph", False),
        "requires_atomic_eplb": getattr(args, "eplb_rebalance_layers_per_chunk", None)
        is None,
        "requires_no_overlap": getattr(args, "disable_overlap_schedule", False),
        "requires_mlp_sync": getattr(args, "dwdp_size", 1) == 1
        and os.getenv("SGLANG_SCHEDULER_SKIP_ALL_GATHER", "0").lower()
        not in ("1", "true", "yes", "on"),
        "requires_deepep_low_latency": getattr(args, "moe_a2a_backend", None)
        == "deepep"
        and getattr(args, "deepep_mode", None) == "low_latency",
        "requires_plain_model": not any(
            getattr(args, key, None)
            for key in (
                "quantization",
                "speculative_algorithm",
                "enable_lora",
                "enable_hierarchical_cache",
                "enable_pdmux",
                "enable_memory_saver",
                "enable_two_batch_overlap",
                "pre_warm_nccl",
                "enable_symm_mem",
                "enable_elastic_expert_backup",
                "enable_waterfill",
                "is_embedding",
                "use_ray",
            )
        ),
        "requires_single_tokenizer": getattr(args, "tokenizer_worker_num", 1) == 1,
        # 两种路由方式都读取在最终执行边界更新的成员信息。
        # Keep the working dynamic path available when validating recovery.
        "requires_supported_dispatch": getattr(args, "ep_dispatch_algorithm", None)
        in (None, "static", "dynamic"),
        "requires_standard_process_groups": os.getenv(
            "SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS", "0"
        ).lower()
        not in ("1", "true", "yes", "on")
        and os.getenv("SGLANG_USE_MESSAGE_QUEUE_BROADCASTER", "1").lower()
        not in ("1", "true", "yes", "on"),
        # The fresh-buffer probe omitted elastic_info. Its ops tiling failure
        # does not establish a serving restriction: MC2 serving supplies it.
        "requires_supported_deepep_strategy": os.getenv(
            "DEEP_USE_MODE", "default"
        ).lower()
        in ("default", "ops"),
    }
    return next((name for name, passed in requirements.items() if not passed), None)


@dataclass
class RecoveryGroups:
    store: Any
    plan: RankRecoveryPlan
    rank: int
    timeout_sec: float
    groups: dict = field(default_factory=dict)
    retired: list = field(default_factory=list)
    retired_kinds: dict[int, str] = field(default_factory=dict)
    cancelled: threading.Event = field(default_factory=threading.Event)

    def retire_group(self, group, backend: str):
        if group is not None and id(group) not in self.retired_kinds:
            self.retired.append(group)
            self.retired_kinds[id(group)] = backend

    def retire_buffer(self, buffer):
        if buffer is not None and id(buffer) not in self.retired_kinds:
            self.retired.append(buffer)
            self.retired_kinds[id(buffer)] = "buffer"

    def group(self, role: str, ranks, backend: str):
        from torch.distributed.distributed_c10d import GroupMember, _world

        from sglang.srt.utils import init_custom_process_group

        ranks = tuple(ranks)
        if self.rank not in ranks:
            return GroupMember.NON_GROUP_MEMBER
        key = (role, ranks, backend)
        if key not in self.groups:
            suffix = f"{role}/{'-'.join(map(str, ranks))}/{backend}"
            prefix = f"{self.plan.store_prefix}/restore/{suffix}"
            with npu_group_lifecycle_lock():
                # 等锁期间本轮可能已取消；不再向登记表加入迟到的候选组。
                if self.cancelled.is_set():
                    raise RuntimeError("NPU preparation cancelled")
                pg = init_custom_process_group(
                    backend=backend,
                    store=dist.PrefixStore(prefix, self.store),
                    timeout=timedelta(seconds=self.timeout_sec),
                    world_size=len(ranks),
                    rank=ranks.index(self.rank),
                    group_name=prefix.replace("/", "_"),
                )
                # c10d 的对象通信使用原始全局 rank 作为 src/dst。
                _world.pg_group_ranks[pg] = {
                    rank: index for index, rank in enumerate(ranks)
                }
                self.groups[key] = pg
        return self.groups[key]

    def install_default(self):
        from torch.distributed.distributed_c10d import _update_default_pg, _world

        with npu_group_lifecycle_lock():
            if _world.default_pg is not None:
                self.retire_group(_world.default_pg, "hccl")
            _update_default_pg(
                self.group("default", self.plan.active_original_ranks, "hccl")
            )

    def snapshot(self):
        key = f"{self.plan.store_prefix}/snapshot"
        self.store.wait([key], timedelta(seconds=self.timeout_sec))
        snapshot = json.loads(self.store.get(key))
        if snapshot["membership_epoch"] != self.plan.membership_epoch:
            raise RuntimeError("NPU recovery snapshot epoch mismatch")
        return snapshot


_groups: RecoveryGroups | None = None


def current_recovery_groups():
    return _groups


def _retired_counts(groups):
    counts = {"gloo": 0, "hccl": 0, "buffer": 0, "unknown": 0}
    objects = {}
    contexts = set()
    stack = [(groups, True)]
    while stack:
        owner, active = stack.pop()
        if owner is None or id(owner) in contexts:
            continue
        contexts.add(id(owner))
        if not active:
            for (_, _, backend), group in owner.groups.items():
                objects.setdefault(id(group), backend)
        for item in owner.retired:
            if isinstance(item, RecoveryGroups):
                stack.append((item, False))
            else:
                objects.setdefault(
                    id(item), owner.retired_kinds.get(id(item), "unknown")
                )
    for kind in objects.values():
        counts[kind if kind in counts else "unknown"] += 1
    counts["total"] = len(objects)
    return counts


def _cleanup_stats(comm):
    stats = getattr(comm, "resource_cleanup", None)
    if stats is None:
        stats = {}
        comm.resource_cleanup = stats
    stats.setdefault("destroyed_gloo_groups", 0)
    stats.setdefault("destroyed_hccl_groups", 0)
    stats.setdefault("released_buffers", 0)
    return stats


def _live_group_ids(context):
    from torch.distributed.distributed_c10d import _world

    from sglang.srt.distributed.parallel_state import (
        get_moe_ep_group,
        get_tp_group,
        get_world_group,
    )
    from sglang.srt.eplb.process_group_context import get_eplb_process_group_context
    from sglang.srt.fault_tolerance.npu_communication import get_npu_ft_communication

    live = {id(group) for group in context.groups.values()}
    live.add(id(_world.default_pg))
    for coordinator in (get_world_group(), get_tp_group(), get_moe_ep_group()):
        live.update((id(coordinator.device_group), id(coordinator.cpu_group)))
    comm = get_npu_ft_communication()
    live.add(id(comm.mlp_sync_group))
    eplb = get_eplb_process_group_context()
    live.update((id(eplb.control_group), id(eplb.device_group)))
    return live


def cleanup_retired_resources(scheduler):
    """Release only objects unbound by the installed, validated membership."""
    context = current_recovery_groups()
    if context is None:
        return
    from sglang.srt.fault_tolerance.npu_communication import get_npu_ft_communication

    comm = get_npu_ft_communication()
    for group in getattr(comm, "retired_gloo_groups", ()):
        context.retire_group(group, "gloo")
    if hasattr(comm, "retired_gloo_groups"):
        comm.retired_gloo_groups.clear()
    stats = _cleanup_stats(comm)
    protected = _live_group_ids(context)
    destroy_hccl = os.getenv("SGLANG_NPU_FT_DESTROY_RETIRED_HCCL", "0").lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    errors = []
    seen = set()

    def drop_buffers(owner):
        retained = []
        for item in owner.retired:
            if isinstance(item, RecoveryGroups):
                drop_buffers(item)
                retained.append(item)
            elif owner.retired_kinds.get(id(item)) == "buffer":
                if id(item) not in seen:
                    seen.add(id(item))
                    stats["released_buffers"] += 1
                owner.retired_kinds.pop(id(item), None)
            else:
                retained.append(item)
        owner.retired = retained

    def destroy_groups(owner, active):
        if not active:
            for key in reversed(list(owner.groups)):
                group = owner.groups[key]
                backend = key[2]
                identity = id(group)
                if identity in seen:
                    del owner.groups[key]
                    continue
                seen.add(identity)
                if identity in protected:
                    continue
                if backend == "gloo" or (backend == "hccl" and destroy_hccl):
                    try:
                        with npu_group_lifecycle_lock():
                            dist.destroy_process_group(group)
                    except Exception as exc:
                        errors.append(f"{backend} group: {exc}")
                        continue
                    stats[f"destroyed_{backend}_groups"] += 1
                    del owner.groups[key]
                elif backend != "hccl":
                    errors.append(f"unknown retired group backend: {backend}")
        retained = []
        for item in owner.retired:
            if isinstance(item, RecoveryGroups):
                destroy_groups(item, False)
                if item.groups or item.retired:
                    retained.append(item)
                continue
            identity = id(item)
            if identity in seen:
                owner.retired_kinds.pop(identity, None)
                continue
            seen.add(identity)
            backend = owner.retired_kinds.get(identity)
            if identity in protected:
                retained.append(item)
            elif backend == "gloo" or (backend == "hccl" and destroy_hccl):
                try:
                    with npu_group_lifecycle_lock():
                        dist.destroy_process_group(item)
                except Exception as exc:
                    errors.append(f"{backend} group: {exc}")
                    retained.append(item)
                else:
                    stats[f"destroyed_{backend}_groups"] += 1
                    owner.retired_kinds.pop(identity, None)
            elif backend == "hccl":
                retained.append(item)
            else:
                retained.append(item)
        owner.retired = retained

    drop_buffers(context)
    destroy_groups(context, True)
    counts = _retired_counts(context)
    stats.update(
        retained_gloo_groups=counts["gloo"],
        retained_hccl_groups=counts["hccl"],
        retained_buffers=counts["buffer"],
        pending_objects=counts["total"],
        hccl_destroy_enabled=destroy_hccl,
        last_epoch=context.plan.membership_epoch,
        last_error="; ".join(errors) if errors else None,
    )
    if errors:
        raise RuntimeError(
            "NPU FT retired resource cleanup failed; ownership retained: "
            + stats["last_error"]
        )
    logger.info(
        "NPU FT retired resource cleanup completed: epoch=%s rank=%s "
        "gloo_destroyed=%s hccl_destroyed=%s buffers_released=%s retained_hccl=%s",
        context.plan.membership_epoch,
        context.rank,
        stats["destroyed_gloo_groups"],
        stats["destroyed_hccl_groups"],
        stats["released_buffers"],
        stats["retained_hccl_groups"],
    )


def begin_joiner_bootstrap(args, *, gpu_id, rank):
    """Install a fresh default PG before normal model-parallel construction."""
    global _groups
    from sglang.srt.fault_tolerance.npu_communication import _parse_tcp_endpoint

    config = getattr(args, "_npu_ft_recovery", None)
    if config is None:
        return
    plan = RankRecoveryPlan(**config["plan"])
    if rank not in plan.recovering_ranks or not all(plan.target_active_mask):
        raise ValueError("NPU joiner must restore a removed rank in the full cohort")
    host, port = _parse_tcp_endpoint(config["endpoint"])
    store = dist.TCPStore(
        host,
        port,
        is_master=False,
        wait_for_workers=False,
        timeout=timedelta(seconds=args.fault_tolerance_timeout),
    )
    _groups = RecoveryGroups(store, plan, rank, args.fault_tolerance_timeout)
    snapshot = _groups.snapshot()
    torch.npu.set_device(gpu_id)
    _groups.install_default()
    # Match the serving pool upper bound without running startup all-reduces
    # against survivors which already own their model and KV pools.
    args.override("npu_ft.recovery_pool", max_total_tokens=snapshot["max_total_tokens"])


def joiner_metadata(args, model_config, rank):
    if getattr(args, "_npu_ft_recovery", None) is None:
        return None
    from sglang.srt.eplb.expert_location import ExpertLocationMetadata

    return ExpertLocationMetadata.init_by_mapping(
        args,
        model_config,
        physical_to_logical_map=_groups.snapshot()["physical_to_logical_map"],
        moe_ep_rank=rank,
    )


def inspect_recovery(scheduler):
    """只读 CPU 状态；不等待构造线程、不读取设备张量。"""
    from sglang.srt.fault_tolerance.npu_communication import get_npu_ft_communication

    context = getattr(scheduler, "_ft_candidate", None)
    future = getattr(scheduler, "_ft_candidate_future", None)
    error = getattr(scheduler, "_ft_candidate_cleanup_error", None)
    aborted = getattr(scheduler, "_ft_candidate_aborted", False)
    if context is None:
        state = "none"
    elif aborted:
        if error:
            state = "cleanup_failed"
        elif scheduler._ft_candidate_cleanup_done.is_set():
            state = "cleaned"
        else:
            state = "cleanup_pending"
    elif future is not None and future.done():
        state = "failed" if future.exception() is not None else "ready"
    else:
        state = "preparing"
    groups = current_recovery_groups()
    retired = _retired_counts(groups)
    comm = get_npu_ft_communication()
    cleanup = dict(
        getattr(comm, "resource_cleanup", None)
        or {
            "destroyed_gloo_groups": 0,
            "destroyed_hccl_groups": 0,
            "released_buffers": 0,
            "hccl_destroy_enabled": False,
            "last_epoch": None,
            "last_error": None,
        }
    )
    cleanup.update(
        retained_gloo_groups=retired["gloo"],
        retained_hccl_groups=retired["hccl"],
        retained_buffers=retired["buffer"],
        pending_objects=retired["total"],
    )
    memory = {}
    device = getattr(scheduler, "device_module", None)
    if not scheduler._engine_paused and device is not None:
        for name in ("memory_allocated", "memory_reserved"):
            try:
                memory[name + "_bytes"] = int(getattr(device, name)())
            except (AttributeError, RuntimeError):
                memory[name + "_bytes"] = None
    return {
        "rank": scheduler.ps.dp_rank,
        "generation": get_npu_ft_communication().generation,
        "candidate_epoch": context.plan.membership_epoch if context else None,
        "candidate_state": state,
        "cleanup_error": error,
        "candidate_groups": len(context.groups) if context else 0,
        "retired_objects": retired["total"],
        "retired_gloo_groups": retired["gloo"],
        "retired_hccl_groups": retired["hccl"],
        "retired_buffers": retired["buffer"],
        "resource_cleanup": dict(cleanup),
        "resource_cleanup_error": cleanup.get("last_error"),
        **memory,
        "running": len(getattr(getattr(scheduler, "running_batch", None), "reqs", ())),
        "waiting": len(getattr(scheduler, "waiting_queue", ())),
        "paused": scheduler._engine_paused,
        "pause_pending": getattr(scheduler, "_ft_pending_pause", None) is not None,
        "recovery_epoch": getattr(scheduler, "_ft_recovery_epoch", None),
        "recovery_validated": getattr(scheduler, "_ft_recovery_validated", False),
        "resumed_epoch": getattr(scheduler, "_ft_recovery_resumed_epoch", None),
    }


def prepare_survivor(scheduler, request):
    from sglang.srt.eplb.expert_location import (
        ExpertLocationMetadata,
        get_global_expert_location_metadata,
    )
    from sglang.srt.fault_tolerance.npu_communication import get_npu_ft_communication

    runner = scheduler.tp_worker.model_runner
    comm = get_npu_ft_communication()
    plan = RankRecoveryPlan(
        request.membership_epoch,
        tuple(request.previous_active_mask),
        tuple(
            rank
            for rank, active in enumerate(request.previous_active_mask)
            if not active
        ),
    )
    if not all(plan.target_active_mask) or request.active_mask != list(
        plan.target_active_mask
    ):
        raise ValueError("NPU recovery must restore the complete original cohort")
    if plan.membership_epoch <= comm.generation:
        raise ValueError("stale NPU recovery epoch")
    current = tuple(
        rank in comm.active_original_ranks
        for rank in range(len(plan.previous_active_mask))
    )
    if current != plan.previous_active_mask:
        raise ValueError("NPU recovery previous membership mismatch")
    old = get_global_expert_location_metadata()
    candidate = ExpertLocationMetadata.init_for_rank_recovery(
        runner.server_args,
        old,
        plan,
        moe_ep_rank=runner.ps.moe_ep_rank,
    )
    context = RecoveryGroups(comm.store, plan, comm.original_rank, comm.timeout_sec)
    previous = getattr(scheduler, "_ft_candidate", None)
    if previous is not None:
        if (
            not getattr(scheduler, "_ft_candidate_aborted", False)
            or not scheduler._ft_candidate_cleanup_done.is_set()
        ):
            raise ValueError("previous NPU preparation is still owned")
        context.retired.append(previous)
    scheduler._ft_candidate_aborted = False
    scheduler._ft_prepare_error = None
    if comm.original_rank == min(comm.active_original_ranks):
        comm.store.set(
            f"{plan.store_prefix}/snapshot",
            json.dumps(
                {
                    "membership_epoch": plan.membership_epoch,
                    "physical_to_logical_map": candidate.physical_to_logical_map_cpu.tolist(),
                    "max_total_tokens": runner.max_total_num_tokens,
                }
            ),
        )
    scheduler._ft_candidate = context
    scheduler._ft_candidate_metadata = candidate
    scheduler._ft_candidate_source_map = old.physical_to_logical_map_cpu.clone()
    scheduler._ft_candidate_future = future = Future()
    runner._npu_ft_preparing = True

    def construct():
        try:
            # 这里只创建候选组，不执行设备通信、不查询 HCCL 域名、不建 MC2
            # buffer，也不替换默认组。存活成员继续使用当前设备流和通信对象。
            # 后端构造是否会占用设备执行时间，仍需在目标 NPU 上测量。
            torch.npu.set_device(runner.ps.gpu_id)
            context.group("default", plan.active_original_ranks, "hccl")
            for role in ("world", "tp", "moe_ep"):
                context.group(role, plan.active_original_ranks, "hccl")
                context.group(role, plan.active_original_ranks, "gloo")
            for rank in plan.recovering_ranks:
                key = f"{plan.store_prefix}/loaded/{rank}"
                deadline = time.monotonic() + context.timeout_sec
                while not context.store.check([key]):
                    if context.cancelled.wait(0.05):
                        raise RuntimeError("NPU preparation cancelled")
                    if time.monotonic() >= deadline:
                        raise TimeoutError("NPU joiner load timed out")
            future.set_result(None)
        except BaseException as exc:
            future.set_exception(exc)

    threading.Thread(target=construct, name="NpuFTPrepare", daemon=True).start()


def poll_survivor(scheduler, request):
    context = scheduler._ft_candidate
    if (
        context.plan.membership_epoch != request.membership_epoch
        or scheduler._ft_candidate_aborted
    ):
        raise ValueError("stale or aborted NPU prepare poll")
    future = scheduler._ft_candidate_future
    if not future.done():
        return "preparing"
    future.result()
    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata

    if not torch.equal(
        get_global_expert_location_metadata().physical_to_logical_map_cpu,
        scheduler._ft_candidate_source_map,
    ):
        raise ValueError("expert mapping changed during NPU preparation")
    # 每个存活成员都要核对与主成员相同的专家快照。
    snapshot = context.snapshot()
    if (
        snapshot["physical_to_logical_map"]
        != scheduler._ft_candidate_source_map.tolist()
    ):
        raise ValueError("survivor expert snapshots disagree")
    return "ready"


def abort_survivor(scheduler, request):
    if getattr(scheduler, "_ft_pending_pause", None) is not None or (
        getattr(scheduler, "_ft_recovery_epoch", None) == request.membership_epoch
        and scheduler._engine_paused
    ):
        raise ValueError("cannot abort NPU preparation after pause started")
    attempted = getattr(scheduler, "_ft_attempt_epoch", 0)
    if request.membership_epoch < attempted:
        raise ValueError("stale NPU prepare abort")
    scheduler._ft_attempt_epoch = request.membership_epoch
    scheduler._ft_pending_prepare = None
    context = getattr(scheduler, "_ft_candidate", None)
    if context is None:
        scheduler._ft_candidate_aborted = True
        return
    if context.plan.membership_epoch > request.membership_epoch:
        raise ValueError("stale NPU candidate abort")
    if scheduler._ft_candidate_aborted:
        return
    scheduler.tp_worker.model_runner._npu_ft_preparing = False
    scheduler._ft_candidate_aborted = True
    scheduler._ft_candidate_cleanup_error = None
    context.cancelled.set()
    done = scheduler._ft_candidate_cleanup_done = threading.Event()

    def cleanup():
        try:
            try:
                scheduler._ft_candidate_future.result()
            except BaseException:
                pass
            # 候选组没有安装或执行设备通信。先等构造线程退出，再单独销毁；
            # 不销毁当前服务组，也不强制取消尚未返回的 C++ 构造函数。
            for key in reversed(list(context.groups)):
                group = context.groups[key]
                # 等构造线程结束的 future.result 在锁外；设备恢复可先完成。
                with npu_group_lifecycle_lock():
                    dist.destroy_process_group(group)
                    del context.groups[key]
            scheduler._ft_candidate_metadata = None
            scheduler._ft_candidate_source_map = None
            done.set()
            logger.info(
                "NPU FT candidate cleanup completed: epoch=%s rank=%s",
                context.plan.membership_epoch,
                context.rank,
            )
        except Exception as exc:
            scheduler._ft_candidate_cleanup_error = str(exc)
            logger.exception(
                "NPU FT candidate cleanup failed epoch=%s", request.membership_epoch
            )

    threading.Thread(target=cleanup, name="NpuFTCleanup", daemon=True).start()


def install_survivor(scheduler, request):
    global _groups
    from sglang.srt.distributed import parallel_state as ps
    from sglang.srt.distributed.device_communicators.npu_communicator import (
        NpuCommunicator,
    )
    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata

    if poll_survivor(scheduler, request) != "ready":
        raise ValueError("NPU candidate is not ready")
    context = scheduler._ft_candidate
    plan = context.plan
    old = get_global_expert_location_metadata()
    if not torch.equal(
        old.physical_to_logical_map_cpu, scheduler._ft_candidate_source_map
    ):
        raise ValueError("expert mapping changed during NPU preparation")
    candidate = scheduler._ft_candidate_metadata
    runner = scheduler.tp_worker.model_runner
    if _groups is not None:
        context.retired.append(_groups)
    _groups = context
    context.install_default()
    for role, coordinator in (
        ("world", ps.get_world_group()),
        ("tp", ps.get_tp_group()),
        ("moe_ep", ps.get_moe_ep_group()),
    ):
        context.retire_group(coordinator.device_group, "hccl")
        context.retire_group(coordinator.cpu_group, "gloo")
        coordinator.device_group = context.group(role, coordinator.ranks, "hccl")
        coordinator.cpu_group = context.group(role, coordinator.ranks, "gloo")
        if coordinator.npu_communicator is not None:
            coordinator.npu_communicator = NpuCommunicator(coordinator.device_group)
        coordinator.active_ranks.fill_(1)
        coordinator.active_ranks_cpu.fill_(1)
    scheduler.tp_cpu_group = scheduler.tp_group.cpu_group
    # Preserve tensors already referenced by MoE routing layers.
    old.update(candidate, update_layer_ids=list(range(old.num_layers)))
    install_serving_membership(runner, plan, retired=context)
    from sglang.srt.layers.moe.token_dispatcher.deepep import DeepEPBuffer

    DeepEPBuffer.retire_for_npu_recovery(runner.model, context)

    scheduler._ft_candidate = None


def recovery_epochs(scheduler):
    """恢复标志附在已有MLP任务量交换中，不增加逐步通信。"""
    prepare = getattr(scheduler, "_ft_pending_prepare", None)
    pause = getattr(scheduler, "_ft_pending_pause", None)
    return (
        prepare.membership_epoch if prepare else 0,
        pause.membership_epoch if pause else 0,
    )


def run_recovery_pause_step(scheduler):
    """暂停申请未达成共识时，用空批次继续参加已有集合通信。"""
    if (
        scheduler._engine_paused
        or getattr(scheduler, "_ft_pending_pause", None) is None
    ):
        return False
    # 不调用 get_next_batch_to_run，避免接收新真实批次。running_batch 和
    # last_batch 均保留；若其他成员仍有真实工作，MLP 同步会返回空批次。
    batch = scheduler.dp_attn_adapter.prepare_mlp_sync_batch(None)
    scheduler.cur_batch_for_debug = batch
    if batch is not None:
        result = scheduler.run_batch(batch)
        scheduler.process_batch_result(batch, result)
    return True


def request_recovery_pause(scheduler, request):
    """记录本地暂停申请；真正停止通信要等MLP交换确认全员申请。"""
    from sglang.srt.fault_tolerance.npu_communication import get_npu_ft_communication

    epoch = request.membership_epoch
    if getattr(scheduler, "_ft_recovery_epoch", None) == epoch and (
        scheduler._engine_paused
        or getattr(scheduler, "_ft_recovery_resumed_epoch", None) == epoch
    ):
        return True
    comm = get_npu_ft_communication()
    if epoch <= comm.generation:
        raise ValueError("stale NPU pause")
    if scheduler._engine_paused or poll_survivor(scheduler, request) != "ready":
        raise ValueError("NPU pause requires a serving member and ready candidate")
    scheduler._ft_pending_pause = request
    tp_mask = getattr(getattr(scheduler, "tp_group", None), "active_ranks_cpu", None)
    logger.info(
        "NPU FT pause requested epoch=%s rank=%s members=%s dp_size=%s "
        "attn_tp_size=%s attn_cp_size=%s tp_mask_rows=%s",
        epoch,
        scheduler.ps.dp_rank,
        getattr(comm, "active_original_ranks", None),
        getattr(scheduler.server_args, "dp_size", None),
        getattr(scheduler.ps, "attn_tp_size", None),
        getattr(scheduler.ps, "attn_cp_size", None),
        tp_mask.numel() if tp_mask is not None else None,
    )
    return False


def complete_recovery_switch(scheduler, request, *, survivor):
    """全员暂停后安装和验证；收到独立恢复命令前继续保留暂停状态。"""
    if not scheduler._engine_paused or (
        getattr(scheduler, "_ft_recovery_epoch", None) != request.membership_epoch
    ):
        raise ValueError("NPU switch requires the matching completed pause")
    logger.info(
        "NPU FT switch boundary started epoch=%s rank=%s; scheduler_paused=%s",
        request.membership_epoch,
        scheduler.ps.dp_rank,
        scheduler._engine_paused,
    )
    if survivor:
        scheduler.device_module.synchronize()
        install_survivor(scheduler, request)
    scheduler._ft_recovery_epoch = request.membership_epoch
    validate_cohort(scheduler, request)
    cleanup_retired_resources(scheduler)
    scheduler._ft_recovery_validated = True
    scheduler.server_args.override("npu_ft.recover_committed", _npu_ft_recovery=None)
    logger.info(
        "NPU FT switch validated epoch=%s rank=%s; requests and KV retained; scheduling paused",
        request.membership_epoch,
        scheduler.ps.dp_rank,
    )


def resume_recovery(scheduler, request):
    """全员通过健康检查并收到恢复命令后，才重新进入模型执行。"""
    from sglang.srt.fault_tolerance.npu_communication import get_npu_ft_communication

    comm = get_npu_ft_communication()
    epoch = request.membership_epoch
    if epoch != comm.generation or not getattr(
        scheduler, "_ft_recovery_validated", False
    ):
        raise ValueError("NPU resume requires the installed and validated epoch")
    if getattr(scheduler, "_ft_recovery_resumed_epoch", None) == epoch:
        return
    if not scheduler._engine_paused or scheduler._ft_recovery_epoch != epoch:
        raise ValueError("NPU resume requires the matching completed pause")
    # 这次屏障只在完全暂停后执行。先收到命令的成员等待其他成员，
    # 不会提前进入模型通信；正常推理不增加集合通信。
    work = dist.barrier(group=comm.mlp_sync_group, async_op=True)
    if work.wait(timeout=timedelta(seconds=comm.timeout_sec)) is False:
        raise TimeoutError("NPU resume barrier did not complete")
    runner = scheduler.tp_worker.model_runner
    runner._npu_ft_preparing = False
    if runner.eplb_manager is not None:
        runner.eplb_manager.reset_generator()
    scheduler._ft_recovery_resumed_epoch = epoch
    scheduler._engine_paused = False
    scheduler._ft_pause_deadline = None
    logger.info(
        "NPU FT scheduling resumed epoch=%s rank=%s; requests and KV retained",
        epoch,
        scheduler.ps.dp_rank,
    )


def apply_recovery_boundary(scheduler, epochs, pause_consensus=False):
    """准备可先到；全员申请同一轮暂停后，才一致停止执行并回复ACK。"""
    from sglang.srt.fault_tolerance.npu_communication import get_npu_ft_communication
    from sglang.srt.managers.io_struct import FaultToleranceCommandReqInput

    comm = get_npu_ft_communication()
    prepare_epoch, pause_epoch = epochs
    prepare = getattr(scheduler, "_ft_pending_prepare", None)
    if prepare_epoch > comm.generation:
        request = prepare or FaultToleranceCommandReqInput(
            request_id="boundary",
            command="recover_prepare",
            target_ranks=[],
            membership_epoch=prepare_epoch,
            previous_active_mask=[
                rank in comm.active_original_ranks
                for rank in range(scheduler.server_args.tp_size)
            ],
            active_mask=[True] * scheduler.server_args.tp_size,
        )
        if request.membership_epoch != prepare_epoch:
            raise ValueError("NPU prepare boundary epochs disagree")
        if prepare_epoch > getattr(scheduler, "_ft_attempt_epoch", 0):
            scheduler._ft_attempt_epoch = prepare_epoch
            scheduler._ft_prepare_error = None
            scheduler._ft_recovery_validated = False
            try:
                prepare_survivor(scheduler, request)
            except Exception as exc:
                scheduler._ft_prepare_error = str(exc)
        if prepare is not None:
            acknowledge_boundary(
                scheduler, prepare, getattr(scheduler, "_ft_prepare_error", None)
            )
            scheduler._ft_pending_prepare = None
    if pause_epoch <= comm.generation or not pause_consensus:
        return False
    context = getattr(scheduler, "_ft_candidate", None)
    if context is None or context.plan.membership_epoch != pause_epoch:
        raise ValueError("NPU pause does not match the local candidate")
    pending = getattr(scheduler, "_ft_pending_pause", None)
    if pending is None or pending.membership_epoch != pause_epoch:
        raise ValueError("NPU pause consensus requires a matching local request")
    scheduler.device_module.synchronize()
    scheduler._engine_paused = True
    scheduler._ft_recovery_epoch = pause_epoch
    scheduler._ft_pause_deadline = time.monotonic() + comm.timeout_sec
    logger.info(
        "NPU FT pause consensus reached epoch=%s rank=%s; requests and KV retained",
        pause_epoch,
        scheduler.ps.dp_rank,
    )
    acknowledge_boundary(scheduler, pending)
    scheduler._ft_pending_pause = None
    return True


def acknowledge_boundary(scheduler, request, error=None):
    from sglang.srt.managers.io_struct import FaultToleranceCommandReqOutput

    scheduler.ipc_channels.send_to_tokenizer.send_output(
        FaultToleranceCommandReqOutput(
            request_id=request.request_id,
            rank=scheduler.ps.dp_rank,
            success=error is None,
            message=error or request.command,
        ),
        request,
    )


def install_serving_membership(runner, plan, *, retired=None):
    from sglang.srt.distributed.parallel_state import get_moe_ep_group, get_tp_group
    from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager
    from sglang.srt.eplb.process_group_context import (
        EPLBProcessGroupContext,
        set_eplb_process_group_context,
    )
    from sglang.srt.fault_tolerance.npu_communication import get_npu_ft_communication

    state = ElasticEPStateManager.instance()
    state.active_ranks.fill_(1)
    state.active_ranks_cpu.fill_(1)
    state.update_npu_mc2_elastic_info()
    state.snapshot_active_to_last()
    comm = get_npu_ft_communication()
    new_mlp_sync_group = get_tp_group().cpu_group
    if retired is not None and comm.mlp_sync_group is not new_mlp_sync_group:
        retired.retire_group(comm.mlp_sync_group, "gloo")
    comm.mlp_sync_group = new_mlp_sync_group
    comm.active_original_ranks = plan.active_original_ranks
    comm.generation = plan.membership_epoch
    set_eplb_process_group_context(
        EPLBProcessGroupContext(
            control_group=comm.mlp_sync_group,
            device_group=get_moe_ep_group().device_group,
            active_original_ranks=comm.active_original_ranks,
            control_group_uses_cpu=True,
        )
    )


def mark_joiner_loaded(scheduler):
    if getattr(scheduler.server_args, "_npu_ft_recovery", None) is None:
        return
    scheduler.tp_worker.model_runner._npu_ft_preparing = True
    install_serving_membership(scheduler.tp_worker.model_runner, _groups.plan)
    if scheduler.max_total_num_tokens != _groups.snapshot()["max_total_tokens"]:
        raise RuntimeError("replacement KV capacity differs from the serving cohort")
    scheduler._engine_paused = True
    scheduler._ft_recovery_epoch = _groups.plan.membership_epoch
    scheduler._ft_attempt_epoch = _groups.plan.membership_epoch
    scheduler._ft_recovery_validated = False
    _groups.store.set(f"{_groups.plan.store_prefix}/loaded/{_groups.rank}", "1")


def validate_cohort(scheduler, request):
    from sglang.srt.distributed.parallel_state import (
        get_moe_ep_group,
        get_tp_group,
        get_world_group,
    )
    from sglang.srt.fault_tolerance.npu_communication import get_npu_ft_communication

    comm = get_npu_ft_communication()
    if request.membership_epoch != comm.generation:
        raise ValueError("NPU health check must match the installed recovery epoch")
    runner = scheduler.tp_worker.model_runner
    dist.barrier(group=comm.mlp_sync_group)
    # HCCL communicators initialize lazily. Materialize every replaced device
    # domain before DeepEP asks its backend for the communicator name.
    for coordinator in (get_world_group(), get_tp_group(), get_moe_ep_group()):
        value = torch.tensor([comm.original_rank + 1.0], device=runner.device)
        dist.all_reduce(value, group=coordinator.device_group)
        if value.item() != sum(rank + 1 for rank in comm.active_original_ranks):
            raise RuntimeError("restored HCCL membership check failed")
    table = scheduler.req_to_token_pool.req_to_token
    with scheduler.forward_stream_ctx:
        saved = table[0, :1].clone()
        try:
            table[0, :1].zero_()
            output = runner.run_npu_fault_tolerance_dummy_batch(request.active_mask)
            runner.synchronize_npu_fault_tolerance_health_gate()
        finally:
            table[0, :1].copy_(saved)
            runner.synchronize_npu_fault_tolerance_health_gate()
    validate_health_output(output)
    dist.barrier(group=comm.mlp_sync_group)


def validate_health_output(output):
    logits = getattr(getattr(output, "logits_output", None), "next_token_logits", None)
    if not isinstance(logits, torch.Tensor) or logits.numel() == 0:
        raise RuntimeError("NPU recovery health check returned no model logits")
    if not bool(torch.isfinite(logits).all()):
        raise RuntimeError("NPU recovery health check returned non-finite model logits")
