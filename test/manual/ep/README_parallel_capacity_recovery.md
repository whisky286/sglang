# 原 rank 并行容量恢复：实现与验收

本分支让存活成员继续服务、新成员同时准备；准备完成后，采用与 vLLM 相同的暂停、提交、恢复顺序。先收到暂停申请的成员保留真实批次，以空批次继续参加通信；原有 MLP 交换确认所有存活成员申请同一轮暂停后，才设置暂停标志并回复 ACK。控制面随后安装候选组、执行健康检查、发布路由，再同步恢复四卡调度。正常推理不增加独立的逐步通信，也不增加首次启动就绪屏障。准备及切换期间继续接收新请求，最终暂停期间请求排队。

**最新回传：6f46754d31 显式启用旧 HCCL 销毁后，单次完整六场景两轮 12/12 通过。**两组同服务三次恢复，存活 Scheduler 身份不变；整卡 HBM 从首轮恢复后到第三轮仅增加 137–139 MiB，线程和 FD 首末不增长。正常场景准备约 30.7–30.8 秒，期间各完成 27 个新请求；最终切换约 4.6–5.2 秒，长请求正常跨切换。当前配置下的验收和回收检查已通过，默认开关未改。结果及限制见第 14 节。

代码起点为 `10334c884d75160b54c743b3eee304fed0ff993e`，分支为 `parallel-capacity-recovery`。独立 worktree 位于原仓库的 `.cache/codex-worktrees/parallel-capacity-recovery`。原工作区和请求续推分支未切换；本实现不依赖请求续推。

## 1. 原链路的停顿发生在哪里

| 模块 | 指定基线的实际行为 | 本次调整 |
|---|---|---|
| HTTP、TokenizerManager、FT manager | `ft_operation_in_progress` 一置位就拒绝新接入 | 准备和切换只锁控制操作，健康成员仍接单；路由提交前新请求仍发往原存活成员 |
| `manager._apply_recover` | 先等前端请求结束，再用 `recover_check_idle` 检查全部 Scheduler 队列、批次和延迟 KV 释放 | 补卡不再调用排空。原排空工具和故障收尾保留，原请求记录也保留，但派发版本改为已提交的成员版本 |
| Scheduler | 收到 `recover_pause` 后立即暂停、同步设备并丢弃在途窗口 | 暂停轮次附在已有 MLP 任务量交换中；早收到申请者跑空批次，全员同轮次后暂停并保留原请求/KV；安装、恢复由后续命令推进 |
| `prepare_survivor` | 安装默认组、WORLD/TP/EP 组、专家映射和成员状态，然后等新成员 loaded | 只保存快照，后台构造候选组和等待 loaded；全员暂停后由 `recover_switch` 调用 `install_survivor` 安装 |
| DPC / 新成员 | DPC 异步拉进程，但新成员在加载模型前需要存活成员参加建组 | 存活成员后台参加候选组构造，新成员随后按快照加载模型。现有跳过启动种子广播、内存 all-reduce、加载后 barrier 的路径继续使用 |
| ModelRunner / MC2 | 暂停后才完成加载、建组、验证 | 加载移到准备阶段；通信域预热、MC2 buffer更换和全员试跑留在最终边界内切换 |

“当前一次模型执行结束”指一批 token 的前向和结果处理已经完成，例如一个长请求刚生成第 256 个 token。它仍然可以保留 KV，切换后继续生成第 257 个 token，无需等到 1536 个 token 全部结束。

## 2. 哪些步骤可以并行

候选组是一套尚未用于推理的通信对象。存活成员保留当前组，新成员使用候选组初始化；准备完成并不代表新成员已能接单。

| 工作 | 执行位置与条件 | 对执行的影响 |
|---|---|---|
| 新进程启动、tokenizer 初始化、checkpoint 读取、模型和专家权重加载 | DPC 拉起原 rank；按本轮物理专家布局加载全部本地槽位 | 不需要 |
| 新成员 KV 池和本地后端初始化 | 只使用新成员设备；KV 上限来自存活成员快照 | 不需要 |
| 专家快照和候选映射 | 存活 Scheduler 在同一执行间隙构造，保持物理槽位不动 | 不暂停后续推理，但这段 CPU/设备元数据工作会占用执行间隙 |
| 候选 Gloo/HCCL 组对象创建 | 每个存活成员后台线程设定本地 NPU；不执行设备 collective、不查询 HCCL 域名、不安装默认组、不建 MC2 buffer | 代码上安排在推理期间；目标后端是否会争用设备或长时间持有 Python 解释器锁、阻止前台线程运行，仍需实测 |
| 专家负载均衡 | 准备开始后暂停自动重排，直到提交或准备取消 | 推理继续；暂时不迁移专家。分层重排配置会在启动时被恢复配置检查拒绝 |
| WORLD/TP/EP、默认组、active mask、专家路由表切换 | manager 收齐全员暂停 ACK 后，向存活成员和新成员发 `recover_switch` | 存活成员已经停止真实执行；安装期间保持暂停 |
| HCCL 首次 all-reduce、MC2 buffer 创建、模型试跑 | 候选对象安装后，全员参加；健康门要求有限 logits | 切换调用内等待 |
| 继续执行、发布路由 | manager 收齐全员健康 ACK 后发布路由，再发 `recover_resume`；所有成员通过新组屏障后继续调度 | 请求/KV 保留，暂停期间新请求排队；恢复时不会单个成员提前执行 |

新成员仍会参加候选组构造，但存活成员的后台线程也会参加，不再形成“新成员等启动 collective、存活成员只等 loaded”的互等。新成员复用启动器随机种子；NPU eager runner 的本地初始化不提前执行全员模型预热。执行图、调度 overlap 和 PD 继续受现有配置门禁限制。

后台线程只创建独立组，前台只使用当前组，两者不会并发写同一映射或默认组。C10d（PyTorch 的通信组管理代码）仍共用进程内注册表，HCCL/CANN 的线程行为也依赖实际版本；本机 mock 和 Gloo 通过不能证明目标 HCCL 线程构造不会拖慢推理。验收必须观察准备期间的真实 token 输出。

## 3. 准备完成、切换和失败

准备完成需要全部存活成员报告 ready：候选组已构造；每个新成员的 Scheduler、模型、KV 初始化已结束并写入本轮 loaded；KV 容量匹配；每个存活成员的专家快照相同，当前物理映射未改变。新成员保持暂停且不进入路由。

每次尝试分配新 `membership_epoch`，即使取消也不复用。快照、组名、loaded 键都带该轮次。请求记录使用单独的 `serving_membership_epoch`，只有缩容或补卡提交后才更新；准备期间新接收的请求不会被标成候选成员版本。命令 ACK 还由独立 request_id 区分。存活成员会拒绝旧轮次或已取消的 prepare/poll/abort；DPC 只停止取消消息所指轮次的新进程。迟到的旧命令不会暂停当前健康成员。

已有 MLP 同步每轮交换任务量。本版在开启恢复时附带两个 int64 轮次（准备、暂停），载荷由 7 个字段变成 9 个字段，正常步骤仍只有原来那一次 collective。准备消息可以由一个成员传播；暂停共识要求每个存活成员都报告相同的非零暂停轮次。投票直接取本轮 Gloo 交换实际返回的成员数据，不从任务量预留槽位或原 TP 组 mask 推断成员。早收到 `recover_pause` 的成员保留 `running_batch`、`last_batch`，不再选择真实批次，以空批次配合其他成员执行。全员申请后，在同一次 MLP 交换结束处同步设备、设置暂停标志、回复暂停 ACK；该调用不安装候选组。

控制顺序为 `recover_pause`（旧存活成员）→ `recover_switch`（全部成员）→ 发布路由 → `recover_resume`（全部成员）。健康检查成功也不提前解除暂停；恢复命令中的一次新组屏障保证所有成员都收到恢复命令，之后才各自参加正常 MLP 交换和模型执行。重复的同轮恢复命令不会再参加一次屏障，旧轮次命令会被拒绝。原请求、真实批次和 KV 均保留，不需要切换时递归追加 MLP 交换。正常步骤增加 16 字节载荷，最终仍有同步、安装和预热等待，实际吞吐/延迟需同环境测量。

最终切换不调用丢弃请求、retract、flush cache 或前端重试。全员试跑使用保留的 KV 位置 0，并临时保存、改写、还原请求表第 0 行的首位置，避免把一个真实请求的首 KV 当作试跑上下文。源码的页分配器从页 1 开始分配；本机检查覆盖了试跑成功、失败时的请求表还原，真实 NPU KV 与数值一致性仍待验收。切换后已有请求继续留在原 rank，新请求在路由提交后才可发给补回的 rank。恢复本身不主动触发重算；正常调度若因 KV 内存压力发生 retract（释放部分请求的 KV、以后重新计算），需要从服务日志单独统计，不能只凭 length 结束断言完全没有重算。

| 出错时机 | 行为与限制 |
|---|---|
| 准备超时、加载失败、新成员退出、HTTP 操作取消 | 停止本轮新进程，清理候选组；存活服务对象未安装新组，健康存活成员继续服务。返回 408 或 503，取消则结束原等待 |
| 构造线程还在 C++ 内等待 | Python 不强制杀线程。先保留句柄、等待构造退出，再销毁候选组；期间继续服务，但拒绝再次准备，避免累积资源 |
| 候选组销毁失败 | 记录错误并保留所有权，不宣布清理成功；再次准备会被拒绝，需要保留日志排查 |
| 准备期间存活成员又故障 | 旧方案失效，取消候选资源，保留真实故障状态；按原有 scale_down 流程处理新故障，不能承诺故障中的请求继续成功 |
| 暂停协调开始后，任一暂停/安装/恢复失败或操作取消 | 停止服务并保留错误；不返回恢复成功。即使尚未安装，也不自动尝试分布式撤销暂停；部分成员已换组时更不能默认退回三卡 |
| 已提交后再次故障 | 属于新故障，由现有故障检测和缩容流程处理；不回滚上一轮提交 |

`params.drain_timeout` 为兼容旧调用仍做正数检查，本分支不再按它等待请求排空。原有 `drain` 实验只适用于旧串行基线；本分支验收使用新增 `parallel` 模式，`all` 也已改为包含该模式。

## 4. 参考 vLLM 时采用和保留的差别

参考固定在 `d1ad1088bc63d5320689b06ba36fc5ae0564361f`：

- [async_llm.py](https://github.com/vllm-project/vllm/blob/d1ad1088bc63d5320689b06ba36fc5ae0564361f/vllm/v1/engine/async_llm.py)：外层先 prepare，再 commit；提交失败不直接宣布恢复调度。
- [core_client.py](https://github.com/vllm-project/vllm/blob/d1ad1088bc63d5320689b06ba36fc5ae0564361f/vllm/v1/engine/core_client.py)：新成员启动和存活成员准备同时进行，最后 pause、commit、resume，保留 cache。
- [core.py](https://github.com/vllm-project/vllm/blob/d1ad1088bc63d5320689b06ba36fc5ae0564361f/vllm/v1/engine/core.py)：先收到暂停申请的成员标记本地暂停，但继续执行包含空步骤的集合通信；`sync_dp_state` 只有发现暂停数等于DP规模时才返回全员暂停共识。
- [elastic_state.py](https://github.com/vllm-project/vllm/blob/d1ad1088bc63d5320689b06ba36fc5ae0564361f/vllm/distributed/elastic_ep/elastic_state.py)：用独立状态推进后台准备，不阻塞正常调度循环等待整个准备函数。
- [elastic_execute.py](https://github.com/vllm-project/vllm/blob/d1ad1088bc63d5320689b06ba36fc5ae0564361f/vllm/distributed/elastic_ep/elastic_execute.py)：standby 组和活动组分别保存，暂停后再替换；部分后端也把预热留在 commit。

本实现复用的是两阶段顺序、空步骤参与集合通信、全员暂停共识和独立候选对象。差别是把暂停标志与共识并入SGLang已有的MLP任务量交换，不恢复旧版独立的每步恢复同步。没有照搬 CUDA stream、NCCL/NIXL 权重传输或 GPU 图重捕。原 rank 恢复时存活物理专家槽位不变，新成员直接按快照从本地 checkpoint 加载，不需要存活设备传输全部权重。NPU的设备通信预热留在边界内切换。指定vLLM在commit时仍显式pause_scheduler，能复用MoE内核时用keep保留请求/缓存，否则wait排空运行请求；本版保留原批次和KV，但不能据此宣称真实请求全程无停顿。

vLLM 的 DP 结束状态同步默认每 16 步检查，首步也检查；SGLang 的 MLP 任务量原本每步就需要交换。本版沿用 SGLang 的已有频率，不额外创建一套按 16 步运行的同步，也不增加每步通信次数。恢复时的组预热、健康试跑和恢复屏障仍是额外工作，只在最终切换执行。

## 5. 本机检查与实机证据分开记录

2026-12-02 初版的本机隔离 CPU 回归已完成，使用仓库实际控制模块、实际 msgspec 控制结构、实际 Scheduler 方法，替代重量级服务导入。覆盖准备接入、旧请求不阻止准备、后台不安装活动对象、快照变化拒绝、同边界暂停、候选清理、超时/取消/再次故障、迟到退出不关闭接入、切换取消停止服务、KV 请求表还原，以及 Shell/jq 指标。它不是完整 HTTP/NPU 服务测试。

本机真实 Gloo 多进程探针完成 4→3→4，存活 PID 不变、补回 rank 的 PID 改变，求和 10→7→10。该探针范围只有候选组，不包含后台模型加载、MC2 或真实请求 KV。

2026-12-03 早期边界内版本的 171 项 CPU 回归与 Gloo 结果只属于旧实现。2026-12-04 本轮两阶段暂停通过 183 项隔离 CPU 回归；真实 CPU Gloo 4→3→4 实验中，三个存活进程各在准备期间执行 77 步。rank0 早申请暂停，执行 6 个空批次；rank2 随后执行 3 个空批次；rank3 最后申请后全员暂停。安装和健康检查完成后仍保持暂停；故意让 rank3 晚 0.6 秒收到恢复命令，其他成员在新组屏障等待约 0.605 秒，无人提前执行。随后四个进程各执行 5 步，存活 PID 和模拟请求/KV 保留。该实验没有执行 NPU 模型、HCCL 或真实 KV，不能作为实机性能和数值证据。

2026-12-07 成员范围修复完成 185 项 CPU 回归；新增测试先在旧代码复现空槽/旧 mask 导致的假等待及准备轮次丢失，再验证实际交换数据不会漏掉真实成员。真实 CPU Gloo 实验故意保留含故障成员的旧 TP mask，仍完成全员暂停、安装和同步恢复；该修复随后由用户回传 NPU 全场景两轮 12/12 PASS，见第 10 节。完整环境及独立 normal 命令见[可靠性验收的成员范围复验](README_npu_ft_reliability.md#2026-12-07-暂停成员范围修复的复验)。

历史 `3060ee7955` 的用户 NPU 记录证明串行单轮恢复，不能当成本轮并行恢复证据。初版交付时没有可用 NPU 连接；随后用户通过交接仓库回传了实机结果，见第 8 节。

在已装好开发依赖的环境，运行本机/CPU 测试的完整命令：

```bash
PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}" python -m pytest \
  test/registered/unit/fault_tolerance/test_parallel_capacity_recovery.py \
  test/registered/unit/fault_tolerance/test_inband_capacity_recovery.py \
  test/registered/unit/fault_tolerance/test_npu_serving_recovery.py \
  test/registered/unit/fault_tolerance/test_request_drain.py \
  test/registered/unit/fault_tolerance/test_request_journal.py \
  test/registered/unit/fault_tolerance/test_recovery.py \
  test/registered/unit/fault_tolerance/test_manager.py \
  test/registered/unit/fault_tolerance/test_controller.py \
  test/registered/unit/fault_tolerance/test_scheduler_control.py \
  test/registered/unit/fault_tolerance/test_npu_ft_reliability.py \
  test/registered/unit/fault_tolerance/test_ft_worker_delivery.py \
  test/registered/unit/fault_tolerance/test_npu_ft_bench.py -q
```

## 6. NPU 验收：完整命令

在**已同步本分支代码的 NPU 仓库根目录**、原先已验证的 CANN/DeepEP 环境执行。脚本自己启动测试服务，端口 31000 必须空闲；它不停止已有服务。启动参数沿用 DeepSeek-V2-Lite-Chat、TP=DP=EP=4、ops/dynamic、128 冗余、关闭图和 overlap、4096 KV token、最多 8 请求。

第一轮确认功能和重叠：

```bash
MODEL_PATH=/mnt/share/weights/DeepSeek-V2-Lite-Chat \
ASCEND_RT_VISIBLE_DEVICES=8,9,10,11 \
HCCL_SOCKET_IFNAME=enp209s0f3 GLOO_SOCKET_IFNAME=enp209s0f3 \
SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=512 \
FT_PORT=31000 FT_LOAD_RATE=0.05 FT_PROBE_TIMEOUT=30 \
FT_MAX_RUNNING_REQUESTS=8 FT_MAX_TOTAL_TOKENS=4096 \
FT_REQUEST_TIMEOUT=900 FT_DRAIN_TOKENS=256 \
bash test/manual/ep/run_npu_ft_bench.sh parallel --rounds 1 --window 600 \
  --output "artifacts/npu_ft/parallel-check-$(date +%Y%m%d-%H%M%S)"
```

它先杀当轮 rank 1、完成缩容并确认三卡生成。随后在 1536 token 长流运行时，以固定发送计划继续发送 256 token 请求，同时每秒发送一个 1 token 接入探针，探针由正常路由分配，不固定到长流所在的 rank 0，再发起 recover。恢复后检查四卡状态、新 rank 实际生成、存活 PID/创建时间不变、长流正常 length 结束。失败保留服务和全部现场，不自动重试恢复。

脚本要求准备期间既有真实输出 token，也有准备开始后新接收并完成的请求。长请求还须跨过最终切换。若准备太快、探针恰未命中，或长请求提前结束，会报“证据不足”，不能把它记为功能失败或通过。

正式重复测量，仍使用完全相同负载：

```bash
MODEL_PATH=/mnt/share/weights/DeepSeek-V2-Lite-Chat \
ASCEND_RT_VISIBLE_DEVICES=8,9,10,11 \
HCCL_SOCKET_IFNAME=enp209s0f3 GLOO_SOCKET_IFNAME=enp209s0f3 \
SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=512 \
FT_PORT=31000 FT_LOAD_RATE=0.05 FT_PROBE_TIMEOUT=30 \
FT_MAX_RUNNING_REQUESTS=8 FT_MAX_TOTAL_TOKENS=4096 \
FT_REQUEST_TIMEOUT=900 FT_DRAIN_TOKENS=256 \
bash test/manual/ep/run_npu_ft_bench.sh parallel --rounds 5 --window 600 \
  --output "artifacts/npu_ft/parallel-five-$(date +%Y%m%d-%H%M%S)"
```

这五轮各自重新启动服务，不能据此宣称“同一服务连续五次恢复”。同服务多轮仍需额外实机验收。

串行基线对比：保留当前候选目录作为驱动，只让服务加载指定旧源码。先创建独立旧 worktree；不会切换候选工作区。

```bash
SERIAL_SOURCE="$PWD/.cache/npu-parallel-serial-baseline"
git worktree add --detach "$SERIAL_SOURCE" 10334c884d75160b54c743b3eee304fed0ff993e
MODEL_PATH=/mnt/share/weights/DeepSeek-V2-Lite-Chat \
FT_SERVING_SOURCE="$SERIAL_SOURCE" FT_EXPECT_PARALLEL=0 \
ASCEND_RT_VISIBLE_DEVICES=8,9,10,11 \
HCCL_SOCKET_IFNAME=enp209s0f3 GLOO_SOCKET_IFNAME=enp209s0f3 \
SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=512 \
FT_PORT=31000 FT_LOAD_RATE=0.05 FT_PROBE_TIMEOUT=30 \
FT_MAX_RUNNING_REQUESTS=8 FT_MAX_TOTAL_TOKENS=4096 \
FT_REQUEST_TIMEOUT=900 FT_DRAIN_TOKENS=256 \
bash test/manual/ep/run_npu_ft_bench.sh parallel --rounds 5 --window 600 \
  --output "artifacts/npu_ft/serial-five-$(date +%Y%m%d-%H%M%S)"
```

不要同时运行两条实验。交替先跑基线／候选，保持模型、包版本、设备、输入和发包速率一致。旧代码不返回准备／切换计时，因此基线对应字段为 null；可以比较相同窗口吞吐、首 token 时延、长流最大输出间隔和控制请求耗时，不能把未知字段补成 0。

查看最新一轮摘要和各成员边界日志：

```bash
RUN_DIR=$(find artifacts/npu_ft -maxdepth 1 -type d -name 'parallel-check-*' | sort | tail -n 1)
test -n "$RUN_DIR" && test -d "$RUN_DIR/parallel-1"
jq . "$RUN_DIR/parallel-1/summary.json"
jq . "$RUN_DIR/parallel-1/recover.json"
cat "$RUN_DIR/parallel-1/pids-before.json" "$RUN_DIR/parallel-1/pids-after.json"
rg -n 'NPU FT prepare started|NPU FT switch started|NPU FT switch boundary|NPU FT recovery committed|NPU recovery command failed|Retract|retract|Traceback' \
  "$RUN_DIR/parallel-1/server/server.log"
```

`prepare_sec` 从发出准备到全部 ready；`switch_sec` 从开始暂停协调到全员恢复 ACK，包含 `pause_coord_sec`（暂停协调）、`commit_sec`（安装和健康检查）、`resume_sec`（路由发布及同步恢复）；`total_sec` 为准备与切换之和。这些值由控制面计时，不能把 `commit_sec` 当成每个成员的完整暂停时间。每个成员从 `pause consensus reached` 到 `scheduling resumed` 的日志时间及 SSE 最大输出间隔用于核对实际等待。准备吞吐只计最终正常完成请求在该窗口收到的 token；接入探针和主负载分别统计，日志观察器有约 50ms 轮询误差。

## 7. 准备期间再次退出：独立故障用例

在终端 1 启动独立测试，复用上方完整命令但保存到指定新目录：

```bash
MODEL_PATH=/mnt/share/weights/DeepSeek-V2-Lite-Chat \
ASCEND_RT_VISIBLE_DEVICES=8,9,10,11 \
HCCL_SOCKET_IFNAME=enp209s0f3 GLOO_SOCKET_IFNAME=enp209s0f3 \
SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=512 \
FT_PORT=31000 FT_LOAD_RATE=0.05 FT_PROBE_TIMEOUT=30 \
FT_MAX_RUNNING_REQUESTS=8 FT_MAX_TOTAL_TOKENS=4096 \
FT_REQUEST_TIMEOUT=900 FT_DRAIN_TOKENS=256 \
bash test/manual/ep/run_npu_ft_bench.sh parallel --rounds 1 --window 600 \
  --output artifacts/npu_ft/parallel-prepare-exit
```

终端 3 可以先发起一条独立长流，看到持续输出后再到终端 2 注入故障。这条 curl 不由压测脚本管理，因此脚本报错停止采样后，仍可观察服务是否继续完成已有请求：

```bash
curl --noproxy '*' --connect-timeout 2 --max-time 900 -N -sS \
  http://127.0.0.1:31000/generate -H 'Content-Type: application/json' \
  -d '{"text":"Write a detailed numbered explanation of distributed inference and keep generating until the token limit.","routed_dp_rank":0,"stream":true,"sampling_params":{"temperature":0,"max_new_tokens":1536,"ignore_eos":true}}'
```

终端 2 在新 rank 1 启动、尚未出现本轮 switch started 时执行。只查本次服务的后代进程；发现已经切换则停止注入，不复用旧 PID：

```bash
RUN_DIR=artifacts/npu_ft/parallel-prepare-exit/parallel-1
SERVER_PID=$(cat "$RUN_DIR/server/server.pid")
source test/manual/ep/npu_ft_bench_lib.sh
SERVER_TICKS=$(ft_start_ticks "$SERVER_PID")
ft_schedulers "$RUN_DIR/candidates-before-kill.json"
cat "$RUN_DIR/candidates-before-kill.json"
if grep -q 'NPU FT prepare started' "$RUN_DIR/server/server.log" && \
   ! grep -q 'NPU FT switch started' "$RUN_DIR/server/server.log"; then
  JOINER_PID=$(jq -r '.[] | select(.rank==1) | .pid' "$RUN_DIR/candidates-before-kill.json")
  OLD_PID=$(jq -r '.[] | select(.rank==1) | .pid' "$RUN_DIR/pids-before.json")
  test -n "$JOINER_PID" && test "$JOINER_PID" != "$OLD_PID" && kill -KILL "$JOINER_PID"
else
  printf '%s\n' '准备窗口已结束或尚未开始，本轮不注入第二次故障。'
fi
```

检查与 kill 间仍有竞态。如果日志显示 switch 已开始，按切换失败分析，不能把它当成准备失败的回滚证据。准备失败的预期是实验脚本报失败并保留服务现场，服务状态仍为健康三卡，终端 3 的独立长流继续输出，下面的新请求正常生成。脚本会结束它自己启动的客户端，不能把脚本采样流停止当作服务中断证据：

```bash
curl --noproxy '*' --connect-timeout 2 --max-time 5 -sS \
  http://127.0.0.1:31000/fault_tolerance/status | jq .
curl --noproxy '*' --connect-timeout 2 --max-time 60 -sS \
  http://127.0.0.1:31000/generate -H 'Content-Type: application/json' \
  -d '{"text":"The capital of France is","routed_dp_rank":0,"sampling_params":{"temperature":0,"max_new_tokens":16}}' | jq .
rg -n 'prepare aborted|candidate cleanup|NPU replacement|Traceback' \
  artifacts/npu_ft/parallel-prepare-exit/parallel-1/server/server.log
```

回传整个实验目录，并保留最早异常、HTTP 响应、进程身份、原始 SSE 和环境清单。不要在 recover 结果未知时重复 POST。准备期间再次杀存活 rank 会触发原有故障中断策略；当前 12740d8aae 已通过 survivor-fault 两轮和同服务三轮恢复两组；故障中的原请求仍按原故障策略处理，不承诺跨真实故障续推。

## 8. 2026-12-02 实机首轮：恢复成功，探针排队导致严格判据未通过

证据固定到交接仓库 [8f47204](https://github.com/whisky286/sglang-handoff/tree/8f47204aa73ba042d43a6e3325660f651496cec2/validation/2026-12-02-parallel)，服务代码为 `bf10e41d65`。以下是用户/实机验证方回传，不是本机 Agent 直接执行。

| 项目 | 实机结果与范围 |
|---|---|
| 恢复事务 | 4→3→4 成功，全部 healthy，新 rank 1 实际生成 |
| 准备／切换／总时间 | 30.281／4.601／34.883 秒；切换时间包括协调、安装、试跑和路由确认 |
| 准备与推理重叠 | 准备期间收到 834 个有效输出 token；新 rank 19:29:01–19:29:16 加载权重时，存活成员持续 Decode |
| 旧长请求 | 1536 token，normal/length，跨切换；最大输出间隔 4.620 秒，与控制切换时间相近 |
| 准备期间普通新请求 | 7 条最终正常完成；DP2/DP3 的 Prefill/Decode 证明有准备开始后到达的新请求被执行，但这不等于它们全部在准备窗口内结束 |
| 严格探针检查 | 0 条准备开始后到达的探针在准备结束前完成，原 `overlap_pass=false` 继续保留 |

第一次预热失败来自脚本配置错误：脚本固定输入 256 token，源码默认 DeepEP 每 rank 上限是 128，即使不读取 env.sh 也可能失败。不能把这次失败归因于故障恢复。修正后的驱动在未设置上限时，按每 rank 最大并发×256 设置；如果用户显式设置了不足的值，在启动任何服务前报错。默认最大并发 8、DP=4，对应每 rank 2 条，预算为 512。

第二轮探针都固定发到 rank 0，而 rank 0 的两个运行位置被长流和普通负载占满。1-token 只限制输出长度，不会让它跳过排队。原脚本又只给探针 10 秒，因而它们在队列中超时。控制提交后，rank 0 在 19:29:25 继续 Decode，队列从 14 逐步降至 0（19:30:02），新 rank 1 在 19:29:22 开始 Prefill；这些证据支持排队解释，不支持切换后全局调度卡死的判断。

驱动修正：

- `parallel` 默认主负载从 0.2 降为 0.05 请求/秒，给功能验收留下调度空间；仍可显式设置压力负载。
- 接入探针使用正常路由，不固定 rank 0；超时可用 `FT_PROBE_TIMEOUT` 设置，默认 30 秒。
- 准备期间“已完成的新请求”同时统计探针和主负载。只有发送和正常完成都在准备窗口内才计入；不把窗口后才完成的请求冒充窗口内完成。
- 单独显示准备期间开始执行的新请求数，帮助区分“没有接入”和“接入后排队”；不使用 HTTP 200 单独证明已被调度。
- 准备窗口的延迟只展示测量值，不再用巨大占位阈值给出 `qualified=true`。

修正没有改变恢复实现或 FCFS 调度，也没有给探针插队。新的严格检查仍要求准备期间同时有有效输出、且至少一个新接收请求正常完成；修正脚本尚未在 NPU 上运行。下一轮使用第 6 节的新命令，基线和候选都固定相同负载、并发、KV 和通信预算，不能把原 0.2 负载结果与新 0.05 结果直接作性能对比。

交接报告说失败服务被保留；当前进程是否仍在运行未知。不要使用报告里的 PID 数字直接 kill。需要结束这次实验时，在原 NPU 仓库根目录按记录的启动时间检查身份，再停止对应主进程：

```bash
cd /home/hww/projects/sglang
CASE_DIR=artifacts/npu_ft/parallel-check-20261202-192657/parallel-1
source test/manual/ep/npu_ft_bench_lib.sh
SERVER_PID=$(cat "$CASE_DIR/server/server.pid")
SERVER_TICKS=$(jq -r 'select(.event=="server_started") | .details.start_ticks' "$CASE_DIR/events.jsonl" | tail -n 1)
if ft_identity_matches "$SERVER_PID" "$SERVER_TICKS"; then
  ps -p "$SERVER_PID" -o pid,ppid,lstart,args
  kill -TERM "$SERVER_PID"
else
  printf '%s\n' '记录进程已退出或身份不匹配，不发送信号。'
fi
ss -H -ltnp 'sport = :31000'
npu-smi info
```

确认该实验退出、端口与测试设备可用后更新分支，再执行第 6 节命令。若本地有未提交修改，Git 会要求先处理，命令不会强制覆盖：

```bash
cd /home/hww/projects/sglang
git fetch https://github.com/whisky286/sglang.git parallel-capacity-recovery &&
git switch parallel-capacity-recovery &&
git merge --ff-only FETCH_HEAD
```

## 9. 同一服务多轮与准备失败验收

新增 `reliability` 模式、按恢复轮次取消和候选资源只读检查，完整命令见 [可靠性验收](README_npu_ft_reliability.md)。它覆盖 normal、同服务 repeat、新成员退出、准备超时、显式取消、存活成员再次故障，并记录请求排队时间。这些路径已在 12740d8aae 完成六场景两轮 12/12 NPU 验收；原 `7994851d48` 单轮结果仍只属于历史版本。

## 10. 两阶段暂停及成员范围修复：NPU 12/12 PASS

用户回传 [handoff 8981da6d](https://github.com/whisky286/sglang-handoff/blob/8981da6d62c9afccfd1a43aeb90a0d8e0bfb81e3/validation/2026-12-07-inband-pause-consensus-fix/REPORT.md)，被测提交为 12740d8aae27f61bc227f00273154dd7d41cb854；normal、repeat、joiner-exit、timeout、cancel、survivor-fault 各两轮通过。两个 repeat 均含同服务三轮恢复，版本 2/4/6，各成员最终 validated、resumed 版本一致，调度开启。

两个 normal 准备分别为 30.551 / 29.586 秒，期间完成 27 / 26 个新请求、输出 523 / 496 token；切换接入和长请求正常跨切换检查均通过。8 份可用恢复计时中，暂停协调为 0.126–0.142 秒，安装和验证为 4.161–4.737 秒，整个切换为 4.295–4.865 秒。0.13 秒只代表协调，不是完整推理停顿。

本机已逐项核对 17 份原始材料、12 个 case 摘要和资源快照。回传未包含本轮完整 server.log、SSE 或 PID 原件，不能独立复算输出间隔、核对每个成员完整暂停时间或证明 KV 数值/零重算。报告仍提到的“16 槽位”也没有新增布局日志，保留为此前推断。repeat 的旧通信对象 8→16→24、首末设备内存差 0，不能把功能通过说成已解决长期资源释放。当前环境和更多结果见[可靠性验收](README_npu_ft_reliability.md#12740d8aae-实机复验1212-通过)。

## 11. 退休资源回收：本机实现（历史）

本次差异以 `ae3a577c3ef96ec91ac09efe42b452b1a39b7c9c` 为起点，在既有暂停边界内增加旧资源回收。新成员安装和健康检查完成后、recovery validated/ACK 前，递归处理被替换的 `RecoveryGroups`：销毁已解绑的旧 Gloo，解除旧 DeepEP Buffer 的最终 Python 所有权，并按对象身份去重。当前 context、默认组、WORLD/TP/MOE_EP 的 device/cpu 组、当前 MLP 及 EPLB control/device 组均受保护。销毁成功才删除所有权记录；失败保留失败对象和错误并令本次切换失败，重试不会重复销毁已经成功的对象。候选中止清理采用同样的逐项删除原则。

旧 HCCL 默认保留。`SGLANG_NPU_FT_DESTROY_RETIRED_HCCL=1/true/yes/on` 才开启试验性销毁，默认验收不能设置。NPU 版 DeepEP Buffer 尚未确认可用的显式原生销毁接口，因此这里只承诺解除 Python 所有权，不套用 CUDA 清理函数，也不承诺原生显存立即下降。缩容时若旧 MLP 组仍由 TP 等协调器持用，会继续保留，不能为追求计数清零而销毁活组。

2026-12-08 本机完整 12 文件恢复回归实际运行 193 项并通过，MLP 隔离模块另运行 11 项并通过；项目指定的 Ruff `F401,F821,UP037`、8 个改动 Python 文件 AST、Shell 语法及差异格式检查通过。临时环境没有 Black/isort，未运行这两项。广泛启用全部 Ruff 规则会在这些既有文件报告 84 项历史/风格问题，不是项目门槛，也未据此重构无关代码。

真实 Darwin/torch 2.10.0 Gloo 十轮探针逐轮创建四套健康组、销毁上一代后再采样。每个持续存活进程共销毁 36 个旧组，最终只有 4 个活动组、退休列表为 0；第 2 至 10 轮线程增长为 0，RSS 没有增长趋势。但每个已销毁组仍遗留 3 个文件描述符，每个存活进程每轮增加 12、首末增加 96；`lsof` 显示主要为 `kqueue`、目录和 `/dev/null`。显式删除包装对象、执行 `gc.collect()` 和等待后仍未消失，所以该探针的完整资源检查结论不是 PASS。它证明本机 Gloo 的线程不再累积、RSS 保持稳定，同时暴露 Darwin 描述符残留（含部分 socket）；不能外推成 Linux/NPU 行为，也不覆盖 HCCL、DeepEP、模型或 KV。

NPU 验收先跑默认配置的同服务 repeat，再跑完整 all。脚本在每轮四卡、三卡、恢复后保存 `/proc` 原始文件、完整 `npu-smi info`、inspect、PID 和资源汇总；只有同 PID 且同启动时间的样本才计算增量，身份变化或不可读值为 null。恢复后强制要求无 cleanup error、退休 Gloo/Buffer 为 0；当前repeat还要求资源采样完整，未知显存不能作为通过。后续2c9c328d0e已由用户回传上述回收检查通过，但当时原生资源完全释放仍未证明，默认保留HCCL时有GB级进程显存增长。后续销毁对照见第13节及[可靠性验收](README_npu_ft_reliability.md)。

## 12. 锁修复 NPU 回传：功能通过，HCCL显存仍增长

来源报告标注2026-12-09，被测代码2c9c328d0e，固定[handoff a31f570b](https://github.com/whisky286/sglang-handoff/blob/a31f570ba8084a02c61ae3a925b5f0df5ac72970/validation/2026-12-09-resource-cleanup-lock-fix/REPORT.md)。专项survivor-fault两轮通过，附带首轮日志确认epoch3两员缩容ACK收齐、候选清理完成，没有字典遍历异常；该日志锁等待最大26微秒，汇总最大46微秒。正常推理不获取这把锁。

六类场景各两轮包含补跑：第二轮cancel初始化遇到41023端口冲突，随后cancel与survivor-fault各单独补跑通过。不能写成单次完整套件一次通过12/12。normal两轮准备29.79/29.74秒，切换4.42/4.96秒，准备内各完成26个新请求、输出499/491token；长请求跨切换检查通过，但完整SSE、KV数值和逐成员暂停时间未附。

两组repeat均报告Gloo/Buffer退休计数归零、FD首末不增长；HCCL每个持续存活进程首末增加8个，线程增加24个。rank2/3首轮到第三轮的进程显存各增加12355MiB，约12.1GiB，平均每次新增恢复约6.03GiB；rank0仅增加103/104MiB。allocated/reserved不变不能代表整个进程显存不变。

该轮的下一步是单独对照保留/销毁旧HCCL；当时缺少repeat三阶段原件，默认不启用试验性销毁。后续对照已补齐原始采样，结果见第13节。本轮只核对用户回传材料，没有新增本机模型或NPU执行。

## 13. 旧HCCL销毁对照：持续增长消失，默认暂未改变

内部验证方在0405deed93（业务代码同2c9c328d0e）上完成保留／销毁两组独立三轮repeat，固定[handoff 16df6ace](https://github.com/whisky286/sglang-handoff/blob/16df6ace08d36f4a9824b42c574f4b60adb71516/validation/2026-12-09-hccl-retain-destroy-compare/REPORT.md)。本机已解开完整证据包，归档内摘要与顶层文件逐字节一致，并直接核对原始npu-smi、PID、服务日志和长请求结果；没有直接执行NPU或模型。

| 每轮恢复后进程统计，MiB | 保留rank2/3 | 销毁rank2/3 |
|---|---:|---:|
| cycle1 | 33033 | 29025 |
| cycle2 | 39212 | 23032 |
| cycle3 | 45388 | 16911 |
| 首轮到末轮增量 | +12355 | -12114 |

相同时间窗口下，保留组跨两次新增恢复平均约6.033GiB/次，销毁组不再出现该持续增长。销毁组每轮退休HCCL为0、累计销毁4/8/12，未见清理错误或`HcclCommDestroy`；六条长请求均HTTP 200、normal、512 token，最终四卡healthy。保留组存活rank线程首末+24，销毁组为0，两组FD均不增长。

进一步核对同份npu-smi的整卡HBM：保留组三个存活卡首末各增加12375–12376MiB，销毁组仅增加136–138MiB。销毁组末轮整卡33986–34339MiB，新rank1所在卡为33207MiB，整卡占用没有降到进程列显示的约17GB，也没有低于初始约28GiB的整卡基线。因此，不能用进程列的下降量直接计算物理释放量，或据此判断整卡存在17GB/30GB的明显不均衡。详细整卡表见[可靠性验收](README_npu_ft_reliability.md)。

该轮只证明该环境单次 A/B 的 repeat 范围，不能宣称全部原生资源已释放。后续启用销毁的完整六场景两轮结果已补齐，见第 14 节。复现命令采用外层保存日志、`run/` 子目录保存验收结果，见[可靠性验收](README_npu_ft_reliability.md#内部执行-agent销毁路径完整故障回归)。服务默认仍为 `SGLANG_NPU_FT_DESTROY_RETIRED_HCCL=0`。

## 14. 销毁路径完整验收：单次 12/12 通过

固定 [handoff 6cd31043](https://github.com/whisky286/sglang-handoff/blob/6cd31043ab215409951928f5c2d639e63af8996f/validation/2026-12-09-hccl-destroy-all/REPORT.md) 记录 2026-12-09 18:50:15–19:35:26 的完整运行；被测 6f46754d31 只改说明，业务代码同 2c9c328d0e，tracked 差异为空。本机于 2026-12-10 核对 50 份文件及含 5186 份文件的证据包；包内外根汇总一致，12 个场景互不重复，`success=true, passed=12, expected=12`，没有用补跑合并结果。本机没有执行 NPU 或模型。

本轮显式设置 `SGLANG_NPU_FT_DESTROY_RETIRED_HCCL=1`，仍为单机 NPU 0–3、TP=DP=EP=4、DeepSeek-V2-Lite-Chat、MC2/ops/AIV、lo、HCCL 缓冲 1000 MiB，关闭图和调度 overlap。normal、repeat、joiner-exit、timeout、cancel、survivor-fault 各两轮均通过；准备失败后候选资源清理完成，可在同服务再次恢复四卡。二次故障后最终 rank0/3 健康、rank1/2 退出，候选清理完成且两卡调度开启。

正常场景准备 30.793/30.689 秒，期间各完成 27 个新请求、输出 523/527 token；总恢复 35.388/35.702 秒，整个切换 4.595/5.013 秒。两条 1536-token 长流和 repeat 六条 512-token 长流均正常完成；从原始 token 时间线重算最大输出间隔，normal 为 4.60/5.01 秒，repeat 为 4.74–5.17 秒。暂停协调约 0.13 秒只是切换的一部分，不能称整个停顿只有 0.13 秒。

两组 repeat 的三个存活 Scheduler 跨三轮 PID/启动时间不变。每个存活卡首轮恢复后到第三轮的整卡 HBM 增量分别为 138/137/138 和 138/139/137 MiB，线程/FD 首末增长为 0。94 份摘要内的 Scheduler 快照退休 HCCL/Gloo/Buffer 均为 0，清理错误为 null；repeat 累计销毁 HCCL 为 4/8/12。完整服务日志未检索到 HCCL 销毁、候选清理、退休清理或字典遍历错误，故障注入的预期异常仍存在。

这些证据支持当前配置的完整验收和回收检查通过。默认保留策略本轮未改；首次恢复仍增加约 5 GiB 整卡占用，分配构成未查明。更多轮次和压力、KV 数值一致或零重算、图、调度 overlap、多机、PD 尚未验证；真实二次故障影响的请求不承诺续推。逐轮整卡表、计时与原始材料核对范围见[可靠性验收](README_npu_ft_reliability.md)。
