# 原 rank 并行容量恢复：实现与验收

本分支让存活成员继续服务、新成员同时准备，最后在已有MLP同步点内完成切换。当前版本不设置存活Scheduler暂停标志，不增加独立的逐步通信，也不增加首次启动就绪屏障。准备和切换期间均接收请求；已有请求保留批次和KV。**本轮边界内切换尚未NPU验证；历史e0035fc79e的专项2/2及整组6/6，覆盖的是前一版显式暂停链路。**

代码起点为 `10334c884d75160b54c743b3eee304fed0ff993e`，分支为 `parallel-capacity-recovery`。独立 worktree 位于原仓库的 `.cache/codex-worktrees/parallel-capacity-recovery`。原工作区和请求续推分支未切换；本实现不依赖请求续推。

## 1. 原链路的停顿发生在哪里

| 模块 | 指定基线的实际行为 | 本次调整 |
|---|---|---|
| HTTP、TokenizerManager、FT manager | `ft_operation_in_progress` 一置位就拒绝新接入 | 准备和切换只锁控制操作，健康成员仍接单；路由提交前新请求仍发往原存活成员 |
| `manager._apply_recover` | 先等前端请求结束，再用 `recover_check_idle` 检查全部 Scheduler 队列、批次和延迟 KV 释放 | 补卡不再调用排空。原排空工具和故障收尾保留，原请求记录也保留，但派发版本改为已提交的成员版本 |
| Scheduler | 收到 `recover_pause` 后立即暂停、同步设备并丢弃在途窗口 | 把准备/切换轮次附在已有MLP任务量交换中，在该调用内安装候选组、验证并继续；不设置存活成员暂停标志 |
| `prepare_survivor` | 安装默认组、WORLD/TP/EP 组、专家映射和成员状态，然后等新成员 loaded | 只保存快照，后台构造候选组和等待 loaded；由边界内切换调用 `install_survivor` 安装 |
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
| WORLD/TP/EP、默认组、active mask、专家路由表切换 | 存活成员从已有MLP交换读到同一切换轮次，先同步设备，再安装候选对象 | 切换调用内等待，不进入暂停循环 |
| HCCL 首次 all-reduce、MC2 buffer 创建、模型试跑 | 候选对象安装后，全员参加；健康门要求有限 logits | 切换调用内等待 |
| 继续执行、发布路由 | 全员健康后继续MLP同步；manager收齐switch ACK，再发布新成员路由 | 切换期间仍接收请求，已经选中的批次会保留 |

新成员仍会参加候选组构造，但存活成员的后台线程也会参加，不再形成“新成员等启动 collective、存活成员只等 loaded”的互等。新成员复用启动器随机种子；NPU eager runner 的本地初始化不提前执行全员模型预热。执行图、调度 overlap 和 PD 继续受现有配置门禁限制。

后台线程只创建独立组，前台只使用当前组，两者不会并发写同一映射或默认组。C10d（PyTorch 的通信组管理代码）仍共用进程内注册表，HCCL/CANN 的线程行为也依赖实际版本；本机 mock 和 Gloo 通过不能证明目标 HCCL 线程构造不会拖慢推理。验收必须观察准备期间的真实 token 输出。

## 3. 准备完成、切换和失败

准备完成需要全部存活成员报告 ready：候选组已构造；每个新成员的 Scheduler、模型、KV 初始化已结束并写入本轮 loaded；KV 容量匹配；每个存活成员的专家快照相同，当前物理映射未改变。新成员保持暂停且不进入路由。

每次尝试分配新 `membership_epoch`，即使取消也不复用。快照、组名、loaded 键都带该轮次。请求记录使用单独的 `serving_membership_epoch`，只有缩容或补卡提交后才更新；准备期间新接收的请求不会被标成候选成员版本。命令 ACK 还由独立 request_id 区分。存活成员会拒绝旧轮次或已取消的 prepare/poll/abort；DPC 只停止取消消息所指轮次的新进程。迟到的旧命令不会暂停当前健康成员。

已有MLP同步每轮交换任务量。本版在开启恢复时附带两个int64轮次（准备、切换），载荷由7个字段变成9个字段，正常步骤仍只有原来那一次collective。任一成员收到准备消息，所有成员在同一次交换后保存快照并冻结专家重排；任一成员收到switch消息，全员在该调用里安装、验证并继续。

切换前选中的批次不丢弃。由于旧MLP结果来自三卡，安装后必须重新用四卡交换一次任务量；回归成员通过健康检查后，从空闲循环参加这次交换。额外一次交换只发生在切换步骤。存活成员始终不设置暂停标志，但组安装、HCCL预热和模型试跑仍会阻塞下一次执行，不能称零停顿。首次启动新增barrier及独立恢复轮次all_gather已删除。正常步骤载荷增加16字节，实际吞吐/延迟仍需同环境测量。

最终切换不调用丢弃请求、retract、flush cache 或前端重试。全员试跑使用保留的 KV 位置 0，并临时保存、改写、还原请求表第 0 行的首位置，避免把一个真实请求的首 KV 当作试跑上下文。源码的页分配器从页 1 开始分配；本机检查覆盖了试跑成功、失败时的请求表还原，真实 NPU KV 与数值一致性仍待验收。切换后已有请求继续留在原 rank，新请求在路由提交后才可发给补回的 rank。恢复本身不主动触发重算；正常调度若因 KV 内存压力发生 retract（释放部分请求的 KV、以后重新计算），需要从服务日志单独统计，不能只凭 length 结束断言完全没有重算。

| 出错时机 | 行为与限制 |
|---|---|
| 准备超时、加载失败、新成员退出、HTTP 操作取消 | 停止本轮新进程，清理候选组；存活服务对象未安装新组，健康存活成员继续服务。返回 408 或 503，取消则结束原等待 |
| 构造线程还在 C++ 内等待 | Python 不强制杀线程。先保留句柄、等待构造退出，再销毁候选组；期间继续服务，但拒绝再次准备，避免累积资源 |
| 候选组销毁失败 | 记录错误并保留所有权，不宣布清理成功；再次准备会被拒绝，需要保留日志排查 |
| 准备期间存活成员又故障 | 旧方案失效，取消候选资源，保留真实故障状态；按原有 scale_down 流程处理新故障，不能承诺故障中的请求继续成功 |
| 已开始边界内安装组、验证或发布路由后失败／取消 | 走原有停止服务路径。部分成员可能已换组，不能默认可以回滚到三卡；不返回“恢复成功” |
| 已提交后再次故障 | 属于新故障，由现有故障检测和缩容流程处理；不回滚上一轮提交 |

`params.drain_timeout` 为兼容旧调用仍做正数检查，本分支不再按它等待请求排空。原有 `drain` 实验只适用于旧串行基线；本分支验收使用新增 `parallel` 模式，`all` 也已改为包含该模式。

## 4. 参考 vLLM 时采用和保留的差别

参考固定在 `d1ad1088bc63d5320689b06ba36fc5ae0564361f`：

- [async_llm.py](https://github.com/vllm-project/vllm/blob/d1ad1088bc63d5320689b06ba36fc5ae0564361f/vllm/v1/engine/async_llm.py)：外层先 prepare，再 commit；提交失败不直接宣布恢复调度。
- [core_client.py](https://github.com/vllm-project/vllm/blob/d1ad1088bc63d5320689b06ba36fc5ae0564361f/vllm/v1/engine/core_client.py)：新成员启动和存活成员准备同时进行，最后 pause、commit、resume，保留 cache。
- [elastic_state.py](https://github.com/vllm-project/vllm/blob/d1ad1088bc63d5320689b06ba36fc5ae0564361f/vllm/distributed/elastic_ep/elastic_state.py)：用独立状态推进后台准备，不阻塞正常调度循环等待整个准备函数。
- [elastic_execute.py](https://github.com/vllm-project/vllm/blob/d1ad1088bc63d5320689b06ba36fc5ae0564361f/vllm/distributed/elastic_ep/elastic_execute.py)：standby 组和活动组分别保存，暂停后再替换；部分后端也把预热留在 commit。

本实现复用的是两阶段顺序和独立候选对象。没有照搬 CUDA stream、NCCL/NIXL 权重传输或 GPU 图重捕。原 rank 恢复时存活物理专家槽位不变，新成员直接按快照从本地 checkpoint 加载，不需要存活设备传输全部权重。NPU的设备通信预热留在边界内切换。指定vLLM在commit时仍显式pause_scheduler，能复用MoE内核时用keep保留请求/缓存，否则wait排空运行请求。本轮按用户要求试验SGLang边界内切换，不能把它描述成vLLM本来就没有暂停。

## 5. 本机检查与实机证据分开记录

2026-12-02 初版的本机隔离 CPU 回归已完成，使用仓库实际控制模块、实际 msgspec 控制结构、实际 Scheduler 方法，替代重量级服务导入。覆盖准备接入、旧请求不阻止准备、后台不安装活动对象、快照变化拒绝、同边界暂停、候选清理、超时/取消/再次故障、迟到退出不关闭接入、切换取消停止服务、KV 请求表还原，以及 Shell/jq 指标。它不是完整 HTTP/NPU 服务测试。

本机真实 Gloo 多进程探针完成 4→3→4，存活 PID 不变、补回 rank 的 PID 改变，求和 10→7→10。该探针范围只有候选组，不包含后台模型加载、MC2 或真实请求 KV。

2026-12-03 的边界内切换版本另完成171项隔离CPU回归。新增真实CPU Gloo进程实验中，原rank1退出、替代进程后台准备时，每个存活进程完成79次原有MLP交换；切换时只追加一次新成员组的任务量交换，随后四个进程继续执行。存活进程PID不变、暂停标志始终为false，选中的批次及模拟KV对象保留。该实验替代了NPU安装与健康检查，只证明CPU通信顺序和控制状态；尚未证明本版真实模型推理、HCCL、KV数值或切换耗时。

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
  test/registered/unit/fault_tolerance/test_npu_ft_bench.py -q
```

## 6. NPU 验收：完整命令

在**已同步本分支代码的 NPU 仓库根目录**、原先已验证的 CANN/DeepEP 环境执行。脚本自己启动测试服务，端口 31000 必须空闲；它不停止已有服务。启动参数沿用 DeepSeek-V2-Lite-Chat、TP=DP=EP=4、ops/dynamic、128 冗余、关闭图和 overlap、4096 KV token、最多 8 请求。

第一轮确认功能和重叠：

```bash
MODEL_PATH=/mnt/share/weights/DeepSeek-V2-Lite-Chat \
ASCEND_RT_VISIBLE_DEVICES=4,5,6,7 \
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
ASCEND_RT_VISIBLE_DEVICES=4,5,6,7 \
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
ASCEND_RT_VISIBLE_DEVICES=4,5,6,7 \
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

`prepare_sec` 从发出准备到全部 ready；`switch_sec` 从发出switch到全部健康ACK和路由确认，包含边界协调、安装、预热和试跑；`total_sec` 是两者之和。每个Scheduler在切换函数内的执行等待，需用boundary started/completed日志及SSE最大输出间隔核对。准备期间吞吐仅计入最终正常完成请求在该窗口收到的 token；接入探针与主负载分别保存，P95 首 token 和平均每 token 时延也分别统计。日志观察器约有 50ms 轮询误差，SSE 单调时钟分辨率约 10ms。

## 7. 准备期间再次退出：独立故障用例

在终端 1 启动独立测试，复用上方完整命令但保存到指定新目录：

```bash
MODEL_PATH=/mnt/share/weights/DeepSeek-V2-Lite-Chat \
ASCEND_RT_VISIBLE_DEVICES=4,5,6,7 \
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

回传整个实验目录，并保留最早异常、HTTP 响应、进程身份、原始 SSE 和环境清单。不要在 recover 结果未知时重复 POST。准备期间再次杀存活 rank 会触发原有故障中断策略；本轮 CPU 已检查方案失效，但真实 NPU 多故障和同服务多轮仍未验证。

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

新增 `reliability` 模式、按恢复轮次取消和候选资源只读检查，完整命令见 [可靠性验收](README_npu_ft_reliability.md)。它覆盖 normal、同服务 repeat、新成员退出、准备超时、显式取消、存活成员再次故障，并记录请求排队时间。上述新增路径只完成本机检查，尚未执行 NPU 验收；原 `7994851d48` 单轮 NPU PASS 不代表这些场景已通过。
