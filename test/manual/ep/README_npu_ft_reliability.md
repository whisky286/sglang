# 并行容量恢复：一键可靠性验收

**资源回收版另有回归：3a701cd52 在准备期间再次故障时失败；本次修复已通过本机检查，尚未 NPU 复验。**详情和完整命令见下一节。下文 12740d8aae 的 12/12 仍是历史功能基线，不能代表资源回收版已经通过。

**历史功能基线：12740d8aae 已由用户回传 NPU 全场景两轮 12/12 PASS，包含正常恢复、同服务三轮恢复和四类准备失败处理。**本机于 2026-12-08 核对固定 handoff 的 17 份材料及全部 12 个场景摘要；结果和证据范围见“12740d8aae 实机复验”一节。

历史记录：这套脚本把“同一服务连续恢复”和“准备中途失败”分开验收。`e0035fc79e` 已由用户回传 NPU 验证：survivor-fault两轮通过，随后完整六场景6/6通过。正常场景准备30.542秒、切换4.822秒，准备内27条新请求完成、输出521 token，1536-token长流正常跨切换。完整证据见[固定交接报告](https://github.com/whisky286/sglang-handoff/blob/75ae755f6edbdf5aa0f21076d98caa6951ab4cf4/validation/2026-12-03-reliability-fix/REPORT.md)。

2026-12-03 的旧版实机记录确认第二次缩容返回200，耗时0.30/0.29秒；rank0/3收到指令、完成设备恢复/映射/健康检查、清理候选资源并恢复两卡生成。旧版 `a3313f28aa` 的5/6及两次失败记录仍保留，旧现场没有DPC堆栈；这次通过支持控制发送/清理修复有效，不把所有507046归为同一根因。

当前版本采用两阶段暂停：`recover_pause` 让早收到的存活成员保留真实批次、以空批次继续通信，原有 MLP 交换确认全员同轮次后才一致暂停；manager 收齐暂停 ACK 后发 `recover_switch`，全员验证后发布路由并发 `recover_resume`。恢复命令中的新组屏障防止单个成员提前执行。正常步骤不增加独立 collective，也不增加首次启动 barrier；准备与切换期间新请求仍可接入，最终暂停期间排队。**05830c2672 的暂停共识失败保留为历史回归；当前成员范围修复 12740d8aae 已完成这套六场景两轮验收。**

运行入口仍是 `run_npu_ft_bench.sh`，新增 `reliability` 模式，不依赖 Python 验收脚本。服务启动入口保留 `python -m sglang.launch_server`。

## 2026-12-08 资源回收回归：修复待实机复验

[handoff 54f514cb](https://github.com/whisky286/sglang-handoff/blob/54f514cb72c4e13aaba2a3c161c16e603de3345d/validation/2026-12-08-resource-cleanup-survivor-fault/REPORT.md)回传：3a701cd52 的 normal、repeat、joiner-exit、timeout、cancel 通过，survivor-fault 的第二次缩容失败。旧版 ae3a577c3 同机两轮通过。两份原始日志均显示，epoch 2 的后台候选清理在 epoch 3 的设备恢复期间完成；torch_npu.stop_device 遍历全局通信组登记表时，后台 destroy_process_group 删除表项，触发 dictionary changed size during iteration。

缩容后清理旧 MLP 组本身在 stop/restart 之后顺序执行，单独把这一步后移不能解决后台候选清理的并发。本次用同一把进程内锁保护候选建组、销毁组、替换默认组和 stop/restart/reinit/synchronize。等待候选构造结果放在锁外；候选拿到锁后先检查取消标志，避免继续注册已失效轮次。正常推理不获取这把锁、不新增 collective。已经进入 C++ 的建组不能强行取消，故障恢复可能等待该次调用返回或建组超时；新增 acquired group lifecycle lock 日志记录等待秒数，实机等待成本尚未验证。

旧采样器把 npu-smi 的 NPU/Chip 列当成 PID，把进程名列当成显存，因此本轮 process_hbm_growth_bytes 全为 null。本次按标题定位 PID、容器 PID 和 Process memory(MB)；在真实历史输出上可读到对应的55527MB。repeat 现在要求 four/three/recovered 三阶段的 RSS、线程、描述符和进程显存均可读；缺项保留原始文件并停止验收，不把未知显存记成0或资源通过。这个历史解析检查不是本轮 NPU 显存测量。

先执行专项复验。以下沿用最新 handoff 的设备0–3、lo和1000MiB缓冲；不启用试验性旧 HCCL 销毁。脚本会拒绝占用中的31000端口，保留其他服务。

```bash
cd /home/hww/projects/sglang &&
. /home/hww/env.sh &&
git switch parallel-capacity-recovery &&
git pull --ff-only https://github.com/whisky286/sglang.git parallel-capacity-recovery &&
PATH=/home/hww/miniconda3/envs/sglang-ft/bin:$PATH \
MODEL_PATH=/mnt/share/weights/DeepSeek-V2-Lite-Chat \
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 \
HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo HCCL_BUFFSIZE=1000 \
HCCL_OP_EXPANSION_MODE=AIV HCCL_EXEC_TIMEOUT=2 HCCL_EVENT_TIMEOUT=3 \
SGLANG_HOST_IP=127.0.0.1 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=512 \
SGLANG_NPU_FT_DESTROY_RETIRED_HCCL=0 \
FT_PORT=31000 FT_LOAD_RATE=0.05 FT_PROBE_TIMEOUT=30 \
FT_MAX_RUNNING_REQUESTS=8 FT_MAX_TOTAL_TOKENS=4096 \
FT_REQUEST_TIMEOUT=900 FT_PREPARE_TIMEOUT=20 FT_CLEANUP_TIMEOUT=630 \
bash test/manual/ep/run_npu_ft_bench.sh reliability \
  --case survivor-fault --rounds 2 \
  --output "artifacts/npu_ft/resource-cleanup-lock-survivor-$(date +%Y%m%d-%H%M%S)"
```

专项预期两轮均恢复到rank0/3 healthy、rank1/2 dead、epoch3，候选清理完成，登记表遍历异常不再出现。然后运行完整验收，核对资源采样与计数：

```bash
cd /home/hww/projects/sglang &&
. /home/hww/env.sh &&
git switch parallel-capacity-recovery &&
git pull --ff-only https://github.com/whisky286/sglang.git parallel-capacity-recovery &&
PATH=/home/hww/miniconda3/envs/sglang-ft/bin:$PATH \
MODEL_PATH=/mnt/share/weights/DeepSeek-V2-Lite-Chat \
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 \
HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo HCCL_BUFFSIZE=1000 \
HCCL_OP_EXPANSION_MODE=AIV HCCL_EXEC_TIMEOUT=2 HCCL_EVENT_TIMEOUT=3 \
SGLANG_HOST_IP=127.0.0.1 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=512 \
SGLANG_NPU_FT_DESTROY_RETIRED_HCCL=0 \
FT_PORT=31000 FT_LOAD_RATE=0.05 FT_PROBE_TIMEOUT=30 \
FT_MAX_RUNNING_REQUESTS=8 FT_MAX_TOTAL_TOKENS=4096 \
FT_REQUEST_TIMEOUT=900 FT_PREPARE_TIMEOUT=20 FT_CLEANUP_TIMEOUT=630 \
bash test/manual/ep/run_npu_ft_bench.sh reliability \
  --case all --repeat-cycles 3 --rounds 2 \
  --output "artifacts/npu_ft/resource-cleanup-lock-all-$(date +%Y%m%d-%H%M%S)"
```

完整验收预期12/12，repeat的退休Gloo/Buffer为0、无清理错误，显存采样不再全为null。HCCL仍按默认保留，因此不要求退休HCCL归零，也不把12/12称为物理内存零增长。回传完整目录，保留各阶段资源原件、server.log、SSE、PID和启动命令；同时核对锁等待、准备/切换时间和首末资源增量。本轮只有本机CPU检查，不能宣称NPU暂停或内存已改善。

## 12740d8aae 实机复验：12/12 通过

来源固定为 [handoff 8981da6d](https://github.com/whisky286/sglang-handoff/blob/8981da6d62c9afccfd1a43aeb90a0d8e0bfb81e3/validation/2026-12-07-inband-pause-consensus-fix/REPORT.md)，实机日期为 2026-12-07。本轮不是本机会话直接执行 NPU。根汇总 success=true、passed=expected=12，12 个 case 文件齐全，六个场景各两次；两个 repeat 各含同服务三轮、提交版本 2/4/6。

| normal 摘要 | 第一轮 | 第二轮 |
|---|---:|---:|
| 准备时间 | 30.551 秒 | 29.586 秒 |
| 整个最终切换 | 4.295 秒 | 4.800 秒 |
| 其中暂停协调 | 0.132 秒 | 0.135 秒 |
| 其中安装和健康检查 | 4.161 秒 | 4.664 秒 |
| 其中路由及同步恢复 | 0.0018 秒 | 0.0017 秒 |
| 准备内完成的新请求 | 27 | 26 |
| 准备内输出 token | 523 | 496 |
| 准备内探针 P95 延迟 | 0.27 秒 | 0.28 秒 |

两个 normal 都有 overlap_pass、switch_admission_observed、switch_admission_pass、long_spans_switch 为 true。结合被测版本的验收检查，支持准备期间继续输出并完成新请求、存活 Scheduler 不重启、长请求正常跨切换及新成员接单。回传的 normal 是删减摘要，未附完整 server.log、SSE、PID 快照和各成员暂停时刻，不能独立重算逐 token 时间线、证明 KV 数值一致或完全没有重算。

8 份现有恢复计时（2 个 normal、6 个 repeat cycle）里，暂停协调为 0.126–0.142 秒，整个切换为 4.295–4.865 秒，主要时间仍在安装和健康检查。不能把 0.13 秒说成完整推理停顿。joiner-exit、timeout、cancel 两轮最终均恢复健康四卡、版本 3、调度开启；survivor-fault 两轮最终 rank0/3 healthy、rank1/2 dead，失效候选 epoch2 已清理，版本为 3。

两个 repeat 的存活成员旧对象数均为 8→16→24，首末增加 16；allocated/reserved 首末差均为 0。资源释放问题没有解决，不能称零资源增长。运行环境仍为单机、DeepSeek-V2-Lite-Chat、设备8–11、关闭图及调度 overlap；runtime-env 记录 HCCL_SOCKET_IFNAME=lo，与前一轮 enp209s0f3 不同，且未附本轮 launch-command，不能据此作严格同环境性能对比。当前复现命令保留前轮已确认的网卡设置，重测前应核对实际启动环境。

## 一次运行六个场景

在已更新 `parallel-capacity-recovery` 分支的 NPU 仓库根目录、原 sglang-ft/CANN 环境执行。沿用 2026-12-07 实机的可见设备8–11，端口31000和这些设备必须可用；脚本发现端口已有服务会报错，不会停止其他服务。

```bash
cd /home/hww/projects/sglang &&
. /home/hww/env.sh &&
git switch parallel-capacity-recovery &&
git pull --ff-only https://github.com/whisky286/sglang.git parallel-capacity-recovery &&
PATH=/home/hww/miniconda3/envs/sglang-ft/bin:$PATH \
MODEL_PATH=/mnt/share/weights/DeepSeek-V2-Lite-Chat \
ASCEND_RT_VISIBLE_DEVICES=8,9,10,11 \
HCCL_SOCKET_IFNAME=enp209s0f3 GLOO_SOCKET_IFNAME=enp209s0f3 \
SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=512 \
FT_PORT=31000 FT_LOAD_RATE=0.05 FT_PROBE_TIMEOUT=30 \
FT_MAX_RUNNING_REQUESTS=8 FT_MAX_TOTAL_TOKENS=4096 \
FT_REQUEST_TIMEOUT=900 FT_PREPARE_TIMEOUT=20 FT_CLEANUP_TIMEOUT=630 \
bash test/manual/ep/run_npu_ft_bench.sh reliability \
  --case all --repeat-cycles 3 --rounds 1 \
  --output "artifacts/npu_ft/reliability-$(date +%Y%m%d-%H%M%S)"
```

| 场景 | 自动执行 | 必须取得的结果 |
|---|---|---|
| normal | 既有长流和正常负载运行时补回 rank 1 | 原 `parallel` 严格判据通过：准备期间输出、新请求完成、长流跨切换、四卡生成 |
| repeat | **只启动一次服务**，连续做三轮 4→3→4 | 每轮只有故障 rank 换 PID；容量恢复中的长流正常完成；记录每轮通信资源及显存 |
| joiner-exit | 候选组建好、新成员仍在准备时，杀掉本轮新 rank 1 | 原 recover 返回503；健康三卡继续输出并接新请求；候选清理完成后，同一服务再次补卡成功 |
| timeout | 将该次 recover 的准备期限设为20秒 | 返回408；不切换活动组；已有请求继续；清理后再次补卡成功 |
| cancel | 准备阶段调用绑定当前轮次的 `cancel_recover` | 取消请求返回200，原 recover 返回409；三卡继续服务；清理后再补卡成功 |
| survivor-fault | 准备期间再杀存活 rank 2 | 旧准备返回503并失效；按原有缩容流程进入健康两卡，rank 0/3 可继续接新请求，不能提交旧候选四卡版本 |

不同场景分别启动服务；只有 `repeat` 内的各轮共用同一服务。`--rounds` 仍表示独立重复整组验收，不等于同一服务重复。正常场景使用1536-token长流，其余场景默认512 token，输入仍固定256 token；512 token足以覆盖已知环境约30秒的准备过程，若长流提前结束会判为证据不足。

脚本只针对自己启动的服务树查找进程，发送信号前重新核对 PID 和启动时间。新成员必须不同于原故障进程，状态也必须仍为同一准备轮次。已经进入切换则停止注入，不能把这个结果算成准备失败验收通过。检查与信号之间仍有竞态；若最终结果显示已切换，测试会失败并保留现场，不宣布回滚成功。

`survivor-fault` 中第二次真实故障可能中断已有请求，这是当前分支的既有故障策略；该场景不承诺在途故障请求续推。它验收旧准备失效和两卡恢复服务，不额外验证两个 rank 同时补回。

## 第二次故障的修复与复验

两份完整日志都显示：第二次故障后，旧 recover 返回503；rank 0/3 在前向后的设备成员 mask 检查处同步超时，再回到暂停的控制循环。暂停循环仍会处理 `scale_down`；首轮杀 rank 1 后也出现同一类507046，但第一次缩容成功。因此，仅凭507046不能断定候选通信组已经破坏设备，也不能把600秒无响应归因于暂停状态本身。

代码中 DPC 原来按顺序同步发送：如果发往已经退出的 rank 2 时没有接收者，PUSH socket 会一直等待，后面的 rank 3 收不到消息，后续缩容也无法处理。本机真实 ZeroMQ 已复现这一缺陷。修复后两轮实机均收到第二次缩容并恢复两卡；当前版进一步移除了独立恢复同步和对应启动barrier，按下节重新验收。

先在 NPU 仓库根目录运行两次独立的 survivor-fault，再用上面的 all 命令回归整组。服务与负载参数保持一致：

```bash
cd /home/hww/projects/sglang &&
. /home/hww/env.sh &&
git switch parallel-capacity-recovery &&
git pull --ff-only https://github.com/whisky286/sglang.git parallel-capacity-recovery &&
PATH=/home/hww/miniconda3/envs/sglang-ft/bin:$PATH \
MODEL_PATH=/mnt/share/weights/DeepSeek-V2-Lite-Chat \
ASCEND_RT_VISIBLE_DEVICES=8,9,10,11 \
HCCL_SOCKET_IFNAME=enp209s0f3 GLOO_SOCKET_IFNAME=enp209s0f3 \
SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=512 \
FT_PORT=31000 FT_LOAD_RATE=0.05 FT_PROBE_TIMEOUT=30 \
FT_MAX_RUNNING_REQUESTS=8 FT_MAX_TOTAL_TOKENS=4096 \
FT_REQUEST_TIMEOUT=900 FT_PREPARE_TIMEOUT=20 FT_CLEANUP_TIMEOUT=630 \
bash test/manual/ep/run_npu_ft_bench.sh reliability \
  --case survivor-fault --repeat-cycles 3 --rounds 2 \
  --output "artifacts/npu_ft/reliability-survivor-fix-$(date +%Y%m%d-%H%M%S)"
```

两次都需要旧 recover=503、second-scale-down=200、rank 0/3 PID和启动时间不变、候选清理完成、两卡真实生成成功。只收到503不算通过。失败时查看 `FT command sent` 与各 rank 的 `FT command received`；已收到缩容后，再沿 `device recovery started/completed`、`mapping applied`、`health gate completed` 定位。保留完整 server.log，不能靠延长超时宣布通过。

## 2026-12-07 暂停成员范围修复的复验

05830c2672 在准备约 29.34 秒完成后，三个存活成员均收到暂停申请，但直到控制超时也没有 pause consensus。相同设备和环境下 e0035fc79e 的 normal 通过。暂停投票原来依赖任务量表和原 TP mask，会把预留槽位或已移除成员算进来；本次直接检查实际通信组返回的数据。新增日志打印 members、dp_size、attn_tp_size、attn_cp_size、tp_mask_rows，用于确认现场布局。报告提出的“16 槽位”没有运行时形状记录，不能当成已测量事实。

成员范围修复已完成完整两轮。需要单独复现 normal 时使用下面命令；沿用 8–11 卡及前轮已确认的网卡，不改超时，不自动重试 recover：

```bash
cd /home/hww/projects/sglang &&
. /home/hww/env.sh &&
git switch parallel-capacity-recovery &&
git pull --ff-only https://github.com/whisky286/sglang.git parallel-capacity-recovery &&
PATH=/home/hww/miniconda3/envs/sglang-ft/bin:$PATH \
MODEL_PATH=/mnt/share/weights/DeepSeek-V2-Lite-Chat \
ASCEND_RT_VISIBLE_DEVICES=8,9,10,11 \
HCCL_SOCKET_IFNAME=enp209s0f3 GLOO_SOCKET_IFNAME=enp209s0f3 \
SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=512 \
FT_PORT=31000 FT_LOAD_RATE=0.05 FT_PROBE_TIMEOUT=30 \
FT_MAX_RUNNING_REQUESTS=8 FT_MAX_TOTAL_TOKENS=4096 \
FT_REQUEST_TIMEOUT=900 FT_PREPARE_TIMEOUT=20 FT_CLEANUP_TIMEOUT=630 \
bash test/manual/ep/run_npu_ft_bench.sh reliability \
  --case normal --rounds 1 \
  --output "artifacts/npu_ft/reliability-membership-normal-$(date +%Y%m%d-%H%M%S)"
```

需要三个存活成员暂停共识、四成员暂停中的安装验证、路由发布和全员恢复；仅收到暂停申请或仅有 HTTP 200 不算通过。回传整个目录，包含完整 server.log、版本、环境、SSE、请求和 PID。修复前失败材料及 A/B 对照固定在 [handoff 报告](https://github.com/whisky286/sglang-handoff/blob/f34a8cabc438049c6e4c1bd3adae573e9886f434/validation/2026-12-07-inband-pause-consensus/REPORT.md)。

## 两阶段暂停的复验

运行两轮完整验收，覆盖多个独立启动及同服务三轮恢复，任一失败保留现场。脚本按本轮 epoch 检查：三个存活 rank 都有 `pause consensus reached`；四个 rank 的 `switch boundary started` 都为 scheduler_paused=True，均有 `switch validated ... scheduling paused` 和 `scheduling resumed`。还应核对 FT 命令日志的 pause ACK→switch ACK→路由→resume ACK 顺序；首次启动新增 barrier 和独立逐步恢复同步均未恢复。

```bash
cd /home/hww/projects/sglang &&
. /home/hww/env.sh &&
git switch parallel-capacity-recovery &&
git pull --ff-only https://github.com/whisky286/sglang.git parallel-capacity-recovery &&
PATH=/home/hww/miniconda3/envs/sglang-ft/bin:$PATH \
MODEL_PATH=/mnt/share/weights/DeepSeek-V2-Lite-Chat \
ASCEND_RT_VISIBLE_DEVICES=8,9,10,11 \
HCCL_SOCKET_IFNAME=enp209s0f3 GLOO_SOCKET_IFNAME=enp209s0f3 \
SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=512 \
FT_PORT=31000 FT_LOAD_RATE=0.05 FT_PROBE_TIMEOUT=30 \
FT_MAX_RUNNING_REQUESTS=8 FT_MAX_TOTAL_TOKENS=4096 \
FT_REQUEST_TIMEOUT=900 FT_PREPARE_TIMEOUT=20 FT_CLEANUP_TIMEOUT=630 \
bash test/manual/ep/run_npu_ft_bench.sh reliability \
  --case all --repeat-cycles 3 --rounds 2 \
  --output "artifacts/npu_ft/reliability-dp-pause-$(date +%Y%m%d-%H%M%S)"
```

预期 12/12 通过，并保留完整 server.log、PID、请求和 SSE 结果。normal 摘要的 switch_probes_sent / switch_admission_pass 只评价命中切换窗口的探针：HTTP 200 才通过，未采到为 null。switch_sec 包括暂停协调、安装/验证、路由及恢复；新增 pause_coord_sec、commit_sec、resume_sec 可拆开看。实际请求停顿仍需对照各 rank 暂停/恢复日志和 SSE 间隔，不以控制面单个阶段代替。

## 先单独检查同一服务多轮

```bash
cd /home/hww/projects/sglang &&
. /home/hww/env.sh &&
git switch parallel-capacity-recovery &&
git pull --ff-only https://github.com/whisky286/sglang.git parallel-capacity-recovery &&
PATH=/home/hww/miniconda3/envs/sglang-ft/bin:$PATH \
MODEL_PATH=/mnt/share/weights/DeepSeek-V2-Lite-Chat \
ASCEND_RT_VISIBLE_DEVICES=8,9,10,11 \
HCCL_SOCKET_IFNAME=enp209s0f3 GLOO_SOCKET_IFNAME=enp209s0f3 \
SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=512 \
FT_PORT=31000 FT_LOAD_RATE=0.05 FT_PROBE_TIMEOUT=30 \
FT_MAX_RUNNING_REQUESTS=8 FT_MAX_TOTAL_TOKENS=4096 FT_REQUEST_TIMEOUT=900 \
FT_PREPARE_TIMEOUT=20 FT_CLEANUP_TIMEOUT=630 \
bash test/manual/ep/run_npu_ft_bench.sh reliability \
  --case repeat --repeat-cycles 3 --rounds 1 \
  --output "artifacts/npu_ft/reliability-repeat-$(date +%Y%m%d-%H%M%S)"
```

每轮在四卡缩容前、三卡稳定后和恢复完成后分别保存 `four`、`three`、`recovered` 三组现场：`*-inspect.json`、`*-pids.json`、`*-resources.json`/`.jsonl`、完整 `*-npu-smi.txt`，以及 `*-resources/rank-*.status`、`stat` 和 `fds` 原始文件。父目录 `summary.json` 按 PID 和启动时间关联同身份进程，记录首轮到末轮的分配器显存、退休 HCCL、RSS、线程、文件描述符和 `npu-smi` 进程 HBM 增量。身份变化、文件不可读或输出无法解析时对应增量为 null，不补成 0；伪造表格行的 Shell 测试不等于已经验证所有真实 Ascend `npu-smi` 输出格式。

当前实现先在既有暂停边界完成新成员安装和健康检查，再销毁已解绑的旧 Gloo、解除旧 DeepEP Buffer 的最终 Python 所有权，之后才允许 recovery validated/ACK。每次恢复后，脚本强制检查所有成员 `resource_cleanup_error==null`、`retired_gloo_groups==0` 和 `retired_buffers==0`；清理失败会关闭本次切换，不发布成功。候选中止清理也逐个删除已销毁对象，部分失败后重试不会重复销毁已成功的对象。

旧 HCCL 默认保留，`retired_hccl_groups` 及其增长仍单独记录。只有单独设置 `SGLANG_NPU_FT_DESTROY_RETIRED_HCCL=1` 才启用试验性销毁；默认验收不设置它。即使功能检查通过，也不能据此宣称物理内存零增长或 NPU DeepEP 原生资源已立即释放。脚本不设置未经实测的 RSS/HBM 阈值，需结合三阶段原始文件、请求结束情况和逐轮增量判断。

如需单独试验旧 HCCL 销毁，先确认默认 repeat 已通过，再使用独立输出目录执行完整命令；该路径尚未经过 NPU 实机验证，失败时保留现场，不与默认结果混合：

```bash
cd /home/hww/projects/sglang &&
. /home/hww/env.sh &&
git switch parallel-capacity-recovery &&
git pull --ff-only https://github.com/whisky286/sglang.git parallel-capacity-recovery &&
PATH=/home/hww/miniconda3/envs/sglang-ft/bin:$PATH \
MODEL_PATH=/mnt/share/weights/DeepSeek-V2-Lite-Chat \
ASCEND_RT_VISIBLE_DEVICES=8,9,10,11 \
HCCL_SOCKET_IFNAME=enp209s0f3 GLOO_SOCKET_IFNAME=enp209s0f3 \
SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=512 \
SGLANG_NPU_FT_DESTROY_RETIRED_HCCL=1 \
FT_PORT=31000 FT_LOAD_RATE=0.05 FT_PROBE_TIMEOUT=30 \
FT_MAX_RUNNING_REQUESTS=8 FT_MAX_TOTAL_TOKENS=4096 \
FT_REQUEST_TIMEOUT=900 FT_PREPARE_TIMEOUT=20 FT_CLEANUP_TIMEOUT=630 \
bash test/manual/ep/run_npu_ft_bench.sh reliability \
  --case repeat --repeat-cycles 3 --rounds 1 \
  --output "artifacts/npu_ft/reliability-repeat-hccl-destroy-$(date +%Y%m%d-%H%M%S)"
```

## 取消与超时的区别

关闭 curl 或杀掉客户端进程，只能证明客户端停止等待，不能证明服务器停止准备。新增控制操作明确取消指定恢复轮次：

```bash
EPOCH=$(curl --noproxy '*' --connect-timeout 2 --max-time 5 -sS \
  http://127.0.0.1:31000/fault_tolerance/status | jq -er '.recovery | select(.phase=="prepare") | .epoch') &&
jq -nc --argjson epoch "$EPOCH" \
  '{instruction:"cancel_recover",params:{membership_epoch:$epoch,timeout:5}}' |
  curl --noproxy '*' --connect-timeout 2 --max-time 10 -sS \
    http://127.0.0.1:31000/fault_tolerance/apply \
    -H 'Content-Type: application/json' --data-binary @- | jq .
```

200 表示取消已请求；需等待原 recover 返回409，并确认候选资源清理完成。旧轮次或已进入切换阶段时会返回409，不会取消新轮次或回滚已开始的切换。

超时场景使用 API 准备期限，**不降低服务启动超时或故障检测超时**。已知环境准备约30秒，默认20秒可命中准备阶段；其他环境若20秒内已经准备完成，脚本会报错，不算超时用例通过，可用 `FT_PREPARE_TIMEOUT` 调整。

候选 C++ 建组调用无法由 Python 强制中断。若超时早于候选建组完成，清理可能等待服务配置的600秒通信超时；这段时间三卡应继续服务。`FT_CLEANUP_TIMEOUT=630` 用来观察清理完成，不能通过延长客户端超时把清理未完成写成通过。退出和取消场景会先等候选组构造结束，再注入，避免专门制造这类长等待。

## 只读状态与候选清理

基本状态接口新增尝试轮次、已提交成员版本、当前准备/切换阶段和接入状态。进一步检查所有存活 Scheduler：

```bash
curl --noproxy '*' --connect-timeout 2 --max-time 10 -sS \
  http://127.0.0.1:31000/fault_tolerance/apply \
  -H 'Content-Type: application/json' \
  -d '{"instruction":"inspect_recovery","params":{"timeout":5}}' | jq .
```

检查只读取主机状态和分配器统计，不同步设备、不等待候选构造、不安装通信组。候选状态包括 preparing、ready、cleanup_pending、cleaned、cleanup_failed、none。只读检查失败返回503，不停止服务。`cleaned`/`none`、候选组数量0且 Scheduler 没有暂停，才允许验收脚本发起下一次补卡；清理错误会停止验收并保存现场。

## 定位探针在哪一步超时

驱动默认设置 `FT_TRACE_REQUESTS=1`，仅对启用 NPU 恢复的 Scheduler 记录请求编号和主机时间，不记录提示词。每个请求的 `payload.json` 和 `result.json` 都有同一 rid，服务日志追加以下事件：

- queued：请求进入等待队列。
- scheduled：请求第一次被选中执行。
- first_output：模型结果处理后第一次有输出 token，不等同于客户端已经收到。
- aborted_waiting：请求尚未执行就被取消并移出队列。

每个用例的 `request-timings.json` 按 rid 汇总实际 rank、排队时间及执行到首个输出的时间。`cancelled_in_queue` 支持“排队超过客户端期限”的判断；`scheduled_without_output` 则需要继续检查模型执行。服务已经记录输出而客户端仍超时，才考虑传输或采集链路。

这些服务端时间全部来自同一个主机单调时钟，只相互作差。客户端 `/proc/uptime` 的首 token 时间独立记录，不混用两个时间源做减法。检查失败时也尽量生成该文件，完整 server.log 和原始 SSE 仍是最终证据。

日志会增加主机开销。正式串行/并行性能对比时，两边都使用 `FT_TRACE_REQUESTS=0`，相同模型、设备、输入、请求率和预算；本轮不把可靠性用例当作性能对比。

## 结果与失败现场

成功后脚本停止自己启动的服务，根目录生成 `summary.json`；失败会立即停止后续场景、保留服务和全部现场，不自动重发结果未知的 POST。退出脚本会结束自身客户端；它不等同于调用取消接口。

回传整个结果目录，至少包含控制台、提交与差异、manifest、各用例 summary、原始控制响应、PID快照、inspect文件、显存快照、原始SSE和server.log。尚未运行的用例不能标为通过。现有失败和成功证据仍保留在旧目录中。
