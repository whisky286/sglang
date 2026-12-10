# 并行容量恢复：一键可靠性验收

**最新回传：6f46754d31（业务代码同 2c9c328d0e）显式启用旧 HCCL 销毁，单次完整六场景两轮 12/12 通过。**本机于 2026-12-10 核对原始证据：两组同服务三轮恢复中，存活 Scheduler 身份不变，整卡 HBM 从首轮恢复后到第三轮仅增加 137–139 MiB，线程和 FD 首末不增长。正常场景准备期间各完成 27 个新请求，长请求正常跨切换；最终切换约 4.6–5.2 秒。当前配置下的验收和回收检查已通过，默认仍保留旧 HCCL；长期稳定性及首次恢复约 5 GiB 的整卡增加尚未查明。

**历史功能基线：12740d8aae 已由用户回传 NPU 全场景两轮 12/12 PASS，包含正常恢复、同服务三轮恢复和四类准备失败处理。**本机于 2026-12-08 核对固定 handoff 的 17 份材料及全部 12 个场景摘要；结果和证据范围见“12740d8aae 实机复验”一节。

历史记录：这套脚本把“同一服务连续恢复”和“准备中途失败”分开验收。`e0035fc79e` 已由用户回传 NPU 验证：survivor-fault两轮通过，随后完整六场景6/6通过。正常场景准备30.542秒、切换4.822秒，准备内27条新请求完成、输出521 token，1536-token长流正常跨切换。完整证据见[固定交接报告](https://github.com/whisky286/sglang-handoff/blob/75ae755f6edbdf5aa0f21076d98caa6951ab4cf4/validation/2026-12-03-reliability-fix/REPORT.md)。

2026-12-03 的旧版实机记录确认第二次缩容返回200，耗时0.30/0.29秒；rank0/3收到指令、完成设备恢复/映射/健康检查、清理候选资源并恢复两卡生成。旧版 `a3313f28aa` 的5/6及两次失败记录仍保留，旧现场没有DPC堆栈；这次通过支持控制发送/清理修复有效，不把所有507046归为同一根因。

当前版本采用两阶段暂停：`recover_pause` 让早收到的存活成员保留真实批次、以空批次继续通信，原有 MLP 交换确认全员同轮次后才一致暂停；manager 收齐暂停 ACK 后发 `recover_switch`，全员验证后发布路由并发 `recover_resume`。恢复命令中的新组屏障防止单个成员提前执行。正常步骤不增加独立 collective，也不增加首次启动 barrier；准备与切换期间新请求仍可接入，最终暂停期间排队。**05830c2672 的暂停共识失败保留为历史回归；当前成员范围修复 12740d8aae 已完成这套六场景两轮验收。**

运行入口仍是 `run_npu_ft_bench.sh`，新增 `reliability` 模式，不依赖 Python 验收脚本。服务启动入口保留 `python -m sglang.launch_server`。

## 2026-12-10 核对：销毁路径完整 12/12 通过

固定 [handoff 6cd31043](https://github.com/whisky286/sglang-handoff/blob/6cd31043ab215409951928f5c2d639e63af8996f/validation/2026-12-09-hccl-destroy-all/REPORT.md) 记录 NPU 运行时间为 2026-12-09 18:50:15–19:35:26（北京时间），命令为 `reliability --case all --repeat-cycles 3 --rounds 2`，显式设置 `SGLANG_NPU_FT_DESTROY_RETIRED_HCCL=1`。被测 HEAD 为 6f46754d310498b69268f4b087bb147a5041773c，tracked 差异为空；该提交只改说明，业务代码仍为 2c9c328d0e。

本机核对 50 份文件的大小和 Git blob SHA，拼接证据包并校验 SHA256 为 `2a4c786240e99e0fa12fcc30ebd78001c1ebc4d83e8f60a6abfcf811c7481dc8`，直接读取包内 5186 份文件。根汇总及各用例摘要与包内原件一致，根汇总 `success=true, passed=12, expected=12`，12 个场景名称互不重复。这是一次完整运行通过，没有把补跑拼成 12/12。本机没有执行 NPU 或模型。

| 场景（各两轮） | 已核对的结果 |
|---|---|
| normal | 准备期间输出、切换时接入、1536-token 长请求跨切换检查均通过 |
| repeat | 每组同一服务连续三次恢复，epoch 2/4/6 最终均四卡 healthy；只有 rank1 换进程 |
| joiner-exit / timeout / cancel | 旧准备分别返回 503/408/409，epoch2 候选清理后，同服务再次补卡到四卡 healthy、epoch3 |
| survivor-fault | 旧准备返回 503，第二次缩容返回 200；最终 rank0/3 healthy、rank1/2 dead、epoch3，候选清理完成且调度开启 |

94 份摘要内的 Scheduler 快照均无退休 HCCL/Gloo/Buffer，清理错误为 null。repeat 两组的存活成员累计销毁 HCCL 为 4/8/12，保留数始终为 0。12 份完整服务日志均未命中 `HcclCommDestroy`、退休资源清理失败、候选清理失败或字典遍历异常；故障注入产生的 507046/Traceback 仍存在，不能称整份日志无错误。

| 计时和请求 | normal 第一轮 | normal 第二轮 |
|---|---:|---:|
| 准备 | 30.793 秒 | 30.689 秒 |
| 整个切换 | 4.595 秒 | 5.013 秒 |
| 其中暂停协调 | 0.138 秒 | 0.135 秒 |
| 恢复总时间 | 35.388 秒 | 35.702 秒 |
| 准备期间完成的新请求 / 输出 token | 27 / 523 | 27 / 527 |
| 准备窗口输出吞吐 | 16.981 token/秒 | 17.172 token/秒 |
| 准备期间短探针 P95 延迟 | 0.27 秒 | 0.27 秒 |
| 从原始 token 时间线重算的最大输出间隔 | 4.60 秒 | 5.01 秒 |

上述 27 个完成的新请求均为短探针；主负载每轮只有 2 个样本。这些数值证明准备期间还能接单和输出，不能作为高负载吞吐或延迟保证。

两条 normal 长流均正常完成 1536 token；repeat 六条长流均正常完成 512 token。原始结果均为 HTTP 200、length 结束、无生成错误，curl/collector 退出码为 0。六次 repeat 的准备为 29.634–31.571 秒、整个切换为 4.728–5.171 秒；原始长流最大输出间隔为 4.74–5.17 秒。0.125–0.138 秒只是这八次恢复的暂停协调时间，不能当作完整推理停顿。另六条跨 joiner-exit/timeout/cancel 准备失败的长流也正常完成；survivor-fault 中真实故障影响的请求不承诺续推。

| 整卡 HBM，MiB | 第一组卡0/2/3 | 第二组卡0/2/3 |
|---|---|---|
| 第一次恢复后 | 34202 / 34123 / 33849 | 34202 / 34122 / 33850 |
| 第二次恢复后 | 34335 / 34255 / 33983 | 34336 / 34256 / 33983 |
| 第三次恢复后 | 34340 / 34260 / 33987 | 34340 / 34261 / 33987 |
| 首末增加 | 138 / 137 / 138 | 138 / 139 / 137 |

两组存活 PID/启动时间跨三次恢复不变，线程和 FD 首末增长均为 0。此前每次新增恢复约 6 GiB 的整卡增长没有复现；这里比较的是“第一次恢复后到第三次恢复后”，不包含首次恢复约 5 GiB 的增加。进程列的负增量不能当作物理释放量。仍未验证更多轮次、持续压力、KV 数值或零重算、图、调度 overlap、多机和 PD；本轮不修改默认开关。相同完整套件已执行，无需因旧交接文字再次重复运行。

## 2026-12-09 来源报告：旧HCCL销毁消除了本轮持续增长

内部验证方提交[固定handoff 16df6ace](https://github.com/whisky286/sglang-handoff/blob/16df6ace08d36f4a9824b42c574f4b60adb71516/validation/2026-12-09-hccl-retain-destroy-compare/REPORT.md)，被测HEAD为0405deed9339148faa7f3a22aa72f8f725c60f37，tracked差异为空，业务代码同2c9c328d0e。本机下载并解开七份证据分卷，核对归档SHA256为`9616b66dc4a273f32155a4c25d3fb134e85b64643b04bef1bc658009a83cde9e`，归档内两份repeat摘要与顶层文件逐字节一致；本机没有直接执行NPU或模型。

两组使用相同设备0–3、lo、1000MiB HCCL缓冲、模型和负载，独立启动服务并各跑三轮repeat，均1/1 PASS。原始npu-smi的进程显存如下，单位为MiB；rank2与rank3数值相同：

| 恢复完成后 | 保留rank0 | 保留rank2/3 | 销毁rank0 | 销毁rank2/3 |
|---|---:|---:|---:|---:|
| cycle1，epoch2 | 31053 | 33033 | 29047 | 29025 |
| cycle2，epoch4 | 31105 | 39212 | 23054 | 23032 |
| cycle3，epoch6 | 31156 | 45388 | 16932 | 16911 |
| 首轮到末轮增量 | +103 | +12355 | -12115 | -12114 |

因此，在“首轮恢复后到第三轮恢复后”的相同口径下，保留组rank2/3跨两次新增恢复平均约6.033GiB/次，销毁组不再持续增长。若从首轮恢复前four阶段比较，销毁组rank2/3是26056→16911MiB，减少9145MiB；这是另一时间窗口，不能与上面的12114MiB混写。rank1每轮换PID，不参与同进程增量。

销毁组每轮退休/保留HCCL均为0，累计销毁4/8/12，清理错误为null，完整日志未出现`HcclCommDestroy`；保留组退休HCCL为4/8/12。保留组存活rank线程首末各+24，销毁组为0；两组FD均不增长。故障注入仍有预期的507046和Traceback，不能写成整份日志无错误。

六条跨恢复长请求均HTTP 200、normal、512 token、curl和collector退出码0；原始PID记录确认每轮仅rank1更换进程，三个存活Scheduler跨三轮身份不变。整个切换保留组4.360–4.677秒、销毁组4.478–5.006秒；本轮不是严格性能对照。

进一步核对同份npu-smi的整卡`HBM-Usage(MB)`列，得到下表，单位沿用采样换算为MiB。它与上面的`Process memory`列统计口径不同：

| 恢复后整卡HBM | 保留卡0 | 保留卡2 | 保留卡3 | 销毁卡0 | 销毁卡2 | 销毁卡3 |
|---|---:|---:|---:|---:|---:|---:|
| cycle1 | 36215 | 36138 | 35865 | 34201 | 34123 | 33850 |
| cycle2 | 42404 | 42328 | 42054 | 34331 | 34255 | 33982 |
| cycle3 | 48591 | 48514 | 48240 | 34339 | 34259 | 33986 |
| 首末增加 | 12376 | 12376 | 12375 | 138 | 136 | 136 |

销毁组实际整卡约33GiB，并未降到进程列显示的约17GB，也没有低于初始约28GiB的整卡基线。末轮新rank1整卡33207MiB，与存活卡的差距约0.8–1.1GiB；不能把进程列的17GB/30GB差异说成整卡同量级的不均衡。具体统计如何归属尚未确认，但当前原始数据支持“后续两轮不再每次增加约6GiB”，不支持“物理占用每轮减少约6GiB”。首次恢复仍有约5GiB整卡跳升，精确分配构成未核对。

该轮每组仅一次三轮观测，不能外推长期稳定性，也不直接更改默认开关。当时尚无销毁路径完整六场景的结果；后续单次完整 12/12 结果已补齐，见上节。

## 2026-12-09 来源报告：锁修复通过，HCCL显存增长仍需处理（历史）

用户回传[handoff a31f570b](https://github.com/whisky286/sglang-handoff/blob/a31f570ba8084a02c61ae3a925b5f0df5ac72970/validation/2026-12-09-resource-cleanup-lock-fix/REPORT.md)，被测提交为2c9c328d0ea297a99c4835da88b297373c652e18。本机核对16份原件的大小和Git blob SHA，并解压专项首轮的完整服务日志；本轮没有直接执行NPU或重新运行模型。

survivor-fault专项两轮通过，最终rank0/3 healthy、rank1/2 dead、epoch3。附带首轮日志可核对epoch3的两员设备恢复完成、候选epoch2清理完成、scale_down ACK收齐，字典遍历异常计数为0。该原始日志的锁等待最大26微秒；附带汇总最大46微秒，其他运行未附全量锁等待日志。当前场景没有观察到秒级锁等待，尚不能外推到C++建组正在长时间等待时的恢复成本。

六类场景各两轮的覆盖包含补跑：完整套件第一轮6/6；第二轮前四类通过，cancel在服务初始化时遇到41023端口EADDRINUSE，后续survivor-fault未运行。随后cancel和survivor-fault各补跑一次通过。不能把这些结果写成单次all命令成功产出12/12的root summary，也尚未查明端口被哪个进程占用。

| 两个normal摘要 | 第一轮 | 第二轮 |
|---|---:|---:|
| 准备时间 | 29.791秒 | 29.736秒 |
| 整个切换 | 4.422秒 | 4.955秒 |
| 暂停协调 | 0.137秒 | 0.136秒 |
| 准备内完成新请求 | 26 | 26 |
| 准备内输出token | 499 | 491 |

两个normal的overlap_pass、switch_admission_pass、long_spans_switch均为true；控制计时的分项求和已重新核对。完整SSE和各成员暂停时刻未附，不能独立重算真实无输出间隔或确认KV数值。报告另附217 passed的单行摘要，未附完整单测输出；这是运行方结果，不替代本机此前193+11项检查。

两组同服务三轮repeat均报告通过。首轮到第三轮跨两次新增恢复，持续存活进程的FD增量为0、线程各增加24、退休HCCL各增加8；allocated/reserved不变。rank0进程显存增加103/104MiB，rank2/3在两组中均各增加12355MiB，即约12.1GiB（十进制约12.9GB），平均每次新增恢复约6.03GiB。附带epoch6清理日志为累计销毁12个Gloo、解除3个Buffer引用、保留12个HCCL组。

这些值支持继续处理HCCL资源；但不同rank增量不同，且该轮未附repeat三阶段npu-smi和proc原件，当时不能独立确认增长全部来自旧HCCL。该轮记录的下一步是单独比较保留/销毁旧HCCL；后续对照及原始采样见上节。默认策略当时未改变；Gloo/Buffer退休计数为0也不证明所有原生资源都已释放。

## 2026-12-08 资源回收回归与修复（历史）

[handoff 54f514cb](https://github.com/whisky286/sglang-handoff/blob/54f514cb72c4e13aaba2a3c161c16e603de3345d/validation/2026-12-08-resource-cleanup-survivor-fault/REPORT.md)回传：3a701cd52 的 normal、repeat、joiner-exit、timeout、cancel 通过，survivor-fault 的第二次缩容失败。旧版 ae3a577c3 同机两轮通过。两份原始日志均显示，epoch 2 的后台候选清理在 epoch 3 的设备恢复期间完成；torch_npu.stop_device 遍历全局通信组登记表时，后台 destroy_process_group 删除表项，触发 dictionary changed size during iteration。

缩容后清理旧 MLP 组本身在 stop/restart 之后顺序执行，单独把这一步后移不能解决后台候选清理的并发。本次用同一把进程内锁保护候选建组、销毁组、替换默认组和 stop/restart/reinit/synchronize。等待候选构造结果放在锁外；候选拿到锁后先检查取消标志，避免继续注册已失效轮次。正常推理不获取这把锁、不新增 collective。已经进入 C++ 的建组不能强行取消，故障恢复可能等待该次调用返回或建组超时；新增 acquired group lifecycle lock 日志记录等待秒数。后续已回传当前场景的微秒级等待，正在等待C++构造时的最差成本仍未验证。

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

以上是当时的复验命令和判据；后续回传已覆盖六类两轮（含补跑），并报告repeat的退休Gloo/Buffer为0、显存采样可读，结果和限制见上节。HCCL仍按默认保留，不要求退休HCCL归零；不能把功能覆盖完成称为物理内存零增长。继续回传时保留各阶段资源原件、server.log、SSE、PID和启动命令，以便独立核对真实暂停和资源斜率。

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

### 内部执行 Agent：销毁路径完整故障回归

这份交接已执行：固定 [handoff 6cd31043](https://github.com/whisky286/sglang-handoff/blob/6cd31043ab215409951928f5c2d639e63af8996f/validation/2026-12-09-hccl-destroy-all/REPORT.md) 的单次完整套件 12/12 通过，详细复核见本文首节。以下保留为复现命令，不是尚待执行的任务。运行时保持业务代码不变，显式设置 `SGLANG_NPU_FT_DESTROY_RETIRED_HCCL=1`，不在验收过程中修改服务默认值。

开始前确认31000端口和设备0–3可供本轮使用；不要停止其他服务，不复用旧实验PID。执行Agent在NPU机器上整段运行以下命令，不改用Python验收脚本。脚本若失败就停止并保留现场，不自动补跑，不重复发送结果未知的恢复请求。

```bash
(
  set -eo pipefail
  cd /home/hww/projects/sglang
  . /home/hww/env.sh
  git switch parallel-capacity-recovery
  git pull --ff-only https://github.com/whisky286/sglang.git parallel-capacity-recovery
  HCCL_DESTROY_DIR="artifacts/npu_ft/hccl-destroy-all-$(date +%Y%m%d-%H%M%S)-$$"
  mkdir -p "$HCCL_DESTROY_DIR"
  # 外层保存控制台和版本；验收入口自行创建尚不存在的run子目录。
  HCCL_DESTROY_RUN_DIR="$HCCL_DESTROY_DIR/run"
  exec > >(tee "$HCCL_DESTROY_DIR/console.log") 2>&1
  printf 'HCCL_DESTROY_DIR=%s\n' "$HCCL_DESTROY_DIR"
  date --iso-8601=seconds | tee "$HCCL_DESTROY_DIR/start-time.txt"
  git rev-parse HEAD > "$HCCL_DESTROY_DIR/code-head.txt"
  git status --short > "$HCCL_DESTROY_DIR/code-status.txt"
  git diff --binary > "$HCCL_DESTROY_DIR/code.diff"
  PATH=/home/hww/miniconda3/envs/sglang-ft/bin:$PATH \
  MODEL_PATH=/mnt/share/weights/DeepSeek-V2-Lite-Chat \
  ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 \
  HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo HCCL_BUFFSIZE=1000 \
  HCCL_OP_EXPANSION_MODE=AIV HCCL_EXEC_TIMEOUT=2 HCCL_EVENT_TIMEOUT=3 \
  SGLANG_HOST_IP=127.0.0.1 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=512 \
  SGLANG_NPU_FT_DESTROY_RETIRED_HCCL=1 \
  FT_PORT=31000 FT_LOAD_RATE=0.05 FT_PROBE_TIMEOUT=30 \
  FT_MAX_RUNNING_REQUESTS=8 FT_MAX_TOTAL_TOKENS=4096 \
  FT_REQUEST_TIMEOUT=900 FT_PREPARE_TIMEOUT=20 FT_CLEANUP_TIMEOUT=630 \
  bash test/manual/ep/run_npu_ft_bench.sh reliability \
    --case all --repeat-cycles 3 --rounds 2 \
    --output "$HCCL_DESTROY_RUN_DIR"
  jq '{run:input_filename,resource_growth:.resource_growth}' \
    "$HCCL_DESTROY_RUN_DIR"/reliability-*-repeat/summary.json |
    tee "$HCCL_DESTROY_DIR/resource-growth.jsonl"
  jq -s -e '
    ([.. | objects | select(has("schedulers")) | .schedulers[]] | length > 0)
    and all(.. | objects | select(has("schedulers")) | .schedulers[];
      .retired_hccl_groups == 0 and .resource_cleanup_error == null)
  ' "$HCCL_DESTROY_RUN_DIR"/reliability-*/summary.json |
    tee "$HCCL_DESTROY_DIR/hccl-destroy-check.txt"
  if grep -R -nE 'HcclCommDestroy|NPU FT retired resource cleanup failed' \
    --include='server.log' "$HCCL_DESTROY_DIR"; then
    printf 'HCCL destroy error found; inspect the original logs.\n'
    exit 1
  fi
  date --iso-8601=seconds | tee "$HCCL_DESTROY_DIR/end-time.txt"
)
```

外层目录保存控制台、版本和最终检查输出，实际验收结果在`run/`子目录；验收入口要求`--output`目录事先不存在，不能先创建`run/`。预期`run/summary.json`为六类两轮12/12 PASS；normal准备期间输出、接入和1536-token长流检查通过，repeat每轮四卡恢复健康且仅rank1换PID，joiner-exit/timeout/cancel旧准备失效后同服务可再次补卡，survivor-fault最终rank0/3健康两卡。所有出现的资源快照均需退休HCCL为0且无清理错误；两组repeat还需列出rank0/2/3逐阶段HBM、同PID首末增量、线程/RSS/FD，并核对原始npu-smi。功能success和计数归零仍不能单独证明原生显存完全释放。

执行完成后，将结果提交到[sglang-handoff](https://github.com/whisky286/sglang-handoff)的`validation/<实际日期>-hccl-destroy-all/`。`REPORT.md`必须写明实际HEAD和差异、完整命令、开始/结束时间、退出状态、12个场景的实际终态、repeat显存与资源增量、HCCL销毁计数和错误、请求终态、切换/输出间隔，以及最终显存不均衡是否仍存在。附上整个`hccl-destroy-all-*`目录或完整证据分卷，包括控制台、原始`/proc`、npu-smi、inspect、PID、server.log、SSE、summary和版本环境；失败或未完成项如实标注，不把补跑写成一次完整通过。完整回归通过后再由本机分析是否改默认值；本机不直接根据单次repeat改默认。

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
