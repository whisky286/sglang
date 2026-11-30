# 故障缩容后的在途请求续推

基于 `npu-ft-0908`（`46147ef9bc`），开发分支 `npu-0908-request-continuity`。
前端保存请求和输出进度，故障后保留原连接，手动缩容提交后迁移到健康 rank，重建 KV 缓存并继续输出。覆盖存活 Scheduler 和被杀 rank 上的请求。

已补入旧恢复分支的两处通用修复：控制消息发到各 DP 组（`aa435b4ee0`），NPU 故障同步元数据留在 CPU 并保留完整异常堆栈（`9c7c52cb8b`）。容量恢复和旧请求日志实现未合入。

2026-11-30 内部 NPU 第三轮回传（`1046dba983`）：同一次 `--case all` 的 nonstream、stream、before-first、cancel、repeat **5/5 全部通过**。证据见[最终交接报告](https://github.com/whisky286/sglang-handoff/blob/ef61e8da6aca063c3abf47a5562991ca3277ebd4/validation/2026-11-30/REPORT.md)和[总结果](https://github.com/whisky286/sglang-handoff/blob/ef61e8da6aca063c3abf47a5562991ca3277ebd4/validation/2026-11-30/logs/round3/result.json)。这是内部 Agent 在 sg144 的实机结果；GPU 尚未验收。

取消场景中 abort 返回 200，缩容提交 epoch=1，其余 3 个原请求完成；连续缩容场景完成 4→3→2、epoch=1→2、累计 8 次重放。两个场景最终的 active_requests、reserved_tokens、paused_requests 均为 0。该轮支持暂停期避免广播旧执行编号的修复有效，长期与不同设备配置的稳定性仍需各自验证。

## 一键运行

在对应 SGLang 环境中、Linux 服务器的仓库根目录执行。需要四张空闲卡、已安装对应后端、已有模型目录，以及 Bash、curl、jq、flock、ss。使用已有 CANN/自定义算子环境；脚本不会安装软件或下载权重。

内部环境先通过已有方式拷贝本分支代码，以下命令不访问外网。如果只想手动启动服务，直接复制[完整 NPU/GPU 启动命令](README_ft_request_recovery_launch.md)；本节脚本会自行启动服务并注入故障。

NPU：MC2，沿用已确认的 DeepSeek-V2-Lite-Chat 路径和 31000 端口。

```bash
MODEL_PATH="${MODEL_PATH:-/mnt/share/weights/DeepSeek-V2-Lite-Chat}" \
bash test/manual/ep/run_ft_request_recovery.sh --device npu --case all --port 31000
```

GPU：需要已安装并可用的 Mooncake EP 后端；`MODEL_PATH` 沿用现有值，未设置时使用同一个默认路径。网卡通过已有 `MOONCAKE_IB_DEVICE` 指定，未设置时由后端自动探测。

```bash
MODEL_PATH="${MODEL_PATH:-/mnt/share/weights/DeepSeek-V2-Lite-Chat}" \
bash test/manual/ep/run_ft_request_recovery.sh --device cuda --case all --port 31000
```

端口已占用时脚本会停止。每次自动创建独立结果目录，不覆盖旧实验。

## 内部取消场景复现

内部 `sg144` 沿用已有 CANN 环境，明确使用 `sglang-ft` Python 3.11 环境与 NPU 12–15。先通过已有同步方式更新本分支；在 31000 端口已释放、四张卡空闲后执行：

```bash
cd /home/hww/projects/sglang &&
PATH="/home/hww/miniconda3/envs/sglang-ft/bin:$PATH" \
ASCEND_RT_VISIBLE_DEVICES=12,13,14,15 \
MODEL_PATH=/mnt/share/weights/DeepSeek-V2-Lite-Chat \
bash test/manual/ep/run_ft_request_recovery.sh --device npu --case cancel --port 31000
```

第三轮已验证：取消接口 200，被取消请求不重放，其余三个原 HTTP 请求完成，恢复记录和预留 token 归零，`result.json` 为 `success=true`。后续复现也以此为通过条件；若超时，日志应包含 `FT command ... ACK timeout` 的 `targets/acked/failed/missing`，回传完整结果目录。

## 脚本做什么

每个场景独立启动四卡服务，运行四个普通请求，核对本轮 Scheduler 的 PID、创建时间和父子关系，再杀对应进程并缩容。

| 场景 | 通过条件 |
|---|---|
| nonstream | 证明确有请求在被杀 rank 上，原来的四个 HTTP 请求得到最终结果 |
| stream | 原 curl 在缩容后继续；token 和文字前缀保留、长度正确、只有一次终态 |
| before-first | 前端已登记四个请求且都没有输出时注入故障，原连接仍能完成 |
| cancel | 故障暂停期间取消坏 rank 上的请求，其余请求继续，取消请求不复活 |
| repeat | 同一服务连续 4→3→2，两轮续推均完成，幸存 Scheduler 不重启 |

每轮同时检查：暂停时新请求返回 503；恢复次数符合预期；结束后请求记录和预留 token 归零。为便于稳定注入，测试服务会刻意减慢生成速度，这些用例不用于性能比较。

## 结果与失败现场

结果保存在 `artifacts/ft_request_recovery/run-日期时间-PID/`。总报告为 `result.json`，每个场景另有服务日志、完整启动命令、代码版本与差异、环境、原始客户端输出、状态、缩容响应和进程身份记录。

- 总报告 `success=true` 且脚本退出码为 0，才表示本次所选场景通过。
- 成功后脚本关闭自己启动的服务；失败时返回非零，终端打印目录与本轮主进程 PID，脚本不主动关闭失败服务。恢复事务失败时服务自身可能 fail-stop 退出，以本轮进程与端口检查为准。
- 缩容操作只发送一次；超时不会自动重试。端口被占用或进程身份不符时，不向已有服务注入故障。

将整个结果目录带回分析。失败时至少提供总报告、失败场景的 `server.log`、`final-status.json` 或最新 `status.json`、客户端输出及缩容响应。

## 当前范围

开关 `--enable-ft-request-recovery` 默认关闭。首版要求单机、纯文本、单候选、贪心采样（temperature=0）、默认惩罚参数、EOS/长度停止，并关闭执行图、调度重叠和前缀缓存。复杂 stop、logprobs、多模态、LoRA、session、PD 和显式固定 `routed_dp_rank` 不支持透明恢复。

默认最多保存 128 个请求、预留 262144 个输入与输出 token；每个请求最多额外执行 2 次，累计恢复等待 600 秒，总生命周期 1800 秒。取消、超时或模型/权重版本变化时明确结束请求。
