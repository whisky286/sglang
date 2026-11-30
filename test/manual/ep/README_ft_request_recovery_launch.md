# 在途请求续推：完整启动命令

代码分支：`npu-0908-request-continuity`，基于 `npu-ft-0908`。
代码、模型和依赖通过已有内部方式提前同步；下面的启动命令不下载文件、不访问 GitHub。
内部 NPU 已回传 `1046dba983` 同一轮五个场景全部通过，覆盖非流式、流式、首 token 前故障、暂停取消和连续 4→3→2。GPU 尚未验收。详见[验收证据与运行命令](README_ft_request_recovery.md)。

在已配置好的 SGLang 环境、Linux 服务器的**仓库根目录**执行，需要四张空闲卡。保留已有 CANN、自定义算子和通信环境。两套启动命令按设备选择一套，前台运行。

先检查 31000 端口，确认没有已有服务监听后再启动：

```bash
ss -ltnp 'sport = :31000'
```

## NPU：MC2

沿用 DeepSeek-V2-Lite-Chat、TP=DP=EP=4、ops/dynamic 和 128 个冗余专家；启用请求续推，关闭图、调度重叠和前缀缓存。

```bash
MODEL_PATH="${MODEL_PATH:-/mnt/share/weights/DeepSeek-V2-Lite-Chat}"

PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}" \
DEEP_USE_MODE=ops \
SGLANG_USE_MESSAGE_QUEUE_BROADCASTER=0 \
SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS=0 \
SGLANG_FORCE_STREAM_INTERVAL=1 \
python -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --device npu --attention-backend ascend --dtype bfloat16 \
  --tp-size 4 --dp-size 4 --ep-size 4 --attn-cp-size 1 \
  --enable-dp-attention --enable-dp-lm-head --enable-dp-attention-local-control-broadcast \
  --moe-dense-tp-size 1 --moe-dp-size 1 \
  --moe-a2a-backend deepep --deepep-mode low_latency \
  --enable-eplb --eplb-algorithm elasticity_aware \
  --ep-dispatch-algorithm dynamic --ep-num-redundant-experts 128 \
  --elastic-ep-backend mc2 \
  --enable-fault-tolerance --enable-ft-request-recovery \
  --fault-tolerance-on-error-strategy pause \
  --fault-tolerance-timeout 600 --fault-tolerance-pause-timeout 1800 \
  --ft-request-timeout 1800 --ft-request-recovery-timeout 600 \
  --disable-cuda-graph --disable-overlap-schedule --disable-radix-cache \
  --incremental-streaming-output --load-balance-method round_robin \
  --mem-fraction-static 0.5 --max-running-requests 8 --max-total-tokens 4096 \
  --context-length 2048 --watchdog-timeout 300 \
  --nnodes 1 --node-rank 0 --trust-remote-code \
  --host 127.0.0.1 --port 31000
```

## GPU：Mooncake

需要已安装并可用的 Mooncake EP 后端。模型路径沿用 `MODEL_PATH`，未设置时与 NPU 命令相同。已有 `MOONCAKE_IB_DEVICE` 时传入对应网卡；未设置时由后端探测。此命令块使用 Bash。

```bash
MODEL_PATH="${MODEL_PATH:-/mnt/share/weights/DeepSeek-V2-Lite-Chat}"
MOONCAKE_ARGS=()
if [ -n "${MOONCAKE_IB_DEVICE:-}" ]; then
  MOONCAKE_ARGS=(--mooncake-ib-device "$MOONCAKE_IB_DEVICE")
fi

PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}" \
DEEP_USE_MODE=ops \
SGLANG_USE_MESSAGE_QUEUE_BROADCASTER=0 \
SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS=0 \
SGLANG_FORCE_STREAM_INTERVAL=1 \
python -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --device cuda --dtype bfloat16 \
  --tp-size 4 --dp-size 4 --ep-size 4 --attn-cp-size 1 \
  --enable-dp-attention --enable-dp-lm-head \
  --moe-dense-tp-size 1 --moe-dp-size 1 \
  --moe-a2a-backend mooncake --deepep-mode low_latency \
  --enable-eplb --eplb-algorithm elasticity_aware \
  --ep-dispatch-algorithm dynamic --ep-num-redundant-experts 128 \
  --elastic-ep-backend mooncake --disable-custom-all-reduce \
  --enable-fault-tolerance --enable-ft-request-recovery \
  --fault-tolerance-on-error-strategy pause \
  --fault-tolerance-timeout 600 --fault-tolerance-pause-timeout 1800 \
  --ft-request-timeout 1800 --ft-request-recovery-timeout 600 \
  --disable-cuda-graph --disable-overlap-schedule --disable-radix-cache \
  --incremental-streaming-output --load-balance-method round_robin \
  --mem-fraction-static 0.5 --max-running-requests 8 --max-total-tokens 4096 \
  --context-length 2048 --watchdog-timeout 300 \
  --nnodes 1 --node-rank 0 --trust-remote-code \
  --host 127.0.0.1 --port 31000 \
  "${MOONCAKE_ARGS[@]}"
```

## 启动后检查

终端 1 保留服务。出现 `ready to roll` 后，在终端 2 执行以下命令，检查四卡状态和普通生成：

```bash
curl --noproxy '*' --connect-timeout 2 --max-time 10 -fsS \
  http://127.0.0.1:31000/fault_tolerance/status | jq .

curl --noproxy '*' --connect-timeout 5 --max-time 600 -fsS \
  http://127.0.0.1:31000/generate \
  -H 'Content-Type: application/json' \
  -d '{"text":"The capital of France is","sampling_params":{"temperature":0,"max_new_tokens":16}}' \
  | jq .
```

完整故障验收请先在终端 1 用 Ctrl+C 结束本页前台服务，等 31000 端口释放，再运行[一键验收命令](README_ft_request_recovery.md#一键运行)。自动脚本会启动自己的服务、注入故障并保存日志。
