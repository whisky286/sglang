#!/usr/bin/env bash
# 由 run_npu_ft_bench.sh 加载，沿用其服务生命周期、PID 身份和结果采集。

rl_control() {
  local instruction=$1 label=$2 ranks=$3 timeout=$4 epoch=${5:-null} code rc=0
  jq -nc --arg instruction "$instruction" --argjson ranks "$ranks" --argjson timeout "$timeout" --argjson epoch "$epoch" \
    '{instruction:$instruction,params:{ranks:$ranks,timeout:$timeout}} |
     if $epoch!=null then .params.membership_epoch=$epoch else . end' > "$CASE_DIR/$label-request.json"
  ft_event "${label}_started"
  code=$(curl --noproxy '*' --connect-timeout 2 --max-time "$((timeout + 20))" -sS \
    "$BASE_URL/fault_tolerance/apply" -H 'Content-Type: application/json' \
    --data-binary "@$CASE_DIR/$label-request.json" -o "$CASE_DIR/$label.json" -w '%{http_code}' \
    2> "$CASE_DIR/$label.stderr") || rc=$?
  printf '%s\n' "$code" > "$CASE_DIR/$label.http"
  ft_event "${label}_returned" "$(jq -nc --arg http "$code" --argjson rc "$rc" '{http:$http,curl_exit:$rc}')"
  touch "$CASE_DIR/$label.done"
  [ "$rc" -eq 0 ] || { ft_fail "$label 的服务器结果未知，不重发控制指令"; return 1; }
}
rl_inspect() {
  local label=$1
  rl_control inspect_recovery "$label" '[]' 5
  [ "$(cat "$CASE_DIR/$label.http")" = 200 ] && jq -e '.success' "$CASE_DIR/$label.json" >/dev/null
}
rl_npu_process_memory() {
  local file=$1 pid=$2
  [ -r "$file" ] || return 1
  awk -F'|' -v pid="$pid" '
    {
      header=0
      for (i=1; i<=NF; i++) {
        gsub(/^[[:space:]]+|[[:space:]]+$/, "", $i)
        value=tolower($i)
        if (value=="process id") {pid_col=i; header=1}
        if (value=="process id in container") container_col=i
        if (value ~ /^process memory[[:space:]]*\(mb\)$/) memory_col=i
      }
      if (header || !pid_col || !memory_col) next
      # 按标题定位列，同时支持宿主 PID 和表格提供的容器 PID。
      identity=$pid_col
      container_pid=(container_col ? $container_col : "")
      memory=$memory_col
      gsub(/[[:space:]]/, "", memory)
      if ((identity == pid || container_pid == pid) && memory ~ /^[0-9]+$/) {
        total += memory; found=1
      }
    }
    END {if (found) print total; else exit 1}' "$file"
}
rl_snapshot() {
  local label=$1 proc_root=${FT_PROC_ROOT:-/proc} resource_dir
  local row rank pid ticks rss threads fds hbm fd status
  ft_schedulers "$CASE_DIR/$label-pids.json"
  rl_inspect "$label-inspect"
  if command -v npu-smi >/dev/null; then
    npu-smi info > "$CASE_DIR/$label-npu-smi.txt" 2>&1 || true
  fi
  resource_dir="$CASE_DIR/$label-resources"; mkdir -p "$resource_dir"
  : > "$CASE_DIR/$label-resources.jsonl"
  while IFS= read -r row; do
    rank=$(jq -r '.rank' <<< "$row"); pid=$(jq -r '.pid' <<< "$row")
    ticks=$(jq -r '.start_ticks' <<< "$row")
    rss=null; threads=null; fds=null; hbm=null
    if ft_identity_matches "$pid" "$ticks"; then
      status="$resource_dir/rank-$rank.status"
      if cp "$proc_root/$pid/status" "$status" 2>/dev/null; then
        rss=$(awk '$1=="VmRSS:" {printf "%.0f", $2 * 1024}' "$status")
        threads=$(awk '$1=="Threads:" {print $2}' "$status")
        [[ "$rss" =~ ^[0-9]+$ ]] || rss=null
        [[ "$threads" =~ ^[0-9]+$ ]] || threads=null
      fi
      cp "$proc_root/$pid/stat" "$resource_dir/rank-$rank.stat" 2>/dev/null || true
      if ls -l "$proc_root/$pid/fd" > "$resource_dir/rank-$rank.fds" 2>/dev/null; then
        fds=0
        for fd in "$proc_root/$pid/fd"/*; do
          [ -e "$fd" ] || [ -L "$fd" ] || continue
          fds=$((fds + 1))
        done
      fi
      hbm=$(rl_npu_process_memory "$CASE_DIR/$label-npu-smi.txt" "$pid" 2>/dev/null) || hbm=null
      [[ "$hbm" =~ ^[0-9]+$ ]] || hbm=null
      [ "$hbm" = null ] || hbm=$((hbm * 1048576))
    fi
    jq -nc --argjson rank "$rank" --argjson pid "$pid" --arg ticks "$ticks" \
      --argjson rss "$rss" --argjson threads "$threads" --argjson fds "$fds" --argjson hbm "$hbm" \
      '{rank:$rank,pid:$pid,start_ticks:$ticks,rss_bytes:$rss,thread_count:$threads,
        fd_count:$fds,process_hbm_bytes:$hbm}' >> "$CASE_DIR/$label-resources.jsonl"
  done < <(jq -c '.[]' "$CASE_DIR/$label-pids.json")
  jq -s 'sort_by(.rank)' "$CASE_DIR/$label-resources.jsonl" > "$CASE_DIR/$label-resources.json"
}
rl_require_resource_samples() {
  local label=$1
  jq -e 'length>0 and all(.[]; .rss_bytes!=null and .thread_count!=null and
    .fd_count!=null and .process_hbm_bytes!=null)' \
    "$CASE_DIR/$label-resources.json" >/dev/null || {
      ft_fail "$label 资源采样不完整，保留现场；检查 proc 和 npu-smi 原始文件"
      return 1
    }
}
rl_wait_mask() {
  local mask=$1 deadline=$((SECONDS + STATUS_TIMEOUT))
  while [ "$SECONDS" -lt "$deadline" ]; do
    if ft_status "$CASE_DIR/mask-status.json" && jq -e --argjson mask "$mask" \
      'all(.ranks[]; . as $r | .state == (if $mask[$r.rank] then "healthy" else "dead" end))' \
      "$CASE_DIR/mask-status.json" >/dev/null; then return 0; fi
    sleep 0.1
  done
  ft_fail "成员未达到目标状态 $mask"
}
rl_wait_prepare() {
  local deadline=$((SECONDS + STATUS_TIMEOUT))
  while [ "$SECONDS" -lt "$deadline" ]; do
    if ft_status "$CASE_DIR/prepare-status.json"; then
      if jq -e '.recovery.phase=="prepare"' "$CASE_DIR/prepare-status.json" >/dev/null; then
        PREPARE_EPOCH=$(jq -r '.recovery.epoch' "$CASE_DIR/prepare-status.json"); return 0
      fi
      if jq -e '.recovery.phase=="switch"' "$CASE_DIR/prepare-status.json" >/dev/null; then break; fi
    fi
    [ ! -e "$CASE_DIR/attempt.done" ] || break
    sleep 0.05
  done
  ft_fail '未命中准备窗口，不注入故障，也不把本轮记为通过'
}
rl_require_prepare() {
  ft_status "$CASE_DIR/pre-injection-status.json"
  jq -e --argjson epoch "$PREPARE_EPOCH" '.recovery.phase=="prepare" and .recovery.epoch==$epoch' \
    "$CASE_DIR/pre-injection-status.json" >/dev/null || { ft_fail '已离开本轮准备窗口，停止注入'; return 1; }
}
rl_wait_constructed() {
  local deadline=$((SECONDS + STATUS_TIMEOUT))
  while [ "$SECONDS" -lt "$deadline" ]; do
    rl_require_prepare || return
    rl_inspect preparing
    # 默认组及 WORLD/TP/EP 的设备/CPU组共7个；先等建组结束，避免专门制造600秒构造等待。
    if jq -e --argjson epoch "$PREPARE_EPOCH" \
      'all(.schedulers[]; .candidate_epoch==$epoch and .candidate_state=="preparing" and .candidate_groups>=7)' \
      "$CASE_DIR/preparing.json" >/dev/null; then return 0; fi
    sleep 0.05
  done
  ft_fail '候选组未在准备窗口内构造完成'
}
rl_wait_cleanup() {
  local deadline=$((SECONDS + CLEANUP_TIMEOUT))
  while [ "$SECONDS" -lt "$deadline" ]; do
    rl_inspect cleanup
    if jq -e 'any(.schedulers[]; .candidate_state=="cleanup_failed")' "$CASE_DIR/cleanup.json" >/dev/null; then
      ft_fail '候选资源清理失败，保留现场'; return 1
    fi
    if jq -e 'all(.schedulers[]; (.candidate_state=="none" or .candidate_state=="cleaned") and
      .candidate_groups==0 and (.paused|not))' "$CASE_DIR/cleanup.json" >/dev/null; then return 0; fi
    sleep 0.2
  done
  ft_fail '候选构造或清理仍未结束，不开始下一轮恢复'
}
rl_kill_member() {
  local rank=$1 label=$2 pid ticks current
  ft_schedulers "$CASE_DIR/$label-pids.json"
  pid=$(jq -er --argjson rank "$rank" '.[] | select(.rank==$rank) | .pid' "$CASE_DIR/$label-pids.json")
  ticks=$(jq -r --argjson rank "$rank" '.[] | select(.rank==$rank) | .start_ticks' "$CASE_DIR/$label-pids.json")
  if [ "$rank" = "$FAULT_RANK" ]; then
    current=$(jq -r --argjson rank "$rank" '.[] | select(.rank==$rank) | .pid' "$CASE_DIR/pids-before.json")
    [ "$pid" != "$current" ] || { ft_fail '候选成员仍是原故障进程，不发送信号'; return 1; }
  fi
  rl_require_prepare
  ft_identity_matches "$pid" "$ticks" || { ft_fail '进程身份已改变，不发送信号'; return 1; }
  kill -KILL "$pid"
  ft_event "$label" "$(jq -nc --argjson rank "$rank" --argjson pid "$pid" --argjson epoch "$PREPARE_EPOCH" \
    '{rank:$rank,pid:$pid,epoch:$epoch}')"
}
rl_compare_survivors() {
  local before=$1 after=$2 excluded=$3
  jq -en --slurpfile before "$before" --slurpfile after "$after" --argjson excluded "$excluded" '
    all($before[0][]; . as $b | if ($excluded|index($b.rank))!=null then true else
      any($after[0][]; .rank==$b.rank and .pid==$b.pid and .start_ticks==$b.start_ticks) end)' >/dev/null
}
rl_start_long() {
  ft_request "$CASE_DIR/long" "$RELIABILITY_TOKENS" 0 "$(ft_now)" "$REQUEST_TIMEOUT" & TRIGGER_JOB=$!
  ft_track_job "$TRIGGER_JOB"
  ft_wait_progress "$CASE_DIR/long" 1
}
rl_finish_long() {
  wait "$TRIGGER_JOB"; TRIGGER_JOB=
  jq -e '.outcome=="normal"' "$CASE_DIR/long/result.json" >/dev/null
}
rl_fault_to_three() {
  rl_snapshot four
  ft_inject_fault "$CASE_DIR/fault-stream"
  ft_apply scale_down scale-down
  ft_wait_status three
  ft_finish_fault_stream
  ft_generation survivor 0
  rl_snapshot three
}
rl_repeat() {
  local round=$1 root cycle
  new_case "reliability-$round-repeat"; root=$CASE_DIR
  server_start server; ft_generation warmup 0
  for cycle in $(seq 1 "$REPEAT_CYCLES"); do
    CASE_DIR="$root/cycle-$cycle"; mkdir -p "$CASE_DIR"
    rl_fault_to_three
    rl_start_long
    ft_recover
    rl_finish_long
    jq -en --slurpfile long "$CASE_DIR/long/result.json" --slurpfile events "$CASE_DIR/events.jsonl" '
      ($events|map(select(.event=="recover_started"))|first) as $start |
      ($events|map(select(.event=="recover_returned"))|first) as $end |
      $long[0].sent<$start.at and $long[0].ended>$end.at' >/dev/null
    rl_snapshot recovered
    # 功能恢复成功不能替代资源验收；未知显存不算通过。
    rl_require_resource_samples four
    rl_require_resource_samples three
    rl_require_resource_samples recovered
    jq -e 'all(.schedulers[]; .resource_cleanup_error==null and
      .retired_gloo_groups==0 and .retired_buffers==0)' \
      "$CASE_DIR/recovered-inspect.json" >/dev/null
    ft_collect_request_timings "$SERVER_DIR/server.log" "$CASE_DIR/request-timings.json"
    jq -n --argjson cycle "$cycle" --slurpfile recover "$CASE_DIR/recover.json" \
      --slurpfile resources "$CASE_DIR/recovered-inspect.json" \
      --slurpfile four "$CASE_DIR/four-inspect.json" \
      --slurpfile four_process "$CASE_DIR/four-resources.json" \
      --slurpfile three "$CASE_DIR/three-inspect.json" \
      --slurpfile three_process "$CASE_DIR/three-resources.json" \
      --slurpfile recovered_process "$CASE_DIR/recovered-resources.json" '
      def merge($inspect; $process):
        $inspect | .schedulers |= map(. as $scheduler |
          . + {process:($process|map(select(.rank==$scheduler.rank))|first)});
      {success:true,cycle:$cycle,recover:$recover[0],
       resources:merge($resources[0];$recovered_process[0]),
       resource_phases:{four:merge($four[0];$four_process[0]),
                        three:merge($three[0];$three_process[0])}}' > "$CASE_DIR/summary.json"
  done
  CASE_DIR=$root
  jq -s 'sort_by(.cycle) | . as $cycles |
    [.[].resources.schedulers[]] | sort_by(.rank) | group_by(.rank) |
    def same_identity: .[0].process!=null and .[-1].process!=null and
      .[0].process.pid==.[-1].process.pid and
      .[0].process.start_ticks==.[-1].process.start_ticks;
    def delta($key): if same_identity and .[0][$key]!=null and .[-1][$key]!=null
      then .[-1][$key]-.[0][$key] else null end;
    def process_delta($key): if same_identity and .[0].process[$key]!=null and
      .[-1].process[$key]!=null then .[-1].process[$key]-.[0].process[$key] else null end;
    map({rank:.[0].rank,pid_stable:same_identity,
         allocated_growth_bytes:delta("memory_allocated_bytes"),
         reserved_growth_bytes:delta("memory_reserved_bytes"),
         retired_objects_growth:delta("retired_objects"),
         retired_hccl_groups_growth:delta("retired_hccl_groups"),
         rss_growth_bytes:process_delta("rss_bytes"),
         thread_growth:process_delta("thread_count"),fd_growth:process_delta("fd_count"),
         process_hbm_growth_bytes:process_delta("process_hbm_bytes")}) |
    {success:all($cycles[];.success),cycles:$cycles,resource_growth:.,
     note:"记录同身份进程首轮到末轮增量；PID变化或不可读值为null。Gloo和Buffer必须已回收，HCCL默认保留并单独计数；未设置物理内存增长门槛，不把通过写成无资源增长。"}' \
    "$root"/cycle-*/summary.json > "$root/summary.json"
  server_stop
}
rl_failure() {
  local round=$1 mode=$2 expected epoch progress deadline extra
  new_case "reliability-$round-$mode"; server_start server; ft_generation warmup 0
  rl_fault_to_three; rl_start_long
  epoch=$(jq -r '.serving_membership_epoch' "$CASE_DIR/three-inspect.json")
  extra=$CONTROL_TIMEOUT; [ "$mode" != timeout ] || extra=$PREPARE_TIMEOUT
  rl_control recover attempt '[1]' "$extra" & RECOVER_JOB=$!
  ft_track_job "$RECOVER_JOB"
  rl_wait_prepare
  case "$mode" in
    joiner-exit) rl_wait_constructed; rl_kill_member 1 joiner_killed; expected=503 ;;
    cancel) rl_wait_constructed; rl_require_prepare
      rl_control cancel_recover cancel '[]' 5 "$PREPARE_EPOCH"
      [ "$(cat "$CASE_DIR/cancel.http")" = 200 ]; expected=409 ;;
    timeout) expected=408 ;;
    survivor-fault) rl_wait_constructed; rl_kill_member 2 survivor_killed; expected=503 ;;
    *) ft_fail "未知故障场景 $mode"; return 1 ;;
  esac
  wait "$RECOVER_JOB"; RECOVER_JOB=
  [ "$(cat "$CASE_DIR/attempt.http")" = "$expected" ] && jq -e '.success==false' "$CASE_DIR/attempt.json" >/dev/null
  if [ "$mode" = survivor-fault ]; then
    deadline=$((SECONDS + STATUS_TIMEOUT))
    while [ "$SECONDS" -lt "$deadline" ]; do
      if ft_status "$CASE_DIR/second-fault-status.json" && jq -e \
        'all(.ranks[]; if .rank==1 or .rank==2 then .state=="dead" else .state=="unhealthy" end)' \
        "$CASE_DIR/second-fault-status.json" >/dev/null; then break; fi
      sleep 0.1
    done
    [ "$SECONDS" -lt "$deadline" ] || { ft_fail '第二次故障未隔离'; return 1; }
    # 原长流受真实第二次故障影响，允许失败；不把它算成平滑恢复通过。
    wait "$TRIGGER_JOB"; TRIGGER_JOB=
    jq -e '.outcome=="aborted" or .outcome=="transport_error" or .outcome=="missing_terminal"' "$CASE_DIR/long/result.json" >/dev/null
    rl_control scale_down second-scale-down '[2]' "$CONTROL_TIMEOUT"
    [ "$(cat "$CASE_DIR/second-scale-down.http")" = 200 ]
    jq -e '.success and .removed_ranks==[2]' "$CASE_DIR/second-scale-down.json" >/dev/null
    rl_wait_mask '[true,false,false,true]'
    rl_wait_cleanup
    ft_generation two-survivors 0
    rl_snapshot final
    rl_compare_survivors "$CASE_DIR/pids-before.json" "$CASE_DIR/final-pids.json" '[1,2]'
    jq -e --argjson old "$PREPARE_EPOCH" 'all(.schedulers[];.generation>$old)' "$CASE_DIR/final-inspect.json" >/dev/null
  else
    rl_wait_mask '[true,false,true,true]'
    progress=$(cat "$CASE_DIR/long/progress")
    ft_wait_progress "$CASE_DIR/long" "$((progress + 1))"
    ft_generation after-abort 0
    rl_wait_cleanup
    rl_snapshot aborted
    rl_compare_survivors "$CASE_DIR/pids-before.json" "$CASE_DIR/aborted-pids.json" '[1]'
    jq -e 'map(.rank)==[0,2,3]' "$CASE_DIR/aborted-pids.json" >/dev/null
    jq -e --argjson epoch "$epoch" 'all(.schedulers[];.generation==$epoch)' "$CASE_DIR/aborted-inspect.json" >/dev/null
    rl_finish_long
    jq -en --slurpfile long "$CASE_DIR/long/result.json" --slurpfile events "$CASE_DIR/events.jsonl" '
      ($events|map(select(.event=="attempt_returned"))|first) as $end |
      $long[0].ended>$end.at' >/dev/null
    # 同一服务清理后重试，证明取消后的资源和轮次不会阻止下一次恢复。
    ft_recover
    rl_snapshot final
    jq -e --argjson old "$PREPARE_EPOCH" 'all(.schedulers[];.generation>$old)' "$CASE_DIR/final-inspect.json" >/dev/null
  fi
  ft_collect_request_timings "$SERVER_DIR/server.log" "$CASE_DIR/request-timings.json"
  jq -n --arg scenario "$mode" --argjson epoch "$PREPARE_EPOCH" \
    --slurpfile resources "$CASE_DIR/final-inspect.json" \
    '{success:true,scenario:$scenario,aborted_epoch:$epoch,resources:$resources[0]}' > "$CASE_DIR/summary.json"
  server_stop
}
reliability_suite() {
  local round=$1 scenario
  local cases=(normal repeat joiner-exit timeout cancel survivor-fault)
  [ "$RELIABILITY_CASE" = all ] || cases=("$RELIABILITY_CASE")
  for scenario in "${cases[@]}"; do
    case "$scenario" in
      normal) parallel_capacity "reliability-$round-normal" ;;
      repeat) rl_repeat "$round" ;;
      *) rl_failure "$round" "$scenario" ;;
    esac
  done
}
rl_finalize() {
  local expected=$ROUNDS passed
  [ "$RELIABILITY_CASE" != all ] || expected=$((ROUNDS * 6))
  jq --argjson expected "$expected" '
    def passed: if has("success") then .success else .overlap_pass and .long_spans_switch end;
    .passed=([.cases[]|select(passed)]|length) | .expected=$expected |
    .success=(.passed==$expected and (.cases|length)==$expected)' \
    "$OUTPUT/summary.json" > "$OUTPUT/summary-final.json"
  mv "$OUTPUT/summary-final.json" "$OUTPUT/summary.json"
  passed=$(jq -r '.passed' "$OUTPUT/summary.json")
  jq -e '.success' "$OUTPUT/summary.json" >/dev/null || { ft_fail "验收结果不完整：$passed/$expected"; return 1; }
  printf 'Reliability: %s/%s PASS\n' "$passed" "$expected"
}
