include "npu_ft_bench_metrics";

# 时间使用日志到达观察器的时刻，分辨率及轮询误差见实机说明。
def parallel_summary($prepare; $switch; $committed; $load; $probes; $long; $recover):
  (if $prepare == null or $switch == null or $committed == null or $switch <= $prepare then
    {overlap_pass:false,phase_observations_complete:false}
  else
    ([$probes[] | select(.sent >= $prepare and .ended < $switch and .outcome == "normal")] | length) as $new_probes |
    ([$load[] | select(.sent >= $prepare and .ended < $switch and .outcome == "normal")] | length) as $new_load |
    ($new_probes + $new_load) as $new |
    ([$load[], $probes[] | select(.sent >= $prepare and .sent < $switch and .outcome == "normal") |
      select(any(.increments[]?; .at >= $prepare and .at < $switch and .count > 0))] | length) as $started |
    ([$load[], $long | select(.outcome == "normal") | .increments[] |
      select(.at >= $prepare and .at < $switch) | .count] | add // 0) as $tokens |
    ([$probes[] | select(.sent >= $switch and .sent < $committed)]) as $switch_probes |
    {phase_observations_complete:true,
     switch_probes_sent:($switch_probes|length),
     switch_admission_observed:($switch_probes|length>0),
     switch_admission_pass:(if ($switch_probes|length)>0 then all($switch_probes[];.http==200) else null end),
     prepare_observed_start:$prepare,switch_observed_start:$switch,commit_observed:$committed,
     new_requests_completed_during_prepare:$new,
     new_probes_completed_during_prepare:$new_probes,
     new_load_completed_during_prepare:$new_load,
     new_requests_started_during_prepare:$started,
     output_tokens_during_prepare:$tokens,
     output_tokens_per_second_during_prepare:($tokens/($switch-$prepare)),
     prepare_load:($load | summarize_window($prepare;$switch;1000000;1000000;1) | del(.qualified)),
     prepare_probe_p95_latency:([$probes[] | select(.sent >= $prepare and .sent < $switch and .outcome == "normal") | .duration] | percentile(0.95)),
     overlap_pass:($new>0 and $tokens>0),
     long_spans_switch:($long.sent<$switch and $long.ended>$committed and $long.outcome=="normal")}
  end) + {
    timings:($recover.recovery_timings // null),
    long_request:$long,
    note:"日志观察有约50ms轮询误差；switch_sec包含暂停协调、安装试跑、路由及同步恢复，执行等待需核对各rank边界日志和SSE间隔；未命中切换探针时接入结果为null。"};
