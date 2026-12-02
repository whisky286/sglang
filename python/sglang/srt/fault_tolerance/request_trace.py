"""可选的请求排队日志：只记编号和时间，不记录提示词或设备张量。"""

import json
import logging
import time

logger = logging.getLogger(__name__)


def trace_request(scheduler, req, event):
    if not getattr(scheduler, "_ft_trace_requests", False):
        return
    seen = getattr(req, "_npu_ft_trace_events", None)
    if seen is None:
        req._npu_ft_trace_events = seen = set()
    if event != "queued" and event in seen:
        return
    seen.add(event)
    logger.info(
        "NPU FT request %s",
        json.dumps(
            {
                "event": event,
                "rid": req.rid,
                "rank": scheduler.ps.dp_rank,
                "at": time.monotonic(),
                "waiting": len(scheduler.waiting_queue),
                "running": len(getattr(scheduler.running_batch, "reqs", ())),
                "output_tokens": len(getattr(req, "output_ids", ())),
            }
        ),
    )
