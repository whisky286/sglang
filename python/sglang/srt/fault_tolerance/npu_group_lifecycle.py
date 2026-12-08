"""同一进程内，建销通信组和设备恢复不能同时修改、遍历 c10d 登记表。"""

import threading

# 只在恢复控制路径使用，不参与正常推理；允许建组辅助函数重入。
_group_lifecycle_lock = threading.RLock()


def npu_group_lifecycle_lock():
    return _group_lifecycle_lock
