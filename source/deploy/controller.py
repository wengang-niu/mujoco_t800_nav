"""控制器：模型输出（路点 + mode）→ 速度指令 [vx, vy, yaw_rate]。

约定（实测，见教程 §5.2）：
- 路点是机器人相对 SE(2)：x=前向(米)、y=左向(米)、yaw 已 sin/cos。
- +yaw 命令 → 逆时针转（所以左转要用负 yaw_rate）。
- 前进命令 → 机头 +x 方向（有 ~5° 漂移，由闭环每步纠正）。
"""
from __future__ import annotations

import math

TURN_THRESHOLD = math.radians(8)    # 朝向误差 < 8° 才前进
TURN_GAIN = 1.2                     # 转向比例增益（rad/s 每 rad 误差）
MAX_YAW = 0.9                       # 转向限幅 rad/s
FORWARD_GAIN = 0.7                  # 前进比例增益（m/s 每 m 距离）
MAX_VX = 0.35                       # 前进限幅 m/s（稳态速度）
SEARCH_YAW = 0.9                    # search 模式原地转速度 rad/s（+yaw=逆时针）


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def waypoint_to_command(wp0, mode):
    """wp0: 第一个路点 dict {valid, x, y, sin, cos}；mode: move/search/stop。返回 [vx, vy, yaw_rate]。"""
    if mode == "stop":
        return [0.0, 0.0, 0.0]
    if mode == "search":
        # 定向搜索：转向模型输出的 wp0 方向（模型被训练成"search 时输出朝目标转的 waypoint"）
        if wp0.get("valid", False):
            target_dir = math.atan2(wp0["y"], wp0["x"])
            yaw_rate = _clamp(TURN_GAIN * target_dir, -MAX_YAW, MAX_YAW)
            if wp0["x"] > 0.15:                     # 路点明显指向前方 → 低速探索前进
                # 数据实证：房间域 search 节点 100% 带前向路点（专家在绕行前进），
                # 原地转永远到不了；空地 search 集路点侧/后向，仍走原地转分支
                return [_clamp(FORWARD_GAIN * 0.35, 0.0, 0.2), 0.0, yaw_rate]
            return [0.0, 0.0, yaw_rate]
        return [0.0, 0.0, SEARCH_YAW]      # 无路点兜底：固定方向转

    # move：追第一个路点（0.6m 前瞻）
    if not wp0.get("valid", False):
        return [0.0, 0.0, 0.0]
    # x,y 已按 lookahead 归一化，直接用归一化值做方向即可（距离由 vx 增益近似）
    xr, yr = wp0["x"], wp0["y"]           # 归一化 [-1,1]（正前≈1）
    target_dir = math.atan2(yr, xr)       # 相对机头方向角
    dist = math.hypot(xr, yr)             # 归一化距离（正前≈1）

    yaw_rate = _clamp(TURN_GAIN * target_dir, -MAX_YAW, MAX_YAW)  # +yaw=逆时针，目标在左→正转
    if abs(target_dir) > TURN_THRESHOLD:
        return [0.0, 0.0, yaw_rate]       # 先原地转
    vx = _clamp(FORWARD_GAIN * dist, 0.0, MAX_VX)
    return [vx, 0.0, yaw_rate]
