"""专家打标：给定当前机器人位姿 + 场景，用 A* 规划器算出专家 waypoint/mode/goal。

这就是 DAgger 的「专家」——为闭环采集到的（可能走偏的）状态提供正确标签。
路径/路点/标签逻辑全部复用 gen_data 的共享实现（plan_to_nodes/waypoints_from_nodes/label_state），
与训练数据完全同口径。
"""
from __future__ import annotations

import numpy as np

from data_gen.gen_data import (plan_to_nodes, waypoints_from_nodes, label_state, _dist)


def expert_label(planner, walker, objects, shapes, target_idx):
    """返回 (waypoints, mode, goal)，或 None（A* 无解/路径过短）。

    objects: [(x, y) x4]；shapes: [shape str x4]；walker 处于当前机器人位姿。
    waypoints: [{"valid", "x", "y", "sin", "cos"} x5]（x/y 已按各自 lookahead 归一化）。
    """
    rx, ry, ryaw = walker.robot_pose()
    target_xy = objects[target_idx][:2]

    nodes = plan_to_nodes(planner, (rx, ry), target_xy, objects, shapes, target_idx)   # A*→截断→重采样
    if nodes is None:
        return None

    wps = waypoints_from_nodes(nodes, (rx, ry), ryaw)              # 5 路点（相对 SE(2)）

    dist_to_target = _dist((rx, ry), target_xy)
    visible = walker.target_visible(target_idx)
    uv = walker.project(np.array([target_xy[0], target_xy[1], 0.15])) if visible else None
    mode, goal = label_state(dist_to_target, visible, uv)          # mode + goal 像素（与训练同规则）

    return wps, mode, goal
