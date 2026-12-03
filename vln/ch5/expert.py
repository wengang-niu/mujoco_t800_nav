"""ch5 专家打标：给定当前机器人位姿 + 场景，用 A* 规划器算出专家 waypoint/mode/goal。

这就是 DAgger 的"专家"——为闭环采集到的（可能走偏的）状态提供正确标签。
复用 ch2 的 GridPlanner / resample_path / rel_se2，与训练数据同口径。
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

_src = pathlib.Path(__file__).resolve().parent.parent.parent / "source"
_ch2 = pathlib.Path(__file__).resolve().parent.parent / "ch2"
sys.path.insert(0, str(_src))
sys.path.insert(0, str(_ch2))

from planner import GridPlanner, resample_path
from gen_data import (SHAPE_RADIUS, STOP_POINT_DIST, STOP_LABEL_R, rel_se2)

WAYPOINT_LOOKAHEAD = [0.6, 1.2, 1.8, 2.4, 3.0]
NODE_SPACING = 0.3


def _dist(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def expert_label(planner, walker, objects, shapes, target_idx):
    """返回 (waypoints, mode, goal)，或 None（A* 无解）。

    objects: [(x, y) x4]；shapes: [shape str x4]；walker 处于当前机器人位姿。
    waypoints: [{"valid", "x", "y", "sin", "cos"} x5]（x/y 已按各自 lookahead 归一化）。
    """
    rx, ry, ryaw = walker.robot_pose()
    target_xy = objects[target_idx][:2]

    # A* 从当前位置到目标（目标自身圆放开）
    obs = [(o[0], o[1], SHAPE_RADIUS[shapes[i]]) for i, o in enumerate(objects) if i != target_idx]
    grid = planner.build_grid(obs)
    path = planner.astar(grid, (rx, ry), target_xy)
    if path is None:
        return None

    # 截断到目标 0.5m，重采样 0.3m 节点
    cut = []
    for p in path:
        cut.append(p)
        if _dist(p, target_xy) <= STOP_POINT_DIST:
            break
    if len(cut) < 2:
        return None
    nodes = resample_path(cut, NODE_SPACING)

    # 5 个路点：前方弧长 [0.6,1.2,1.8,2.4,3.0]
    cum = [0.0]
    for a, b in zip(nodes, nodes[1:]):
        cum.append(cum[-1] + _dist(a[:2], b[:2]))
    wps = []
    for d in WAYPOINT_LOOKAHEAD:
        idx = next((j for j, c in enumerate(cum) if c >= d - 1e-9), None)
        if idx is None:
            wps.append({"valid": False})
            continue
        wx, wy, wyaw = nodes[idx]
        xr, yr, sy, cy = rel_se2((rx, ry), ryaw, (wx, wy), wyaw)
        wps.append({"valid": True, "x": xr / d, "y": yr / d, "sin": sy, "cos": cy})

    # mode：可见性 + 距离
    dist_to_target = _dist((rx, ry), target_xy)
    visible = walker.target_visible(target_idx)
    if dist_to_target < STOP_LABEL_R and visible:
        mode = "stop"
    elif not visible:
        mode = "search"
    else:
        mode = "move"

    # goal 像素
    if visible:
        uv = walker.project(np.array([target_xy[0], target_xy[1], 0.15]))
        goal = {"valid": True, "u": round(uv[0]), "v": round(uv[1])}
    else:
        goal = {"valid": False, "u": 0, "v": 0}

    return wps, mode, goal
