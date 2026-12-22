"""房间闭环评测：续训模型 + NavWalker 在客厅真实行走找家具。

与 closed_loop.py 同流程，场景换 vln_house.xml，目标=3 件真实家具；
成功 = 最后决策 stop + 距目标点（家具旁最近自由格）≤1m + 未出客厅。
运行：python source/deploy/closed_loop_room.py --ckpt data/runs/sft_room/model.pt --n_episodes 8
"""
from __future__ import annotations

import argparse
import pathlib
import math
from collections import Counter

import numpy as np

import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # 入口在子包：source/ 上 sys.path

from deploy.nav_walker import NavWalker
from data_gen.gen_data_room import (SCENE, TARGETS, build_room_grid, reachable_goal)
from data_gen.planner import GridPlanner
from sft.vlm_policy import load_policy, predict

TIMEOUT_DECISIONS = 80          # 决策次数上限
SUCCESS_DIST = 1.0              # 成功半径（距目标点）


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=pathlib.Path, required=True)
    ap.add_argument("--n_episodes", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = "cuda"
    rng = np.random.default_rng(args.seed)
    grid, xlim, ylim = build_room_grid()
    planner = GridPlanner.from_occupancy(grid, xlim, ylim, res=0.1, inflate=0.5)
    walker = NavWalker(model_path=SCENE, has_objects=False)   # 房间场景（封口客厅，无 obj 物体）
    model, processor = load_policy(args.ckpt, device)
    predict_fn = lambda frames, instr: predict(model, processor, frames, instr, device)

    ok = 0
    dists = []
    for ep in range(args.n_episodes):
        # 采样：随机目标 + 自由格起点（复用数据工厂口径：目标点=目标附近 A* 可达自由格）
        ti = int(rng.integers(0, len(TARGETS)))
        room, name, tx, ty, _ = TARGETS[ti]
        free_cells = np.argwhere(grid == 0)
        start, goal_xy = None, None
        for _ in range(500):
            cy, cx = free_cells[int(rng.integers(0, len(free_cells)))]
            sx, sy = planner.to_world(int(cx), int(cy))
            if np.hypot(sx - tx, sy - ty) < 2.5:
                continue
            g = reachable_goal(planner, grid, (sx, sy), tx, ty)
            if g is not None:
                start, goal_xy = (sx, sy), g
                break
        if start is None:
            print(f"ep{ep} 目标 {name} 起点采样失败，跳过")
            continue

        walker.reset_episode([], (start[0], start[1],
                                  math.atan2(ty - start[1], tx - start[0])))
        instruction = f"请走到{room}的{name}旁。"
        success_stop, dist, mode_seq, timeout, frames = walker.run_policy(
            predict_fn, instruction, goal_xy, timeout=TIMEOUT_DECISIONS)

        # 碰撞 = 出客厅（房间已物理密封，出界即撞墙；多留 0.3m 余量）
        rx, ry, _ = walker.robot_pose()
        in_room = (10.43 - 0.3 <= rx <= 20.86 + 0.3) and (12.52 - 0.3 <= ry <= 20.86 + 0.3)
        success = success_stop and (dist <= SUCCESS_DIST) and in_room
        if success:
            ok += 1
        dists.append(dist)
        print(f"ep{ep} {'✓' if success else '✗'} {name} dist={dist:.2f}m "
              f"modes={dict(Counter(mode_seq))} timeout={timeout} in_room={in_room}")

    n = len(dists)
    print(f"\nSR = {ok}/{n} = {ok/max(n,1):.3f}")
    print(f"终点误差 median {np.median(dists):.2f}m mean {np.mean(dists):.2f}m")


if __name__ == "__main__":
    main()
