"""ch5 规则基线采物理专家路径数据（方案 B）。

跳过 VLM，直接用 A* 专家路点 + 控制器让机器人"真走"（物理步进），
沿途采"朝目标前进"的物理帧 + A* 标签 → 消除 teleport(站立)↔物理(走路) 域差。

与 collect.py(DAgger) 区别：
  - collect.py：用 VLM 策略走（会走偏），采的是"走偏状态"（治协变量偏移）。
  - collect_expert.py：用 A* 专家走（不走偏），采的是"真走前进"的物理帧（治域差）。
两者互补。

运行：python collect_expert.py --out_dir expert_data --n_episodes 30
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import json
import math

import numpy as np
from PIL import Image

_src = pathlib.Path(__file__).resolve().parent.parent.parent / "source"
_ch2 = pathlib.Path(__file__).resolve().parent.parent / "ch2"
_ch4 = pathlib.Path(__file__).resolve().parent.parent / "ch4"
for p in (_src, _ch2, _ch4):
    sys.path.insert(0, str(p))

from nav_walker import NavWalker
from controller import waypoint_to_command
from gen_data import sample_objects, sample_start, SHAPES, COLORS, SHAPE_RADIUS, SHAPE_CN, COLOR_CN, INSTRUCTION_TPL
from planner import GridPlanner
from expert import expert_label

FRAME_INTERVAL = 0.3
FRAME_YAW = 0.4
STEP_PER_DECISION = 30
TIMEOUT_DECISIONS = 80


def sample_episode(rng, planner):
    for _ in range(200):
        objects = sample_objects(rng)
        sp = rng.permutation(len(SHAPES))
        cp = rng.permutation(len(COLORS))
        shapes = [SHAPES[sp[i]] for i in range(4)]
        colors = [list(COLORS.keys())[cp[i]] for i in range(4)]
        ti = int(rng.integers(0, 4))
        obs = [(o[0], o[1], SHAPE_RADIUS[shapes[i]]) for i, o in enumerate(objects) if i != ti]
        grid = planner.build_grid(obs)
        start = sample_start(rng, objects, planner, grid)
        if start is None:
            continue
        path = planner.astar(grid, start, objects[ti])
        if path is None:
            continue
        ang = math.atan2(objects[ti][1] - start[1], objects[ti][0] - start[0])
        yaw = ang + float(rng.uniform(-0.3, 0.3))
        instr = INSTRUCTION_TPL.format(color=COLOR_CN[colors[ti]], shape=SHAPE_CN[shapes[ti]])
        return {"objects": objects, "shapes": shapes, "colors": colors,
                "target_idx": ti, "start": (start[0], start[1], yaw), "instruction": instr}
    return None


def walk_distance(walker, dist, vx=0.3):
    s = np.array(walker.robot_pose()[:2])
    for _ in range(250):
        walker.step([vx, 0.0, 0.0])
        if np.linalg.norm(np.array(walker.robot_pose()[:2]) - s) >= dist:
            return


def collect_episode(walker, planner, cfg, out_dir, ep_id):
    objects = [(cfg["objects"][i][0], cfg["objects"][i][1], cfg["shapes"][i],
                COLORS[cfg["colors"][i]]) for i in range(4)]
    walker.reset_episode(objects, cfg["start"])
    frames = [walker.render()]
    for _ in range(2):
        walk_distance(walker, 0.3)
        frames.append(walker.render())

    objects_xy = cfg["objects"]
    shapes = cfg["shapes"]
    ti = cfg["target_idx"]
    samples = []
    last_pos = np.array(walker.robot_pose()[:2])
    last_yaw = walker.robot_pose()[2]

    for d in range(TIMEOUT_DECISIONS):
        # 专家打标（A* 从当前位姿）
        expert = expert_label(planner, walker, objects_xy, shapes, ti)
        if expert is None:
            break
        ewps, emode, egoal = expert

        # 采样本（当前物理帧 + 专家标签）
        fps = []
        for k, f in enumerate(frames[-3:]):
            fn = f"frames/{ep_id}_s{d:03d}_t{k}.png"
            Image.fromarray(f).save(out_dir / fn)
            fps.append(fn)
        rx, ry, ryaw = walker.robot_pose()
        samples.append({
            "sample_id": f"ex{ep_id}_s{d:03d}",
            "episode_id": f"ex{ep_id}",
            "split": "train",
            "instruction": cfg["instruction"],
            "target": {"id": ti, "shape": shapes[ti], "color": cfg["colors"][ti]},
            "objects": [{"id": i, "shape": shapes[i], "color": cfg["colors"][i],
                         "pos": [round(cfg["objects"][i][0], 3), round(cfg["objects"][i][1], 3)]}
                        for i in range(4)],
            "robot_world": {"x": round(rx, 3), "y": round(ry, 3), "yaw": round(ryaw, 4)},
            "frames": fps,
            "goal": egoal,
            "waypoints": ewps,
            "mode": emode,
            "meta": {"expert": True, "physics": True},
        })

        # 专家路点 → 控制器 → 真走（规则基线知道目标位置，无视可见性，始终朝目标走；仅 stop 停下）
        wp0 = ewps[0] if ewps else {"valid": False}
        control_mode = "stop" if emode == "stop" else "move"
        cmd = waypoint_to_command(wp0, control_mode)
        for si in range(STEP_PER_DECISION):
            wcmd = cmd if not (emode == "search" and si >= 20) else cmd
            walker.step(wcmd)
            if walker.recover_if_fallen():
                frames = [walker.render() for _ in range(3)]
                last_pos = np.array(walker.robot_pose()[:2])
                last_yaw = walker.robot_pose()[2]
                break
            pos = np.array(walker.robot_pose()[:2])
            yaw = walker.robot_pose()[2]
            dyaw = abs((yaw - last_yaw + np.pi) % (2 * np.pi) - np.pi)
            if (np.linalg.norm(pos - last_pos) >= FRAME_INTERVAL) or (dyaw >= FRAME_YAW):
                frames.append(walker.render())
                if len(frames) > 3:
                    frames.pop(0)
                last_pos = pos
                last_yaw = yaw
        if emode == "stop":
            break
    return samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=pathlib.Path, default=pathlib.Path(__file__).parent / "expert_data")
    ap.add_argument("--n_episodes", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    planner = GridPlanner()
    walker = NavWalker()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "frames").mkdir(exist_ok=True)
    samples_path = args.out_dir / "samples.jsonl"

    total = 0
    with open(samples_path, "w", encoding="utf-8") as f:
        for ep in range(args.n_episodes):
            cfg = sample_episode(rng, planner)
            while cfg is None:
                cfg = sample_episode(rng, planner)
            samples = collect_episode(walker, planner, cfg, args.out_dir, f"{ep:03d}")
            for s in samples:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
            total += len(samples)
            print(f"ep{ep}: 采集 {len(samples)} 样本（累计 {total}）", flush=True)
    print(f"\n完成，共 {total} 个物理专家样本 -> {samples_path}")


if __name__ == "__main__":
    main()
