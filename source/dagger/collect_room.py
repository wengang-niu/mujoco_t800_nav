"""DAgger 房间域采集：客厅 3 家具目标 + 真实物理行走 + A* 专家打标。

与 arena collect.py 同流程，场景/规划器/目标池换房间版：
  --expert  规则基线：A* 专家路点真走（治 teleport↔物理域差）
  默认      VLM 策略走（会走偏，采走偏状态——治协变量偏移，DAgger 本体）
样本格式与 gen_data_room 一致（split="train"、meta.expert=True），可直接喂 train.py 回灌。

运行：
  python source/dagger/collect_room.py --ckpt data/runs/sft_living/model.pt --out_dir data/dagger_room --n_episodes 20
  python source/dagger/collect_room.py --expert --out_dir data/dagger_room --n_episodes 20
"""
from __future__ import annotations

import argparse
import pathlib
import json

import numpy as np
from PIL import Image

import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # 入口在子包：source/ 上 sys.path

from deploy.nav_walker import NavWalker
from deploy.controller import waypoint_to_command
from data_gen.planner import GridPlanner, resample_path
from data_gen.gen_data import (waypoints_from_nodes, label_state, _dist,
                               NODE_SPACING, STOP_POINT_DIST)
from data_gen.gen_data_room import (SCENE, TARGETS, INSTRUCTION_TPL, build_room_grid,
                                    reachable_goal, los_free, sample_episode)
from sft.vlm_policy import load_policy, predict
from common.paths import DATA_DIR

FRAME_INTERVAL = 0.3       # 采帧间距（位移，米）
FRAME_YAW = 0.4            # 采帧间距（转向，弧度）
STEP_PER_DECISION = 30     # 每个速度指令执行的物理步数


def expert_label_room(walker, planner, grid, ti):
    """当前机器人位姿下的专家标签：(waypoints, mode, goal) 或 None（无解/过短）。

    目标点 = 目标附近 A* 可达自由格（与训练数据同口径）；可见性 = 网格 LOS + 投影在帧内。
    """
    room, name, tx, ty, th = TARGETS[ti]
    rx, ry, ryaw = walker.robot_pose()
    goal_xy = reachable_goal(planner, grid, (rx, ry), tx, ty)
    if goal_xy is None:
        return None
    path = planner.astar(grid, (rx, ry), goal_xy)
    if path is None:
        return None
    cut = []
    for p in path:
        cut.append(p)
        if _dist(p, goal_xy) <= STOP_POINT_DIST:
            break
    if len(cut) < 2:
        return None
    nodes = resample_path(cut, NODE_SPACING)
    if len(nodes) < 2:
        return None
    wps = waypoints_from_nodes(nodes, (rx, ry), ryaw)

    dist = _dist((rx, ry), goal_xy)
    uv = walker.project(np.array([tx, ty, th]))
    vis = (uv is not None and 0 <= uv[0] < walker.W and 0 <= uv[1] < walker.H
           and los_free(grid, planner, (rx, ry), goal_xy))
    mode, goal = label_state(dist, vis, uv)
    return wps, mode, goal


def collect_episode(walker, predict_fn, planner, grid, out_dir, ep_id, ti, start,
                    expert_mode, tag):
    room, name, tx, ty, th = TARGETS[ti]
    instruction = INSTRUCTION_TPL.format(room=room, name=name)
    walker.reset_episode([], start)
    frames = [walker.render()]
    for _ in range(2):                                   # 3 帧起手（前进 0.3m 采帧）
        walker.walk_distance(0.3)
        frames.append(walker.render())

    prefix = f"{tag}ex" if expert_mode else tag   # 专家帧也带轮次 tag：多轮 DAgger 各自唯一，防同名帧在 merge 时被跳过（标签-图像错配 bug）
    samples = []
    last_pos = np.array(walker.robot_pose()[:2])
    last_yaw = walker.robot_pose()[2]
    for d in range(80 if expert_mode else 60):
        if expert_mode:                                  # 专家模式：直接专家打标并控制
            expert = expert_label_room(walker, planner, grid, ti)
            if expert is None:
                break
            ewps, emode, egoal = expert
            mode = emode
        else:                                            # VLM 模式：策略输出 mode，专家打标当前状态
            _, wp, mode_id = predict_fn(frames[-3:], instruction)
            mode = ["move", "search", "stop"][mode_id]
            expert = expert_label_room(walker, planner, grid, ti)

        if expert is not None:                           # 存样本（3 帧 + 专家标签）
            ewps, emode, egoal = expert
            fps = []
            for k, f in enumerate(frames[-3:]):
                fn = f"frames/{prefix}{ep_id}_s{d:03d}_t{k}.png"
                Image.fromarray(f).save(out_dir / fn)
                fps.append(fn)
            rx, ry, ryaw = walker.robot_pose()
            meta = {"expert": True}
            if expert_mode:
                meta["physics"] = True
            samples.append({
                "sample_id": f"{prefix}{ep_id}_s{d:03d}",
                "episode_id": f"ex{ep_id}" if expert_mode else f"dg{ep_id}",
                "split": "train",
                "instruction": instruction,
                "target": {"room": room, "name": name, "pos": [tx, ty]},
                "robot_world": {"x": round(rx, 3), "y": round(ry, 3), "yaw": round(ryaw, 4)},
                "frames": fps,
                "goal": egoal,
                "waypoints": ewps,
                "mode": emode,
                "meta": meta,
            })

        if expert_mode:                                  # 控制：专家=始终朝 A* 路点走
            wp0 = ewps[0] if ewps else {"valid": False}
            control_mode = "stop" if emode == "stop" else "move"
            cmd = waypoint_to_command(wp0, control_mode)
        else:
            wp0 = {"valid": True, "x": wp[0, 0], "y": wp[0, 1], "sin": wp[0, 2], "cos": wp[0, 3]}
            cmd = waypoint_to_command(wp0, mode)
        for si in range(STEP_PER_DECISION):
            if expert_mode or not (mode == "search" and si >= 20):
                wcmd = cmd                               # search 后 1/3 步暂停（VLM 模式）
            else:
                wcmd = [0.0, 0.0, 0.0]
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
        if mode == "stop":
            break
    return samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=pathlib.Path, default=None, help="VLM 策略 ckpt（--expert 模式不需要）")
    ap.add_argument("--expert", action="store_true", help="规则基线采集：A* 专家直接控制真走")
    ap.add_argument("--weights", nargs=3, type=float, default=None,
                    help="目标采样权重 [沙发 电视柜 餐桌]（默认均匀；温和偏置用 1.5 1.5 1）")
    ap.add_argument("--out_dir", type=pathlib.Path, default=DATA_DIR / "dagger_room")
    ap.add_argument("--n_episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", type=str, default="dg", help="帧/样本前缀（多轮 DAgger 用不同 tag）")
    args = ap.parse_args()

    device = "cuda"
    rng = np.random.default_rng(args.seed)
    grid, xlim, ylim = build_room_grid()
    planner = GridPlanner.from_occupancy(grid, xlim, ylim, res=0.1, inflate=0.5)
    walker = NavWalker(model_path=SCENE, has_objects=False)

    predict_fn = None
    if not args.expert:
        if args.ckpt is None:
            raise SystemExit("VLM 模式需要 --ckpt（或加 --expert 用规则基线采集）")
        model, processor = load_policy(args.ckpt, device)
        predict_fn = lambda f, i: predict(model, processor, f, i, device)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "frames").mkdir(exist_ok=True)
    samples_path = args.out_dir / "samples.jsonl"

    total = 0
    weights = args.weights   # 目标采样权重（None=均匀；温和偏置 1.5 1.5 1）
    with open(samples_path, "w", encoding="utf-8") as f:
        for ep in range(args.n_episodes):
            cfg = sample_episode(rng, planner, grid, target_weights=weights)
            while cfg is None:
                cfg = sample_episode(rng, planner, grid)
            ti, start = cfg
            samples = collect_episode(walker, predict_fn, planner, grid, args.out_dir,
                                      f"{ep:03d}", ti, start, args.expert, args.tag)
            for s in samples:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
            total += len(samples)
            print(f"ep{ep}: 采集 {len(samples)} 样本（累计 {total}）", flush=True)
    print(f"\n完成，共 {total} 个{'物理专家' if args.expert else 'DAgger'}样本 -> {samples_path}")


if __name__ == "__main__":
    main()
