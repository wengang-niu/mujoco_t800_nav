"""ch4 闭环评测：模型 + 控制器 + NavWalker 在仿真里真走，测成功率 SR。

流程（每个 episode）：
  场景采样（复用 ch2）→ 摆放 → 3 帧起手 → 模型出路点/mode → 控制器转速度指令 → 物理步进
  → 每 0.3m 采帧滚动缓冲 → 到 stop/超时/碰撞结束 → 判成功（stop 且距目标 ≤1m 且无碰撞）。

运行：python closed_loop.py --ckpt ../ch3/runs/v3/ckpt_step1000.pt --n_episodes 16
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import math

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor

_src = pathlib.Path(__file__).resolve().parent.parent.parent / "source"
_ch2 = pathlib.Path(__file__).resolve().parent.parent / "ch2"
_ch3 = pathlib.Path(__file__).resolve().parent.parent / "ch3"
sys.path.insert(0, str(_src))
sys.path.insert(0, str(_ch2))
sys.path.insert(0, str(_ch3))

from nav_walker import NavWalker
from controller import waypoint_to_command
from gen_data import (sample_objects, sample_start, SHAPES, COLORS, SHAPE_RADIUS,
                      SHAPE_CN, COLOR_CN, INSTRUCTION_TPL, STOP_LABEL_R)
from planner import GridPlanner
from train_sft_v2 import build_model, MODEL_PATH, WAYPOINT_WEIGHTS

WAYPOINT_LOOKAHEAD = [0.6, 1.2, 1.8, 2.4, 3.0]
ROBOT_OBJ_MIN = 1.5
MAX_DECISION_STEPS = 120        # 最多决策步（每步 0.3m → 最多 36m）
STEP_PER_DECISION = 30          # 每个速度指令执行的物理步数（0.01s/步 → 0.3s）
FRAME_INTERVAL = 0.3            # 采帧间距（前进，米）
FRAME_YAW = 0.4                 # 采帧间距（转向，弧度；搜索原地转时也要采帧）
SUCCESS_DIST = 1.0              # 成功半径（ObjectNav 1m）
TIMEOUT_DECISIONS = 80          # 决策次数上限


def load_policy(ckpt, device):
    model = build_model()
    model.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=False)
    model.to(device)
    model.eval()
    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    return model, processor


def predict(model, processor, frames, instruction, device):
    imgs = [Image.fromarray(f) for f in frames]
    msgs = [{"role": "user", "content":
             [{"type": "image", "image": im} for im in imgs] +
             [{"type": "text", "text": instruction}]}]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    inp = processor(text=[text], images=imgs, return_tensors="pt")
    inp = {k: v.to(device) for k, v in inp.items()}
    with torch.no_grad():
        goal, wp, mode = model(inp["input_ids"], inp["attention_mask"],
                               inp["pixel_values"], inp["image_grid_thw"], inp["mm_token_type_ids"])
    return wp[0].cpu().numpy(), int(mode[0].argmax().item()), goal[0].cpu().numpy()


def sample_episode(rng, planner, max_target_dist=0.0):
    """采样一个 episode：4 物体 + 目标 + 机器人起点（A* 可达）。返回 config 或 None。

    max_target_dist > 0 时，只采样"目标距离 <= max_target_dist"的近目标场景（对照测试用）。
    """
    for _ in range(200):
        objects = sample_objects(rng)
        shape_perm = rng.permutation(len(SHAPES))
        color_perm = rng.permutation(len(COLORS))
        shapes = [SHAPES[shape_perm[i]] for i in range(4)]
        colors = [list(COLORS.keys())[color_perm[i]] for i in range(4)]
        target_idx = int(rng.integers(0, 4))
        obs = [(o[0], o[1], SHAPE_RADIUS[shapes[i]]) for i, o in enumerate(objects) if i != target_idx]
        grid = planner.build_grid(obs)
        start = sample_start(rng, objects, planner, grid)
        if start is None:
            continue
        # A* 可达性（目标自身圆放开）
        path = planner.astar(grid, start, objects[target_idx])
        if path is None:
            continue
        # 近目标限制（对照测试）
        if max_target_dist > 0:
            d = float(np.hypot(objects[target_idx][0] - start[0], objects[target_idx][1] - start[1]))
            if d > max_target_dist:
                continue
        # 初始朝向：面朝目标（good heading，匹配训练 visible episode；评测时记录可见性）
        angle_to_target = math.atan2(objects[target_idx][1] - start[1],
                                     objects[target_idx][0] - start[0])
        yaw = angle_to_target + float(rng.uniform(-0.3, 0.3))
        instruction = INSTRUCTION_TPL.format(color=COLOR_CN[colors[target_idx]],
                                             shape=SHAPE_CN[shapes[target_idx]])
        return {
            "objects": objects, "shapes": shapes, "colors": colors,
            "target_idx": target_idx, "start": (start[0], start[1], yaw),
            "instruction": instruction,
        }
    return None


def walk_distance(walker, dist, vx=0.3):
    """前进直到走了 dist 米（或 250 步上限）。"""
    start = np.array(walker.robot_pose()[:2])
    for _ in range(250):
        walker.step([vx, 0.0, 0.0])
        if np.linalg.norm(np.array(walker.robot_pose()[:2]) - start) >= dist:
            return


def run_episode(walker, predict_fn, cfg, device):
    """跑一个 episode，返回 (success, dist, mode_seq, timeout, collision)。"""
    objects = [(cfg["objects"][i][0], cfg["objects"][i][1],
                cfg["shapes"][i], COLORS[cfg["colors"][i]]) for i in range(4)]
    walker.reset_episode(objects, cfg["start"])

    # 3 帧起手：前进 0.3m 采帧（匹配训练 0.3m 间距，避免 3 帧相同 → 模型输出异常）
    frames = [walker.render()]
    for _ in range(2):
        walk_distance(walker, 0.3)
        frames.append(walker.render())

    mode_seq = []
    last_pos = np.array(walker.robot_pose()[:2])
    last_yaw = walker.robot_pose()[2]
    target_xy = np.array(cfg["objects"][cfg["target_idx"]])

    for d in range(TIMEOUT_DECISIONS):
        # 模型预测
        wp, mode_id, goal = predict_fn(frames[-3:], cfg["instruction"])
        mode = ["move", "search", "stop"][mode_id]
        mode_seq.append(mode)
        wp0 = {"valid": True, "x": wp[0, 0], "y": wp[0, 1], "sin": wp[0, 2], "cos": wp[0, 3]}
        cmd = waypoint_to_command(wp0, mode)

        # 物理步进（search 模式短促转向+暂停防摔倒；前进 0.3m 或转向 0.4rad 都采帧；摔倒原地重站）
        for si in range(STEP_PER_DECISION):
            wcmd = cmd
            if mode == "search" and si >= 20:
                wcmd = [0.0, 0.0, 0.0]          # search 后 1/3 步暂停，稳定姿态
            walker.step(wcmd)
            if walker.recover_if_fallen():
                # 摔倒重站后，重新起手 3 帧（避免继续用摔倒前的旧帧）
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

        # 终止
        if mode == "stop":
            break

    rx, ry, _ = walker.robot_pose()
    dist = float(np.hypot(rx - target_xy[0], ry - target_xy[1]))
    # 碰撞检测：机器人 geom 与墙/物体接触（简化为距离判断：撞墙看 |x|>7.8 或 |y|>5.8）
    collision = abs(rx) > 7.8 or abs(ry) > 5.8
    success = (mode_seq[-1] == "stop") and (dist <= SUCCESS_DIST) and (not collision)
    return success, dist, mode_seq, (d >= TIMEOUT_DECISIONS - 1), collision


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=pathlib.Path, required=True)
    ap.add_argument("--n_episodes", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_target_dist", type=float, default=0.0, help=">0 时只采近目标（对照测试）")
    args = ap.parse_args()

    device = "cuda"
    rng = np.random.default_rng(args.seed)
    planner = GridPlanner()
    walker = NavWalker()
    model, processor = load_policy(args.ckpt, device)
    predict_fn = lambda frames, instr: predict(model, processor, frames, instr, device)

    # 预热（模型首推较慢）
    cfg = sample_episode(rng, planner, args.max_target_dist)
    if cfg is None:
        print("采样失败")
        return

    ok = visible = search = 0
    dists = []
    for ep in range(args.n_episodes):
        cfg = sample_episode(rng, planner, args.max_target_dist)
        while cfg is None:
            cfg = sample_episode(rng, planner, args.max_target_dist)
        success, dist, mode_seq, timeout, collision = run_episode(walker, predict_fn, cfg, device)
        # 初始可见性：用起点的目标是否在视野内（近似：目标在机器人前方）
        dx = cfg["objects"][cfg["target_idx"]][0] - cfg["start"][0]
        dy = cfg["objects"][cfg["target_idx"]][1] - cfg["start"][1]
        ang = abs(math.atan2(dy, dx) - cfg["start"][2])
        vis = (ang < math.radians(53)) or (abs((ang + math.pi) % (2 * math.pi) - math.pi) < math.radians(53))
        if vis:
            visible += 1
        else:
            search += 1
        if success:
            ok += 1
        dists.append(dist)
        from collections import Counter
        mc = Counter(mode_seq)
        print(f"ep{ep} {'✓' if success else '✗'} dist={dist:.2f}m "
              f"modes={dict(mc)} timeout={timeout} fall_ok")

    print(f"\nSR = {ok}/{args.n_episodes} = {ok/args.n_episodes:.3f}")
    print(f"可见 {visible} / 搜索 {search}")
    print(f"终点误差 median {np.median(dists):.2f}m mean {np.mean(dists):.2f}m")


if __name__ == "__main__":
    main()
