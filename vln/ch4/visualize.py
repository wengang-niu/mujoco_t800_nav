"""ch4 可视化：跑一个成功 episode，画俯视轨迹图 + 关键帧。

运行：python visualize.py --ckpt ../ch3/runs/v3/ckpt_step1000.pt --out /tmp/viz_success
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import math

import numpy as np
import torch
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
fm.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams["font.family"] = "Noto Sans CJK SC"
plt.rcParams["axes.unicode_minus"] = False

_src = pathlib.Path(__file__).resolve().parent.parent.parent / "source"
_ch2 = pathlib.Path(__file__).resolve().parent.parent / "ch2"
_ch3 = pathlib.Path(__file__).resolve().parent.parent / "ch3"
for p in (_src, _ch2, _ch3):
    sys.path.insert(0, str(p))

from nav_walker import NavWalker
from controller import waypoint_to_command
from gen_data import sample_objects, sample_start, SHAPES, COLORS, SHAPE_RADIUS, SHAPE_CN, COLOR_CN, INSTRUCTION_TPL
from planner import GridPlanner
from train_sft_v2 import build_model, MODEL_PATH
from transformers import AutoProcessor

FRAME_INTERVAL = 0.3
FRAME_YAW = 0.4
STEP_PER_DECISION = 30
TIMEOUT = 80


def load_policy(ckpt, device):
    model = build_model()
    model.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=False)
    model.to(device)
    model.eval()
    return model, AutoProcessor.from_pretrained(MODEL_PATH)


def predict(model, proc, frames, instr, device):
    imgs = [Image.fromarray(f) for f in frames]
    msgs = [{"role": "user", "content":
             [{"type": "image", "image": im} for im in imgs] + [{"type": "text", "text": instr}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    inp = proc(text=[text], images=imgs, return_tensors="pt")
    inp = {k: v.to(device) for k, v in inp.items()}
    with torch.no_grad():
        _, wp, mode = model(inp["input_ids"], inp["attention_mask"],
                            inp["pixel_values"], inp["image_grid_thw"], inp["mm_token_type_ids"])
    return wp[0].cpu().numpy(), int(mode[0].argmax().item())


def sample_episode(rng, planner):
    for _ in range(500):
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
        if planner.astar(grid, start, objects[ti]) is None:
            continue
        d = float(np.hypot(objects[ti][0] - start[0], objects[ti][1] - start[1]))
        if d > 6.0:  # 近目标，好朝向
            continue
        ang = math.atan2(objects[ti][1] - start[1], objects[ti][0] - start[0])
        yaw = ang + float(rng.uniform(-0.3, 0.3))
        instr = INSTRUCTION_TPL.format(color=COLOR_CN[colors[ti]], shape=SHAPE_CN[shapes[ti]])
        return {"objects": objects, "shapes": shapes, "colors": colors,
                "target_idx": ti, "start": (start[0], start[1], yaw), "instruction": instr}
    return None


def walk_distance(walker, dist):
    s = np.array(walker.robot_pose()[:2])
    for _ in range(250):
        walker.step([0.3, 0.0, 0.0])
        if np.linalg.norm(np.array(walker.robot_pose()[:2]) - s) >= dist:
            return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("/tmp/viz_success"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    device = "cuda"
    rng = np.random.default_rng(1)
    planner = GridPlanner()
    walker = NavWalker()
    model, proc = load_policy(args.ckpt, device)

    # 循环直到跑出一个成功 episode
    for attempt in range(50):
        cfg = sample_episode(rng, planner)
        if cfg is None:
            continue
        objects = [(cfg["objects"][i][0], cfg["objects"][i][1], cfg["shapes"][i], COLORS[cfg["colors"][i]]) for i in range(4)]
        walker.reset_episode(objects, cfg["start"])
        frames = [walker.render()]
        for _ in range(2):
            walk_distance(walker, 0.3)
            frames.append(walker.render())

        traj = [np.array(cfg["start"][:2])]
        modes = []
        last_pos = np.array(walker.robot_pose()[:2])
        last_yaw = walker.robot_pose()[2]
        success = False
        for d in range(TIMEOUT):
            wp, mid = predict(model, proc, frames[-3:], cfg["instruction"], device)
            mode = ["move", "search", "stop"][mid]
            modes.append(mode)
            wp0 = {"valid": True, "x": wp[0, 0], "y": wp[0, 1]}
            cmd = waypoint_to_command(wp0, mode)
            for si in range(STEP_PER_DECISION):
                wcmd = cmd if not (mode == "search" and si >= 20) else [0.0, 0.0, 0.0]
                walker.step(wcmd)
                if walker.recover_if_fallen():
                    break
                pos = np.array(walker.robot_pose()[:2])
                yaw = walker.robot_pose()[2]
                dyaw = abs((yaw - last_yaw + np.pi) % (2 * np.pi) - np.pi)
                if np.linalg.norm(pos - last_pos) >= FRAME_INTERVAL or dyaw >= FRAME_YAW:
                    frames.append(walker.render())
                    if len(frames) > 3:
                        frames.pop(0)
                    last_pos = pos
                    last_yaw = yaw
            traj.append(np.array(walker.robot_pose()[:2]))
            if mode == "stop":
                success = True
                break
        if success:
            break

    if not success:
        print("没跑到成功案例")
        return

    ti = cfg["target_idx"]
    tgt = cfg["objects"][ti]
    print(f"成功案例：{cfg['instruction']}  决策步 {len(traj)-1}  终点距目标 "
          f"{np.hypot(traj[-1][0]-tgt[0], traj[-1][1]-tgt[1]):.2f}m")

    # 俯视轨迹图
    traj = np.array(traj)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.add_patch(plt.Rectangle((-8, -6), 16, 12, fill=False, color="gray", lw=2))
    SHAPE_MARKER = {"box": "s", "tetra": "^", "sphere": "o", "cyl": "D"}
    for i in range(4):
        x, y = cfg["objects"][i]
        c = cfg["colors"][i]
        rgb = tuple(v for v in COLORS[c])
        if i == ti:
            ax.scatter(x, y, marker="*", s=400, color=rgb, edgecolors="black", zorder=5, label="目标")
        else:
            ax.scatter(x, y, marker=SHAPE_MARKER[cfg["shapes"][i]], s=180, color=rgb, edgecolors="black", zorder=4)
    ax.plot(traj[:, 0], traj[:, 1], "-o", color="blue", lw=1.5, ms=3, zorder=3, label="轨迹")
    ax.scatter(traj[0, 0], traj[0, 1], marker=">", s=200, color="green", zorder=6, label="起点")
    ax.scatter(traj[-1, 0], traj[-1, 1], marker="x", s=200, color="red", zorder=6, label="终点")
    ax.set_xlim(-8.5, 8.5)
    ax.set_ylim(-6.5, 6.5)
    ax.set_aspect("equal")
    ax.set_title(f"{cfg['instruction']}（终点误差 {np.hypot(traj[-1][0]-tgt[0], traj[-1][1]-tgt[1]):.2f}m）")
    ax.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    map_path = args.out / "trajectory.png"
    plt.savefig(map_path, dpi=120)
    plt.close()
    print(f"轨迹图 -> {map_path}")

    # 关键帧（起手 / 中途 / 终点）
    for name, idx in [("start", 0), ("mid", len(frames) // 2), ("end", -1)]:
        Image.fromarray(frames[idx]).save(args.out / f"frame_{name}.png")
    print(f"关键帧 -> {args.out}/frame_start|mid|end.png")


if __name__ == "__main__":
    main()
