"""ch4 录评测视频：16 个 episode 第一视角（head 相机）视频，叠加模型预测标注。

每帧叠加：指令、mode（move/search/stop）、goal 十字（模型预测像素）、waypoint 投影（蓝点+编号）。
输出：out_dir/epXX.mp4（每 episode 一个），文件名带成功/失败。

运行：python record_eval_video.py --ckpt ../ch3/runs/dagger_v1/model.pt --out_dir /tmp/eval_videos
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import math

import numpy as np
import torch
import cv2
from PIL import Image, ImageDraw, ImageFont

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

WAYPOINT_LOOKAHEAD = [0.6, 1.2, 1.8, 2.4, 3.0]
STEP_PER_DECISION = 30
TIMEOUT = 80
RENDER_EVERY = 3        # 每 3 物理步渲 1 帧
FPS = 30
FONT = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 16, index=2)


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
        goal, wp, mode = model(inp["input_ids"], inp["attention_mask"],
                               inp["pixel_values"], inp["image_grid_thw"], inp["mm_token_type_ids"])
    return goal[0].cpu().numpy(), wp[0].cpu().numpy(), int(mode[0].argmax().item())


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


def rel_to_world(rx, ry, yaw, xr, yr):
    c, s = np.cos(yaw), np.sin(yaw)
    return rx + c * xr - s * yr, ry + s * xr + c * yr


def draw_overlay(img, walker, instr, mode, goal, wp):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    # 指令 + mode
    mcolor = {"stop": (0, 230, 0), "search": (255, 170, 0), "move": (110, 170, 255)}[mode]
    d.rectangle([0, 0, 512, 52], fill=(0, 0, 0))
    d.text((10, 8), f"{instr}  [{mode}]", font=FONT, fill=mcolor)

    # goal 十字（模型预测像素）
    gu, gv = goal[0] * 512, goal[1] * 384
    if 0 <= gu < 512 and 0 <= gv < 384:
        d.line([gu - 8, gv, gu + 8, gv], fill=(255, 0, 0), width=2)
        d.line([gu, gv - 8, gu, gv + 8], fill=(255, 0, 0), width=2)

    # waypoint 投影（只画有效：x>0 即路点在机器人前方；x<=0 表示身后/无效，跳过）
    rx, ry, ryaw = walker.robot_pose()
    for i in range(5):
        if wp[i, 0] <= 0.0:
            continue
        xr = wp[i, 0] * WAYPOINT_LOOKAHEAD[i]
        yr = wp[i, 1] * WAYPOINT_LOOKAHEAD[i]
        wx, wy = rel_to_world(rx, ry, ryaw, xr, yr)
        p = walker.project(np.array([wx, wy, 0.15]))
        if p is not None and 0 <= p[0] < 512 and 0 <= p[1] < 384:
            d.ellipse([p[0] - 4, p[1] - 4, p[0] + 4, p[1] + 4], outline=(0, 0, 255), width=2)
            d.text((p[0] + 6, p[1] - 6), str(i + 1), font=FONT, fill=(120, 170, 255))
    return np.array(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=pathlib.Path, required=True)
    ap.add_argument("--out_dir", type=pathlib.Path, default=pathlib.Path("/tmp/eval_videos"))
    ap.add_argument("--n_episodes", type=int, default=16)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda"
    rng = np.random.default_rng(0)   # 与 closed_loop 评测同 seed，复现 16 例
    planner = GridPlanner()
    walker = NavWalker()
    model, proc = load_policy(args.ckpt, device)

    for ep in range(args.n_episodes):
        cfg = sample_episode(rng, planner)
        while cfg is None:
            cfg = sample_episode(rng, planner)
        objects = [(cfg["objects"][i][0], cfg["objects"][i][1], cfg["shapes"][i], COLORS[cfg["colors"][i]]) for i in range(4)]
        walker.reset_episode(objects, cfg["start"])
        frames = [walker.render()]
        for _ in range(2):
            walk_distance(walker, 0.3)
            frames.append(walker.render())

        ti = cfg["target_idx"]
        tgt = cfg["objects"][ti]
        video = []
        last_pos = np.array(walker.robot_pose()[:2])
        last_yaw = walker.robot_pose()[2]
        success = False
        cur_overlay = (cfg["instruction"], "move", np.array([0.5, 0.5]), np.zeros((5, 4)))

        for d in range(TIMEOUT):
            goal, wp, mid = predict(model, proc, frames[-3:], cfg["instruction"], device)
            mode = ["move", "search", "stop"][mid]
            cur_overlay = (cfg["instruction"], mode, goal, wp)
            wp0 = {"valid": True, "x": wp[0, 0], "y": wp[0, 1]}
            cmd = waypoint_to_command(wp0, mode)
            for si in range(STEP_PER_DECISION):
                wcmd = cmd if not (mode == "search" and si >= 20) else [0.0, 0.0, 0.0]
                walker.step(wcmd)
                if walker.recover_if_fallen():
                    break
                if si % RENDER_EVERY == 0:
                    video.append(draw_overlay(walker.render(), walker, *cur_overlay))
                pos = np.array(walker.robot_pose()[:2])
                yaw = walker.robot_pose()[2]
                dyaw = abs((yaw - last_yaw + np.pi) % (2 * np.pi) - np.pi)
                if np.linalg.norm(pos - last_pos) >= 0.3 or dyaw >= 0.4:
                    frames.append(walker.render())
                    if len(frames) > 3:
                        frames.pop(0)
                    last_pos = pos
                    last_yaw = yaw
            if mode == "stop":
                success = True
                break

        end = np.array(walker.robot_pose()[:2])
        dist = float(np.hypot(end[0] - tgt[0], end[1] - tgt[1]))
        tag = "OK" if success else "FAIL"
        out = args.out_dir / f"ep{ep:02d}_{tag}_{dist:.2f}m.mp4"
        H, W = video[0].shape[:2]
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        for f in video:
            writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        writer.release()
        print(f"ep{ep}: {'✓' if success else '✗'} {cfg['instruction']} 终点 {dist:.2f}m -> {out.name}", flush=True)

    print(f"\n完成，视频 -> {args.out_dir}")


if __name__ == "__main__":
    main()
