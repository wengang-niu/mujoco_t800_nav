"""ch4 录视频：跑一个较长的成功 episode，用俯视相机录成 mp4。

运行：python record_video.py --ckpt ../ch3/runs/v3/ckpt_step1000.pt --out /tmp/viz_success/video.mp4
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import math

import numpy as np
import torch
import cv2
from PIL import Image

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

STEP_PER_DECISION = 30
TIMEOUT = 100
FPS = 30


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
        if not (4.0 <= d <= 7.0):  # 较长的成功路径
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


def render_topdown(walker):
    walker.renderer.update_scene(walker.data, camera="topdown")
    img = walker.renderer.render()
    return img  # (H, W, 3) RGB


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("/tmp/viz_success/video.mp4"))
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    device = "cuda"
    rng = np.random.default_rng(3)
    planner = GridPlanner()
    walker = NavWalker()
    model, proc = load_policy(args.ckpt, device)

    for _ in range(100):
        cfg = sample_episode(rng, planner)
        if cfg is None:
            continue
        objects = [(cfg["objects"][i][0], cfg["objects"][i][1], cfg["shapes"][i], COLORS[cfg["colors"][i]]) for i in range(4)]
        walker.reset_episode(objects, cfg["start"])
        frames = [walker.render()]
        for _ in range(2):
            walk_distance(walker, 0.3)
            frames.append(walker.render())

        video_frames = [render_topdown(walker)]
        last_pos = np.array(walker.robot_pose()[:2])
        last_yaw = walker.robot_pose()[2]
        success = False
        ti = cfg["target_idx"]
        tgt = cfg["objects"][ti]

        for d in range(TIMEOUT):
            wp, mid = predict(model, proc, frames[-3:], cfg["instruction"], device)
            mode = ["move", "search", "stop"][mid]
            wp0 = {"valid": True, "x": wp[0, 0], "y": wp[0, 1]}
            cmd = waypoint_to_command(wp0, mode)
            for si in range(STEP_PER_DECISION):
                wcmd = cmd if not (mode == "search" and si >= 20) else [0.0, 0.0, 0.0]
                walker.step(wcmd)
                if walker.recover_if_fallen():
                    break
                video_frames.append(render_topdown(walker))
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
        if success:
            break

    if not success:
        print("没跑到成功案例")
        return

    # 写 mp4
    H, W = video_frames[0].shape[:2]
    writer = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for f in video_frames:
        writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    writer.release()

    end = np.array(walker.robot_pose()[:2])
    print(f"成功案例：{cfg['instruction']}  决策 {d} 步  终点误差 "
          f"{np.hypot(end[0]-tgt[0], end[1]-tgt[1]):.2f}m")
    print(f"视频 {len(video_frames)} 帧 @{FPS}fps = {len(video_frames)/FPS:.1f}s -> {args.out}")


if __name__ == "__main__":
    main()
