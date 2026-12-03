"""ch4 实时观看：在 MuJoCo viewer 里看机器人跑一个成功 VLN episode。

需要本机有显示器（viewer 是 GUI）。运行后 viewer 会弹出，机器人边"思考"（VLM 推理，会停一下）边走向目标。
viewer 里可切相机：左侧 Rendering 面板把 Camera 选到 head（第一视角）或 topdown（俯视）。

运行：python watch_demo.py --ckpt ../ch3/runs/v3/ckpt_step1000.pt
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import math
import time

import numpy as np
import torch
import mujoco
import mujoco.viewer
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
        if not (4.0 <= d <= 7.0):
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
    args = ap.parse_args()

    device = "cuda"
    rng = np.random.default_rng(5)
    planner = GridPlanner()
    walker = NavWalker()
    model, proc = load_policy(args.ckpt, device)

    cfg = sample_episode(rng, planner)
    while cfg is None:
        cfg = sample_episode(rng, planner)

    objects = [(cfg["objects"][i][0], cfg["objects"][i][1], cfg["shapes"][i], COLORS[cfg["colors"][i]]) for i in range(4)]
    walker.reset_episode(objects, cfg["start"])
    print(f"指令：{cfg['instruction']}")
    print("viewer 里 Camera 选 head=第一视角 / topdown=俯视")

    frames = [walker.render()]
    for _ in range(2):
        walk_distance(walker, 0.3)
        frames.append(walker.render())

    last_pos = np.array(walker.robot_pose()[:2])
    last_yaw = walker.robot_pose()[2]
    ti = cfg["target_idx"]
    tgt = cfg["objects"][ti]

    with mujoco.viewer.launch_passive(walker.model, walker.data) as viewer:
        for d in range(TIMEOUT):
            # VLM 推理（这一步 viewer 会停一下，即"机器人思考"）
            wp, mid = predict(model, proc, frames[-3:], cfg["instruction"], device)
            mode = ["move", "search", "stop"][mid]
            print(f"[{d}] mode={mode}", flush=True)
            wp0 = {"valid": True, "x": wp[0, 0], "y": wp[0, 1]}
            cmd = waypoint_to_command(wp0, mode)

            # 执行速度指令，逐物理步 sync viewer（实时看机器人走）
            for si in range(STEP_PER_DECISION):
                wcmd = cmd if not (mode == "search" and si >= 20) else [0.0, 0.0, 0.0]
                walker.step(wcmd)
                if walker.recover_if_fallen():
                    break
                viewer.sync()
                time.sleep(walker.cfg.control_dt)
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
                print(f"到达！终点误差 {np.hypot(walker.robot_pose()[0]-tgt[0], walker.robot_pose()[1]-tgt[1]):.2f}m")
                # 停住后再停留几秒给用户看
                for _ in range(150):
                    viewer.sync()
                    time.sleep(0.01)
                break


if __name__ == "__main__":
    main()
