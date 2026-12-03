"""ch5 DAgger 数据采集：跑当前策略闭环，在每个决策点用 A* 专家打标，存成训练格式样本。

产出：out_dir/samples.jsonl（追加）+ out_dir/frames/（PNG）。
样本格式与 ch2 samples.jsonl 一致（split="dagger"），可直接喂 train_sft_v2 回灌重训。

运行：python collect.py --ckpt ../ch3/runs/v3/ckpt_step1000.pt --out_dir dagger_data --n_episodes 20
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import json
import math

import numpy as np
import torch
from PIL import Image

_src = pathlib.Path(__file__).resolve().parent.parent.parent / "source"
_ch2 = pathlib.Path(__file__).resolve().parent.parent / "ch2"
_ch3 = pathlib.Path(__file__).resolve().parent.parent / "ch3"
_ch4 = pathlib.Path(__file__).resolve().parent.parent / "ch4"
for p in (_src, _ch2, _ch3, _ch4):
    sys.path.insert(0, str(p))

from nav_walker import NavWalker
from controller import waypoint_to_command
from gen_data import sample_objects, sample_start, SHAPES, COLORS, SHAPE_RADIUS, SHAPE_CN, COLOR_CN, INSTRUCTION_TPL
from planner import GridPlanner
from train_sft_v2 import build_model, MODEL_PATH
from transformers import AutoProcessor
from expert import expert_label

FRAME_INTERVAL = 0.3
FRAME_YAW = 0.4
STEP_PER_DECISION = 30
TIMEOUT_DECISIONS = 60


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
        _, wp, mode = model(inp["input_ids"], inp["attention_mask"],
                            inp["pixel_values"], inp["image_grid_thw"], inp["mm_token_type_ids"])
    return wp[0].cpu().numpy(), int(mode[0].argmax().item())


def sample_episode(rng, planner, face_target=True):
    for _ in range(50):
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
        if face_target:
            ang = math.atan2(objects[ti][1] - start[1], objects[ti][0] - start[0])
            yaw = ang + float(rng.uniform(-0.3, 0.3))
        else:
            yaw = float(rng.uniform(-np.pi, np.pi))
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


def collect_episode(walker, predict_fn, planner, cfg, out_dir, ep_id, tag):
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
        wp, mode_id = predict_fn(frames[-3:], cfg["instruction"])
        mode = ["move", "search", "stop"][mode_id]

        # 专家打标（当前状态）
        expert = expert_label(planner, walker, objects_xy, shapes, ti)
        if expert is not None:
            ewps, emode, egoal = expert
            # 保存 3 帧 + 样本
            fps = []
            for k, f in enumerate(frames[-3:]):
                fn = f"frames/{tag}{ep_id}_s{d:03d}_t{k}.png"
                Image.fromarray(f).save(out_dir / fn)
                fps.append(fn)
            rx, ry, ryaw = walker.robot_pose()
            samples.append({
                "sample_id": f"{tag}{ep_id}_s{d:03d}",
                "episode_id": f"dg{ep_id}",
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
                "meta": {"expert": True},
            })

        # 控制器 + 物理
        wp0 = {"valid": True, "x": wp[0, 0], "y": wp[0, 1], "sin": wp[0, 2], "cos": wp[0, 3]}
        cmd = waypoint_to_command(wp0, mode)
        for si in range(STEP_PER_DECISION):
            wcmd = cmd if not (mode == "search" and si >= 20) else [0.0, 0.0, 0.0]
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
    ap.add_argument("--ckpt", type=pathlib.Path, required=True)
    ap.add_argument("--out_dir", type=pathlib.Path, default=pathlib.Path(__file__).parent / "dagger_data")
    ap.add_argument("--n_episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", type=str, default="dg", help="帧/样本前缀（多轮 DAgger 用不同 tag 防覆盖）")
    args = ap.parse_args()

    device = "cuda"
    rng = np.random.default_rng(args.seed)
    planner = GridPlanner()
    walker = NavWalker()
    model, processor = load_policy(args.ckpt, device)
    predict_fn = lambda f, i: predict(model, processor, f, i, device)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "frames").mkdir(exist_ok=True)
    samples_path = args.out_dir / "samples.jsonl"

    total = 0
    with open(samples_path, "w", encoding="utf-8") as f:
        for ep in range(args.n_episodes):
            cfg = sample_episode(rng, planner)
            while cfg is None:
                cfg = sample_episode(rng, planner)
            samples = collect_episode(walker, predict_fn, planner, cfg, args.out_dir, f"{ep:03d}", args.tag)
            for s in samples:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
            total += len(samples)
            print(f"ep{ep}: 采集 {len(samples)} 样本（累计 {total}）", flush=True)
    print(f"\n完成，共 {total} 个 DAgger 样本 -> {samples_path}")


if __name__ == "__main__":
    main()
