"""房间样本标注预览：抽 N 个样本，把标签画在帧上供人工检查。

绘制内容：指令（顶部）、mode+距离+目标名（按 mode 着色）、goal 像素红十字（标签 u,v）、
5 个路点投影（世界点→头相机像素，编号圆点；无效路点不画）。
路点投影需要加载场景还原机器人位姿，故用 NavEnv 逐样本 set_robot + project。

运行：python source/viz/preview_room.py --samples data/out_living/samples.jsonl \
      --img_root data/out_living --out data/out_living/preview --n 30
"""
from __future__ import annotations

import argparse
import pathlib

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # 入口在子包：source/ 上 sys.path

from common.paths import FONT_PATH, DATA_DIR
from data_gen.vln_env import NavEnv
from data_gen.gen_data import WAYPOINT_LOOKAHEAD
from data_gen.gen_data_room import SCENE
from sft.dataset import MODE_COLORS, load_samples

CROSS = 10          # goal 十字半长（像素）


def draw_sample(env, s, img_root, out, idx, font):
    """把一个样本的标签画到其最后一帧上。"""
    img = Image.open(img_root / s["frames"][-1]).convert("RGB")
    dr = ImageDraw.Draw(img)

    # 还原机器人位姿（路点投影需要相机外参）
    rw = s["robot_world"]
    env.set_robot(rw["x"], rw["y"], rw["yaw"])
    env.forward()

    # 顶部横幅：指令 + mode/距离
    mode = s["mode"]
    color = MODE_COLORS[mode]
    tgt = s["target"]
    text = f'{s["instruction"]}  [mode={mode} dist={s["meta"]["dist_to_goal"]:.2f}m]'
    dr.rectangle([0, 0, img.width, 34], fill=(0, 0, 0))
    dr.text((8, 8), text, fill=color + (255,), font=font)

    # goal 红十字（标签 u,v）
    g = s["goal"]
    if g["valid"]:
        u, v = g["u"], g["v"]
        dr.line([(u - CROSS, v), (u + CROSS, v)], fill=(255, 0, 0), width=3)
        dr.line([(u, v - CROSS), (u, v + CROSS)], fill=(255, 0, 0), width=3)

    # 路点：机器人相对 SE(2) → 世界 → 头相机投影
    yaw = rw["yaw"]
    for i, wp in enumerate(s["waypoints"]):
        if not wp["valid"]:
            continue
        d = WAYPOINT_LOOKAHEAD[i]
        wx = rw["x"] + (wp["x"] * d * np.cos(yaw) - wp["y"] * d * np.sin(yaw))
        wy = rw["y"] + (wp["x"] * d * np.sin(yaw) + wp["y"] * d * np.cos(yaw))
        uv = env.project(np.array([wx, wy, 0.0]))
        if uv is None:
            continue
        u, v = uv
        if not (0 <= u < img.width and 0 <= v < img.height):
            continue
        dr.ellipse([u - 5, v - 5, u + 5, v + 5], outline=(0, 200, 255), width=2)
        dr.text((u + 7, v - 6), str(i), fill=(0, 200, 255), font=font)

    img.save(out / f"sample_{idx:03d}_{s['sample_id']}.png")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=pathlib.Path, default=DATA_DIR / "out_living" / "samples.jsonl")
    ap.add_argument("--img_root", type=pathlib.Path, default=None)
    ap.add_argument("--out", type=pathlib.Path, default=None)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    img_root = args.img_root or args.samples.parent
    out = args.out or args.samples.parent / "preview"
    out.mkdir(parents=True, exist_ok=True)

    samples = load_samples(args.samples)
    # 按 mode 分层抽样（move/search/stop 均衡）
    by_mode = {"move": [], "search": [], "stop": []}
    for s in samples:
        by_mode.get(s["mode"], by_mode["move"]).append(s)
    per = max(1, args.n // 3)
    picked = []
    for mode in ["move", "search", "stop"]:
        pool = by_mode[mode]
        if pool:
            idxs = np.random.default_rng(args.seed).choice(len(pool), size=min(per, len(pool)), replace=False)
            picked.extend(pool[i] for i in idxs)

    env = NavEnv(scene_path=SCENE, has_objects=False)
    font = ImageFont.truetype(FONT_PATH, 14)
    for i, s in enumerate(picked):
        draw_sample(env, s, img_root, out, i, font)
    print(f"已生成 {len(picked)} 张标注预览 -> {out}")


if __name__ == "__main__":
    main()
