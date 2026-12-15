"""录视频：跑一个较长的成功 episode（目标距离 4~7m），用俯视相机录成 mp4。

运行：python source/viz/record_video.py --ckpt model/vlm/sft_v3/ckpt_step1000.pt --out data/viz_success/video.mp4
"""
from __future__ import annotations

import argparse
import pathlib

import numpy as np
import cv2

import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # 入口在子包：source/ 上 sys.path，供包 import

from deploy.nav_walker import NavWalker
from data_gen.gen_data import sample_episode, COLORS
from data_gen.planner import GridPlanner
from sft.vlm_policy import load_policy, predict
from common.paths import DATA_DIR

FPS = 30


def render_topdown(walker):
    """俯视相机渲染（录视频用）。"""
    walker.renderer.update_scene(walker.data, camera="topdown")
    return walker.renderer.render()   # (H, W, 3) RGB


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, default=DATA_DIR / "viz_success" / "video.mp4")
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    device = "cuda"
    rng = np.random.default_rng(3)
    planner = GridPlanner()
    walker = NavWalker()
    model, proc = load_policy(args.ckpt, device)
    predict_fn = lambda f, i: predict(model, proc, f, i, device)

    success = False
    for _ in range(100):                        # 循环采样直到跑出成功案例
        cfg = sample_episode(rng, planner, dist_range=(4.0, 7.0), max_attempts=500)   # 较长的成功路径
        if cfg is None:
            continue
        objects = [(cfg["objects"][i][0], cfg["objects"][i][1], cfg["shapes"][i], COLORS[cfg["colors"][i]])
                   for i in range(4)]
        walker.reset_episode(objects, cfg["start"])
        ti = cfg["target_idx"]
        tgt = cfg["objects"][ti]

        video_frames = []
        def step_cb(w, _):                     # 每物理步俯视录一帧
            video_frames.append(render_topdown(w))

        success, dist, mode_seq, timeout, frames = walker.run_policy(
            predict_fn, cfg["instruction"], tgt, timeout=100, per_step_cb=step_cb)
        if success:
            break

    if not success:
        print("没跑到成功案例")
        return

    H, W = video_frames[0].shape[:2]           # 写 mp4（mp4v 编码）
    writer = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for f in video_frames:
        writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    writer.release()

    print(f"成功案例：{cfg['instruction']}  决策 {len(mode_seq)} 步  终点误差 {dist:.2f}m")
    print(f"视频 {len(video_frames)} 帧 @{FPS}fps = {len(video_frames)/FPS:.1f}s -> {args.out}")


if __name__ == "__main__":
    main()
