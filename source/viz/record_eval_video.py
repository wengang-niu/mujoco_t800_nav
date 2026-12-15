"""录评测视频：16 个 episode 第一视角（head 相机）视频，叠加模型预测标注。

每帧叠加：指令、mode（move/search/stop）、goal 十字（模型预测像素）、waypoint 投影（蓝点+编号）。
输出：out_dir/epXX.mp4（每 episode 一个），文件名带成功/失败。

运行：python source/viz/record_eval_video.py --ckpt model/vlm/dagger/model.pt --out_dir data/eval_videos
"""
from __future__ import annotations

import argparse
import pathlib

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # 入口在子包：source/ 上 sys.path，供包 import

from deploy.nav_walker import NavWalker
from data_gen.gen_data import sample_episode, rel_to_world, WAYPOINT_LOOKAHEAD, COLORS
from data_gen.planner import GridPlanner
from sft.vlm_policy import load_policy, predict
from sft.dataset import MODE_COLORS
from common.paths import FONT_PATH, DATA_DIR

RENDER_EVERY = 3        # 每 3 物理步渲 1 帧
FPS = 30
FONT = ImageFont.truetype(FONT_PATH, 16, index=2)   # 中文字体（缺字体会抛异常，本机已装）


def draw_overlay(img, walker, instr, mode, goal, wp):
    """在渲染帧上叠加标注：指令+mode、goal 十字、waypoint 投影（蓝点+编号）。返回 numpy 帧。"""
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 512, 52], fill=(0, 0, 0))                     # 顶栏黑底
    d.text((10, 8), f"{instr}  [{mode}]", font=FONT, fill=MODE_COLORS[mode])

    gu, gv = goal[0] * 512, goal[1] * 384                            # goal 十字（模型预测像素）
    if 0 <= gu < 512 and 0 <= gv < 384:
        d.line([gu - 8, gv, gu + 8, gv], fill=(255, 0, 0), width=2)
        d.line([gu, gv - 8, gu, gv + 8], fill=(255, 0, 0), width=2)

    rx, ry, ryaw = walker.robot_pose()                               # waypoint 投影（只画前方有效点）
    for i in range(5):
        if wp[i, 0] <= 0.0:                                          # x>0 即路点在机器人前方
            continue
        xr = wp[i, 0] * WAYPOINT_LOOKAHEAD[i]                        # 反归一化回米制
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
    ap.add_argument("--out_dir", type=pathlib.Path, default=DATA_DIR / "eval_videos")
    ap.add_argument("--n_episodes", type=int, default=16)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda"
    rng = np.random.default_rng(0)   # 与 closed_loop 评测同 seed，复现 16 例
    planner = GridPlanner()
    walker = NavWalker()
    model, proc = load_policy(args.ckpt, device)
    predict_fn = lambda f, i: predict(model, proc, f, i, device)

    for ep in range(args.n_episodes):
        cfg = sample_episode(rng, planner, max_attempts=500)
        while cfg is None:
            cfg = sample_episode(rng, planner, max_attempts=500)
        objects = [(cfg["objects"][i][0], cfg["objects"][i][1], cfg["shapes"][i], COLORS[cfg["colors"][i]])
                   for i in range(4)]
        walker.reset_episode(objects, cfg["start"])
        ti = cfg["target_idx"]
        tgt = cfg["objects"][ti]

        video = []
        cur_overlay = (cfg["instruction"], "move", np.array([0.5, 0.5]), np.zeros((5, 4)))   # 初始占位
        def step_cb(w, si):                                    # 每物理步：按 RENDER_EVERY 抽帧
            if si % RENDER_EVERY == 0:
                video.append(draw_overlay(w.render(), w, *cur_overlay))
        def decision_cb(w, d, mode, goal, wp):                 # 每决策：更新标注内容
            nonlocal cur_overlay
            cur_overlay = (cfg["instruction"], mode, goal, wp)

        success, dist, mode_seq, timeout, frames = walker.run_policy(
            predict_fn, cfg["instruction"], tgt, timeout=80, per_step_cb=step_cb,
            per_decision_cb=decision_cb)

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
