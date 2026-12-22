"""录客厅闭环评测视频：第一视角（head 相机）+ 模型预测标注，另抽静态帧供 README。

每帧叠加：指令、mode（move/search/stop）、goal 十字（模型预测像素）、路点投影（蓝圈 1-5）。
输出：out_dir/epXX_OK|FAIL_<dist>.mp4 + out_dir/stills/*.png（每集抽 4 帧）。

运行：python source/viz/record_eval_room.py --ckpt data/runs/dagger_room/model.pt \
      --out_dir data/eval_videos_room --n_episodes 3
"""
from __future__ import annotations

import argparse
import pathlib

import numpy as np
import cv2

import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # 入口在子包：source/ 上 sys.path

from deploy.nav_walker import NavWalker
from data_gen.planner import GridPlanner
from data_gen.gen_data_room import (SCENE, TARGETS, INSTRUCTION_TPL, build_room_grid,
                                    reachable_goal, sample_episode)
from sft.vlm_policy import load_policy, predict
from viz.record_eval_video import draw_overlay
from common.paths import DATA_DIR

RENDER_EVERY = 3        # 每 3 物理步渲 1 帧
FPS = 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=pathlib.Path, required=True)
    ap.add_argument("--out_dir", type=pathlib.Path, default=DATA_DIR / "eval_videos_room")
    ap.add_argument("--n_episodes", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "stills").mkdir(exist_ok=True)

    device = "cuda"
    rng = np.random.default_rng(args.seed)
    grid, xlim, ylim = build_room_grid()
    planner = GridPlanner.from_occupancy(grid, xlim, ylim, res=0.1, inflate=0.5)
    walker = NavWalker(model_path=SCENE, has_objects=False)
    model, proc = load_policy(args.ckpt, device)
    predict_fn = lambda f, i: predict(model, proc, f, i, device)

    for ep in range(args.n_episodes):
        cfg = sample_episode(rng, planner, grid)
        while cfg is None:
            cfg = sample_episode(rng, planner, grid)
        ti, start = cfg
        room, name, tx, ty, th = TARGETS[ti]
        instruction = INSTRUCTION_TPL.format(room=room, name=name)
        goal_xy = reachable_goal(planner, grid, (start[0], start[1]), tx, ty)

        walker.reset_episode([], start)

        video = []
        cur_overlay = (instruction, "move", np.array([0.5, 0.5]), np.zeros((5, 4)))   # 初始占位
        def step_cb(w, si):
            if si % RENDER_EVERY == 0:
                video.append(draw_overlay(w.render(), w, *cur_overlay))
        def decision_cb(w, d, mode, goal, wp):
            nonlocal cur_overlay
            cur_overlay = (instruction, mode, goal, wp)

        success, dist, mode_seq, timeout, frames = walker.run_policy(
            predict_fn, instruction, goal_xy, timeout=80, per_step_cb=step_cb,
            per_decision_cb=decision_cb)

        tag = "OK" if success else "FAIL"
        out = args.out_dir / f"ep{ep:02d}_{tag}_{dist:.2f}m.mp4"
        H, W = video[0].shape[:2]
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        for f in video:
            writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        writer.release()
        # 抽 4 帧存静态图（供 README）
        n = len(video)
        for j, idx in enumerate(np.linspace(0, n - 1, 4).astype(int)):
            cv2.imwrite(str(args.out_dir / "stills" / f"ep{ep:02d}_{tag}_{j}.png"),
                        cv2.cvtColor(video[idx], cv2.COLOR_RGB2BGR))
        print(f"ep{ep}: {'✓' if success else '✗'} {instruction} 终点 {dist:.2f}m -> {out.name}", flush=True)

    print(f"\n完成，视频 -> {args.out_dir}")


if __name__ == "__main__":
    main()
