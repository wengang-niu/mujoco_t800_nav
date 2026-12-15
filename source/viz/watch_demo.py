"""实时观看：在 MuJoCo viewer 里看机器人跑一个成功 VLN episode。

需要本机有显示器（viewer 是 GUI）。运行后 viewer 会弹出，机器人边"思考"（VLM 推理，会停一下）边走向目标。
viewer 里可切相机：左侧 Rendering 面板把 Camera 选到 head（第一视角）或 topdown（俯视）。

运行：python source/viz/watch_demo.py --ckpt model/vlm/sft_v3/ckpt_step1000.pt
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import mujoco
import mujoco.viewer

import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # 入口在子包：source/ 上 sys.path，供包 import

from deploy.nav_walker import NavWalker
from data_gen.gen_data import sample_episode, COLORS
from data_gen.planner import GridPlanner
from sft.vlm_policy import load_policy, predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=pathlib.Path, required=True)
    args = ap.parse_args()

    device = "cuda"
    rng = np.random.default_rng(5)
    planner = GridPlanner()
    walker = NavWalker()
    model, proc = load_policy(args.ckpt, device)
    predict_fn = lambda f, i: predict(model, proc, f, i, device)

    cfg = sample_episode(rng, planner, dist_range=(4.0, 7.0), max_attempts=500)   # 较长的成功路径
    while cfg is None:
        cfg = sample_episode(rng, planner, dist_range=(4.0, 7.0), max_attempts=500)

    objects = [(cfg["objects"][i][0], cfg["objects"][i][1], cfg["shapes"][i], COLORS[cfg["colors"][i]])
               for i in range(4)]
    walker.reset_episode(objects, cfg["start"])
    print(f"指令：{cfg['instruction']}")
    print("viewer 里 Camera 选 head=第一视角 / topdown=俯视")

    with mujoco.viewer.launch_passive(walker.model, walker.data) as viewer:
        def step_cb(w, si):                          # 逐物理步同步 viewer（实时看机器人走）
            viewer.sync()
            time.sleep(w.cfg.control_dt)

        success, dist, mode_seq, timeout, frames = walker.run_policy(
            predict_fn, cfg["instruction"], cfg["objects"][cfg["target_idx"]],
            timeout=100, per_step_cb=step_cb)

    if success:
        print(f"到达！终点误差 {dist:.2f}m")
        for _ in range(150):                         # 停住后再停留几秒给用户看
            viewer.sync()
            time.sleep(0.01)


if __name__ == "__main__":
    main()
