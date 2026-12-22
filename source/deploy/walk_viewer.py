"""交互式行走：viewer 键盘控制速度指令 → MNN 策略 → PD → 物理步进。

键位（按下即切换该模式，松开不停止；空格急停，R 复位）：
  上 前进 0.35m/s / 下 后退 0.2m/s / 左 左转 +0.9rad/s / 右 右转 -0.9rad/s
运行：python source/deploy/walk_viewer.py --xml mujoco/nav/sage_walk/sage_walk.xml --base_pos 0 0
      （--xml 缺省用 nav.xml；--base_pos 缺省用 cfg.base_pos）
"""
from __future__ import annotations

import argparse
import dataclasses
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # 入口在子包：source/ 上 sys.path，供包 import

import numpy as np
from mujoco import viewer

from common.config import Config, load_config
from common.paths import NAV_XML, ROOT
from deploy.walker import Walker

UP, DOWN, LEFT, RIGHT, SPACE, R = 265, 264, 263, 262, 32, 82   # GLFW 键码：方向键/空格/R

# 各模式的速度指令 [vx, vy, yaw_rate]（单位 m/s、rad/s，+yaw=向左转，与 controller.py 同口径）
MODES = {
    UP: [0.35, 0.0, 0.0], DOWN: [-0.2, 0.0, 0.0],
    LEFT: [0.0, 0.0, 0.9], RIGHT: [0.0, 0.0, -0.9],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", type=pathlib.Path, default=NAV_XML)   # 场景 XML（含机器人）
    ap.add_argument("--cfg", type=pathlib.Path, default=ROOT / "mujoco" / "t800.yaml")   # 机器人配置
    ap.add_argument("--base_pos", nargs=2, type=float, default=None,
                    help="出生点 x y（缺省用 cfg.base_pos；SAGE 场景用 --base_pos 0 0，转换器约定出生点=原点）")
    args = ap.parse_args()

    cfg: Config = load_config(args.cfg)
    if args.base_pos is not None:
        cfg = dataclasses.replace(cfg, base_pos=np.asarray(args.base_pos, dtype=np.float64))
    cfg = dataclasses.replace(cfg, model_path=args.xml.resolve())   # Walker 用自己的加载路径；必须绝对路径（相对路径 mesh 解析有坑）
    walker = Walker(cfg)

    state = {"cmd": [0.0, 0.0, 0.0]}

    def key_cb(key):
        if key == SPACE:
            state["cmd"] = [0.0, 0.0, 0.0]
        elif key == R:
            walker.reset()
            state["cmd"] = [0.0, 0.0, 0.0]
        elif key in MODES:
            state["cmd"] = MODES[key]
        print(f"cmd={state['cmd']}", flush=True)

    handle = viewer.launch_passive(walker.model, walker.data, key_callback=key_cb)   # 非阻塞：viewer 后台线程，返回句柄
    period = cfg.frame_skip * cfg.timestep if hasattr(cfg, "timestep") else 0.03
    while handle.is_running():
        walker.step(state["cmd"])          # 一个控制周期：观测→策略→PD→物理×N
        handle.sync()
        time.sleep(period)                 # 实时节拍（一个控制周期睡一次）


if __name__ == "__main__":
    main()
