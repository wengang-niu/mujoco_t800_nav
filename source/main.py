"""T800 遥控行走 demo 入口。

用 viewer 按键回调实时改写三维指令 command=[vx, vy, yaw_rate]，
实现 ↑/↓ 前进后退、←/→ 左右转向。

运行：
    python source/main.py   # 打开 viewer 遥控
"""
from __future__ import annotations

import argparse
import pathlib
import time

import mujoco
import mujoco.viewer  # 需显式导入，否则 mujoco.viewer 不存在

from config import load_config
from walker import Walker

# GLFW 键码（MuJoCo viewer 的 key_callback 传入的即 GLFW 键码）
KEY_RIGHT, KEY_LEFT, KEY_DOWN, KEY_UP, KEY_SPACE = 262, 263, 264, 265, 32


def main():
    parser = argparse.ArgumentParser(description="T800 遥控行走")
    parser.add_argument("--config", type=pathlib.Path, default=None,
                        help="配置文件路径，默认 config/t800.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    w = Walker(cfg)

    cmd = [0.0, 0.0, 0.0]  # [vx 前后, vy 侧移(未绑定按键), yaw_rate 转向]
    step = cfg.cmd_step
    vx_lo, vx_hi = -cfg.vx_limit, cfg.vx_limit
    yaw_lo, yaw_hi = -cfg.yaw_limit, cfg.yaw_limit

    def key_cb(keycode: int):
        nonlocal cmd
        if keycode == KEY_UP:        # ↑ 前进
            cmd[0] = min(cmd[0] + step, vx_hi)
        elif keycode == KEY_DOWN:    # ↓ 后退
            cmd[0] = max(cmd[0] - step, vx_lo)
        elif keycode == KEY_LEFT:    # ← 左转
            cmd[2] = min(cmd[2] + step, yaw_hi)
        elif keycode == KEY_RIGHT:   # → 右转
            cmd[2] = max(cmd[2] - step, yaw_lo)
        elif keycode == KEY_SPACE:   # 空格停止
            cmd = [0.0, 0.0, 0.0]
        print(f"command = [{cmd[0]:+.2f}, {cmd[1]:+.2f}, {cmd[2]:+.2f}]")

    with mujoco.viewer.launch_passive(w.model, w.data, key_callback=key_cb) as viewer:
        while viewer.is_running():
            w.step(command=cmd)
            viewer.sync()
            time.sleep(cfg.control_dt)


if __name__ == "__main__":
    main()
