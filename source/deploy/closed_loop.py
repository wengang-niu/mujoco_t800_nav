"""闭环评测：模型 + 控制器 + NavWalker 在仿真里真走，测成功率 SR。

流程（每个 episode）：
  场景采样（gen_data.sample_episode）→ 摆放 → NavWalker.run_policy 通用闭环
  （3 帧起手 → 模型出路点/mode → 控制器转速度指令 → 物理步进 → 每 0.3m 采帧滚动缓冲
   → 到 stop/超时结束）→ 判成功（stop 且距目标 ≤1m 且无碰撞）。

运行：python source/deploy/closed_loop.py --ckpt model/vlm/dagger/model.pt --n_episodes 16
"""
from __future__ import annotations

import argparse
import pathlib
import math
from collections import Counter

import numpy as np

import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # 入口在子包：source/ 上 sys.path，供包 import

from deploy.nav_walker import NavWalker
from data_gen.gen_data import sample_episode, COLORS
from data_gen.planner import GridPlanner
from sft.vlm_policy import load_policy, predict

TIMEOUT_DECISIONS = 80          # 决策次数上限
SUCCESS_DIST = 1.0              # 成功半径（ObjectNav 1m）


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=pathlib.Path, required=True)
    ap.add_argument("--n_episodes", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_target_dist", type=float, default=0.0, help=">0 时只采近目标（对照测试）")
    args = ap.parse_args()

    device = "cuda"
    rng = np.random.default_rng(args.seed)
    planner = GridPlanner()
    walker = NavWalker()
    model, processor = load_policy(args.ckpt, device)
    predict_fn = lambda frames, instr: predict(model, processor, frames, instr, device)

    # 预热（模型首推较慢），顺便验证采样可用
    cfg = sample_episode(rng, planner, max_target_dist=args.max_target_dist)
    if cfg is None:
        print("采样失败")
        return

    ok = visible = search = 0
    dists = []
    for ep in range(args.n_episodes):
        cfg = sample_episode(rng, planner, max_target_dist=args.max_target_dist)
        while cfg is None:
            cfg = sample_episode(rng, planner, max_target_dist=args.max_target_dist)
        # 摆放场景 + 重置机器人（run_policy 不负责 reset，调用方先做）
        objects = [(cfg["objects"][i][0], cfg["objects"][i][1], cfg["shapes"][i],
                    COLORS[cfg["colors"][i]]) for i in range(4)]
        walker.reset_episode(objects, cfg["start"])
        target_xy = cfg["objects"][cfg["target_idx"]]
        success_stop, dist, mode_seq, timeout, frames = walker.run_policy(
            predict_fn, cfg["instruction"], target_xy, timeout=TIMEOUT_DECISIONS)

        # 碰撞检测：简化为距离判断（撞墙看 |x|>7.8 或 |y|>5.8）
        rx, ry, _ = walker.robot_pose()
        collision = abs(rx) > 7.8 or abs(ry) > 5.8
        success = success_stop and (dist <= SUCCESS_DIST) and (not collision)

        # 初始可见性分组（近似：目标在机器人前方 ±53° ≈ 相机水平半视场）
        dx = cfg["objects"][cfg["target_idx"]][0] - cfg["start"][0]
        dy = cfg["objects"][cfg["target_idx"]][1] - cfg["start"][1]
        ang = abs(math.atan2(dy, dx) - cfg["start"][2])
        vis = (ang < math.radians(53)) or (abs((ang + math.pi) % (2 * math.pi) - math.pi) < math.radians(53))
        if vis:
            visible += 1
        else:
            search += 1

        if success:
            ok += 1
        dists.append(dist)
        print(f"ep{ep} {'✓' if success else '✗'} dist={dist:.2f}m "
              f"modes={dict(Counter(mode_seq))} timeout={timeout} fall_ok")

    print(f"\nSR = {ok}/{args.n_episodes} = {ok/args.n_episodes:.3f}")
    print(f"可见 {visible} / 搜索 {search}")
    print(f"终点误差 median {np.median(dists):.2f}m mean {np.mean(dists):.2f}m")


if __name__ == "__main__":
    main()
