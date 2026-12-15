"""可视化：跑一个成功 episode（目标距离 ≤6m），画俯视轨迹图 + 关键帧。

运行：python source/viz/visualize.py --ckpt model/vlm/sft_v3/ckpt_step1000.pt --out data/viz_success
"""
from __future__ import annotations

import argparse
import pathlib

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
fm.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams["font.family"] = "Noto Sans CJK SC"
plt.rcParams["axes.unicode_minus"] = False

import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # 入口在子包：source/ 上 sys.path，供包 import

from deploy.nav_walker import NavWalker
from data_gen.gen_data import sample_episode, COLORS
from data_gen.planner import GridPlanner
from sft.vlm_policy import load_policy, predict
from common.paths import DATA_DIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, default=DATA_DIR / "viz_success")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    device = "cuda"
    rng = np.random.default_rng(1)
    planner = GridPlanner()
    walker = NavWalker()
    model, proc = load_policy(args.ckpt, device)
    predict_fn = lambda f, i: predict(model, proc, f, i, device)

    success = False
    for _ in range(50):                              # 循环采样直到跑出成功案例
        cfg = sample_episode(rng, planner, dist_range=(0.0, 6.0), max_attempts=500)   # 近目标好朝向
        if cfg is None:
            continue
        objects = [(cfg["objects"][i][0], cfg["objects"][i][1], cfg["shapes"][i], COLORS[cfg["colors"][i]])
                   for i in range(4)]
        walker.reset_episode(objects, cfg["start"])

        traj = [np.array(cfg["start"][:2])]
        def decision_cb(w, *_):                      # 每决策记一个轨迹点
            traj.append(np.array(w.robot_pose()[:2]))

        success, dist, mode_seq, timeout, frames = walker.run_policy(
            predict_fn, cfg["instruction"], cfg["objects"][cfg["target_idx"]],
            timeout=80, per_decision_cb=decision_cb)
        if success:
            break

    if not success:
        print("没跑到成功案例")
        return

    ti = cfg["target_idx"]
    print(f"成功案例：{cfg['instruction']}  决策步 {len(traj)-1}  终点距目标 {dist:.2f}m")

    # 俯视轨迹图：场地框 + 4 物体（形状/颜色标记）+ 轨迹 + 起终点
    traj = np.array(traj)
    _, ax = plt.subplots(figsize=(7, 5.5))
    ax.add_patch(plt.Rectangle((-8, -6), 16, 12, fill=False, color="gray", lw=2))
    SHAPE_MARKER = {"box": "s", "tetra": "^", "sphere": "o", "cyl": "D"}
    for i in range(4):
        x, y = cfg["objects"][i]
        rgb = tuple(v for v in COLORS[cfg["colors"][i]])
        if i == ti:
            ax.scatter(x, y, marker="*", s=400, color=rgb, edgecolors="black", zorder=5, label="目标")
        else:
            ax.scatter(x, y, marker=SHAPE_MARKER[cfg["shapes"][i]], s=180, color=rgb,
                       edgecolors="black", zorder=4)
    ax.plot(traj[:, 0], traj[:, 1], "-o", color="blue", lw=1.5, ms=3, zorder=3, label="轨迹")
    ax.scatter(traj[0, 0], traj[0, 1], marker=">", s=200, color="green", zorder=6, label="起点")
    ax.scatter(traj[-1, 0], traj[-1, 1], marker="x", s=200, color="red", zorder=6, label="终点")
    ax.set_xlim(-8.5, 8.5)
    ax.set_ylim(-6.5, 6.5)
    ax.set_aspect("equal")
    ax.set_title(f"{cfg['instruction']}（终点误差 {dist:.2f}m）")
    ax.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    map_path = args.out / "trajectory.png"
    plt.savefig(map_path, dpi=120)
    plt.close()
    print(f"轨迹图 -> {map_path}")

    for name, idx in [("start", 0), ("mid", len(frames) // 2), ("end", -1)]:   # 关键帧
        Image.fromarray(frames[idx]).save(args.out / f"frame_{name}.png")
    print(f"关键帧 -> {args.out}/frame_start|mid|end.png")


if __name__ == "__main__":
    main()
