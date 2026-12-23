"""DAgger 采集：跑当前策略闭环，在每个决策点用 A* 专家打标，存成训练格式样本。

两种模式（一个入口）：
  默认（VLM 策略）：用 VLM 走（会走偏），采的是「走偏状态」——治协变量偏移（DAgger 本体）。
  --expert（规则基线）：用 A* 专家路点 + 控制器真走（不走偏），采「朝目标前进」的物理帧
                     ——治 teleport(站立)↔物理(走路) 域差。两者互补。

产出：out_dir/samples.jsonl（覆盖写）+ out_dir/frames/（PNG）。
样本格式与 gen_data 的 samples.jsonl 一致（split="train"、meta.expert=True），可直接喂 train.py 回灌。

运行：
  python source/dagger/collect.py --ckpt model/vlm/sft/ckpt_step1000.pt --out_dir data/dagger_data --n_episodes 20
  python source/dagger/collect.py --expert --out_dir data/dagger_data --n_episodes 30
"""
from __future__ import annotations

import argparse
import pathlib
import json

import numpy as np
from PIL import Image

import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # 入口在子包：source/ 上 sys.path，供包 import

from deploy.nav_walker import NavWalker
from deploy.controller import waypoint_to_command
from data_gen.gen_data import sample_episode, COLORS
from data_gen.planner import GridPlanner
from sft.vlm_policy import load_policy, predict
from dagger.expert import expert_label
from common.paths import DATA_DIR

FRAME_INTERVAL = 0.3       # 采帧间距（位移，米）
FRAME_YAW = 0.4            # 采帧间距（转向，弧度）
STEP_PER_DECISION = 30     # 每个速度指令执行的物理步数（0.01s/步 → 0.3s）


def collect_episode(walker, predict_fn, planner, cfg, out_dir, ep_id, expert_mode, tag):
    """跑一个 episode 并采集样本。expert_mode: True=专家控制 / False=VLM 控制（predict_fn 供 VLM）。

    返回样本列表（expert 打标失败的决策点不采样本，但 VLM 模式仍继续走）。
    """
    objects = [(cfg["objects"][i][0], cfg["objects"][i][1], cfg["shapes"][i],
                COLORS[cfg["colors"][i]]) for i in range(4)]
    walker.reset_episode(objects, cfg["start"])
    frames = [walker.render()]
    for _ in range(2):                                   # 3 帧起手（前进 0.3m 采帧，匹配训练）
        walker.walk_distance(0.3)
        frames.append(walker.render())

    objects_xy = cfg["objects"]                          # 专家打标只需要 (x,y)
    shapes = cfg["shapes"]
    ti = cfg["target_idx"]
    prefix = f"{tag}ex" if expert_mode else tag                # 专家帧带轮次 tag：多轮 DAgger 防同名帧被 merge 跳过
    samples = []
    last_pos = np.array(walker.robot_pose()[:2])
    last_yaw = walker.robot_pose()[2]

    for d in range(80 if expert_mode else 60):
        if expert_mode:                                  # 专家模式：直接专家打标（A* 无解则结束本集）
            expert = expert_label(planner, walker, objects_xy, shapes, ti)
            if expert is None:
                break
            ewps, emode, egoal = expert
            mode = emode
        else:                                            # VLM 模式：策略输出 mode，专家打标当前状态
            _, wp, mode_id = predict_fn(frames[-3:], cfg["instruction"])
            mode = ["move", "search", "stop"][mode_id]
            expert = expert_label(planner, walker, objects_xy, shapes, ti)

        if expert is not None:                           # 存样本（3 帧 + 专家标签）
            ewps, emode, egoal = expert
            fps = []
            for k, f in enumerate(frames[-3:]):
                fn = f"frames/{prefix}{ep_id}_s{d:03d}_t{k}.png"
                Image.fromarray(f).save(out_dir / fn)
                fps.append(fn)
            rx, ry, ryaw = walker.robot_pose()
            meta = {"expert": True}
            if expert_mode:
                meta["physics"] = True                   # 标记物理帧（规则基线采集）
            samples.append({
                "sample_id": f"{prefix}{ep_id}_s{d:03d}",
                "episode_id": f"ex{ep_id}" if expert_mode else f"dg{ep_id}",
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
                "meta": meta,
            })

        if expert_mode:                                  # 控制：专家=始终朝 A* 路点走（无视可见性）
            wp0 = ewps[0] if ewps else {"valid": False}
            control_mode = "stop" if emode == "stop" else "move"
            cmd = waypoint_to_command(wp0, control_mode)
        else:
            wp0 = {"valid": True, "x": wp[0, 0], "y": wp[0, 1], "sin": wp[0, 2], "cos": wp[0, 3]}
            cmd = waypoint_to_command(wp0, mode)
        for si in range(STEP_PER_DECISION):
            if expert_mode or not (mode == "search" and si >= 20):
                wcmd = cmd                               # search 后 1/3 步暂停（VLM 模式）
            else:
                wcmd = [0.0, 0.0, 0.0]
            walker.step(wcmd)
            if walker.recover_if_fallen():               # 摔倒重站后重置 3 帧
                frames = [walker.render() for _ in range(3)]
                last_pos = np.array(walker.robot_pose()[:2])
                last_yaw = walker.robot_pose()[2]
                break
            pos = np.array(walker.robot_pose()[:2])
            yaw = walker.robot_pose()[2]
            dyaw = abs((yaw - last_yaw + np.pi) % (2 * np.pi) - np.pi)
            if (np.linalg.norm(pos - last_pos) >= FRAME_INTERVAL) or (dyaw >= FRAME_YAW):
                frames.append(walker.render())           # 滚动 3 帧缓冲
                if len(frames) > 3:
                    frames.pop(0)
                last_pos = pos
                last_yaw = yaw
        if mode == "stop":
            break
    return samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=pathlib.Path, default=None, help="VLM 策略 ckpt（--expert 模式不需要）")
    ap.add_argument("--expert", action="store_true", help="规则基线采集：A* 专家直接控制真走")
    ap.add_argument("--out_dir", type=pathlib.Path, default=DATA_DIR / "dagger_data")
    ap.add_argument("--n_episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", type=str, default="dg", help="帧/样本前缀（多轮 DAgger 用不同 tag 防覆盖）")
    args = ap.parse_args()

    device = "cuda"
    rng = np.random.default_rng(args.seed)
    planner = GridPlanner()
    walker = NavWalker()

    predict_fn = None
    if not args.expert:                                  # VLM 模式：必须给 ckpt
        if args.ckpt is None:
            raise SystemExit("VLM 模式需要 --ckpt（或加 --expert 用规则基线采集）")
        model, processor = load_policy(args.ckpt, device)
        predict_fn = lambda f, i: predict(model, processor, f, i, device)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "frames").mkdir(exist_ok=True)
    samples_path = args.out_dir / "samples.jsonl"

    total = 0
    with open(samples_path, "w", encoding="utf-8") as f:
        for ep in range(args.n_episodes):
            cfg = sample_episode(rng, planner, max_attempts=200 if args.expert else 50)
            while cfg is None:
                cfg = sample_episode(rng, planner, max_attempts=200 if args.expert else 50)
            samples = collect_episode(walker, predict_fn, planner, cfg, args.out_dir,
                                      f"{ep:03d}", args.expert, args.tag)
            for s in samples:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
            total += len(samples)
            print(f"ep{ep}: 采集 {len(samples)} 样本（累计 {total}）", flush=True)
    print(f"\n完成，共 {total} 个{'物理专家' if args.expert else 'DAgger'}样本 -> {samples_path}")


if __name__ == "__main__":
    main()
