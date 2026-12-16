"""离线评测：在 test 集上算 goal 像素误差 / mode 准确率 / waypoint 误差。

运行：python source/sft/eval_offline.py --samples data/out_50k/samples.jsonl --img_root data/out_50k \
      --ckpt model/vlm/sft_v3/ckpt_step1000.pt --split test --n 500
"""
from __future__ import annotations

import argparse
import pathlib
import numpy as np
import torch
from transformers import AutoProcessor

import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # 入口在子包：source/ 上 sys.path，供包 import

from sft.train import build_model, MODEL_PATH
from sft.dataset import load_samples, MODE2ID
from data_gen.gen_data import WAYPOINT_LOOKAHEAD
from sft.vlm_policy import process_sample

W, H = 512, 384   # 与数据生成一致（gen_data 默认尺寸）


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=pathlib.Path, required=True)
    ap.add_argument("--img_root", type=pathlib.Path, required=True)
    ap.add_argument("--ckpt", type=pathlib.Path, required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--split", type=str, default="test")
    args = ap.parse_args()

    device = "cuda"
    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    samples = load_samples(args.samples)
    split = args.split
    samples = [s for s in samples if s.get("split", "train") == split]   # 按 split 过滤（无字段视为 train）
    samples = samples[: args.n]   # 截取前 n 条

    model = build_model()
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu"), strict=False)   # 热启动（ckpt 只存可训练权重，缺键不报错）
    model.to(device)
    model.eval()   # 评测模式

    goal_errs, mode_correct, wp_errs = [], 0, []
    n_valid_goal = 0
    with torch.no_grad():
        for s in samples:
            inp = process_sample(processor, s, args.img_root, device)   # 样本 → 模型输入张量（已搬设备）
            goal, wp, mode = model(inp["input_ids"], inp["attention_mask"],
                                   inp["pixel_values"], inp["image_grid_thw"],
                                   inp["mm_token_type_ids"])
            # goal 像素误差（有效目标）
            if s["goal"]["valid"]:
                n_valid_goal += 1
                u = goal[0, 0].item() * W   # 反归一化回像素坐标
                v = goal[0, 1].item() * H
                goal_errs.append(abs(u - s["goal"]["u"]) + abs(v - s["goal"]["v"]))   # L1 像素误差
            # mode
            pred = int(torch.argmax(mode[0]).item())   # mode 预测 id
            mode_correct += (pred == MODE2ID[s["mode"]])
            # waypoint 误差（有效路点，x/y 按各自 lookahead 反归一化到米）
            for i, w in enumerate(s["waypoints"]):
                if w["valid"]:
                    dx = (wp[0, i, 0].item() - w["x"]) * WAYPOINT_LOOKAHEAD[i]
                    dy = (wp[0, i, 1].item() - w["y"]) * WAYPOINT_LOOKAHEAD[i]
                    wp_errs.append((dx, dy))

    print(f"{split} 样本 {len(samples)}")
    if goal_errs:
        g = np.array(goal_errs)
        print(f"goal 像素误差（有效 {n_valid_goal}）：median {np.median(g):.1f}px mean {g.mean():.1f}px")
    else:
        print("无有效 goal 样本")
    print(f"mode 准确率：{mode_correct}/{len(samples)} = {mode_correct/len(samples):.3f}")
    if wp_errs:
        wp = np.abs(np.array(wp_errs))
        print(f"waypoint 误差（米）：x median {np.median(wp[:,0]):.3f} y median {np.median(wp[:,1]):.3f}")
    print("mode 分布（真值）：", {m: sum(1 for s in samples if s['mode'] == m) for m in ('move', 'search', 'stop')})


if __name__ == "__main__":
    main()
