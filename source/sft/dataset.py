"""数据加载：samples.jsonl → 模型输入（3 帧 + 指令）与标签（goal/waypoint/mode）。

- goal 归一化到 [0,1]（u/W, v/H）；waypoint 5×(x,y,sin,cos) 带 valid 掩码；mode 三分类 int。
- 按 episode 划分 train/val（同一 episode 的相邻帧轨迹不分到两边，防泄漏）。
"""
from __future__ import annotations

import json
import pathlib
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

from data_gen.gen_data import WAYPOINT_LOOKAHEAD

MODE2ID = {"move": 0, "search": 1, "stop": 2}
ID2MODE = {v: k for k, v in MODE2ID.items()}
N_WP = len(WAYPOINT_LOOKAHEAD)                       # 路点数（与 gen_data 常量单一来源）
# mode 的展示色（可视化/录屏共用）：stop 绿 / search 橙 / move 蓝
MODE_COLORS = {"stop": (0, 230, 0), "search": (255, 170, 0), "move": (110, 170, 255)}


def load_samples(path):   # 逐行解析 samples.jsonl → list[dict]
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]   # 跳过空行


def split_episodes(samples, val_ratio=0.2, seed=0):
    """按 episode_id 切分（episode 内轨迹保持整体）。用于无 split 字段的旧数据。"""
    rng = np.random.default_rng(seed)
    eps = sorted({s["episode_id"] for s in samples})
    rng.shuffle(eps)
    n_val = max(1, int(len(eps) * val_ratio))
    val_eps = set(eps[:n_val])
    train, val = [], []
    for s in samples:
        (val if s["episode_id"] in val_eps else train).append(s)
    return train, val


def split_by_field(samples):
    """按 samples.jsonl 的 split 字段（train/val/test）划分；字段缺失时回退随机切。"""
    if any("split" in s for s in samples):
        train = [s for s in samples if s.get("split") == "train"]
        val = [s for s in samples if s.get("split") == "val"]
        return train, val
    return split_episodes(samples)


class VLNDataset(Dataset):
    def __init__(self, samples, processor, img_root, W=512, H=384):
        self.samples = samples
        self.processor = processor
        self.img_root = pathlib.Path(img_root)
        self.W, self.H = W, H

    def __len__(self):   # 样本数
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]   # 第 idx 条样本
        imgs = [Image.open(self.img_root / f).convert("RGB") for f in s["frames"]]   # 3 帧历史（相对 img_root）
        msgs = [{"role": "user", "content":
                 [{"type": "image", "image": im} for im in imgs] +
                 [{"type": "text", "text": s["instruction"]}]}]   # 3 帧图 + 指令（模板所需消息格式）
        text = self.processor.apply_chat_template(msgs, tokenize=False,
                                                  add_generation_prompt=False)
        inp = self.processor(text=[text], images=imgs, return_tensors="pt")   # 模板+编码 → 模型输入张量

        g = s["goal"]   # 目标物体标注
        goal = torch.tensor([g["u"] / self.W, g["v"] / self.H]) if g["valid"] else torch.zeros(2)   # 归一化 (u/W, v/H)；无效置 0
        goal_mask = torch.tensor(1.0 if g["valid"] else 0.0)   # 有效目标掩码

        wps = torch.zeros(N_WP, 4)   # 路点缓存 (x,y,sin,cos)
        wp_mask = torch.zeros(N_WP)   # 有效路点掩码
        for i, w in enumerate(s["waypoints"]):
            if w["valid"]:
                wps[i] = torch.tensor([w["x"], w["y"], w["sin"], w["cos"]])   # (x,y,sin,cos)
                wp_mask[i] = 1.0

        return {
            "input_ids": inp["input_ids"][0],
            "attention_mask": inp["attention_mask"][0],
            "mm_token_type_ids": inp["mm_token_type_ids"][0],   # M-RoPE 需要
            "pixel_values": inp["pixel_values"],        # (N, patch_dim) 2D，尺寸固定可 stack
            "image_grid_thw": inp["image_grid_thw"],    # (3,3)
            "goal": goal, "goal_mask": goal_mask,
            "wps": wps, "wp_mask": wp_mask,
            "mode": torch.tensor(MODE2ID[s["mode"]]),   # 三分类 id
        }


def collate(batch, pad_id):
    max_len = max(b["input_ids"].size(0) for b in batch)   # 批内最长序列

    def pad(t, n, fill=0):   # 右 padding 到统一长度 n
        out = torch.full((n,), fill, dtype=t.dtype)
        out[: t.size(0)] = t   # 左侧填内容，右侧补 fill
        return out

    return {
        "input_ids": torch.stack([pad(b["input_ids"], max_len, pad_id) for b in batch]),
        "attention_mask": torch.stack([pad(b["attention_mask"], max_len, 0) for b in batch]),
        "mm_token_type_ids": torch.stack([pad(b["mm_token_type_ids"], max_len, 0) for b in batch]),
        # 多图按样本首维拼接（模型期望 [总图数, ...]，不是 [B, 图数, ...]）
        "pixel_values": torch.cat([b["pixel_values"] for b in batch], dim=0),
        "image_grid_thw": torch.cat([b["image_grid_thw"] for b in batch], dim=0),
        "goal": torch.stack([b["goal"] for b in batch]),
        "goal_mask": torch.stack([b["goal_mask"] for b in batch]),
        "wps": torch.stack([b["wps"] for b in batch]),
        "wp_mask": torch.stack([b["wp_mask"] for b in batch]),
        "mode": torch.stack([b["mode"] for b in batch]),
    }
