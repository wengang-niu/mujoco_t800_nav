"""VLM 推理共享模块：模型加载 + 单样本预测 + 输入构建（闭环/可视化/采集/离线评测共用）。

所有「load_policy / predict / process_sample」只此一份，其余入口一律从这里导入。
"""
from __future__ import annotations

import pathlib

import torch
from PIL import Image
from transformers import AutoProcessor

from sft.train import build_model, MODEL_PATH


def load_policy(ckpt, device="cuda"):
    """加载策略：build_model + 权重（strict=False 允许热启动）+ processor。返回 (model, processor)。"""
    model = build_model()
    model.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=False)
    model.to(device)
    model.eval()
    processor = AutoProcessor.from_pretrained(MODEL_PATH)   # 与训练同 processor：模板/尺寸一致
    return model, processor


def _build_inputs(processor, imgs, instruction, device):
    """3 帧 + 指令 → 模型输入张量（已搬设备）。imgs 可为 PIL 或 numpy 帧列表。"""
    imgs = [im if isinstance(im, Image.Image) else Image.fromarray(im) for im in imgs]   # numpy 帧转 PIL（兼容两种输入）
    msgs = [{"role": "user", "content":
             [{"type": "image", "image": im} for im in imgs] +
             [{"type": "text", "text": instruction}]}]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    inp = processor(text=[text], images=imgs, return_tensors="pt")
    return {k: v.to(device) for k, v in inp.items()}


def predict(model, processor, frames, instruction, device):
    """单样本前向：返回 (goal(2,)numpy, wp(5,4)numpy, mode_id:int)。

    frames: numpy (H,W,3) 帧列表（3 帧历史）。
    """
    inp = _build_inputs(processor, frames, instruction, device)
    with torch.no_grad():
        goal, wp, mode = model(inp["input_ids"], inp["attention_mask"],
                               inp["pixel_values"], inp["image_grid_thw"], inp["mm_token_type_ids"])
    return goal[0].cpu().numpy(), wp[0].cpu().numpy(), int(mode[0].argmax().item())


def process_sample(processor, s, img_root, device):
    """samples.jsonl 样本 → 模型输入张量（离线评测用）。"""
    imgs = [Image.open(pathlib.Path(img_root) / f).convert("RGB") for f in s["frames"]]
    return _build_inputs(processor, imgs, s["instruction"], device)
