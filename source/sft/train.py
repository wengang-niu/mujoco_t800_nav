"""SFT 训练：Qwen3-VL-4B 冻结视觉编码器 + LoRA(LLM) + 回归/分类头。

关键设计（v3 定型）：
  1. cosine lr 衰减（头 1e-3→1e-5，LoRA 1e-4→1e-5）
  2. 路点加权：WAYPOINT_WEIGHTS = [1.0, 0.6, 0.4, 0.25, 0.15]（近重远轻）
  3. 逐样本归一化：每样本按自己的有效路点数归一，再对样本平均

运行：python source/sft/train.py --samples data/out_50k/samples.jsonl --img_root data/out_50k \
      --out data/runs/sft --batch_size 8 --epochs 1
"""
from __future__ import annotations

import argparse
import pathlib
import json
import math

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from peft import LoraConfig, get_peft_model

import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # 入口在子包：source/ 上 sys.path，供包 import

from sft.model import VLNNavModel
from sft.dataset import VLNDataset, collate, split_by_field, load_samples
from common.paths import MODEL_PATH, RUNS_DIR

# 路点加权：近处精修、远处粗方向（wp1 是控制器下一步执行的点）
WAYPOINT_WEIGHTS = [1.0, 0.6, 0.4, 0.25, 0.15]


def build_model():
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_PATH, torch_dtype=torch.bfloat16, device_map="auto")   # 基座 bf16 + 自动分布
    base.model.visual.requires_grad_(False)   # 冻结视觉编码器
    base.config.use_cache = False   # 训练不生成：关 KV 缓存省显存
    base.enable_input_require_grads()   # 梯度检查点需要输入也持有梯度
    base.gradient_checkpointing_enable()   # 重算激活省显存
    lora = LoraConfig(
        r=64, lora_alpha=128, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],   # LLM 注意力+MLP 投影层
        bias="none", task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base, lora)
    peft_model.print_trainable_parameters()
    return VLNNavModel(peft_model)


def save_ckpt(model, path):
    trainable_sd = {k: v for k, v in model.state_dict().items()
                    if k in {n for n, p in model.named_parameters() if p.requires_grad}}   # 只存可训练参数（LoRA+头，省盘）
    torch.save(trainable_sd, path)


def waypoint_loss(wp, wps, wp_mask, weights):
    """加权 + 逐样本归一化的 waypoint 损失。

    wp/wps: (B,5,4)，wp_mask: (B,5)，weights: (5,)
    """
    wp_pred = wp * wp_mask.unsqueeze(-1)
    wp_true = wps * wp_mask.unsqueeze(-1)
    per_point = (wp_pred - wp_true).pow(2).sum(-1)          # (B,5) 每点 4 通道误差和
    per_point = per_point * weights                          # 近重远轻
    per_point = per_point * wp_mask                          # 无效置 0
    per_sample = per_point.sum(-1) / wp_mask.sum(-1).clamp(min=1)  # (B,) 逐样本归一
    return per_sample.mean()


@torch.no_grad()
def evaluate(model, val_dl, device, goal_crit, mode_crit, weights, max_batches=32):
    model.eval()
    gsum = wsum = msum = total = correct = 0
    for bi, b in enumerate(val_dl):
        if bi >= max_batches:
            break   # 只取前 N 批（控制评测时长）
        b = {k: v.to(device) for k, v in b.items()}
        goal, wp, mode = model(b["input_ids"], b["attention_mask"],
                               b["pixel_values"], b["image_grid_thw"], b["mm_token_type_ids"])
        gsum += (goal_crit(goal, b["goal"]).sum(-1) * b["goal_mask"]).sum().item()   # goal 损失（仅有效目标计损）
        wsum += (waypoint_loss(wp, b["wps"], b["wp_mask"], weights) * mode.size(0)).item()   # 路点损失（×B 还原为和）
        msum += (mode_crit(mode, b["mode"]) * mode.size(0)).item()   # mode 交叉熵（×B 还原为和）
        total += mode.size(0)   # 累计样本数
        correct += (mode.argmax(-1) == b["mode"]).sum().item()   # mode 预测正确数
    model.train()   # 恢复训练模式
    return {"goal": gsum / max(total, 1), "wp": wsum / max(total, 1),
            "mode": msum / max(total, 1), "mode_acc": correct / max(total, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=pathlib.Path, required=True)   # 训练样本 jsonl（含图像名与标签）
    ap.add_argument("--img_root", type=pathlib.Path, required=True)   # 图像根目录
    ap.add_argument("--out", type=pathlib.Path, default=RUNS_DIR / "sft")   # 输出目录（checkpoint/log）
    ap.add_argument("--batch_size", type=int, default=8)   # 批大小
    ap.add_argument("--lr_lora", type=float, default=1e-4)   # LoRA 初始学习率
    ap.add_argument("--lr_head", type=float, default=1e-3)   # 头（回归/分类）初始学习率
    ap.add_argument("--lr_min", type=float, default=1e-5)   # cosine 衰减下限
    ap.add_argument("--epochs", type=int, default=1)   # 训练轮数
    ap.add_argument("--max_steps", type=int, default=0)   # 0=不限制，跑满 epochs
    ap.add_argument("--save_every", type=int, default=500)   # 每 N 步存 checkpoint
    ap.add_argument("--eval_every", type=int, default=500)   # 每 N 步验证
    ap.add_argument("--resume", type=pathlib.Path, default=None)   # 热启动 checkpoint
    ap.add_argument("--seed", type=int, default=0)   # 随机种子（复现）
    args = ap.parse_args()

    torch.manual_seed(args.seed)   # 复现：固定采样/初始化
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    samples = load_samples(args.samples)
    train_samples, val_samples = split_by_field(samples)
    print(f"train {len(train_samples)} / val {len(val_samples)}")

    train_ds = VLNDataset(train_samples, processor, args.img_root)
    val_ds = VLNDataset(val_samples, processor, args.img_root)
    pad_id = processor.tokenizer.pad_token_id   # 右 padding 的 pad id
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          collate_fn=lambda b: collate(b, pad_id), num_workers=4)   # 训练集（洗牌）
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        collate_fn=lambda b: collate(b, pad_id), num_workers=4)   # 验证集（不洗牌）

    model = build_model()
    if args.resume:
        model.load_state_dict(torch.load(args.resume, map_location="cpu"), strict=False)   # 热启动：缺键不报错
        print(f"warm-start from {args.resume}")
    model.train()

    lora_params = [p for n, p in model.named_parameters() if "base" in n and p.requires_grad]   # LoRA 参数（名字含 base）
    head_params = [p for n, p in model.named_parameters() if "base" not in n and p.requires_grad]   # 回归/分类头参数
    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": args.lr_lora},
        {"params": head_params, "lr": args.lr_head},
    ])   # 双参数组：LoRA 与头不同 lr

    # cosine 衰减：每个参数组从各自初始 lr 衰减到 lr_min
    steps_per_epoch = math.ceil(len(train_ds) / args.batch_size)   # 每 epoch 批数（向上取整）
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    scheduler = CosineAnnealingLR(opt, T_max=total_steps, eta_min=args.lr_min)   # 每组 lr 各自衰减到 lr_min
    print(f"cosine lr: {total_steps} steps, 头 {args.lr_head}→{args.lr_min}, "
          f"LoRA {args.lr_lora}→{args.lr_min}")

    goal_crit = nn.MSELoss(reduction="none")   # 逐元素 MSE，配 goal_mask 加权
    mode_crit = nn.CrossEntropyLoss()   # 三分类交叉熵（logits 直接输入）
    weights = torch.tensor(WAYPOINT_WEIGHTS, device="cuda")   # 路点加权（近重远轻）

    device = "cuda"
    step = 0
    log = []   # 训练曲线（loss/lr/val）
    for _ in range(args.epochs):
        for b in train_dl:
            b = {k: v.to(device) for k, v in b.items()}   # 整批搬设备
            goal, wp, mode = model(b["input_ids"], b["attention_mask"],
                                   b["pixel_values"], b["image_grid_thw"],
                                   b["mm_token_type_ids"])
            g_loss = (goal_crit(goal, b["goal"]).sum(-1) * b["goal_mask"]).mean()   # goal 均方误差（仅有效目标计损）
            w_loss = waypoint_loss(wp, b["wps"], b["wp_mask"], weights)   # 加权路点回归损失
            m_loss = mode_crit(mode, b["mode"])   # mode 分类交叉熵
            loss = g_loss + w_loss + m_loss   # 三项等权相加

            opt.zero_grad()
            loss.backward()
            opt.step()
            scheduler.step()   # 每步衰减 lr
            step += 1

            if step % 10 == 0:
                print(f"step {step} loss={loss.item():.4f} "
                      f"(goal {g_loss.item():.4f} wp {w_loss.item():.4f} mode {m_loss.item():.4f})",
                      flush=True)
                log.append({"step": step, "loss": loss.item(),
                            "lr": scheduler.get_last_lr()[1]})
            if step % args.eval_every == 0:
                ev = evaluate(model, val_dl, device, goal_crit, mode_crit, weights)
                print(f"  [val] goal={ev['goal']:.4f} wp={ev['wp']:.4f} "
                      f"mode={ev['mode']:.4f} acc={ev['mode_acc']:.3f}", flush=True)
                log.append({"step": step, "val": ev})
            if step % args.save_every == 0:
                save_ckpt(model, out / f"ckpt_step{step}.pt")
            if args.max_steps and step >= args.max_steps:
                break
        if args.max_steps and step >= args.max_steps:
            break

    save_ckpt(model, out / "model.pt")   # 训练结束存最终权重
    (out / "log.json").write_text(json.dumps(log, indent=2))   # 训练曲线落盘
    print(f"saved -> {out}/model.pt, steps={step}")


if __name__ == "__main__":
    main()
