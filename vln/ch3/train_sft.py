"""ch3 SFT 训练：Qwen3-VL-4B 冻结视觉编码器 + LoRA(LLM) + 回归/分类头。

loss = goal MSE(有效) + waypoint MSE(有效) + mode CE。
先用小数据跑通全链路（默认 1 epoch、bs4），再扩量。

运行：python train_sft.py --samples ../ch2/out_smoke/samples.jsonl --img_root ../ch2/out_smoke \
      --out runs/smoke --max_steps 100
"""
from __future__ import annotations

import argparse
import pathlib
import json
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from peft import LoraConfig, get_peft_model

from model import VLNNavModel
from dataset import VLNDataset, collate, split_by_field, load_samples

ROOT = pathlib.Path(__file__).resolve().parent
MODEL_PATH = "/home/root123/models/Qwen3-VL-4B-Instruct"


def build_model():
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_PATH, torch_dtype=torch.bfloat16, device_map="auto")
    # 冻结视觉编码器（省显存/提速；LoRA 只打 LLM）
    base.model.visual.requires_grad_(False)
    # 梯度检查点省显存（必须 model.train() 才生效）
    base.config.use_cache = False
    base.enable_input_require_grads()
    base.gradient_checkpointing_enable()
    lora = LoraConfig(
        r=64, lora_alpha=128, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        bias="none", task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base, lora)
    peft_model.print_trainable_parameters()
    return VLNNavModel(peft_model)


def save_ckpt(model, path):
    trainable_sd = {k: v for k, v in model.state_dict().items()
                    if k in {n for n, p in model.named_parameters() if p.requires_grad}}
    torch.save(trainable_sd, path)


@torch.no_grad()
def evaluate(model, val_dl, device, goal_crit, wp_crit, mode_crit, max_batches=32):
    """周期 val 评测：最多 max_batches 批（默认 ~256 样本），只做快速信号，不跑全 val。"""
    model.eval()
    gsum = wsum = msum = total = correct = 0
    for bi, b in enumerate(val_dl):
        if bi >= max_batches:
            break
        b = {k: v.to(device) for k, v in b.items()}
        goal, wp, mode = model(b["input_ids"], b["attention_mask"],
                               b["pixel_values"], b["image_grid_thw"], b["mm_token_type_ids"])
        gsum += (goal_crit(goal, b["goal"]).sum(-1) * b["goal_mask"]).sum().item()
        wp_pred = wp * b["wp_mask"].unsqueeze(-1)
        wp_true = b["wps"] * b["wp_mask"].unsqueeze(-1)
        wsum += (wp_crit(wp_pred, wp_true).sum(-1) * b["wp_mask"]).sum().item()
        msum += (mode_crit(mode, b["mode"]) * mode.size(0)).item()
        total += mode.size(0)
        correct += (mode.argmax(-1) == b["mode"]).sum().item()
    model.train()
    return {"goal": gsum / max(total, 1), "wp": wsum / max(total, 1),
            "mode": msum / max(total, 1), "mode_acc": correct / max(total, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=pathlib.Path, required=True)
    ap.add_argument("--img_root", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "runs" / "smoke")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lr_lora", type=float, default=1e-4)
    ap.add_argument("--lr_head", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max_steps", type=int, default=0)   # 0=不限，跑满 epochs
    ap.add_argument("--save_every", type=int, default=500)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--val_ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    samples = load_samples(args.samples)
    train_samples, val_samples = split_by_field(samples)
    print(f"train {len(train_samples)} / val {len(val_samples)}")

    train_ds = VLNDataset(train_samples, processor, args.img_root)
    val_ds = VLNDataset(val_samples, processor, args.img_root)
    pad_id = processor.tokenizer.pad_token_id
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          collate_fn=lambda b: collate(b, pad_id), num_workers=4)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        collate_fn=lambda b: collate(b, pad_id), num_workers=4)

    model = build_model()
    model.train()  # 必须调用，否则梯度检查点不生效

    # 分组 lr：LoRA 参数 vs 头参数
    lora_params = [p for n, p in model.named_parameters() if "base" in n and p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if "base" not in n and p.requires_grad]
    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": args.lr_lora},
        {"params": head_params, "lr": args.lr_head},
    ])

    goal_crit = nn.MSELoss(reduction="none")
    wp_crit = nn.MSELoss(reduction="none")
    mode_crit = nn.CrossEntropyLoss()

    device = "cuda"
    step = 0
    log = []
    for ep in range(args.epochs):
        for b in train_dl:
            b = {k: v.to(device) for k, v in b.items()}
            goal, wp, mode = model(b["input_ids"], b["attention_mask"],
                                   b["pixel_values"], b["image_grid_thw"],
                                   b["mm_token_type_ids"])
            # goal：只对有效目标算
            g_loss = (goal_crit(goal, b["goal"]).sum(-1) * b["goal_mask"]).mean()
            # waypoint：只对有效路点算（先对 4 通道求和 → (B,5)，再乘掩码）
            wp_pred = wp * b["wp_mask"].unsqueeze(-1)
            wp_true = b["wps"] * b["wp_mask"].unsqueeze(-1)
            wp_per_point = wp_crit(wp_pred, wp_true).sum(-1)   # (B,5)
            w_loss = (wp_per_point * b["wp_mask"]).sum() / b["wp_mask"].sum().clamp(min=1)
            # mode
            m_loss = mode_crit(mode, b["mode"])
            loss = g_loss + w_loss + m_loss

            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1

            if step % 10 == 0:
                print(f"step {step} loss={loss.item():.4f} "
                      f"(goal {g_loss.item():.4f} wp {w_loss.item():.4f} mode {m_loss.item():.4f})",
                      flush=True)
                log.append({"step": step, "loss": loss.item()})
            if step % args.eval_every == 0:
                ev = evaluate(model, val_dl, device, goal_crit, wp_crit, mode_crit)
                print(f"  [val] goal={ev['goal']:.4f} wp={ev['wp']:.4f} "
                      f"mode={ev['mode']:.4f} acc={ev['mode_acc']:.3f}", flush=True)
                log.append({"step": step, "val": ev})
            if step % args.save_every == 0:
                save_ckpt(model, out / f"ckpt_step{step}.pt")
            if args.max_steps and step >= args.max_steps:
                break
        if args.max_steps and step >= args.max_steps:
            break

    # 只保存可训练参数（LoRA 适配器 + 头），不存冻结的 4.5B 基座
    save_ckpt(model, out / "model.pt")
    (out / "log.json").write_text(json.dumps(log, indent=2))
    print(f"saved -> {out}/model.pt, steps={step}")


if __name__ == "__main__":
    main()
