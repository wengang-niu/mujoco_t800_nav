# ch3 小规模 SFT

用 Qwen3-VL-4B + LoRA + 回归/分类头，在 A* 专家数据上监督训练：Goal 像素 + 5×SE(2) 路点 + mode。

## 目录

```
ch3/
  model.py        # VLNNavModel：Qwen3-VL（冻结视觉 + LoRA LLM）+ 2 层 MLP trunk + 3 个头
  dataset.py      # samples.jsonl → 输入(3帧+指令) + 标签；按 episode 切 train/val；collate
  train_sft.py    # 训练入口（分组 lr、MSE+CE 损失、只存可训练参数）
  eval_offline.py # 离线评测：goal 像素误差 / mode 准确率 / waypoint 米制误差
```

## 架构（对应 plan.md §2.4 裁定）

- **基座**：Qwen3-VL-4B-Instruct（`/home/root123/models/Qwen3-VL-4B-Instruct`）。
- **冻结视觉编码器**，LoRA(r=64, alpha=128) 打 LLM 的 q/k/v/o + gate/up/down 投影（可训 ~132M = 2.9%）。
- **头**：取 LLM 末层「最后一个非 pad token」隐藏态(2560) → 2 层 MLP(512,GELU) → 三个线性头：
  - goal(2)：像素坐标归一化 (u/W, v/H) ∈ [0,1]
  - waypoint(20)：5×(x,y,sin,cos)
  - mode(3)：move/search/stop
- **损失**：goal MSE(仅有效) + waypoint MSE(仅有效，x/y 已 /5.0 归一化) + mode CE。

## 运行

```bash
conda activate t800
cd vln/ch3
# 训练（先小步冒烟）
python train_sft.py --samples ../ch2/out_smoke/samples.jsonl --img_root ../ch2/out_smoke \
    --out runs/smoke --max_steps 30 --batch_size 4
# 离线评测
python eval_offline.py --samples ../ch2/out_smoke/samples.jsonl --img_root ../ch2/out_smoke \
    --ckpt runs/smoke/model.pt --n 100
```

## 本轮验证（冒烟，30 步 / 1069 样本，仅验证链路）

- 训练/推理/评测全链路跑通，loss 正常下降（1.54→1.61 波动，mode 0.87→0.47）。
- eval：mode 准确率 72%（≈ 多数类基线，因为 72% 样本是 move）、goal 中位误差 129px（≈随机）、
  waypoint x 0.9m/y 1.35m（≈随机）。**这是链路验证结果，不是学习效果**——需要扩数据+多训才能学到。

## 关键坑（写 Qwen3-VL 训练务必注意）

1. **Qwen3-VL 需要 `mm_token_type_ids`**（M-RoPE 用，processor 会返回），前向必须传。
2. `image_grid_thw` / `pixel_values` 跨样本要 **cat(dim=0)** 成 `[总图数,...]`，不是 stack 成 `[B,图数,...]`。
3. 冻结视觉编码器用 `base.model.visual`（没有 `get_model()` 方法）。
4. 头要 `.to(device)` + **fp32**（基座 bf16，隐藏态要 `h.float()` 再进头，否则 dtype 报错）。
5. 只存**可训练参数**（LoRA+头 511MB）；直接 `state_dict()` 会把冻结的 4.5B 基座也存进去（8.8GB）。
6. 图像尺寸要用 **32 的倍数**（Qwen3-VL patch16×merge2=32px 网格）；560×420 已被更正为 **512×384**。

## 最终结果（v3）

详见 [RESULTS.md](RESULTS.md)。一句话：**mode 98.8%、waypoint 米制误差 0.12/0.21m（on-distribution），waypoint 在 step 1000 后过拟合**。

- 训练入口：`train_sft_v2.py`（cosine lr + 路点加权 + 逐样本归一化）。
- 最优 checkpoint：`runs/v3/ckpt_step1000.pt`。
- 评测：`eval_offline.py --split test --ckpt runs/v3/ckpt_step1000.pt`。

## 下一步（ch5 DAgger）

SFT 把识别/停止/专家轨迹上的路点做扎实了，缺口是**闭环 OOD**（模型走偏后看到的没见过的状态）。DAgger 用当前策略闭环 rollout + A* 专家打标回灌，关闭环 gap。
