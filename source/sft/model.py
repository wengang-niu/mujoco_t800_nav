"""模型：Qwen3-VL-4B（冻结视觉编码器 + LoRA 微调 LLM）+ 回归/分类头。

输出：
  - goal：目标物体像素坐标 (u_norm, v_norm) ∈ [0,1]
  - waypoint：5×SE(2)，每点 (x, y, sin_yaw, cos_yaw)，x/y 已按各自 lookahead 归一化
  - mode：move/search/stop 三分类 logits
取 LLM 末层「最后一个非 pad token」的隐藏态作为特征（右 padding 下直接取 [:,-1] 会拿到 pad）。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from data_gen.gen_data import WAYPOINT_LOOKAHEAD

HIDDEN = 2560          # Qwen3-VL-4B text_config.hidden_size
TRUNK = 512          # 躯干/头公共特征维
N_WP = len(WAYPOINT_LOOKAHEAD)   # 5 个路点（与 gen_data 常量单一来源）


class VLNNavModel(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base                                   # PEFT 包装后的 Qwen3-VL
        dev = next(base.parameters()).device               # 头与基座同设备
        self.trunk = nn.Sequential(
            nn.Linear(HIDDEN, TRUNK), nn.GELU(),
            nn.Linear(TRUNK, TRUNK), nn.GELU(),
        ).to(dev)   # 共享 MLP 躯干（三头共用）
        self.goal_head = nn.Linear(TRUNK, 2).to(dev)               # (u,v) 归一化
        self.waypoint_head = nn.Linear(TRUNK, N_WP * 4).to(dev)    # 5×(x,y,sin,cos)
        self.mode_head = nn.Linear(TRUNK, 3).to(dev)               # move/search/stop

    def _last_token(self, hidden, attention_mask):
        """取每条最后一个非 pad token 的隐藏态 (B, H)。"""
        idx = attention_mask.sum(dim=-1) - 1               # (B,)
        return hidden[torch.arange(hidden.size(0), device=hidden.device), idx]

    def forward(self, input_ids, attention_mask, pixel_values, image_grid_thw,
                mm_token_type_ids):
        out = self.base(input_ids=input_ids, attention_mask=attention_mask,
                        pixel_values=pixel_values, image_grid_thw=image_grid_thw,
                        mm_token_type_ids=mm_token_type_ids,
                        output_hidden_states=True)   # 基座前向：取全部层 hidden_states
        h = self._last_token(out.hidden_states[-1], attention_mask)   # (B, HIDDEN) bf16
        h = h.float()                                  # 头用 fp32 提高回归精度
        z = self.trunk(h)
        goal = torch.sigmoid(self.goal_head(z))            # (B,2) ∈ [0,1]
        wp = self.waypoint_head(z).view(-1, N_WP, 4)       # (B,5,4)
        mode = self.mode_head(z)                           # (B,3) logits
        return goal, wp, mode
