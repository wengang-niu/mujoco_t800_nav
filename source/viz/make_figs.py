# -*- coding: utf-8 -*-
"""
生成算法调研所需的全部图片（可复现）。

用法：
    conda run -n t800 python source/viz/make_figs.py

产出：
    doc/images/*.png              自绘中文数据流图（matplotlib）
"""
import os
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

# ---- 配色（ch6 风格：白底 + 色块 + 箭头）----
C_INPUT = "#DCE6F1"   # 输入（浅蓝）
C_MODEL = "#2E5A88"   # 模型/基座（深蓝）
C_FAST  = "#16A085"   # System1 / 解码器（青）
C_OUT   = "#3BA55D"   # 输出/路点（绿）
C_CTRL  = "#E67E22"   # 低层控制（橙）
C_DROP  = "#C0392B"   # 砍掉（红）
C_ADOPT = "#7B4FA3"   # 本项目采用（紫）
C_TXT   = "#222222"
C_ARROW = "#5A5A5A"

HERE = pathlib.Path(__file__).resolve().parents[1]   # <根>/source/（本文件位于 source/viz/）
IMGDIR = str(HERE.parent / "doc" / "images")         # 输出到 <根>/doc/images/


# ======================================================================
# 自绘中文数据流图
# ======================================================================

def _canvas(w, h):
    fig = plt.figure(figsize=(w, h), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    return fig, ax


def _box(ax, x, y, w, h, text, fc, tc="white", fs=10.5, ec="none", lw=0,
         bold=False, alpha=1.0, style="round,pad=0.6,rounding_size=1.2"):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle=style, fc=fc, ec=ec, lw=lw,
        alpha=alpha, mutation_aspect=1.0, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=tc, zorder=3,
            fontweight="bold" if bold else "normal", linespacing=1.35)


def _arrow(ax, x0, y0, x1, y1, color=C_ARROW, dashed=False, lw=1.7, rad=0.0):
    ax.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=16,
        color=color, lw=lw, linestyle=(0, (4, 3)) if dashed else "-",
        connectionstyle=f"arc3,rad={rad}", zorder=1))


def _note(ax, x, y, text, color=C_TXT, fs=9, ha="center"):
    ax.text(x, y, text, ha=ha, va="center", fontsize=fs, color=color, zorder=3)


def _save(fig, name):
    path = os.path.join(IMGDIR, name)
    fig.savefig(path, facecolor="white", bbox_inches=None)
    plt.close(fig)
    print(f"[draw] {name}")


def draw_internav():
    """双系统：慢脑规划 + 快脑执行。"""
    fig, ax = _canvas(13.5, 5.2)

    # 上排 —— System 2（慢脑）
    _box(ax, 1, 58, 15, 20, "3 帧 RGB\n+\n语言指令", C_INPUT, C_TXT, fs=11)
    _box(ax, 19, 58, 26, 20,
         "System 2 · 慢脑（2Hz）\nQwen2.5-VL-7B\n（全解冻微调 1 epoch）",
         C_MODEL, fs=10)
    _box(ax, 49, 66, 15, 12, "像素目标 (u,v)\n「点地图」", C_OUT, fs=9.5)
    _box(ax, 49, 54, 15, 11, "潜目标特征\n(latent goal)", C_OUT, fs=9.5)
    _note(ax, 56.5, 48.5, "目标不在视野时：\n自主输出 左/右转15°、抬/低头15°", fs=8)

    # 下排 —— System 1（快脑）
    _box(ax, 19, 14, 26, 20,
         "System 1 · 快脑（30Hz）\nDiffusion Transformer\n（流匹配生成轨迹）",
         C_FAST, fs=10)
    _box(ax, 49, 14, 15, 20, "32 个稠密路点\n（连续轨迹）", C_OUT, fs=9.5)
    _box(ax, 68, 16, 15, 16, "低层控制器\n执行路点", C_CTRL, fs=10)

    # 箭头
    _arrow(ax, 16, 68, 19, 68)                    # input -> System2
    _arrow(ax, 45, 68, 49, 72)                    # System2 -> pixel goal
    _arrow(ax, 45, 66, 49, 59)                    # System2 -> latent
    _arrow(ax, 32, 58, 32, 34, rad=0.0)           # System2 -> System1 (latent/pixel)
    _note(ax, 40, 46, "像素目标 + 潜特征\n+ RGB token", fs=8, color=C_MODEL)
    _arrow(ax, 8.5, 58, 8.5, 40)                  # RGB 直接喂 System1
    _arrow(ax, 8.5, 40, 19, 24)                   # -> System1
    _arrow(ax, 45, 24, 49, 24)                    # System1 -> 32 waypoints
    _arrow(ax, 64, 24, 68, 24)                    # -> low-level

    _save(fig, "internav_dataflow.png")


def draw_lightnav():
    """单模型 + token 化路点。"""
    fig, ax = _canvas(13.5, 4.0)

    _box(ax, 1, 38, 15, 24, "RGB 历史\n+\n指令", C_INPUT, C_TXT, fs=11)
    _box(ax, 19, 38, 22, 24,
         "Qwen3-VL-4B\n-Instruct\n（单模型，无任务头）", C_MODEL, fs=9.5)

    # 三部分输出
    _box(ax, 45, 62, 17, 12, "双通道指向前缀\naffordance / object 点", C_OUT, fs=8.5)
    _box(ax, 45, 47, 17, 12, "3 个 RVQ 动作 token\n（每级码本 K=256）", C_OUT, fs=8.5)
    _box(ax, 66, 47, 15, 12, "RVQ 解码器\n（3 token → 轨迹）", C_FAST, fs=9)
    _box(ax, 84, 47, 14, 12, "10 × SE(2)\n路点", C_OUT, fs=9.5)
    _box(ax, 66, 30, 32, 12, "低层控制器执行路点", C_CTRL, fs=10)

    _arrow(ax, 16, 50, 19, 50)
    _arrow(ax, 41, 50, 45, 56)   # -> pointing (分支1)
    _arrow(ax, 41, 50, 45, 53)   # -> RVQ token (分支2)
    _arrow(ax, 62, 53, 66, 53)   # RVQ token -> decoder
    _arrow(ax, 81, 53, 84, 53)   # decoder -> 10 waypoint
    _arrow(ax, 91, 47, 91, 42)   # 10 waypoint -> controller
    _arrow(ax, 91, 42, 98, 36)   # -> controller
    _note(ax, 50, 15, "「一条轨迹只花 3 个 token」—— 省 token，但交叉熵不惩罚厘米级偏差", fs=8.5, color=C_DROP)

    _save(fig, "lightnav0_dataflow.png")


def draw_qwen():
    """单模型 + MLP 回归头（本项目同款路线）。"""
    fig, ax = _canvas(13.5, 4.0)

    _box(ax, 1, 38, 15, 24, "多视图 RGB\n+\n任务模式", C_INPUT, C_TXT, fs=11)
    _box(ax, 19, 38, 18, 24, "Qwen3-VL\n(2B~8B)\n零架构改动", C_MODEL, fs=9.5)
    _box(ax, 41, 38, 18, 24, "LLM 末层隐态", C_OUT, fs=9.5)
    _box(ax, 63, 38, 18, 24, "4 层 MLP\n(hidden 512, GELU)\n动作头", C_FAST, fs=9.5)
    _box(ax, 85, 38, 13, 24, "8 × SE(2)\n路点\nMSE", C_OUT, fs=9.5)

    _arrow(ax, 16, 50, 19, 50)
    _arrow(ax, 37, 50, 41, 50)
    _arrow(ax, 59, 50, 63, 50)
    _arrow(ax, 81, 50, 85, 50)
    _note(ax, 46, 68, "每个路点 (x, y, θ)，归一化到 [-1,1]，MSE 回归 —— 对厘米级偏差敏感", fs=8.5)
    _note(ax, 69, 26, "训练时对任务模式/观测参数全部随机化 → 推理时外部可重配置", fs=8, color=C_MODEL)

    _save(fig, "qwen_robotnav_dataflow.png")


def draw_three_routes():
    """三路线合并对比 → 本项目裁定。绿=借鉴 红=砍掉 紫=采用。"""
    fig, ax = _canvas(14.5, 7.6)

    # 三列头
    _box(ax, 2, 88, 29, 9, "InternNav / DualVLN\n双系统", C_MODEL, fs=10.5, bold=True)
    _box(ax, 35.5, 88, 29, 9, "LightNav-0\n单模型 + token 化", C_MODEL, fs=10.5, bold=True)
    _box(ax, 69, 88, 29, 9, "Qwen-RobotNav\n单模型 + 回归头", C_MODEL, fs=10.5, bold=True)

    # 各列机制（绿=借鉴 红=砍掉 紫=采用）
    _box(ax, 2, 66, 29, 14, "像素目标（可解释）", C_OUT, fs=9.5)
    _box(ax, 2, 48, 29, 14, "双系统解耦：\n规划 ≠ 低层控制", C_OUT, fs=9.5)
    _box(ax, 2, 30, 29, 14, "System1 DiT 扩散\n（流匹配 32 路点）", C_DROP, fs=9.5)

    _box(ax, 35.5, 66, 29, 14, "in-loop DAgger\nstop 占比控制", C_OUT, fs=9.5)
    _box(ax, 35.5, 48, 29, 14, "affordance / object\n双通道指向", C_OUT, fs=9.5)
    _box(ax, 35.5, 30, 29, 14, "RVQ 动作 token 化", C_DROP, fs=9.5)

    _box(ax, 69, 66, 29, 14, "MLP 回归头 + MSE\n8×SE(2) 米制路点", C_ADOPT, fs=9.5)
    _box(ax, 69, 48, 29, 14, "基座 Qwen3-VL\n零架构改动", C_ADOPT, fs=9.5)
    _box(ax, 69, 30, 29, 14, "多任务模式参数化", C_OUT, fs=9.5)

    # 汇总箭头到本项目
    _arrow(ax, 16.5, 30, 16.5, 24)
    _arrow(ax, 50, 30, 50, 24)
    _arrow(ax, 83.5, 30, 83.5, 24)

    _box(ax, 2, 8, 96, 14,
         "本项目（裁定）：Qwen3-VL-4B-Instruct + LoRA\n"
         "输出 = Goal 像素 + 5×SE(2) 路点（回归头）+ mode(move/search/stop)\n"
         "数据 = A* 专家 + DAgger 回灌",
         C_ADOPT, fs=10.5, bold=True)

    # 图例
    _box(ax, 2, 2, 3.0, 4.6, "", C_OUT)
    _note(ax, 6.2, 4.3, "借鉴", fs=9, ha="left")
    _box(ax, 11.5, 2, 3.0, 4.6, "", C_DROP)
    _note(ax, 15.7, 4.3, "砍掉", fs=9, ha="left")
    _box(ax, 21, 2, 3.0, 4.6, "", C_ADOPT)
    _note(ax, 25.2, 4.3, "采用（核心）", fs=9, ha="left")

    _save(fig, "three_routes.png")


def draw_ours():
    """本项目算法 pipeline（简化版）：一行 5 框 + 闭环回灌 + 训练侧注释。"""
    fig, ax = _canvas(13.5, 4.6)

    # 主链（上行，一行 5 框）
    _box(ax, 1, 44, 14, 22, "3 帧 RGB\n(512×384)\n+\n指令", C_INPUT, C_TXT, fs=10)
    _box(ax, 18, 44, 19, 22, "Qwen3-VL-4B-Instruct\n+ LoRA（微调）", C_MODEL, fs=9)
    _box(ax, 40, 44, 17, 22, "Goal 像素 (u,v)\n5 × SE(2) 路点\nmode：走 / 找 / 停", C_OUT, fs=9.5)
    _box(ax, 60, 44, 16, 22, "waypoint 跟随\n控制器 (100Hz)", C_CTRL, fs=9.5)
    _box(ax, 79, 44, 16, 22, "MuJoCo 仿真\nT800 真走", C_CTRL, fs=9.5)

    # 主链箭头
    _arrow(ax, 15, 55, 18, 55)
    _arrow(ax, 37, 55, 40, 55)
    _arrow(ax, 57, 55, 60, 55)
    _arrow(ax, 76, 55, 79, 55)

    # 闭环回灌（下方虚线回路）
    _arrow(ax, 87, 44, 87, 36, dashed=True)
    _arrow(ax, 87, 36, 7.5, 36, dashed=True)
    _arrow(ax, 7.5, 36, 7.5, 44, dashed=True)
    _note(ax, 52, 31, "闭环：滚动采新 3 帧 → 再决策（直到 stop / 超时 / 碰撞）",
          fs=8.5, color=C_MODEL)

    # 训练侧（注释，不画框）
    _note(ax, 50, 14,
          "训练侧：A* 专家打标（MSE + 分类）→ SFT；DAgger 回灌走偏状态 → 模型",
          fs=9.5, color=C_ADOPT)

    _note(ax, 50, 4, "本项目 = Qwen-RobotNav 路线缩小版（K=8 → 5，加 Goal 像素 + mode）",
          fs=9, color=C_ADOPT)

    _save(fig, "ours_pipeline.png")


def draw_all():
    os.makedirs(IMGDIR, exist_ok=True)
    draw_internav()
    draw_lightnav()
    draw_qwen()
    draw_three_routes()
    draw_ours()


if __name__ == "__main__":
    draw_all()
    print("done: dataflow diagrams")
