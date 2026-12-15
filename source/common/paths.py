"""vln 工程全局路径：所有路径常量只在这里定义一次，其余模块一律从这里导入。"""
from __future__ import annotations

import os
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]     # 工程根（本文件位于 <根>/source/common/）

# ---- 模型与场景 ----
NAV_XML = ROOT / "mujoco" / "nav" / "nav_v1.xml"            # VLN 导航场景（16×12m + 4 物体）
# Qwen3-VL 基座权重：默认 model/ 下的符号链接（→ /home/root123/models），可用环境变量覆盖
MODEL_PATH = pathlib.Path(os.environ.get("VLN_MODEL_PATH",
                                         str(ROOT / "model" / "Qwen3-VL-4B-Instruct")))
FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"   # 中文字体（使用处需 try/except 回退）

# ---- 数据与产物（全部可再生成，整体 gitignore）----
DATA_DIR = ROOT / "data"           # 样本集 / DAgger 数据 / 评测视频等生成物
RUNS_DIR = DATA_DIR / "runs"       # 训练记录与中间 checkpoint 归档
