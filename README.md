# VLN：MuJoCo 里的视觉语言导航 Demo

*T800 人形机器人在 MuJoCo 仿真中，根据一句中文指令找到指定物体并走到它旁边——闭环成功率 87.5%。*

![Python](https://img.shields.io/badge/Python-3.12-blue)
![MuJoCo](https://img.shields.io/badge/MuJoCo-4.0.0-orange)
![闭环SR](https://img.shields.io/badge/%E9%97%AD%E7%8E%AF_SR-87.5%25-brightgreen)
![Qwen3-VL](https://img.shields.io/badge/Qwen3--VL--4B-LoRA-purple)

[![成功案例：请走到红色的圆球旁边（终点误差 0.41m）](doc/eval_gifs/ep11_OK_0.41m.gif)](doc/eval_gifs/ep11_OK_0.41m.gif)

*成功案例：第一视角 3 帧观测 + 指令 → 模型输出 Goal 像素（红十字）+ 5 个路点（蓝圈）+ mode，机器人真走停到目标旁。*

---

## 📖 简介

一个**可运行、可评测、可复现**的视觉语言导航（VLN）小项目：机器人在 16×12m 的 MuJoCo 仿真场地里，
根据一句中文指令（如「请走到蓝色的圆柱旁边」）找到指定物体并走到它旁边，成功率 **87.5%**
（ObjectNav 口径：输出 stop 且终点距目标 ≤1m）。

- 模型：**Qwen3-VL-4B-Instruct**（冻结视觉 + LoRA 微调 LLM）+ 轻量回归头，输出 Goal 像素 + 5 个米制路点 + mode（move/search/stop）
- 数据：A* 专家打标 + **DAgger** 回灌（62.5% → 87.5% 的关键杠杆）
- 执行：路点 → 纯几何控制器 → T800 22 关节行走策略在仿真里真走

## 🏠 环境与机器人

| ![T800 机器人在导航场景中（3/4 视角）](doc/images/t800_showcase.png) | ![导航场地俯视图（16×12m，4 物体 + 机器人居中）](doc/images/arena_topdown.png) |
|---|---|
| *T800 人形机器人（25 关节，22 主动），场地 16×12m，4 个形状×颜色随机双射的物体* | *俯视：机器人站在场地中心，四角各一个物体（红正方体/蓝圆柱/绿圆球/橙三角锥）* |

机器人第一视角（head 相机，512×384，光轴前下视约 40°——模型的所有观测都来自这里）：

![机器人第一视角：模型看到的 3 帧观测](doc/images/robot_eye_view.png)

训练样本长这样（`preview.py` 抽检图）：左 = 当前帧标注（**红十字 = Goal 像素标签**、**蓝圈 1–5 = 5 个路点**、
左下角黄/青箭头 = 像素轴 u→/v↓），右 = 信息面板（指令 / 像素与米制坐标 / mode / 距离 / 可见性）。

| ![move：远目标（可见，9.8m）](doc/images/sample_move_far.png) | ![move：接近目标（可见，2.0m）](doc/images/sample_move_near.png) | ![search：目标不可见，转向寻找（7.6m）](doc/images/sample_search.png) | ![stop：到站停车（0.7m）](doc/images/sample_stop.png) |
|---|---|---|---|
| *move：目标在视野内，沿路点行进* | *move：接近目标* | *search：目标不可见，原地转向寻找* | *stop：到站停车* |

| | 规格 |
|---|---|
| 机器人 | T800 人形，25 关节（行走策略驱动 22 主动关节），浮基高约 1.02m；MNN 行走策略 100Hz |
| 场地 | `mujoco/nav/nav.xml`，16×12m 四墙空地 |
| 物体 | 4 个：正方体/三角锥/圆球/圆柱 × 红/蓝/橙/绿，**随机双射**；物体-物体 ≥2m、离墙 ≥0.7m |
| 观测 | 头部相机 512×384（32 的倍数，匹配 Qwen3-VL 网格），3 帧历史、帧间距 0.3m |
| 指令 | 「请走到{颜色}的{形状}旁边。」 |

## 🧠 方法

![VLN 推理链路](doc/vln_pipeline.png)

```
随机场景（4 物体）→ 中文指令 → 3 帧 RGB 观测
→ Qwen3-VL + LoRA → Goal 像素 + 5×SE(2) 路点 + mode
→ waypoint 跟随控制器（100Hz）→ MuJoCo 仿真 T800 真走
→ 滚动采新 3 帧再决策 → 到 stop / 超时 / 碰撞结束

训练侧：A* 专家打标（MSE + 分类）→ SFT → DAgger 回灌走偏状态 → 模型
```

- **基座**：Qwen3-VL-4B-Instruct，冻结视觉编码器，LoRA（r=64, α=128）微调 LLM；
- **动作头**：LLM 末层隐态 → 2 层 MLP(512, GELU) → goal(2) / waypoint(5×4) / mode(3) 三个线性头；
- **监督**：goal MSE + 路点加权 MSE（近重远轻）+ mode CE；路点按各自 lookahead 归一化到 [-1,1]。

## 🏆 结果

| 阶段 | 闭环 SR（16 ep） | 说明 |
|---|---|---|
| SFT（`model/vlm/sft/ckpt_step1000.pt`） | 62.5% | 走偏 + 远目标 |
| **DAgger**（`model/vlm/dagger/model.pt`，两轮迭代） | **87.5%** | 超过 80% 验收目标；剩余失败全是远目标（12m+） |

离线指标（SFT，test 500 样本）：mode 准确率 **98.8%**、waypoint 米制误差 x 0.12m / y 0.21m、goal 像素中位误差 39.6px。

> 注意：闭环评测存在随机浮动（torch/cuDNN 非确定性）。DAgger 复测稳定 **14/16**；SFT 历史记录 62.5%（10/16），本机复测为 81.2%（13/16）。验收口径以 DAgger 的 87.5% 为准。

## 🎬 演示（16 集闭环录屏）

逐集第一视角录屏（顶部 = 指令与当前 mode；红十字 = 模型预测的 goal 像素；蓝圈 1–5 = 5 个路点投影）：

| | | | |
|---|---|---|---|
| [![ep00 ✓ 0.54m](doc/eval_gifs/ep00_OK_0.54m.gif)](doc/eval_gifs/ep00_OK_0.54m.gif) | [![ep01 ✗ 3.12m](doc/eval_gifs/ep01_FAIL_3.12m.gif)](doc/eval_gifs/ep01_FAIL_3.12m.gif) | [![ep02 ✓ 0.53m](doc/eval_gifs/ep02_OK_0.53m.gif)](doc/eval_gifs/ep02_OK_0.53m.gif) | [![ep03 ✓ 0.66m](doc/eval_gifs/ep03_OK_0.66m.gif)](doc/eval_gifs/ep03_OK_0.66m.gif) |
| [![ep04 ✓ 0.72m](doc/eval_gifs/ep04_OK_0.72m.gif)](doc/eval_gifs/ep04_OK_0.72m.gif) | [![ep05 ✗ 12.46m](doc/eval_gifs/ep05_FAIL_12.46m.gif)](doc/eval_gifs/ep05_FAIL_12.46m.gif) | [![ep06 ✓ 0.49m](doc/eval_gifs/ep06_OK_0.49m.gif)](doc/eval_gifs/ep06_OK_0.49m.gif) | [![ep07 ✓ 0.77m](doc/eval_gifs/ep07_OK_0.77m.gif)](doc/eval_gifs/ep07_OK_0.77m.gif) |
| [![ep08 ✓ 0.62m](doc/eval_gifs/ep08_OK_0.62m.gif)](doc/eval_gifs/ep08_OK_0.62m.gif) | [![ep09 ✓ 0.58m](doc/eval_gifs/ep09_OK_0.58m.gif)](doc/eval_gifs/ep09_OK_0.58m.gif) | [![ep10 ✓ 0.74m](doc/eval_gifs/ep10_OK_0.74m.gif)](doc/eval_gifs/ep10_OK_0.74m.gif) | [![ep11 ✓ 0.41m](doc/eval_gifs/ep11_OK_0.41m.gif)](doc/eval_gifs/ep11_OK_0.41m.gif) |
| [![ep12 ✓ 0.60m](doc/eval_gifs/ep12_OK_0.60m.gif)](doc/eval_gifs/ep12_OK_0.60m.gif) | [![ep13 ✓ 0.67m](doc/eval_gifs/ep13_OK_0.67m.gif)](doc/eval_gifs/ep13_OK_0.67m.gif) | [![ep14 ✓ 0.67m](doc/eval_gifs/ep14_OK_0.67m.gif)](doc/eval_gifs/ep14_OK_0.67m.gif) | [![ep15 ✓ 0.49m](doc/eval_gifs/ep15_OK_0.49m.gif)](doc/eval_gifs/ep15_OK_0.49m.gif) |

> 以上 GIF 为 DAgger 第 1 轮录制（14/16：失败 ep01 走偏、ep05 远目标）。第 2 轮后「走偏」已修复，
> 剩余失败仅剩远目标（12m+，目标只有几像素，路点方向预测不准——属已知边界，见教程 §6.5）。
> 原始 mp4 在 `data/eval_videos/`，重录命令：`python source/viz/record_eval_video.py --ckpt model/vlm/dagger/model.pt`。

## ⚡ 快速开始

```bash
conda activate t800                                   # 唯一环境（含全部依赖）
# 1. 数据抽检可视化（用现有 5 万样本集）
python source/data_gen/preview.py --out_dir data/out_smoke --n_samples 20
# 2. 离线评测（SFT 基线 ckpt）
python source/sft/eval_offline.py --samples data/out_50k/samples.jsonl --img_root data/out_50k \
    --ckpt model/vlm/sft/ckpt_step1000.pt --split test --n 500
# 3. 闭环评测（DAgger 最终 ckpt，机器人真走）
python source/deploy/closed_loop.py --ckpt model/vlm/dagger/model.pt --n_episodes 16
```

## 📁 目录结构

```
./                      ← 仓库根（即本工程根）
├── README.md            # 本文件
├── requirements.txt     # 依赖（按 t800 环境实测版本锁定）
├── config/              # 预留：独立配置文件（机器人配置在 mujoco/t800.yaml）
├── mujoco/              # MuJoCo 模型：t800.yaml + 机器人 t800 模型 + nav 导航场景
├── model/               # 模型文件：行走策略 .mnn、Qwen3-VL 基座（符号链接）、VLM ckpt
├── doc/                 # 唯一教程 tutorial.md + 三篇论文 PDF + 示意图/评测 GIF
├── source/              # 全部代码（见下）
└── data/                # 生成物：样本集 / DAgger 数据 / 训练记录 / 视频（gitignore，可再生成）
```

`source/` 代码一览（行为一致的完整流水线）：

| 文件 | 环节 |
|---|---|
| `common/paths.py` `common/config.py` | 基础：路径常量（唯一来源）/ 机器人配置读取 |
| `data_gen/gen_data.py` `data_gen/vln_env.py` `data_gen/planner.py` `data_gen/preview.py` | 数据生成：数据工厂 / 瞬移渲染 / 占据网格+A* / 抽检可视化 |
| `sft/train.py` `sft/model.py` `sft/dataset.py` `sft/vlm_policy.py` `sft/eval_offline.py` | 模型与训练：SFT / Qwen3-VL+LoRA+回归头 / 数据加载 / 加载+预测共享模块 / 离线评测 |
| `deploy/closed_loop.py` `deploy/nav_walker.py` `deploy/walker.py` `deploy/policy.py` `deploy/controller.py` | 闭环：闭环评测 / 物理步进 NavWalker / 物理+策略步进 / MNN 策略 / 路点→速度指令 |
| `dagger/dagger.py` `dagger/collect.py` `dagger/expert.py` | DAgger：合并+回灌重训 / 在线采集（`--expert` 可切规则基线采集）/ A* 专家打标 |
| `viz/record_eval_video.py` `viz/record_video.py` `viz/visualize.py` `viz/watch_demo.py` `viz/make_figs.py` | 可视化与演示 |

## 📚 文档

- **[doc/tutorial.md](doc/tutorial.md)** —— 唯一教程：环境准备 → 任务定义 → 数据生成 → SFT → 闭环 → DAgger → 领域知识 → 论文调研 → 结果汇总与复现命令，每个环节对应到代码与命令。
- **[doc/papers/](doc/papers/)** —— 三篇调研论文 PDF（InternNav/DualVLN、LightNav-0、Qwen-RobotNav）。

### 模型与权重位置

| 文件 | 大小 | 来源 |
|---|---|---|
| `model/vlm/dagger/model.pt` | 535M | DAgger 最终 ckpt（**本地保留、不入库**，可由 `dagger.py` 重训得到或自行拷贝） |
| `model/vlm/sft/ckpt_step1000.pt` | 535M | SFT 基线 ckpt（**本地保留、不入库**，可由 `train.py` 重训得到（默认写到 `data/runs/sft/`，再拷贝到此处）或自行拷贝） |
| `model/t800_260618_165257_30000.mnn` | 4.1M | T800 行走策略（入库，跑机器人必需） |
| `model/Qwen3-VL-4B-Instruct` | 8.3G | 基座权重（入库的是符号链接 → /home/root123/models；其他机器可用环境变量 `VLN_MODEL_PATH` 指向自己的权重） |
