# VLN：MuJoCo 里的视觉语言导航 Demo

*T800 人形机器人在 MuJoCo 仿真中，根据一句中文指令找到指定物体并走到它旁边——闭环成功率 87.5%。*

![Python](https://img.shields.io/badge/Python-3.12-blue)
![MuJoCo](https://img.shields.io/badge/MuJoCo-4.0.0-orange)
![闭环SR](https://img.shields.io/badge/%E9%97%AD%E7%8E%AF_SR-87.5%25-brightgreen)
![Qwen3-VL](https://img.shields.io/badge/Qwen3--VL--4B-LoRA-purple)

## 目录

1. [简介](#1-简介)
2. [方案](#2-方案)
3. [测试机器人：众擎 T800](#3-测试机器人众擎-t800)
4. 场景测试
   - [4.1 仓库](#41-仓库)
   - [4.2 家庭](#42-家庭)
5. [快速开始](#5-快速开始)
6. [目录结构](#6-目录结构)
7. [更新日志](#7-更新日志)
8. [参考](#8-参考)

## 1. 简介

一个**可运行、可评测、可复现**的视觉语言导航（VLN）项目：众擎 **T800 人形机器人**在 MuJoCo 仿真里，
根据一句中文指令（如「请走到蓝色的圆柱旁边」）找到指定物体并走到它旁边，空地域闭环成功率 **87.5%**
（ObjectNav 口径：输出 stop 且终点距目标 ≤1m），并已迁移到真实家具家庭场景（客厅域 SR 50%，DAgger 迭代中）。

- **模型**：Qwen3-VL-4B-Instruct（冻结视觉 + LoRA 微调 LLM）+ 轻量回归头，输出 Goal 像素 + 5 个米制路点 + mode（move/search/stop）
- **数据**：A* 专家打标 + **DAgger** 回灌（62.5% → 87.5% 的关键杠杆）
- **执行**：路点 → 纯几何控制器 → T800 22 关节行走策略（强化学习训练）在仿真里真走
- **场景**：空地（16×12m 合成物体）与真实家具家庭客厅（MolmoSpaces），见 [场景测试](#场景测试)

## 2. 方案

![VLN 推理链路](doc/images/ours_pipeline.png)

```
随机场景 → 中文指令 → 3 帧 RGB 观测
→ Qwen3-VL + LoRA → Goal 像素 + 5×SE(2) 路点 + mode
→ waypoint 跟随控制器（100Hz）→ MuJoCo 仿真 T800 真走
→ 滚动采新 3 帧再决策 → 到 stop / 超时 / 碰撞结束

训练侧：A* 专家打标（MSE + 分类）→ SFT → DAgger 回灌走偏状态 → 模型
```

- **基座**：Qwen3-VL-4B-Instruct，冻结视觉编码器，LoRA（r=64, α=128）微调 LLM；
- **动作头**：LLM 末层隐态 → 2 层 MLP(512, GELU) → goal(2) / waypoint(5×4) / mode(3) 三个线性头；
- **监督**：goal MSE + 路点加权 MSE（近重远轻）+ mode CE；路点按各自 lookahead 归一化到 [-1,1]；
- **观测**：头部相机 512×384（32 的倍数，匹配 Qwen3-VL 网格），3 帧历史、帧间距 0.3m。

## 3. 测试机器人：众擎 T800

| ![T800 展示视角](doc/images/t800_showcase.png) | ![机器人第一视角（模型观测来源）](doc/images/robot_eye_view.png) |
|---|---|
| *T800 人形机器人（25 关节，22 主动）* | *head 相机 512×384，光轴前下视约 40°* |

**行走策略接口**（`deploy/walker.py` 编排）：

```
观测(72) × 15 帧历史 = 状态矩阵(1083) → MNN 策略 → 动作(22) → 目标角(25) → PD × FRAME_SKIP
```

- **状态矩阵 1083 维** = 15 帧历史 × 72 维单帧观测：22 关节角偏差 + 22 关节速度 + 22 上一动作 + 3 机体角速度 + 3 重力投影（机体系）
- **输出**：22 个主动关节的目标角增量；**执行**：PD（增益/力矩上限来自 `mujoco/t800.yaml`），每控制周期 5 个物理步（0.002s/步）
- **位姿契约**：qpos[0:7] = freejoint（x, y, z, 四元数），随后 25 关节（关节名与 t800.yaml 一一对应）

**强化学习**：行走策略为众擎官方配方（AMP，对抗运动先验）训练的成品权重
（`model/t800_260618_165257_30000.mnn`，3 万步）——**运动控制不在本项目训练**，只作为行走底座接入。
行走实测约束（控制器标定输入）：速度指令死区（<0.05m/s 不起步）、**停车滑行 0.08m**、**偏航指令偏移 6°**。

## 4. 场景测试

### 4.1 仓库

**场景介绍**：自建 16×12m 矩形场地（`mujoco/nav/nav.xml`，MuJoCo 原生几何：4 面墙 + checker 地板），
4 个物体（正方体/圆柱/圆球/三角锥）按形状×颜色随机双射摆放——VLN 算法的首个测试场景。

| ![仓库场景俯视图](doc/images/arena_topdown.png) |
|---|
| *俯视：机器人站在场地中心，四角各一个物体（红正方体/蓝圆柱/绿圆球/橙三角锥）* |

**数据采集**（A* 专家路径 + 3 帧渲染打标；标签叠加：红十字 = goal 像素，蓝圈 1–5 = 路点投影）：

| move（走向目标） | search（目标不可见，原地搜索） | stop（到达，成功半径内） |
|---|---|---|
| ![采集-move](doc/images/sample_move_near.png) | ![采集-search](doc/images/sample_search.png) | ![采集-stop](doc/images/sample_stop.png) |

**训练方法**：A* 专家打标（goal MSE + 路点加权 MSE + mode CE）→ SFT → **DAgger 回灌走偏状态**。

**指标**（闭环 16 ep）：

| 阶段 | SR | 说明 |
|---|---|---|
| SFT | 62.5% | 走偏 + 远目标 |
| **DAgger（两轮迭代）** | **87.5%** | 超过 80% 验收目标；剩余失败全是远目标（12m+） |

**效果演示**（成功集第一视角：顶栏 = 指令 + mode，红十字 = goal，蓝圈 = 路点）：

| ep00 ✓ 0.54m | ep02 ✓ 0.53m | ep08 ✓ 0.62m | ep11 ✓ 0.41m |
|---|---|---|---|
| ![ep00](doc/eval_gifs/ep00_OK_0.54m.gif) | ![ep02](doc/eval_gifs/ep02_OK_0.53m.gif) | ![ep08](doc/eval_gifs/ep08_OK_0.62m.gif) | ![ep11](doc/eval_gifs/ep11_OK_0.41m.gif) |

### 4.2 家庭

**场景介绍**：[MolmoSpaces](https://huggingface.co/datasets/allenai/molmospaces) procthor-10k
`train_6395` 大宅的**最大客厅**（10.4×8.3m，真实 iTHOR 家具：沙发/电视柜/餐桌；4 个开口物理封口，
机器人只在客厅内活动）。

| ![客厅场景](doc/images/living_scene.png) |
|---|
| *客厅 3/4 视角：沙发/电视柜/餐桌真实家具，机器人出生在开阔区* |

**数据采集**（`gen_data_room.py`：墙线栅格化占用图 + A* 专家路径 + 真实家具目标；标签叠加：
红十字 = goal 像素，青圈 1–5 = 路点投影）：

| move（走向目标） | search（目标被遮挡，绕行前进） | stop（到达，成功半径内） |
|---|---|---|
| ![采集-move](doc/images/living_collect_move.png) | ![采集-search](doc/images/living_collect_search.png) | ![采集-stop](doc/images/living_collect_stop.png) |

**指标**（闭环 12 ep：空地 checkpoint 热启动 → 客厅数据续训 → search 探索语义 → DAgger 回灌）：

| 阶段 | SR | 终点误差 median |
|---|---|---|
| 续训 1 epoch | 25%（3/12） | 1.69m |
| + search 探索语义 | 25% | 1.69m |
| **+ DAgger 回灌** | **50%（6/12）** | **1.18m** |

> 剩余失败模式：贴墙目标（沙发/电视柜）附近的 search 死循环、近目标不 stop（stop 样本仅 14%）。
>
> ⚠️ 已知 bug 与定论：第 2/3 轮 DAgger 的专家帧因**同名文件跨轮合并被跳过**（标签-图像错配）而作废，
> 已修复（采集帧按轮次 tag 前缀 + merge 大小校验）；**当前最优为第 1 轮 DAgger（SR 50%）**，后续轮次待重采。

**效果演示**（DAgger 模型闭环成功集，第一视角，末端接近→stop）：

| ep00 ✓ 0.80m | ep02 ✓ 0.36m | ep03 ✓ 0.40m | ep08 ✓ 0.35m |
|---|---|---|---|
| ![ep00](doc/eval_gifs/living_00_OK.gif) | ![ep02](doc/eval_gifs/living_02_OK.gif) | ![ep03](doc/eval_gifs/living_03_OK.gif) | ![ep08](doc/eval_gifs/living_08_OK.gif) |

## 5. 快速开始

```bash
conda activate t800                                   # 唯一环境（含全部依赖）
# 1. 数据抽检可视化（用现有 5 万样本集）
python source/data_gen/preview.py --out_dir data/out_smoke --n_samples 20
# 2. 离线评测（SFT 基线 ckpt）
python source/sft/eval_offline.py --samples data/out_50k/samples.jsonl --img_root data/out_50k \
    --ckpt model/vlm/sft/ckpt_step1000.pt --split test --n 500
# 3. 闭环评测（DAgger 最终 ckpt，机器人真走）
python source/deploy/closed_loop.py --ckpt model/vlm/dagger/model.pt --n_episodes 16
# 4. 客厅遥控行走（方向键）
bash source/deploy/living_room_walk.sh
```

## 6. 目录结构

```
./                      ← 仓库根（即本工程根）
├── README.md            # 本文件
├── requirements.txt     # 依赖（按 t800 环境实测版本锁定）
├── config/              # 预留：独立配置文件（机器人配置在 mujoco/t800.yaml）
├── mujoco/              # MuJoCo 模型：t800.yaml + 机器人 t800 模型 + 场景（nav/warehouse）
├── model/               # 模型文件：行走策略 .mnn、Qwen3-VL 基座（符号链接）、VLM ckpt
├── doc/                 # 教程 tutorial.md + 论文 PDF + 示意图/评测 GIF
├── source/              # 全部代码（见下）
└── data/                # 生成物：样本集 / DAgger 数据 / 训练记录 / 视频（gitignore，可再生成）
```

`source/` 代码一览：

| 文件 | 环节 |
|---|---|
| `common/paths.py` `common/config.py` | 基础：路径常量（唯一来源）/ 机器人配置读取 |
| `data_gen/gen_data.py` `data_gen/vln_env.py` `data_gen/planner.py` `data_gen/preview.py` | 空地数据生成：数据工厂 / 瞬移渲染 / 占据网格+A* / 抽检可视化 |
| `data_gen/gen_data_room.py` | 房间域数据生成：MolmoSpaces 客厅（墙线栅格化 + 真实家具目标） |
| `sft/train.py` `sft/model.py` `sft/dataset.py` `sft/vlm_policy.py` `sft/eval_offline.py` | 模型与训练：SFT / Qwen3-VL+LoRA+回归头 / 数据加载 / 加载+预测 / 离线评测 |
| `deploy/closed_loop.py` `deploy/closed_loop_room.py` `deploy/nav_walker.py` `deploy/walker.py` `deploy/policy.py` `deploy/controller.py` | 闭环：空地/房间闭环评测 / 物理步进 NavWalker / 物理+策略步进 / MNN 策略 / 路点→速度指令 |
| `dagger/dagger.py` `dagger/collect.py` `dagger/collect_room.py` `dagger/expert.py` | DAgger：合并+回灌重训 / 在线采集 / 房间域采集 / A* 专家打标 |
| `viz/record_eval_video.py` `viz/record_eval_room.py` `viz/record_video.py` `viz/visualize.py` `viz/watch_demo.py` `viz/preview_room.py` | 可视化与演示 |

## 7. 更新日志

按 git tag 记录（历史已重置）：

| Tag | 内容 |
|---|---|
| **v0.0.0** | 首个版本快照：空地 VLN 全链路（A* 专家 → SFT → DAgger，闭环 SR 87.5%）、T800 行走底座（MNN 策略 + PD）、6 包经典布局 |

## 8. 参考

- [doc/tutorial.md](doc/tutorial.md) —— 唯一教程：环境准备 → 任务定义 → 数据生成 → SFT → 闭环 → DAgger → 领域知识 → 论文调研 → 结果汇总与复现命令
- [doc/papers/](doc/papers/) —— 三篇调研论文 PDF（InternNav/DualVLN、LightNav-0、Qwen-RobotNav）
- 机器人：[众擎 EngineAI T800 SDK](https://www.engineai.com.cn/)（MuJoCo 模型 + 官方 AMP 训练配方，仅参考口径）
- 场景数据集：[MolmoSpaces](https://huggingface.co/datasets/allenai/molmospaces)（AI2，MJCF 场景 + 占用图）、[SAGE-10k](https://huggingface.co/datasets/nvidia/SAGE-10k)（NVIDIA，室内场景生成）
