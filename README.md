# T800 MuJoCo 视觉语言导航（VLN）

基于 MuJoCo 仿真的 T800 人形机器人视觉语言导航：机器人根据自然语言指令（如 **"请走到蓝色的圆柱旁边。"**），
在随机生成的场景中找到目标物体，并走到它 **1m 以内**（ObjectNav 口径：选对目标 + 终点距物体中心 ≤1m + 输出 stop）。

采用 **「VLM → waypoint 轨迹 → 局部跟踪」分层架构**：视觉语言模型输出目标像素与一串路点，
低层控制器驱动 22 关节行走策略逐步执行，闭环迭代直至到达目标。

## 结果

| 指标 | SFT 基线 | +DAgger |
|---|---|---|
| 闭环成功率（SR，终点 ≤1m） | 62.5% | **87.5%** |
| 成功案例终点误差中位数 | — | **0.40m** |

> 验收目标 80%，DAgger 两轮迭代后达到 87.5%。剩余失败为远目标（12m+ 目标像素太少、路点方向预测不准）。

**数据样例**（3 帧 RGB 观测 + 指令 + 监督标签）：

![episode 样例](doc/vln_episode.png)

## 评测视频（16 集全）

闭环评测逐集录屏 GIF（开始 → 行进 → 结束）：顶部文字为指令与当前 mode（move/search/stop），
蓝圈 1–5 为模型预测的路点，红十字为起点。原始 mp4 见 [vln/ch4/eval_videos/](vln/ch4/eval_videos/)。

**成功案例（14/16，终点误差 0.41~0.77m）**：

| | |
|---|---|
| **ep00** OK · 0.54m<br>![ep00](doc/eval_gifs/ep00_OK_0.54m.gif) | **ep02** OK · 0.53m<br>![ep02](doc/eval_gifs/ep02_OK_0.53m.gif) |
| **ep03** OK · 0.66m<br>![ep03](doc/eval_gifs/ep03_OK_0.66m.gif) | **ep04** OK · 0.72m<br>![ep04](doc/eval_gifs/ep04_OK_0.72m.gif) |
| **ep06** OK · 0.49m<br>![ep06](doc/eval_gifs/ep06_OK_0.49m.gif) | **ep07** OK · 0.77m<br>![ep07](doc/eval_gifs/ep07_OK_0.77m.gif) |
| **ep08** OK · 0.62m<br>![ep08](doc/eval_gifs/ep08_OK_0.62m.gif) | **ep09** OK · 0.58m<br>![ep09](doc/eval_gifs/ep09_OK_0.58m.gif) |
| **ep10** OK · 0.74m<br>![ep10](doc/eval_gifs/ep10_OK_0.74m.gif) | **ep11** OK · 0.41m<br>![ep11](doc/eval_gifs/ep11_OK_0.41m.gif) |
| **ep12** OK · 0.60m<br>![ep12](doc/eval_gifs/ep12_OK_0.60m.gif) | **ep13** OK · 0.67m<br>![ep13](doc/eval_gifs/ep13_OK_0.67m.gif) |
| **ep14** OK · 0.67m<br>![ep14](doc/eval_gifs/ep14_OK_0.67m.gif) | **ep15** OK · 0.49m<br>![ep15](doc/eval_gifs/ep15_OK_0.49m.gif) |

**失败案例（2/16）**：

| | |
|---|---|
| **ep01** FAIL · 3.12m<br>路点走偏，停在 3m 外<br>![ep01](doc/eval_gifs/ep01_FAIL_3.12m.gif) | **ep05** FAIL · 12.46m<br>远目标像素太少，卡在 search<br>![ep05](doc/eval_gifs/ep05_FAIL_12.46m.gif) |

## 系统架构（推理链路）

![VLN 推理链路](doc/vln_pipeline.png)

分层设计的意义：VLM 只负责"看懂指令 + 规划路点"，不直接输出关节动作；
低层控制与行走策略负责"稳定地走到路点"。各层可独立调试，也把控制上的不确定性
（人形行走漂移、原地转向易摔）和语义理解解耦。

**三种模式**（模型输出的 mode 头）：
- `move`：目标可见，沿路点向目标走；
- `search`：目标不可见，转向/搜索直到看见目标；
- `stop`：到达目标（≤1m），停车。

## 方法与训练

![VLN 训练数据流程](doc/vln_train_flow.png)

- **A\* 专家数据**：随机场景 + 拒绝采样保证可达，A\* 在占用栅格上规划路径，
  沿路径按节点间距倍数取 5 个路点（SE(2)，机器人相对坐标），共 **5 万样本**。
- **SFT**：Qwen3-VL-4B 冻结视觉 + LoRA 微调，MLP 头回归 Goal 像素与路点、分类 mode。
- **DAgger**：SFT 模型自己闭环走会走偏（协变量偏移）——用策略采"走偏状态"、
  A\* 专家重新打标、回灌重训，一迭代就把走偏问题修掉。

## 技术要点

| 维度 | 选择 |
|---|---|
| 基座模型 | Qwen3-VL-4B-Instruct（冻结视觉 + LoRA r64） |
| 输出 | Goal 像素 (u,v) + 5×SE(2) 相对路点 + mode 三分类 |
| 专家数据 | A\* 占用栅格规划，节点对齐取点，5 万样本 |
| 训练 | SFT → DAgger 迭代（cosine lr、逐路点归一化 + 加权） |
| 局部控制 | 比例控制器：路点 → [vx, vy, yaw_rate] 速度指令 |
| 执行 | 22 关节 MNN 行走策略 + PD 力矩，MuJoCo 4.0 物理仿真 |
| 评测 | 闭环 SR（1m ObjectNav 口径）+ 终点误差 |

## 章节索引（vln/）

完整的教程、代码与实验记录按章节组织，每章有独立 README：

| 章节 | 内容 |
|---|---|
| [ch1 调研与系统规格](vln/ch1/) | 三篇主流 VLN 论文调研（InternNav / LightNav-0 / Qwen-RobotNav）+ 任务/数据/输出协议 |
| [ch2 场景与数据生成](vln/ch2/) | 随机场景 + A\* 专家 + 5 万监督样本生成与可视化 |
| [ch3 小规模 SFT](vln/ch3/) | Qwen3-VL-4B + LoRA 训练、loss 设计、waypoint 归一化 |
| [ch4 低层控制整合](vln/ch4/) | 路点 → 速度指令 → 闭环评测（含关键 bug 修复记录） |
| [ch5 DAgger](vln/ch5/) | 在线采集走偏状态回灌重训，SR 62.5% → 87.5% |
| [ch6 知识图谱](vln/ch6/) | VLN 领域知识补充：评测指标、经典基准、方法谱系、设计取舍 |

## 快速开始

```bash
# 1. 环境（conda: t800，依赖见 requirements.txt）
conda activate t800

# 2. 拉取最优 checkpoint（535MB，走 Git LFS）
git lfs pull

# 3. 闭环 demo：跑到目标旁边（16 个 episode，含评测统计）
cd vln/ch4
python closed_loop.py --ckpt ../ch3/runs/dagger_v2/model.pt --n_episodes 16
```

数据生成、训练、DAgger 迭代的完整命令见各章 README（[ch2](vln/ch2/README.md)、
[ch3](vln/ch3/README.md)、[ch5](vln/ch5/README.md)）。

## 仓库结构

```
vln/            # VLN 项目主体（ch1~ch6 教程、代码、结果）
mujoco/         # T800 人形机器人 MJCF + mesh + 贴图 + 场景
model/          # 22 关节 MNN 行走策略权重
source/         # 行走基础：Walker 编排 + MNN 推理 + PD
config/         # 仿真参数（关节/PD/观测缩放等）
doc/            # 文档配图 + 三篇参考论文 PDF
```

## 资产来源

- 机器人 MJCF / mesh 来自 [engineai-robotics/engineai_robotics_native_sdk](https://github.com/engineai-robotics/engineai_robotics_native_sdk)（仅保留 T800 所需子集）。

## 参考

- InternNav / DualVLN（arXiv 2512.08186）、LightNav-0（arXiv 2608.30935）、Qwen-RobotNav（arXiv 2606.18112），原文 PDF 见 [doc/](doc/)。
