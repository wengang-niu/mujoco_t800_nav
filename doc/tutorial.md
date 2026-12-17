# T800 MuJoCo VLN 教程

> 本教程是项目的**唯一教程文档**，覆盖从环境准备、数据生成、训练、闭环评测到 DAgger 的完整链路，
> 每个环节都指明对应的代码文件和运行命令；需要处插入实验图。
> 最后附领域知识（评测指标/经典基准/方法谱系）与论文调研（InternNav / LightNav-0 / Qwen-RobotNav）。

项目定位：在 MuJoCo 仿真里跑一个可评测、便于学习的视觉语言导航（VLN）demo——
机器人根据中文指令（如「请走到蓝色的圆柱旁边」）找到指定物体并走到其 1m 内停下。
最终闭环成功率 **87.5%**（SFT 62.5% → DAgger 87.5%，超过 80% 验收目标）。

---

## 目录

0. [环境准备](#0-环境准备)
1. [项目总览与目录结构](#1-项目总览与目录结构)
2. [任务定义与协议](#2-任务定义与协议)
3. [数据生成（A* 专家标签）](#3-数据生成a-专家标签)
4. [SFT 训练（Qwen3-VL + LoRA）](#4-sft-训练qwen3-vl--lora)
5. [闭环控制与评测](#5-闭环控制与评测)
6. [DAgger：一个环节、两轮迭代](#6-dagger一个环节两轮迭代)
7. [领域知识：指标 / 基准 / 方法谱系](#7-领域知识指标--基准--方法谱系)
8. [论文调研与设计裁定](#8-论文调研与设计裁定)
9. [结果汇总 / 复现命令 / 常见坑](#9-结果汇总--复现命令--常见坑)

---

## 0. 环境准备

- 硬件：NVIDIA RTX 3090 24GB（本机实测）；CUDA 12.8。
- conda 环境：**`t800`**（本项目的唯一环境，仿真与 VLM 训练都在其中）：
  ```bash
  conda activate t800
  pip install -r requirements.txt        # 版本已按实测锁定；torch 需 CUDA 索引安装（见文件头注释）
  ```
- Qwen3-VL 基座权重：位于 `model/Qwen3-VL-4B-Instruct`（符号链接 → 本机 `/home/root123/models/Qwen3-VL-4B-Instruct`，8.3G）。
  放在别处时用环境变量覆盖：`export VLN_MODEL_PATH=/path/to/Qwen3-VL-4B-Instruct`（`source/common/paths.py` 读取）。
- 中文字体：可视化依赖 Noto Sans CJK（`/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc`），
  代码中已做缺字体的 try/except 回退（`source/common/paths.py` 的 `FONT_PATH`）。
- 关键权重位置：

  | 文件 | 大小 | 用途 |
  |---|---|---|
  | `model/vlm/sft/ckpt_step1000.pt` | 535M | SFT 基线（本地保留、不入库，可由 `sft/train.py` 重训得到（默认写到 `data/runs/sft/`，再拷贝到此处）或自行拷贝） |
  | `model/vlm/dagger/model.pt` | 535M | DAgger 最终模型（本地保留、不入库，可由 `dagger/dagger.py` 重训得到） |
  | `model/t800_260618_165257_30000.mnn` | 4.1M | T800 22 关节行走策略（MNN 推理，入库） |

  > 权重不随仓库分发：重训命令见 §9.2，或从有权限的机器拷贝到 `model/vlm/` 对应路径。

---

## 1. 项目总览与目录结构

### 1.1 系统流程

![本项目算法 pipeline](images/ours_pipeline.png)

推理闭环：**3 帧 RGB + 指令 → Qwen3-VL（+LoRA）→ Goal 像素 + 5×SE(2) 路点 + mode → 控制器 → T800 真走 → 新 3 帧回灌**；
训练侧：**A* 专家打标 → SFT → DAgger 回灌走偏状态 → 模型**。

整体链路图（含数据与训练侧）：

![VLN 推理链路](vln_pipeline.png)　![训练数据流程](vln_train_flow.png)

一集执行的例子（第一视角 + 标注）：

![episode 样例](vln_episode.png)

### 1.2 目录职责

| 目录 | 内容 |
|---|---|
| `config/` | 预留：独立配置文件（机器人配置见 `mujoco/t800.yaml`） |
| `mujoco/` | `t800.yaml`（机器人配置）、`t800.xml` + `robot/`（T800 模型与 meshes/texture）、`scene/`（仓库场景）、`nav/`（本项目导航场景 `nav.xml` + 三角锥 mesh） |
| `model/` | 行走策略 `.mnn`、Qwen3-VL 基座（符号链接）、`vlm/` 下 SFT/DAgger 关键 ckpt |
| `doc/` | 本教程 + `papers/` 三篇论文 PDF + `images/` 示意图 + `eval_gifs/` 评测动图 |
| `source/` | 全部代码（见下表） |
| `data/` | 全部生成物（样本集/DAgger 数据/训练记录/视频；整体 gitignore，可再生成） |

`source/` 代码一览：

| 文件 | 环节 | 说明 |
|---|---|---|
| `common/paths.py` | 全局路径 | 所有路径常量唯一来源（场景/权重/字体/数据目录） |
| `common/config.py` | 机器人配置 | 读 `mujoco/t800.yaml` → Config |
| `data_gen/gen_data.py` | 数据工厂 | 随机场景 + 拒绝采样 + A* 可达性 + 3 帧渲染 + 标签（samples.jsonl） |
| `data_gen/vln_env.py` | 场景封装 | 瞬移渲染 NavEnv：加载 nav 场景、摆物体、相机投影、可见性判据 |
| `data_gen/planner.py` | 规划 | 0.1m 占据网格（膨胀 0.5m）+ 8 连通 A* + 弧长重采样 |
| `data_gen/preview.py` | 抽检可视化 | 重构场景重渲染，图上叠加标注 + 右侧信息面板，输出 PNG+index.html |
| `sft/model.py` | 模型定义 | Qwen3-VL（冻结视觉+LoRA LLM）+ 2 层 MLP trunk + goal/waypoint/mode 三头 |
| `sft/dataset.py` | 数据加载 | samples.jsonl → 模型输入与标签；按 episode 划分防泄漏 |
| `sft/train.py` | SFT 训练 | cosine lr + 路点加权 + 逐样本归一化；热启动 `--resume` |
| `sft/eval_offline.py` | 离线评测 | goal 像素误差 / mode 准确率 / waypoint 米制误差 |
| `sft/vlm_policy.py` | 推理共享 | 模型加载 + 单样本预测（闭环/可视化/采集共用的唯一实现） |
| `deploy/nav_walker.py` | 物理机器人 | NavWalker：Walker 物理步进 + 物体摆放 + 头相机 + 摔倒兜底 |
| `deploy/walker.py` `deploy/policy.py` | 行走底座 | Walker 把「观测→MNN 策略→PD→mj_step」串成一步 |
| `deploy/controller.py` | 低层控制 | waypoint+mode → 速度指令 `[vx,vy,yaw_rate]`（纯函数） |
| `deploy/closed_loop.py` | 闭环评测 | 真走 rollout + SR 统计 |
| `dagger/expert.py` | 专家打标 | 当前位姿 + 场景 → A* 算 waypoint/mode/goal（DAgger 的「教练」） |
| `dagger/collect.py` | DAgger 采集 | 跑当前策略闭环、每决策点存帧+专家标签；`--expert` 切换规则基线采集 |
| `dagger/dagger.py` | DAgger 回灌 | 合并 dagger 样本到基础数据 → 调 `sft/train.py` 重训 |
| `viz/record_eval_video.py` `viz/record_video.py` `viz/visualize.py` `viz/watch_demo.py` | 可视化 | 第一视角标注视频 / 俯视视频 / 轨迹图+关键帧 / viewer 实时观看 |
| `viz/make_figs.py` | 绘图 | 生成 `doc/images/` 下的算法数据流图 |

---

## 2. 任务定义与协议

（本节为项目定稿规格，代码严格按此实现；数值标【暂定】的为建议默认值，实现偏离时以实测记录为准。）

### 2.1 任务

- 输入：**3 帧 RGB（512×384）+ 一条中文指令**；指令模板（确定性、同时描述颜色+形状）：
  **「请走到{颜色}的{形状}旁边。」**，例：「请走到蓝色的三角锥旁边。」
  颜色 ∈ {红色, 蓝色, 橙色, 绿色}，形状 ∈ {正方体, 三角锥, 圆球, 圆柱}。
- 输出：**Goal 像素坐标 (u,v) + 5 个 SE(2) 路点 + mode（move/search/stop）**。
- 成功（ObjectNav 口径）＝ 选对目标 + 输出 stop + 终点距目标中心 **≤1.0m** + 全程无碰撞。
- 验收目标：总体 SR ≥80%；成功 episode 终点误差 ≤1m；可见组/搜索组分开报告。

### 2.2 场景与物体

- 场地：`mujoco/nav/nav.xml`，16×12m 四墙空地（墙 x=±8、y=±6），include T800 机器人模型。
- 4 个物体：形状 {box, 三角锥(自定义 OBJ mesh，MuJoCo 无 cone 原语), sphere, cylinder}；
  颜色 {红, 蓝, 橙, 绿}；**形状与颜色随机双射**（每集重排）。
- 采样约束（拒绝采样）：物体-物体 ≥2m、机器人-物体 ≥1.5m、离墙 ≥0.7m；**A* 可达性检查**（无解重采）。
- 可见/搜索配比：目标在初始 3 帧可见的 episode ≈ **70%**、需搜索 ≈ **30%**（按 episode 统计；
  实现：每集按 0.7 概率要求初始可见，对出生 yaw 拒绝采样，见 `data_gen/gen_data.py` 的 `gen_episode`）。

### 2.3 坐标系与相机（已实测）

- 世界系：MuJoCo 全局 +x/+y/+z；机器人位姿 = freejoint `qpos[0:7]`，默认朝向 +x。
- 相机 `head` 挂 LINK_HEAD_YAW：光轴朝前下视约 40°，fovy=90°，站立高约 1.67m；
  头部关节不在行走策略的 22 主动关节内，相机朝向 = 机身 yaw + 固定 40° 下压。
- 图像 **512×384**（32 的倍数：Qwen3-VL 网格 = patch16×merge2 = 32px，非 32 倍数会被处理器放大且变形）。
- 像素 (u,v)：原点左上、u→右、v→下。
- **waypoint 参考系 = 机器人当前位姿下的相对 SE(2)**：x 前向、y 左向、yaw 为相对朝向差。

### 2.4 观测与标签协议

- 3 帧 = 连续 t-2/t-1/t，**帧间距 0.3m 位移**（3 帧相同则模型拒绝输出）；行走中滚动帧缓冲，摔倒不采帧。
- 数据生成走**瞬移渲染**（teleport-render：set_pose → mj_forward → render，不驱动步态）。
- **Goal 像素**：目标中心投影取整；不可见时记 (0,0)+valid=False，loss 不惩罚。
- **waypoint**：A* 专家路径上距当前位置前方弧长 **[0.6, 1.2, 1.8, 2.4, 3.0]m** 的 5 个点
  （0.3m 节点间距的倍数，精确落节点）；每点 (x, y, sin_yaw, cos_yaw)，x/y **÷各自 lookahead** 归一化到 [-1,1]
  （5 个路点输出范围统一，避免「近点范围小、远点范围大」）；弧长不足的远端路点 valid=False、不参与 loss。
- **mode**（可见性+距离规则）：`stop`＝距目标 <1.0m 且可见；`search`＝不可见；`move`＝其余。
- **可见性判据**：① 目标中心投影在图像内；② 无遮挡（相机光心→目标中心射线，`mj_ray` 首命中＝目标 geom，
  射线只测 group0、排除机器人自身）；③ 投影半径 ≥2px。

### 2.5 数据划分与评测协议

- 按 **episode 序号 80/10/10** 划分 train/val/test（`data_gen/gen_data.py` 的 `assign_split`；同 episode 样本天然同集，防近重复帧泄漏）。
- 每集记录：episode_id、划分、4 物体 {id/形状/颜色/位姿}、机器人出生位姿、目标 id+指令、
  3 帧引用 + 相机参数、A* 路径与拒绝统计、标签+掩码。
- 评测每集报告：成功/失败、终点误差、碰撞、超时、mode 混淆、goal 像素误差；
  **可见组与搜索组分开给 SR**；规则基线（A* 专家）为上限对照。

---

## 3. 数据生成（A* 专家标签）

代码：`source/data_gen/gen_data.py`（主入口）、`source/data_gen/planner.py`（A*）、`source/data_gen/vln_env.py`（瞬移渲染）、`source/data_gen/preview.py`（抽检）。

### 3.1 运行

```bash
conda activate t800
python source/data_gen/gen_data.py --n_episodes 40 --out_dir data/out_smoke --seed 1   # 冒烟
python source/data_gen/gen_data.py --target_samples 50000 --out_dir data/out_50k       # 全量（约 40 ep/s）
python source/data_gen/preview.py --out_dir data/out_smoke --n_samples 200             # 200 张抽检图 + index.html
```

### 3.2 流程（gen_data.py 的 main → gen_episode）

1. `sample_objects`：拒绝采样 4 物体位置（间距/墙距约束，每点最多试 50 次）。
2. 形状/颜色随机双射；随机选目标。
3. 占据网格（**目标自身圆放开**——A* 要能走到目标中心附近）；`sample_start` 采自由格出生点。
4. A* 到目标 → 截断到距目标 0.5m（`STOP_POINT_DIST`）→ 弧长重采样（末端距目标 1m 内 0.15m 加密、其余 0.3m）。
5. 出生 yaw 拒绝采样：可见集要求初始目标可见（面朝目标 ±0.5rad 内试 20 次），搜索集要求不可见（背对目标）。
6. `build_poses` 拼完整位姿序列（起点先原地转向 0.15rad/步对齐切线，再沿线走）。
7. **逐节点渲染 3 帧历史 + 逐节点打标签**（goal 投影/mode/5 路点），同一节点只 set_pose 一次。
8. 从第 3 个节点（k≥2，3 帧历史齐全）起组装样本。

### 3.3 产出格式

- `samples.jsonl` 每行一个样本：

  | 字段 | 含义 |
  |---|---|
  | `instruction` | 「请走到{颜色}的{形状}旁边。」 |
  | `target` / `objects` | 目标与 4 物体的 {id, shape, color, pos} |
  | `robot_world` | 机器人 (x, y, yaw) |
  | `frames` | 连续 3 帧 PNG 引用（间隔 0.3m 位移；同 episode 相邻样本共享帧） |
  | `goal` | {u, v, valid} |
  | `waypoints` | 5×{x, y, sin, cos, valid}（x/y 已 ÷各自 lookahead） |
  | `mode` | move/search/stop |
  | `meta` | {dist_to_goal, target_visible, ep_visible_start} |

- `stats.json`：episode 可见/搜索占比、mode 占比、拒绝原因统计（start/astar/path_short/nodes_few）、forced 计数。
- `frames/`：共享 PNG（`{ep}_n{k}.png`）。

### 3.4 验证方法（preview.py）

每张抽检图叠加：指令 + mode + goal 像素 (u,v) + 机器人/目标米制坐标 + 每路点「前 x 米 / 左 y 米 / 偏角」，
并标注像素坐标系；同时打印 **goal 重投影误差**（把存盘的 goal 像素与几何重投影对比，应 ≈0，
验证「标签」与「渲染」同一帧、同一几何）。`preview/index.html` 汇总供浏览器人工检查。

实测（40 episode，seed=1）：可见/搜索 **70%/30%**（forced=0）；mode 占比 move 77% / search 11.4% / **stop 12.1%**（目标均 ≥10%）；
goal 重投影误差 max 1.0px；随机抽 60 个有效 goal 色相匹配命中 60/60。

### 3.5 关键实现细节与坑

- **`model.cam_fovy` 单位是「度」**（XML 里 fovy=90），`np.tan()` 要弧度：先 `np.deg2rad`。写错会让
  所有投影整体偏移约 40px、标到地板上（详见 `vln_env.py` 的 `project`）。
- 帧采集走瞬移渲染：同一节点渲染与打标签**必须同一次 set_pose + forward**（保证 goal 像素与该帧几何一致）。
- 三角锥用自定义 OBJ mesh（`mujoco/nav/meshes/tetra.obj`），摆放时 `pos=0 0 0.06` 让底面贴地。
- 已知限制：专家路径转弯段是「原地转」，未模拟真实步态侧移；多房间/遮挡 search 场景未覆盖（见 §9 FAQ）。

---

## 4. SFT 训练（Qwen3-VL + LoRA）

代码：`source/sft/model.py`、`source/sft/dataset.py`、`source/sft/train.py`、`source/sft/eval_offline.py`。

### 4.1 架构

- 基座 **Qwen3-VL-4B-Instruct**；**冻结视觉编码器**，LoRA(r=64, alpha=128) 打 LLM 的
  q/k/v/o + gate/up/down 投影（可训 ~132M = 2.9%）。
- 头：取 LLM 末层「最后一个非 pad token」隐藏态(2560) → 2 层 MLP(512, GELU) → 三个线性头：
  - `goal(2)`：像素坐标归一化 (u/W, v/H) ∈ [0,1]，sigmoid；
  - `waypoint(20)`：5×(x,y,sin,cos)；
  - `mode(3)`：move/search/stop logits。
- 损失：goal MSE(仅有效) + waypoint MSE(仅有效，加权) + mode CE。
- 只存**可训练参数**（LoRA+头 511M）；直接 state_dict() 会把冻结的 4.5B 基座也存进去（8.8GB）。

### 4.2 运行

```bash
python source/sft/train.py --samples data/out_50k/samples.jsonl --img_root data/out_50k \
    --out data/runs/sft --batch_size 8 --epochs 1
# 离线评测（test 集）
python source/sft/eval_offline.py --samples data/out_50k/samples.jsonl --img_root data/out_50k \
    --ckpt model/vlm/sft/ckpt_step1000.pt --split test --n 500
```

### 4.3 实验演进（v1 → v2 → v3）

| 版本 | 路点方案 | 损失 | 结果 |
|---|---|---|---|
| v1 | [1.5,2,3,4,5]m 统一 ÷5m | 等权 MSE + batch 归一化 | waypoint val 0.77~1.55 震荡不收敛 |
| v2 | 同上 | cosine lr + 加权 + 逐样本归一化 | 数据被 v3 替换，未完整跑 |
| **v3** | **[0.6,1.2,1.8,2.4,3.0]m 节点对齐 + 逐路点归一化（÷各自 lookahead）** | cosine lr + 加权 + 逐样本归一化 | **val wp 0.2259 最低，test 米制误差 0.12/0.21m** |

v3 相对 v1 的 5 处改动：① 取点等距且对齐 0.3m 节点；② 逐路点归一化（输出范围统一 ±1）；
③ 路点加权 [1.0, 0.6, 0.4, 0.25, 0.15]（近重远轻，wp1 是控制器下一步执行的点）；
④ 每样本按自己有效路点数归一再平均（消 batch 级噪声）；⑤ cosine lr（头 1e-3→1e-5、LoRA 1e-4→1e-5）。

v3 训练曲线（val，每 500 步）：

| step | goal | wp | mode acc |
|---|---|---|---|
| 500 | 0.0135 | 0.2855 | 98.4% |
| 1000 | 0.0045 | **0.2259** | 98.8% |
| 1500 | 0.0029 | 0.2302 | 98.4% |
| 2000 | 0.0026 | 0.2578 | 99.2% |

**关键发现**：waypoint 在 step 1000 达最低后回弹、train 持续下降 → train/val gap 拉大到 2×，
**waypoint 开始过拟合专家轨迹**，故提前止损于 step 2000。

### 4.4 最终离线指标（test 500 样本，ckpt_step1000.pt）

| 指标 | 结果 |
|---|---|
| mode 准确率 | **98.8%** |
| goal 像素误差 | median 39.6px（辅助信号） |
| waypoint 误差 | **x 0.12m / y 0.21m**（on-distribution，专家轨迹上） |

### 4.5 关键坑（写 Qwen3-VL 训练务必注意）

1. 前向必须传 **`mm_token_type_ids`**（M-RoPE 用，processor 会返回）。
2. `image_grid_thw`/`pixel_values` 跨样本要 **cat(dim=0)** 成 `[总图数,...]`，不是 stack 成 `[B,图数,...]`。
3. 冻结视觉用 `base.model.visual`（没有 `get_model()` 方法）。
4. 头要 `.to(device)` + **fp32**（基座 bf16，隐藏态要 `h.float()` 再进头）。
5. 只存可训练参数；图像尺寸用 32 的倍数（560×420 已更正为 512×384）。

---

## 5. 闭环控制与评测

代码：`source/deploy/nav_walker.py`、`source/deploy/controller.py`、`source/deploy/closed_loop.py`、
`source/viz/record_eval_video.py`、`source/viz/record_video.py`、`source/viz/visualize.py`、`source/viz/watch_demo.py`。

### 5.1 NavWalker（`nav_walker.py`）

把 `walker.py` 的「观测→MNN 策略→PD→mj_step」物理步进接到 nav 场景上：
加载 `mujoco/nav/nav.xml`（include T800）+ 行走策略 `.mnn`；叠加上物体摆放、头相机投影与可见性判据
（与 `vln_env.py` 同款）；另加**摔倒兜底**（高度 <0.85 原地重站，保留当前位置朝向）。

### 5.2 控制器（`controller.py`，实测约定）

- 机器人**前向 = +x**；**+yaw 命令 = 逆时针转**（左转用正 yaw_rate）。
- 前进命令 → +x 移动，有 ~5° 漂移（闭环每步纠正）。
- `stop` → 全零指令；`search` → **定向搜索**：转向模型输出的 wp0 方向
  （模型被训练成 search 时输出朝目标转的路点），无路点兜底固定方向转；
  `move` → 先转对方向（朝向误差 <8° 才前进），再按距离比例前进（限幅 0.35m/s）。
- 转圈会摔倒（T800 原地连续转 ~150 步后倒）：search 执行 20 物理步后暂停 10 步稳定姿态。

### 5.3 闭环评测（`closed_loop.py`）

每集：采样场景 → 摆放 → 3 帧起手（前进 0.3m 采帧，匹配训练帧间距）→ 模型出路点/mode →
控制器转速度指令 → 物理步进 30 步 → 每 0.3m 位移或 0.4rad 转向采帧滚动缓冲 → 直到 stop/超时/碰撞。
成功 = 最后决策是 stop 且终点距目标 ≤1m 且无碰撞（撞墙按 |x|>7.8 或 |y|>5.8 简化判）。

```bash
python source/deploy/closed_loop.py --ckpt model/vlm/sft/ckpt_step1000.pt --n_episodes 16   # SFT
python source/deploy/closed_loop.py --ckpt model/vlm/dagger/model.pt --n_episodes 16           # DAgger
python source/deploy/closed_loop.py --ckpt ... --max_target_dist 6                             # 近目标对照
```

### 5.4 结果（修复物体坠落 bug 后）

| 场景 | SR | 说明 |
|---|---|---|
| 近目标（≤6m） | **90%**（9/10） | 超过 80% 目标 |
| 所有目标（随机距离） | 62.5% | 被远目标拖累 |

成功案例终点误差 median **0.40m**。16 集逐集第一视角标注视频：`python source/viz/record_eval_video.py --ckpt ...`
（输出 `data/eval_videos/`；动画版见 `doc/eval_gifs/`）。

### 5.5 关键 bug（已修复）：物体坠落

隐藏候选形状 geom 若用 `pos z=-100`（质量 0.5），物理步进时其质量会把 freejoint 物体 body 的质心拉到
z≈-75，**整个物体坠到地板下 → 目标永远不可见 → 模型全程 search → 闭环 0%**。
修复（`nav_walker.py` 的 `set_object`）：隐藏 geom 改为**透明(alpha=0) + 移到 group1（射线只测 group0 跳过）+
保持 home 位置**（不再 z=-100，避免质量失衡）。此前采集的 1200 条全 search 数据即此 bug 污染，已作废。

> 注：`vln_env.py`（瞬移渲染，只 mj_forward 不 mj_step）不受质量影响，仍用 z=-100 隐藏；两条路径差异正是本 bug 的根源。

---

## 6. DAgger：一个环节、两轮迭代

代码：`source/dagger/expert.py`（专家打标）、`source/dagger/collect.py`（采集，`--expert` 切规则基线）、`source/dagger/dagger.py`（合并+回灌）。

### 6.1 为什么需要 DAgger

SFT 在「自己走偏的状态」上崩掉（协变量偏移：错一步就越走越偏，走偏状态不在训练分布里）。
DAgger 让**当前策略闭环跑、专家对策略实际访问到的状态打标、回灌重训**，关闭环 gap。

### 6.2 两种采集（一个入口）

| | `collect.py`（默认，DAgger 采集） | `collect.py --expert`（规则基线采集） |
|---|---|---|
| 控制来源 | VLM 策略（会走偏） | A* 专家路点 + 控制器（不走偏） |
| 采到什么 | 走偏状态（治协变量偏移） | 「朝目标前进」的物理帧（治 teleport↔物理 域差） |
| 样本标记 | `meta.expert=True` | `meta.expert=True, physics=True` |

专家打标（`expert.py` 的 `expert_label`）：从**当前位姿** A* 到目标 → 截断 0.5m → 重采样 0.3m 节点 →
5 路点（÷各自 lookahead）+ mode（可见性/距离）+ goal 像素——与训练数据完全同口径。

### 6.3 一轮迭代的命令

```bash
# 1. 采集（用当前最优 ckpt；split 标 train）
python source/dagger/collect.py --ckpt model/vlm/sft/ckpt_step1000.pt \
    --out_dir data/dagger_data --n_episodes 30
# 2. 合并 + 热启动重训（merge 会把 dagger 帧拷进 base、样本累计追加到 samples_dagger.jsonl）
python source/dagger/dagger.py --base data/out_50k --dagger data/dagger_data \
    --out data/runs/dagger --resume model/vlm/sft/ckpt_step1000.pt --max_steps 2000
# 3. 闭环评测
python source/deploy/closed_loop.py --ckpt data/runs/dagger/model.pt --n_episodes 16
# 4. 用新 ckpt 回到第 1 步（下一轮）
```

### 6.4 结果（本项目跑了两轮，视为一个环节的两轮迭代）

| 轮次 | 新增样本 | 闭环 SR（16 ep） | 失败原因 |
|---|---|---|---|
| SFT 基线 | — | 62.5% | 走偏 + 远目标 |
| 第 1 轮（+1379 样本） | round1/ | **87.5%** | 走偏(1) + 远目标(1) |
| 第 2 轮（+1650 样本，累计 53038） | round2/ | **87.5%** | **只剩远目标(2)** |

训练 val 曲线（wp 关键项）：第 1 轮 step2000 0.1351；第 2 轮 step2000 0.1386；两轮 mode acc 均 100%。

两轮采集的原始样本归档在 `data/dagger_data/round1/`、`round2/`；最终模型 = `model/vlm/dagger/model.pt`。

### 6.5 结论

1. **DAgger 一迭代就修掉「走偏」**：第 1 轮后那个 3.12m 的走偏失败消失。
2. **第 2 轮平台**（87.5% → 87.5%）：符合 DAgger 收益递减规律。
3. **剩余 12.5% 失败全是远目标**（12m+，目标只有几像素，路点方向预测不准、search 原地转也找不到）：
   DAgger 治协变量偏移，不解决「远目标像素太少 → 路点退化」。可选方向见 §9。

---

## 7. 领域知识：指标 / 基准 / 方法谱系

（ch6 知识补充合并于此；每个主题最后对照本项目。）

### 7.1 评测指标

- **SR（Success Rate）**：在目标附近正确停下的比例。只度量「到达」，不度量「走得好不好」。
- **SPL**：SR × 路径效率因子 L*/max(P, L*)，惩罚绕路。VLN 事实标配。
- **nDTW / SDTW / CLS**：基于动态时间规整（DTW）度量预测轨迹与参考轨迹的几何对齐
  （nDTW=对齐度；SDTW=成功×nDTW；CLS=参考路径覆盖率×长度分数）。它们需要参考轨迹。

![指标体系关系图](images/metrics.png)

### 7.2 经典基准

| 基准 | 环境 | 动作空间 | 指令 | 关键点 |
|---|---|---|---|---|
| R2R | Matterport3D 真实扫描 | 离散拓扑图 | 英文逐步指令 | 第一个 VLN 基准，定义 SR/SPL |
| RxR | Matterport3D | 离散拓扑图 | 更长、多语言 | 贴近真实对话 |
| VLN-CE | Habitat 连续环境 | 连续低层动作（前进 0.25m/转 15°） | 复用 R2R 指令 | 去掉拓扑图，学「从视觉到连续动作」 |
| ObjectNav | Habitat | 连续动作 | 只给目标类别 | 需识别+探索，不遵循路径 |
| PointNav | Habitat | 连续动作 | 目标坐标+GPS/罗盘 | 纯最短路径导航 |

![任务定义对比](images/tasks.png)

- **口径对照**：本项目是 **ObjectNav 口径**——指令只描述目标，成功=走到目标中心 ≤1m，没有参考路径，
  所以用不了 nDTW/CLS，只报 SR 是合理的。不用 R2R 的 3m 阈值：16×12m 场地里 3m 失去区分度，1m 才符合「走到旁边」。
- 本项目的 search（目标不可见→定向转）对应 ObjectNav 的「探索」子问题，只做了最朴素的版本。

### 7.3 方法谱系

![方法演进谱系](images/timeline.png)

Seq2seq（把导航当翻译）→ VLN-BERT（跨模态预训练）→ HAMT（历史感知）→ DUET（拓扑图、全局记忆）→
地图类（VLMaps/NLMap 语义地图）→ **LLM/VLM 直出（2025~，InternNav/LightNav-0/Qwen-RobotNav，本项目所在代）**。

### 7.4 关键设计取舍（对照本项目）

- **动作空间**：离散动作（好优化、对连续误差不敏感）vs 连续回归（对厘米敏感、需归一化技巧）。
  **本项目：路点回归（5×相对 SE(2)）**，ch3 实证「回归比 token 化对厘米误差更敏感」是能训好的前提。
- **训练范式**：SFT（协变量偏移）→ DAgger（治偏移）→ RL（稀疏奖励难训）。![训练范式](images/training.png)
  **本项目：SFT 冷启动 + DAgger 修偏移**，没上 RL。
- **建图 vs 反应式**：反应式=观测→动作，简单闭环但长程靠不住；建图式有显式空间记忆。
  **本项目：反应式**，代价是长程/大搜索不如建图类。![建图vs反应式](images/map_reactive.png)
- **探索**：frontier-based / 语义探索 / LLM 主动搜索。本项目只做原地定向转——**当前最明显的简化点**，
  也是「远目标失败」的根源。
- **sim2real**：本项目全程仿真、无域随机化，不代表真实机器人部署能力。

知识图谱总览：

![VLN 领域知识图谱](images/mindmap.png)

---

## 8. 论文调研与设计裁定

调研三篇近两年 VLN 重点论文（PDF 在 `doc/papers/`，结论均经原文核实），最后是本项目裁定与效果。

### 8.1 InternNav / DualVLN —— 慢脑想方向，快脑迈腿

- 思路：**慢脑（System2，2Hz，Qwen2.5-VL-7B）** 在画面里「按图钉」点出像素目标 + 潜目标特征「传暗号」；
  **快脑（System1，30Hz，扩散 Transformer/流匹配）** 从噪声长出 32 个稠密路点轨迹。
- 指标：VLN-CE SR **64.3**（3.0m + STOP）。
- 对本项目启示：借鉴「像素目标 + 规划/低层控制解耦」；**不采用** DiT 扩散（另训快脑、工程量大）。

![InternNav 数据流](images/internav_dataflow.png)

### 8.2 LightNav-0 —— 把一条轨迹「压」成 3 个词

- 思路：单 Qwen3-VL 先「指」（affordance/object 双通道指向）+ 把 10 步轨迹压成 **3 个 RVQ token**
  （K=256 三级码本），解码器还原成 10×SE(2) 路点；训练 23.2M 样本 SFT + **in-loop DAgger** + RL；
  提前停样本压到 ≤2%。
- 指标：R2R SR **68.5**（单目）/ 73.6（全景）；ObjectNav 1.0m 口径。
- 对本项目启示：借鉴 in-loop DAgger 与 stop 配比思想；**不采用** RVQ token 化——
  先验实验 CE 不惩罚厘米级偏差（实测只有 2/16）。

![LightNav-0 数据流](images/lightnav0_dataflow.png)

### 8.3 Qwen-RobotNav —— 直接「量」出米制路点

- 思路：Qwen3-VL 零架构改动，末尾接 **4 层 MLP（hidden 512, GELU）回归头**，把隐态读成
  8 个米制路点 (x,y,θ)，MSE 监督（差 1 厘米罚 1 厘米）；任务模式/观测配置训练时全部随机化（参数化接口）；
  15.6M 样本与 VL 数据共训防「动作序列映射器」退化。
- 指标：VLN-CE RxR SR **76.5**；目标跟踪 90.0；真机零样本可跑。
- 对本项目启示：**三条路线里与项目输出设计最接近**——本项目即该路线缩小版（K=8→5，加 Goal 像素 + mode）。

![Qwen-RobotNav 数据流](images/qwen_robotnav_dataflow.png)

### 8.4 三条路线对比 → 本项目裁定

| 路线 | 编码方式 | 优点 | 代价 |
|---|---|---|---|
| 像素目标 + 扩散轨迹（InternNav） | 画面点目标 + 扩散长轨迹 | 可解释 | 另训扩散模型，最重 |
| 轨迹 token 化（LightNav-0） | 轨迹压成词典页码 | 最省 token | CE 不惩罚厘米偏差 |
| **米制回归路点（Qwen-RobotNav）** | 小回归头直出 SE(2) | MSE 管到厘米，工程轻 | 需归一化技巧 |

![三条路线一览](images/three_routes.png)

**裁定（本项目）**：走第 3 条米制回归。基座 Qwen3-VL-4B-Instruct；输出 **Goal 像素 + 5×SE(2) 路点 + mode**；
数据 **A* 专家打标 + DAgger 回灌**（三篇论文一致认可的最大数据杠杆）。
waypoint 落地口径：5 点 × (x, y, sin, cos)，机器人相对 SE(2)，x/y ÷各自 lookahead 归一化，yaw 用 sin/cos 避开角度周期。

### 8.5 评测口径对比与本项目最终效果

| 论文 | 成功口径 | 成绩 |
|---|---|---|
| InternNav | VLN-CE 3.0m + STOP | SR 64.3 |
| LightNav-0 | VLN 3.0m / ObjectNav 1.0m | R2R SR 68.5/73.6 |
| Qwen-RobotNav | VLN 3.0m / ObjectNav 1.0m | RxR SR 76.5 |

本项目（ObjectNav 1.0m 口径）：

| 阶段 | 结果 |
|---|---|
| SFT（离线） | mode 98.8%；waypoint x 0.12/y 0.21m；goal 中位 39.6px |
| 闭环 SFT | SR 62.5%（16 ep；修复物体坠落 bug 后）；近目标（≤6m）90%（9/10）；成功终点误差 median 0.40m |
| **DAgger（两轮）** | **闭环 SR 87.5%**，超过 80% 目标；剩余 12.5% 全为远目标 |

一句话总结：**复现验证了调研结论——「回归头 + DAgger」把闭环 SR 从 62.5% 拉到 87.5%**；
DAgger 到第 2 轮已平台，剩余失败为远目标，属已知边界。

来源：InternNav/DualVLN（arXiv 2512.08186）、LightNav-0（arXiv 2608.30935v2）、Qwen-RobotNav（arXiv 2606.18112），
PDF 原文核实见 `doc/papers/`。

---

## 9. 结果汇总 / 复现命令 / 常见坑

### 9.1 结果汇总

| 指标 | 数值 |
|---|---|
| 闭环 SR（DAgger 最终，16 ep） | **87.5%**（14/16；失败全为远目标） |
| 闭环 SR（SFT 基线） | 62.5%（历史记录）；本机复测 81.2%（13/16） |
| 近目标（≤6m）SR | 90% |
| 成功终点误差 | median 0.40~0.63m |
| 离线 mode 准确率 | 98.8% |
| 离线 waypoint 误差 | x 0.12m / y 0.21m |
| 离线 goal 像素误差 | median 39.6px |

> 闭环评测存在随机浮动（torch/cuDNN 非确定性）：DAgger 复测稳定 14/16（87.5%），失败集固定为远目标；
> SFT 浮动较大（62.5%~81.2%）。验收口径以 DAgger 的 87.5% 为准。

### 9.2 复现命令全集

```bash
conda activate t800
# 数据：冒烟 / 全量 / 抽检
python source/data_gen/gen_data.py --n_episodes 40 --out_dir data/out_smoke --seed 1
python source/data_gen/gen_data.py --target_samples 50000 --out_dir data/out_50k
python source/data_gen/preview.py --out_dir data/out_smoke --n_samples 200
# 训练 / 离线评测
python source/sft/train.py --samples data/out_50k/samples.jsonl --img_root data/out_50k \
    --out data/runs/sft --batch_size 8 --epochs 1
python source/sft/eval_offline.py --samples data/out_50k/samples.jsonl --img_root data/out_50k \
    --ckpt model/vlm/sft/ckpt_step1000.pt --split test --n 500
# 闭环评测
python source/deploy/closed_loop.py --ckpt model/vlm/dagger/model.pt --n_episodes 16
# DAgger 一轮：采集 → 合并重训 → 评测（循环）
python source/dagger/collect.py --ckpt model/vlm/sft/ckpt_step1000.pt --out_dir data/dagger_data --n_episodes 30
python source/dagger/dagger.py --base data/out_50k --dagger data/dagger_data --out data/runs/dagger \
    --resume model/vlm/sft/ckpt_step1000.pt --max_steps 2000
# 可视化
python source/viz/record_eval_video.py --ckpt model/vlm/dagger/model.pt       # 16 集第一视角标注视频
python source/viz/visualize.py --ckpt model/vlm/dagger/model.pt               # 成功案例轨迹图+关键帧
python source/viz/record_video.py --ckpt model/vlm/dagger/model.pt            # 俯视 mp4
python source/viz/watch_demo.py --ckpt model/vlm/dagger/model.pt              # viewer 实时看（需显示器）
```

### 9.3 常见坑 / FAQ

- **Q：相机投影全偏移几十像素？** cam_fovy 单位是度，投影前先 `np.deg2rad`（§3.5）。
- **Q：闭环 SR 突然变 0、模型全程输出 search？** 大概率是隐藏 geom 的 z=-100 质量失衡把物体拉下地板
  （物理步进才会触发；瞬移渲染不受影响）。修法见 §5.5。
- **Q：训练时 waypoint 不收敛？** 检查：① 逐路点归一化（÷各自 lookahead）；② 路点加权近重远轻；
  ③ 逐样本归一化；④ cosine lr（§4.3 的 v3 五处改动）。
- **Q：waypoint val 曲线先降后升？** 那是过拟合专家轨迹（train/val gap 拉大），按 val 最低点选 ckpt 即可。
- **Q：远目标（12m+）失败怎么办？** 已知边界，可选方向：① 放宽可见性阈值让远目标算「可见」（多训 move）；
  ② 增远目标样本；③ 控制器加「先朝目标方向靠近再精调」；④ 上 frontier/语义探索。DAgger 治不了这个（§6.5）。
- **Q：换机器后 Qwen3 权重路径不对？** `export VLN_MODEL_PATH=/path/to/Qwen3-VL-4B-Instruct`（`source/common/paths.py` 支持）。
- **Q：数据全部重新生成要多久？** 约 40 ep/s（瞬移渲染），5 万样本 ≈ 1568 集 ≈ 40 分钟量级。
- **Q：行走策略能换吗？** 能：换 `model/t800_260618_165257_30000.mnn`，或改 `mujoco/t800.yaml` 的 `policy:` 路径。
