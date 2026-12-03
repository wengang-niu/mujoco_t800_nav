# ch2 场景与数据生成

用随机场景 + 拒绝采样 + A* 可达性检查，产出带监督标签的 VLN 数据集（3 帧 RGB + Goal/waypoint/mode）。

## 目录结构

```
ch2/
  scene/nav_v1.xml        # 16×12m 空地 + 4 墙 + 4 物体（每物体 4 形状候选 geom）
  scene/meshes/tetra.obj  # 三角锥自定义 mesh（MuJoCo 无 cone 原语）
  vln_env.py              # NavEnv：加载/摆放/渲染/相机投影/可见性判据
  planner.py              # 占据网格 + A* + 弧长重采样
  gen_data.py             # 数据工厂主入口
  preview.py              # 抽检可视化（叠加 Goal/waypoint/mode）
  out_smoke/              # 本轮产出（可重新生成）
```

## 运行

```bash
conda activate t800
cd vln/ch2
python gen_data.py --n_episodes 40 --out_dir out_smoke --seed 1   # 生成数据集
python preview.py --out_dir out_smoke --n_samples 200             # 生成 200 张抽检图 + index.html
```

`preview.py` 每张图叠加：**自然语言指令 + mode + goal 像素坐标 (u,v) + 机器人/目标米制坐标 (x,y,yaw)
+ 每个路点的机器人相对米制（前/左/偏角）**，并标注像素坐标系（原点左上，u→右，v→下）。
同时打印 **goal 重投影误差**（应 ≈0，验证"存盘的 goal 像素"与"几何重投影"一致）。
`out_smoke/preview/index.html` 汇总全部抽检图（浏览器打开人工检查）。

## 产出说明

- **samples.jsonl**：每行一个样本。字段：
  - `instruction`「请走到{颜色}的{形状}旁边。」、`target`（形状/颜色）、`objects`（4 物体形状/颜色/位姿）
  - `robot_world`（x/y/yaw）、`frames`（连续 3 帧 PNG，间隔 0.3m 位移）
  - `goal`（u/v/valid）、`waypoints`（5×相对 SE(2)，x/y 归一化 /5.0，yaw sin/cos，`valid` 掩码）
  - `mode`（move/search/stop）、`meta`（距目标、目标可见、ep 初始可见）
- **stats.json**：采样统计（episode 可见/搜索占比、mode 占比、拒绝/A* 失败、forced）
- **frames/**：共享帧（同 episode 相邻样本复用）

## 关键实现决策（对应 ch1 规格）

| 项 | 取值 |
|---|---|
| 物体形状/颜色 | 4 形状×4 颜色**随机双射**；三角锥用自定义 OBJ mesh（MuJoCo 无 cone 原语，`pos=0 0 0.06` 让底面贴地） |
| 间距约束 | 物体-物体 ≥2m、机器人-物体 ≥1.5m、离墙 ≥0.7m（拒绝采样） |
| 可达性 | 占据网格（0.1m，膨胀 0.5m）+ A* 8 连通；无解重采 |
| 可见/搜索配比 | 每 episode 以 0.7 概率要求目标初始可见，对出生 yaw 拒绝采样（上限 20 次）；命中率见 stats `forced` |
| 可见性判据 | 视野内 + **无遮挡**（mj_ray 首命中 = 目标 geom，射线只测 group0 排除机器人自身）+ 投影半径 ≥2px |
| stop 标签 | 距目标中心 < 1.0m 且可见（已定，与评测一致）；专家路径终点 0.5m，末端 0.15m 加密 |
| waypoint | 机器人相对 SE(2)，前方弧长 [1.5,2,3,4,5]m，x/y 除以 5.0 归一化 |
| 帧采集 | **瞬移渲染**（set_pose → mj_forward → render，不驱动步态）；3 帧 t-2/t-1/t |

## 本轮验证结果（40 episode，seed=1）

- episode 可见/搜索：**70% / 30%**（目标 70/30，forced=0）
- mode 占比：move 77% / **search 11.4%** / **stop 12.1%**（目标均 ≥10%）
- goal 重投影误差：max 1.0px（标签与几何投影一致）
- **goal 落在目标物体上**：色相匹配命中 60/60（随机抽 60 个有效 goal）
- 投影自检：相机光轴前向点精确落在图像中心 (280,210)

## 关键坑（写投影代码务必注意）

- **`model.cam_fovy` 单位是「度」**（XML 里 fovy=90），`np.tan()` 要的是弧度。直接用会导致焦距
  算错（210→129.6），所有 goal/路点的像素投影整体偏移约 40px、标到地板上。修法：`np.deg2rad(cam_fovy)`。

## 已知限制 / 下一步（ch3）

- 数据规模：本轮 40 episode ≈ 1.3k 样本，仅验证链路；训练前需扩量并做 train/val/test 种子隔离。
- 帧采集：专家路径转弯段为"原地转"（位置不变、朝向变），未模拟真实步态侧移——ch3/ch4 闭环时再对拍。
- search 样本主要来自"目标初始不可见"episode 的起步段，与遮挡无关（空地遮挡少）；多房间场景（MolmoSpaces）可补遮挡 search，暂缓。
- 共享帧去重已实现（相邻样本复用），全量时可按需增采样密度。

## 验收清单（对应 ch1 → 进入 ch3 条件）

- [x] 约束检查与采样比例有记录（stats.json）
- [x] 标签抽检通过（goal 重投影 <1px，preview 可视化）
- [x] 小规模样例数据 + 采样统计 + 可视化齐全
- [ ] 人工确认后进入 ch3（小规模 SFT）
