# ch5 DAgger（数据集聚合）+ 规则基线物理数据

SFT 在"自己走偏的状态"上崩掉（mode 掉回 search + 路点走偏），DAgger 用**当前策略闭环采状态 + A* 专家打标**回灌重训，关闭环 gap。

同时补**规则基线物理数据**：跳过 VLM，用 A* 专家 + 控制器让机器人"真走"采物理帧，治 teleport(站立)↔物理(走路) 域差。两者互补：DAgger 治协变量偏移，物理数据治域差。

## 文件

```
ch5/
  expert.py           # 专家打标：给定当前位姿 + 场景，A* 算出 waypoint/mode/goal
  collect.py          # DAgger 采集：跑 VLM 策略闭环（会走偏），每决策点存帧 + 专家标签
  collect_expert.py   # 规则基线采集：A* 专家直接控制真走（不走偏），采物理专家帧
  dagger.py           # 回灌：合并帧/样本到基础数据 → train_sft_v2 重训（支持 --resume 热启动）
```

## 两种采集的区别

| | collect.py（DAgger） | collect_expert.py（规则基线） |
|---|---|---|
| 控制来源 | VLM 策略（会走偏） | A* 专家（不走偏） |
| 采到什么 | 走偏状态（治协变量偏移） | "朝目标前进"的物理帧（治域差） |
| 用途 | 教模型在偏离处也往目标走 | 消除 teleport↔物理帧差异 |

## DAgger 循环（每轮）

```bash
cd vln/ch5
# 1. 采集（用当前最优 ckpt）
python collect.py --ckpt ../ch3/runs/v3/ckpt_step1000.pt --out_dir dagger_data --n_episodes 30
# 1b. 也可并行采物理专家数据
python collect_expert.py --out_dir expert_data --n_episodes 30

# 2. 合并 + 热启动重训
python dagger.py --base ../ch2/out_50k --dagger dagger_data --out ../ch3/runs/dagger_v1 \
    --resume ../ch3/runs/v3/ckpt_step1000.pt --max_steps 2000

# 3. 评测闭环 SR（ch4）
cd ../ch4 && python closed_loop.py --ckpt ../ch3/runs/dagger_v1/model.pt --n_episodes 16

# 4. 回到第 1 步，用新 ckpt 继续（多轮迭代）
```

## 关键设计

- **专家标签**：A* 从"当前位姿"到目标 → 5 路点（robot 相对 SE(2)）+ mode（可见性/距离），与训练数据同口径。
- **规则基线无视可见性**：即使目标不可见（search 标签），控制上也始终朝 A* 路点走（规则基线知道目标位置），只有 stop 才停。
- **split 都标 train**，`meta.expert=True` 标记区分。
- **重训热启动**：`--resume` 从上一轮 ckpt 继续，`--max_steps` 控制时长。

## ⚠️ 重要（已修复的 bug 影响）

之前采的 1200 条 DAgger 数据（全 search）是**物体坠落 bug** 污染的（详见 ch4/README.md），已作废。**必须用修复后的 nav_walker.py 重新采集**，模式才会正确（move/stop）。

## 结果（详见 RESULTS.md）

**DAgger 把闭环 SR 从 62.5%（SFT）拉到 87.5%，超过 80% 目标。**

| 版本 | SR | 说明 |
|---|---|---|
| SFT 基线 | 62.5% | 走偏 + 远目标 |
| DAgger v1（1 轮） | **87.5%** | 走偏 + 远目标 |
| DAgger v2（2 轮） | **87.5%** | 只剩远目标 |

剩余 12.5% 失败全是**远目标**（12m+，路点方向预测不准），DAgger 已平台。详见 [RESULTS.md](RESULTS.md)。

## 当前状态

- DAgger v1/v2 已完成，SR 87.5%（达标）。
- 最优 ckpt：`../ch3/runs/dagger_v1/model.pt`（或 dagger_v2）。
- 远目标问题作为可选的后续优化（不阻塞达标）。
