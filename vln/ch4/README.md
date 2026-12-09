# ch4 低层控制整合（闭环）

把 ch3 的模型输出（路点+mode）接到真实物理仿真里，机器人真走，测闭环成功率 SR。

## 文件

```
ch4/
  controller.py     # waypoint+mode → 速度指令 [vx,vy,yaw_rate]（纯函数）
  nav_walker.py     # NavWalker：Walker(MNN物理步进) + nav场景(随机物体+相机+朝向) + 摔倒兜底
  closed_loop.py    # 闭环 rollout + SR 评测
  visualize.py      # 跑一个成功案例，画俯视轨迹图 + 关键帧
  record_video.py   # 录一个成功案例的俯视 mp4 视频
  watch_demo.py     # 本地 MuJoCo viewer 实时看机器人走（需显示器）
  viz_success/      # 已生成的可视化产物
```

## 关键约定（实测确定）

- 机器人**前向 = +x**（机头 +x）；**+yaw 命令 = 逆时针转**（左转用正 yaw）。
- 前进命令 → +x 移动，有 ~5° 漂移（闭环每步纠正）。
- **搜索**用"定向搜索"：转向模型输出的 wp0 方向（模型被训练成 search 时输出朝目标转的路点），无路点兜底固定转。
- 转圈会**摔倒**（T800 原地连续转 ~150 步后倒），已加摔倒兜底（高度<0.85 原地重站）+ 短促转向(转 20 步停 10 步)。

## 关键 bug（务必注意，已修复）

**物体坠落 bug**：隐藏候选 geom 若用 `pos z=-100`（有质量 0.5），物理步进(mj_step)时这些 geom 的质量会把 freejoint 物体 body 的质心拉到 z≈-75，整个物体坠到地板下 → 目标永远"不可见" → 模型全程输出 search → 闭环 0%。

**修复**（nav_walker.py `set_object`）：隐藏 geom 改为 **透明(alpha=0) + 移到 group1（射线只测 group0 就跳过它们）+ 保持 home 位置**（不再 z=-100，避免质量失衡）。

⚠️ 之前的 DAgger 采集数据（1200 条全 search）就是这个 bug 污染的，已作废。

## 结果（ckpt_step1000，修复后）

| 场景 | SR | 说明 |
|---|---|---|
| 近目标（≤6m）+ 面朝起点 | **90%**（9/10） | 超过 80% 目标 |
| 所有目标（随机距离） | 62.5%（5/8） | 被远目标拖累 |

成功案例终点误差 median **0.40m**。

逐集录屏 GIF（16 集全，开始→行进→结束）见 [eval_videos/](eval_videos/) 与根 README「评测视频」一节
（GIF 资产在 [doc/eval_gifs/](../../doc/eval_gifs/)）。

## 剩余问题（DAgger 目标）

1. **远目标**（>6m，目标几像素，模型判 search 卡住）。
2. **偶发路点走偏**（闭环漂移，走到 1.2~3m 没到目标）。

## 运行

```bash
# 闭环评测
python closed_loop.py --ckpt ../ch3/runs/v3/ckpt_step1000.pt --n_episodes 16
python closed_loop.py --ckpt ... --max_target_dist 6     # 近目标对照
# 可视化
python visualize.py --ckpt ... --out viz_success          # 轨迹图+关键帧
python record_video.py --ckpt ... --out viz_success/video.mp4   # 俯视视频
python watch_demo.py --ckpt ...                          # 本地 viewer 实时看
```
