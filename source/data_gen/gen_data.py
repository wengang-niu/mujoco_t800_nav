"""数据工厂：随机场景 + 拒绝采样 + A* 可达性 + 瞬移渲染 3 帧 + 标签。

产出（out_dir/）：
  samples.jsonl    每行一个样本（3 帧引用 + Goal/waypoint/mode 标签 + 元数据）
  frames/          共享帧 PNG（{ep}_n{k}.png）
  stats.json       采样统计（可见/搜索 episode 占比、mode 占比、拒绝/A* 失败等）
  preview/         抽样可视化（见 preview.py）

运行：python source/data_gen/gen_data.py --n_episodes 50 --out_dir data/out_smoke

本文件同时是**常量与几何/打标共享函数的唯一权威**：WAYPOINT_LOOKAHEAD / rel_se2 / rel_to_world /
plan_to_nodes / waypoints_from_nodes / label_state / sample_episode 均从此处导入（ch4/ch5/DAgger 同口径）。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time
import numpy as np

import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # 入口在子包：source/ 上 sys.path，供包 import

from data_gen.vln_env import NavEnv, SHAPES, COLORS, SHAPE_CN, SHAPE_RADIUS
from data_gen.planner import GridPlanner, resample_path
from common.paths import DATA_DIR

# ---- 采样常量 ----
OBJ_OBJ_MIN = 2.0        # 物体-物体最小间距（米）
ROBOT_OBJ_MIN = 1.5      # 机器人-物体最小间距（米）
WALL_MARGIN = 0.7        # 物体/机器人离墙最小距离（米）
STOP_POINT_DIST = 0.5    # 专家路径终点距目标中心（< 评测 1.0m，留出停靠余量）
STOP_LABEL_R = 1.0       # stop 标签半径（已定，与评测成功半径一致）
NODE_SPACING = 0.3       # 帧/样本基础间距（米）
NODE_SPACING_DENSE = 0.15  # 末端加密间距（距目标 1m 内，提升 stop 样本占比）
WAYPOINT_LOOKAHEAD = [0.6, 1.2, 1.8, 2.4, 3.0]  # 5 个路点前方弧长（0.3m 节点间距的倍数，精确落节点）
# 每个路点用各自 lookahead 归一化（x/d, y/d），5 个路点输出范围统一在 [-1,1]，避免"近点范围小、远点范围大"
VIS_RATIO = 0.7          # 初始可见目标 episode 占比（目标 70/30）
YAW_TRY_CAP = 20         # 可见性 yaw 拒绝采样上限
ARENA_X = (-8.0, 8.0)    # 场地 x 范围（墙在 ±8）
ARENA_Y = (-6.0, 6.0)    # 场地 y 范围（墙在 ±6）

# 颜色自然语名（指令里用「红色/蓝色…」，COLORS 键仍是单字）
COLOR_CN = {"红": "红色", "蓝": "蓝色", "橙": "橙色", "绿": "绿色"}
INSTRUCTION_TPL = "请走到{color}的{shape}旁边。"   # 自然语言指令模板（同时描述颜色+形状）


# ---- 几何基础 ----

def _dist(a, b):
    """二维欧氏距离（米）。"""
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def shortest_angle(a, b):
    """a-b 归一化到 [-π, π]（最小转向角）。"""
    d = (a - b) % (2 * np.pi)          # 角度差取模到 [0, 2π)
    if d > np.pi:
        d -= 2 * np.pi                 # 折回 [-π, π]
    return float(d)


def rel_se2(robot_xy, robot_yaw, wp_xy, wp_yaw):
    """世界位姿 → 机器人相对 SE(2)：返回 (x_rel, y_rel, sin_yaw, cos_yaw)（x,y 未归一化）。

    旋转矩阵：世界系绕 -yaw 转回机器人系（x 前向、y 左向）。
    """
    dx, dy = wp_xy[0] - robot_xy[0], wp_xy[1] - robot_xy[1]
    c, s = np.cos(robot_yaw), np.sin(robot_yaw)
    x_rel = dx * c + dy * s                       # 前向分量
    y_rel = -dx * s + dy * c                      # 左向分量
    dyaw = shortest_angle(wp_yaw, robot_yaw)      # 相对朝向差
    return x_rel, y_rel, np.sin(dyaw), np.cos(dyaw)


def rel_to_world(robot_x, robot_y, yaw, xr, yr):
    """rel_se2 的逆变换：机器人相对 (xr, yr) → 世界坐标（可视化用）。"""
    c, s = np.cos(yaw), np.sin(yaw)                        # 朝向正/余弦
    return robot_x + c * xr - s * yr, robot_y + s * xr + c * yr   # 相对 → 世界坐标


# ---- 采样 ----

def sample_objects(rng):
    """拒绝采样 4 物体位置（满足间距/墙距约束）。返回 list[(x,y)]。

    每个点最多试 50 次；整组失败就重来（while True，理论可终止因为可行域占比不小）。
    """
    while True:
        pts = []
        ok = True
        for _ in range(4):
            for _ in range(50):                   # 单点最多 50 次尝试
                x = rng.uniform(ARENA_X[0] + WALL_MARGIN, ARENA_X[1] - WALL_MARGIN)
                y = rng.uniform(ARENA_Y[0] + WALL_MARGIN, ARENA_Y[1] - WALL_MARGIN)
                if all(_dist((x, y), p) >= OBJ_OBJ_MIN for p in pts):
                    pts.append((x, y))
                    break
            else:
                ok = False
                break
        if ok and len(pts) == 4:
            return pts


def sample_start(rng, objects, planner, grid):
    """采样机器人出生点：占据网格中的自由格中心 + 离物体/墙足够远。失败返回 None（500 次上限）。"""
    for _ in range(500):
        cx = rng.integers(0, planner.nx)          # 随机格坐标
        cy = rng.integers(0, planner.ny)
        if grid[cy, cx]:                          # 被占据则换
            continue
        x, y = planner.to_world(cx, cy)           # 格中心 → 世界坐标
        if any(_dist((x, y), o) < ROBOT_OBJ_MIN for o in objects):
            continue
        return x, y
    return None


def sample_episode(rng, planner, face_target=True, dist_range=None, max_target_dist=0.0, max_attempts=200):
    """采样一个 episode 配置：4 物体 + 形状/颜色双射 + 目标 + 机器人起点（A* 可达）。

    face_target:    出生朝向是否面朝目标（False 则完全随机）
    dist_range:     (lo, hi) 目标距离区间（挑长/短路径演示用）
    max_target_dist: >0 时只采「目标距离 <= 该值」的近目标场景（对照测试用）
    返回 dict(objects/shapes/colors/target_idx/start/instruction) 或 None（达到尝试上限）。
    """
    for _ in range(max_attempts):
        objects = sample_objects(rng)
        sp = rng.permutation(len(SHAPES))         # 形状随机双射
        cp = rng.permutation(len(COLORS))         # 颜色随机双射
        shapes = [SHAPES[sp[i]] for i in range(4)]
        colors = [list(COLORS.keys())[cp[i]] for i in range(4)]
        ti = int(rng.integers(0, 4))              # 随机目标
        obs = [(o[0], o[1], SHAPE_RADIUS[shapes[i]]) for i, o in enumerate(objects) if i != ti]
        grid = planner.build_grid(obs)
        start = sample_start(rng, objects, planner, grid)
        if start is None:
            continue
        if planner.astar(grid, start, objects[ti]) is None:   # A* 可达性（目标自身圆放开）
            continue
        d = float(np.hypot(objects[ti][0] - start[0], objects[ti][1] - start[1]))
        if max_target_dist > 0 and d > max_target_dist:       # 近目标限制
            continue
        if dist_range and not (dist_range[0] <= d <= dist_range[1]):   # 距离区间
            continue
        if face_target:                           # 面朝目标（匹配训练 visible episode）
            ang = np.arctan2(objects[ti][1] - start[1], objects[ti][0] - start[0])
            yaw = ang + float(rng.uniform(-0.3, 0.3))
        else:                                     # 完全随机朝向（DAgger 采集用）
            yaw = float(rng.uniform(-np.pi, np.pi))
        instr = INSTRUCTION_TPL.format(color=COLOR_CN[colors[ti]], shape=SHAPE_CN[shapes[ti]])
        return {"objects": objects, "shapes": shapes, "colors": colors,
                "target_idx": ti, "start": (start[0], start[1], yaw), "instruction": instr}
    return None


# ---- 专家路径与标签（训练数据与 DAgger 专家同口径的唯一实现）----

def plan_to_nodes(planner, start_xy, target_xy, objects, shapes, target_idx, spacing=NODE_SPACING):
    """A* 规划 → 截断到距目标 STOP_POINT_DIST → 弧长重采样。返回 [(x,y,yaw)] 或 None（无解/过短）。

    spacing: 常量或 callable(剩余弧长)->间距（末端加密用）；目标自身圆放开（A* 可到其中心附近）。
    """
    obs = [(o[0], o[1], SHAPE_RADIUS[shapes[i]]) for i, o in enumerate(objects) if i != target_idx]
    grid = planner.build_grid(obs)
    path = planner.astar(grid, start_xy, target_xy)
    if path is None:
        return None
    cut = []                                      # 截断到距目标 STOP_POINT_DIST（专家停车点）
    for p in path:
        cut.append(p)
        if _dist(p, target_xy) <= STOP_POINT_DIST:
            break
    if len(cut) < 2:
        return None
    return resample_path(cut, spacing)


def waypoints_from_nodes(nodes, robot_xy, robot_yaw):
    """路径节点（含首点=当前位姿）→ 5 个路点（机器人相对 SE(2)，x/y ÷各自 lookahead 归一化）。

    弧长不足的远端路点 valid=False（不参与 loss）。
    """
    cum = [0.0]                                   # 剩余路径累计弧长
    for a, b in zip(nodes, nodes[1:]):
        cum.append(cum[-1] + _dist(a[:2], b[:2]))
    wps = []
    for d in WAYPOINT_LOOKAHEAD:
        idx = None                                # 找弧长 >= d 的第一个节点
        for j, c in enumerate(cum):
            if c >= d - 1e-9:
                idx = j
                break
        if idx is None:
            wps.append({"valid": False})          # 路径太短，远端路点无效
            continue
        wx, wy, wyaw = nodes[idx]
        xr, yr, sy, cy = rel_se2(robot_xy, robot_yaw, (wx, wy), wyaw)
        wps.append({"valid": True, "x": xr / d, "y": yr / d, "sin": sy, "cos": cy})
    return wps


def label_state(dist, visible, uv):
    """距离+可见性 → (mode, goal)。uv: 目标投影像素 (u,v) 或 None（不可见）。

    mode 规则：stop＝距目标 <STOP_LABEL_R 且可见；search＝不可见；move＝其余。
    """
    if visible and uv is not None:
        goal = {"valid": True, "u": round(uv[0]), "v": round(uv[1])}
    else:
        goal = {"valid": False, "u": 0, "v": 0}
    if dist < STOP_LABEL_R and visible:
        mode = "stop"
    elif not visible:
        mode = "search"
    else:
        mode = "move"
    return mode, goal


def build_poses(start_xy, start_yaw, path_nodes):
    """起点原地转向（对齐路径切线）+ 沿线行走，组成完整位姿序列 [(x,y,yaw)]。

    转向按 0.15 rad/步 插值（避免瞬移式大转角破坏帧连续性）。
    """
    poses = [(start_xy[0], start_xy[1], start_yaw)]
    tangent = path_nodes[0][2] if path_nodes else start_yaw   # 路径首点切线
    dang = shortest_angle(tangent, start_yaw)                 # 需要转的角度
    n_turn = int(np.ceil(abs(dang) / 0.15)) if abs(dang) > 1e-6 else 0
    for k in range(1, n_turn + 1):
        yaw = start_yaw + dang * k / n_turn                   # 逐步插值转向
        poses.append((start_xy[0], start_xy[1], float(yaw)))
    for (x, y, yaw) in path_nodes[1:]:
        poses.append((x, y, yaw))                             # 沿线行走
    return poses


def gen_episode(env, planner, rng, ep_id, split, out_dir, want_visible):
    """生成一个 episode：采样→渲染→打标→组装样本。返回 dict（含 samples）或 {"rejected": 原因}。"""
    frames_dir = out_dir / "frames"
    objects = sample_objects(rng)

    shape_perm = rng.permutation(len(SHAPES))      # 形状/颜色随机双射
    color_perm = rng.permutation(len(COLORS))
    color_names = list(COLORS.keys())
    obj_shapes = [SHAPES[shape_perm[i]] for i in range(4)]
    obj_colors = [color_names[color_perm[i]] for i in range(4)]
    target_idx = int(rng.integers(0, 4))           # 目标随机选一个物体

    # 目标自身圆放开的占据网格（A* 可到达其中心附近）
    obs = [(o[0], o[1], SHAPE_RADIUS[obj_shapes[i]]) for i, o in enumerate(objects)
           if i != target_idx]
    grid = planner.build_grid(obs)
    start = sample_start(rng, objects, planner, grid)
    if start is None:
        return {"rejected": "start"}

    # 专家路径：A* → 截断 → 重采样（末端距目标 1m 内用 0.15m 加密，提升 stop 样本占比）
    spacing = lambda rem: NODE_SPACING_DENSE if rem <= 1.0 else NODE_SPACING
    nodes = plan_to_nodes(planner, start, objects[target_idx], objects, obj_shapes, target_idx, spacing)
    if nodes is None:
        return {"rejected": "astar"}               # 无解或路径过短
    if len(nodes) < 4:
        return {"rejected": "nodes_few"}

    for i in range(4):                             # 摆放物体与形状/颜色
        env.place_object(i, objects[i][0], objects[i][1])
        env.set_object(i, obj_shapes[i], COLORS[obj_colors[i]])

    # 初始 yaw 拒绝采样：可见→大致面朝目标；搜索→大致背对目标（保证目标不可见 + 大转弯，产生足够 search 样本）
    angle_to_target = np.arctan2(objects[target_idx][1] - start[1],
                                 objects[target_idx][0] - start[0])
    visible = False
    start_yaw = 0.0
    for _ in range(YAW_TRY_CAP):
        if want_visible:
            yaw = angle_to_target + float(rng.uniform(-0.5, 0.5))
        else:
            yaw = angle_to_target + np.pi + float(rng.uniform(-0.5, 0.5))
        env.set_robot(start[0], start[1], yaw)
        env.forward()
        visible = env.target_visible(target_idx)
        if visible == want_visible:
            start_yaw = yaw
            break
        start_yaw = yaw
    forced = (visible != want_visible)             # 未命中目标桶则记 forced

    poses = build_poses(start, start_yaw, nodes)   # 完整位姿序列

    # 逐节点：渲染帧 + 打标签（同一节点只 set_pose/forward 一次，保证 goal 像素与该帧几何同源）
    frame_paths = []
    node_labels = []
    for k, (x, y, yaw) in enumerate(poses):
        env.set_robot(x, y, yaw)
        env.forward()
        fname = f"{ep_id}_n{k:03d}.png"            # 帧文件名只算一次
        env.save_frame(frames_dir / fname)
        frame_paths.append(f"frames/{fname}")
        dist = _dist((x, y), objects[target_idx])
        vis = env.target_visible(target_idx)
        uv = None
        if vis:                                    # goal 像素 = 目标中心投影（高度 0.15 ≈ 半高）
            uv = env.project(np.array([objects[target_idx][0], objects[target_idx][1], 0.15]))
        mode, goal = label_state(dist, vis, uv)
        wps = waypoints_from_nodes(poses[k:], (x, y), yaw)
        node_labels.append({"dist": dist, "vis": vis, "goal": goal, "mode": mode, "wps": wps})

    # 组装样本（k>=2 起，3 帧历史齐全）
    target_obj = {"id": target_idx, "shape": obj_shapes[target_idx],
                  "color": obj_colors[target_idx]}
    instruction = INSTRUCTION_TPL.format(
        color=COLOR_CN[obj_colors[target_idx]],
        shape=SHAPE_CN[obj_shapes[target_idx]])
    samples = []
    mode_count = {"move": 0, "search": 0, "stop": 0}
    for k in range(2, len(poses)):
        nl = node_labels[k]
        mode_count[nl["mode"]] += 1
        samples.append({
            "sample_id": f"{ep_id}_s{k:03d}",
            "episode_id": ep_id,
            "split": split,
            "instruction": instruction,
            "target": target_obj,
            "objects": [{"id": i, "shape": obj_shapes[i], "color": obj_colors[i],
                         "pos": [round(objects[i][0], 3), round(objects[i][1], 3)]}
                        for i in range(4)],
            "robot_world": {"x": round(poses[k][0], 3), "y": round(poses[k][1], 3),
                            "yaw": round(poses[k][2], 4)},
            "frames": [frame_paths[k - 2], frame_paths[k - 1], frame_paths[k]],
            "goal": nl["goal"],
            "waypoints": nl["wps"],
            "mode": nl["mode"],
            "meta": {"dist_to_goal": round(nl["dist"], 3), "target_visible": nl["vis"],
                     "ep_visible_start": visible},
        })

    return {"episode": ep_id, "start_visible": visible, "forced": forced,
            "n_nodes": len(poses), "n_samples": len(samples),
            "samples": samples, "mode_count": mode_count}


def assign_split(idx):
    """按 episode 序号 80/10/10 划分 train/val/test（交错分配防顺序偏差；同 episode=同集，天然隔离）。"""
    r = idx % 10
    return "train" if r < 8 else ("val" if r == 8 else "test")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target_samples", type=int, default=0, help="按目标样本数生成（0=用 --n_episodes）")
    ap.add_argument("--n_episodes", type=int, default=50)          # episode 数（target_samples=0 时生效）
    ap.add_argument("--out_dir", type=pathlib.Path, default=DATA_DIR / "out_smoke")   # 输出目录
    ap.add_argument("--seed", type=int, default=0)                 # 随机种子（可复现）
    ap.add_argument("--width", type=int, default=512)              # 渲染宽（像素）
    ap.add_argument("--height", type=int, default=384)             # 渲染高（像素）
    ap.add_argument("--max_episodes", type=int, default=100000)    # 总尝试上限（防死循环）
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)                 # 随机数生成器
    out_dir = args.out_dir
    (out_dir / "frames").mkdir(parents=True, exist_ok=True)   # 建帧输出目录

    env = NavEnv(width=args.width, height=args.height) #相机像素
    planner = GridPlanner()                                # A* 规划器（复用，只换 grid）

    all_samples = []                                # 累积所有样本
    split_count = {"train": 0, "val": 0, "test": 0}   # 各 split 样本计数
    stats = {"n_ok": 0, "reject": {}, "visible_ep": 0, "search_ep": 0, "forced": 0,
             "mode": {"move": 0, "search": 0, "stop": 0}}   # 统计字典（成功/拒绝/可见/模式）

    target = args.target_samples                    # 目标样本总数（0=按 episode 数）
    n_ep = args.n_episodes                          # 目标 episode 数
    i = 0                                          # 成功 episode 计数
    attempts = 0                                   # 总尝试次数（含被拒绝的）
    t0 = time.time()                               # 计时起点
    while True:
        done = (len(all_samples) >= target) if target else (i >= n_ep)   # 完成判据
        if done or attempts >= args.max_episodes * 50:   # 尝试上限兜底（防死循环）
            break
        attempts += 1
        want_visible = rng.random() < VIS_RATIO   # 按 70% 概率要求初始可见
        split = assign_split(i)                   # 按 episode 序 80/10/10 划分
        ep_id = f"e{i:05d}"                       # episode 编号
        res = gen_episode(env, planner, rng, ep_id, split, out_dir, want_visible)   # 生成一个 episode
        if "samples" not in res:                   # 被拒绝：记录原因继续
            key = res.get("rejected", "unknown")
            stats["reject"][key] = stats["reject"].get(key, 0) + 1
            continue
        all_samples.extend(res["samples"])         # 收样本
        split_count[split] += len(res["samples"])  # 该 split 计数
        stats["n_ok"] += 1                         # 成功 episode +1
        stats["visible_ep" if res["start_visible"] else "search_ep"] += 1   # 可见/搜索分桶
        if res["forced"]:
            stats["forced"] += 1                   # 未命中目标桶的 episode
        for m in ("move", "search", "stop"):
            stats["mode"][m] += res["mode_count"][m]   # 汇总各 mode 样本数
        i += 1                                     # 成功计数推进
        if i % 200 == 0:
            el = time.time() - t0
            print(f"episodes {i}  samples {len(all_samples)}  "
                  f"{i / el:.1f} ep/s  elapsed {el:.0f}s", flush=True)

    n = stats["n_ok"]                              # 汇总统计
    total_samples = len(all_samples)
    stats["ep_visible_ratio"] = round(stats["visible_ep"] / max(n, 1), 3)
    stats["ep_search_ratio"] = round(stats["search_ep"] / max(n, 1), 3)
    stats["mode_ratio"] = {m: round(stats["mode"][m] / max(total_samples, 1), 3)
                           for m in ("move", "search", "stop")}
    stats["n_samples"] = total_samples
    stats["n_episodes"] = n
    stats["split"] = split_count
    stats["attempts"] = attempts
    stats["elapsed_s"] = round(time.time() - t0, 1)

    with open(out_dir / "samples.jsonl", "w", encoding="utf-8") as f:   # 写样本集（每行一个样本）
        for s in all_samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    with open(out_dir / "stats.json", "w", encoding="utf-8") as f:      # 写统计
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(json.dumps(stats, ensure_ascii=False, indent=2))              # 控制台打印汇总


if __name__ == "__main__":
    main()
