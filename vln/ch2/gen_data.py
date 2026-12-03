"""ch2 数据工厂：随机场景 + 拒绝采样 + A* 可达性 + 瞬移渲染 3 帧 + 标签。

产出：
  out_dir/
    samples.jsonl     # 每行一个样本（3 帧引用 + Goal/waypoint/mode 标签 + 元数据）
    frames/           # 共享帧 PNG（{ep}_n{k}.png）
    stats.json        # 采样统计（可见/搜索 episode 占比、mode 占比、拒绝/A* 失败等）
    preview/          # 抽样可视化（见 preview.py）

运行：python gen_data.py --n_episodes 50 --out_dir out_smoke
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time
import numpy as np

from vln_env import NavEnv, SHAPES, COLORS, SHAPE_CN, SHAPE_RADIUS
from planner import GridPlanner, resample_path

ROOT = pathlib.Path(__file__).resolve().parent

# ---- 常量 ----
OBJ_OBJ_MIN = 2.0      # 物体-物体最小间距
ROBOT_OBJ_MIN = 1.5    # 机器人-物体最小间距
WALL_MARGIN = 0.7      # 物体/机器人离墙最小距离
STOP_POINT_DIST = 0.5   # 专家路径终点距目标中心（< 评测 1.0m，留出停靠余量）
STOP_LABEL_R = 1.0     # stop 标签半径（已定，与评测一致）
NODE_SPACING = 0.3     # 帧/样本基础间距
NODE_SPACING_DENSE = 0.15  # 末端加密间距（距目标 1m 内）
WAYPOINT_LOOKAHEAD = [0.6, 1.2, 1.8, 2.4, 3.0]  # 5 个路点前方弧长（节点间距 0.3m 的倍数，精确落节点、无向上取整）
# 注意：每个路点用各自的 lookahead 距离归一化（x/d, y/d），不再用固定 WAYPOINT_NORM，
# 这样 5 个路点的输出范围统一在 [-1,1]，避免"近点范围小、远点范围大"的不均衡。
VIS_RATIO = 0.7        # 初始可见目标 episode 占比
YAW_TRY_CAP = 20       # 可见性 yaw 拒绝采样上限
ARENA_X = (-8.0, 8.0)
ARENA_Y = (-6.0, 6.0)

# 颜色自然语名（指令里用「红色/蓝色…」，COLORS 键仍是单字）
COLOR_CN = {"红": "红色", "蓝": "蓝色", "橙": "橙色", "绿": "绿色"}
# 自然语言指令模板（完整口语句式，同时描述颜色+形状）
INSTRUCTION_TPL = "请走到{color}的{shape}旁边。"


def _dist(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def shortest_angle(a, b):
    """a-b 归一化到 [-π, π]。"""
    d = (a - b) % (2 * np.pi)
    if d > np.pi:
        d -= 2 * np.pi
    return float(d)


def rel_se2(robot_xy, robot_yaw, wp_xy, wp_yaw):
    """路点世界位姿 → 机器人相对 SE(2)：返回 (x_rel, y_rel, sin_yaw, cos_yaw)（未归一化 x,y）。"""
    dx, dy = wp_xy[0] - robot_xy[0], wp_xy[1] - robot_xy[1]
    c, s = np.cos(robot_yaw), np.sin(robot_yaw)
    x_rel = dx * c + dy * s
    y_rel = -dx * s + dy * c
    dyaw = shortest_angle(wp_yaw, robot_yaw)
    return x_rel, y_rel, np.sin(dyaw), np.cos(dyaw)


def sample_objects(rng, target_idx_out=None):
    """采样 4 物体位置（连续坐标），拒绝采样满足间距/墙距。返回 list[(x,y)]。"""
    while True:
        pts = []
        ok = True
        for _ in range(4):
            for _ in range(50):  # 每个点最多尝试 50 次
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
    """采样机器人出生点（网格中心，自由格 + 离物体/墙足够远）。"""
    for _ in range(500):
        cx = rng.integers(0, planner.nx)
        cy = rng.integers(0, planner.ny)
        if grid[cy, cx]:
            continue
        x, y = planner.to_world(cx, cy)
        if any(_dist((x, y), o) < ROBOT_OBJ_MIN for o in objects):
            continue
        return x, y
    return None


def build_poses(start_xy, start_yaw, path_nodes):
    """起点原地转向 + 沿线行走，组成完整位姿序列 [(x,y,yaw)]。"""
    poses = [(start_xy[0], start_xy[1], start_yaw)]
    tangent = path_nodes[0][2] if path_nodes else start_yaw
    dang = shortest_angle(tangent, start_yaw)
    n_turn = int(np.ceil(abs(dang) / 0.15)) if abs(dang) > 1e-6 else 0
    for k in range(1, n_turn + 1):
        yaw = start_yaw + dang * k / n_turn
        poses.append((start_xy[0], start_xy[1], float(yaw)))
    for (x, y, yaw) in path_nodes[1:]:
        poses.append((x, y, yaw))
    return poses


def compute_waypoints(poses, k, robot_xy, robot_yaw):
    """节点 k 处 5 个路点（机器人相对 SE(2)，归一化 x,y）。"""
    # 剩余路径累计弧长
    cum = [0.0]
    for a, b in zip(poses[k:], poses[k + 1:]):
        cum.append(cum[-1] + _dist(a[:2], b[:2]))
    wps = []
    for d in WAYPOINT_LOOKAHEAD:
        # 找弧长 >= d 的第一个节点
        idx = None
        for j, c in enumerate(cum):
            if c >= d - 1e-9:
                idx = j
                break
        if idx is None:
            wps.append({"valid": False})
            continue
        wp = poses[k + idx]
        xr, yr, sy, cy = rel_se2(robot_xy, robot_yaw, wp[:2], wp[2])
        wps.append({"valid": True, "x": xr / d, "y": yr / d,
                    "sin": sy, "cos": cy})
    return wps


def gen_episode(env, planner, rng, ep_id, split, out_dir, want_visible):
    """生成一个 episode，返回 (stats_dict 或 None)。"""
    frames_dir = out_dir / "frames"
    objects = sample_objects(rng)

    # 形状/颜色随机双射
    shape_perm = rng.permutation(len(SHAPES))
    color_perm = rng.permutation(len(COLORS))
    color_names = list(COLORS.keys())
    obj_shapes = [SHAPES[shape_perm[i]] for i in range(4)]
    obj_colors = [color_names[color_perm[i]] for i in range(4)]

    # 目标随机选一个物体
    target_idx = int(rng.integers(0, 4))

    # 占据网格（目标自身圆放开，A* 可到达其中心附近）
    obs = [(o[0], o[1], SHAPE_RADIUS[obj_shapes[i]]) for i, o in enumerate(objects)
           if i != target_idx]
    grid = planner.build_grid(obs)

    start = sample_start(rng, objects, planner, grid)
    if start is None:
        return {"rejected": "start"}

    # A* 到目标中心
    path = planner.astar(grid, start, objects[target_idx])
    if path is None:
        return {"rejected": "astar"}

    # 截断到距目标 0.9m，重采样 0.3m 节点
    cut = []
    for p in path:
        cut.append(p)
        if _dist(p, objects[target_idx]) <= STOP_POINT_DIST:
            break
    if len(cut) < 2:
        return {"rejected": "path_short"}
    # 末端加密：距目标 1m 内用 0.15m，其余 0.3m（提升 stop 样本占比）
    spacing = lambda rem: NODE_SPACING_DENSE if rem <= 1.0 else NODE_SPACING
    nodes = resample_path(cut, spacing)
    if len(nodes) < 4:
        return {"rejected": "nodes_few"}

    # 摆放物体与形状/颜色
    for i in range(4):
        env.place_object(i, objects[i][0], objects[i][1])
        env.set_object(i, obj_shapes[i], COLORS[obj_colors[i]])

    # 初始 yaw：可见→大致面朝目标；搜索→大致背对目标（保证目标不可见 + 大转弯，产生足够 search 样本）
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
    # 若未命中目标桶，记录 forced
    forced = (visible != want_visible)

    # 完整位姿序列
    poses = build_poses(start, start_yaw, nodes)

    # 第一遍：渲染所有节点帧
    frame_paths = []
    for k, (x, y, yaw) in enumerate(poses):
        env.set_robot(x, y, yaw)
        env.forward()
        fp = f"frames/{ep_id}_n{k:03d}.png"
        env.save_frame(frames_dir / f"{ep_id}_n{k:03d}.png")
        frame_paths.append(fp)

    # 第二遍：逐节点计算标签
    node_labels = []
    for k, (x, y, yaw) in enumerate(poses):
        env.set_robot(x, y, yaw)
        env.forward()
        dist = _dist((x, y), objects[target_idx])
        vis = env.target_visible(target_idx)
        # goal 像素
        if vis:
            uv = env.project(np.array([objects[target_idx][0], objects[target_idx][1], 0.15]))
            goal = {"valid": True, "u": round(uv[0]), "v": round(uv[1])}
        else:
            goal = {"valid": False, "u": 0, "v": 0}
        # mode
        if dist < STOP_LABEL_R and vis:
            mode = "stop"
        elif not vis:
            mode = "search"
        else:
            mode = "move"
        wps = compute_waypoints(poses, k, (x, y), yaw)
        node_labels.append({"dist": dist, "vis": vis, "goal": goal, "mode": mode, "wps": wps})

    # 第三遍：组装样本（k>=2 起，3 帧历史齐全）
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
    """按 episode 序号 80/10/10 划分（train/val/test 交错，防顺序偏差；同场景=同 episode，天然隔离）。"""
    r = idx % 10
    return "train" if r < 8 else ("val" if r == 8 else "test")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target_samples", type=int, default=0, help="按目标样本数生成（0=用 --n_episodes）")
    ap.add_argument("--n_episodes", type=int, default=50)
    ap.add_argument("--out_dir", type=pathlib.Path, default=ROOT / "out_smoke")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=384)
    ap.add_argument("--max_episodes", type=int, default=100000)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    out_dir = args.out_dir
    (out_dir / "frames").mkdir(parents=True, exist_ok=True)

    env = NavEnv(width=args.width, height=args.height)
    planner = GridPlanner()

    all_samples = []
    split_count = {"train": 0, "val": 0, "test": 0}
    stats = {"n_ok": 0, "reject": {}, "visible_ep": 0, "search_ep": 0, "forced": 0,
             "mode": {"move": 0, "search": 0, "stop": 0}}

    target = args.target_samples
    n_ep = args.n_episodes
    i = 0
    attempts = 0
    t0 = time.time()
    while True:
        done = (len(all_samples) >= target) if target else (i >= n_ep)
        if done or attempts >= args.max_episodes * 50:
            break
        attempts += 1
        want_visible = rng.random() < VIS_RATIO
        split = assign_split(i)
        ep_id = f"e{i:05d}"
        res = gen_episode(env, planner, rng, ep_id, split, out_dir, want_visible)
        if "samples" not in res:
            key = res.get("rejected", "unknown")
            stats["reject"][key] = stats["reject"].get(key, 0) + 1
            continue
        all_samples.extend(res["samples"])
        split_count[split] += len(res["samples"])
        stats["n_ok"] += 1
        stats["visible_ep" if res["start_visible"] else "search_ep"] += 1
        if res["forced"]:
            stats["forced"] += 1
        for m in ("move", "search", "stop"):
            stats["mode"][m] += res["mode_count"][m]
        i += 1
        if i % 200 == 0:
            el = time.time() - t0
            print(f"episodes {i}  samples {len(all_samples)}  "
                  f"{i / el:.1f} ep/s  elapsed {el:.0f}s", flush=True)

    # 汇总
    n = stats["n_ok"]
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

    with open(out_dir / "samples.jsonl", "w", encoding="utf-8") as f:
        for s in all_samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    with open(out_dir / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
