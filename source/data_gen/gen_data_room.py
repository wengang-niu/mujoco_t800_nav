"""客厅域数据工厂：procthor train_6395 最大客厅（room|5，已封口）3 件家具目标。

场景 /tmp/molmo/vln_house.xml（客厅 4 开口已封，物理不跨房间）；占用图 = 客厅 raycast
栅格化（0.1m，inflate 0.5）。目标点 = 目标附近 A* 可达自由格（reachable_goal，修死角口袋）；
可见性 = 目标顶面投影在帧内 + 网格 LOS。样本格式与 gen_data 完全同口径。

运行：python source/data_gen/gen_data_room.py --n_episodes 300 --out_dir data/out_living
"""
from __future__ import annotations

import argparse
import json
import pathlib

import mujoco
import numpy as np
from scipy.ndimage import distance_transform_edt

import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # 入口在子包：source/ 上 sys.path

from common.paths import DATA_DIR
from data_gen.vln_env import NavEnv
from data_gen.planner import GridPlanner, resample_path
from data_gen.gen_data import (_dist, label_state, waypoints_from_nodes, build_poses,
                               assign_split, NODE_SPACING, NODE_SPACING_DENSE, STOP_POINT_DIST)

SCENE = pathlib.Path("/tmp/molmo/vln_house.xml")   # 封口客厅（机器人 + 大宅 + 4 隐形封口）
ROOM_X0, ROOM_X1, ROOM_Y0, ROOM_Y1 = 10.43, 20.86, 12.52, 20.86   # 客厅世界包围盒
# 目标家具：(房间名, 家具名, x, y, 目标顶面高)——指令带房间前缀，为将来多房间留口径
TARGETS = [
    ("客厅", "沙发", 17.1, 15.3, 0.9),
    ("客厅", "电视柜", 20.5, 15.3, 0.6),
    ("客厅", "餐桌", 13.7, 20.3, 0.75),
]
INSTRUCTION_TPL = "请走到{room}的{name}旁。"   # 无歧义：房间名 + 家具名


def build_room_grid(res=0.1, inflate=0.5, scene=SCENE):
    """客厅占用栅格：家具 raycast + 墙线栅格化 + 距离变换膨胀。返回 (grid, xlim, ylim)。

    墙必须用 JSON 墙段栅格化：场景墙是 group 3（mj_ray 不可见），且 ray 从墙体内出发不命中——
    仅靠射线会把墙格/客厅外误标为自由（出生点跑出房间、相机穿墙看到墙外）。
    """
    m = mujoco.MjModel.from_xml_path(str(scene))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    gg = np.zeros(6, dtype=np.uint8)
    gg[0] = 31   # groups 0-4

    xs = np.arange(ROOM_X0 - 0.5, ROOM_X1 + 0.5 + res, res)
    ys = np.arange(ROOM_Y0 - 0.5, ROOM_Y1 + 0.5 + res, res)
    free = np.zeros((len(xs), len(ys)), dtype=bool)
    for ix, x in enumerate(xs):
        for iy, y in enumerate(ys):
            dist = mujoco.mj_ray(m, d, np.array([x, y, 1.2]), np.array([0.0, 0.0, -1.0]),
                                 gg, 1, -1, None)
            free[ix, iy] = (dist >= 1.15 or dist < 0)   # 只命中地板(≈1.2)或空 = 自由

    # ---- 墙线栅格化（JSON 世界坐标墙段 + 客厅 4 条封口线）----
    wall_segs = []
    layout = json.loads(pathlib.Path('/tmp/molmo/mujoco/scenes/procthor10k/train_6395.json').read_text())
    for w in layout['walls']:
        poly = w['polygon']
        if len(poly) >= 2 and not w.get('empty'):   # empty=True 是门洞，跳过
            for a, b in zip(poly, poly[1:]):
                wall_segs.append(((a['x'], a['z']), (b['x'], b['z'])))
    # 客厅封口线（vln_house 的 4 条物理边界——出生点/路径不得越界）
    wall_segs += [((ROOM_X1, ROOM_Y0), (ROOM_X1, ROOM_Y1)), ((ROOM_X1, ROOM_Y1), (ROOM_X0, ROOM_Y1)),
                  ((ROOM_X0, ROOM_Y1), (ROOM_X0, ROOM_Y0)), ((ROOM_X0, ROOM_Y0), (ROOM_X1, ROOM_Y0))]

    def mark_seg(x0, y0, x1, y1, half_w=0.2):   # 墙段沿线标记 blocked（含厚度）
        L = np.hypot(x1 - x0, y1 - y0)
        n = max(2, int(L / 0.05))
        for t in np.linspace(0.0, 1.0, n):
            px, py = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
            ix = int(round((px - xs[0]) / res)); iy = int(round((py - ys[0]) / res))
            r = int(round(half_w / res))
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    cx, cy = ix + dx, iy + dy
                    if 0 <= cx < len(xs) and 0 <= cy < len(ys):
                        free[cx, cy] = False
    for (x0, y0), (x1, y1) in wall_segs:
        mark_seg(x0, y0, x1, y1)

    # 客厅范围外强制 blocked（封口线只挡界线上，范围外边带一并堵死）
    free[(xs < ROOM_X0) | (xs > ROOM_X1), :] = False
    free[:, (ys < ROOM_Y0) | (ys > ROOM_Y1)] = False

    blocked = distance_transform_edt(free) < inflate / res   # 距障碍 inflate 内不可通行
    grid = blocked.astype(np.uint8)   # (nx, ny)，build_grid 期望 (ny, nx)
    # xlim/ylim 按「格中心数组 ± 半格」换算，保证 planner 的 nx/ny 与网格形状一致
    return grid.T, (xs[0] - res / 2, xs[-1] + res / 2), (ys[0] - res / 2, ys[-1] + res / 2)


def los_free(grid, planner, xy0, xy1, step=0.05):
    """占用网格通视：线段采样，途经 blocked 格即遮挡（墙/家具都在网格里）。"""
    d = np.hypot(xy1[0] - xy0[0], xy1[1] - xy0[1])
    n = max(2, int(d / step))
    for t in np.linspace(0.0, 1.0, n):
        cx, cy = planner.to_grid(xy0[0] + t * (xy1[0] - xy0[0]),
                                 xy0[1] + t * (xy1[1] - xy0[1]))
        if not (0 <= cx < planner.nx and 0 <= cy < planner.ny) or grid[cy, cx]:
            return False
    return True


def reachable_goal(planner, grid, start_xy, tx, ty, max_d=1.5):
    """目标附近「A* 可达」的最近自由格：候选按距离排序逐个试 A*。

    贴墙家具旁的最近自由格常被「家具膨胀+墙」夹成死角口袋（A* 进不去），必须按可达性选终点。
    """
    cx0, cy0 = planner.to_grid(tx, ty)
    r = int(round(max_d / planner.res))
    cands = []
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            cx, cy = cx0 + dx, cy0 + dy
            if not (0 <= cx < planner.nx and 0 <= cy < planner.ny):
                continue
            if grid[cy, cx]:
                continue
            wx, wy = planner.to_world(cx, cy)
            d = np.hypot(wx - tx, wy - ty)
            if d <= max_d:
                cands.append((d, wx, wy))
    cands.sort()
    for d, wx, wy in cands[:24]:   # 最近的 24 个候选逐个试 A*
        if planner.astar(grid, start_xy, (wx, wy)) is not None:
            return (wx, wy)
    return None


def sample_episode(rng, planner, grid, min_start_dist=2.5, max_attempts=400, target_weights=None):
    """采样：随机目标家具 → 客厅自由格起点（距目标 ≥min_start_dist）→ A* 可达。

    target_weights：目标采样权重（None=均匀；DAgger 定向采集用，如贴墙目标加权重）。"""
    if target_weights is None:
        ti = int(rng.integers(0, len(TARGETS)))
    else:
        w = np.asarray(target_weights, dtype=np.float64)
        ti = int(rng.choice(len(TARGETS), p=w / w.sum()))
    _, _, tx, ty, _ = TARGETS[ti]
    free_cells = np.argwhere(grid == 0)
    for _ in range(max_attempts):
        cy, cx = free_cells[int(rng.integers(0, len(free_cells)))]
        sx, sy = planner.to_world(int(cx), int(cy))
        if np.hypot(sx - tx, sy - ty) < min_start_dist:
            continue
        if reachable_goal(planner, grid, (sx, sy), tx, ty) is None:
            continue
        yaw = np.arctan2(ty - sy, tx - sx) + float(rng.uniform(-0.3, 0.3))
        return ti, (sx, sy, yaw)
    return None


def visible_at(env, grid, planner, robot_xy, goal_xy, target_pt):
    """可见性：目标顶面投影像素在帧内 + 网格 LOS 通畅。"""
    uv = env.project(target_pt)
    if uv is None:
        return False
    u, v = uv
    if not (0 <= u < env.W and 0 <= v < env.H):
        return False
    return los_free(grid, planner, robot_xy, goal_xy)


def gen_episode(env, planner, grid, rng, ep_id, split, out_dir):
    """生成一个 episode：采样 → A* 路径 → 逐节点渲染打标。

    目标点 = 目标附近 A* 可达自由格：dist/stop 判据用它；goal 像素投家具顶面。
    """
    frames_dir = out_dir / "frames"
    cfg = sample_episode(rng, planner, grid)
    if cfg is None:
        return {"rejected": "start"}
    ti, start = cfg
    room, name, tx, ty, th = TARGETS[ti]

    spacing = lambda rem: NODE_SPACING_DENSE if rem <= 1.0 else NODE_SPACING
    goal_xy = reachable_goal(planner, grid, (start[0], start[1]), tx, ty)
    if goal_xy is None:
        return {"rejected": "goal"}
    path = planner.astar(grid, (start[0], start[1]), goal_xy)
    if path is None:
        return {"rejected": "astar"}
    cut = []
    for p in path:
        cut.append(p)
        if _dist(p, goal_xy) <= STOP_POINT_DIST:
            break
    if len(cut) < 2:
        return {"rejected": "nodes_few"}
    nodes = resample_path(cut, spacing)
    if len(nodes) < 4:
        return {"rejected": "nodes_few"}

    # 初始 yaw：面朝目标（单房间内自然以可见为主）
    target_pt = np.array([tx, ty, th])   # 顶面点：投影目标（不在体积内部）
    start_yaw = np.arctan2(ty - start[1], tx - start[0]) + float(rng.uniform(-0.3, 0.3))
    env.set_robot(start[0], start[1], start_yaw)
    env.forward()
    visible = visible_at(env, grid, planner, (start[0], start[1]), goal_xy, target_pt)

    poses = build_poses((start[0], start[1]), start_yaw, nodes)

    frame_paths, node_labels = [], []
    for k, (x, y, yaw) in enumerate(poses):
        env.set_robot(x, y, yaw)
        env.forward()
        fname = f"{ep_id}_n{k:03d}.png"
        env.save_frame(frames_dir / fname)
        frame_paths.append(f"frames/{fname}")
        dist = _dist((x, y), goal_xy)   # 距目标点（家具旁自由格）——stop/mode 判据
        vis = visible_at(env, grid, planner, (x, y), goal_xy, target_pt)
        uv = env.project(target_pt) if vis else None
        mode, goal = label_state(dist, vis, uv)
        wps = waypoints_from_nodes(poses[k:], (x, y), yaw)
        node_labels.append({"dist": dist, "vis": vis, "goal": goal, "mode": mode, "wps": wps})

    instruction = INSTRUCTION_TPL.format(room=room, name=name)
    samples, mode_count = [], {"move": 0, "search": 0, "stop": 0}
    for k in range(2, len(poses)):
        nl = node_labels[k]
        mode_count[nl["mode"]] += 1
        samples.append({
            "sample_id": f"{ep_id}_s{k:03d}", "episode_id": ep_id, "split": split,
            "instruction": instruction,
            "target": {"room": room, "name": name, "pos": [tx, ty]},
            "robot_world": {"x": round(poses[k][0], 3), "y": round(poses[k][1], 3),
                            "yaw": round(poses[k][2], 4)},
            "frames": [frame_paths[k - 2], frame_paths[k - 1], frame_paths[k]],
            "goal": nl["goal"], "waypoints": nl["wps"], "mode": nl["mode"],
            "meta": {"dist_to_goal": round(nl["dist"], 3), "target_visible": nl["vis"],
                     "ep_visible_start": visible},
        })
    return {"episode": ep_id, "start_visible": visible,
            "n_nodes": len(poses), "n_samples": len(samples),
            "samples": samples, "mode_count": mode_count}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_episodes", type=int, default=300)
    ap.add_argument("--out_dir", type=pathlib.Path, default=DATA_DIR / "out_living")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "frames").mkdir(exist_ok=True)

    grid, xlim, ylim = build_room_grid()
    planner = GridPlanner.from_occupancy(grid, xlim, ylim, res=0.1, inflate=0.5)
    env = NavEnv(scene_path=SCENE, has_objects=False)

    all_samples, stats = [], {"n_ok": 0, "reject": {}, "visible_ep": 0, "search_ep": 0,
                              "mode": {"move": 0, "search": 0, "stop": 0}}
    for ep in range(args.n_episodes):
        r = gen_episode(env, planner, grid, rng, ep, assign_split(ep), args.out_dir)
        if "rejected" in r:
            stats["reject"][r["rejected"]] = stats["reject"].get(r["rejected"], 0) + 1
            continue
        stats["n_ok"] += 1
        stats["visible_ep" if r["start_visible"] else "search_ep"] += 1
        for m, c in r["mode_count"].items():
            stats["mode"][m] += c
        all_samples.extend(r["samples"])

    (args.out_dir / "samples.jsonl").write_text(
        "\n".join(json.dumps(s, ensure_ascii=False) for s in all_samples))
    (args.out_dir / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"episodes ok={stats['n_ok']} reject={stats['reject']} samples={len(all_samples)}")
    print(f"mode={stats['mode']} visible_ep={stats['visible_ep']} search_ep={stats['search_ep']}")


if __name__ == "__main__":
    main()
