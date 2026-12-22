"""SAGE-10k 场景 → MuJoCo MJCF 转换器（v1 试点）。

输入：SAGE 单场景解包目录（layout_*.json + objects/*.ply + objects/*_texture.png + materials/）
输出：{out}/{name}.xml + assets/（OBJ 网格 + 纹理 + tetra 复制）

设计约定（与 nav.xml 兼容）：
  - 坐标系米制、地板 z=0；euler 一律输出**弧度**（沿袭 serial_t800.xml:2 的 compiler angle="radian"）
  - 机器人 freejoint 占 qpos[0:7]，4 个 obj_i freejoint 紧随其后（与 nav.xml 同序）
  - 家具 = 静态 visual-only mesh（mass=0 / contype=0 / conaffinity=0）：只作视觉与遮挡射线，不参与碰撞
  - 门洞暂不切墙（单房间试点，整墙）；多房间/门洞后续版本再做
  - 场景整体平移 -spawn：机器人出生点（原点）落在房间内自由点，viewer 零点击即可见站立姿态

运行：python source/data_gen/sage_to_mjcf.py --scene_dir <解包目录> --out mujoco/nav/sage_v1 --name sage_v1
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import shutil
import struct
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # 入口在子包：source/ 上 sys.path

from common.paths import ROOT

TETRA_SRC = ROOT / "mujoco" / "nav" / "meshes" / "tetra.obj"           # 复用 nav 场景的三角锥
ROBOT_XML = ROOT / "mujoco" / "robot" / "t800" / "xml" / "serial_t800.xml"   # 机器人 include 源（绝对）


# ---- PLY 解析（SAGE 专有布局：UV 在独立 texcoord 段，face 段带双索引） ----

def _read_ply(path):   # 只支持 binary_little_endian（SAGE 实测格式）
    with open(path, "rb") as f:
        header = []
        while True:
            line = f.readline().decode("ascii", "replace").strip()
            header.append(line)
            if line == "end_header":
                break
        elems, cur = [], None
        for h in header:   # 收集 element/property 描述
            if h.startswith("element"):
                _, name, cnt = h.split()
                cur = (name, int(cnt), [])
                elems.append(cur)
            elif h.startswith("property") and cur is not None:
                p = h.split()
                cur[2].append(("list", p[2], p[3], p[4]) if p[1] == "list" else (p[2], p[1]))
        _ty = {"float": "f", "float32": "f", "double": "d", "uchar": "B",
               "int": "i", "uint": "I", "short": "h", "ushort": "H"}
        data = {}
        for name, cnt, props in elems:   # 逐 element 读二进制行
            rows = []
            for _ in range(cnt):
                row = {}
                for p in props:
                    if p[0] == "list":
                        n = struct.unpack("<" + _ty[p[1]], f.read(struct.calcsize("<" + _ty[p[1]])))[0]
                        row[p[3]] = list(struct.unpack("<" + str(n) + _ty[p[2]], f.read(struct.calcsize("<" + str(n) + _ty[p[2]]))))
                    else:
                        row[p[0]] = struct.unpack("<" + _ty[p[1]], f.read(struct.calcsize("<" + _ty[p[1]])))[0]
                rows.append(row)
            data[name] = rows
        return data


def ply_to_obj(ply_path, obj_path):   # PLY → OBJ，保留 vt 纹理坐标
    d = _read_ply(ply_path)
    lines = []
    for v in d["vertex"]:
        lines.append("v %g %g %g" % (v["x"], v["y"], v["z"]))
    for t in d.get("texcoord", []):
        lines.append("vt %g %g" % (t["s"], t["t"]))
    for fc in d["face"]:
        vi, ti = fc["vertex_indices"], fc.get("texcoord_indices")
        if ti and len(ti) == len(vi):
            lines.append("f " + " ".join("%d/%d" % (a + 1, b + 1) for a, b in zip(vi, ti)))
        else:
            lines.append("f " + " ".join("%d" % (a + 1) for a in vi))
    obj_path.write_text("\n".join(lines))
    return len(d["vertex"]), len(d["face"])


# ---- 几何辅助 ----

def _lookat(pos, target):   # 相机 xyaxes：右向量 + 上向量（pos 看向 target）
    f = [target[i] - pos[i] for i in range(3)]
    n = math.sqrt(sum(x * x for x in f))
    f = [x / n for x in f]
    r = [f[1], -f[0], 0.0]   # f × z(0,0,1)
    nr = math.sqrt(sum(x * x for x in r))
    r = [x / nr for x in r]
    u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]]
    return "%g %g %g %g %g %g" % (r[0], r[1], r[2], u[0], u[1], u[2])


def _circle_hit(x, y, obs):   # 点到障碍圆（保守圆半径 = 包围盒对角线/2）的距离 >= 0
    for (cx, cy, r) in obs:
        if math.hypot(x - cx, y - cy) < r:
            return True
    return False


def _free_points(bounds, obs, n, pair_min, rng):   # 采样 n 个互距 >= pair_min 的自由点
    x0, x1, y0, y1 = bounds
    pts, tries = [], 0
    while len(pts) < n and tries < 20000:
        tries += 1
        x = rng.random() * (x1 - x0) + x0
        y = rng.random() * (y1 - y0) + y0
        if _circle_hit(x, y, obs):
            continue
        if all(math.hypot(x - px, y - py) >= pair_min for px, py in pts):
            pts.append((x, y))
    return pts


def _emit_wall_seg(xml_lines, i, a, b, L, ang, w, t0, t1, shift):   # 墙段 [t0,t1]（比例）→ box geom
    if t1 - t0 < 1e-4:
        return
    mx = a["x"] + (t0 + t1) / 2 * (b["x"] - a["x"])
    my = a["y"] + (t0 + t1) / 2 * (b["y"] - a["y"])
    px, py = mx - shift[0], my - shift[1]
    sl = (t1 - t0) * L / 2
    xml_lines.append(f'  <geom name="wall_{i}_s{t0:.2f}" type="box" pos="{px:.3f} {py:.3f} {w["height"] / 2:.3f}" '
                     f'euler="{ang:.4f} 0 0" size="{sl:.3f} {w.get("thickness", 0.1) / 2:.3f} {w["height"] / 2:.3f}" '
                     f'rgba="0.72 0.70 0.66 1"/>')


def _emit_lintel(xml_lines, i, a, b, L, ang, w, t0, t1, door_h, shift):   # 门洞上方过梁（z 从门高到墙高）
    mx = a["x"] + (t0 + t1) / 2 * (b["x"] - a["x"])
    my = a["y"] + (t0 + t1) / 2 * (b["y"] - a["y"])
    px, py = mx - shift[0], my - shift[1]
    gap = w["height"] - door_h
    if gap <= 0.01:
        return
    xml_lines.append(f'  <geom name="lintel_{i}_{t0:.2f}" type="box" pos="{px:.3f} {py:.3f} {door_h + gap / 2:.3f}" '
                     f'euler="{ang:.4f} 0 0" size="{(t1 - t0) * L / 2:.3f} {w.get("thickness", 0.1) / 2:.3f} {gap / 2:.3f}" '
                     f'rgba="0.72 0.70 0.66 1"/>')


# ---- MJCF 生成 ----

def build_xml(layout, scene_dir, out, name):
    room = layout["rooms"][0]   # v1：取第一个（单房间试点）
    assets = out / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    xml_lines = []

    # 1) 网格与纹理资产：PLY→OBJ（保留 UV）+ 贴图复制；同名网格只转一次
    mesh_names, mats, dup = set(), [], set()
    for o in room["objects"]:
        hid = o["source_id"]
        if hid in dup:
            continue
        dup.add(hid)
        ply = scene_dir / "objects" / f"{hid}.ply"
        tex = scene_dir / "objects" / f"{hid}_texture.png"
        if not ply.exists():
            print(f"  [skip] 缺网格 {ply.name}（{o['type']}）")
            continue
        nv, nf = ply_to_obj(ply, assets / f"{hid}.obj")
        mesh_names.add(hid)
        if tex.exists():
            shutil.copy(tex, assets / f"{hid}_texture.png")
            mats.append(hid)
        print(f"  mesh {hid}: {nv} 顶点 {nf} 面 {'+贴图' if tex.exists() else ''}")

    # 地板贴图（materials/{room}_floor.png，缺失则回退内置棋盘格）
    floor_tex = scene_dir / "materials" / f"{room['id']}_floor.png"
    use_floor_tex = floor_tex.exists()
    if use_floor_tex:
        shutil.copy(floor_tex, assets / "floor.png")

    shutil.copy(TETRA_SRC, assets / "tetra.obj")   # 4 物体三角锥候选复用 nav 网格

    # 2) 房间包围盒与平移量：机器人出生点选「离家具最远的自由点」，平移 -spawn 后机器人在原点
    xs = [w["start_point"]["x"] for w in room["walls"]] + [w["end_point"]["x"] for w in room["walls"]]
    ys = [w["start_point"]["y"] for w in room["walls"]] + [w["end_point"]["y"] for w in room["walls"]]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    obs = [(o["position"]["x"], o["position"]["y"],
            math.hypot(o["dimensions"]["width"], o["dimensions"]["length"]) / 2 + 0.2)
           for o in room["objects"]]
    rng = random.Random(0)
    cand = _free_points((x0 + 0.9, x1 - 0.9, y0 + 0.9, y1 - 0.9), obs, 60, 0.0, rng)
    safe = [p for p in cand if min(math.hypot(p[0] - cx0, p[1] - cy0) for cx0, cy0, _ in obs) >= 0.5] \
        or cand or [((x0 + x1) / 2, (y0 + y1) / 2)]
    # 出生点 = 安全候选里离房间中心最远的（避开灯光汇聚中心，nav 契约下机器人仍站在原点）
    ctr = ((x0 + x1) / 2, (y0 + y1) / 2)
    spawn = max(safe, key=lambda p: (math.hypot(p[0] - ctr[0], p[1] - ctr[1]),
                                     min(math.hypot(p[0] - cx0, p[1] - cy0) for cx0, cy0, _ in obs)))
    sx, sy = spawn
    print(f"  房间 {room['id']} {room['room_type']}: {x1 - x0:.2f}×{y1 - y0:.2f}m "
          f"({len(room['objects'])} 物体 / {len(mesh_names)} 网格)，机器人生在场景坐标 ({sx:.2f}, {sy:.2f})")

    cx, cy = (x0 + x1) / 2 - sx, (y0 + y1) / 2 - sy   # 平移后的房间中心

    def S(x, y, z=0.0):   # 场景坐标 → 平移后坐标
        return x - sx, y - sy, z

    # 3) 静态几何：墙（box，按门洞切段+过梁）+ 家具（visual mesh）+ 地板（plane）
    for i, w in enumerate(room["walls"]):
        a, b = w["start_point"], w["end_point"]
        dx, dy = b["x"] - a["x"], b["y"] - a["y"]
        L = math.hypot(dx, dy)
        ang = math.atan2(dy, dx)   # 墙方向角（弧度，沿袭 radian compiler）
        doors = sorted((d for d in room["doors"] if d["wall_id"] == w["id"]),
                       key=lambda d: d["position_on_wall"])
        cuts = []   # 门洞区间 [(起点比例, 终点比例, 门高)]，用来切段 + 补过梁
        for d in doors:
            dw = d.get("width", 0.95)
            p = d["position_on_wall"]
            cuts.append((p - dw / 2 / L, p + dw / 2 / L, d.get("height", 2.05)))
        seg = 0.0
        for c0, c1, dh in cuts:   # 洞前段 → 门洞（过梁）→ 续段
            c0 = max(seg, c0)
            _emit_wall_seg(xml_lines, i, a, b, L, ang, w, seg, c0, (sx, sy))
            _emit_lintel(xml_lines, i, a, b, L, ang, w, c0, c1, dh, (sx, sy))
            seg = max(seg, c1)
        _emit_wall_seg(xml_lines, i, a, b, L, ang, w, seg, 1.0, (sx, sy))   # 洞后段（无门时 = 整墙）

    for i, o in enumerate(room["objects"]):   # 家具：静态 visual-only（无碰撞）
        p = o["position"]; r = o["rotation"]
        px, py, pz = S(p["x"], p["y"], p["z"])
        # euler 按 eulerseq="zyx" 顺序输出 (rz, ry, rx)：robot include 的 compiler 全局合并为 zyx（robot 也按此约定），
        # 且官方 SAGE 变换 Rz·Ry·Rx（extrinsic XYZ = intrinsic ZYX）与之完全一致
        xml_lines.append(f'  <body name="fur_{i}" pos="{px:.3f} {py:.3f} {pz:.3f}" euler="{r["z"] * math.pi / 180:.4f} '
                         f'{r["y"] * math.pi / 180:.4f} {r["x"] * math.pi / 180:.4f}">')
        xml_lines.append(f'    <geom type="mesh" mesh="{o["source_id"]}" mass="0" contype="0" conaffinity="0"'
                         + (f' material="mat_{o["source_id"]}"' if o["source_id"] in mats else "") + '/>')
        # 碰撞盒（JSON dimensions，body 已含位姿旋转）：机器人可碰到家具；group=3 不渲染
        d = o["dimensions"]
        xml_lines.append(f'    <geom type="box" size="{d["width"] / 2:.3f} {d["length"] / 2:.3f} {d["height"] / 2:.3f}" '
                         f'pos="0 0 {d["height"] / 2:.3f}" group="3" rgba="0.9 0.5 0.2 0.3"/>')
        xml_lines.append("  </body>")

    # 4) 4 个 nav 目标物体（命名契约 obj_i，抄 nav.xml）+ 自由摆放点
    obj_spots = _free_points((x0 + 0.9, x1 - 0.9, y0 + 0.9, y1 - 0.9), obs, 4, 2.0, rng)
    for i, (ox, oy) in enumerate(obj_spots):
        px, py, _ = S(ox, oy)
        xml_lines.append(f'  <body name="obj_{i}" pos="{px:.3f} {py:.3f} 0">')
        xml_lines.append(f'    <geom name="obj_{i}_box"    type="box"      size="0.12 0.12 0.12" pos="0 0 0.12"  mass="0.5" rgba="0.8 0.8 0.8 1"/>')
        xml_lines.append(f'    <geom name="obj_{i}_tetra"  type="mesh"     mesh="tetra" pos="0 0 0.06"            mass="0.5" rgba="0.8 0.8 0.8 1"/>')
        xml_lines.append(f'    <geom name="obj_{i}_sphere" type="sphere"   size="0.12"         pos="0 0 0.12"  mass="0.5" rgba="0.8 0.8 0.8 1"/>')
        xml_lines.append(f'    <geom name="obj_{i}_cyl"    type="cylinder" size="0.11 0.176"   pos="0 0 0.176" mass="0.5" rgba="0.8 0.8 0.8 1"/>')
        xml_lines.append(f'    <freejoint name="obj_{i}_fj"/>')
        xml_lines.append("  </body>")

    # 5) 灯光：室内三件套——key 暖主光开阴影（形状线索）、fill 冷补光、headlight 中等
    #    校准依据：官方 Blender 预览为暖色高对比；此配方 showcase 亮度 83→118、暖色 18.2 万、过曝 <0.5%
    xml_lines.append(f'  <light name="key" type="directional" pos="{cx + 2.0:.2f} {cy - 2.0:.2f} 6.0" dir="{_dir_to(cx + 2.0, cy - 2.0, 6.0, (cx, cy, 0.0))}" '
                     f'diffuse="0.75 0.68 0.55" specular="0.05 0.05 0.05" castshadow="true"/>')
    xml_lines.append(f'  <light name="fill" type="directional" pos="{cx - 2.0:.2f} {cy + 2.0:.2f} 6.0" dir="{_dir_to(cx - 2.0, cy + 2.0, 6.0, (cx, cy, 0.0))}" '
                     f'diffuse="0.22 0.22 0.24" specular="0 0 0" castshadow="false"/>')

    # 6) 相机：topdown 沿用 nav 命名（viz 依赖），showcase 3/4 视角
    xml_lines.append(f'  <camera name="topdown" pos="{cx:.2f} {cy:.2f} {max(x1 - x0, y1 - y0) * 1.2:.2f}" xyaxes="1 0 0 0 1 0" fovy="55"/>')
    xml_lines.append(f'  <camera name="showcase" pos="{cx + 3.0:.2f} {cy + 2.5:.2f} 3.2" xyaxes="{_lookat((cx + 3.0, cy + 2.5, 3.2), (cx, cy, 1.0))}" fovy="50"/>')

    # 7) 拼装完整 XML（robot include 在前：freejoint 序与 nav.xml 一致；路径按输出目录动态取相对）
    robot_inc = os.path.relpath(ROBOT_XML, out.resolve())
    body = "\n".join(xml_lines)
    mesh_xml = "\n".join(f'<mesh name="{m}" file="{m}.obj"/>' for m in sorted(mesh_names))
    mat_xml = "\n".join(f'<texture type="2d" name="tex_{m}" file="{m}_texture.png"/>'
                        f'<material name="mat_{m}" texture="tex_{m}" specular="0.1" shininess="0.2"/>' for m in mats)
    floor_asset = (f'<texture type="2d" name="tex_floor" file="floor.png"/>'
                   f'<material name="mat_floor" texture="tex_floor" texrepeat="3 4" reflectance="0"/>') \
        if use_floor_tex else (f'<texture type="2d" name="groundplane" builtin="checker" mark="edge" '
                               f'rgb1="0.96 0.96 0.98" rgb2="0.9 0.9 0.93" markrgb="0.74 0.75 0.8" width="512" height="512"/>'
                               f'<material name="mat_floor" texture="groundplane" texuniform="true" texrepeat="0.8 0.8" reflectance="0"/>')
    floor_geom = f'<geom name="floor" type="plane" size="{(x1 - x0) / 2 + 0.15:.2f} {(y1 - y0) / 2 + 0.15:.2f} 0.1" ' \
                 f'material="mat_floor" pos="{cx:.2f} {cy:.2f} 0" conaffinity="7" condim="3" friction="1.0"/>'
    xml = f"""<mujoco model="{name}">
  <!-- SAGE-10k 转换场景（{room['room_type']}，{x1 - x0:.1f}×{y1 - y0:.1f}m）：墙/家具视觉来自 SAGE，机器人+4 物体沿用 nav 契约。
       euler 均为弧度（沿袭 robot 文件 compiler angle="radian"）；家具无碰撞（contype=0），墙按门洞切段。 -->
  <include file="{robot_inc}"/>

  <compiler meshdir="assets" texturedir="assets" angle="radian" eulerseq="zyx"/>   <!-- eulerseq 显式 zyx：与 robot include 的 compiler 一致，euler 三元组按 (z,y,x) 解读 -->

  <!-- statistic 让 viewer 初始自由相机正对出生点（原点，机器人脚下）：否则默认相机在封闭房间外正对白墙/看向别处 -->
  <statistic center="0 0 1.2" extent="2"/>

  <!-- 灯光：key 暖主光开阴影 + fill 冷补光 + 中等 headlight（B 版校准，见上方灯光块注释） -->
  <visual>
    <headlight diffuse="0.4 0.4 0.4" ambient="0.35 0.35 0.35" specular="0.1 0.1 0.1"/>
    <rgba haze="0.1 0.1 0.1 0.05"/>
    <global azimuth="150" elevation="-20"/>
  </visual>

  <asset>
    {mesh_xml}
    <mesh name="tetra" file="tetra.obj"/>
    {mat_xml}
    {floor_asset}
  </asset>

  <worldbody>
    {floor_geom}
    {body}
  </worldbody>
</mujoco>
"""
    (out / f"{name}.xml").write_text(xml)
    print(f"saved -> {out / f'{name}.xml'}")


def _dir_to(px, py, pz, target):   # 灯光 dir：从 pos 指向 target 的单位向量
    dx, dy, dz = target[0] - px, target[1] - py, target[2] - pz
    n = math.sqrt(dx * dx + dy * dy + dz * dz)
    return f"{dx / n:.3f} {dy / n:.3f} {dz / n:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene_dir", type=pathlib.Path, required=True)   # SAGE 场景解包目录
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "mujoco" / "nav" / "sage_v1")   # 输出目录
    ap.add_argument("--name", default="sage_v1")   # XML 模型名（=文件名）
    args = ap.parse_args()

    layout_file = next(args.scene_dir.glob("layout_*.json"))
    layout = json.loads(layout_file.read_text())
    build_xml(layout, args.scene_dir, args.out, args.name)


if __name__ == "__main__":
    main()
