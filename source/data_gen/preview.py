"""数据抽检可视化：重构场景重渲染，图片 + 右侧信息面板合成一张图，供人工检查。

布局（文字不遮挡图片）：
  左：渲染帧（512×384），只画最小标注——goal 红色十字、waypoint 蓝色圆点+编号、左下角像素轴(u→/v↓)
  右：深色信息面板（540 宽），大号清晰字体，含自然语言指令、像素坐标、米制坐标
产出 out_dir/preview/ 下 PNG + index.html。

运行：python source/data_gen/preview.py --out_dir data/out_smoke --n_samples 200
"""
from __future__ import annotations

import argparse
import json
import pathlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # 入口在子包：source/ 上 sys.path，供包 import

from data_gen.vln_env import NavEnv, COLORS
from data_gen.gen_data import WAYPOINT_LOOKAHEAD, rel_to_world
from sft.dataset import MODE_COLORS
from common.paths import FONT_PATH, DATA_DIR

# 中文清晰字体（Noto Sans CJK SC；index=2 为简体中文面）
_FONT_PATH = FONT_PATH
_FONT_INDEX = 2

PANEL_W = 540
FRAME_W, FRAME_H = 512, 384


def _font(size):
    """惰性加载中文字体；缺字体时回退默认字体（可继续跑但中文乱码）。"""
    try:
        return ImageFont.truetype(_FONT_PATH, size, index=_FONT_INDEX)
    except Exception:
        return ImageFont.load_default()


def load_samples(samples_path):   # 读 samples.jsonl，每行一个样本 dict
    with open(samples_path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]   # 跳过空行


def draw_cross(draw, u, v, color, r=9, width=2):   # 画十字（横竖两线）目标标记
    draw.line([u - r, v, u + r, v], fill=color, width=width)   # 横线
    draw.line([u, v - r, u, v + r], fill=color, width=width)   # 竖线


def draw_pixel_axes(draw, H):
    """左下角画像素坐标系指示：u→（黄）v↓（青）。"""
    x, y = 18, H - 18
    draw.line([x, y, x + 40, y], fill=(255, 220, 0), width=3)
    draw.text((x + 46, y - 8), "u", font=_font(13), fill=(255, 220, 0))
    draw.line([x, y, x, y - 40], fill=(0, 220, 220), width=3)
    draw.text((x + 4, y - 46), "v", font=_font(13), fill=(0, 220, 220))


def render_preview(env, sample, out_path):
    """渲染当前帧 + 右侧信息面板，合成一张图；返回 goal 重投影误差 px 或 None。"""
    target = sample["target"]                       # 目标物体描述
    for i, o in enumerate(sample["objects"]):
        env.place_object(i, o["pos"][0], o["pos"][1])     # 重构物体位置
        env.set_object(i, o["shape"], COLORS[o["color"]]) # 重构形状 + 颜色

    rx, ry, ryaw = (sample["robot_world"]["x"], sample["robot_world"]["y"],
                    sample["robot_world"]["yaw"])   # 机器人位姿（世界系）
    env.set_robot(rx, ry, ryaw)                     # 重构机器人位姿
    env.forward()
    frame = Image.fromarray(env.render())           # 渲染当前帧
    draw = ImageDraw.Draw(frame)

    # ---- 图上标注（仅位置标记，文字进面板）----
    t = [o for o in sample["objects"] if o["id"] == target["id"]][0]   # 目标物体（唯一）
    tx, ty = t["pos"][0], t["pos"][1]
    uv = env.project(np.array([tx, ty, 0.15]))      # 目标中心投影像素
    err = None
    if uv is not None:
        gu, gv = int(round(uv[0])), int(round(uv[1]))   # 取整像素坐标
        draw_cross(draw, gu, gv, (255, 0, 0))       # 红色十字标 goal
        if sample["goal"]["valid"]:
            err = abs(uv[0] - sample["goal"]["u"]) + abs(uv[1] - sample["goal"]["v"])   # 重投影误差(px)

    wp_lines = []                                   # 路点文字描述行
    for wi, wp in enumerate(sample["waypoints"]):
        if not wp["valid"]:
            wp_lines.append(f"wp{wi+1}: 无效")      # 无效路点（路径太短）
            continue
        xm, ym = wp["x"] * WAYPOINT_LOOKAHEAD[wi], wp["y"] * WAYPOINT_LOOKAHEAD[wi]   # 归一化 → 米
        deg = np.degrees(np.arctan2(wp["sin"], wp["cos"]))   # 相对朝向（度）
        wp_lines.append(f"wp{wi+1}: 前{xm:+.2f}m 左{ym:+.2f}m 偏{deg:+.0f}°")
        wx, wy = rel_to_world(rx, ry, ryaw, xm, ym)   # 路点相对 → 世界坐标
        p = env.project(np.array([wx, wy, 0.15]))     # 路点投影像素
        if p is not None:
            draw.ellipse([p[0] - 4, p[1] - 4, p[0] + 4, p[1] + 4],
                         outline=(0, 0, 255), width=2)   # 蓝色圆点
            draw.text((p[0] + 6, p[1] - 7), str(wi + 1), font=_font(13), fill=(120, 170, 255))   # 路点编号

    draw_pixel_axes(draw, FRAME_H)                  # 左下角像素轴

    # ---- 右侧信息面板 ----
    mode = sample["mode"]
    mcolor = MODE_COLORS[mode]                      # 模式颜色
    deg = np.degrees(ryaw)                          # 机器人 yaw（度）
    f_title, f_body = _font(22), _font(19)          # 标题/正文字体

    lines = []  # (text, color, font)
    lines.append((f"指令: {sample['instruction']}  [ {mode} ]", mcolor, f_title))
    lines.append(("", (255, 255, 255), f_body))
    lines.append(("—— 像素坐标 ——", (150, 200, 255), f_body))
    lines.append((f"goal (u,v) = ({sample['goal']['u']}, {sample['goal']['v']})",
                  (255, 255, 255), f_body))
    lines.append(("原点左上 u→右 v→下", (140, 140, 150), _font(15)))
    lines.append(("", (255, 255, 255), f_body))
    lines.append(("—— 米制坐标 ——", (150, 200, 255), f_body))
    lines.append((f"robot (x,y,yaw) = ({rx:.2f}, {ry:.2f}, {deg:+.0f}°)",
                  (255, 255, 255), f_body))
    lines.append((f"target (x,y) = ({tx:.2f}, {ty:.2f})", (255, 255, 255), f_body))
    lines.append((f"dist = {sample['meta']['dist_to_goal']:.2f} m", (255, 255, 255), f_body))
    lines.append(("", (255, 255, 255), f_body))
    lines.append(("waypoints（机器人相对/米制）:", (150, 200, 255), f_body))
    for wl in wp_lines:
        lines.append((wl, (230, 230, 235), f_body))

    # 重算面板高度（lines 已最终确定）；行高统一按字体判（标题 26px、正文 25px）
    line_h = lambda fnt: 26 if fnt is f_title else 25     # 行高（标题 26 / 正文 25）
    panel_h = max(FRAME_H, 20 + sum(line_h(fnt) for _, _, fnt in lines) + 40)   # 面板高度
    panel = Image.new("RGB", (PANEL_W, panel_h), (14, 14, 18))   # 深色面板画布
    pd = ImageDraw.Draw(panel)

    y = 14                                            # 首行纵坐标
    for txt, col, fnt in lines:
        pd.text((16, y), txt, font=fnt, fill=col)     # 逐行写面板文字
        y += line_h(fnt)
    pd.text((16, panel_h - 30), sample["sample_id"], font=_font(14), fill=(120, 120, 130))   # 底部 sample_id

    # ---- 合成 ----
    comp_h = max(FRAME_H, panel_h)                    # 合成图高度
    comp = Image.new("RGB", (FRAME_W + PANEL_W, comp_h), (14, 14, 18))   # 左右拼接画布
    comp.paste(frame, (0, 0))                         # 左：帧
    comp.paste(panel, (FRAME_W, 0))                   # 右：面板
    comp.save(out_path)
    return err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=pathlib.Path, default=DATA_DIR / "out_smoke")
    ap.add_argument("--n_samples", type=int, default=200)
    args = ap.parse_args()

    samples = load_samples(args.out_dir / "samples.jsonl")   # 读样本集
    samples.sort(key=lambda s: s["sample_id"])               # 按 id 排序
    n = min(args.n_samples, len(samples))                    # 实际抽检数量
    idxs = np.linspace(0, len(samples) - 1, n).astype(int)   # 均匀抽样下标

    preview_dir = args.out_dir / "preview"
    preview_dir.mkdir(exist_ok=True)                         # 建预览目录
    env = NavEnv()                                           # 复用环境（只换位姿）

    errs = []                                                # goal 重投影误差集合
    html_rows = []                                           # index.html 行
    for j in idxs:
        s = samples[j]
        out = preview_dir / f"{s['sample_id']}.png"          # 每样本一张预览图
        err = render_preview(env, s, out)                    # 渲染合成
        if err is not None:
            errs.append(err)
        g = s["goal"]
        err_txt = f"err={err:.0f}px" if err is not None else "goal=不可见"   # 误差文字
        cap = (f"{s['sample_id']} | {s['instruction']} | {s['mode']} | "
               f"goal({g['u']},{g['v']}) | dist={s['meta']['dist_to_goal']}m | {err_txt}")   # 图注
        html_rows.append(
            f'<div class="item"><img src="{out.name}">'
            f'<div class="cap">{cap}</div></div>')

    html = ("<html><head><meta charset='utf-8'><style>"
            "body{font-family:sans-serif;background:#111;color:#eee}"
            ".item{display:inline-block;margin:10px;vertical-align:top}"
            "img{width:1040px;border:1px solid #333}.cap{font-size:13px;color:#aaa}"
            "</style></head><body><h2>ch2 数据抽检（" + str(n) + " 张）</h2>"
            + "".join(html_rows) + "</body></html>")
    (preview_dir / "index.html").write_text(html, encoding="utf-8")

    errs = np.array(errs) if errs else np.array([0.0])
    print(f"生成 {n} 张预览图 -> {preview_dir}")
    print(f"goal 重投影误差（px）：max={errs.max():.1f} mean={errs.mean():.2f}（应≈0）")


if __name__ == "__main__":
    main()
