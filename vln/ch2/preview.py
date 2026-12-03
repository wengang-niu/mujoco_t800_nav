"""ch2 抽检可视化：重构场景重渲染，图片 + 右侧信息面板合成一张图，供人工检查。

布局（文字不遮挡图片）：
  左：渲染帧（560×420），只画最小标注——goal 红色十字、waypoint 蓝色圆点+编号、左下角像素轴(u→/v↓)
  右：深色信息面板（520×420），大号清晰字体，含自然语言指令、像素坐标、米制坐标
产出 preview/ 下 PNG + index.html。

运行：python preview.py --out_dir out_smoke --n_samples 200
"""
from __future__ import annotations

import argparse
import json
import pathlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from vln_env import NavEnv, COLORS
from gen_data import WAYPOINT_LOOKAHEAD

ROOT = pathlib.Path(__file__).resolve().parent

# 中文清晰字体（Noto Sans CJK SC；index=2 为简体中文面）
_FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
_FONT_INDEX = 2

PANEL_W = 540
FRAME_W, FRAME_H = 512, 384


def _font(size):
    try:
        return ImageFont.truetype(_FONT_PATH, size, index=_FONT_INDEX)
    except Exception:
        return ImageFont.load_default()


F_TITLE = None   # 惰性加载
F_BODY = None
F_TINY = None


def rel_to_world(robot_x, robot_y, yaw, xr, yr):
    c, s = np.cos(yaw), np.sin(yaw)
    return robot_x + c * xr - s * yr, robot_y + s * xr + c * yr


def load_samples(samples_path):
    with open(samples_path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def draw_cross(draw, u, v, color, r=9, width=2):
    draw.line([u - r, v, u + r, v], fill=color, width=width)
    draw.line([u, v - r, u, v + r], fill=color, width=width)


def draw_pixel_axes(draw, H):
    """左下角画像素坐标系指示：u→（黄）v↓（青）。"""
    x, y = 18, H - 18
    draw.line([x, y, x + 40, y], fill=(255, 220, 0), width=3)
    draw.text((x + 46, y - 8), "u", font=_font(13), fill=(255, 220, 0))
    draw.line([x, y, x, y - 40], fill=(0, 220, 220), width=3)
    draw.text((x + 4, y - 46), "v", font=_font(13), fill=(0, 220, 220))


def render_preview(env, sample, out_path):
    """渲染当前帧 + 右侧信息面板，合成一张图；返回 goal 重投影误差 px 或 None。"""
    target = sample["target"]
    for i, o in enumerate(sample["objects"]):
        env.place_object(i, o["pos"][0], o["pos"][1])
        env.set_object(i, o["shape"], COLORS[o["color"]])

    rx, ry, ryaw = (sample["robot_world"]["x"], sample["robot_world"]["y"],
                    sample["robot_world"]["yaw"])
    env.set_robot(rx, ry, ryaw)
    env.forward()
    frame = Image.fromarray(env.render())
    draw = ImageDraw.Draw(frame)

    # ---- 图上标注（仅位置标记，文字进面板）----
    t = [o for o in sample["objects"] if o["id"] == target["id"]][0]
    tx, ty = t["pos"][0], t["pos"][1]
    uv = env.project(np.array([tx, ty, 0.15]))
    err = None
    if uv is not None:
        gu, gv = int(round(uv[0])), int(round(uv[1]))
        draw_cross(draw, gu, gv, (255, 0, 0))
        if sample["goal"]["valid"]:
            err = abs(uv[0] - sample["goal"]["u"]) + abs(uv[1] - sample["goal"]["v"])

    wp_lines = []
    for wi, wp in enumerate(sample["waypoints"]):
        if not wp["valid"]:
            wp_lines.append(f"wp{wi+1}: 无效")
            continue
        xm, ym = wp["x"] * WAYPOINT_LOOKAHEAD[wi], wp["y"] * WAYPOINT_LOOKAHEAD[wi]
        deg = np.degrees(np.arctan2(wp["sin"], wp["cos"]))
        wp_lines.append(f"wp{wi+1}: 前{xm:+.2f}m 左{ym:+.2f}m 偏{deg:+.0f}°")
        wx, wy = rel_to_world(rx, ry, ryaw, xm, ym)
        p = env.project(np.array([wx, wy, 0.15]))
        if p is not None:
            draw.ellipse([p[0] - 4, p[1] - 4, p[0] + 4, p[1] + 4],
                         outline=(0, 0, 255), width=2)
            draw.text((p[0] + 6, p[1] - 7), str(wi + 1), font=_font(13), fill=(120, 170, 255))

    draw_pixel_axes(draw, FRAME_H)

    # ---- 右侧信息面板 ----
    mode = sample["mode"]
    mcolor = {"stop": (0, 230, 0), "search": (255, 170, 0), "move": (110, 170, 255)}[mode]
    deg = np.degrees(ryaw)
    f_title, f_body = _font(22), _font(19)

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

    # 重算面板高度（lines 已最终确定）
    line_heights = [26 if fnt is f_title else 25 for _, _, fnt in lines]
    panel_h = max(FRAME_H, 20 + sum(line_heights) + 40)
    panel = Image.new("RGB", (PANEL_W, panel_h), (14, 14, 18))
    pd = ImageDraw.Draw(panel)

    y = 14
    for txt, col, fnt in lines:
        pd.text((16, y), txt, font=fnt, fill=col)
        y += 26 if fnt is f_title else 25
    pd.text((16, panel_h - 30), sample["sample_id"], font=_font(14), fill=(120, 120, 130))

    # ---- 合成 ----
    comp_h = max(FRAME_H, panel_h)
    comp = Image.new("RGB", (FRAME_W + PANEL_W, comp_h), (14, 14, 18))
    comp.paste(frame, (0, 0))
    comp.paste(panel, (FRAME_W, 0))
    comp.save(out_path)
    return err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=pathlib.Path, default=ROOT / "out_smoke")
    ap.add_argument("--n_samples", type=int, default=200)
    args = ap.parse_args()

    samples = load_samples(args.out_dir / "samples.jsonl")
    samples.sort(key=lambda s: s["sample_id"])
    n = min(args.n_samples, len(samples))
    idxs = np.linspace(0, len(samples) - 1, n).astype(int)

    preview_dir = args.out_dir / "preview"
    preview_dir.mkdir(exist_ok=True)
    env = NavEnv()

    errs = []
    html_rows = []
    for j in idxs:
        s = samples[j]
        out = preview_dir / f"{s['sample_id']}.png"
        err = render_preview(env, s, out)
        if err is not None:
            errs.append(err)
        g = s["goal"]
        err_txt = f"err={err:.0f}px" if err is not None else "goal=不可见"
        cap = (f"{s['sample_id']} | {s['instruction']} | {s['mode']} | "
               f"goal({g['u']},{g['v']}) | dist={s['meta']['dist_to_goal']}m | {err_txt}")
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
