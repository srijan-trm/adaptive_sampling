"""Generate per-scene RMSE plots (with CI/std whiskers) and render/allocation heatmap panels using NumPy + Pillow."""

import csv
import os
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
os.chdir(ROOT)


def to_srgb_uint8(img: np.ndarray) -> np.ndarray:
    g = np.power(np.clip(img, 0.0, 1.0), 1.0 / 2.2)
    return (g[::-1] * 255.0 + 0.5).astype(np.uint8)


def inferno_lut() -> np.ndarray:
    """256x3 uint8 inferno-like colormap LUT."""
    stops = np.array([
        [0.00, 0, 0, 4],
        [0.25, 87, 16, 110],
        [0.50, 188, 55, 84],
        [0.75, 249, 142, 9],
        [1.00, 252, 255, 164],
    ], dtype=np.float64)
    xs = np.linspace(0.0, 1.0, 256)
    lut = np.empty((256, 3), dtype=np.uint8)
    for c in range(3):
        lut[:, c] = np.clip(np.interp(xs, stops[:, 0], stops[:, c + 1]), 0, 255).astype(np.uint8)
    return lut


INFERNO = inferno_lut()


def heatmap_rgb(samples: np.ndarray, vmax: float | None = None) -> tuple[np.ndarray, float, float]:
    s = samples.astype(np.float64)
    vmin = float(np.min(s))
    if vmax is None:
        vmax = float(np.percentile(s, 99.5))
    if vmax <= vmin:
        vmax = vmin + 1.0
    norm = np.clip((s - vmin) / (vmax - vmin), 0.0, 1.0)
    idx = (norm[::-1] * 255.0 + 0.5).astype(np.int32)
    return INFERNO[idx], vmin, vmax


def load_results_csv(path: str = "results/results.csv") -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def draw_scene_panels(scene: str, budget: int, out_dir: str = "results"):
    u = np.load(f"out/{scene}_uniform_{budget}.npy")
    a = np.load(f"out/{scene}_sigma_over_n_{budget}.npy")
    n = np.load(f"out/{scene}_sigma_over_n_{budget}_samples.npy")
    ref = np.load(f"reference/{scene}_ref.npy")

    h, w = u.shape[:2]
    pad = 16
    top_h = 44
    cbar_w = 24
    cbar_pad = 64
    canvas_w = pad * 5 + w * 4 + cbar_w + cbar_pad
    canvas_h = top_h + h + pad + 24

    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    u_rmse = float(np.sqrt(np.mean((u.astype(np.float64) - ref.astype(np.float64)) ** 2)))
    a_rmse = float(np.sqrt(np.mean((a.astype(np.float64) - ref.astype(np.float64)) ** 2)))

    panels = [
        (to_srgb_uint8(u), f"Uniform ({budget} spp) RMSE={u_rmse:.4f}"),
        (to_srgb_uint8(a), f"Adaptive sigma/n ({budget} avg) RMSE={a_rmse:.4f}"),
        (to_srgb_uint8(ref), "Reference"),
    ]
    hmap, vmin, vmax = heatmap_rgb(n)
    panels.append((hmap, f"Samples/px (min={int(n.min())}, max={int(n.max())})"))

    draw.text((pad, 6), f"{scene.upper()} renders and allocation heatmap @ {budget} avg spp", fill=(20, 20, 20), font=font)
    for idx, (arr, title) in enumerate(panels):
        x0 = pad + idx * (w + pad)
        y0 = top_h
        draw.text((x0, y0 - 16), title, fill=(30, 30, 30), font=font)
        canvas.paste(Image.fromarray(arr, "RGB"), (x0, y0))

    # Colorbar next to heatmap
    cx0 = pad * 5 + w * 4 - 4
    grad = np.repeat(INFERNO[::-1][:, None, :], cbar_w, axis=1)
    cbar_img = Image.fromarray(grad, "RGB").resize((cbar_w, h), Image.Resampling.BILINEAR)
    canvas.paste(cbar_img, (cx0, top_h))
    draw.rectangle([cx0, top_h, cx0 + cbar_w, top_h + h], outline=(80, 80, 80))
    draw.text((cx0 + cbar_w + 6, top_h), f"{vmax:.0f} spp", fill=(30, 30, 30), font=font)
    draw.text((cx0 + cbar_w + 6, top_h + h // 2 - 6), f"{0.5*(vmin+vmax):.0f}", fill=(30, 30, 30), font=font)
    draw.text((cx0 + cbar_w + 6, top_h + h - 12), f"{vmin:.0f} spp", fill=(30, 30, 30), font=font)

    out_path = os.path.join(out_dir, f"fig_{scene}_panels.png")
    canvas.save(out_path)
    return out_path


def draw_scene_rmse_plot(scene: str, rows: list[dict], budgets: list[int],
                         main_budget: int, out_dir: str = "results"):
    """Draw RMSE bar chart with whiskers (left) + RMSE vs budget lines (right)."""
    W, H = 980, 420
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    s_rows = [r for r in rows if r["scene"] == scene]
    if not s_rows:
        return None

    def get_row(b, rule):
        for r in s_rows:
            if int(r["budget"]) == b and r["rule"] == rule:
                return r
        return None

    # --- Left subplot: bars at main_budget ---
    mb = main_budget if get_row(main_budget, "sigma_over_n") else int(s_rows[0]["budget"])
    r_sn = get_row(mb, "sigma_over_n")
    r_se = get_row(mb, "se")

    bars = []
    if r_sn:
        bars.append(("Uni EqRay", float(r_sn["uni_mean"]), float(r_sn["uni_std"]), (110, 120, 135)))
        bars.append(("Ad sigma/n", float(r_sn["adapt_mean"]), float(r_sn["adapt_std"]), (34, 139, 94)))
    if r_se:
        bars.append(("Ad SE", float(r_se["adapt_mean"]), float(r_se["adapt_std"]), (217, 119, 6)))
    if r_sn:
        bars.append(("Uni EqTime", float(r_sn["uni_eqt_mean"]), float(r_sn["uni_eqt_std"]), (59, 130, 246)))

    lx0, ly0, lx1, ly1 = 70, 55, 450, 355
    draw.text((20, 12), f"{scene.upper()} RMSE @ {mb} avg spp (5 seeds, mean +- std)", fill=(20, 20, 20), font=font)
    draw.line([(lx0, ly0), (lx0, ly1), (lx1, ly1)], fill=(60, 60, 60), width=2)

    if bars:
        ymax = max(v + err for _, v, err, _ in bars) * 1.18
        ymax = max(ymax, 1e-6)
        for tick in range(5):
            frac = tick / 4.0
            yy = int(ly1 - frac * (ly1 - ly0))
            draw.line([(lx0, yy), (lx1, yy)], fill=(230, 230, 230), width=1)
            draw.text((8, yy - 6), f"{frac * ymax:.4f}", fill=(80, 80, 80), font=font)

        slot_w = (lx1 - lx0) / len(bars)
        bar_w = int(slot_w * 0.56)
        for i, (lbl, val, err, col) in enumerate(bars):
            cx = int(lx0 + (i + 0.5) * slot_w)
            bx0, bx1 = cx - bar_w // 2, cx + bar_w // 2
            by = int(ly1 - (val / ymax) * (ly1 - ly0))
            draw.rectangle([bx0, by, bx1, ly1], fill=col)
            # Whisker
            wy0 = int(ly1 - ((val + err) / ymax) * (ly1 - ly0))
            wy1 = int(ly1 - (max(0.0, val - err) / ymax) * (ly1 - ly0))
            draw.line([(cx, wy0), (cx, wy1)], fill=(20, 20, 20), width=2)
            draw.line([(cx - 6, wy0), (cx + 6, wy0)], fill=(20, 20, 20), width=2)
            draw.line([(cx - 6, wy1), (cx + 6, wy1)], fill=(20, 20, 20), width=2)
            draw.text((bx0, max(ly0, wy0 - 14)), f"{val:.4f}", fill=(20, 20, 20), font=font)
            draw.text((bx0 - 4, ly1 + 8), lbl, fill=(30, 30, 30), font=font)

    # --- Right subplot: RMSE vs budget ---
    rx0, ry0, rx1, ry1 = 540, 55, 945, 355
    draw.text((rx0, 12), f"{scene.upper()} RMSE vs Budget (spp)", fill=(20, 20, 20), font=font)
    draw.line([(rx0, ry0), (rx0, ry1), (rx1, ry1)], fill=(60, 60, 60), width=2)

    avail_b = sorted({int(r["budget"]) for r in s_rows})
    if avail_b:
        series = [
            ("Uniform", "uni_mean", (110, 120, 135)),
            ("sigma/n", "adapt_mean", (34, 139, 94)),
            ("SE (old)", "adapt_mean", (217, 119, 6)),
        ]
        vals = []
        for b in avail_b:
            r1 = get_row(b, "sigma_over_n")
            r2 = get_row(b, "se")
            if r1:
                vals.extend([float(r1["uni_mean"]), float(r1["adapt_mean"])])
            if r2:
                vals.append(float(r2["adapt_mean"]))
        ymax_r = max(vals) * 1.15 if vals else 1.0

        for tick in range(5):
            frac = tick / 4.0
            yy = int(ry1 - frac * (ry1 - ry0))
            draw.line([(rx0, yy), (rx1, yy)], fill=(230, 230, 230), width=1)
            draw.text((rx0 - 54, yy - 6), f"{frac * ymax_r:.4f}", fill=(80, 80, 80), font=font)

        xs_map = {}
        for idx_b, b in enumerate(avail_b):
            px = int(rx0 + 30 + (idx_b / max(len(avail_b) - 1, 1)) * (rx1 - rx0 - 60)) if len(avail_b) > 1 else (rx0 + rx1) // 2
            xs_map[b] = px
            draw.text((px - 10, ry1 + 8), str(b), fill=(30, 30, 30), font=font)

        for lbl, key, col in series:
            rule = "se" if "SE" in lbl else "sigma_over_n"
            pts = []
            for b in avail_b:
                rr = get_row(b, rule)
                if rr:
                    v = float(rr[key])
                    py = int(ry1 - (v / ymax_r) * (ry1 - ry0))
                    pts.append((xs_map[b], py))
            if len(pts) >= 2:
                draw.line(pts, fill=col, width=2)
            for px, py in pts:
                draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=col)

        # Legend
        for li, (lbl, _, col) in enumerate(series):
            ly = ry0 + 6 + li * 16
            draw.rectangle([rx1 - 110, ly, rx1 - 98, ly + 10], fill=col)
            draw.text((rx1 - 92, ly), lbl, fill=(30, 30, 30), font=font)

    out_path = os.path.join(out_dir, f"fig_{scene}_rmse.png")
    img.save(out_path)
    return out_path


def generate_all(scenes=None, budgets=None, main_budget: int = 64):
    os.makedirs("results", exist_ok=True)
    rows = load_results_csv("results/results.csv")
    if scenes is None:
        scenes = sorted({r["scene"] for r in rows})
    if budgets is None:
        budgets = sorted({int(r["budget"]) for r in rows})

    for s in scenes:
        draw_scene_rmse_plot(s, rows, budgets, main_budget)
        if os.path.exists(f"out/{s}_sigma_over_n_{main_budget}.npy"):
            draw_scene_panels(s, main_budget)
    print(f"Generated PNG figures and heatmaps in results/ for {scenes}")


if __name__ == "__main__":
    generate_all()
