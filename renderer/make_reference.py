"""Render high-sample reference images & per-pixel variance stats, and compute noise-spread bounds."""

import argparse
import csv
import importlib
import json
import os
import sys
import time
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from renderer.tracer import render_scene_stats


def load_config(path: str = "config.json") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_noise_spread(sum_img: np.ndarray, sum2_img: np.ndarray, spp: int) -> dict:
    """Compute per-pixel sigma, CV, and oracle RMSE ratio 1/sqrt(1+CV^2)."""
    var_c = np.maximum(0.0, (sum2_img - (sum_img * sum_img) / spp) / max(spp - 1, 1))
    sigma = np.sqrt(var_c.mean(axis=2))
    mean_sig = float(np.mean(sigma))
    std_sig = float(np.std(sigma))
    cv = std_sig / mean_sig if mean_sig > 0.0 else 0.0
    rms_sig = float(np.sqrt(np.mean(sigma * sigma)))
    ratio = mean_sig / rms_sig if rms_sig > 0.0 else 1.0
    ratio_formula = 1.0 / float(np.sqrt(1.0 + cv * cv))
    oracle_gain_pct = (1.0 - ratio) * 100.0
    return {
        "mean_sigma": mean_sig,
        "std_sigma": std_sig,
        "cv": cv,
        "best_case_rmse_ratio": ratio,
        "best_case_rmse_ratio_formula": ratio_formula,
        "oracle_gain_pct": oracle_gain_pct,
        "low_gain_flag": oracle_gain_pct < 5.0,
    }


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Render high-sample references and compute noise spread.")
    parser.add_argument("--scenes", default=",".join(cfg.get("SCENES", ["s1", "s2", "s3", "s4", "s5", "s6", "s7"])))
    parser.add_argument("--spp", type=int, default=int(cfg.get("REFERENCE_SPP", 4096)))
    parser.add_argument("--seed", type=int, default=int(cfg.get("REFERENCE_SEED", 1001)))
    parser.add_argument("--from-saved", action="store_true", help="Recompute noise_spread.csv from saved reference/*_stats.npz")
    args = parser.parse_args()

    test_seeds = set(cfg.get("TEST_SEEDS", [0, 1, 2, 3, 4]))
    if args.seed in test_seeds:
        raise ValueError(f"REFERENCE_SEED={args.seed} must not be one of TEST_SEEDS={sorted(test_seeds)}")

    max_budget = max(cfg.get("BUDGETS", [32, 64, 128]))
    if args.spp < 16 * max_budget:
        raise ValueError(f"Reference spp ({args.spp}) must be >= 16x largest test budget ({16 * max_budget})")

    scene_names = [s.strip() for s in args.scenes.split(",") if s.strip()]
    os.makedirs("reference", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    if not args.from_saved:
        # Warm up both sphere-only and mixed-primitive Numba kernels before timing
        from scenes import s1, s5
        render_scene_stats(s1, spp=1, seed=0)
        render_scene_stats(s5, spp=1, seed=0)

    rows = []
    for name in scene_names:
        stats_path = f"reference/{name}_stats.npz"
        ref_path = f"reference/{name}_ref.npy"

        if args.from_saved and os.path.exists(stats_path):
            data = np.load(stats_path)
            sum_img = data["sum"]
            sum2_img = data["sum2"]
            spp = int(data["spp"])
            seed = int(data["seed"])
            elapsed = float(data["seconds"])
        else:
            mod = importlib.import_module(f"scenes.{name}")
            spp = args.spp
            seed = args.seed
            t0 = time.perf_counter()
            sum_img, sum2_img = render_scene_stats(mod, spp=spp, seed=seed)
            elapsed = time.perf_counter() - t0
            ref_img = (sum_img / spp).astype(np.float32)
            np.save(ref_path, ref_img)
            np.savez(stats_path, sum=sum_img, sum2=sum2_img, spp=spp, seed=seed, seconds=elapsed)

        spread = compute_noise_spread(sum_img, sum2_img, spp)
        row = {
            "scene": name,
            "ref_spp": spp,
            "ref_seed": seed,
            "seconds": round(elapsed, 2),
            "mean_sigma": round(spread["mean_sigma"], 6),
            "std_sigma": round(spread["std_sigma"], 6),
            "cv": round(spread["cv"], 4),
            "best_case_rmse_ratio": round(spread["best_case_rmse_ratio"], 4),
            "oracle_gain_pct": round(spread["oracle_gain_pct"], 2),
            "low_gain_flag": spread["low_gain_flag"],
        }
        rows.append(row)
        flag_str = "  [LOW GAIN <5%]" if row["low_gain_flag"] else ""
        print(
            f"{name}: spp={spp} time={elapsed:.1f}s mean_sig={row['mean_sigma']:.4f} "
            f"std_sig={row['std_sigma']:.4f} CV={row['cv']:.3f} "
            f"ratio={row['best_case_rmse_ratio']:.4f} (max gain {row['oracle_gain_pct']:.1f}%){flag_str}",
            flush=True,
        )

    out_csv = "results/noise_spread.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {out_csv}")


if __name__ == "__main__":
    main()
