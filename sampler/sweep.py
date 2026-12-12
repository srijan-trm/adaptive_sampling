"""Step 4: Sweep sampler hyperparameters on seeds 100-104 (not reporting seeds 0-4) and freeze best in config.json."""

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

from renderer.tracer import WIDTH, HEIGHT
from sampler.samplers import (
    SceneRunner,
    shrunk_variance,
    allocate_samples,
    compute_rmse,
    warmup_jit,
)

SWEEP_SEEDS = [100, 101, 102, 103, 104]
SCENES = ["s1", "s2", "s3", "s4", "s5", "s6", "s7"]
BUDGET = 64
PIXELS = WIDTH * HEIGHT


def build_grid():
    """Small structured grid covering alloc_mode, shrink_mode, k, pilot, floor, smooth_sigma."""
    configs = [
        # Baseline old batch loop
        ("batch", "global", 4.0, 8, 6, False),
        ("batch", "3x3", 2.0, 8, 2, False),
        # Oneshot global
        ("oneshot", "global", 4.0, 8, 2, False),
        ("oneshot", "global", 2.0, 8, 2, False),
        # Oneshot local shrinkage 3x3 & 5x5 across k in {1, 2, 4}
        ("oneshot", "3x3", 1.0, 8, 2, False),
        ("oneshot", "3x3", 2.0, 8, 2, False),
        ("oneshot", "3x3", 4.0, 8, 2, False),
        ("oneshot", "5x5", 1.0, 8, 2, False),
        ("oneshot", "5x5", 2.0, 8, 2, False),
        ("oneshot", "5x5", 4.0, 8, 2, False),
        # Floor in {1, 2, 4}
        ("oneshot", "3x3", 2.0, 8, 1, False),
        ("oneshot", "3x3", 2.0, 8, 4, False),
        ("oneshot", "5x5", 2.0, 8, 1, False),
        ("oneshot", "5x5", 2.0, 8, 4, False),
        # Pilot in {16, 24}
        ("oneshot", "3x3", 2.0, 16, 2, False),
        ("oneshot", "3x3", 2.0, 16, 1, False),
        ("oneshot", "5x5", 2.0, 16, 2, False),
        ("oneshot", "5x5", 4.0, 16, 2, False),
        ("oneshot", "3x3", 2.0, 24, 2, False),
        ("oneshot", "5x5", 2.0, 24, 2, False),
        # Spatial smoothing of sigma_tilde
        ("oneshot", "3x3", 2.0, 8, 2, True),
        ("oneshot", "5x5", 2.0, 8, 2, True),
        ("oneshot", "5x5", 2.0, 16, 2, True),
    ]
    return configs


def main():
    os.makedirs("results", exist_ok=True)
    warmup_jit()

    configs = build_grid()
    # Accumulate per-config per-scene RMSEs across seeds 100..104
    rmses = {cfg: {s: [] for s in SCENES} for cfg in configs}
    t_start = time.perf_counter()

    for name in SCENES:
        mod = importlib.import_module(f"scenes.{name}")
        runner = SceneRunner(mod)
        ref = np.load(f"reference/{name}_ref.npy")

        # Cache pilot buffers per (pilot_spp, seed) — mathematically identical across configs
        pilot_cache = {}
        for p_spp in sorted({c[3] for c in configs}):
            n_pilot_arr = np.full((HEIGHT, WIDTH), p_spp, dtype=np.int32)
            for seed in SWEEP_SEEDS:
                pilot_cache[(p_spp, seed)] = runner.render_counts(n_pilot_arr, seed, balanced=False)

        for cfg_idx, cfg in enumerate(configs):
            alloc_mode, shrink_mode, shrink_k, pilot_spp, floor_spp, smooth_sigma = cfg
            final_budget = (BUDGET - pilot_spp) * PIXELS
            for seed in SWEEP_SEEDS:
                S_p, S2_p = pilot_cache[(pilot_spp, seed)]
                _, sig_tilde, mu_hat, _, _, _ = shrunk_variance(
                    S_p, S2_p, pilot_spp,
                    shrink_k=shrink_k,
                    shrink_mode=shrink_mode,
                    smooth_sigma=smooth_sigma,
                    relative=False,
                )
                n_final = allocate_samples(
                    sig_tilde, mu_hat,
                    final_budget=final_budget,
                    floor_spp=floor_spp,
                    rule="sigma_over_n",
                    alloc_mode=alloc_mode,
                    batch_size=16,
                    batch_frac=0.25,
                    tie_seed=seed,
                )
                assert int(n_final.sum()) + pilot_spp * PIXELS == BUDGET * PIXELS
                S_f, _ = runner.render_counts(n_final, seed + 1_000_003, balanced=True)
                img = (S_f / np.maximum(n_final, 1)[..., None]).astype(np.float32)
                rmses[cfg][name].append(compute_rmse(img, ref))

            mean_s = float(np.mean(rmses[cfg][name]))
            print(
                f"[{name}] ({cfg_idx+1:2d}/{len(configs)}) {alloc_mode:7s} {shrink_mode:6s} "
                f"k={shrink_k:.0f} p={pilot_spp:2d} f={floor_spp} sm={int(smooth_sigma)} -> RMSE={mean_s:.5f}",
                flush=True,
            )

    rows = []
    for cfg in configs:
        alloc_mode, shrink_mode, shrink_k, pilot_spp, floor_spp, smooth_sigma = cfg
        per_scene = {s: float(np.mean(rmses[cfg][s])) for s in SCENES}
        mean_all = float(np.mean(list(per_scene.values())))
        row = {
            "alloc_mode": alloc_mode,
            "shrink_mode": shrink_mode,
            "shrink_k": shrink_k,
            "pilot_spp": pilot_spp,
            "floor_spp": floor_spp,
            "smooth_sigma": smooth_sigma,
            "mean_rmse_s1_s7": mean_all,
        }
        for s in SCENES:
            row[f"{s}_rmse"] = per_scene[s]
        rows.append(row)

    rows.sort(key=lambda r: r["mean_rmse_s1_s7"])
    out_csv = "results/sweep.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    best = rows[0]
    print(f"\nSweep finished in {time.perf_counter() - t_start:.1f}s. Best config:")
    print(best)

    # Freeze winning configuration in config.json
    with open("config.json", "r", encoding="utf-8") as f:
        cfg_json = json.load(f)
    cfg_json["ALLOC_MODE"] = best["alloc_mode"]
    cfg_json["SHRINK_MODE"] = best["shrink_mode"]
    cfg_json["SHRINK_K"] = float(best["shrink_k"])
    cfg_json["PILOT_SPP"] = int(best["pilot_spp"])
    cfg_json["FLOOR_SPP"] = int(best["floor_spp"])
    cfg_json["SMOOTH_SIGMA"] = bool(best["smooth_sigma"])
    with open("config.json", "w", encoding="utf-8") as f:
        json.dump(cfg_json, f, indent=2)
        f.write("\n")
    print(f"Wrote {out_csv} and froze best config into config.json.")


if __name__ == "__main__":
    main()
