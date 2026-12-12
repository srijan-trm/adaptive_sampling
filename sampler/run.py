"""Benchmark uniform vs adaptive sampling (sigma/n, SE baseline, optional relative) across S1-S7.

Reproduces references/noise-spread, 5-seed equal-ray & equal-time benchmarks,
paired 95% t-CIs (df=4, t=2.776), CSVs, markdown table, and Pillow PNG figures.
"""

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

from renderer.tracer import WIDTH, HEIGHT
from sampler import samplers
from sampler.samplers import (
    SceneRunner,
    uniform,
    adaptive,
    oracle,
    get_rule_metric_pair,
    compute_rmse,
    compute_rel_rmse,
    warmup_jit,
)

T_CRIT_DF4 = 2.776  # 95% two-sided t critical value for df = 5 - 1 = 4
PIXELS = WIDTH * HEIGHT


def load_config(path: str = "config.json") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def paired_stats(a: list[float], b: list[float]) -> tuple[float, float, float]:
    """Return (mean_diff, std_diff_ddof1, ci95_halfwidth) for paired (a - b) over 5 seeds."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    mean_d = float(np.mean(d))
    std_d = float(np.std(d, ddof=1)) if len(d) > 1 else 0.0
    half_ci = T_CRIT_DF4 * std_d / float(np.sqrt(len(d))) if len(d) > 1 else 0.0
    return mean_d, std_d, half_ci


def calibrate_equal_time_uniform(mod, runner: SceneRunner, seed: int,
                                 target_s: float, init_spp: int, init_s: float):
    """Find uniform spp whose wall-clock time matches target_s closely."""
    spp = max(1, int(round(init_spp * (target_s / max(init_s, 1e-6)))))
    best = None
    for _ in range(3):
        t0 = time.perf_counter()
        img, n = uniform(mod, spp, seed, runner=runner)
        dt = time.perf_counter() - t0
        best = (img, n, dt, spp)
        if abs(dt - target_s) / max(target_s, 1e-6) <= 0.04:
            break
        next_spp = max(1, int(round(spp * (target_s / max(dt, 1e-6)))))
        if next_spp == spp:
            break
        spp = next_spp
    return best


def load_reference(name: str):
    """Load reference float32 image and its actual spp from reference/."""
    ref_path = f"reference/{name}_ref.npy"
    stats_path = f"reference/{name}_stats.npz"
    if not os.path.exists(ref_path):
        raise FileNotFoundError(f"Missing {ref_path}. Run renderer/make_reference.py or pass --make-ref.")
    ref = np.load(ref_path)
    ref_spp = int(np.load(stats_path)["spp"]) if os.path.exists(stats_path) else 4096
    return ref, ref_spp


def format_markdown_table(summary_rows: list[dict]) -> str:
    headers = [
        "Scene", "Budget", "RefSPP", "Rule", "Metric",
        "Uniform (mean+-std)", "Adaptive (mean+-std)",
        "Eq-Ray Diff [95% CI]", "Eq-Ray Gain",
        "Uni Eq-Time (mean+-std)", "Uni Eq-Time SPP",
        "Eq-Time Diff [95% CI]", "Eq-Time Gain",
        "Overhead (t_ad/t_uni)",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in summary_rows:
        lines.append(
            "| "
            + " | ".join([
                r["scene"].upper(),
                str(r["budget"]),
                str(r["ref_spp"]),
                r["rule"],
                r["metric"],
                f"{r['uni_mean']:.5f} +- {r['uni_std']:.5f}",
                f"{r['adapt_mean']:.5f} +- {r['adapt_std']:.5f}",
                f"{r['eq_ray_diff_mean']:+.5f} +- {r['eq_ray_ci95']:.5f}",
                f"{r['eq_ray_gain_pct']:+.2f}%",
                f"{r['uni_eqt_mean']:.5f} +- {r['uni_eqt_std']:.5f}",
                f"{r['uni_eqt_spp_mean']:.1f}",
                f"{r['eq_time_diff_mean']:+.5f} +- {r['eq_time_ci95']:.5f}",
                f"{r['eq_time_gain_pct']:+.2f}%",
                f"{r['overhead_ratio']:.3f}x",
            ])
            + " |"
        )
    return "\n".join(lines)


def format_bound_comparison_table(comp_rows: list[dict]) -> str:
    headers = [
        "Scene", "Bound (1/sqrt(1+CV^2))", "Oracle Ratio @64",
        "Measured Eq-Ray Ratio @64", "% Oracle Gain (Eq-Ray)",
        "Measured Eq-Time Ratio @64", "% Oracle Gain (Eq-Time)",
        "Overhead (t_ad/t_uni)", "Pilot/Book/Final (ms)",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in comp_rows:
        lines.append(
            "| "
            + " | ".join([
                r["scene"].upper(),
                f"{r['bound_ratio']:.4f}",
                f"{r['oracle_ratio']:.4f}",
                f"{r['measured_eq_ray_ratio']:.4f}",
                f"{r['pct_oracle_gain_eq_ray']:.1f}%",
                f"{r['measured_eq_time_ratio']:.4f}",
                f"{r['pct_oracle_gain_eq_time']:.1f}%",
                f"{r['overhead_ratio']:.3f}x",
                f"{r['pilot_ms']:.1f} / {r['bookkeeping_ms']:.1f} / {r['final_ms']:.1f}",
            ])
            + " |"
        )
    return "\n".join(lines)


def build_bound_comparison(summary_rows: list[dict], main_budget: int = 64) -> list[dict]:
    spread_map = {}
    if os.path.exists("results/noise_spread.csv"):
        with open("results/noise_spread.csv", "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                spread_map[r["scene"]] = r
    oracle_map = {}
    if os.path.exists("results/oracle.csv"):
        with open("results/oracle.csv", "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                oracle_map[r["scene"]] = r

    comp_rows = []
    for r in summary_rows:
        if int(r["budget"]) != main_budget or r["rule"] != "sigma_over_n":
            continue
        s = r["scene"]
        bound_ratio = float(spread_map[s]["best_case_rmse_ratio"]) if s in spread_map else np.nan
        oracle_ratio = float(oracle_map[s]["oracle_rmse_ratio"]) if s in oracle_map else np.nan
        eq_ray_ratio = r["adapt_mean"] / r["uni_mean"]
        eq_time_ratio = r["adapt_mean"] / r["uni_eqt_mean"]
        ora_gain = 1.0 - oracle_ratio if not np.isnan(oracle_ratio) and oracle_ratio < 1.0 else np.nan
        pct_er = 100.0 * (1.0 - eq_ray_ratio) / ora_gain if not np.isnan(ora_gain) and ora_gain > 0 else np.nan
        pct_et = 100.0 * (1.0 - eq_time_ratio) / ora_gain if not np.isnan(ora_gain) and ora_gain > 0 else np.nan
        comp_rows.append({
            "scene": s,
            "budget": main_budget,
            "bound_ratio": bound_ratio,
            "oracle_ratio": oracle_ratio,
            "measured_eq_ray_ratio": eq_ray_ratio,
            "pct_oracle_gain_eq_ray": pct_er,
            "measured_eq_time_ratio": eq_time_ratio,
            "pct_oracle_gain_eq_time": pct_et,
            "overhead_ratio": r["overhead_ratio"],
            "pilot_ms": r["pilot_s_mean"] * 1000.0,
            "bookkeeping_ms": r["bookkeeping_s_mean"] * 1000.0,
            "final_ms": r["final_s_mean"] * 1000.0,
        })
    return comp_rows


def run_benchmark(cfg: dict, scene_names: list[str], budgets: list[int],
                  rules: list[str], seeds: list[int],
                  alloc_mode: str, shrink_mode: str, smooth_sigma: bool,
                  pilot_spp: int, shrink_k: float, floor_spp: int | None,
                  floor_frac: float, batch_size: int, batch_frac: float,
                  rel_eps: float, pilot_reuse: bool, run_relative: bool):
    os.makedirs("out", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    warmup_jit()

    # Validate rule->metric pairing for RMSE rules
    rmse_rules = [r for r in rules if get_rule_metric_pair(r)[1] == "rmse"]
    rel_rules = [r for r in rules if get_rule_metric_pair(r)[1] == "rel_rmse"]
    if run_relative and "relative" not in rel_rules:
        rel_rules.append("relative")

    summary_rows = []
    per_seed_rows = []
    rel_summary_rows = []

    for name in scene_names:
        mod = importlib.import_module(f"scenes.{name}")
        runner = SceneRunner(mod)
        ref, ref_spp = load_reference(name)

        for b in budgets:
            # 1) Equal-ray Uniform baseline across 5 seeds
            uni_errs, uni_secs, uni_rays, uni_imgs = [], [], [], []
            for idx_s, seed in enumerate(seeds):
                t0 = time.perf_counter()
                u_img, u_n = uniform(mod, b, seed, runner=runner)
                u_dt = time.perf_counter() - t0
                u_err = compute_rmse(u_img, ref)
                uni_errs.append(u_err)
                uni_secs.append(u_dt)
                uni_rays.append(int(u_n.sum()))
                uni_imgs.append(u_img)
                if idx_s == 0:
                    np.save(f"out/{name}_uniform_{b}.npy", u_img)
                    np.save(f"out/{name}_uniform_{b}_samples.npy", u_n)

            # 2) Adaptive rules paired with RMSE (sigma_over_n, se)
            for rule in rmse_rules:
                rule_name, metric_name, metric_fn = get_rule_metric_pair(rule)
                ad_errs, ad_secs, ad_pilots, ad_books, ad_finals, ad_rays = [], [], [], [], [], []
                eqt_errs, eqt_secs, eqt_spps, eqt_rays = [], [], [], []

                for idx_s, seed in enumerate(seeds):
                    t0 = time.perf_counter()
                    a_img, a_n = adaptive(
                        mod, b, seed,
                        rule=rule_name,
                        alloc_mode=alloc_mode,
                        pilot_spp=pilot_spp,
                        shrink_k=shrink_k,
                        shrink_mode=shrink_mode,
                        smooth_sigma=smooth_sigma,
                        floor_spp=floor_spp,
                        floor_frac=floor_frac,
                        batch_size=batch_size,
                        batch_frac=batch_frac,
                        eps=rel_eps,
                        pilot_reuse=pilot_reuse,
                        runner=runner,
                    )
                    a_dt = time.perf_counter() - t0
                    a_pilot_s = float(samplers.last_timing["pilot_s"])
                    a_book = float(samplers.last_timing["bookkeeping_s"])
                    a_final_s = float(samplers.last_timing["final_s"])
                    a_err = metric_fn(a_img, ref)
                    a_tot_rays = int(a_n.sum())
                    assert a_tot_rays <= b * PIXELS, f"Budget exceeded: {a_tot_rays} > {b * PIXELS}"

                    # Equal-time uniform calibration for this seed
                    eq_img, eq_n, eq_dt, eq_spp = calibrate_equal_time_uniform(
                        mod, runner, seed, target_s=a_dt, init_spp=b, init_s=uni_secs[idx_s]
                    )
                    eq_err = metric_fn(eq_img, ref)
                    eq_tot_rays = int(eq_n.sum())

                    ad_errs.append(a_err)
                    ad_secs.append(a_dt)
                    ad_pilots.append(a_pilot_s)
                    ad_books.append(a_book)
                    ad_finals.append(a_final_s)
                    ad_rays.append(a_tot_rays)
                    eqt_errs.append(eq_err)
                    eqt_secs.append(eq_dt)
                    eqt_spps.append(eq_spp)
                    eqt_rays.append(eq_tot_rays)

                    if idx_s == 0:
                        np.save(f"out/{name}_{rule_name}_{b}.npy", a_img)
                        np.save(f"out/{name}_{rule_name}_{b}_samples.npy", a_n)

                    per_seed_rows.append({
                        "scene": name,
                        "budget": b,
                        "ref_spp": ref_spp,
                        "rule": rule_name,
                        "metric": metric_name,
                        "seed": seed,
                        "uni_rmse": uni_errs[idx_s],
                        "uni_s": uni_secs[idx_s],
                        "uni_rays": uni_rays[idx_s],
                        "adapt_rmse": a_err,
                        "adapt_s": a_dt,
                        "pilot_s": a_pilot_s,
                        "bookkeeping_s": a_book,
                        "final_s": a_final_s,
                        "adapt_rays": a_tot_rays,
                        "uni_eqt_rmse": eq_err,
                        "uni_eqt_s": eq_dt,
                        "uni_eqt_spp": eq_spp,
                        "uni_eqt_rays": eq_tot_rays,
                        "eq_ray_diff": a_err - uni_errs[idx_s],
                        "eq_time_diff": a_err - eq_err,
                    })

                uni_mean = float(np.mean(uni_errs))
                uni_std = float(np.std(uni_errs, ddof=1)) if len(seeds) > 1 else 0.0
                ad_mean = float(np.mean(ad_errs))
                ad_std = float(np.std(ad_errs, ddof=1)) if len(seeds) > 1 else 0.0
                eqt_mean = float(np.mean(eqt_errs))
                eqt_std = float(np.std(eqt_errs, ddof=1)) if len(seeds) > 1 else 0.0

                er_dmean, er_dstd, er_ci = paired_stats(ad_errs, uni_errs)
                et_dmean, et_dstd, et_ci = paired_stats(ad_errs, eqt_errs)

                uni_t_mean = float(np.mean(uni_secs))
                ad_t_mean = float(np.mean(ad_secs))
                eqt_t_mean = float(np.mean(eqt_secs))
                overhead = ad_t_mean / max(uni_t_mean, 1e-9)

                row = {
                    "scene": name,
                    "budget": b,
                    "ref_spp": ref_spp,
                    "rule": rule_name,
                    "metric": metric_name,
                    "alloc_mode": alloc_mode,
                    "shrink_mode": shrink_mode,
                    "smooth_sigma": smooth_sigma,
                    "pilot_spp": pilot_spp,
                    "shrink_k": shrink_k,
                    "floor_spp": floor_spp if floor_spp is not None else "",
                    "floor_frac": floor_frac,
                    "pilot_reuse": pilot_reuse,
                    "uni_mean": uni_mean,
                    "uni_std": uni_std,
                    "uni_s_mean": uni_t_mean,
                    "uni_rays": int(np.mean(uni_rays)),
                    "adapt_mean": ad_mean,
                    "adapt_std": ad_std,
                    "adapt_s_mean": ad_t_mean,
                    "pilot_s_mean": float(np.mean(ad_pilots)),
                    "bookkeeping_s_mean": float(np.mean(ad_books)),
                    "final_s_mean": float(np.mean(ad_finals)),
                    "adapt_rays": int(np.mean(ad_rays)),
                    "eq_ray_diff_mean": er_dmean,
                    "eq_ray_diff_std": er_dstd,
                    "eq_ray_ci95": er_ci,
                    "eq_ray_gain_pct": 100.0 * (1.0 - ad_mean / uni_mean),
                    "uni_eqt_mean": eqt_mean,
                    "uni_eqt_std": eqt_std,
                    "uni_eqt_s_mean": eqt_t_mean,
                    "uni_eqt_spp_mean": float(np.mean(eqt_spps)),
                    "uni_eqt_rays_mean": float(np.mean(eqt_rays)),
                    "eq_time_diff_mean": et_dmean,
                    "eq_time_diff_std": et_dstd,
                    "eq_time_ci95": et_ci,
                    "eq_time_gain_pct": 100.0 * (1.0 - ad_mean / eqt_mean),
                    "overhead_ratio": overhead,
                }
                summary_rows.append(row)
                print(
                    f"{name} b={b:3d} {rule_name:12s} | "
                    f"Uni {uni_mean:.5f} vs Ad {ad_mean:.5f} ({row['eq_ray_gain_pct']:+.2f}%) | "
                    f"EqT-Uni({row['uni_eqt_spp_mean']:.0f}spp) {eqt_mean:.5f} ({row['eq_time_gain_pct']:+.2f}%) | "
                    f"ovh={overhead:.2f}x",
                    flush=True,
                )

            # 3) Optional relative-error rule (evaluated ONLY against rel_rmse, never RMSE)
            for rule in rel_rules:
                rule_name, metric_name, metric_fn = get_rule_metric_pair(rule)
                assert metric_name == "rel_rmse"
                u_rel_errs, a_rel_errs, ad_secs = [], [], []
                for idx_s, seed in enumerate(seeds):
                    u_img = uni_imgs[idx_s]
                    t0 = time.perf_counter()
                    a_img, a_n = adaptive(
                        mod, b, seed,
                        rule=rule_name,
                        alloc_mode=alloc_mode,
                        pilot_spp=pilot_spp,
                        shrink_k=shrink_k,
                        shrink_mode=shrink_mode,
                        smooth_sigma=smooth_sigma,
                        floor_spp=floor_spp,
                        floor_frac=floor_frac,
                        batch_size=batch_size,
                        batch_frac=batch_frac,
                        eps=rel_eps,
                        pilot_reuse=pilot_reuse,
                        runner=runner,
                    )
                    ad_secs.append(time.perf_counter() - t0)
                    u_rel_errs.append(metric_fn(u_img, ref, eps=rel_eps))
                    a_rel_errs.append(metric_fn(a_img, ref, eps=rel_eps))
                    if idx_s == 0:
                        np.save(f"out/{name}_{rule_name}_{b}.npy", a_img)
                        np.save(f"out/{name}_{rule_name}_{b}_samples.npy", a_n)

                dmean, dstd, ci = paired_stats(a_rel_errs, u_rel_errs)
                u_m = float(np.mean(u_rel_errs))
                a_m = float(np.mean(a_rel_errs))
                gain_p = 100.0 * (1.0 - a_m / u_m)
                print(f"{name} b={b:3d} {rule_name:12s} | rel_rmse Uni {u_m:.5f} vs Ad {a_m:.5f} ({gain_p:+.2f}%)", flush=True)
                rel_summary_rows.append({
                    "scene": name,
                    "budget": b,
                    "ref_spp": ref_spp,
                    "rule": rule_name,
                    "metric": metric_name,
                    "uni_rel_rmse_mean": u_m,
                    "uni_rel_rmse_std": float(np.std(u_rel_errs, ddof=1)) if len(seeds) > 1 else 0.0,
                    "adapt_rel_rmse_mean": a_m,
                    "adapt_rel_rmse_std": float(np.std(a_rel_errs, ddof=1)) if len(seeds) > 1 else 0.0,
                    "diff_mean": dmean,
                    "diff_std": dstd,
                    "ci95": ci,
                    "gain_pct": gain_p,
                    "adapt_s_mean": float(np.mean(ad_secs)),
                })

    if summary_rows:
        with open("results/results.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)
        with open("results/results_per_seed.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(per_seed_rows[0].keys()))
            w.writeheader()
            w.writerows(per_seed_rows)

        md = format_markdown_table(summary_rows)
        comp_rows = build_bound_comparison(summary_rows, main_budget=int(cfg.get("MAIN_BUDGET", 64)))
        if comp_rows:
            with open("results/summary_bound_vs_measured.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(comp_rows[0].keys()))
                w.writeheader()
                w.writerows(comp_rows)
            comp_md = format_bound_comparison_table(comp_rows)
            md = md + "\n\n## Bound vs Oracle vs Measured @ 64 spp\n\n" + comp_md

        with open("results/results_table.md", "w", encoding="utf-8") as f:
            f.write(md + "\n")
        print("\n" + md)

    if rel_summary_rows:
        with open("results/results_relative.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rel_summary_rows[0].keys()))
            w.writeheader()
            w.writerows(rel_summary_rows)
        print("Wrote results/results_relative.csv")

    print("Wrote results/results.csv, results/results_per_seed.csv, results/results_table.md")


def run_oracle(scene_names: list[str], budget: int, seeds: list[int],
               floor_frac: float, batch_size: int, batch_frac: float,
               alloc_mode: str = "batch", floor_spp: int | None = None):
    """Run oracle (reference-sigma allocation, no pilot cost) at equal-ray and compare to bound."""
    os.makedirs("results", exist_ok=True)
    warmup_jit()

    spread_map = {}
    if os.path.exists("results/noise_spread.csv"):
        with open("results/noise_spread.csv", "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                spread_map[r["scene"]] = r

    rows = []
    for name in scene_names:
        mod = importlib.import_module(f"scenes.{name}")
        runner = SceneRunner(mod)
        ref, ref_spp = load_reference(name)

        uni_errs, ora_errs = [], []
        n_min, n_max = 0, 0
        for seed in seeds:
            u_img, u_n = uniform(mod, budget, seed, runner=runner)
            o_img, o_n = oracle(
                mod, name, budget, seed,
                rule="sigma_over_n",
                floor_frac=floor_frac,
                floor_spp=floor_spp,
                batch_size=batch_size,
                batch_frac=batch_frac,
                alloc_mode=alloc_mode,
                runner=runner,
            )
            assert int(o_n.sum()) == budget * PIXELS
            n_min, n_max = int(o_n.min()), int(o_n.max())
            uni_errs.append(compute_rmse(u_img, ref))
            ora_errs.append(compute_rmse(o_img, ref))

        u_m = float(np.mean(uni_errs))
        u_s = float(np.std(uni_errs, ddof=1)) if len(seeds) > 1 else 0.0
        o_m = float(np.mean(ora_errs))
        o_s = float(np.std(ora_errs, ddof=1)) if len(seeds) > 1 else 0.0
        d_m, d_s, ci = paired_stats(ora_errs, uni_errs)
        ora_ratio = o_m / u_m
        bound_ratio = float(spread_map[name]["best_case_rmse_ratio"]) if name in spread_map else np.nan
        bound_gain = float(spread_map[name]["oracle_gain_pct"]) if name in spread_map else np.nan
        ora_gain = 100.0 * (1.0 - ora_ratio)
        row = {
            "scene": name,
            "budget": budget,
            "ref_spp": ref_spp,
            "alloc_mode": alloc_mode,
            "uni_rmse_mean": u_m,
            "uni_rmse_std": u_s,
            "oracle_rmse_mean": o_m,
            "oracle_rmse_std": o_s,
            "diff_mean": d_m,
            "ci95": ci,
            "oracle_rmse_ratio": ora_ratio,
            "oracle_gain_pct": ora_gain,
            "best_case_rmse_ratio": bound_ratio,
            "bound_gain_pct": bound_gain,
            "n_min": n_min,
            "n_max": n_max,
        }
        rows.append(row)
        print(
            f"{name} oracle@{budget}: Uni={u_m:.5f} Ora={o_m:.5f} | "
            f"ratio={ora_ratio:.4f} (gain {ora_gain:+.2f}%) vs bound={bound_ratio:.4f} (max {bound_gain:.2f}%) | "
            f"n=[{n_min}, {n_max}]",
            flush=True,
        )

    out_csv = "results/oracle.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {out_csv}")
    return rows


def main():
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Run adaptive sampling benchmark pipeline.")
    parser.add_argument("--all", action="store_true", help="Run missing references, benchmark, and plots.")
    parser.add_argument("--oracle", action="store_true", help="Run Step 1 oracle benchmark at MAIN_BUDGET and write results/oracle.csv.")
    parser.add_argument("--make-ref", action="store_true", help="Force re-rendering reference/noise_spread.")
    parser.add_argument("--scenes", default=",".join(cfg.get("SCENES", ["s1", "s2", "s3", "s4", "s5", "s6", "s7"])))
    parser.add_argument("--budgets", default=",".join(str(x) for x in cfg.get("BUDGETS", [32, 64, 128])))
    parser.add_argument("--rules", default="sigma_over_n,se")
    parser.add_argument("--run-relative", action="store_true", help="Also run relative-error rule against rel_rmse.")
    parser.add_argument("--seeds", default=",".join(str(x) for x in cfg.get("TEST_SEEDS", [0, 1, 2, 3, 4])))
    parser.add_argument("--alloc-mode", default=cfg.get("ALLOC_MODE", "oneshot"), choices=["oneshot", "batch"])
    parser.add_argument("--shrink-mode", default=cfg.get("SHRINK_MODE", "5x5"), choices=["global", "3x3", "5x5"])
    parser.add_argument("--smooth-sigma", action=argparse.BooleanOptionalAction, default=bool(cfg.get("SMOOTH_SIGMA", True)))
    parser.add_argument("--pilot-spp", type=int, default=int(cfg.get("PILOT_SPP", 8)))
    parser.add_argument("--shrink-k", type=float, default=float(cfg.get("SHRINK_K", 2.0)))
    parser.add_argument("--floor-spp", type=int, default=cfg.get("FLOOR_SPP", 2))
    parser.add_argument("--floor-frac", type=float, default=float(cfg.get("FLOOR_FRAC", 0.10)))
    parser.add_argument("--batch-size", type=int, default=int(cfg.get("BATCH_SIZE", 16)))
    parser.add_argument("--batch-frac", type=float, default=float(cfg.get("BATCH_FRAC", 0.25)))
    parser.add_argument("--rel-eps", type=float, default=float(cfg.get("REL_EPS", 0.02)))
    parser.add_argument("--pilot-reuse", action="store_true", default=bool(cfg.get("PILOT_REUSE", False)))
    parser.add_argument("--skip-figures", action="store_true", help="Skip generating PNG plots/heatmaps.")
    args = parser.parse_args()

    scene_names = [s.strip() for s in args.scenes.split(",") if s.strip()]
    budgets = [int(x) for x in args.budgets.split(",") if x.strip()]
    rules = [r.strip() for r in args.rules.split(",") if r.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    if args.oracle:
        run_oracle(
            scene_names=scene_names,
            budget=int(cfg.get("MAIN_BUDGET", 64)),
            seeds=seeds,
            floor_frac=args.floor_frac,
            batch_size=args.batch_size,
            batch_frac=args.batch_frac,
        )
        return

    # Build/check references if --make-ref or (--all and any missing)
    missing_refs = [s for s in scene_names if not os.path.exists(f"reference/{s}_ref.npy")]
    if args.make_ref or (args.all and missing_refs):
        from renderer import make_reference
        sys.argv = [
            "make_reference.py",
            "--scenes", ",".join(scene_names),
            "--spp", str(cfg.get("REFERENCE_SPP", 4096)),
            "--seed", str(cfg.get("REFERENCE_SEED", 1001)),
        ]
        make_reference.main()
    elif os.path.exists(f"reference/{scene_names[0]}_stats.npz") and not os.path.exists("results/noise_spread.csv"):
        from renderer import make_reference
        sys.argv = ["make_reference.py", "--scenes", ",".join(scene_names), "--from-saved"]
        make_reference.main()

    run_benchmark(
        cfg=cfg,
        scene_names=scene_names,
        budgets=budgets,
        rules=rules,
        seeds=seeds,
        alloc_mode=args.alloc_mode,
        shrink_mode=args.shrink_mode,
        smooth_sigma=args.smooth_sigma,
        pilot_spp=args.pilot_spp,
        shrink_k=args.shrink_k,
        floor_spp=args.floor_spp,
        floor_frac=args.floor_frac,
        batch_size=args.batch_size,
        batch_frac=args.batch_frac,
        rel_eps=args.rel_eps,
        pilot_reuse=args.pilot_reuse,
        run_relative=args.run_relative,
    )

    if not args.skip_figures:
        from sampler import figures
        figures.generate_all(scenes=scene_names, budgets=budgets, main_budget=int(cfg.get("MAIN_BUDGET", 64)))


if __name__ == "__main__":
    main()
