#!/usr/bin/env python3
"""Step 7 — Numba multithreading benchmarks and verification checks."""

import os
import sys
import time
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from renderer.tracer import (
    load_num_threads,
    render_scene,
    render_pixel_batch,
    render_pixel_batch_nb,
    pack_scene,
    WIDTH,
    HEIGHT,
)
from scenes import s1


def to_srgb_uint8(image: np.ndarray) -> np.ndarray:
    img_clamped = np.clip(image, 0.0, 1.0)
    img_gamma = np.power(img_clamped, 1.0 / 2.2)
    img_gamma = img_gamma[::-1]
    return (img_gamma * 255.0 + 0.5).astype(np.uint8)


if __name__ == "__main__":
    all_cores = load_num_threads()
    print(f"config.json NUM_THREADS = {all_cores}")

    # Warm up Numba JIT compilation before timing
    print("Warming up Numba JIT ...")
    _ = render_scene(s1, spp=1, seed=42, num_threads=1)
    _ = render_pixel_batch(s1, 200, 150, 1, 42)

    # === Check 1: Timing at 200 spp (S1) ===
    thread_counts = [1, 2, 4]
    if all_cores not in thread_counts:
        thread_counts.append(all_cores)

    timings = {}
    renders_200 = {}
    print("\nCheck 1 — S1 200 spp timing:")
    for nt in thread_counts:
        t0 = time.perf_counter()
        img, _ = render_scene(s1, spp=200, seed=42, num_threads=nt)
        dt = time.perf_counter() - t0
        timings[nt] = dt
        renders_200[nt] = img

    t1 = timings[1]
    print(f"  {'Threads':>8} | {'Time (s)':>10} | {'Speed-up':>10}")
    print(f"  {'-'*8}-+-{'-'*10}-+-{'-'*10}")
    for nt in thread_counts:
        print(f"  {nt:>8} | {timings[nt]:>10.3f} | {t1 / timings[nt]:>9.2f}x")

    # === Check 2: Thread independence (1 thread vs all cores, 200 spp, seed 42) ===
    diff_threads = float(np.max(np.abs(renders_200[1] - renders_200[all_cores])))
    print(f"\nCheck 2 — thread independence (1 vs {all_cores} threads, S1 200 spp):")
    print(f"  Maximum difference: {diff_threads}")
    assert diff_threads == 0.0, f"Expected 0.0, got {diff_threads}"

    # === Check 3: Determinism (same seed twice with all cores) ===
    img_all_b, _ = render_scene(s1, spp=200, seed=42, num_threads=all_cores)
    diff_det = float(np.max(np.abs(renders_200[all_cores] - img_all_b)))
    print(f"\nCheck 3 — determinism ({all_cores} threads, S1 200 spp, seed=42 twice):")
    print(f"  Maximum difference: {diff_det}")
    assert diff_det == 0.0, f"Expected 0.0, got {diff_det}"

    # === Check 4: Regression vs Step 6 saved S1 10 spp output ===
    img10_nb, se10_nb = render_scene(s1, spp=10, seed=42, num_threads=all_cores)
    step6_se10 = np.load("out/s1_stderr_spp10.npy")
    step6_png10 = np.asarray(Image.open("out/s1_spp10.png"), dtype=np.int32)
    nb_png10 = to_srgb_uint8(img10_nb).astype(np.int32)

    se_max_diff = float(np.max(np.abs(se10_nb - step6_se10)))
    se_mean_diff = float(np.mean(np.abs(se10_nb - step6_se10)))
    png_max_diff = int(np.max(np.abs(nb_png10 - step6_png10)))
    print("\nCheck 4 — regression vs Step 6 saved S1 10 spp:")
    print(f"  stderr max diff vs out/s1_stderr_spp10.npy: {se_max_diff:.6f} (mean: {se_mean_diff:.6f})")
    print(f"  PNG uint8 max diff vs out/s1_spp10.png:     {png_max_diff}")
    print("  Note: non-zero because Step 6 used a single sequential np.random.default_rng(42)")
    print("        whereas Step 7 uses independent per-row PRNGs inside Numba prange.")

    # === Check 5: render_pixel_batch interface ===
    # Compare Numba @njit kernel vs pure-Python execution of the same function (.py_func)
    centers, radii, mat_types, albedos, fuzzes = pack_scene(s1.build_scene())
    sum_c1, sum_c2_1 = render_pixel_batch(s1, 200, 150, 1, 42)
    sum_c_py, sum_c2_py = render_pixel_batch_nb.py_func(
        200, 150, 1, 42, WIDTH, HEIGHT,
        float(s1.APERTURE), float(s1.FOCUS_DIST),
        centers, radii, mat_types, albedos, fuzzes
    )
    diff_single = float(max(np.max(np.abs(sum_c1 - sum_c_py)),
                            np.max(np.abs(sum_c2_1 - sum_c2_py))))

    sum_cb1, sum_cb2_1 = render_pixel_batch(s1, 200, 150, 50, 42)
    sum_cb2, sum_cb2_2 = render_pixel_batch(s1, 200, 150, 50, 42)
    diff_batch = float(max(np.max(np.abs(sum_cb1 - sum_cb2)),
                           np.max(np.abs(sum_cb2_1 - sum_cb2_2))))
    print("\nCheck 5 — render_pixel_batch interface:")
    print(f"  Single-pixel (n=1) Numba vs Python max diff: {diff_single}")
    print(f"  Batch (n=50) determinism max diff:           {diff_batch}")
    print(f"  Return dtypes: ({sum_c1.dtype}, {sum_c2_1.dtype}), shapes: ({sum_c1.shape}, {sum_c2_1.shape})")
    assert diff_single == 0.0 and diff_batch == 0.0
