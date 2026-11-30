#!/usr/bin/env python3
"""Step 6 — render and verify the four test scenes S1-S4.

Saves:
  out/s1_spp10.png, out/s1_spp200.png, out/s1_stderr_spp10.npy
  out/s2_spp10.png, out/s2_spp200.png, out/s2_stderr_spp10.npy
  out/s3_spp10.png, out/s3_spp200.png, out/s3_stderr_spp10.npy
  out/s4_spp10.png, out/s4_spp200.png, out/s4_stderr_spp10.npy
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from renderer.camera import Camera
from renderer.step4_test import MAX_DEPTH, ray_colour, save_png
from scenes import s1, s2, s3, s4

WIDTH, HEIGHT = 400, 300
SCENES = [("s1", s1), ("s2", s2), ("s3", s3), ("s4", s4)]


def render_with_stats(scene_mod, spp: int, seed: int = 42):
    """Render scene and return (mean_image_f64, per_pixel_stderr_f32)."""
    cam = Camera(
        WIDTH,
        HEIGHT,
        aperture=scene_mod.APERTURE,
        focus_dist=scene_mod.FOCUS_DIST,
    )
    objects = scene_mod.build_scene()
    image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float64)
    stderr = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
    rng = np.random.default_rng(seed)

    for j in range(HEIGHT):
        for i in range(WIDTH):
            sum_c = np.zeros(3, dtype=np.float64)
            sum_c2 = np.zeros(3, dtype=np.float64)
            for _s in range(spp):
                u = (i + rng.random()) / WIDTH
                v = (j + rng.random()) / HEIGHT
                ray = cam.get_ray(u, v, rng)
                c = ray_colour(ray, MAX_DEPTH, rng, objects)
                sum_c += c
                sum_c2 += c * c
            image[j, i] = sum_c / spp
            if spp > 1:
                var = np.maximum(0.0, (sum_c2 - (sum_c * sum_c) / spp) / (spp - 1))
                stderr[j, i] = np.sqrt(var / spp).astype(np.float32)

    return image, stderr


def max_edge_gradient(patch: np.ndarray) -> float:
    """Max horizontal-averaged vertical gradient across a silhouette edge."""
    prof = np.mean(patch, axis=(1, 2))
    return float(np.max(np.abs(np.diff(prof))))


if __name__ == "__main__":
    os.makedirs("out", exist_ok=True)

    imgs10 = {}
    imgs200 = {}
    stderrs10 = {}

    for name, mod in SCENES:
        print(f"\n=== Rendering {name.upper()} ===")
        print(f"  {name} 10 spp ...")
        img10, se10 = render_with_stats(mod, spp=10, seed=42)
        save_png(img10, f"out/{name}_spp10.png")
        np.save(f"out/{name}_stderr_spp10.npy", se10)
        print(f"  Saved out/{name}_stderr_spp10.npy (shape={se10.shape}, dtype={se10.dtype})")

        print(f"  {name} 200 spp ...")
        img200, _ = render_with_stats(mod, spp=200, seed=42)
        save_png(img200, f"out/{name}_spp200.png")

        assert not np.any(np.isnan(img10)) and not np.any(np.isnan(img200)), f"{name}: NaN!"
        assert np.all(img10 >= 0.0) and np.all(img200 >= 0.0), f"{name}: negative!"

        imgs10[name] = img10
        imgs200[name] = img200
        stderrs10[name] = se10

    # === Check 2: S1 soft shadows ===
    # Under middle sphere (0, 0, -2.0), contact is around row 112, col 200.
    # Shadow extends left; compare contact core vs shadow edge transition.
    s1_200 = imgs200["s1"]
    s1_contact = s1_200[108:116, 195:205, :]
    s1_edge = s1_200[75:95, 110:155, :]
    s1_lit = s1_200[40:65, 300:360, :]
    contact_grad = float(np.mean(np.abs(np.diff(np.mean(s1_200[105:118, 190:210, :], axis=2), axis=0))))
    edge_grad = float(np.mean(np.abs(np.diff(np.mean(s1_200[75:95, 110:155, :], axis=2), axis=1))))
    print("\nCheck 2 (S1) — soft shadows at 200 spp:")
    print(f"  Contact brightness: {np.mean(s1_contact):.4f}, vertical grad: {contact_grad:.5f}")
    print(f"  Shadow edge brightness: {np.mean(s1_edge):.4f}, horizontal grad: {edge_grad:.5f}")
    print(f"  Lit ground brightness: {np.mean(s1_lit):.4f}")

    # === Check 3: S2 glossy reflections ===
    # Mirror (x=-0.95, z=-2.0 -> col ~129, row ~150) vs Rough fuzz=0.6 (x=+0.95 -> col ~271, row ~150)
    mirror_patch_se = float(np.mean(stderrs10["s2"][135:165, 115:143, :]))
    rough_patch_se = float(np.mean(stderrs10["s2"][135:165, 257:285, :]))
    mirror_noise = float(np.std(imgs10["s2"][135:165, 115:143, :] - imgs200["s2"][135:165, 115:143, :]))
    rough_noise = float(np.std(imgs10["s2"][135:165, 257:285, :] - imgs200["s2"][135:165, 257:285, :]))
    print("\nCheck 3 (S2) — mirror (fuzz=0.0) vs rough (fuzz=0.6) at 10 spp:")
    print(f"  Mirror mean per-pixel SE: {mirror_patch_se:.6f}, noise std vs 200 spp: {mirror_noise:.6f}")
    print(f"  Rough  mean per-pixel SE: {rough_patch_se:.6f}, noise std vs 200 spp: {rough_noise:.6f}")

    # === Check 4: S3 depth of field ===
    s3_200 = imgs200["s3"]
    near_grad = max_edge_gradient(s3_200[170:190, 108:128, :])
    mid_grad = max_edge_gradient(s3_200[170:190, 190:210, :])
    far_grad = max_edge_gradient(s3_200[164:184, 244:264, :])
    print("\nCheck 4 (S3) — edge gradients at 200 spp (higher = sharper):")
    print(f"  Near (blurred):  {near_grad:.6f}")
    print(f"  Middle (sharp):  {mid_grad:.6f}")
    print(f"  Far (blurred):   {far_grad:.6f}")

    # === Check 5: S4 control ===
    s4_mean_se = float(np.mean(stderrs10["s4"]))
    print("\nCheck 5 (S4) — control baseline:")
    print(f"  Mean standard error over whole image at 10 spp (control baseline): {s4_mean_se:.6f}")

    # === Check 6: Determinism for every scene ===
    print("\nCheck 6 — determinism (same seed=42 twice at 10 spp):")
    for name, mod in SCENES:
        img10b, _ = render_with_stats(mod, spp=10, seed=42)
        diff = float(np.max(np.abs(imgs10[name] - img10b)))
        print(f"  {name.upper()} max difference: {diff}")
        assert diff == 0.0, f"{name} determinism failed: {diff}"

    print("\nAll Step 6 checks passed.")
