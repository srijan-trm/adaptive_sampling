#!/usr/bin/env python3
"""Step 5 — depth of field.

Saves:
  out/test_step5_spp10.png
  out/test_step5_spp200.png
  out/test_step5_noblur_spp200.png
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from renderer.vec3 import vec3, dot, unit_vector, length_squared
from renderer.ray import Ray
from renderer.hit import Sphere, HitRecord, T_MIN
from renderer.camera import Camera
from renderer.step4_test import (
    MAX_DEPTH,
    LIGHT_RADIUS,
    LIGHT_BRIGHTNESS,
    LIGHT_COLOUR,
    LIGHT_CENTER,
    Diffuse,
    Metal,
    Emissive,
    ray_colour,
    save_png,
    make_scene as make_step4_scene,
    render as render_step4,
)

# ---------------------------------------------------------------------------
# Camera depth-of-field settings (change in one place)
# ---------------------------------------------------------------------------

APERTURE = 0.35
FOCUS_DIST = 2.4


# ---------------------------------------------------------------------------
# Scene: three spheres (near, middle, far) + ground + Step 4 area light
# ---------------------------------------------------------------------------

def make_scene(light_radius: float = LIGHT_RADIUS):
    ground_mat = Diffuse(vec3(0.5, 0.5, 0.5))
    near_mat = Diffuse(vec3(0.7, 0.3, 0.3))
    middle_mat = Diffuse(vec3(0.3, 0.6, 0.4))
    far_mat = Metal(vec3(0.8, 0.7, 0.5), fuzz=0.05)
    light_mat = Emissive(LIGHT_COLOUR, LIGHT_BRIGHTNESS)

    return [
        (Sphere(center=vec3(0.0, -100.5, -1.0), radius=100.0), ground_mat),
        (Sphere(center=vec3(-0.7, -0.1, -1.3), radius=0.4), near_mat),
        (Sphere(center=vec3(0.0, 0.0, -2.5), radius=0.5), middle_mat),
        (Sphere(center=vec3(1.5, 0.1, -4.2), radius=0.6), far_mat),
        (Sphere(center=LIGHT_CENTER, radius=light_radius), light_mat),
    ]


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------

WIDTH, HEIGHT = 400, 300


def render(spp: int, seed: int = 42,
           aperture: float = APERTURE,
           focus_dist: float = FOCUS_DIST,
           scene_fn=make_scene) -> np.ndarray:
    cam = Camera(WIDTH, HEIGHT, aperture=aperture, focus_dist=focus_dist)
    objects = scene_fn()
    image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float64)
    rng = np.random.default_rng(seed)

    for j in range(HEIGHT):
        for i in range(WIDTH):
            pixel_colour = np.zeros(3, dtype=np.float64)
            for _s in range(spp):
                u = (i + rng.random()) / WIDTH
                v = (j + rng.random()) / HEIGHT
                ray = cam.get_ray(u, v, rng)
                pixel_colour += ray_colour(ray, MAX_DEPTH, rng, objects)
            image[j, i] = pixel_colour / spp

    return image


# ---------------------------------------------------------------------------
# Check helpers
# ---------------------------------------------------------------------------

def edge_sharpness(patch: np.ndarray) -> float:
    """Mean vertical gradient magnitude across a horizontal silhouette edge."""
    return float(np.mean(np.abs(patch[1:, :, :] - patch[:-1, :, :])))


def patch_noise_se(patch_low: np.ndarray, patch_ref: np.ndarray) -> float:
    """Standard error of Monte Carlo noise (low spp vs high spp reference)."""
    diff = patch_low - patch_ref
    return float(np.std(diff) / np.sqrt(diff.size))


if __name__ == "__main__":
    os.makedirs("out", exist_ok=True)

    print("Rendering 10 spp (DoF) ...")
    img10 = render(spp=10, seed=42)
    save_png(img10, "out/test_step5_spp10.png")

    print("Rendering 200 spp (DoF) ...")
    img200 = render(spp=200, seed=42)
    save_png(img200, "out/test_step5_spp200.png")

    print("Rendering 200 spp (no blur, APERTURE=0) ...")
    img_noblur200 = render(spp=200, seed=42, aperture=0.0)
    save_png(img_noblur200, "out/test_step5_noblur_spp200.png")

    # === Checks ===========================================================

    # Silhouette edge patches (row 0 = bottom, row HEIGHT-1 = top):
    # Near sphere top edge:   col ~119, row ~184
    # Middle sphere top edge: col ~200, row ~180
    # Far sphere top edge:    col ~254, row ~175
    near_edge_slice = (slice(170, 198), slice(105, 133))
    mid_edge_slice = (slice(168, 192), slice(188, 212))
    far_edge_slice = (slice(163, 187), slice(242, 266))

    # Check 1: Sharpness at 200 spp (middle sharp vs near/far blurred)
    sharp_mid = edge_sharpness(img200[mid_edge_slice])
    sharp_near = edge_sharpness(img200[near_edge_slice])
    sharp_far = edge_sharpness(img200[far_edge_slice])
    noblur_mid = edge_sharpness(img_noblur200[mid_edge_slice])
    noblur_near = edge_sharpness(img_noblur200[near_edge_slice])
    noblur_far = edge_sharpness(img_noblur200[far_edge_slice])

    print("\nCheck 1 — edge sharpness at 200 spp (higher = sharper edge):")
    print(f"  DoF    — Near: {sharp_near:.6f}, Middle: {sharp_mid:.6f}, Far: {sharp_far:.6f}")
    print(f"  NoBlur — Near: {noblur_near:.6f}, Middle: {noblur_mid:.6f}, Far: {noblur_far:.6f}")

    # Check 2: Graininess (standard error) at 10 spp on sharp vs blurred patches
    se_mid = patch_noise_se(img10[mid_edge_slice], img200[mid_edge_slice])
    se_near = patch_noise_se(img10[near_edge_slice], img200[near_edge_slice])
    se_far = patch_noise_se(img10[far_edge_slice], img200[far_edge_slice])
    print("\nCheck 2 — 10 spp noise standard error (against 200 spp):")
    print(f"  Middle (sharp) SE: {se_mid:.6f}")
    print(f"  Near (blurred) SE: {se_near:.6f}")
    print(f"  Far (blurred)  SE: {se_far:.6f}")

    # Check 3: APERTURE = 0 matches Step 4 camera behaviour (same scene, same seed)
    print("\nCheck 3 — APERTURE = 0 vs Step 4 render (same seed=42, 10 spp):")
    img_step4 = render_step4(spp=10, seed=42)
    img_step5_as_step4 = render(spp=10, seed=42, aperture=0.0,
                                scene_fn=make_step4_scene)
    step4_diff = float(np.max(np.abs(img_step4 - img_step5_as_step4)))
    print(f"  Maximum difference vs Step 4: {step4_diff}")
    assert step4_diff == 0.0, f"Expected 0.0, got {step4_diff}"

    # Check 4: Determinism (same seed twice gives identical arrays)
    print("\nCheck 4 — determinism (same seed twice at 10 spp):")
    img10b = render(spp=10, seed=42)
    det_diff = float(np.max(np.abs(img10 - img10b)))
    print(f"  Maximum difference: {det_diff}")
    assert det_diff == 0.0, f"Expected 0.0, got {det_diff}"

    assert not np.any(np.isnan(img200)), "Image contains NaN!"
    assert np.all(img200 >= 0.0), "Image contains negative values!"
    print("\nAll checks passed.")
