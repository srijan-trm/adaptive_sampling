#!/usr/bin/env python3
"""Step 2 — diffuse bounces.  Saves out/test_step2_spp100.png and
out/test_step2_spp10.png.
"""

import os
import sys
import numpy as np

# Allow running from the repo root or from renderer/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from renderer.vec3 import vec3, dot, unit_vector, length_squared
from renderer.ray import Ray
from renderer.hit import Sphere, HitRecord, T_MIN
from renderer.camera import Camera

# ---------------------------------------------------------------------------
# Scene: sphere + ground
# ---------------------------------------------------------------------------
sphere = Sphere(center=vec3(0.0, 0.0, -1.0), radius=0.5)
ground = Sphere(center=vec3(0.0, -100.5, -1.0), radius=100.0)

# Surface colours (linear)
sphere_colour = vec3(0.7, 0.3, 0.3)
ground_colour = vec3(0.5, 0.5, 0.5)

objects = [(sphere, sphere_colour), (ground, ground_colour)]

MAX_DEPTH = 50

# ---------------------------------------------------------------------------
# Random-direction helpers (seeded RNG passed in)
# ---------------------------------------------------------------------------

def random_in_unit_sphere(rng: np.random.Generator) -> np.ndarray:
    """Rejection-sample a point inside the unit sphere."""
    while True:
        p = rng.uniform(-1.0, 1.0, size=3)
        if length_squared(p) < 1.0:
            return p


def random_unit_vector(rng: np.random.Generator) -> np.ndarray:
    """Random direction uniformly distributed on the unit sphere."""
    return unit_vector(random_in_unit_sphere(rng))


# ---------------------------------------------------------------------------
# Hit the world
# ---------------------------------------------------------------------------

def hit_world(ray: Ray, t_min: float, t_max: float):
    """Return (HitRecord, albedo) for the closest hit, or (None, None)."""
    closest_t = t_max
    closest_rec = None
    closest_col = None
    for obj, col in objects:
        rec = obj.hit(ray, t_min, closest_t)
        if rec is not None:
            closest_t = rec.t
            closest_rec = rec
            closest_col = col
    return closest_rec, closest_col


# ---------------------------------------------------------------------------
# Ray colour with diffuse bounces
# ---------------------------------------------------------------------------

def ray_colour(ray: Ray, depth: int, rng: np.random.Generator) -> np.ndarray:
    """Trace a ray, recursing on diffuse bounces up to *depth*."""
    if depth <= 0:
        return vec3(0.0, 0.0, 0.0)

    rec, albedo = hit_world(ray, T_MIN, 1e30)
    if rec is not None:
        # Diffuse bounce: target = hit point + normal + random unit vector
        target = rec.point + rec.normal + random_unit_vector(rng)
        bounced = Ray(rec.point, target - rec.point)
        return albedo * ray_colour(bounced, depth - 1, rng)

    # Sky
    unit_dir = unit_vector(ray.direction)
    t = 0.5 * (unit_dir[1] + 1.0)
    return (1.0 - t) * vec3(1.0, 1.0, 1.0) + t * vec3(0.5, 0.7, 1.0)


# ---------------------------------------------------------------------------
# Render helper
# ---------------------------------------------------------------------------

WIDTH, HEIGHT = 400, 300


def render(spp: int, seed: int = 42) -> np.ndarray:
    """Render the scene with *spp* samples per pixel.  Returns float64 image."""
    cam = Camera(WIDTH, HEIGHT)
    image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float64)
    rng = np.random.default_rng(seed)

    for j in range(HEIGHT):
        for i in range(WIDTH):
            pixel_colour = np.zeros(3, dtype=np.float64)
            for _s in range(spp):
                # Jitter within the pixel
                u = (i + rng.random()) / WIDTH
                v = (j + rng.random()) / HEIGHT
                ray = cam.get_ray(u, v)
                pixel_colour += ray_colour(ray, MAX_DEPTH, rng)
            image[j, i] = pixel_colour / spp

    return image


# ---------------------------------------------------------------------------
# Save helper (gamma only here)
# ---------------------------------------------------------------------------

def save_png(image: np.ndarray, path: str) -> None:
    img_clamped = np.clip(image, 0.0, 1.0)
    img_gamma = np.power(img_clamped, 1.0 / 2.2)
    img_gamma = img_gamma[::-1]  # row 0 is bottom
    img_uint8 = (img_gamma * 255.0 + 0.5).astype(np.uint8)
    from PIL import Image
    Image.fromarray(img_uint8, "RGB").save(path)
    print(f"Saved {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    os.makedirs("out", exist_ok=True)

    # --- Render 100 spp ---
    print("Rendering 100 spp ...")
    img100 = render(spp=100, seed=42)
    save_png(img100, "out/test_step2_spp100.png")

    # --- Render 10 spp ---
    print("Rendering 10 spp ...")
    img10 = render(spp=10, seed=42)
    save_png(img10, "out/test_step2_spp10.png")

    # === Checks ===========================================================

    # Check 1: soft shadow beneath the sphere
    #   Sample a pixel on the ground directly under the sphere centre,
    #   and one on the ground far from the sphere.  The shadow pixel
    #   should be noticeably darker.
    # Ground row is a couple of pixels below the sphere bottom (j ≈ HEIGHT/2 - sphere_pixels/2 - a bit)
    # Sphere centre is at pixel (200, 150).  Sphere subtends ~0.5 radius
    # at distance 1 → ~26.6° → ~133 px half-height.  So ground is around j≈17.
    shadow_px = img100[20, WIDTH // 2]
    lit_px = img100[20, 10]
    print(f"\nCheck 1 — soft shadow:")
    print(f"  Shadow pixel  (under sphere): ({shadow_px[0]:.4f}, {shadow_px[1]:.4f}, {shadow_px[2]:.4f})")
    print(f"  Lit pixel (far from sphere):   ({lit_px[0]:.4f}, {lit_px[1]:.4f}, {lit_px[2]:.4f})")
    shadow_darker = np.mean(shadow_px) < np.mean(lit_px)
    print(f"  Shadow is darker: {shadow_darker}")

    # Check 2: 100 spp is smoother than 10 spp
    #   Compare variance of neighbouring-pixel differences across the image.
    def smoothness(img):
        d = np.abs(img[:, 1:, :] - img[:, :-1, :])
        return float(np.mean(d))
    s100 = smoothness(img100)
    s10 = smoothness(img10)
    print(f"\nCheck 2 — smoothness:")
    print(f"  Mean neighbour diff (100 spp): {s100:.6f}")
    print(f"  Mean neighbour diff (10 spp):  {s10:.6f}")
    print(f"  100 spp smoother: {s100 < s10}")

    # Check 3: no dark dots (pixels with near-zero luminance on surfaces)
    #   The sphere centre should not be black; nothing should be < 0.001
    #   on the sphere surface.
    centre_px = img100[HEIGHT // 2, WIDTH // 2]
    print(f"\nCheck 3 — no dark dots:")
    print(f"  Centre pixel: ({centre_px[0]:.4f}, {centre_px[1]:.4f}, {centre_px[2]:.4f})")
    min_val = float(np.min(img100))
    print(f"  Image min value: {min_val:.6f}")
    assert not np.any(np.isnan(img100)), "Image contains NaN!"
    assert np.all(img100 >= 0.0), "Image contains negative values!"
    print("  No NaN, no negatives ✓")

    # Check 4: deterministic — same seed gives identical image
    print("\nCheck 4 — determinism:")
    print("  Rendering 10 spp again with same seed ...")
    img10b = render(spp=10, seed=42)
    identical = np.array_equal(img10, img10b)
    if not identical:
        max_diff = float(np.max(np.abs(img10 - img10b)))
        print(f"  NOT identical!  Max diff = {max_diff}")
    else:
        print("  Images are bit-identical ✓")

    print("\nAll checks done.")
