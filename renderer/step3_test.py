#!/usr/bin/env python3
"""Step 3 — metal and glossy materials.  Saves out/test_step3_spp10.png and
out/test_step3_spp200.png.
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from renderer.vec3 import vec3, dot, unit_vector, length_squared
from renderer.ray import Ray
from renderer.hit import Sphere, HitRecord, T_MIN
from renderer.camera import Camera

MAX_DEPTH = 50

# ---------------------------------------------------------------------------
# Random-direction helpers
# ---------------------------------------------------------------------------

def random_in_unit_sphere(rng: np.random.Generator) -> np.ndarray:
    while True:
        p = rng.uniform(-1.0, 1.0, size=3)
        if length_squared(p) < 1.0:
            return p


def random_unit_vector(rng: np.random.Generator) -> np.ndarray:
    return unit_vector(random_in_unit_sphere(rng))


def reflect(v: np.ndarray, n: np.ndarray) -> np.ndarray:
    return v - 2.0 * dot(v, n) * n


# ---------------------------------------------------------------------------
# Materials
# ---------------------------------------------------------------------------

class Diffuse:
    """Lambertian diffuse material."""
    __slots__ = ("albedo",)

    def __init__(self, albedo: np.ndarray):
        self.albedo = albedo

    def scatter(self, ray_in: Ray, rec: HitRecord,
                rng: np.random.Generator):
        """Return (scattered_ray, attenuation) or None if absorbed."""
        scatter_dir = rec.normal + random_unit_vector(rng)
        # Catch degenerate scatter direction (near zero)
        if length_squared(scatter_dir) < 1e-8:
            scatter_dir = rec.normal
        scattered = Ray(rec.point, scatter_dir)
        return scattered, self.albedo


class Metal:
    """Metal material with optional fuzz (0 = perfect mirror)."""
    __slots__ = ("albedo", "fuzz")

    def __init__(self, albedo: np.ndarray, fuzz: float = 0.0):
        self.albedo = albedo
        self.fuzz = min(fuzz, 1.0)

    def scatter(self, ray_in: Ray, rec: HitRecord,
                rng: np.random.Generator):
        """Return (scattered_ray, attenuation) or None if absorbed."""
        reflected = reflect(unit_vector(ray_in.direction), rec.normal)
        if self.fuzz > 0.0:
            reflected = reflected + self.fuzz * random_in_unit_sphere(rng)
        scattered = Ray(rec.point, reflected)
        # Absorb if reflected ray goes into the surface
        if dot(scattered.direction, rec.normal) <= 0.0:
            return None
        return scattered, self.albedo


# ---------------------------------------------------------------------------
# Scene
# ---------------------------------------------------------------------------

ground_mat = Diffuse(vec3(0.5, 0.5, 0.5))
centre_mat = Diffuse(vec3(0.7, 0.3, 0.3))
left_mat   = Metal(vec3(0.8, 0.8, 0.8), fuzz=0.0)
right_mat  = Metal(vec3(0.8, 0.6, 0.2), fuzz=0.4)

objects = [
    (Sphere(center=vec3( 0.0, -100.5, -1.0), radius=100.0), ground_mat),
    (Sphere(center=vec3( 0.0,    0.0, -1.0), radius=0.5),   centre_mat),
    (Sphere(center=vec3(-1.1,    0.0, -1.0), radius=0.5),   left_mat),
    (Sphere(center=vec3( 1.1,    0.0, -1.0), radius=0.5),   right_mat),
]


# ---------------------------------------------------------------------------
# Hit the world
# ---------------------------------------------------------------------------

def hit_world(ray: Ray, t_min: float, t_max: float):
    closest_t = t_max
    closest_rec = None
    closest_mat = None
    for obj, mat in objects:
        rec = obj.hit(ray, t_min, closest_t)
        if rec is not None:
            closest_t = rec.t
            closest_rec = rec
            closest_mat = mat
    return closest_rec, closest_mat


# ---------------------------------------------------------------------------
# Ray colour
# ---------------------------------------------------------------------------

def ray_colour(ray: Ray, depth: int, rng: np.random.Generator) -> np.ndarray:
    if depth <= 0:
        return vec3(0.0, 0.0, 0.0)

    rec, mat = hit_world(ray, T_MIN, 1e30)
    if rec is not None:
        result = mat.scatter(ray, rec, rng)
        if result is None:
            return vec3(0.0, 0.0, 0.0)
        scattered, attenuation = result
        return attenuation * ray_colour(scattered, depth - 1, rng)

    # Sky
    unit_dir = unit_vector(ray.direction)
    t = 0.5 * (unit_dir[1] + 1.0)
    return (1.0 - t) * vec3(1.0, 1.0, 1.0) + t * vec3(0.5, 0.7, 1.0)


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------

WIDTH, HEIGHT = 400, 300


def render(spp: int, seed: int = 42) -> np.ndarray:
    cam = Camera(WIDTH, HEIGHT)
    image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float64)
    rng = np.random.default_rng(seed)

    for j in range(HEIGHT):
        for i in range(WIDTH):
            pixel_colour = np.zeros(3, dtype=np.float64)
            for _s in range(spp):
                u = (i + rng.random()) / WIDTH
                v = (j + rng.random()) / HEIGHT
                ray = cam.get_ray(u, v)
                pixel_colour += ray_colour(ray, MAX_DEPTH, rng)
            image[j, i] = pixel_colour / spp

    return image


# ---------------------------------------------------------------------------
# Save helper
# ---------------------------------------------------------------------------

def save_png(image: np.ndarray, path: str) -> None:
    img_clamped = np.clip(image, 0.0, 1.0)
    img_gamma = np.power(img_clamped, 1.0 / 2.2)
    img_gamma = img_gamma[::-1]
    img_uint8 = (img_gamma * 255.0 + 0.5).astype(np.uint8)
    from PIL import Image
    Image.fromarray(img_uint8, "RGB").save(path)
    print(f"Saved {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    os.makedirs("out", exist_ok=True)

    # --- Render 200 spp ---
    print("Rendering 200 spp ...")
    img200 = render(spp=200, seed=42)
    save_png(img200, "out/test_step3_spp200.png")

    # --- Render 10 spp ---
    print("Rendering 10 spp ...")
    img10 = render(spp=10, seed=42)
    save_png(img10, "out/test_step3_spp10.png")

    # === Checks ===========================================================

    # Check 1: fuzz 0.0 sphere is a clear mirror.
    #   The left sphere (at x=-1.1) should reflect the sky and other objects.
    #   Sample a pixel on the left sphere — it should be bright (sky reflection).
    #   Left sphere centre in image coords: u ≈ (200 + (-1.1)*focal/viewport_w*400)/400
    #   With viewport_w≈2.667 and focal=1: pixel_x ≈ 200 + (-1.1/2.667*2)*200 ≈ 200-165=35?
    #   Actually let's just sample around x≈35, y≈150 (middle height).
    # The mirror sphere should have bright pixels (sky + sphere reflections).
    mirror_px = img200[HEIGHT // 2, 35]
    diffuse_px = img200[HEIGHT // 2, WIDTH // 2]
    print(f"\nCheck 1 — mirror sphere (fuzz 0.0):")
    print(f"  Mirror sphere pixel:  ({mirror_px[0]:.4f}, {mirror_px[1]:.4f}, {mirror_px[2]:.4f})")
    print(f"  Diffuse sphere pixel: ({diffuse_px[0]:.4f}, {diffuse_px[1]:.4f}, {diffuse_px[2]:.4f})")
    # Mirror sphere should reflect sky/ground, so it should have different
    # colour character than the red diffuse sphere.
    mirror_is_not_red = mirror_px[0] < 0.6 or mirror_px[2] > mirror_px[0] * 0.5
    print(f"  Mirror reflects (not just red): {mirror_is_not_red}")

    # Check 2: fuzz 0.4 sphere has blurry reflection.
    #   Right sphere centre around x≈365
    fuzzy_px = img200[HEIGHT // 2, 365]
    print(f"\nCheck 2 — fuzzy sphere (fuzz 0.4):")
    print(f"  Fuzzy sphere pixel: ({fuzzy_px[0]:.4f}, {fuzzy_px[1]:.4f}, {fuzzy_px[2]:.4f})")
    # Fuzzy sphere should still have metallic colour (gold-ish)
    has_metallic_tint = fuzzy_px[0] > fuzzy_px[2]
    print(f"  Has metallic (gold) tint: {has_metallic_tint}")

    # Check 3: At 10 spp, fuzz 0.4 sphere is grainier.
    def local_variance(img, x_start, x_end, y_centre, half_h=20):
        """Mean neighbour diff in a horizontal strip."""
        strip = img[y_centre-half_h:y_centre+half_h, x_start:x_end, :]
        d = np.abs(strip[:, 1:, :] - strip[:, :-1, :])
        return float(np.mean(d))

    # Mirror sphere region (fuzz 0)
    mirror_var_10 = local_variance(img10, 15, 55, HEIGHT // 2)
    # Fuzzy sphere region (fuzz 0.4)
    fuzzy_var_10 = local_variance(img10, 345, 385, HEIGHT // 2)
    # Fuzzy sphere at 200 spp
    fuzzy_var_200 = local_variance(img200, 345, 385, HEIGHT // 2)
    print(f"\nCheck 3 — graininess:")
    print(f"  Mirror sphere variance (10 spp):  {mirror_var_10:.6f}")
    print(f"  Fuzzy sphere variance (10 spp):   {fuzzy_var_10:.6f}")
    print(f"  Fuzzy sphere variance (200 spp):  {fuzzy_var_200:.6f}")
    print(f"  Fuzzy noisier than mirror at 10 spp: {fuzzy_var_10 > mirror_var_10}")
    print(f"  Fuzzy much smoother at 200 vs 10:    {fuzzy_var_200 < fuzzy_var_10}")

    # Check 4: diffuse sphere and shadow still look correct.
    centre_px = img200[HEIGHT // 2, WIDTH // 2]
    # Shadow area beneath the diffuse sphere
    shadow_px = img200[20, WIDTH // 2]
    lit_px = img200[20, 10]
    print(f"\nCheck 4 — diffuse sphere and shadow:")
    print(f"  Centre diffuse pixel: ({centre_px[0]:.4f}, {centre_px[1]:.4f}, {centre_px[2]:.4f})")
    print(f"  Shadow pixel:  ({shadow_px[0]:.4f}, {shadow_px[1]:.4f}, {shadow_px[2]:.4f})")
    print(f"  Lit ground:    ({lit_px[0]:.4f}, {lit_px[1]:.4f}, {lit_px[2]:.4f})")
    diffuse_looks_red = centre_px[0] > centre_px[1] and centre_px[0] > centre_px[2]
    shadow_darker = np.mean(shadow_px) < np.mean(lit_px)
    print(f"  Diffuse sphere is reddish: {diffuse_looks_red}")
    print(f"  Shadow is darker than lit: {shadow_darker}")

    # Check 5: determinism
    print(f"\nCheck 5 — determinism:")
    print("  Rendering 10 spp again with same seed ...")
    img10b = render(spp=10, seed=42)
    max_diff = float(np.max(np.abs(img10 - img10b)))
    print(f"  Maximum difference: {max_diff}")
    identical = np.array_equal(img10, img10b)
    print(f"  Bit-identical: {identical}")

    # Sanity
    assert not np.any(np.isnan(img200)), "Image contains NaN!"
    assert np.all(img200 >= 0.0), "Image contains negative values!"

    print("\nAll checks done.")
