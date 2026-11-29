#!/usr/bin/env python3
"""Step 4 — area light for soft shadows.

Saves:
  out/test_step4_spp10.png
  out/test_step4_spp100.png
  out/test_step4_spp500.png
  out/test_step4_smalllight_spp500.png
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
# Light settings (change LIGHT_RADIUS in one place to compare light sizes)
# ---------------------------------------------------------------------------

LIGHT_RADIUS = 1.5
LIGHT_SMALL_RADIUS = 0.5
LIGHT_BRIGHTNESS = 10.0
LIGHT_COLOUR = vec3(1.0, 0.98, 0.92)
LIGHT_CENTER = vec3(1.5, 3.0, -0.8)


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
# Materials (Diffuse and Metal unchanged from Step 3)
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


class Emissive:
    """Emissive material: emits light of a chosen colour and brightness."""
    __slots__ = ("colour", "brightness")

    def __init__(self, colour: np.ndarray, brightness: float = 1.0):
        self.colour = colour
        self.brightness = brightness

    def emitted(self) -> np.ndarray:
        return self.colour * self.brightness

    def scatter(self, ray_in: Ray, rec: HitRecord,
                rng: np.random.Generator):
        return None


# ---------------------------------------------------------------------------
# Scene
# ---------------------------------------------------------------------------

def make_scene(light_radius: float = LIGHT_RADIUS):
    ground_mat = Diffuse(vec3(0.5, 0.5, 0.5))
    diffuse_mat = Diffuse(vec3(0.7, 0.3, 0.3))
    metal_mat = Metal(vec3(0.8, 0.8, 0.8), fuzz=0.05)
    light_mat = Emissive(LIGHT_COLOUR, LIGHT_BRIGHTNESS)

    return [
        (Sphere(center=vec3(0.0, -100.5, -1.0), radius=100.0), ground_mat),
        (Sphere(center=vec3(-0.6, 0.0, -1.2), radius=0.5), diffuse_mat),
        (Sphere(center=vec3(0.6, 0.0, -1.2), radius=0.5), metal_mat),
        (Sphere(center=LIGHT_CENTER, radius=light_radius), light_mat),
    ]


# ---------------------------------------------------------------------------
# Hit the world
# ---------------------------------------------------------------------------

def hit_world(ray: Ray, t_min: float, t_max: float, objects):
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

def ray_colour(ray: Ray, depth: int, rng: np.random.Generator,
               objects) -> np.ndarray:
    if depth <= 0:
        return vec3(0.0, 0.0, 0.0)

    rec, mat = hit_world(ray, T_MIN, 1e30, objects)
    if rec is not None:
        if isinstance(mat, Emissive):
            return mat.emitted()
        result = mat.scatter(ray, rec, rng)
        if result is None:
            return vec3(0.0, 0.0, 0.0)
        scattered, attenuation = result
        return attenuation * ray_colour(scattered, depth - 1, rng, objects)

    # Black sky so the area light is the sole light source
    return vec3(0.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------

WIDTH, HEIGHT = 400, 300


def render(spp: int, seed: int = 42,
           light_radius: float = LIGHT_RADIUS) -> np.ndarray:
    cam = Camera(WIDTH, HEIGHT)
    objects = make_scene(light_radius=light_radius)
    image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float64)
    rng = np.random.default_rng(seed)

    for j in range(HEIGHT):
        for i in range(WIDTH):
            pixel_colour = np.zeros(3, dtype=np.float64)
            for _s in range(spp):
                u = (i + rng.random()) / WIDTH
                v = (j + rng.random()) / HEIGHT
                ray = cam.get_ray(u, v)
                pixel_colour += ray_colour(ray, MAX_DEPTH, rng, objects)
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

def local_neighbour_diff(region: np.ndarray) -> float:
    d = np.abs(region[:, 1:, :] - region[:, :-1, :])
    return float(np.mean(d))


if __name__ == "__main__":
    os.makedirs("out", exist_ok=True)

    print("Rendering 10 spp ...")
    img10 = render(spp=10, seed=42)
    save_png(img10, "out/test_step4_spp10.png")

    print("Rendering 100 spp ...")
    img100 = render(spp=100, seed=42)
    save_png(img100, "out/test_step4_spp100.png")

    print("Rendering 500 spp ...")
    img500 = render(spp=500, seed=42)
    save_png(img500, "out/test_step4_spp500.png")

    print("Rendering small light 500 spp ...")
    img_small500 = render(spp=500, seed=42, light_radius=LIGHT_SMALL_RADIUS)
    save_png(img_small500, "out/test_step4_smalllight_spp500.png")

    # === Checks ===========================================================

    # Check 1 & 5: Soft shadow border and uneven noise (plain ground vs shadow edge)
    # In image coords (row 0 = bottom of viewport, row HEIGHT-1 = top):
    # Shadow of diffuse sphere (center x=-0.6, z=-1.2) falls down-left on the ground.
    shadow_core = img500[35:55, 45:80, :]
    shadow_edge = img500[25:50, 80:130, :]
    lit_ground = img500[15:40, 300:360, :]

    print("\nCheck 1 — soft shadow under diffuse sphere (500 spp):")
    print(f"  Mean brightness in shadow core: {np.mean(shadow_core):.4f}")
    print(f"  Mean brightness at shadow edge: {np.mean(shadow_edge):.4f}")
    print(f"  Mean brightness on lit ground:  {np.mean(lit_ground):.4f}")

    # Horizontal profile across the shadow under the diffuse sphere (row 40)
    profile = np.mean(img500[40, 20:200:10, :], axis=1)
    print("  Horizontal brightness profile (row 40, x=20..190 step 10):")
    print("   ", " ".join(f"{v:.3f}" for v in profile))

    # Check 2: 10 spp vs 500 spp shadow edge smoothness
    edge_diff_10 = local_neighbour_diff(img10[25:50, 80:130, :])
    edge_diff_500 = local_neighbour_diff(img500[25:50, 80:130, :])
    print("\nCheck 2 — shadow edge graininess (10 spp vs 500 spp):")
    print(f"  Shadow edge neighbour diff (10 spp):  {edge_diff_10:.6f}")
    print(f"  Shadow edge neighbour diff (500 spp): {edge_diff_500:.6f}")
    print(f"  500 spp smoother than 10 spp: {edge_diff_500 < edge_diff_10}")

    # Check 3: Recognisable at 500 spp (not mostly black dots)
    non_black_frac = float(np.mean(np.max(img500, axis=2) > 0.01))
    print("\nCheck 3 — image recognisability (500 spp):")
    print(f"  Fraction of non-black pixels: {non_black_frac:.3f}")
    print(f"  Mean image brightness:        {np.mean(img500):.4f}")

    # Check 4: Smaller light gives sharper but noisier shadow
    small_edge_diff = local_neighbour_diff(img_small500[25:50, 80:130, :])
    small_lit_diff = local_neighbour_diff(img_small500[15:40, 300:360, :])
    large_lit_diff = local_neighbour_diff(img500[15:40, 300:360, :])
    print("\nCheck 4 — smaller light vs larger light (500 spp):")
    print(f"  Large light shadow edge diff: {edge_diff_500:.6f}")
    print(f"  Small light shadow edge diff: {small_edge_diff:.6f}")
    print(f"  Large light lit ground diff:  {large_lit_diff:.6f}")
    print(f"  Small light lit ground diff:  {small_lit_diff:.6f}")

    # Check 5: Plain ground smoother than shadow edge earlier (e.g. at 100 spp)
    plain_100 = local_neighbour_diff(img100[15:40, 300:360, :])
    edge_100 = local_neighbour_diff(img100[25:50, 80:130, :])
    print("\nCheck 5 — plain ground vs shadow edge at 100 spp:")
    print(f"  Plain ground neighbour diff: {plain_100:.6f}")
    print(f"  Shadow edge neighbour diff:  {edge_100:.6f}")
    print(f"  Plain ground smoother than shadow edge: {plain_100 < edge_100}")

    # Check 6: Determinism
    print("\nCheck 6 — determinism:")
    img10b = render(spp=10, seed=42)
    max_diff = float(np.max(np.abs(img10 - img10b)))
    print(f"  Maximum difference (same seed twice at 10 spp): {max_diff}")
    assert max_diff == 0.0, f"Expected 0.0, got {max_diff}"

    assert not np.any(np.isnan(img500)), "Image contains NaN!"
    assert np.all(img500 >= 0.0), "Image contains negative values!"
    print("\nAll checks done.")
