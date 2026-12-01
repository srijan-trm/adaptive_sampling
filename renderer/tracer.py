"""Numba-accelerated parallel path tracer and render_pixel_batch interface."""

import json
import os
import numpy as np
from numba import njit, prange, set_num_threads, get_num_threads

from renderer.step4_test import MAX_DEPTH, Diffuse, Metal, Emissive
from renderer.hit import T_MIN

WIDTH = 400
HEIGHT = 300

MAT_DIFFUSE = 0
MAT_METAL = 1
MAT_EMISSIVE = 2


def load_num_threads(config_path: str = "config.json") -> int:
    """Read NUM_THREADS from config.json (falls back to cpu_count)."""
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "NUM_THREADS" in data:
            # clamp to this machine's cores (22 on the main box, 12 here)
            return max(1, min(int(data["NUM_THREADS"]), os.cpu_count() or 1))
    return os.cpu_count() or 1


def pack_scene(objects):
    """Pack a list of (Sphere, Material) into flat NumPy arrays for Numba."""
    n = len(objects)
    centers = np.empty((n, 3), dtype=np.float64)
    radii = np.empty(n, dtype=np.float64)
    mat_types = np.empty(n, dtype=np.int32)
    albedos = np.empty((n, 3), dtype=np.float64)
    fuzzes = np.zeros(n, dtype=np.float64)

    for idx, (sphere, mat) in enumerate(objects):
        centers[idx] = sphere.center
        radii[idx] = sphere.radius
        if isinstance(mat, Diffuse):
            mat_types[idx] = MAT_DIFFUSE
            albedos[idx] = mat.albedo
        elif isinstance(mat, Metal):
            mat_types[idx] = MAT_METAL
            albedos[idx] = mat.albedo
            fuzzes[idx] = mat.fuzz
        elif isinstance(mat, Emissive):
            mat_types[idx] = MAT_EMISSIVE
            albedos[idx] = mat.emitted()
        else:
            raise TypeError(f"Unsupported material: {type(mat)}")

    return centers, radii, mat_types, albedos, fuzzes


# ---------------------------------------------------------------------------
# Fast deterministic per-thread / per-row PRNG (uint64 SplitMix64 + xorshift64*)
# ---------------------------------------------------------------------------

@njit(inline="always")
def _splitmix64(x: np.uint64) -> np.uint64:
    x = np.uint64(x + np.uint64(0x9E3779B97F4A7C15))
    x = np.uint64((x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9))
    x = np.uint64((x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB))
    x = np.uint64(x ^ (x >> np.uint64(31)))
    if x == np.uint64(0):
        x = np.uint64(1)
    return x


@njit(inline="always")
def _rand_f64(state: np.uint64) -> tuple[float, np.uint64]:
    state = np.uint64(state ^ (state >> np.uint64(12)))
    state = np.uint64(state ^ (state << np.uint64(25)))
    state = np.uint64(state ^ (state >> np.uint64(27)))
    val = np.uint64(state * np.uint64(0x2545F4914F6CDD1D))
    # 53-bit mantissa in [0, 1)
    u = float(val >> np.uint64(11)) * (1.0 / 9007199254740992.0)
    return u, state


@njit(inline="always")
def _random_in_unit_sphere(state: np.uint64):
    while True:
        u1, state = _rand_f64(state)
        u2, state = _rand_f64(state)
        u3, state = _rand_f64(state)
        x = 2.0 * u1 - 1.0
        y = 2.0 * u2 - 1.0
        z = 2.0 * u3 - 1.0
        if x * x + y * y + z * z < 1.0:
            return x, y, z, state


@njit(inline="always")
def _random_unit_vector(state: np.uint64):
    x, y, z, state = _random_in_unit_sphere(state)
    inv_len = 1.0 / np.sqrt(x * x + y * y + z * z)
    return x * inv_len, y * inv_len, z * inv_len, state


@njit(inline="always")
def _random_in_unit_disk(state: np.uint64):
    while True:
        u1, state = _rand_f64(state)
        u2, state = _rand_f64(state)
        x = 2.0 * u1 - 1.0
        y = 2.0 * u2 - 1.0
        if x * x + y * y < 1.0:
            return x, y, state


@njit(inline="always")
def _ray_colour_nb(ox: float, oy: float, oz: float,
                   dx: float, dy: float, dz: float,
                   centers: np.ndarray, radii: np.ndarray,
                   mat_types: np.ndarray, albedos: np.ndarray,
                   fuzzes: np.ndarray, state: np.uint64):
    tx = 1.0
    ty = 1.0
    tz = 1.0
    n_objs = centers.shape[0]

    for _depth in range(MAX_DEPTH):
        closest_t = 1e30
        hit_idx = -1
        a = dx * dx + dy * dy + dz * dz

        for k in range(n_objs):
            cx = centers[k, 0]
            cy = centers[k, 1]
            cz = centers[k, 2]
            r = radii[k]
            ocx = ox - cx
            ocy = oy - cy
            ocz = oz - cz
            half_b = ocx * dx + ocy * dy + ocz * dz
            c = ocx * ocx + ocy * ocy + ocz * ocz - r * r
            disc = half_b * half_b - a * c
            if disc < 0.0:
                continue
            sqrtd = np.sqrt(disc)
            root = (-half_b - sqrtd) / a
            if root < T_MIN or root > closest_t:
                root = (-half_b + sqrtd) / a
                if root < T_MIN or root > closest_t:
                    continue
            closest_t = root
            hit_idx = k

        if hit_idx < 0:
            return 0.0, 0.0, 0.0, state

        mtype = mat_types[hit_idx]
        if mtype == MAT_EMISSIVE:
            return (tx * albedos[hit_idx, 0],
                    ty * albedos[hit_idx, 1],
                    tz * albedos[hit_idx, 2],
                    state)

        px = ox + closest_t * dx
        py = oy + closest_t * dy
        pz = oz + closest_t * dz
        inv_r = 1.0 / radii[hit_idx]
        nx = (px - centers[hit_idx, 0]) * inv_r
        ny = (py - centers[hit_idx, 1]) * inv_r
        nz = (pz - centers[hit_idx, 2]) * inv_r
        if dx * nx + dy * ny + dz * nz > 0.0:
            nx = -nx
            ny = -ny
            nz = -nz

        if mtype == MAT_DIFFUSE:
            ux, uy, uz, state = _random_unit_vector(state)
            sx = nx + ux
            sy = ny + uy
            sz = nz + uz
            if sx * sx + sy * sy + sz * sz < 1e-8:
                sx, sy, sz = nx, ny, nz
            ox, oy, oz = px, py, pz
            dx, dy, dz = sx, sy, sz
            tx *= albedos[hit_idx, 0]
            ty *= albedos[hit_idx, 1]
            tz *= albedos[hit_idx, 2]
        else:
            inv_d = 1.0 / np.sqrt(dx * dx + dy * dy + dz * dz)
            vx, vy, vz = dx * inv_d, dy * inv_d, dz * inv_d
            dot_vn = vx * nx + vy * ny + vz * nz
            rx = vx - 2.0 * dot_vn * nx
            ry = vy - 2.0 * dot_vn * ny
            rz = vz - 2.0 * dot_vn * nz
            fuzz = fuzzes[hit_idx]
            if fuzz > 0.0:
                fx, fy, fz, state = _random_in_unit_sphere(state)
                rx += fuzz * fx
                ry += fuzz * fy
                rz += fuzz * fz
            if rx * nx + ry * ny + rz * nz <= 0.0:
                return 0.0, 0.0, 0.0, state
            ox, oy, oz = px, py, pz
            dx, dy, dz = rx, ry, rz
            tx *= albedos[hit_idx, 0]
            ty *= albedos[hit_idx, 1]
            tz *= albedos[hit_idx, 2]

    return 0.0, 0.0, 0.0, state


@njit(inline="always")
def _sample_pixel_ray(i: int, j: int, width: int, height: int,
                      viewport_w: float, viewport_h: float,
                      lens_radius: float, focus_dist: float,
                      state: np.uint64):
    u1, state = _rand_f64(state)
    u2, state = _rand_f64(state)
    u = (i + u1) / width
    v = (j + u2) / height
    dx = -0.5 * viewport_w + u * viewport_w
    dy = -0.5 * viewport_h + v * viewport_h
    dz = -1.0
    if lens_radius <= 0.0:
        return 0.0, 0.0, 0.0, dx, dy, dz, state

    lx, ly, state = _random_in_unit_disk(state)
    ox = lx * lens_radius
    oy = ly * lens_radius
    return ox, oy, 0.0, focus_dist * dx - ox, focus_dist * dy - oy, -focus_dist, state


@njit(parallel=True)
def render_frame_nb(width: int, height: int, spp: int, seed: int,
                    aperture: float, focus_dist: float,
                    centers: np.ndarray, radii: np.ndarray,
                    mat_types: np.ndarray, albedos: np.ndarray,
                    fuzzes: np.ndarray):
    image = np.zeros((height, width, 3), dtype=np.float64)
    stderr = np.zeros((height, width, 3), dtype=np.float32)
    viewport_h = 2.0
    viewport_w = viewport_h * (width / height)
    lens_radius = 0.5 * aperture
    base_seed = np.uint64(seed)

    for j in prange(height):
        # Per-row RNG seeded from main seed + row index (independent of thread count)
        state = _splitmix64(base_seed + np.uint64(j) * np.uint64(0x9E3779B97F4A7C15))
        for i in range(width):
            s0 = 0.0
            s1 = 0.0
            s2 = 0.0
            q0 = 0.0
            q1 = 0.0
            q2 = 0.0
            for _s in range(spp):
                ox, oy, oz, dx, dy, dz, state = _sample_pixel_ray(
                    i, j, width, height, viewport_w, viewport_h,
                    lens_radius, focus_dist, state
                )
                r, g, b, state = _ray_colour_nb(
                    ox, oy, oz, dx, dy, dz,
                    centers, radii, mat_types, albedos, fuzzes, state
                )
                s0 += r
                s1 += g
                s2 += b
                q0 += r * r
                q1 += g * g
                q2 += b * b

            image[j, i, 0] = s0 / spp
            image[j, i, 1] = s1 / spp
            image[j, i, 2] = s2 / spp
            if spp > 1:
                v0 = max(0.0, (q0 - (s0 * s0) / spp) / (spp - 1))
                v1 = max(0.0, (q1 - (s1 * s1) / spp) / (spp - 1))
                v2 = max(0.0, (q2 - (s2 * s2) / spp) / (spp - 1))
                stderr[j, i, 0] = np.float32(np.sqrt(v0 / spp))
                stderr[j, i, 1] = np.float32(np.sqrt(v1 / spp))
                stderr[j, i, 2] = np.float32(np.sqrt(v2 / spp))

    return image, stderr


@njit
def render_pixel_batch_nb(x: int, y: int, n: int, seed: int,
                          width: int, height: int,
                          aperture: float, focus_dist: float,
                          centers: np.ndarray, radii: np.ndarray,
                          mat_types: np.ndarray, albedos: np.ndarray,
                          fuzzes: np.ndarray):
    viewport_h = 2.0
    viewport_w = viewport_h * (width / height)
    lens_radius = 0.5 * aperture
    state = _splitmix64(
        np.uint64(seed)
        + np.uint64(y * width + x) * np.uint64(0x9E3779B97F4A7C15)
    )
    sum_c = np.zeros(3, dtype=np.float64)
    sum_c2 = np.zeros(3, dtype=np.float64)

    for _s in range(n):
        ox, oy, oz, dx, dy, dz, state = _sample_pixel_ray(
            x, y, width, height, viewport_w, viewport_h,
            lens_radius, focus_dist, state
        )
        r, g, b, state = _ray_colour_nb(
            ox, oy, oz, dx, dy, dz,
            centers, radii, mat_types, albedos, fuzzes, state
        )
        sum_c[0] += r
        sum_c[1] += g
        sum_c[2] += b
        sum_c2[0] += r * r
        sum_c2[1] += g * g
        sum_c2[2] += b * b

    return sum_c, sum_c2


def render_pixel_batch(scene, x: int, y: int, n: int, seed: int):
    """Return (sum_of_colours, sum_of_squared_colours) for n rays through (x, y)."""
    if hasattr(scene, "build_scene"):
        aperture = float(getattr(scene, "APERTURE", 0.0))
        focus_dist = float(getattr(scene, "FOCUS_DIST", 1.0))
        packed = pack_scene(scene.build_scene())
    elif isinstance(scene, tuple) and len(scene) == 7:
        # Pre-packed (centers, radii, mat_types, albedos, fuzzes, aperture, focus_dist)
        centers, radii, mat_types, albedos, fuzzes, aperture, focus_dist = scene
        return render_pixel_batch_nb(
            x, y, n, seed, WIDTH, HEIGHT, aperture, focus_dist,
            centers, radii, mat_types, albedos, fuzzes
        )
    else:
        aperture = 0.0
        focus_dist = 1.0
        packed = pack_scene(scene)

    centers, radii, mat_types, albedos, fuzzes = packed
    return render_pixel_batch_nb(
        x, y, n, seed, WIDTH, HEIGHT, aperture, focus_dist,
        centers, radii, mat_types, albedos, fuzzes
    )


def render_scene(scene_mod, spp: int, seed: int = 42,
                 num_threads: int | None = None):
    """Render a scene module using Numba parallel prange."""
    n_threads = load_num_threads() if num_threads is None else max(1, int(num_threads))
    set_num_threads(n_threads)
    centers, radii, mat_types, albedos, fuzzes = pack_scene(scene_mod.build_scene())
    return render_frame_nb(
        WIDTH, HEIGHT, spp, seed,
        float(scene_mod.APERTURE), float(scene_mod.FOCUS_DIST),
        centers, radii, mat_types, albedos, fuzzes
    )
