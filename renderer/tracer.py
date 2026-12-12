"""Numba-accelerated parallel path tracer and render_pixel_batch interface."""

import json
import os
import numpy as np
from numba import njit, prange, set_num_threads, get_num_threads

from renderer.step4_test import MAX_DEPTH, Diffuse, Metal, Emissive
from renderer.hit import T_MIN, Sphere, Quad, Box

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


def _pack_material(mat):
    if isinstance(mat, Diffuse):
        return MAT_DIFFUSE, mat.albedo, 0.0
    if isinstance(mat, Metal):
        return MAT_METAL, mat.albedo, float(mat.fuzz)
    if isinstance(mat, Emissive):
        return MAT_EMISSIVE, mat.emitted(), 0.0
    raise TypeError(f"Unsupported material: {type(mat)}")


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
        mtype, alb, fuzz = _pack_material(mat)
        mat_types[idx] = mtype
        albedos[idx] = alb
        fuzzes[idx] = fuzz

    return centers, radii, mat_types, albedos, fuzzes


def has_non_sphere(objects) -> bool:
    """Return True if any object in the scene is not a Sphere."""
    return any(not isinstance(obj, Sphere) for obj, _ in objects)


def pack_scene_all(objects):
    """Pack Sphere, Quad, and Box objects into flat NumPy arrays for Numba."""
    spheres = []
    quads = []
    boxes = []
    for obj, mat in objects:
        mtype, alb, fuzz = _pack_material(mat)
        if isinstance(obj, Sphere):
            spheres.append((obj, mtype, alb, fuzz))
        elif isinstance(obj, Quad):
            quads.append((obj, mtype, alb, fuzz))
        elif isinstance(obj, Box):
            boxes.append((obj, mtype, alb, fuzz))
        else:
            raise TypeError(f"Unsupported primitive: {type(obj)}")

    ns = len(spheres)
    s_centers = np.empty((ns, 3), dtype=np.float64)
    s_radii = np.empty(ns, dtype=np.float64)
    s_mat = np.empty(ns, dtype=np.int32)
    s_alb = np.empty((ns, 3), dtype=np.float64)
    s_fuzz = np.zeros(ns, dtype=np.float64)
    for i, (obj, mtype, alb, fuzz) in enumerate(spheres):
        s_centers[i] = obj.center
        s_radii[i] = obj.radius
        s_mat[i] = mtype
        s_alb[i] = alb
        s_fuzz[i] = fuzz

    nq = len(quads)
    q_corners = np.empty((nq, 3), dtype=np.float64)
    q_u = np.empty((nq, 3), dtype=np.float64)
    q_v = np.empty((nq, 3), dtype=np.float64)
    q_normals = np.empty((nq, 3), dtype=np.float64)
    q_d = np.empty(nq, dtype=np.float64)
    q_w = np.empty((nq, 3), dtype=np.float64)
    q_mat = np.empty(nq, dtype=np.int32)
    q_alb = np.empty((nq, 3), dtype=np.float64)
    q_fuzz = np.zeros(nq, dtype=np.float64)
    for i, (obj, mtype, alb, fuzz) in enumerate(quads):
        q_corners[i] = obj.corner
        q_u[i] = obj.u
        q_v[i] = obj.v
        q_normals[i] = obj.normal
        q_d[i] = obj.d
        q_w[i] = obj.w
        q_mat[i] = mtype
        q_alb[i] = alb
        q_fuzz[i] = fuzz

    nb = len(boxes)
    b_min = np.empty((nb, 3), dtype=np.float64)
    b_max = np.empty((nb, 3), dtype=np.float64)
    b_mat = np.empty(nb, dtype=np.int32)
    b_alb = np.empty((nb, 3), dtype=np.float64)
    b_fuzz = np.zeros(nb, dtype=np.float64)
    for i, (obj, mtype, alb, fuzz) in enumerate(boxes):
        b_min[i] = obj.p_min
        b_max[i] = obj.p_max
        b_mat[i] = mtype
        b_alb[i] = alb
        b_fuzz[i] = fuzz

    return (
        s_centers, s_radii, s_mat, s_alb, s_fuzz,
        q_corners, q_u, q_v, q_normals, q_d, q_w, q_mat, q_alb, q_fuzz,
        b_min, b_max, b_mat, b_alb, b_fuzz,
    )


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
        objects = scene.build_scene()
    elif isinstance(scene, tuple) and len(scene) == 7:
        # Pre-packed sphere-only (centers, radii, mat_types, albedos, fuzzes, aperture, focus_dist)
        centers, radii, mat_types, albedos, fuzzes, aperture, focus_dist = scene
        return render_pixel_batch_nb(
            x, y, n, seed, WIDTH, HEIGHT, aperture, focus_dist,
            centers, radii, mat_types, albedos, fuzzes
        )
    elif isinstance(scene, tuple) and len(scene) == 21:
        # Pre-packed all primitives (*pack_scene_all, aperture, focus_dist)
        (s_c, s_r, s_m, s_a, s_f,
         q_c, q_u, q_v, q_n, q_d, q_w, q_m, q_a, q_f,
         b_min, b_max, b_m, b_a, b_f,
         aperture, focus_dist) = scene
        return render_pixel_batch_all_nb(
            x, y, n, seed, WIDTH, HEIGHT, aperture, focus_dist,
            s_c, s_r, s_m, s_a, s_f,
            q_c, q_u, q_v, q_n, q_d, q_w, q_m, q_a, q_f,
            b_min, b_max, b_m, b_a, b_f,
        )
    else:
        aperture = 0.0
        focus_dist = 1.0
        objects = scene

    if not has_non_sphere(objects):
        centers, radii, mat_types, albedos, fuzzes = pack_scene(objects)
        return render_pixel_batch_nb(
            x, y, n, seed, WIDTH, HEIGHT, aperture, focus_dist,
            centers, radii, mat_types, albedos, fuzzes
        )

    packed_all = pack_scene_all(objects)
    return render_pixel_batch_all_nb(
        x, y, n, seed, WIDTH, HEIGHT, aperture, focus_dist, *packed_all
    )


@njit(inline="always")
def _ray_colour_all_nb(ox: float, oy: float, oz: float,
                       dx: float, dy: float, dz: float,
                       s_centers: np.ndarray, s_radii: np.ndarray,
                       s_mat: np.ndarray, s_alb: np.ndarray, s_fuzz: np.ndarray,
                       q_corners: np.ndarray, q_u: np.ndarray, q_v: np.ndarray,
                       q_normals: np.ndarray, q_d: np.ndarray, q_w: np.ndarray,
                       q_mat: np.ndarray, q_alb: np.ndarray, q_fuzz: np.ndarray,
                       b_min: np.ndarray, b_max: np.ndarray,
                       b_mat: np.ndarray, b_alb: np.ndarray, b_fuzz: np.ndarray,
                       state: np.uint64):
    tx = 1.0
    ty = 1.0
    tz = 1.0
    n_spheres = s_centers.shape[0]
    n_quads = q_corners.shape[0]
    n_boxes = b_min.shape[0]

    for _depth in range(MAX_DEPTH):
        closest_t = 1e30
        hit_kind = -1  # 0=sphere, 1=quad, 2=box
        hit_idx = -1
        q_denom = 0.0
        hit_b_axis = -1
        hit_b_sign = 0.0
        a = dx * dx + dy * dy + dz * dz

        for k in range(n_spheres):
            cx = s_centers[k, 0]
            cy = s_centers[k, 1]
            cz = s_centers[k, 2]
            r = s_radii[k]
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
            hit_kind = 0
            hit_idx = k

        for k in range(n_quads):
            qnx = q_normals[k, 0]
            qny = q_normals[k, 1]
            qnz = q_normals[k, 2]
            denom = qnx * dx + qny * dy + qnz * dz
            if abs(denom) < 1e-8:
                continue
            t = (q_d[k] - (qnx * ox + qny * oy + qnz * oz)) / denom
            if t < T_MIN or t > closest_t:
                continue
            hx = ox + t * dx - q_corners[k, 0]
            hy = oy + t * dy - q_corners[k, 1]
            hz = oz + t * dz - q_corners[k, 2]
            vx = q_v[k, 0]
            vy = q_v[k, 1]
            vz = q_v[k, 2]
            cx = hy * vz - hz * vy
            cy = hz * vx - hx * vz
            cz = hx * vy - hy * vx
            alpha = q_w[k, 0] * cx + q_w[k, 1] * cy + q_w[k, 2] * cz
            if alpha < 0.0 or alpha > 1.0:
                continue
            ux = q_u[k, 0]
            uy = q_u[k, 1]
            uz = q_u[k, 2]
            cx2 = uy * hz - uz * hy
            cy2 = uz * hx - ux * hz
            cz2 = ux * hy - uy * hx
            beta = q_w[k, 0] * cx2 + q_w[k, 1] * cy2 + q_w[k, 2] * cz2
            if beta < 0.0 or beta > 1.0:
                continue
            closest_t = t
            hit_kind = 1
            hit_idx = k
            q_denom = denom

        for k in range(n_boxes):
            t_enter = -1e30
            t_exit = 1e30
            e_axis = -1
            e_sign = 0.0
            x_axis = -1
            x_sign = 0.0
            missed = False
            for axis in range(3):
                da = dx if axis == 0 else (dy if axis == 1 else dz)
                oa = ox if axis == 0 else (oy if axis == 1 else oz)
                bmin = b_min[k, axis]
                bmax = b_max[k, axis]
                if abs(da) < 1e-12:
                    if oa < bmin or oa > bmax:
                        missed = True
                        break
                else:
                    inv_d = 1.0 / da
                    t0 = (bmin - oa) * inv_d
                    t1 = (bmax - oa) * inv_d
                    s0 = -1.0
                    s1 = 1.0
                    if t0 > t1:
                        t0, t1 = t1, t0
                        s0, s1 = 1.0, -1.0
                    if t0 > t_enter:
                        t_enter = t0
                        e_axis = axis
                        e_sign = s0
                    if t1 < t_exit:
                        t_exit = t1
                        x_axis = axis
                        x_sign = s1
                    if t_enter > t_exit:
                        missed = True
                        break
            if missed:
                continue
            t_box = -1.0
            b_axis = -1
            b_sign = 0.0
            if T_MIN <= t_enter <= closest_t and e_axis >= 0:
                t_box = t_enter
                b_axis = e_axis
                b_sign = e_sign
            elif T_MIN <= t_exit <= closest_t and x_axis >= 0:
                t_box = t_exit
                b_axis = x_axis
                b_sign = -x_sign
            if b_axis >= 0:
                closest_t = t_box
                hit_kind = 2
                hit_idx = k
                hit_b_axis = b_axis
                hit_b_sign = b_sign

        if hit_kind < 0:
            return 0.0, 0.0, 0.0, state

        if hit_kind == 0:
            mtype = s_mat[hit_idx]
            alb0, alb1, alb2 = s_alb[hit_idx, 0], s_alb[hit_idx, 1], s_alb[hit_idx, 2]
            fuzz = s_fuzz[hit_idx]
        elif hit_kind == 1:
            mtype = q_mat[hit_idx]
            alb0, alb1, alb2 = q_alb[hit_idx, 0], q_alb[hit_idx, 1], q_alb[hit_idx, 2]
            fuzz = q_fuzz[hit_idx]
        else:
            mtype = b_mat[hit_idx]
            alb0, alb1, alb2 = b_alb[hit_idx, 0], b_alb[hit_idx, 1], b_alb[hit_idx, 2]
            fuzz = b_fuzz[hit_idx]

        if mtype == MAT_EMISSIVE:
            return tx * alb0, ty * alb1, tz * alb2, state

        px = ox + closest_t * dx
        py = oy + closest_t * dy
        pz = oz + closest_t * dz

        if hit_kind == 0:
            inv_r = 1.0 / s_radii[hit_idx]
            nx = (px - s_centers[hit_idx, 0]) * inv_r
            ny = (py - s_centers[hit_idx, 1]) * inv_r
            nz = (pz - s_centers[hit_idx, 2]) * inv_r
            if dx * nx + dy * ny + dz * nz > 0.0:
                nx = -nx
                ny = -ny
                nz = -nz
        elif hit_kind == 1:
            nx = q_normals[hit_idx, 0]
            ny = q_normals[hit_idx, 1]
            nz = q_normals[hit_idx, 2]
            if q_denom > 0.0:
                nx = -nx
                ny = -ny
                nz = -nz
        else:
            nx = hit_b_sign if hit_b_axis == 0 else 0.0
            ny = hit_b_sign if hit_b_axis == 1 else 0.0
            nz = hit_b_sign if hit_b_axis == 2 else 0.0

        if mtype == MAT_DIFFUSE:
            ux, uy, uz, state = _random_unit_vector(state)
            sx = nx + ux
            sy = ny + uy
            sz = nz + uz
            if sx * sx + sy * sy + sz * sz < 1e-8:
                sx, sy, sz = nx, ny, nz
            ox, oy, oz = px, py, pz
            dx, dy, dz = sx, sy, sz
            tx *= alb0
            ty *= alb1
            tz *= alb2
        else:
            inv_d = 1.0 / np.sqrt(dx * dx + dy * dy + dz * dz)
            vx, vy, vz = dx * inv_d, dy * inv_d, dz * inv_d
            dot_vn = vx * nx + vy * ny + vz * nz
            rx = vx - 2.0 * dot_vn * nx
            ry = vy - 2.0 * dot_vn * ny
            rz = vz - 2.0 * dot_vn * nz
            if fuzz > 0.0:
                fx, fy, fz, state = _random_in_unit_sphere(state)
                rx += fuzz * fx
                ry += fuzz * fy
                rz += fuzz * fz
            if rx * nx + ry * ny + rz * nz <= 0.0:
                return 0.0, 0.0, 0.0, state
            ox, oy, oz = px, py, pz
            dx, dy, dz = rx, ry, rz
            tx *= alb0
            ty *= alb1
            tz *= alb2

    return 0.0, 0.0, 0.0, state


@njit
def render_pixel_batch_all_nb(x: int, y: int, n: int, seed: int,
                              width: int, height: int,
                              aperture: float, focus_dist: float,
                              s_c: np.ndarray, s_r: np.ndarray,
                              s_m: np.ndarray, s_a: np.ndarray, s_f: np.ndarray,
                              q_c: np.ndarray, q_u: np.ndarray, q_v: np.ndarray,
                              q_n: np.ndarray, q_d: np.ndarray, q_w: np.ndarray,
                              q_m: np.ndarray, q_a: np.ndarray, q_f: np.ndarray,
                              b_min: np.ndarray, b_max: np.ndarray,
                              b_m: np.ndarray, b_a: np.ndarray, b_f: np.ndarray):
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
        r, g, b, state = _ray_colour_all_nb(
            ox, oy, oz, dx, dy, dz,
            s_c, s_r, s_m, s_a, s_f,
            q_c, q_u, q_v, q_n, q_d, q_w, q_m, q_a, q_f,
            b_min, b_max, b_m, b_a, b_f,
            state,
        )
        sum_c[0] += r
        sum_c[1] += g
        sum_c[2] += b
        sum_c2[0] += r * r
        sum_c2[1] += g * g
        sum_c2[2] += b * b

    return sum_c, sum_c2


@njit(parallel=True)
def render_frame_all_stats_nb(width: int, height: int, spp: int, seed: int,
                              aperture: float, focus_dist: float,
                              s_c: np.ndarray, s_r: np.ndarray,
                              s_m: np.ndarray, s_a: np.ndarray, s_f: np.ndarray,
                              q_c: np.ndarray, q_u: np.ndarray, q_v: np.ndarray,
                              q_n: np.ndarray, q_d: np.ndarray, q_w: np.ndarray,
                              q_m: np.ndarray, q_a: np.ndarray, q_f: np.ndarray,
                              b_min: np.ndarray, b_max: np.ndarray,
                              b_m: np.ndarray, b_a: np.ndarray, b_f: np.ndarray):
    sum_img = np.zeros((height, width, 3), dtype=np.float64)
    sum2_img = np.zeros((height, width, 3), dtype=np.float64)
    viewport_h = 2.0
    viewport_w = viewport_h * (width / height)
    lens_radius = 0.5 * aperture
    base_seed = np.uint64(seed)

    for j in prange(height):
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
                r, g, b, state = _ray_colour_all_nb(
                    ox, oy, oz, dx, dy, dz,
                    s_c, s_r, s_m, s_a, s_f,
                    q_c, q_u, q_v, q_n, q_d, q_w, q_m, q_a, q_f,
                    b_min, b_max, b_m, b_a, b_f,
                    state,
                )
                s0 += r
                s1 += g
                s2 += b
                q0 += r * r
                q1 += g * g
                q2 += b * b

            sum_img[j, i, 0] = s0
            sum_img[j, i, 1] = s1
            sum_img[j, i, 2] = s2
            sum2_img[j, i, 0] = q0
            sum2_img[j, i, 1] = q1
            sum2_img[j, i, 2] = q2

    return sum_img, sum2_img


def render_scene(scene_mod, spp: int, seed: int = 42,
                 num_threads: int | None = None):
    """Render a scene module using Numba parallel prange."""
    n_threads = load_num_threads() if num_threads is None else max(1, int(num_threads))
    set_num_threads(n_threads)
    objects = scene_mod.build_scene()
    ap = float(scene_mod.APERTURE)
    fd = float(scene_mod.FOCUS_DIST)
    if not has_non_sphere(objects):
        centers, radii, mat_types, albedos, fuzzes = pack_scene(objects)
        return render_frame_nb(
            WIDTH, HEIGHT, spp, seed, ap, fd,
            centers, radii, mat_types, albedos, fuzzes
        )
    packed_all = pack_scene_all(objects)
    sum_img, sum2_img = render_frame_all_stats_nb(
        WIDTH, HEIGHT, spp, seed, ap, fd, *packed_all
    )
    image = sum_img / spp
    stderr = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
    if spp > 1:
        var = np.maximum(0.0, (sum2_img - (sum_img * sum_img) / spp) / (spp - 1))
        stderr = np.sqrt(var / spp).astype(np.float32)
    return image, stderr


def render_scene_stats(scene_mod, spp: int, seed: int = 42,
                       num_threads: int | None = None):
    """Render a scene module and return (sum_of_colours, sum_of_squares) in float64."""
    n_threads = load_num_threads() if num_threads is None else max(1, int(num_threads))
    set_num_threads(n_threads)
    objects = scene_mod.build_scene()
    packed_all = pack_scene_all(objects)
    return render_frame_all_stats_nb(
        WIDTH, HEIGHT, spp, seed,
        float(scene_mod.APERTURE), float(scene_mod.FOCUS_DIST),
        *packed_all,
    )
