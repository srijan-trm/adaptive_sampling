"""Adaptive and uniform samplers built on renderer.tracer.

Allocation rules and their paired evaluation metrics:
- ``sigma_over_n`` -> ``rmse``: priority = sigma / n (optimal one-batch priority for RMSE)
- ``se``           -> ``rmse``: priority = sigma / sqrt(n) (legacy SE rule baseline)
- ``relative``     -> ``rel_rmse``: priority = sigma / ((mu + eps) * n)
"""

import math
import os
import sys
import time
import numpy as np
from numba import njit, prange, set_num_threads, set_parallel_chunksize, get_parallel_chunksize

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from renderer.tracer import (
    WIDTH,
    HEIGHT,
    load_num_threads,
    has_non_sphere,
    pack_scene,
    pack_scene_all,
    render_pixel_batch_nb,
    render_pixel_batch_all_nb,
)

EPS = 0.02  # stabilizes relative error in dark pixels
bookkeeping_s = 0.0  # seconds the last adaptive() call spent estimating stats & allocating
last_timing = {"pilot_s": 0.0, "bookkeeping_s": 0.0, "final_s": 0.0}


# ---------------------------------------------------------------------------
# Explicit metric definitions & single config pairs (rule -> metric)
# ---------------------------------------------------------------------------

def compute_rmse(estimate: np.ndarray, reference: np.ndarray) -> float:
    """RMSE = sqrt(mean over pixels and channels of (estimate - reference)^2)."""
    diff = estimate.astype(np.float64) - reference.astype(np.float64)
    return float(np.sqrt(np.mean(diff * diff)))


def compute_rel_rmse(estimate: np.ndarray, reference: np.ndarray,
                     eps: float = EPS) -> float:
    """RelRMSE = sqrt(mean over pixels and channels of ((estimate - reference) / (reference + eps))^2)."""
    est = estimate.astype(np.float64)
    ref = reference.astype(np.float64)
    rel = (est - ref) / (ref + eps)
    return float(np.sqrt(np.mean(rel * rel)))


RULE_METRIC_PAIRS = {
    "sigma_over_n": ("sigma_over_n", "rmse"),
    "se": ("se", "rmse"),
    "relative": ("relative", "rel_rmse"),
}

METRIC_FNS = {
    "rmse": compute_rmse,
    "rel_rmse": compute_rel_rmse,
}


def get_rule_metric_pair(rule: str):
    """Return (rule_name, metric_name, metric_fn) so rule and metric always stay paired."""
    if rule not in RULE_METRIC_PAIRS:
        raise ValueError(f"Unknown rule {rule!r}. Expected one of {list(RULE_METRIC_PAIRS)}")
    rule_name, metric_name = RULE_METRIC_PAIRS[rule]
    return rule_name, metric_name, METRIC_FNS[metric_name]


# ---------------------------------------------------------------------------
# Parallel batch ray-tracing kernels (one Numba pass per buffer)
# ---------------------------------------------------------------------------

@njit(parallel=True)
def _render_counts_spheres(N_alloc: np.ndarray, seed: int,
                           width: int, height: int,
                           aperture: float, focus_dist: float,
                           centers: np.ndarray, radii: np.ndarray,
                           mat_types: np.ndarray, albedos: np.ndarray,
                           fuzzes: np.ndarray, stride: int = 1):
    S = np.zeros((height, width, 3), dtype=np.float64)
    S2 = np.zeros((height, width, 3), dtype=np.float64)
    total = height * width
    for raw_idx in prange(total):
        idx = (raw_idx * stride) % total
        y = idx // width
        x = idx - y * width
        n = int(N_alloc[y, x])
        if n > 0:
            s, s2 = render_pixel_batch_nb(
                x, y, n, seed, width, height,
                aperture, focus_dist,
                centers, radii, mat_types, albedos, fuzzes,
            )
            S[y, x, 0] = s[0]
            S[y, x, 1] = s[1]
            S[y, x, 2] = s[2]
            S2[y, x, 0] = s2[0]
            S2[y, x, 1] = s2[1]
            S2[y, x, 2] = s2[2]
    return S, S2


@njit(parallel=True)
def _render_counts_all(N_alloc: np.ndarray, seed: int,
                       width: int, height: int,
                       aperture: float, focus_dist: float,
                       s_c: np.ndarray, s_r: np.ndarray,
                       s_m: np.ndarray, s_a: np.ndarray, s_f: np.ndarray,
                       q_c: np.ndarray, q_u: np.ndarray, q_v: np.ndarray,
                       q_n: np.ndarray, q_d: np.ndarray, q_w: np.ndarray,
                       q_m: np.ndarray, q_a: np.ndarray, q_f: np.ndarray,
                       b_min: np.ndarray, b_max: np.ndarray,
                       b_m: np.ndarray, b_a: np.ndarray, b_f: np.ndarray,
                       stride: int = 1):
    S = np.zeros((height, width, 3), dtype=np.float64)
    S2 = np.zeros((height, width, 3), dtype=np.float64)
    total = height * width
    for raw_idx in prange(total):
        idx = (raw_idx * stride) % total
        y = idx // width
        x = idx - y * width
        n = int(N_alloc[y, x])
        if n > 0:
            s, s2 = render_pixel_batch_all_nb(
                x, y, n, seed, width, height,
                aperture, focus_dist,
                s_c, s_r, s_m, s_a, s_f,
                q_c, q_u, q_v, q_n, q_d, q_w, q_m, q_a, q_f,
                b_min, b_max, b_m, b_a, b_f,
            )
            S[y, x, 0] = s[0]
            S[y, x, 1] = s[1]
            S[y, x, 2] = s[2]
            S2[y, x, 0] = s2[0]
            S2[y, x, 1] = s2[1]
            S2[y, x, 2] = s2[2]
    return S, S2


def _coprime_stride(total: int) -> int:
    """Return a large stride coprime to total so static prange chunks mix rows evenly."""
    for candidate in (7919, 7907, 1009, 101, 17, 1):
        if math.gcd(candidate, total) == 1:
            return candidate
    return 1


class SceneRunner:
    """Pre-packed scene wrapper for fast parallel pixel-count rendering."""

    def __init__(self, scene_mod):
        set_num_threads(load_num_threads())
        objects = scene_mod.build_scene()
        self.ap = float(scene_mod.APERTURE)
        self.fd = float(scene_mod.FOCUS_DIST)
        self.use_all = has_non_sphere(objects)
        self.packed = pack_scene_all(objects) if self.use_all else pack_scene(objects)
        self.stride = _coprime_stride(WIDTH * HEIGHT)

    def render_counts(self, n_alloc: np.ndarray, seed: int, balanced: bool = True):
        n_arr = np.asarray(n_alloc, dtype=np.int32)
        stride = self.stride if balanced else 1
        if self.use_all:
            return _render_counts_all(n_arr, int(seed), WIDTH, HEIGHT, self.ap, self.fd, *self.packed, stride)
        return _render_counts_spheres(n_arr, int(seed), WIDTH, HEIGHT, self.ap, self.fd, *self.packed, stride)


# ---------------------------------------------------------------------------
# Pilot variance shrinkage and priority allocation
# ---------------------------------------------------------------------------

def _box_blur_2d(arr: np.ndarray, radius: int) -> np.ndarray:
    """Exact edge-replicated (2*radius+1)x(2*radius+1) box blur via 2D prefix sum."""
    if radius <= 0:
        return arr.copy()
    h, w = arr.shape
    k = 2 * radius + 1
    padded = np.pad(arr.astype(np.float64), radius, mode="edge")
    cs = np.zeros((h + 2 * radius + 1, w + 2 * radius + 1), dtype=np.float64)
    cs[1:, 1:] = np.cumsum(np.cumsum(padded, axis=0), axis=1)
    window_sum = cs[k:, k:] - cs[:-k, k:] - cs[k:, :-k] + cs[:-k, :-k]
    return window_sum / float(k * k)


def _pixel_tie_jitter(indices: np.ndarray, seed: int) -> np.ndarray:
    """Deterministic uniform [0, 1) hash per pixel index to break exact ties without row bias."""
    with np.errstate(over="ignore"):
        x = indices.astype(np.uint64) + np.uint64(seed) * np.uint64(0x9E3779B97F4A7C15)
        x = x + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return (x >> np.uint64(11)).astype(np.float64) * (1.0 / 9007199254740992.0)


def shrunk_variance(S_pilot: np.ndarray, S2_pilot: np.ndarray,
                    n_pilot: int, shrink_k: float = 4.0,
                    shrink_mode: str = "global",
                    smooth_sigma: bool = False,
                    relative: bool = False, eps: float = EPS):
    """Compute shrunk per-pixel variance:
        var_tilde = ((n - 1) * var_hat + k * s0_map) / (n - 1 + k)
    where s0_map is the global mean variance ('global') or local 3x3 / 5x5 box mean.
    When relative=True, shrinkage is applied in relative variance space
    var_hat / (mu_hat + eps)^2 so dark/zero pixels do not blow up priority.
    Only affects the allocation sigma estimate; never modifies final image radiance.
    Returns (var_tilde, sigma_tilde, mu_hat, s0_mean, var_pilot_c, s0_c).
    """
    n_eff = max(int(n_pilot), 1)
    mu_c = S_pilot / n_eff
    denom = max(n_eff - 1, 1)
    var_c = np.maximum(0.0, (S2_pilot - (S_pilot * S_pilot) / n_eff) / denom)
    var_hat = var_c.mean(axis=2)
    mu_hat = mu_c.mean(axis=2)

    s0_c = var_c.mean(axis=(0, 1))
    k = float(shrink_k)

    def _target_map(v: np.ndarray) -> np.ndarray:
        if shrink_mode == "global":
            return np.full_like(v, float(np.mean(v)))
        if shrink_mode == "3x3":
            return _box_blur_2d(v, 1)
        if shrink_mode == "5x5":
            return _box_blur_2d(v, 2)
        raise ValueError(f"Unknown shrink_mode {shrink_mode!r}. Expected global, 3x3, or 5x5.")

    if relative:
        scale = mu_hat + float(eps)
        rel_var_hat = var_hat / (scale * scale)
        s0_map = _target_map(rel_var_hat)
        s0_mean = float(np.mean(rel_var_hat))
        if (n_eff - 1.0 + k) > 0.0:
            rel_var_tilde = ((n_eff - 1.0) * rel_var_hat + k * s0_map) / (n_eff - 1.0 + k)
        else:
            rel_var_tilde = rel_var_hat
        var_tilde = rel_var_tilde * (scale * scale)
        sigma_tilde = np.sqrt(np.maximum(rel_var_tilde, 0.0)) * scale
    else:
        s0_map = _target_map(var_hat)
        s0_mean = float(np.mean(var_hat))
        if (n_eff - 1.0 + k) > 0.0:
            var_tilde = ((n_eff - 1.0) * var_hat + k * s0_map) / (n_eff - 1.0 + k)
        else:
            var_tilde = var_hat
        sigma_tilde = np.sqrt(np.maximum(var_tilde, 0.0))

    if smooth_sigma:
        if relative:
            scale = mu_hat + float(eps)
            rel_sig = sigma_tilde / scale
            sigma_tilde = _box_blur_2d(rel_sig, 1) * scale
        else:
            sigma_tilde = _box_blur_2d(sigma_tilde, 1)

    return var_tilde, sigma_tilde, mu_hat, s0_mean, var_c, s0_c


def compute_priority(sigma: np.ndarray, mu: np.ndarray, n: np.ndarray,
                     rule: str = "sigma_over_n", eps: float = EPS) -> np.ndarray:
    """Compute per-pixel sampling priority for the chosen allocation rule."""
    n_f = np.maximum(np.asarray(n, dtype=np.float64), 1.0)
    if rule == "sigma_over_n":
        return sigma / n_f
    if rule == "se":
        return sigma / np.sqrt(n_f)
    if rule == "relative":
        return sigma / ((mu + eps) * n_f)
    raise ValueError(f"Unknown rule {rule!r}")


def allocate_samples(sigma_tilde: np.ndarray, mu_hat: np.ndarray,
                     final_budget: int, floor_spp: int,
                     rule: str = "sigma_over_n",
                     alloc_mode: str = "oneshot",
                     batch_size: int = 16, batch_frac: float = 0.25,
                     eps: float = EPS, mask: np.ndarray | None = None,
                     tie_seed: int = 0) -> np.ndarray:
    """Allocate exactly ``final_budget`` rays across pixels with uniform floor >= floor_spp.

    alloc_mode='oneshot':
        n_i = floor_i + (R * w_i / sum(w)), rounded via largest-remainder method.
    alloc_mode='batch':
        Legacy iterative greedy argpartition rounds of batch_size rays.
    """
    shape = sigma_tilde.shape
    P_total = sigma_tilde.size
    if mask is not None:
        active = np.flatnonzero(np.asarray(mask, dtype=bool).ravel())
    else:
        active = np.arange(P_total, dtype=np.int64)

    P = len(active)
    n_out = np.zeros(P_total, dtype=np.int32)
    if P == 0 or final_budget <= 0:
        return n_out.reshape(shape)

    floor_eff = min(int(floor_spp), final_budget // P)
    n_act = np.full(P, floor_eff, dtype=np.int32)
    rem = int(final_budget) - int(n_act.sum())

    sig = np.asarray(sigma_tilde, dtype=np.float64).ravel()[active]
    mu = np.asarray(mu_hat, dtype=np.float64).ravel()[active]
    jitter = _pixel_tie_jitter(active, tie_seed)

    if rem > 0:
        if alloc_mode == "oneshot":
            if rule == "sigma_over_n":
                w = np.maximum(sig, 0.0)
            elif rule == "se":
                w = np.maximum(sig, 0.0) ** 2
            elif rule == "relative":
                w = np.maximum(sig, 0.0) / (mu + eps)
            else:
                raise ValueError(f"Unknown rule {rule!r}")

            w_sum = float(np.sum(w))
            if w_sum <= 0.0:
                q, r = divmod(rem, P)
                n_act += q
                if r > 0:
                    idx = np.argpartition(jitter, -r)[-r:]
                    n_act[idx] += 1
            else:
                exact = rem * (w / w_sum)
                extra = np.floor(exact).astype(np.int32)
                n_act += extra
                left = rem - int(extra.sum())
                if left > 0:
                    frac = (exact - extra) + 1e-12 * jitter
                    idx = np.argpartition(frac, -left)[-left:]
                    n_act[idx] += 1
        elif alloc_mode == "batch":
            if float(np.max(sig)) <= 0.0:
                q, r = divmod(rem, P)
                n_act += q
                if r > 0:
                    idx = np.argpartition(jitter, -r)[-r:]
                    n_act[idx] += 1
            else:
                k_batch = max(1, int(round(float(batch_frac) * P)))
                batch = max(1, int(batch_size))
                while rem >= batch:
                    take = min(k_batch, rem // batch)
                    if take >= P:
                        rounds = rem // (P * batch)
                        if rounds >= 1:
                            n_act += rounds * batch
                            rem -= rounds * P * batch
                            continue
                    prio = compute_priority(sig, mu, n_act, rule=rule, eps=eps)
                    scale_j = max(float(np.max(prio)), 1.0) * 1e-12
                    idx = np.argpartition(prio + scale_j * jitter, -take)[-take:]
                    n_act[idx] += batch
                    rem -= take * batch
                if rem > 0:
                    prio = compute_priority(sig, mu, n_act, rule=rule, eps=eps)
                    scale_j = max(float(np.max(prio)), 1.0) * 1e-12
                    idx = np.argpartition(prio + scale_j * jitter, -rem)[-rem:]
                    n_act[idx] += 1
        else:
            raise ValueError(f"Unknown alloc_mode {alloc_mode!r}. Expected 'oneshot' or 'batch'.")

    n_out[active] = n_act
    return n_out.reshape(shape)


# ---------------------------------------------------------------------------
# Public samplers
# ---------------------------------------------------------------------------

def uniform(scene_mod, avg_spp: int, seed: int, mask=None, runner: SceneRunner | None = None):
    """Uniform sampler: ``avg_spp`` rays per pixel (or masked pixels)."""
    runner = runner or SceneRunner(scene_mod)
    if mask is None:
        n_alloc = np.full((HEIGHT, WIDTH), int(avg_spp), dtype=np.int32)
    else:
        n_alloc = np.where(np.asarray(mask, dtype=bool), int(avg_spp), 0).astype(np.int32)
    S, _ = runner.render_counts(n_alloc, seed, balanced=False)
    img = S / np.maximum(n_alloc, 1)[..., None]
    return img.astype(np.float32), n_alloc


def adaptive(scene_mod, avg_spp: int, seed: int,
             rule: str = "sigma_over_n",
             alloc_mode: str = "oneshot",
             pilot_spp: int = 8,
             shrink_k: float = 2.0,
             shrink_mode: str = "5x5",
             smooth_sigma: bool = True,
             floor_spp: int | None = 2,
             floor_frac: float = 0.10,
             batch_size: int = 16,
             batch_frac: float = 0.25,
             eps: float = EPS,
             pilot_reuse: bool = False,
             mask=None,
             runner: SceneRunner | None = None,
             return_details: bool = False):
    """Two-stage adaptive sampler with separate pilot and final buffers.

    Total rays used (pilot + final) equals ``avg_spp * num_active_pixels``.
    By default (``pilot_reuse=False``), pilot samples are used ONLY to estimate
    shrunk variance and decide the allocation; the returned image comes solely
    from fresh, independent samples rendered with ``final_seed != pilot_seed``.
    """
    global bookkeeping_s, last_timing
    get_rule_metric_pair(rule)

    runner = runner or SceneRunner(scene_mod)
    if mask is None:
        active_mask = np.ones((HEIGHT, WIDTH), dtype=bool)
    else:
        active_mask = np.asarray(mask, dtype=bool)

    P = int(active_mask.sum())
    total_budget = int(avg_spp) * P
    n_pilot = min(int(pilot_spp), max(2, int(avg_spp) - 1))

    if avg_spp <= 2 or P == 0 or total_budget <= n_pilot * P:
        bookkeeping_s = 0.0
        last_timing = {"pilot_s": 0.0, "bookkeeping_s": 0.0, "final_s": 0.0}
        img, n_alloc = uniform(scene_mod, avg_spp, seed, mask=mask, runner=runner)
        if return_details:
            return img, n_alloc, {"pilot_seed": seed, "final_seed": seed, "n_pilot": n_alloc, "n_final": n_alloc}
        return img, n_alloc

    pilot_seed = int(seed)
    final_seed = int(seed) + 1_000_003

    # Stage 1: Pilot buffer
    t_p0 = time.perf_counter()
    n_pilot_arr = np.where(active_mask, n_pilot, 0).astype(np.int32)
    S_pilot, S2_pilot = runner.render_counts(n_pilot_arr, pilot_seed, balanced=False)
    pilot_s = time.perf_counter() - t_p0

    # Stage 2: Stats + shrinkage + allocation (timed as bookkeeping)
    t_book0 = time.perf_counter()
    var_tilde, sigma_tilde, mu_hat, s0, var_pilot_c, s0_c = shrunk_variance(
        S_pilot, S2_pilot, n_pilot,
        shrink_k=shrink_k,
        shrink_mode=shrink_mode,
        smooth_sigma=smooth_sigma,
        relative=(rule == "relative"),
        eps=eps,
    )
    final_budget = total_budget - int(n_pilot_arr.sum())
    eff_floor = max(1, int(round(float(floor_frac) * int(avg_spp)))) if floor_spp is None else max(1, int(floor_spp))
    n_final_arr = allocate_samples(
        sigma_tilde, mu_hat,
        final_budget=final_budget,
        floor_spp=eff_floor,
        rule=rule,
        alloc_mode=alloc_mode,
        batch_size=batch_size,
        batch_frac=batch_frac,
        eps=eps,
        mask=active_mask,
        tie_seed=pilot_seed,
    )
    bookkeeping_s = time.perf_counter() - t_book0

    # Stage 3: Independent final buffer (balanced stride across threads)
    t_f0 = time.perf_counter()
    S_final, S2_final = runner.render_counts(n_final_arr, final_seed, balanced=True)
    final_img = S_final / np.maximum(n_final_arr, 1)[..., None]

    if not pilot_reuse:
        image = final_img
    else:
        pilot_img = S_pilot / np.maximum(n_pilot_arr, 1)[..., None]
        k = float(shrink_k)
        v1 = np.maximum(((n_pilot - 1.0) * var_pilot_c + k * s0_c) / (n_pilot - 1.0 + k), 1e-12)
        nf3 = n_final_arr[..., None]
        denom2 = np.maximum(nf3 - 1.0, 1.0)
        var_final_c = np.maximum(0.0, (S2_final - (S_final * S_final) / np.maximum(nf3, 1.0)) / denom2)
        v2 = np.maximum((np.maximum(nf3 - 1.0, 0.0) * var_final_c + k * s0_c) / (np.maximum(nf3 - 1.0, 0.0) + k), 1e-12)
        w1 = n_pilot_arr[..., None] / v1
        w2 = nf3 / v2
        image = (w1 * pilot_img + w2 * final_img) / np.maximum(w1 + w2, 1e-12)
    final_s = time.perf_counter() - t_f0
    last_timing = {"pilot_s": pilot_s, "bookkeeping_s": bookkeeping_s, "final_s": final_s}

    n_total = n_pilot_arr + n_final_arr
    if return_details:
        return image.astype(np.float32), n_total.astype(np.int32), {
            "pilot_seed": pilot_seed,
            "final_seed": final_seed,
            "n_pilot": n_pilot_arr,
            "n_final": n_final_arr,
            "pilot_image": (S_pilot / np.maximum(n_pilot_arr, 1)[..., None]).astype(np.float32),
            "final_image": final_img.astype(np.float32),
            "sigma_tilde": sigma_tilde,
            "s0": s0,
        }
    return image.astype(np.float32), n_total.astype(np.int32)


def load_reference_sigma(scene_name: str):
    """Load per-pixel radiance sigma and mean from reference/<scene>_stats.npz,
    using the exact same definition as noise_spread.csv."""
    stats_path = os.path.join(os.path.dirname(__file__), "..", "reference", f"{scene_name}_stats.npz")
    data = np.load(stats_path)
    sum_img = data["sum"]
    sum2_img = data["sum2"]
    spp = int(data["spp"])
    var_c = np.maximum(0.0, (sum2_img - (sum_img * sum_img) / spp) / max(spp - 1, 1))
    sigma = np.sqrt(var_c.mean(axis=2))
    mu = (sum_img / spp).mean(axis=2)
    return sigma, mu, spp, int(data["seed"])


def oracle(scene_mod, scene_name: str, avg_spp: int, seed: int,
           rule: str = "sigma_over_n",
           alloc_mode: str = "oneshot",
           floor_frac: float = 0.10,
           floor_spp: int | None = 2,
           batch_size: int = 16,
           batch_frac: float = 0.25,
           eps: float = EPS,
           mask=None,
           runner: SceneRunner | None = None):
    """Oracle adaptive sampler: allocates using per-pixel sigma from the 4096 spp reference,
    with no pilot cost, using the same allocate_samples and final render path."""
    get_rule_metric_pair(rule)
    runner = runner or SceneRunner(scene_mod)
    if mask is None:
        active_mask = np.ones((HEIGHT, WIDTH), dtype=bool)
    else:
        active_mask = np.asarray(mask, dtype=bool)

    P = int(active_mask.sum())
    total_budget = int(avg_spp) * P
    sigma_ref, mu_ref, _, _ = load_reference_sigma(scene_name)
    f_spp = max(1, int(round(float(floor_frac) * int(avg_spp)))) if floor_spp is None else int(floor_spp)

    n_alloc = allocate_samples(
        sigma_ref, mu_ref,
        final_budget=total_budget,
        floor_spp=f_spp,
        rule=rule,
        alloc_mode=alloc_mode,
        batch_size=batch_size,
        batch_frac=batch_frac,
        eps=eps,
        mask=active_mask,
        tie_seed=int(seed),
    )
    S_final, _ = runner.render_counts(n_alloc, int(seed) + 1_000_003, balanced=True)
    img = S_final / np.maximum(n_alloc, 1)[..., None]
    return img.astype(np.float32), n_alloc


def warmup_jit():
    """Warm up Numba kernels for both sphere-only and mixed-primitive scenes."""
    from scenes import s1, s5
    for mod in (s1, s5):
        r = SceneRunner(mod)
        dummy = np.zeros((HEIGHT, WIDTH), dtype=np.int32)
        dummy[0, 0] = 1
        r.render_counts(dummy, 0, balanced=True)
        r.render_counts(dummy, 0, balanced=False)
