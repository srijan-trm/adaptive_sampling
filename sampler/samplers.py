"""Person B: uniform sampler (step 9) and adaptive sampler (step 11)."""

import os
import sys
import time
import numpy as np
from numba import njit, prange, set_num_threads

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from renderer.tracer import (render_pixel_batch_nb, pack_scene, load_num_threads,
                             WIDTH, HEIGHT)

EPS = 0.02  # keeps relative error finite in dark pixels
bookkeeping_s = 0.0  # seconds the last adaptive() call spent choosing pixels (step 13)


@njit(parallel=True)
def _batch(xs, ys, n, seed, S, S2, N, aperture, focus, c, r, m, a, f):
    """Add n new rays to each listed pixel. Pixels are distinct, so no races."""
    for i in prange(xs.shape[0]):
        s, s2 = render_pixel_batch_nb(xs[i], ys[i], n, seed, WIDTH, HEIGHT,
                                      aperture, focus, c, r, m, a, f)
        S[ys[i], xs[i]] += s
        S2[ys[i], xs[i]] += s2
        N[ys[i], xs[i]] += n


class Acc:
    def __init__(self, scene_mod):
        set_num_threads(load_num_threads())
        self.scene = pack_scene(scene_mod.build_scene())
        self.ap, self.fd = float(scene_mod.APERTURE), float(scene_mod.FOCUS_DIST)
        self.S = np.zeros((HEIGHT, WIDTH, 3))
        self.S2 = np.zeros((HEIGHT, WIDTH, 3))
        self.N = np.zeros((HEIGHT, WIDTH))

    def add(self, idx, n, seed):
        ys, xs = np.divmod(np.asarray(idx, dtype=np.int64), WIDTH)
        _batch(xs, ys, n, seed, self.S, self.S2, self.N, self.ap, self.fd, *self.scene)

    def image(self):
        return self.S / np.maximum(self.N, 1)[..., None]


@njit(parallel=True)
def _err(S, S2, N, smooth, relative, eps):
    """Flat per-pixel noise estimate: std error of the mean, optionally / (mean + eps).
    Variance is averaged over channels, and over a 3x3 block when smooth."""
    H, W = N.shape
    var = np.empty((H, W))
    mu = np.empty((H, W))
    for y in prange(H):
        for x in range(W):
            n = max(N[y, x], 1.0)
            v = 0.0
            m = 0.0
            for c in range(3):
                mc = S[y, x, c] / n
                v += max(S2[y, x, c] / n - mc * mc, 0.0)
                m += mc
            var[y, x] = v / 3
            mu[y, x] = m / 3
    out = np.empty(H * W)
    for y in prange(H):
        for x in range(W):
            v = var[y, x]
            if smooth:
                v = 0.0
                for dy in range(-1, 2):
                    yy = min(max(y + dy, 0), H - 1)
                    for dx in range(-1, 2):
                        v += var[yy, min(max(x + dx, 0), W - 1)]
                v /= 9
            se = np.sqrt(v / max(N[y, x], 1.0))
            out[y * W + x] = se / (mu[y, x] + eps) if relative else se
    return out


def uniform(scene_mod, avg_spp, seed, mask=None):
    """mask: optional bool (H, W); only those pixels are sampled (object-only budget test)."""
    acc = Acc(scene_mod)
    acc.add(np.arange(WIDTH * HEIGHT) if mask is None else np.flatnonzero(mask), avg_spp, seed)
    return acc.image().astype(np.float32), acc.N.astype(np.int32)


def adaptive(scene_mod, avg_spp, seed, safe, batch=16, frac=0.10, relative=True, mask=None):
    """Same total rays as uniform. safe=True: 3x3-smoothed variance, min 32, cap 8x avg."""
    acc = Acc(scene_mod)
    pix = np.arange(WIDTH * HEIGHT) if mask is None else np.flatnonzero(mask)
    P = len(pix)
    outside = np.ones(WIDTH * HEIGHT, bool)
    outside[pix] = False
    start = min(32 if safe else 16, avg_spp)
    cap = 8 * avg_spp if safe else np.inf
    global bookkeeping_s
    bookkeeping_s = 0.0
    acc.add(pix, start, seed)
    budget, k, rnd = avg_spp * P - start * P, int(frac * P), 1
    while budget >= batch:
        t0 = time.perf_counter()
        err = _err(acc.S, acc.S2, acc.N, safe, relative, EPS)
        err[outside | (acc.N.ravel() + batch > cap)] = -1  # capped or masked-out pixels are out
        take = min(k, budget // batch)
        idx = np.argpartition(err, -take)[-take:]
        idx = idx[err[idx] >= 0]
        bookkeeping_s += time.perf_counter() - t0
        if len(idx) == 0:
            break
        acc.add(idx, batch, seed + rnd * 7919)
        budget -= len(idx) * batch
        rnd += 1
    return acc.image().astype(np.float32), acc.N.astype(np.int32)
