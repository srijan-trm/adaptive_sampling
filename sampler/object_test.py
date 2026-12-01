"""Object-only budget test: the whole budget goes to non-black pixels, error is measured there.

Answers whether the adaptive gain on the control scene (S4) comes from freeing rays off the black sky.
Writes results/summary_objects.csv.
"""

import os
import sys
import time
import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from sampler.samplers import uniform, adaptive
from scenes import s1, s2, s3, s4

SCENES = {"s1": s1, "s2": s2, "s3": s3, "s4": s4}
BUDGETS = [64, 256, 1024]
SEEDS = [11, 22, 33, 44, 55]
METHODS = {
    "uniform": lambda sc, b, s, m: uniform(sc, b, s, mask=m),
    "safe_abs": lambda sc, b, s, m: adaptive(sc, b, s, safe=True, relative=False, mask=m),
}

uniform(s1, 1, 0); adaptive(s1, 2, 0, safe=True)  # JIT warm-up
rows = []
for name, mod in SCENES.items():
    ref = (np.load(f"reference/{name}_ref_a.npy") + np.load(f"reference/{name}_ref_b.npy")) / 2
    mask = ref.mean(2) > 0.01
    for b in BUDGETS:
        r = {"scene": name, "budget": b, "object_pixels": int(mask.sum())}
        for meth, fn in METHODS.items():
            e, t = [], []
            for seed in SEEDS:
                t0 = time.perf_counter()
                img, n = fn(mod, b, seed, mask)
                t.append(time.perf_counter() - t0)
                e.append(float(np.sqrt(np.mean((img[mask] - ref[mask]) ** 2))))
            r[meth] = np.mean(e); r[meth + "_s"] = np.median(t)
        r["reduction_%"] = round(100 * (1 - r["safe_abs"] / r["uniform"]), 1)
        rows.append(r)
        print(f"{name} {b:5d}  uniform {r['uniform']:.4f}  safe_abs {r['safe_abs']:.4f}  reduction {r['reduction_%']}%", flush=True)
pd.DataFrame(rows).to_csv("results/summary_objects.csv", index=False)
print("wrote results/summary_objects.csv")
