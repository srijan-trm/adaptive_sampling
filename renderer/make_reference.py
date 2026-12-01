"""Render two reference images per scene (different seeds) into reference/."""

import os
import sys
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from renderer.tracer import render_scene
from scenes import s1, s2, s3, s4

SPP = 10000
os.makedirs("reference", exist_ok=True)

for name, mod in [("s1", s1), ("s2", s2), ("s3", s3), ("s4", s4)]:
    a, _ = render_scene(mod, spp=SPP, seed=1001)
    b, _ = render_scene(mod, spp=SPP, seed=2002)
    np.save(f"reference/{name}_ref_a.npy", a.astype(np.float32))
    np.save(f"reference/{name}_ref_b.npy", b.astype(np.float32))
    rmse = float(np.sqrt(np.mean((a - b) ** 2)))
    print(f"{name}: mean={a.mean():.4f}  RMSE(a,b)={rmse:.5f}  ({rmse / a.mean():.2%} of mean)")
