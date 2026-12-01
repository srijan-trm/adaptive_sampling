"""Person B: run uniform / naive / safe at several budgets, 5 seeds, RMSE vs reference (step 12)."""

import csv
import os
import sys
import time
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from sampler import samplers
from sampler.samplers import uniform, adaptive
from scenes import s1, s2, s3, s4

SCENES = {"s1": s1, "s2": s2, "s3": s3, "s4": s4}
BUDGETS = [16, 64, 256, 1024]
SEEDS = [11, 22, 33, 44, 55]
METHODS = {
    "uniform": lambda sc, b, s: uniform(sc, b, s),
    "naive": lambda sc, b, s: adaptive(sc, b, s, safe=False),
    "safe": lambda sc, b, s: adaptive(sc, b, s, safe=True),
    "safe_abs": lambda sc, b, s: adaptive(sc, b, s, safe=True, relative=False),
}
DEFAULT = ["uniform", "naive", "safe", "safe_abs"]

rmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))


def main(scenes, budgets, methods):
    uniform(s1, 1, 0); adaptive(s1, 2, 0, safe=True)  # JIT warm-up, keeps it out of the timings
    os.makedirs("out", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    if methods != DEFAULT:
        path = "results/summary_" + "_".join(methods) + ".csv"
    else:
        path = "results/summary.csv" if len(scenes) == len(SCENES) else "results/summary_partial.csv"
    done = set()
    if os.path.exists(path):  # resume after a crash: skip rows already written
        old = csv.DictReader(open(path))
        done = {(r["scene"], int(r["budget"]), r["method"]) for r in old}
    for name in scenes:
        ref = (np.load(f"reference/{name}_ref_a.npy") + np.load(f"reference/{name}_ref_b.npy")) / 2
        obj = ref.mean(2) > 0.01  # non-black pixels: the sky has no noise and flatters every method
        for b in budgets:
            for meth in methods:
                if (name, b, meth) in done:
                    continue
                fn = METHODS[meth]
                tot, early, rest, noisy, onobj, secs, book = [], [], [], [], [], [], []
                for i, seed in enumerate(SEEDS):
                    t0 = time.perf_counter()
                    img, n = fn(SCENES[name], b, seed)
                    secs.append(time.perf_counter() - t0)
                    book.append(samplers.bookkeeping_s if meth != "uniform" else 0.0)
                    if i == 0:  # contract files: first seed only
                        np.save(f"out/{name}_{meth}_{b}.npy", img)
                        np.save(f"out/{name}_{meth}_{b}_samples.npy", n)
                    tot.append(rmse(img, ref))
                    onobj.append(rmse(img[obj], ref[obj]))
                    if meth != "uniform":
                        stop = n <= n.min()  # never got extra rays after the first batch
                        top = n >= np.quantile(n, 0.9)
                        early.append(rmse(img[stop], ref[stop]) if stop.any() else np.nan)
                        rest.append(rmse(img[~stop], ref[~stop]) if (~stop).any() else np.nan)
                        noisy.append(rmse(img[top], ref[top]))
                row = dict(scene=name, budget=b, method=meth,
                           rmse_mean=np.mean(tot), rmse_std=np.std(tot), rmse_objects=np.mean(onobj),
                           seconds=np.median(secs), bookkeeping_s=np.median(book),
                           rmse_early_stopped=np.nanmean(early) if early else "",
                           rmse_got_extra=np.nanmean(rest) if rest else "",
                           rmse_noisiest10=np.mean(noisy) if noisy else "")
                new = not os.path.exists(path)
                with open(path, "a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(row))
                    if new:
                        w.writeheader()
                    w.writerow(row)
                print(f"{name} {b:5d} {meth:8s} RMSE {row['rmse_mean']:.4f} +- {row['rmse_std']:.4f}", flush=True)
    print("wrote", path)


if __name__ == "__main__":
    main(sys.argv[1].split(",") if len(sys.argv) > 1 else list(SCENES),
         [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else BUDGETS,
         sys.argv[3].split(",") if len(sys.argv) > 3 else DEFAULT)
