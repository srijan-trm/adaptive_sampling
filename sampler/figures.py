"""Person B: step 14 figures and tables, all from results/summary.csv and out/ + reference/."""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(__file__), "..")
os.chdir(ROOT)
os.makedirs("results", exist_ok=True)

df = pd.read_csv("results/summary.csv")
SCENES = ["s1", "s2", "s3", "s4"]
METHODS = ["uniform", "naive", "safe", "safe_abs"]
LABEL = {"uniform": "uniform", "naive": "naive (relative)", "safe": "safe (relative)", "safe_abs": "safe (absolute)"}
BUDGET = 256  # budget used for the image panels
g = lambda x: np.clip(x, 0, 1) ** (1 / 2.2)


def lin(name, m, b):
    return np.load(f"out/{name}_{m}_{b}.npy")


# 1. error against total rays, one plot per scene (all pixels, and non-black pixels only)
fig, ax = plt.subplots(2, 4, figsize=(16, 7), sharex=True)
for j, s in enumerate(SCENES):
    for i, col in enumerate(["rmse_mean", "rmse_objects"]):
        for m in METHODS:
            d = df[(df.scene == s) & (df.method == m)]
            ax[i, j].errorbar(d.budget, d[col], yerr=d.rmse_std if i == 0 else None, marker="o", label=LABEL[m])
        ax[i, j].set(xscale="log", yscale="log", title=f"{s.upper()}" + (" (non-black pixels)" if i else ""),
                     xlabel="rays per pixel", ylabel="RMSE vs reference")
ax[0, 0].legend()
fig.tight_layout(); fig.savefig("results/fig1_error_vs_rays.png", dpi=110); plt.close(fig)

# 2 + 3. four panels per scene (uniform, adaptive, reference, rays map) and error maps for each method
for s in SCENES:
    ref = (np.load(f"reference/{s}_ref_a.npy") + np.load(f"reference/{s}_ref_b.npy")) / 2
    u, a = lin(s, "uniform", BUDGET), lin(s, "safe_abs", BUDGET)
    n = np.load(f"out/{s}_safe_abs_{BUDGET}_samples.npy")
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.4))
    for k, (im, t) in enumerate([(g(u), "uniform"), (g(a), "adaptive (safe, absolute)"), (g(ref), "reference")]):
        ax[k].imshow(im, origin="lower"); ax[k].set_title(t)
    h = ax[3].imshow(n, origin="lower", cmap="inferno"); ax[3].set_title("rays per pixel")
    fig.colorbar(h, ax=ax[3], fraction=0.046)
    for x in ax: x.axis("off")
    fig.suptitle(f"{s.upper()} at {BUDGET} average rays per pixel"); fig.tight_layout()
    fig.savefig(f"results/fig2_{s}_panels.png", dpi=110); plt.close(fig)

    fig, ax = plt.subplots(1, 4, figsize=(16, 3.4))
    for k, m in enumerate(METHODS):
        e = np.abs(lin(s, m, BUDGET) - ref).mean(2)
        h = ax[k].imshow(e, origin="lower", cmap="magma", vmin=0, vmax=0.1)
        ax[k].set_title(f"{LABEL[m]}  RMSE {np.sqrt(np.mean((lin(s, m, BUDGET) - ref) ** 2)):.4f}"); ax[k].axis("off")
    fig.colorbar(h, ax=ax, fraction=0.012)
    fig.suptitle(f"{s.upper()} error maps at {BUDGET} rays per pixel")
    fig.savefig(f"results/fig3_{s}_errormaps.png", dpi=110, bbox_inches="tight"); plt.close(fig)

# 4. early stopping: RMSE of pixels that got no extra rays vs pixels that did
fig, ax = plt.subplots(1, 4, figsize=(16, 3.6), sharey=True)
for j, s in enumerate(SCENES):
    d = df[(df.scene == s) & (df.budget >= 64)]
    for m in ["naive", "safe", "safe_abs"]:
        dm = d[d.method == m]
        ax[j].plot(dm.budget, dm.rmse_early_stopped / dm.rmse_got_extra, marker="o", label=LABEL[m])
    ax[j].axhline(1, color="gray", lw=0.8); ax[j].set(xscale="log", title=s.upper(), xlabel="rays per pixel")
ax[0].set_ylabel("RMSE early-stopped / RMSE rest"); ax[0].legend()
fig.suptitle("Early-stopping check: above 1 means pixels that stopped early are worse")
fig.tight_layout(); fig.savefig("results/fig4_early_stopping.png", dpi=110); plt.close(fig)

# 5. timing table (seconds per image, and share spent choosing pixels)
t = df.pivot_table(index=["scene", "budget"], columns="method", values="seconds")[METHODS]
t["bookkeeping_share_safe_abs"] = (df[df.method == "safe_abs"].set_index(["scene", "budget"]).bookkeeping_s /
                                   df[df.method == "safe_abs"].set_index(["scene", "budget"]).seconds)
t.round(3).to_csv("results/table_timing.csv")

# 6. percent error reduction vs uniform, per scene and budget (all pixels and non-black pixels)
rows = []
for s in SCENES:
    for b in sorted(df.budget.unique()):
        d = df[(df.scene == s) & (df.budget == b)].set_index("method")
        r = {"scene": s, "budget": b}
        for m in METHODS[1:]:
            r[f"{m}_%"] = round(100 * (1 - d.loc[m, "rmse_mean"] / d.loc[METHODS[0], "rmse_mean"]), 1)
            r[f"{m}_objects_%"] = round(100 * (1 - d.loc[m, "rmse_objects"] / d.loc["uniform", "rmse_objects"]), 1)
        rows.append(r)
pd.DataFrame(rows).to_csv("results/table_reduction.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False)); print(t.round(3).to_string())
