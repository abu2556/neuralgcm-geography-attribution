import sys, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
df = pd.read_csv(sys.argv[1]); out = sys.argv[2]
df["Zr"] = df.Z500 / df.fe_Z500
arms = [("H", "C0", "H (Höver test)"), ("H+O", "C2", "H + learned orography"), ("H+P+O", "C3", "H + orography + positional")]
tests = [("rotate_lon", "Rotate 180°"), ("reverse_lat", "Mirror N–S")]
fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), sharex=True)
for j, (t, tl) in enumerate(tests):
    ax = axes[0, j]
    for a, c, al in arms:
        g = df[(df.test == t) & (df.arm == a)].groupby("lead_h").Zr
        ax.fill_between(g.min().index, g.min(), g.max(), color=c, alpha=0.2, lw=0)
        ax.plot(g.median().index, g.median(), color=c, lw=2, label=al)
    ax.axhline(1, color="k", lw=0.8, ls="--"); ax.text(242, 1.08, "= forecast error", fontsize=8, ha="right")
    ax.set_yscale("log"); ax.set_title(f"{tl}: Z500 generalization error ÷ forecast error", fontsize=10)
    ax.set_ylim(1e-3, 300)
    ax = axes[1, j]
    for a, c, al in arms:
        for d, g in df[(df.test == t) & (df.arm == a)].groupby("date"):
            ax.plot(g.lead_h, g.geo_excess, color=c, lw=1, alpha=0.8)
    ax.set_title(f"{tl}: excess geostrophic RMSE, 500 hPa (m/s), each of 7 dates", fontsize=10)
    ax.set_xlabel("lead time (h)"); ax.set_ylim(-5, 290)
axes[0, 1].legend(fontsize=8, loc="lower left")
fig.suptitle("NeuralGCM 2.8°: median and min–max over 7 initial dates in 2020", fontsize=11)
plt.tight_layout(); plt.savefig(out, dpi=200)
