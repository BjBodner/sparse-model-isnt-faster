"""
11_gtsrb_summary.py -- numbers and figure for the traffic-sign (GTSRB) section.

Reads results/resnet18_gtsrb_seed*.json (accuracy, GPU-trained, 3 seeds) and
results/resnet_latency.json (batch-1 CPU latency, laptop, 1 thread), prints every
number the article quotes, and draws images/gtsrb_accuracy_vs_latency.png.
Usage: python code/11_gtsrb_summary.py > results/11_gtsrb_summary.txt
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES, IMG = os.path.join(HERE, "..", "results"), os.path.join(HERE, "..", "images")
BG, FG, GRID = "#121212", "#E8E8E8", "#2A2A2A"
COL = {"unstructured": "#56B4E9", "structured": "#009E73", "control": "#BBBBBB"}
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "axes.edgecolor": "#555555", "axes.labelcolor": FG, "text.color": FG,
    "xtick.color": FG, "ytick.color": FG, "grid.color": GRID,
    "font.size": 11, "axes.titleweight": "bold", "legend.frameon": False,
})

runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(RES, "resnet18_gtsrb_seed[0-9].json")))]
print(f"=== GTSRB, ResNet-18, {len(runs)} seeds, {runs[0]['epochs']} epochs + {runs[0]['ft_epochs']}-epoch "
      f"fine-tune for every arm ===")
dense = np.array([r["dense_acc"] for r in runs]) * 100
print(f"dense (before the extra epochs): {dense.mean():.2f}% +- {dense.std():.2f}%  "
      f"(seeds: {', '.join(f'{v:.2f}' for v in dense)})")
table = {}
for method in ("control", "unstructured", "structured"):
    for level in sorted({row["level"] for r in runs for row in r["rows"] if row["method"] == method}):
        rows = [row for r in runs for row in r["rows"] if row["method"] == method and row["level"] == level]
        acc = np.array([row["acc"] for row in rows]) * 100
        pre = np.array([row["acc_before_ft"] for row in rows]) * 100
        removed = float(np.mean([row["removed"] for row in rows]))
        table[(method, level)] = (acc.mean(), acc.std(), removed, pre.mean())
        print(f"{method:12s} level {level:4.0%} removed {removed:5.1%} of weights: "
              f"{acc.mean():.2f}% +- {acc.std():.2f}% after fine-tune "
              f"(before fine-tune {pre.mean():.1f}%)")
ctrl = table[("control", 0.0)][0]
print(f"control mean {ctrl:.2f}%")
for (method, level), (m, s, removed, _) in table.items():
    if method != "control":
        print(f"  {method:12s} {level:4.0%}: {m - ctrl:+.2f} points vs control")

lat_path = os.path.join(RES, "resnet_latency.json")
if not os.path.exists(lat_path):
    print("(no resnet_latency.json yet: run code/10_resnet_latency.py on a quiet CPU)")
    raise SystemExit
lat = json.load(open(lat_path))
base_ms = float(np.median([r["base_median_ms"] for r in lat["rows"]]))
print(f"\n=== CPU latency, batch 1, 32x32, 1 thread ({lat['env']['cpu']}) ===")
print(f"dense ResNet-18: {base_ms:.1f} ms per sign (median of the paired baselines)")
speed = {}
for r in lat["rows"]:
    kind = "unstructured" if r["label"].startswith("masked") else "structured"
    level = float(r["label"].split()[1].rstrip("%")) / 100
    speed[(kind, level)] = r
    print(f"{r['label']:28s} {r['speedup']:.2f}x [95% CI {r['speedup_lo']:.2f}, {r['speedup_hi']:.2f}] "
          f"-> {base_ms / r['speedup']:.1f} ms")

# ------------------------------------------------------------------ figure
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
for method in ("unstructured", "structured"):
    keys = sorted(k for k in table if k[0] == method)
    x = [table[k][2] * 100 for k in keys]
    y = [table[k][0] for k in keys]
    e = [table[k][1] for k in keys]
    a1.errorbar(x, y, yerr=e, fmt="o-", capsize=3, lw=2, color=COL[method],
                label={"unstructured": "unstructured (zero the smallest weights)",
                       "structured": "structured (delete whole filters)"}[method])
a1.axhline(ctrl, color=COL["control"], ls="--", lw=1.2)
a1.text(26, ctrl + 0.08, "unpruned, same fine-tune", color=COL["control"], fontsize=9, va="bottom")
a1.set_xlabel("Weights removed (%)")
a1.set_ylabel("Test accuracy (%), mean +/- std, 3 seeds")
a1.set_title("What pruning costs on GTSRB", fontsize=11)
a1.grid(True, lw=0.6)
a1.legend(fontsize=9, loc="center left", bbox_to_anchor=(0.0, 0.36))

# Speedup, not milliseconds: the laptop's clock speed varied between runs, the paired ratios don't.
for method in ("unstructured", "structured"):
    keys = sorted(k for k in table if k[0] == method and k in speed)
    xs = [1.0] + [speed[k]["speedup"] for k in keys]
    ys = [ctrl] + [table[k][0] for k in keys]
    a2.plot(xs, ys, "o-", lw=2, color=COL[method],
            label={"unstructured": "unstructured mask (dense kernel)",
                   "structured": "structured (smaller dense net)"}[method])
a2.plot([1.0], [ctrl], "o", ms=9, color=COL["control"], zorder=5, label="unpruned")
a2.set_xscale("log", base=2)
a2.set_xticks([1, 1.5, 2, 3, 4], ["1x", "1.5x", "2x", "3x", "4x"])
a2.minorticks_off()
a2.set_xlim(0.85, 4.3)
a2.set_xlabel("CPU speedup vs unpruned, batch 1, 1 thread (log scale)")
a2.set_ylabel("Test accuracy (%)")
a2.set_title("What pruning buys you (up and to the RIGHT is better)", fontsize=11)
a2.grid(True, which="both", lw=0.6)
a2.legend(fontsize=9, loc="upper right")
YLO, YHI = 95.0, 98.6                  # zoomed: the interesting gaps are tenths of a point
for ax in (a1, a2):
    ax.set_ylim(YLO, YHI)
worst = min((k for k in table if k[0] == "unstructured"), key=lambda k: table[k][0])
wacc, wrem = table[worst][0], table[worst][2] * 100
a1.annotate(f"{wrem:.0f}% removed: {wacc:.1f}%\n(off the chart)", xy=(wrem, YLO), xytext=(56, 95.25),
            color=COL["unstructured"], fontsize=9, va="bottom", ha="center",
            arrowprops=dict(arrowstyle="->", color=COL["unstructured"], lw=1))
if worst in speed:
    a2.annotate(f"{wrem:.0f}% zeros: {wacc:.1f}%,\nstill {speed[worst]['speedup']:.2f}x (off the chart)",
                xy=(speed[worst]["speedup"], YLO), xytext=(1.1, 95.25), color=COL["unstructured"],
                fontsize=9, va="bottom", ha="left",
                arrowprops=dict(arrowstyle="->", color=COL["unstructured"], lw=1))
fig.tight_layout()
fig.savefig(os.path.join(IMG, "gtsrb_accuracy_vs_latency.png"), dpi=150)
print("wrote images/gtsrb_accuracy_vs_latency.png")
