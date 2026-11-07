"""
04_figures.py -- every figure in the post, straight from the saved results JSON.

  images/hero_latency_vs_sparsity.png   MLP block, batch 1, 1 thread, four implementations
  images/all_blocks.png                 MLP / attention / conv x batch 1, 8 (1 thread)
  images/csr_crossover.png              where (if ever) CSR beats dense, by size and batch
  images/accuracy_vs_latency.png        accuracy vs sparsity, and accuracy vs latency
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES, IMG = os.path.join(HERE, "..", "results"), os.path.join(HERE, "..", "images")

# Okabe-Ito palette on a dark background
BG, FG, GRID = "#121212", "#E8E8E8", "#2A2A2A"
C = {"dense_mask": "#56B4E9", "nm_mask": "#F0E442", "csr": "#D55E00",
     "structured": "#009E73", "theory": "#9A9A9A"}
LABEL = {"dense_mask": "Unstructured mask (dense kernel)",
         "nm_mask": "N:M mask, incl. 2:4 (dense kernel)",
         "csr": "Unstructured, CSR sparse kernel",
         "structured": "Structured pruning (smaller dense)"}
SPARSITY_TICKS = [0, .5, .8, .9, .95, .98, .99]

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "axes.edgecolor": "#555555", "axes.labelcolor": FG, "text.color": FG,
    "xtick.color": FG, "ytick.color": FG, "grid.color": GRID,
    "font.size": 11, "axes.titleweight": "bold", "legend.frameon": False,
})


def sparsity_axis(ax):
    """x = fraction of weights KEPT on a log scale, labelled as sparsity."""
    ax.set_xscale("log")
    ax.set_xlim(1.15, 0.0085)                                  # 0% sparsity on the left
    ax.set_xticks([1 - s for s in SPARSITY_TICKS])
    ax.set_xticklabels([f"{s:.0%}" for s in SPARSITY_TICKS])
    ax.minorticks_off()
    ax.set_xlabel("Sparsity (fraction of weights removed)")


def speedup_axis(ax, lo=0.05, hi=128):
    ax.set_yscale("log", base=2)
    ax.set_ylim(lo, hi)
    ticks = [t for t in [1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 2, 4, 8, 16, 32, 64, 128] if lo <= t <= hi]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:g}x" if t >= 1 else f"1/{1 / t:g}x" for t in ticks])
    ax.axhline(1, color="#777777", lw=1)
    ax.grid(True, which="major", lw=0.6)


def plot_panel(ax, rows, legend=False, label_24=True, ylo=0.05):
    s = np.linspace(0, 0.99, 200)
    ax.plot(1 - s, 1 / (1 - s), "--", color=C["theory"], lw=1.5,
            label="Theory: 1 / (1 - sparsity)")
    for impl in ("dense_mask", "nm_mask", "csr", "structured"):
        r = sorted([r for r in rows if r["impl"] == impl], key=lambda r: r["sparsity"])
        if impl == "structured":   # head pruning bottoms out at 1 head: keep one point per x
            seen, uniq = set(), []
            for v in r:
                if round(v["sparsity"], 4) not in seen:
                    seen.add(round(v["sparsity"], 4)); uniq.append(v)
            r = uniq
        if impl == "nm_mask":                 # N:M points need the dense 0% anchor too
            r = [x for x in rows if x["impl"] == "dense_mask" and x["target_sparsity"] == 0] + r
        x = np.array([1 - v["sparsity"] for v in r])
        y = np.array([v["speedup"] for v in r])
        lo = np.array([v["speedup_lo"] for v in r])
        hi = np.array([v["speedup_hi"] for v in r])
        ax.fill_between(x, lo, hi, color=C[impl], alpha=0.25, lw=0)
        ax.plot(x, y, "o-", color=C[impl], lw=2.2, ms=4.5, label=LABEL[impl])
        if impl == "nm_mask" and label_24:
            two_four = [v for v in r if v.get("nm") == [2, 4]][0]
            ax.annotate("2:4", (1 - two_four["sparsity"], two_four["speedup"]),
                        xytext=(0, -16), textcoords="offset points", ha="center",
                        color=C[impl], fontsize=10, fontweight="bold")   # below: clear of the green line
    sparsity_axis(ax)
    speedup_axis(ax, lo=ylo)
    if legend:
        ax.legend(loc="upper left", fontsize=9.5)


def hero():
    d = json.load(open(os.path.join(RES, "latency_sweep.json")))
    rows = [r for r in d["rows"] if r["block"] == "mlp" and r["batch"] == 1 and r["threads"] == 1]
    fig, ax = plt.subplots(figsize=(9, 5.6))
    plot_panel(ax, rows, legend=True)
    ax.set_ylabel("Speedup vs. dense (log scale)")
    ax.set_title("Transformer MLP block (768 -> 3072 -> 768), batch 1, 1 CPU thread", fontsize=12)
    fig.text(0.99, 0.01, d["env"]["cpu"] + f" | torch {d['env']['torch']} | median of 30 trials, "
             "95% bootstrap CI", ha="right", fontsize=8, color="#999999")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(os.path.join(IMG, "hero_latency_vs_sparsity.png"), dpi=170)
    plt.close(fig)


def all_blocks():
    d = json.load(open(os.path.join(RES, "latency_sweep.json")))
    titles = {"mlp": "MLP block", "attention": "Attention block", "conv": "3x3 conv (64->64, 56x56)"}
    plt.rcParams.update({"font.size": 12.5})                     # legible at phone width
    fig, axes = plt.subplots(3, 2, figsize=(10.5, 12.5), sharex=True)
    for i, block in enumerate(("mlp", "attention", "conv")):
        for j, batch in enumerate((1, 8)):
            rows = [r for r in d["rows"] if r["block"] == block and r["batch"] == batch
                    and r["threads"] == 1 and r["impl"] != "im2col_dense"]
            ax = axes[i, j]
            plot_panel(ax, rows, legend=False, label_24=False, ylo=1 / 32)   # legend names 2:4; 1/32 keeps the conv CSR 0% point in view
            ax.set_title(f"{titles[block]}, batch {batch}", fontsize=13)
            if j == 0:
                ax.set_ylabel("Speedup vs. dense")
            if i < 2:
                ax.set_xlabel("")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=11.5,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.935))
    fig.savefig(os.path.join(IMG, "all_blocks.png"), dpi=150)
    plt.close(fig)
    plt.rcParams.update({"font.size": 11})


def crossover():
    d = json.load(open(os.path.join(RES, "csr_crossover.json")))
    sizes = sorted({s["n"] for s in d["summary"]})
    batches = sorted({s["batch"] for s in d["summary"]})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, impl, name in zip(axes, ("torch_csr", "scipy_csr"), ("PyTorch CSR (default int64 indices)", "SciPy CSR (int32 indices)")):
        grid = np.full((len(sizes), len(batches)), np.nan)
        for s in d["summary"]:
            if s["impl"] == impl and s["threads"] == 1:
                grid[sizes.index(s["n"]), batches.index(s["batch"])] = (
                    s["crossover"] if s["crossover"] is not None else np.nan)
        im = ax.imshow(grid, cmap="viridis_r", vmin=0.5, vmax=1.0, aspect="auto")
        for a in range(len(sizes)):
            for b in range(len(batches)):
                v = grid[a, b]
                txt = "never" if np.isnan(v) else (f"<={v:.0%}" if v <= 0.5 else f"{v:.0%}")
                ax.text(b, a, txt, ha="center", va="center", fontsize=12.5, fontweight="bold",
                        color="black" if (not np.isnan(v) and v < 0.85) else "white")
        ax.set_xticks(range(len(batches)), [str(b) for b in batches])
        if ax is axes[0]:
            ax.set_yticks(range(len(sizes)), [f"{n}x{n}" for n in sizes])
        else:
            ax.tick_params(axis="y", left=False, labelleft=False)
        ax.set_xlabel("Batch size (columns of X)")
        ax.set_title(name, fontsize=12)
    axes[0].set_ylabel("Weight matrix")
    cb = fig.colorbar(im, ax=axes, label="Sparsity where CSR starts beating dense", shrink=0.9)
    cb.set_ticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0], labels=["50%", "60%", "70%", "80%", "90%", "100%"])
    fig.savefig(os.path.join(IMG, "csr_crossover.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def accuracy_latency():
    d = json.load(open(os.path.join(RES, "accuracy_vs_sparsity.json")))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6))
    colors = {"unstructured": C["dense_mask"], "structured": C["structured"]}
    for method in ("unstructured", "structured"):
        rs = [r for r in d["rows"] if r["method"] == method]
        targets = sorted({r["target"] for r in rs})
        x = [np.mean([r["removed"] for r in rs if r["target"] == t]) for t in targets]
        acc = np.array([[r["acc"] for r in rs if r["target"] == t] for t in targets])
        a1.errorbar([1 - v for v in x], acc.mean(1), yerr=acc.std(1), fmt="o-", capsize=3,
                    color=colors[method], lw=2, label=f"{method} pruning (+2 epoch fine-tune)")
    sparsity_axis(a1)
    a1.set_xlim(1.15, 0.0055)                     # structured 99% removes 99.3% of weights
    a1.set_ylabel("Test accuracy (mean +/- std, 3 seeds)")
    a1.set_title("What sparsity costs you", fontsize=11)
    a1.grid(True, lw=0.6)
    a1.legend(fontsize=9, loc="lower left")

    acc0 = {(r["method"], r["target"]): [] for r in d["rows"]}
    for r in d["rows"]:
        acc0[(r["method"], r["target"])].append(r["acc"])
    styles = {("unstructured", "dense"): C["dense_mask"], ("unstructured", "csr"): C["csr"],
              ("structured", "dense"): C["structured"]}
    for (method, impl), col in styles.items():
        pts = sorted([p for p in d["latency"] if p["method"] == method and p["impl"] == impl
                      and p["batch"] == 1], key=lambda p: p["target"])
        lat = [p["latency_ms"] for p in pts]
        acc = [np.mean(acc0[(method, p["target"])]) for p in pts]
        a2.plot(lat, acc, "o-", color=col, lw=2, label=pts[0]["label"])
        for p, xv, yv in zip(pts, lat, acc):
            spd = [q for q in d["latency"] if q["method"] == method and q["impl"] == impl
                   and q["batch"] == 1 and q["target"] == p["target"]][0]["speedup"]
            if (method, impl, p["target"]) == ("structured", "dense", 0.9):
                a2.annotate(f"structured, {p['removed']:.0%} removed:\n{yv:.1%} acc, {spd:.0f}x faster",
                            (xv, yv), xytext=(0.019, 0.512), textcoords="data", fontsize=8.5, va="top",
                            color=col, arrowprops=dict(arrowstyle="->", color=col, lw=1))
            if (method, impl, p["target"]) == ("unstructured", "csr", 0.99):
                a2.annotate(f"CSR, 99% removed:\n{yv:.1%} acc, {spd:.0f}x faster",
                            (xv, yv), xytext=(0.032, 0.296), textcoords="data", fontsize=8.5,
                            color=col, arrowprops=dict(arrowstyle="->", color=col, lw=1))
    a2.annotate("mask: same latency\nat every sparsity", (0.86, 0.435), xytext=(1.6, 0.435),
                textcoords="data", fontsize=8.5, color=C["dense_mask"], va="center",
                arrowprops=dict(arrowstyle="->", color=C["dense_mask"], lw=1))
    a2.set_ylim(0.285, 0.515)
    a2.set_xscale("log")
    a2.set_xlabel("Latency per image, batch 1, 1 thread (ms, log scale)")
    a2.set_ylabel("Test accuracy")
    a2.set_title("What sparsity buys you (up and to the LEFT is better)", fontsize=11)
    a2.grid(True, lw=0.6)
    a2.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    os.makedirs(os.path.join(RES, "superseded"), exist_ok=True)
    fig.savefig(os.path.join(RES, "superseded", "accuracy_vs_latency_v3_mlp_cifar.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    # The hero figure is produced by blog_walkthrough.py (the code shown in the post).
    for name, f, src in (("all_blocks", all_blocks, "latency_sweep.json"),
                         ("crossover", crossover, "csr_crossover.json"),
                         ("accuracy", accuracy_latency, "accuracy_vs_sparsity.json")):
        if os.path.exists(os.path.join(RES, src)):
            f()
            print("wrote", name)
