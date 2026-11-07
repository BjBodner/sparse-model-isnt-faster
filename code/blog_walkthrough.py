# ---- 1. A tiny timing harness that does not lie --------------------------
import gc, os, time
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.manual_seed(42)
CORES = (sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity")
         else list(range(os.cpu_count())))

def pin_threads(n):
    """Give PyTorch exactly n threads, and pin to n cores where the OS allows it."""
    torch.set_num_threads(n)
    try:
        if hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, set(CORES[:n]))          # Linux
        else:
            import psutil                                     # Windows: pip install psutil
            psutil.Process().cpu_affinity(CORES[:n])
    except Exception:
        pass                                                  # macOS: threads only

def calibrate(fn, min_trial_s=0.005):
    """How many calls make one trial >= 5 ms (so the timer isn't the bottleneck)."""
    reps = 1
    while True:
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        if time.perf_counter() - t0 >= min_trial_s:
            return reps
        reps *= 2

def one_trial(fn, reps):
    t0 = time.perf_counter_ns()
    for _ in range(reps):
        fn()
    return (time.perf_counter_ns() - t0) / reps / 1e6          # ms per call

def time_paired(fn_base, fn, warmup=10, trials=30, n_boot=2000, seed=0):
    """Time baseline and candidate in interleaved trials (AB, BA, AB, ...),
    so slow machine drift hits both equally. Returns medians + speedup CI."""
    for _ in range(warmup):
        fn_base(); fn()
    ra, rb = calibrate(fn_base), calibrate(fn)
    gc.disable()                                  # no GC pauses inside a trial
    try:
        a, b = [], []
        for i in range(trials):
            if i % 2 == 0:
                a.append(one_trial(fn_base, ra)); b.append(one_trial(fn, rb))
            else:
                b.append(one_trial(fn, rb)); a.append(one_trial(fn_base, ra))
    finally:
        gc.enable()
    a, b = np.array(a), np.array(b)
    idx = np.random.default_rng(seed).integers(0, trials, (n_boot, trials))
    boot = np.median(a[idx], axis=1) / np.median(b[idx], axis=1)  # paired bootstrap
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return np.median(a), np.median(b), np.median(a) / np.median(b), lo, hi


# ---- 2. Two ways to choose which weights die --------------------------------
def magnitude_mask(W, sparsity):
    """Unstructured: zero out the smallest |w|, wherever they are."""
    if sparsity == 0:
        return torch.ones_like(W, dtype=torch.bool)
    k = int(round(sparsity * W.numel()))
    threshold = W.abs().flatten().kthvalue(k).values
    return W.abs() > threshold

def n_m_mask(W, n=2, m=4):
    """Semi-structured: keep the n largest of every m neighbours (2:4 = 50%)."""
    groups = W.abs().reshape(-1, m)
    keep = groups.topk(n, dim=1).indices
    mask = torch.zeros_like(groups, dtype=torch.bool).scatter_(1, keep, True)
    return mask.reshape(W.shape)


# ---- 3. One transformer MLP block, four ways ---------------------------------
D, H = 768, 3072                              # BERT-base / GPT-2-small sizes
W1 = torch.randn(H, D) / D**0.5
W2 = torch.randn(D, H) / H**0.5
x = torch.randn(1, D)                         # batch 1: one token, one request

def mlp_dense(W1, W2):
    """Dense kernels. Zeros in W1/W2 are multiplied like any other number."""
    return lambda: F.linear(F.gelu(F.linear(x, W1)), W2)

def mlp_csr(W1, W2):
    """Real sparse storage: only nonzeros + their indices (MKL sparse BLAS)."""
    W1c, W2c, xT = W1.to_sparse_csr(), W2.to_sparse_csr(), x.t().contiguous()
    return lambda: torch.sparse.mm(W2c, F.gelu(torch.sparse.mm(W1c, xT)))

def mlp_structured(sparsity):
    """Structured pruning: delete whole hidden units -> a smaller dense MLP."""
    h = max(1, round(H * (1 - sparsity)))
    keep = W1.norm(dim=1).topk(h).indices     # keep the strongest units
    return mlp_dense(W1[keep].contiguous(), W2[:, keep].contiguous()), 1 - h / H


# ---- 4. Sweep sparsity from 0% to 99% ----------------------------------------
pin_threads(1)
SPARSITIES = [0, 0.25, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99]
results = {}                                  # impl -> [(sparsity, speedup, lo, hi)]

def record(impl, s, fn):
    dense_ms, ms, speedup, lo, hi = time_paired(baseline, fn)
    results.setdefault(impl, []).append((s, speedup, lo, hi))
    print(f"{impl:10s} sparsity {s:6.1%}  {ms:6.3f} ms (dense {dense_ms:.3f})  "
          f"speedup {speedup:5.2f}x  [95% CI {lo:.2f}, {hi:.2f}]")

with torch.inference_mode():
    baseline = mlp_dense(W1, W2)
    for s in SPARSITIES:
        m1, m2 = magnitude_mask(W1, s), magnitude_mask(W2, s)
        record("mask", s, mlp_dense(W1 * m1, W2 * m2))
        record("csr", s, mlp_csr(W1 * m1, W2 * m2))
        fn, achieved = mlp_structured(s)
        record("structured", achieved, fn)
    results["n:m"] = [(0, 1.0, 1.0, 1.0)]     # 0% anchor = the dense baseline itself
    for n, m in [(2, 4), (1, 4), (1, 8), (1, 16)]:
        record("n:m", 1 - n / m,
               mlp_dense(W1 * n_m_mask(W1, n, m), W2 * n_m_mask(W2, n, m)))


# ---- 5. Can PyTorch run 2:4 natively on this CPU? -----------------------------
from torch.sparse import to_sparse_semi_structured
W = (W1 * n_m_mask(W1, 2, 4)).half()
try:
    to_sparse_semi_structured(W)
    print("2:4 semi-structured: converted")
except Exception as e:
    print(f"2:4 semi-structured on CPU -> {type(e).__name__}: {e}")


# ---- 6. The trap inside torch.nn.utils.prune ----------------------------------
import copy, io
from torch import nn
from torch.nn.utils import prune

def saved_mb(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return len(buf.getvalue()) / 1e6

dense = nn.Sequential(nn.Linear(D, H), nn.GELU(), nn.Linear(H, D)).eval()
pruned = copy.deepcopy(dense)
for layer in (pruned[0], pruned[2]):
    prune.l1_unstructured(layer, "weight", amount=0.9)    # the tutorial's one-liner
print(f"saved size: dense {saved_mb(dense):.1f} MB | pruned {saved_mb(pruned):.1f} MB")

with torch.inference_mode():
    _, _, speedup, lo, hi = time_paired(lambda: dense(x), lambda: pruned(x))
print(f"pruned, hooks still on: {speedup:.2f}x  [95% CI {lo:.2f}, {hi:.2f}]")

for layer in (pruned[0], pruned[2]):
    prune.remove(layer, "weight")                         # bake the zeros in, drop the hook
with torch.inference_mode():
    _, _, speedup, lo, hi = time_paired(lambda: dense(x), lambda: pruned(x))
print(f"after prune.remove:     {speedup:.2f}x  [95% CI {lo:.2f}, {hi:.2f}]  "
      f"saved size {saved_mb(pruned):.1f} MB")

# ---- 7. The plot -------------------------------------------------------------
plt.style.use("dark_background")
COLORS = {"mask": "#56B4E9", "n:m": "#F0E442", "csr": "#D55E00", "structured": "#009E73"}
LABELS = {"mask": "Unstructured mask (dense kernel)",
          "n:m": "N:M mask, incl. 2:4 (dense kernel)",
          "csr": "Unstructured, CSR sparse kernel",
          "structured": "Structured pruning (smaller dense)"}

fig, ax = plt.subplots(figsize=(9, 5.6), facecolor="#121212")
ax.set_facecolor("#121212")
s = np.linspace(0, 0.99, 200)
ax.plot(1 - s, 1 / (1 - s), "--", color="#9A9A9A", lw=1.5, label="Theory: 1 / (1 - sparsity)")
for impl in ["mask", "n:m", "csr", "structured"]:
    sp, spd, lo, hi = map(np.array, zip(*sorted(results[impl])))
    ax.fill_between(1 - sp, lo, hi, color=COLORS[impl], alpha=0.25, lw=0)
    ax.plot(1 - sp, spd, "o-", color=COLORS[impl], lw=2.2, ms=4.5, label=LABELS[impl])
    if impl == "n:m":
        ax.annotate("2:4", (0.5, spd[sp == 0.5][0]), xytext=(0, 12), ha="center",
                    textcoords="offset points", color=COLORS[impl], fontweight="bold")
s99, spd99 = max(results["mask"])[:2]          # the most-pruned mask point
ax.annotate(f"{s99:.0%} zeros, still {spd99:.2f}x", (1 - s99, spd99), xytext=(0.03, 0.4),
            ha="center", color=COLORS["mask"], fontsize=12, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=COLORS["mask"], lw=1.2))

ticks = [0, .5, .8, .9, .95, .98, .99]       # x axis: fraction KEPT, log scale
ax.set_xscale("log"); ax.set_xlim(1.15, 0.0085)
ax.set_xticks([1 - t for t in ticks], [f"{t:.0%}" for t in ticks]); ax.minorticks_off()
ax.set_yscale("log", base=2); ax.set_ylim(1 / 20, 128)
yt = [1 / 16, 1 / 4, 1, 4, 16, 64]
ax.set_yticks(yt, [f"{v:g}x" if v >= 1 else f"1/{1 / v:g}x" for v in yt])
ax.axhline(1, color="#777777", lw=1); ax.grid(True, color="#2A2A2A")
ax.set_xlabel("Sparsity (fraction of weights removed)")
ax.set_ylabel("Speedup vs. dense (log scale)")
ax.set_title("Transformer MLP block (768 -> 3072 -> 768), batch 1, 1 CPU thread")
ax.legend(loc="upper left", frameon=False, fontsize=9.5)
fig.tight_layout()
os.makedirs("images", exist_ok=True)
fig.savefig("images/hero_latency_vs_sparsity.png", dpi=170)
