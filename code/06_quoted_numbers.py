"""
06_quoted_numbers.py -- print every summary number the article quotes, in the form
it quotes it, straight from the saved JSON results (no new timing).

Added in the Nov 2026 revision so that each "range", "median" and "mean +- std"
in the prose traces to one printed line.
Usage: python code/06_quoted_numbers.py > results/06_quoted_numbers.txt
"""
import json
import os

import numpy as np

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
load = lambda name: json.load(open(os.path.join(RES, name)))


def x(v):
    return f"{v:.2f}x"


def excludes_one(r):
    return r["speedup_lo"] > 1 or r["speedup_hi"] < 1


def crossover(rows):
    """Sparsity where speedup first crosses 1.0 (log-linear interpolation), or None."""
    rows = sorted(rows, key=lambda r: r["sparsity"])
    for a, b in zip(rows, rows[1:]):
        if a["speedup"] < 1 <= b["speedup"]:
            la, lb = np.log(a["speedup"]), np.log(b["speedup"])
            return a["sparsity"] + (0 - la) / (lb - la) * (b["sparsity"] - a["sparsity"])
    return None


# ------------------------------------------------------------------ block sweep
sweep = load("latency_sweep.json")["rows"]
print("=== Block sweep (01_latency_sweep): 3 blocks x batch {1, 8} ===")
for t in (1, 2):
    masks = [r for r in sweep if r["threads"] == t and r["impl"] in ("dense_mask", "nm_mask")]
    sp = [r["speedup"] for r in masks]
    print(f"threads={t}: masks (incl. N:M) span {min(sp):.2f}x to {max(sp):.2f}x; "
          f"{sum(map(excludes_one, masks))} of {len(masks)} intervals exclude 1.0x")
    st50 = [r["speedup"] for r in sweep if r["threads"] == t and r["impl"] == "structured"
            and r["target_sparsity"] == 0.5]
    print(f"threads={t}: structured pruning at 50% gives {min(st50):.1f}x to {max(st50):.1f}x "
          f"across the {len(st50)} panels")
print("CSR break-even per panel (1 thread):")
for block in ("mlp", "attention", "conv"):
    for batch in (1, 8):
        rows = [r for r in sweep if r["threads"] == 1 and r["block"] == block
                and r["batch"] == batch and r["impl"] == "csr"]
        c = crossover(rows)
        at99 = [r for r in rows if r["target_sparsity"] == 0.99][0]["speedup"]
        print(f"  {block:9s} batch {batch}: crossover {'never' if c is None else f'{c:.0%}'}; "
              f"CSR at 99% = {x(at99)}")
conv1 = [r for r in sweep if r["threads"] == 1 and r["block"] == "conv" and r["batch"] == 1]
im2col = [r["median_ms"] for r in conv1 if r["impl"] == "im2col_dense"]
dense_conv = float(np.median([r["base_median_ms"] for r in conv1 if r["impl"] != "im2col_dense"]))
print(f"conv batch 1, 1 thread: im2col unfold + dense GEMM {np.median(im2col):.1f} ms vs the whole "
      f"dense conv {dense_conv:.1f} ms")

# ------------------------------------------------------------------ drift story
pairs = load("drift_pairs.json")
unp = sum(1 for p in pairs if p["ulo"] > 1 or p["uhi"] < 1)
par = sum(1 for p in pairs if p["plo"] > 1 or p["phi"] < 1)
print(f"\n=== Drift (masked configs, same math as dense) ===\nunpaired timing: {unp} of {len(pairs)} "
      f"'significant'; paired timing: {par} of {len(pairs)}")

# ------------------------------------------------------------------ CSR crossover map
summ = load("csr_crossover.json")["summary"]
print(f"\n=== CSR crossover map (02_csr_crossover): {len(summ)} configurations ===")
fired = [s for s in summ if s["crossover"] is not None and s["crossover"] < 0.9]
print(f"CSR beat dense below 90% sparsity in {len(fired)} of {len(summ)}")
for impl, name in (("torch_csr", "PyTorch"), ("scipy_csr", "SciPy")):
    cs = [s["crossover"] for s in summ if s["impl"] == impl and s["crossover"] is not None]
    never = sum(1 for s in summ if s["impl"] == impl and s["crossover"] is None)
    print(f"{name}: crossover {min(cs):.0%} to {max(cs):.0%}, median {np.median(cs):.0%}, never in {never}")
b1 = [s["crossover"] for s in summ if s["impl"] == "torch_csr" and s["batch"] == 1 and s["threads"] == 1]
print(f"PyTorch, batch 1, 1 thread: {min(b1):.0%} to {max(b1):.0%}")
print(f"best CSR speedup anywhere at 50% sparsity: {x(max(s['speedup_at_50'] for s in summ))}")
best90 = max(s['speedup_at_90'] for s in summ)
print(f"best CSR speedup anywhere at 90% sparsity: {x(best90)} (~{best90:.1f}x)")
big = [s for s in summ if s["impl"] == "torch_csr" and s["n"] == 4096 and s["threads"] == 1]
print("PyTorch, largest matrix (4096 x 4096), 1 thread: " + ", ".join(
    f"batch {s['batch']} {'never' if s['crossover'] is None else format(s['crossover'], '.0%')}"
    for s in sorted(big, key=lambda s: s["batch"])))
print(f"best CSR speedup anywhere at 99% sparsity: {x(max(s['speedup_at_99'] for s in summ))}")

# ------------------------------------------------------------------ accuracy
acc = load("accuracy_vs_sparsity.json")
rows = acc["rows"]
print(f"\n=== Accuracy (03_accuracy_vs_sparsity), {acc['data_source']}, mean +- std over seeds ===")
for method in ("unstructured", "structured"):
    for tgt in sorted({r["target"] for r in rows}):
        rs = [r for r in rows if r["method"] == method and r["target"] == tgt]
        a = np.array([r["acc"] for r in rs]) * 100
        print(f"{method:12s} target {tgt:4.0%} (removed {rs[0]['removed']:.0%}): "
              f"{a.mean():.1f}% +- {a.std():.1f}%  (n={len(a)} seeds)")
for r in acc["latency"]:
    if r["batch"] == 1 and r["target"] in (0.9, 0.99):
        print(f"latency b=1 {r['label']:34s} target {r['target']:.0%} (removed {r['removed']:.0%}): "
              f"{r['speedup']:.0f}x")

# ------------------------------------------------------------------ laptop timing conditions
import re as _re
cond = os.path.join(RES, "laptop_timing_conditions.txt")
if os.path.exists(cond):
    meds = [float(m) for m in _re.findall(r"median background ([\d.]+)%", open(cond, encoding="utf-8").read())]
    if meds:
        print(f"\n=== Laptop timing runs ===\nbackground CPU load during the {len(meds)} timing runs: "
              f"{min(meds):.0f}% to {max(meds):.0f}% (medians)")
