"""
05_field_checks.py -- the traps practitioners hit after the main sweep.

Added in the Nov 2026 revision. Runs on a second machine (Benjy's Windows laptop),
so it also doubles as a cross-hardware check of the headline result.

  A. torch.nn.utils.prune, the tool most tutorials use: size and speed before and
     after prune.remove().
  B. Bytes on disk: what a mask, CSR (int64 / int32 indices) and gzip actually store.
  C. Amdahl's law: one GPT-2-small-shaped layer generating one token. How much of a
     10x faster MLP survives at the layer level?
  D. Second machine: the hero sweep's key rows, plus int32 CSR indices and int8
     dynamic quantization (the usual "what else can I do on a CPU?" answer).

Usage:  python code/05_field_checks.py            # full run, ~5-10 min
        python code/05_field_checks.py --quick    # fewer trials, ~2 min
Output: results/05_field_checks.txt (stdout), results/field_checks.json
"""
import argparse
import gzip
import io
import json
import os
import platform
import sys
import time
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import prune

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench import env_info, pin_threads, time_paired  # noqa: E402
from sparse_layers import nm_mask, unstructured_mask  # noqa: E402

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="10 short trials instead of 60")
args = ap.parse_args()
TRIALS = 10 if args.quick else 60          # more trials than the VM runs: a laptop is noisier
MIN_TRIAL_S = 0.005 if args.quick else 0.02  # longer trials average out OS preemption
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = {"trials": TRIALS, "min_trial_s": MIN_TRIAL_S, "quick": args.quick}

D, H = 768, 3072           # BERT-base / GPT-2-small MLP
HEADS, CACHE = 12, 128     # one new token attending to 128 cached tokens


def machine_load():
    try:
        import psutil
        return f"{psutil.cpu_percent(interval=1.0):.0f}%"
    except ImportError:
        return "n/a"


def raise_priority():
    """Ask the OS to schedule this benchmark ahead of normal-priority jobs."""
    try:
        import psutil
        p = psutil.Process()
        if platform.system() == "Windows":
            p.nice(psutil.ABOVE_NORMAL_PRIORITY_CLASS)
        return True
    except Exception:
        return False


def mb(nbytes):
    return nbytes / 1e6


def state_dict_bytes(module):
    buf = io.BytesIO()
    torch.save(module.state_dict(), buf)
    return len(buf.getvalue())


def gzip_bytes(module):
    buf = io.BytesIO()
    torch.save(module.state_dict(), buf)
    return len(gzip.compress(buf.getvalue(), compresslevel=6, mtime=0))


def show(label, r):
    print(f"  {label:44s} {r['median_ms']:7.3f} ms (dense {r['base_median_ms']:.3f})  "
          f"speedup {r['speedup']:5.2f}x  [95% CI {r['speedup_lo']:.2f}, {r['speedup_hi']:.2f}]")


def mlp_module(seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(D, H), nn.GELU(), nn.Linear(H, D)).eval()


env = env_info()
env["priority_raised"] = raise_priority()
env["machine_load_at_start"] = machine_load()
OUT["env"] = env
print(json.dumps(env, indent=2))
pin_threads(1)
t_start = time.time()

# ------------------------------------------------------------------ A. prune hooks
print("\n=== A. torch.nn.utils.prune at 90% sparsity (MLP block, batch 1, 1 thread) ===")
x1 = torch.randn(1, D, generator=torch.Generator().manual_seed(1))
dense, hooked, removed = mlp_module(), mlp_module(), mlp_module()
for lin in (hooked[0], hooked[2]):
    prune.l1_unstructured(lin, "weight", amount=0.9)          # what the tutorial does
for lin in (removed[0], removed[2]):
    prune.l1_unstructured(lin, "weight", amount=0.9)
    prune.remove(lin, "weight")                               # bake the zeros in
size_dense, size_hooked, size_removed = map(state_dict_bytes, (dense, hooked, removed))
keys = sorted(hooked[0].state_dict().keys())
n_zero = sum((l.weight == 0).sum().item() for l in (removed[0], removed[2]))
n_total = sum(l.weight.numel() for l in (removed[0], removed[2]))
with torch.inference_mode():
    r_hooked = time_paired(lambda: dense(x1), lambda: hooked(x1), trials=TRIALS, min_trial_s=MIN_TRIAL_S)
    r_removed = time_paired(lambda: dense(x1), lambda: removed(x1), trials=TRIALS, min_trial_s=MIN_TRIAL_S)
print(f"  state_dict keys of a pruned Linear: {keys}")
print(f"  saved size: dense {mb(size_dense):.1f} MB | pruned (hooks on) {mb(size_hooked):.1f} MB "
      f"| after prune.remove {mb(size_removed):.1f} MB")
print(f"  weights that are exactly zero after prune.remove: {n_zero / n_total:.1%}")
show("pruned, hooks on (as the tutorial leaves it)", r_hooked)
show("pruned, after prune.remove()", r_removed)
OUT["A"] = {"size_dense_mb": mb(size_dense), "size_hooked_mb": mb(size_hooked),
            "size_removed_mb": mb(size_removed), "hooked": r_hooked, "removed": r_removed}

# ------------------------------------------------------------------ B. bytes on disk
print("\n=== B. What each format stores for the MLP's two weight matrices ===")
g = torch.Generator().manual_seed(0)
W1 = torch.randn(H, D, generator=g) / D ** 0.5
W2 = torch.randn(D, H, generator=g) / H ** 0.5
dense_bytes = (W1.numel() + W2.numel()) * 4
print(f"  dense float32: {mb(dense_bytes):.1f} MB  (4 bytes per weight, zeros included)")
print("  CSR break-even for SIZE: int64 indices at 66.7% sparsity (12 bytes per kept weight), "
      "int32 indices at 50.0% (8 bytes)")
print(f"  {'sparsity':>8s} {'mask (raw)':>11s} {'mask+gzip':>10s} {'CSR int64':>10s} {'CSR int32':>10s}")
OUT["B"] = []
for s in [0.5, 0.7, 0.9, 0.99]:
    Ws = [W * unstructured_mask(W, s) for W in (W1, W2)]
    lin = nn.Module()
    lin.w1, lin.w2 = nn.Parameter(Ws[0], requires_grad=False), nn.Parameter(Ws[1], requires_grad=False)
    raw, gz = state_dict_bytes(lin), gzip_bytes(lin)
    nnz = sum(int((W != 0).sum()) for W in Ws)
    rows = W1.shape[0] + W2.shape[0] + 2
    csr64, csr32 = nnz * (4 + 8) + rows * 8, nnz * (4 + 4) + rows * 4
    print(f"  {s:8.0%} {mb(raw):8.1f} MB {mb(gz):7.1f} MB {mb(csr64):7.1f} MB {mb(csr32):7.1f} MB")
    OUT["B"].append({"sparsity": s, "mask_raw_mb": mb(raw), "mask_gzip_mb": mb(gz),
                     "csr64_mb": mb(csr64), "csr32_mb": mb(csr32)})

# ------------------------------------------------------------------ C. Amdahl
print(f"\n=== C. One GPT-2-small layer, one new token, {CACHE}-token cache (1 thread) ===")


def make_layer(keep_frac=1.0, seed=0):
    """Pre-LayerNorm decoder layer for ONE new token with a static KV cache."""
    g = torch.Generator().manual_seed(seed)
    dh = D // HEADS
    Wqkv = torch.randn(3 * D, D, generator=g) / D ** 0.5
    Wo = torch.randn(D, D, generator=g) / D ** 0.5
    W1 = torch.randn(H, D, generator=g) / D ** 0.5
    W2 = torch.randn(D, H, generator=g) / H ** 0.5
    h = max(1, round(H * keep_frac))
    keep = W1.norm(dim=1).topk(h).indices.sort().values      # structured: whole units
    W1, W2 = W1[keep].contiguous(), W2[:, keep].contiguous()
    Kc = torch.randn(1, HEADS, CACHE + 1, dh, generator=g)
    Vc = torch.randn(1, HEADS, CACHE + 1, dh, generator=g)
    x = torch.randn(1, D, generator=g)
    ones, zeros = torch.ones(D), torch.zeros(D)

    def mlp(hh):
        return F.linear(F.gelu(F.linear(hh, W1)), W2)

    def layer():
        hh = F.layer_norm(x, (D,), ones, zeros)
        q, k, v = F.linear(hh, Wqkv).view(3, HEADS, dh)
        Kc[0, :, -1], Vc[0, :, -1] = k, v                      # write the new token's K, V
        a = F.scaled_dot_product_attention(q.view(1, HEADS, 1, dh), Kc, Vc)
        y = x + F.linear(a.reshape(1, D), Wo)
        return y + mlp(F.layer_norm(y, (D,), ones, zeros))

    h0 = F.layer_norm(x, (D,), ones, zeros)
    return layer, (lambda: mlp(h0))


OUT["C"] = {}
with torch.inference_mode():
    layer_dense, mlp_dense = make_layer(1.0)
    r_share = time_paired(layer_dense, mlp_dense, trials=TRIALS, min_trial_s=MIN_TRIAL_S)
    share = 1 / r_share["speedup"]
    print(f"  dense layer {r_share['base_median_ms']:.3f} ms, its MLP alone "
          f"{r_share['median_ms']:.3f} ms -> MLP = {share:.0%} of the layer's time")
    OUT["C"]["mlp_share"] = share
    OUT["C"]["share_run"] = r_share
    for keep in (0.5, 0.1):
        layer_p, mlp_p = make_layer(keep)
        r_mlp = time_paired(mlp_dense, mlp_p, trials=TRIALS, min_trial_s=MIN_TRIAL_S)
        r_layer = time_paired(layer_dense, layer_p, trials=TRIALS, min_trial_s=MIN_TRIAL_S)
        amdahl = 1 / ((1 - share) + share / r_mlp["speedup"])
        print(f"  MLP pruned {1 - keep:.0%} (structured): MLP {r_mlp['speedup']:.2f}x faster, "
              f"whole layer {r_layer['speedup']:.2f}x [95% CI {r_layer['speedup_lo']:.2f}, "
              f"{r_layer['speedup_hi']:.2f}]  (Amdahl predicts {amdahl:.2f}x)")
        OUT["C"][f"prune_{1 - keep:.2f}"] = {"mlp": r_mlp, "layer": r_layer, "amdahl": amdahl}

# Weight budget of a full GPT-2-small decode step (counts, not timings).
n_mlp, n_attn, n_head = 12 * 2 * D * H, 12 * 4 * D * D, D * 50257
frac = n_mlp / (n_mlp + n_attn + n_head)
print(f"  full GPT-2 small: MLP weights {n_mlp / 1e6:.1f}M of {(n_mlp + n_attn + n_head) / 1e6:.1f}M "
      f"read per token ({frac:.0%}); the {n_head / 1e6:.1f}M-weight output layer reads every token too")
print(f"  -> if per-token time tracks bytes read, deleting the MLPs ENTIRELY caps the speedup at "
      f"{1 / (1 - frac):.2f}x (estimate, not timed)")
OUT["C"]["gpt2_mlp_weight_frac"] = frac

# ------------------------------------------------------------------ D. second machine
print("\n=== D. Second machine: MLP block, batch 1, 1 thread ===")
OUT["D"] = {}
with torch.inference_mode():
    xT = x1.t().contiguous()
    base = lambda: F.linear(F.gelu(F.linear(x1, W1)), W2)

    def run(label, fn):
        r = time_paired(base, fn, trials=TRIALS, min_trial_s=MIN_TRIAL_S)
        show(label, r)
        OUT["D"][label] = r

    for s in (0.5, 0.9, 0.99):
        m1, m2 = W1 * unstructured_mask(W1, s), W2 * unstructured_mask(W2, s)
        run(f"mask {s:.0%}", lambda m1=m1, m2=m2: F.linear(F.gelu(F.linear(x1, m1)), m2))
    n1, n2 = W1 * nm_mask(W1, 2, 4), W2 * nm_mask(W2, 2, 4)
    run("2:4 mask 50%", lambda: F.linear(F.gelu(F.linear(x1, n1)), n2))
    for s in (0.5, 0.7, 0.9, 0.99):
        m1, m2 = W1 * unstructured_mask(W1, s), W2 * unstructured_mask(W2, s)
        c1, c2 = m1.to_sparse_csr(), m2.to_sparse_csr()
        run(f"CSR int64 indices {s:.0%}",
            lambda c1=c1, c2=c2: torch.sparse.mm(c2, F.gelu(torch.sparse.mm(c1, xT))))
        # torch.sparse docs: "If you want to use MKL-enabled matrix operations, use torch.int32"
        i1 = torch.sparse_csr_tensor(c1.crow_indices().int(), c1.col_indices().int(),
                                     c1.values(), size=c1.shape)
        i2 = torch.sparse_csr_tensor(c2.crow_indices().int(), c2.col_indices().int(),
                                     c2.values(), size=c2.shape)
        run(f"CSR int32 indices {s:.0%}",
            lambda i1=i1, i2=i2: torch.sparse.mm(i2, F.gelu(torch.sparse.mm(i1, xT))))
    for s in (0.5, 0.9, 0.99):
        h = max(1, round(H * (1 - s)))
        keep = W1.norm(dim=1).topk(h).indices.sort().values
        s1, s2 = W1[keep].contiguous(), W2[:, keep].contiguous()
        run(f"structured {s:.0%}", lambda s1=s1, s2=s2: F.linear(F.gelu(F.linear(x1, s1)), s2))
    from torch.ao.quantization import quantize_dynamic
    fp32 = nn.Sequential(nn.Linear(D, H, bias=False), nn.GELU(), nn.Linear(H, D, bias=False)).eval()
    fp32[0].weight.data.copy_(W1); fp32[2].weight.data.copy_(W2)
    q8 = quantize_dynamic(fp32, {nn.Linear}, dtype=torch.qint8)
    r = time_paired(lambda: fp32(x1), lambda: q8(x1), trials=TRIALS, min_trial_s=MIN_TRIAL_S)
    show("int8 dynamic quantization (no pruning)", r)
    OUT["D"]["int8 dynamic quantization"] = r
    print(f"  int8 saved size: {mb(state_dict_bytes(q8)):.1f} MB vs fp32 {mb(state_dict_bytes(fp32)):.1f} MB")

OUT["machine_load_at_end"] = machine_load()
OUT["runtime_s"] = time.time() - t_start
print(f"\nmachine load at end: {OUT['machine_load_at_end']} | runtime {OUT['runtime_s']:.0f} s")
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
name = "field_checks_quick.json" if args.quick else "field_checks.json"
with open(os.path.join(ROOT, "results", name), "w") as f:
    json.dump(OUT, f, indent=1)
print("FIELD_CHECKS_DONE")
