"""
01_latency_sweep.py -- latency vs sparsity for three blocks x four implementations.

Blocks : MLP (768 -> 3072 -> 768), self-attention (d=768, 12 heads, seq 128),
         3x3 conv (64 -> 64 channels, 56x56)
Impls  : dense_mask, nm_mask (2:4, 1:4, 1:8, 1:16), csr, structured
Grid   : batch {1, 8} x threads {1, 2} x sparsity {0 ... 0.99}
Timing : bench.time_paired -> warmup 10, 30 trials interleaved with the dense
         baseline (A B / B A ...), median + paired-bootstrap 95% CI on the speedup

Writes results/latency_sweep.json (all raw samples) and prints a summary.
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from bench import env_info, pin_threads, time_fn, time_paired       # noqa: E402
from sparse_layers import BLOCKS, NM_PATTERNS, make_conv_im2col_dense  # noqa: E402

torch.manual_seed(42)
OUT = os.path.join(os.path.dirname(__file__), "..", "results")
SPARSITIES = [0.0, 0.25, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99]
BATCHES = [1, 8]
THREADS = [1, 2]
TRIALS = 30


def sanity_check():
    """CSR and dense-mask paths must compute the same function."""
    for name, make in BLOCKS.items():
        f_dense, _ = make("dense_mask", 0.9, 2)
        f_csr, _ = make("csr", 0.9, 2)
        a, b = f_dense(), f_csr()
        if name == "mlp":
            b = b.t()
        elif name == "attention":
            b = b.t()
        err = (a - b).abs().max().item()
        print(f"sanity [{name:9s}] max |dense_mask - csr| at 90% sparsity = {err:.2e}")
        assert err < 1e-3, name


def main():
    env = env_info()
    print(json.dumps(env, indent=2))
    sanity_check()

    rows = []
    with torch.inference_mode():
        for threads in THREADS:
            pin_threads(threads)
            for block, make in BLOCKS.items():
                for batch in BATCHES:
                    base_fn, _ = make("dense_mask", 0.0, batch)   # plain dense baseline
                    configs = [("dense_mask", s, None) for s in SPARSITIES]
                    configs += [("nm_mask", None, nm) for nm in NM_PATTERNS]
                    configs += [("csr", s, None) for s in SPARSITIES]
                    configs += [("structured", s, None) for s in SPARSITIES]
                    for impl, s, nm in configs:
                        fn, ach = make(impl, s if s is not None else 0.0, batch, nm=nm)
                        # Baseline and candidate are timed in interleaved trials.
                        r = time_paired(base_fn, fn, trials=TRIALS)
                        row = dict(block=block, batch=batch, threads=threads, impl=impl,
                                   target_sparsity=s, nm=nm, sparsity=ach, **r)
                        rows.append(row)
                        tag = f"{nm[0]}:{nm[1]}" if nm else f"{ach:5.1%}"
                        print(f"[t={threads} {block:9s} b={batch}] {impl:10s} {tag:>6s}  "
                              f"{r['median_ms']:8.3f} ms (dense {r['base_median_ms']:7.3f}) "
                              f"speedup {r['speedup']:5.2f}x "
                              f"[{r['speedup_lo']:.2f}, {r['speedup_hi']:.2f}]", flush=True)
                # Diagnostic for conv: how much of CSR's cost is just im2col?
                for batch in BATCHES:
                    r = time_fn(make_conv_im2col_dense(batch), trials=TRIALS)
                    rows.append(dict(block="conv", batch=batch, threads=threads,
                                     impl="im2col_dense", target_sparsity=0.0, nm=None,
                                     sparsity=0.0, **r))
                    print(f"[t={threads} conv      b={batch}] im2col+dense GEMM "
                          f"{r['median_ms']:8.3f} ms  (diagnostic)", flush=True)

    # Is 2:4 usable on CPU at all in PyTorch?
    try:
        from torch.sparse import to_sparse_semi_structured
        W = torch.randn(3072, 768).half()
        W = W * torch.tensor([1, 1, 0, 0], dtype=W.dtype).repeat(3072, 192)
        to_sparse_semi_structured(W)
        semi = "converted OK"
    except Exception as e:  # noqa: BLE001
        semi = f"{type(e).__name__}: {e}"
    print("to_sparse_semi_structured on CPU ->", semi)

    with open(os.path.join(OUT, "latency_sweep.json"), "w") as f:
        json.dump({"env": env, "semi_structured_cpu": semi, "rows": rows}, f)
    print(f"saved {len(rows)} rows")


if __name__ == "__main__":
    main()
