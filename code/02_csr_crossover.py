"""
02_csr_crossover.py -- pre-registered falsifier: does CSR ever beat dense below 90%?

Square weight matrix W (N x N), input X (N x batch), y = W @ X.
  N        : 512, 1024, 2048, 4096
  batch    : 1, 8, 64, 256
  sparsity : 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99
  impls    : dense (torch, MKL), torch CSR (MKL sparse), scipy CSR
  threads  : 1, 2

For every (N, batch, impl, threads) we report the crossover sparsity: the
lowest sparsity at which the sparse kernel is faster than dense (linear
interpolation of speedup = 1 between grid points).
"""
import json
import os
import sys

import numpy as np
import scipy.sparse as sp
import torch

sys.path.insert(0, os.path.dirname(__file__))
from bench import env_info, pin_threads, time_paired        # noqa: E402
from sparse_layers import unstructured_mask                   # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
SIZES = [512, 1024, 2048, 4096]
BATCHES = [1, 8, 64, 256]
SPARSITIES = [0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99]
THREADS = [1, 2]


def crossover(sparsities, speedups):
    """Lowest sparsity where speedup crosses 1.0 (None if never)."""
    prev_s, prev_v = None, None
    for s, v in zip(sparsities, speedups):
        if v >= 1.0:
            if prev_s is None:
                return s
            return prev_s + (1.0 - prev_v) * (s - prev_s) / (v - prev_v)
        prev_s, prev_v = s, v
    return None


def main():
    env = env_info()
    print(json.dumps(env, indent=2))
    rows, summary = [], []
    g = torch.Generator().manual_seed(42)
    with torch.inference_mode():
        for threads in THREADS:
            pin_threads(threads)
            for n in SIZES:
                W = torch.randn(n, n, generator=g)
                for batch in BATCHES:
                    X = torch.randn(n, batch, generator=g)
                    Xn = X.numpy()
                    dense = lambda: W @ X
                    sp_by_impl = {"torch_csr": [], "scipy_csr": []}
                    dense_ms = []
                    for s in SPARSITIES:
                        Wm = W * unstructured_mask(W, s)
                        Wt = Wm.to_sparse_csr()
                        Ws = sp.csr_matrix(Wm.numpy())
                        for impl, fn in (("torch_csr", lambda: torch.sparse.mm(Wt, X)),
                                         ("scipy_csr", lambda: Ws @ Xn)):
                            r = time_paired(dense, fn, warmup=5)
                            sp_by_impl[impl].append(r["speedup"])
                            dense_ms.append(r["base_median_ms"])
                            rows.append(dict(n=n, batch=batch, threads=threads, impl=impl,
                                             sparsity=s, dense_ms=r["base_median_ms"],
                                             **{k: v for k, v in r.items()
                                                if not k.endswith("samples_ms")}))
                    base = {"median_ms": float(np.median(dense_ms))}
                    for impl, spds in sp_by_impl.items():
                        x = crossover(SPARSITIES, spds)
                        summary.append(dict(n=n, batch=batch, threads=threads, impl=impl,
                                            crossover=x, speedup_at_50=spds[0],
                                            speedup_at_90=spds[3], speedup_at_99=spds[-1]))
                        xs = f"{x:.1%}" if x is not None else " never"
                        print(f"[t={threads}] N={n:5d} batch={batch:4d} {impl:9s} "
                              f"dense {base['median_ms']:8.3f} ms | speedup @50% "
                              f"{spds[0]:5.2f}x @90% {spds[3]:5.2f}x @99% {spds[-1]:6.2f}x "
                              f"| crossover {xs}", flush=True)

    below90 = [s for s in summary if s["crossover"] is not None and s["crossover"] < 0.9]
    print(f"\nFALSIFIER: {len(below90)} of {len(summary)} configs cross below 90% sparsity")
    for s in below90:
        print(f"  N={s['n']} batch={s['batch']} threads={s['threads']} {s['impl']} "
              f"crossover {s['crossover']:.1%}")
    with open(os.path.join(OUT, "csr_crossover.json"), "w") as f:
        json.dump({"env": env, "rows": rows, "summary": summary}, f)


if __name__ == "__main__":
    main()
