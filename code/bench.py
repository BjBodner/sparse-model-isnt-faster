"""
bench.py -- a small, honest CPU micro-benchmark harness.

Shared infrastructure for the "efficiency myths" series:
  * "Your Sparse Model Isn't Faster"  (sparsity vs latency)
  * "Fewer FLOPs Means Faster"        (FLOPs vs latency)

What it does for every measurement:
  1. Pins the process to the first `n` cores and caps every thread pool
     (PyTorch intra-op, OpenMP, MKL/OpenBLAS via threadpoolctl) to `n`.
  2. Warms up (JIT paths, allocator, caches, CPU frequency).
  3. Auto-calibrates an inner repeat count so one trial lasts >= `min_trial_s`
     (so timer resolution and call overhead don't dominate tiny kernels).
  4. Runs >= 30 trials with the garbage collector disabled.
  5. Reports the per-call MEDIAN and a bootstrap 95% CI of the median.
"""
import gc
import os
import platform
import time

import numpy as np

def _available_cores():
    """Cores this process may run on. Linux: sched_getaffinity. Windows: psutil.
    macOS has no affinity API, so we fall back to 'all cores' there."""
    if hasattr(os, "sched_getaffinity"):
        return sorted(os.sched_getaffinity(0))
    try:
        import psutil
        return sorted(psutil.Process().cpu_affinity())
    except Exception:
        return list(range(os.cpu_count() or 1))


def _set_affinity(cores):
    """Pin this process to `cores`. Returns False where the OS can't (macOS)."""
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, set(cores))
        return True
    try:
        import psutil
        psutil.Process().cpu_affinity(list(cores))
        return True
    except Exception:
        return False


# Remember every core we were allowed to run on *before* any pinning happens.
_ALL_CORES = _available_cores()
_POOL_LIMITER = None


def cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    if platform.system() == "Windows":
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor() or "unknown"


def pin_threads(n):
    """Pin to the first n cores and cap all thread pools to n threads."""
    global _POOL_LIMITER
    if n > len(_ALL_CORES):
        raise ValueError(f"asked for {n} threads, only {len(_ALL_CORES)} cores available")
    _set_affinity(_ALL_CORES[:n])
    try:
        import torch
        torch.set_num_threads(n)
    except ImportError:
        pass
    try:
        from threadpoolctl import threadpool_limits
        if _POOL_LIMITER is not None:
            _POOL_LIMITER.unregister()
        _POOL_LIMITER = threadpool_limits(limits=n)
    except ImportError:
        pass


def bootstrap_median_ci(samples, n_boot=2000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(samples)
    meds = np.median(rng.choice(x, size=(n_boot, len(x)), replace=True), axis=1)
    return float(np.quantile(meds, alpha / 2)), float(np.quantile(meds, 1 - alpha / 2))


def ratio_ci(base_samples, samples, n_boot=2000, alpha=0.05, seed=0):
    """Bootstrap CI for median(base) / median(samples) -- i.e. a speedup."""
    rng = np.random.default_rng(seed)
    b, s = np.asarray(base_samples), np.asarray(samples)
    rb = np.median(rng.choice(b, size=(n_boot, len(b))), axis=1)
    rs = np.median(rng.choice(s, size=(n_boot, len(s))), axis=1)
    r = rb / rs
    return float(np.quantile(r, alpha / 2)), float(np.quantile(r, 1 - alpha / 2))


def time_fn(fn, warmup=10, trials=30, min_trial_s=0.005, max_reps=10_000):
    """Time fn() and return per-call latency stats in milliseconds."""
    for _ in range(warmup):
        fn()
    # Calibrate inner reps so a single trial is long enough to time reliably.
    reps = 1
    while True:
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        dt = time.perf_counter() - t0
        if dt >= min_trial_s or reps >= max_reps:
            break
        reps = min(max_reps, max(reps * 2, int(reps * min_trial_s / max(dt, 1e-9)) + 1))

    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        per_call = []
        for _ in range(trials):
            t0 = time.perf_counter_ns()
            for _ in range(reps):
                fn()
            per_call.append((time.perf_counter_ns() - t0) / reps / 1e6)
    finally:
        if gc_was_enabled:
            gc.enable()

    lo, hi = bootstrap_median_ci(per_call)
    return {
        "median_ms": float(np.median(per_call)),
        "ci_lo_ms": lo,
        "ci_hi_ms": hi,
        "reps": reps,
        "trials": trials,
        "samples_ms": [float(v) for v in per_call],
    }


def _calibrate(fn, min_trial_s, max_reps):
    reps = 1
    while True:
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        dt = time.perf_counter() - t0
        if dt >= min_trial_s or reps >= max_reps:
            return reps
        reps = min(max_reps, max(reps * 2, int(reps * min_trial_s / max(dt, 1e-9)) + 1))


def time_paired(fn_base, fn, warmup=10, trials=30, min_trial_s=0.005, max_reps=10_000,
                n_boot=2000, seed=0):
    """Time a baseline and a candidate in INTERLEAVED trials (A B, B A, A B, ...).

    Slow drift in machine state (frequency, noisy neighbours on a VM, cache state)
    then hits both sides equally, so the speedup estimate is not polluted by *when*
    each configuration happened to be measured. The CI comes from a paired
    bootstrap over trial indices.
    """
    for _ in range(warmup):
        fn_base()
        fn()
    reps_a = _calibrate(fn_base, min_trial_s, max_reps)
    reps_b = _calibrate(fn, min_trial_s, max_reps)

    def one(f, reps):
        t0 = time.perf_counter_ns()
        for _ in range(reps):
            f()
        return (time.perf_counter_ns() - t0) / reps / 1e6

    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        a, b = [], []
        for i in range(trials):
            if i % 2 == 0:
                a.append(one(fn_base, reps_a)); b.append(one(fn, reps_b))
            else:
                b.append(one(fn, reps_b)); a.append(one(fn_base, reps_a))
    finally:
        if gc_was_enabled:
            gc.enable()

    a, b = np.array(a), np.array(b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, trials, size=(n_boot, trials))
    ratios = np.median(a[idx], axis=1) / np.median(b[idx], axis=1)
    lo_b, hi_b = bootstrap_median_ci(b)
    return {
        "base_median_ms": float(np.median(a)),
        "median_ms": float(np.median(b)),
        "ci_lo_ms": lo_b,
        "ci_hi_ms": hi_b,
        "speedup": float(np.median(a) / np.median(b)),
        "speedup_lo": float(np.quantile(ratios, 0.025)),
        "speedup_hi": float(np.quantile(ratios, 0.975)),
        "reps": reps_b,
        "trials": trials,
        "samples_ms": b.tolist(),
        "base_samples_ms": a.tolist(),
    }


def env_info():
    info = {
        "cpu": cpu_model(),
        "logical_cores_available": len(_ALL_CORES),
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "numpy": np.__version__,
    }
    try:
        import scipy
        info["scipy"] = scipy.__version__
    except ImportError:
        pass
    try:
        import torch
        info["torch"] = torch.__version__
        info["mkl"] = torch.backends.mkl.is_available()
        info["mkldnn"] = torch.backends.mkldnn.is_available()
    except ImportError:
        pass
    return info


if __name__ == "__main__":
    # Self-test: time a 1024x1024 matmul at 1 thread.
    import json
    pin_threads(1)
    a = np.random.default_rng(0).standard_normal((1024, 1024)).astype(np.float32)
    r = time_fn(lambda: a @ a)
    print(json.dumps(env_info(), indent=2))
    print(f"1024^3 matmul @1 thread: median {r['median_ms']:.2f} ms "
          f"[95% CI {r['ci_lo_ms']:.2f}, {r['ci_hi_ms']:.2f}], reps/trial={r['reps']}")
