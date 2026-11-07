"""
10_resnet_latency.py -- CPU latency of the GTSRB ResNet-18 variants from 09.

Batch 1 (one sign crop), 32x32 input, 1 thread, paired interleaved timing (bench.py).
Latency of a dense kernel doesn't depend on the weight values, so the models are
built with random weights in the exact shapes 09 produces:
  dense       : ResNet-18 (small-image stem), 43 classes
  masked      : same shapes, X% of conv/linear weights set to zero
  structured  : conv1 of every residual block keeps round(C * (1 - frac)) filters
Added in the Nov 2026 revision. Run on an otherwise idle machine.
Usage: python code/10_resnet_latency.py [--quick]   -> results/10_resnet_latency.txt, resnet_latency.json
"""
import argparse
import json
import os
import sys

import torch
import torch.nn as nn
import torchvision

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench import env_info, pin_threads, time_paired  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
TRIALS, MIN_TRIAL_S = (10, 0.005) if args.quick else (60, 0.02)
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def resnet18_small(seed=0):
    torch.manual_seed(seed)
    m = torchvision.models.resnet18(num_classes=43)
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    m.maxpool = nn.Identity()
    return m.eval()


def structured(frac, seed=0):
    m = resnet18_small(seed)
    for layer in (m.layer1, m.layer2, m.layer3, m.layer4):
        for blk in layer:
            k = max(1, round(blk.conv1.out_channels * (1 - frac)))
            blk.conv1 = nn.Conv2d(blk.conv1.in_channels, k, 3, blk.conv1.stride, 1, bias=False)
            blk.bn1 = nn.BatchNorm2d(k)
            blk.conv2 = nn.Conv2d(k, blk.conv2.out_channels, 3, 1, 1, bias=False)
    return m.eval()


def masked(sparsity, seed=0):
    m = resnet18_small(seed)
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() > 1:
                p.mul_((torch.rand_like(p) >= sparsity).float())
    return m


def n_weights(m):
    return sum(p.numel() for p in m.parameters() if p.dim() > 1)


try:
    import psutil
    if os.name == "nt":
        psutil.Process().nice(psutil.ABOVE_NORMAL_PRIORITY_CLASS)
except Exception:
    pass
env = env_info()
print(json.dumps(env, indent=2))
pin_threads(1)
x = torch.randn(1, 3, 32, 32, generator=torch.Generator().manual_seed(1))
dense = resnet18_small()
N0 = n_weights(dense)
out = {"env": env, "trials": TRIALS, "rows": []}
with torch.inference_mode():
    base = lambda: dense(x)
    for label, model, removed in (
            [(f"masked {s:.0%}", masked(s), s) for s in (0.5, 0.8, 0.9, 0.95, 0.98)] +
            [(f"structured {f:.0%} of filters", m, 1 - n_weights(m) / N0)
             for f, m in ((f, structured(f)) for f in (0.25, 0.5, 0.75, 0.9))]):
        r = time_paired(base, lambda model=model: model(x), trials=TRIALS, min_trial_s=MIN_TRIAL_S)
        print(f"{label:28s} (removed {removed:5.1%} of weights): {r['median_ms']:6.2f} ms vs dense "
              f"{r['base_median_ms']:.2f} ms -> {r['speedup']:.2f}x [95% CI {r['speedup_lo']:.2f}, "
              f"{r['speedup_hi']:.2f}]", flush=True)
        out["rows"].append({"label": label, "removed": removed, **{k: v for k, v in r.items()
                                                                    if "samples" not in k}})
name = "resnet_latency_quick.json" if args.quick else "resnet_latency.json"
json.dump(out, open(os.path.join(ROOT, "results", name), "w"), indent=1)
print("RESNET_LATENCY_DONE")
