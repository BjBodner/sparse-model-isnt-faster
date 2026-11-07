"""
09_resnet18_gtsrb.py -- does the speed/accuracy trade-off hold on a real vision model?

ResNet-18 (small-image variant: 3x3 stem, no max-pool) trained from scratch on GTSRB,
the German Traffic Sign Recognition Benchmark: 43 sign classes, real road photos with
blur, glare, low light and a 10x class imbalance. Traffic-sign classifiers typically
run on a CPU next to the camera, one sign crop at a time, so batch-1 CPU latency
is the number that matters. Added in the Nov 2026 revision; replaces the small-MLP check.

Trains on a GPU (data and augmentation live on the GPU, so the CPU stays free).
CPU latency of the same architectures is measured by 10_resnet_latency.py.

For each seed:
  1. train the dense model (SGD + one-cycle);
  2. prune it two ways and fine-tune EVERY arm for the same FT_EPOCHS:
       - control:      no pruning, same extra epochs (so they don't favour pruned arms)
       - unstructured: global magnitude pruning of every conv/linear weight; the
                       mask is re-applied after every optimizer step
       - structured:   filter pruning (Li et al. 2017): in every residual block, drop
                       the conv1 filters with the smallest L1 norm, their BatchNorm
                       channels and the matching conv2 input channels. The result is
                       a genuinely smaller dense network.
  3. record test accuracy before and after fine-tuning.
Hyperparameters were fixed before any run and never tuned on the test set.

Augmentation: random translation (4-pixel pad + crop) and brightness/contrast jitter.
No horizontal flips: flipping turns "keep left" into "keep right" and "turn left
ahead" into "turn right ahead", so it would teach the model wrong labels.

Usage:
  python code/09a_prepare_gtsrb.py data/gtsrb                    # once: zips -> gtsrb32.npz
  python code/09_resnet18_gtsrb.py --seed 0 --data data/gtsrb/gtsrb32.npz
  python code/09_resnet18_gtsrb.py --seed 0 --quick ...          # 1 epoch on 3k images
Output: results/resnet18_gtsrb_seed<N>.json (stdout -> results/09_resnet18_gtsrb_seed<N>.txt)
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--ft-epochs", type=int, default=3)
ap.add_argument("--data", default="data/gtsrb/gtsrb32.npz")
ap.add_argument("--cores", default="12,13,14,15", help="CPU cores for this process (keeps timing cores free)")
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
if args.quick:
    args.epochs, args.ft_epochs = 1, 1
try:
    import psutil
    psutil.Process().cpu_affinity([int(c) for c in args.cores.split(",")])
except Exception:
    pass

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(2)
torch.manual_seed(args.seed)
np.random.seed(args.seed)
torch.backends.cudnn.benchmark = True

UNSTRUCTURED = [0.5, 0.8, 0.9, 0.95, 0.98]          # fraction of conv/linear weights zeroed
STRUCTURED = [0.25, 0.5, 0.75, 0.9]                  # fraction of block-internal filters removed
BATCH, LR, WD, FT_LR = 256, 0.1, 5e-4, 0.01
# Plain fp32, NCHW: on a GTX 1650 Ti (no tensor cores) mixed precision was 4x slower and
# channels_last 6-8x slower than fp32 NCHW (code/09b_gpu_speed_check.py). Measure, don't assume.
AMP = False
N_CLASSES = 43

# ------------------------------------------------------------------ data (lives on the GPU)
d = np.load(args.data)
xtr, ytr, xte, yte = d["x_train"], d["y_train"], d["x_test"], d["y_test"]
if args.quick:
    keep = np.random.default_rng(0).permutation(len(xtr))[:3000]
    xtr, ytr = xtr[keep], ytr[keep]
to_dev = lambda a: torch.from_numpy(np.ascontiguousarray(a.transpose(0, 3, 1, 2))).to(DEV)
Xtr, Xte = to_dev(xtr), to_dev(xte)
Ytr, Yte = torch.from_numpy(ytr).to(DEV), torch.from_numpy(yte).to(DEV)
MEAN = Xtr.float().mean((0, 2, 3), keepdim=True)
STD = Xtr.float().std((0, 2, 3), keepdim=True)
print(f"device {DEV} ({torch.cuda.get_device_name(0) if DEV == 'cuda' else 'cpu'}) | "
      f"GTSRB train {tuple(Xtr.shape)} test {tuple(Xte.shape)} | seed {args.seed}", flush=True)


def augment(x):
    """Random translation (+-4 px) and brightness/contrast jitter. No flips (see docstring)."""
    b = x.shape[0]
    xp = F.pad(x.float(), (4, 4, 4, 4), mode="replicate")
    i = torch.randint(0, 9, (b,), device=x.device)
    j = torch.randint(0, 9, (b,), device=x.device)
    r = torch.arange(32, device=x.device)
    out = xp[torch.arange(b, device=x.device)[:, None, None, None],
             torch.arange(3, device=x.device)[None, :, None, None],
             (i[:, None] + r)[:, None, :, None], (j[:, None] + r)[:, None, None, :]]
    bright = torch.empty(b, 1, 1, 1, device=x.device).uniform_(0.7, 1.3)
    contrast = torch.empty(b, 1, 1, 1, device=x.device).uniform_(0.7, 1.3)
    mu = out.mean((1, 2, 3), keepdim=True)
    return ((out - mu) * contrast + mu * bright).clamp(0, 255)


def norm(x):
    return (x.float() - MEAN) / STD


# ------------------------------------------------------------------ model
def resnet18_small():
    m = torchvision.models.resnet18(num_classes=N_CLASSES)
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)     # small-image stem: 3x3, stride 1
    m.maxpool = nn.Identity()                            # keep the 32x32 resolution
    return m


def prunable(m):
    return [(n, p) for n, p in m.named_parameters() if p.dim() > 1]   # conv + linear weights


def n_weights(m):
    return sum(p.numel() for _, p in prunable(m))


@torch.no_grad()
def evaluate(m, x=None):
    m.eval()
    if x is not None:                                    # raw logits, for the sanity check
        return m(norm(x)).float()
    bs = 500                                          # small enough to share the GPU
    while True:
        try:
            correct = 0
            for k in range(0, len(Xte), bs):
                with torch.autocast(DEV, dtype=torch.float16, enabled=AMP and DEV == "cuda"):
                    correct += (m(norm(Xte[k:k + bs])).argmax(1) == Yte[k:k + bs]).sum().item()
            return correct / len(Xte)
        except torch.OutOfMemoryError:                # another app grabbed GPU memory: retry smaller
            torch.cuda.empty_cache()
            if bs <= 50:
                raise
            bs //= 2
            print(f"  (GPU memory busy: evaluating in batches of {bs})", flush=True)
            time.sleep(20)


def train(m, epochs, max_lr, masks=None, tag=""):
    m.train()
    opt = torch.optim.SGD(m.parameters(), lr=max_lr, momentum=0.9, nesterov=True, weight_decay=WD)
    steps = epochs * (len(Xtr) // BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lr, total_steps=steps, pct_start=0.25)
    scaler = torch.amp.GradScaler(enabled=AMP and DEV == "cuda")
    t0 = time.time()
    for ep in range(epochs):
        perm = torch.randperm(len(Xtr), device=DEV)
        for k in range(len(Xtr) // BATCH):
            idx = perm[k * BATCH:(k + 1) * BATCH]
            for attempt in range(10):                  # same batch again if another app took the GPU
                try:
                    with torch.autocast(DEV, dtype=torch.float16, enabled=AMP and DEV == "cuda"):
                        loss = F.cross_entropy(m(norm(augment(Xtr[idx]))), Ytr[idx])
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    break
                except torch.OutOfMemoryError:
                    opt.zero_grad(set_to_none=True)
                    loss = None
                    torch.cuda.empty_cache()
                    print(f"  (GPU memory busy at step {k}: retry {attempt + 1})", flush=True)
                    time.sleep(30)
            else:
                raise RuntimeError("GPU stayed out of memory for 5 minutes")
            scaler.step(opt)
            scaler.update()
            sched.step()
            if masks is not None:                      # keep pruned weights at exactly zero
                with torch.no_grad():
                    for p, mk in masks:
                        p.mul_(mk)
        if tag == "dense" and ((ep + 1) % 5 == 0 or ep == 0):
            print(f"  dense epoch {ep + 1}/{epochs}: test acc {evaluate(m):.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            m.train()
    return time.time() - t0


# ------------------------------------------------------------------ pruning
def unstructured_prune(m, sparsity):
    """Global magnitude pruning: one threshold across every conv/linear weight."""
    m = copy.deepcopy(m)
    allw = torch.cat([p.detach().abs().flatten() for _, p in prunable(m)])
    thr = allw.float().kthvalue(int(round(sparsity * allw.numel()))).values
    masks = []
    with torch.no_grad():
        for _, p in prunable(m):
            mk = (p.abs() > thr).to(p.dtype)
            p.mul_(mk)
            masks.append((p, mk))
    return m, masks


def structured_prune(m, frac):
    """Filter pruning inside every BasicBlock -> a smaller dense network."""
    m = copy.deepcopy(m)
    widths = []
    for layer in (m.layer1, m.layer2, m.layer3, m.layer4):
        for blk in layer:
            c = blk.conv1.out_channels
            keep_n = max(1, round(c * (1 - frac)))
            keep = blk.conv1.weight.detach().abs().sum((1, 2, 3)).topk(keep_n).indices.sort().values
            c1 = nn.Conv2d(blk.conv1.in_channels, keep_n, 3, blk.conv1.stride, 1, bias=False)
            c1.weight.data = blk.conv1.weight.data[keep].clone()
            bn = nn.BatchNorm2d(keep_n)
            for name in ("weight", "bias", "running_mean", "running_var"):
                getattr(bn, name).data = getattr(blk.bn1, name).data[keep].clone()
            c2 = nn.Conv2d(keep_n, blk.conv2.out_channels, 3, 1, 1, bias=False)
            c2.weight.data = blk.conv2.weight.data[:, keep].clone()
            blk.conv1, blk.bn1, blk.conv2 = c1, bn, c2
            widths.append(keep_n)
    return m.to(DEV), widths


# ------------------------------------------------------------------ run
out = {"seed": args.seed, "epochs": args.epochs, "ft_epochs": args.ft_epochs, "quick": args.quick,
       "torch": torch.__version__, "device": torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu",
       "dataset": "GTSRB (official zips, full images resized to 32x32)", "rows": []}
dense = resnet18_small().to(DEV)
N0 = n_weights(dense)
secs = train(dense, args.epochs, LR, tag="dense")
if DEV == "cuda":
    torch.cuda.empty_cache()                          # release training buffers before evaluation
acc_dense = evaluate(dense)
print(f"dense ResNet-18: test acc {acc_dense:.4f} after {args.epochs} epochs ({secs:.0f}s), "
      f"{N0 / 1e6:.2f}M conv/linear weights", flush=True)
out["dense_acc"], out["train_s"] = acc_dense, secs

# Sanity check: pruning 0% of filters must reproduce the dense model exactly.
same, _ = structured_prune(dense, 0.0)
gap = (evaluate(dense, Xte[:256]) - evaluate(same, Xte[:256])).abs().max().item()
print(f"sanity: structured prune at 0% vs dense, max |logit diff| = {gap:.2e}", flush=True)
assert gap < 1e-3, "structured pruning changed the model at 0%"

arms = [("control", 0.0)] + [("unstructured", s) for s in UNSTRUCTURED] + \
       [("structured", f) for f in STRUCTURED]
for method, level in arms:
    widths, masks = None, None
    if method == "structured":
        m, widths = structured_prune(dense, level)
    elif method == "unstructured":
        m, masks = unstructured_prune(dense, level)
    else:
        m = copy.deepcopy(dense)
    before = evaluate(m)
    train(m, args.ft_epochs, FT_LR, masks=masks)
    after = evaluate(m)
    removed = (1 - n_weights(m) / N0) if method == "structured" else \
        sum((p == 0).sum().item() for _, p in prunable(m)) / N0
    print(f"  {method:12s} level {level:4.0%}: removed {removed:5.1%} of weights | "
          f"acc {before:.4f} -> {after:.4f} after {args.ft_epochs}-epoch fine-tune", flush=True)
    out["rows"].append({"method": method, "level": level, "removed": removed,
                        "acc_before_ft": before, "acc": after, "widths": widths})
    del m, masks
    if DEV == "cuda":
        torch.cuda.empty_cache()

os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
name = f"resnet18_gtsrb_seed{args.seed}{'_quick' if args.quick else ''}.json"
with open(os.path.join(ROOT, "results", name), "w") as f:
    json.dump(out, f, indent=1)
print(f"wrote results/{name}")
