"""
03_accuracy_vs_sparsity.py -- what do you get for your sparsity, and what does it cost?

Model : MLP 3072 -> 1024 -> 1024 -> 10 (ReLU), trained on a CIFAR-10 subset
        (2,000 train / 1,000 test images per class), 3 seeds.
Prune : (a) unstructured magnitude pruning of every Linear weight, per layer
        (b) structured pruning: drop the lowest-L2-norm hidden units in both
            hidden layers (rows of W_in, columns of W_out are removed)
        Every model -- including the 0% control -- gets the same 2-epoch
        fine-tune, so comparisons aren't confounded by extra training.
Then  : measure batch-1 / batch-8 latency at 1 thread of every pruned model,
        as dense-with-zeros, as CSR, or (structured) as a smaller dense MLP.

Data loading: uses torchvision's CIFAR-10 if it can download it; otherwise it
reads a folder-of-images copy of CIFAR-10 (train/<class>/*.png, test/<class>/*.png)
from CIFAR_DIR.
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from bench import env_info, pin_threads, time_paired   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results")
CIFAR_DIR = os.environ.get("CIFAR_DIR", os.path.join(HERE, "..", "data", "CIFAR-10-images"))
CACHE = os.path.join(HERE, "..", "data", "cifar10_subset.npz")
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
N_TRAIN, N_TEST = 2000, 1000                  # per class
SEEDS = [0, 1, 2]
SPARSITIES = [0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99]
EPOCHS, FT_EPOCHS, BS, LR = 15, 2, 128, 1e-3
HIDDEN = 1024


# ------------------------------------------------------------------ data
def _per_class_subset(images, labels, n):
    idx = np.concatenate([np.where(labels == c)[0][:n] for c in range(10)])
    return images[idx], labels[idx]


def load_cifar10_subset():
    if os.path.exists(CACHE):
        z = np.load(CACHE)
        return z["xtr"], z["ytr"], z["xte"], z["yte"], str(z["source"])
    try:
        from torchvision.datasets import CIFAR10
        root = os.path.join(HERE, "..", "data")
        tr, te = CIFAR10(root, True, download=True), CIFAR10(root, False, download=True)
        xtr, ytr = _per_class_subset(tr.data, np.array(tr.targets), N_TRAIN)
        xte, yte = _per_class_subset(te.data, np.array(te.targets), N_TEST)
        source = "torchvision CIFAR10"
    except Exception as e:  # noqa: BLE001
        print(f"torchvision download unavailable ({type(e).__name__}); "
              f"reading image folders from {CIFAR_DIR}")
        from PIL import Image

        def read(split, n):
            xs, ys = [], []
            for c, name in enumerate(CLASSES):
                files = sorted(os.listdir(os.path.join(CIFAR_DIR, split, name)))[:n]
                for fn in files:
                    with Image.open(os.path.join(CIFAR_DIR, split, name, fn)) as im:
                        xs.append(np.asarray(im.convert("RGB"), dtype=np.uint8))
                    ys.append(c)
            return np.stack(xs), np.array(ys)
        xtr, ytr = read("train", N_TRAIN)
        xte, yte = read("test", N_TEST)
        source = "CIFAR-10 image-folder copy"
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez_compressed(CACHE, xtr=xtr, ytr=ytr, xte=xte, yte=yte, source=source)
    return xtr, ytr, xte, yte, source


def to_tensor(x, mean, std):
    x = torch.from_numpy(x).float().div_(255).permute(0, 3, 1, 2)
    return ((x - mean) / std).reshape(len(x), -1)


# ------------------------------------------------------------------ model
class MLP(nn.Module):
    def __init__(self, d_in=3072, hidden=HIDDEN, n_cls=10):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(d_in, hidden), nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, n_cls)

    def forward(self, x):
        return self.fc3(F.relu(self.fc2(F.relu(self.fc1(x)))))


def train(model, x, y, epochs, seed, masks=None):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(x), generator=g)
        for i in range(0, len(x), BS):
            b = perm[i:i + BS]
            loss = F.cross_entropy(model(x[b]), y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            if masks:                                   # keep pruned weights at zero
                with torch.no_grad():
                    for lin, m in masks.items():
                        lin.weight.mul_(m)
    return model


@torch.no_grad()
def accuracy(model, x, y):
    model.eval()
    return (model(x).argmax(1) == y).float().mean().item()


def n_weights(model):
    return sum(m.weight.numel() for m in (model.fc1, model.fc2, model.fc3))


# ------------------------------------------------------------------ pruning
def prune_unstructured(model, s):
    masks = {}
    with torch.no_grad():
        for lin in (model.fc1, model.fc2, model.fc3):
            if s > 0:
                W = lin.weight
                k = int(round(s * W.numel()))
                thr = W.abs().flatten().kthvalue(k).values
                m = (W.abs() > thr).float()
            else:
                m = torch.ones_like(lin.weight)
            lin.weight.mul_(m)
            masks[lin] = m
    return model, masks


def prune_structured(model, s):
    """Remove a fraction s of hidden units in each hidden layer (lowest L2 norm)."""
    h = max(1, round(HIDDEN * (1 - s)))
    with torch.no_grad():
        k1 = model.fc1.weight.norm(dim=1).topk(h).indices.sort().values
        k2 = model.fc2.weight[:, k1].norm(dim=1).topk(h).indices.sort().values
        new = MLP(hidden=h)
        new.fc1.weight.copy_(model.fc1.weight[k1]); new.fc1.bias.copy_(model.fc1.bias[k1])
        new.fc2.weight.copy_(model.fc2.weight[k2][:, k1]); new.fc2.bias.copy_(model.fc2.bias[k2])
        new.fc3.weight.copy_(model.fc3.weight[:, k2]); new.fc3.bias.copy_(model.fc3.bias)
    return new


# ------------------------------------------------------------------ latency
def forward_fn(model, impl, batch):
    x = torch.randn(batch, 3072, generator=torch.Generator().manual_seed(0))
    layers = [model.fc1, model.fc2, model.fc3]
    if impl == "csr":
        Ws = [l.weight.detach().to_sparse_csr() for l in layers]
        bs = [l.bias.detach()[:, None] for l in layers]
        xT = x.t().contiguous()

        def fn():
            h = F.relu(torch.sparse.mm(Ws[0], xT) + bs[0])
            h = F.relu(torch.sparse.mm(Ws[1], h) + bs[1])
            return torch.sparse.mm(Ws[2], h) + bs[2]
    else:                                   # dense kernels (with or without zeros)
        fn = lambda: model(x)
    return fn


def latency(base_model, model, impl, batch):
    """Paired timing against the unpruned dense model (interleaved trials)."""
    with torch.inference_mode():
        return time_paired(forward_fn(base_model, "dense", batch),
                           forward_fn(model, impl, batch))


def main():
    torch.manual_seed(42)
    pin_threads(2)                          # training uses both cores
    t0 = time.time()
    xtr, ytr, xte, yte, source = load_cifar10_subset()
    print(f"data: {source} | train {xtr.shape} test {xte.shape} "
          f"| classes {np.bincount(ytr).tolist()}")
    mean = torch.from_numpy(xtr).float().div(255).mean((0, 1, 2)).view(1, 3, 1, 1)
    std = torch.from_numpy(xtr).float().div(255).std((0, 1, 2)).view(1, 3, 1, 1)
    Xtr, Xte = to_tensor(xtr, mean, std), to_tensor(xte, mean, std)
    Ytr, Yte = torch.from_numpy(ytr).long(), torch.from_numpy(yte).long()

    rows = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        base = train(MLP(), Xtr, Ytr, EPOCHS, seed)
        base_acc = accuracy(base, Xte, Yte)
        state = {k: v.clone() for k, v in base.state_dict().items()}
        print(f"seed {seed}: dense test acc {base_acc:.3f}  ({time.time() - t0:.0f}s)", flush=True)
        for s in SPARSITIES:
            for method in ("unstructured", "structured"):
                m = MLP(); m.load_state_dict(state)
                if method == "unstructured":
                    m, masks = prune_unstructured(m, s)
                    acc0 = accuracy(m, Xte, Yte)
                    # Every model, including s=0, gets the same fine-tune budget,
                    # so 'pruned beats dense' can't just be extra training.
                    train(m, Xtr, Ytr, FT_EPOCHS, seed + 100, masks)
                    removed = 1 - sum((l.weight != 0).sum().item()
                                      for l in (m.fc1, m.fc2, m.fc3)) / n_weights(MLP())
                else:
                    m = prune_structured(m, s)
                    acc0 = accuracy(m, Xte, Yte)
                    train(m, Xtr, Ytr, FT_EPOCHS, seed + 100)
                    removed = 1 - n_weights(m) / n_weights(MLP())
                acc = accuracy(m, Xte, Yte)
                rows.append(dict(seed=seed, method=method, target=s, removed=removed,
                                 acc_before_ft=acc0, acc=acc, model=m))
                print(f"  {method:12s} s={s:4.2f} removed={removed:6.1%} "
                      f"acc no-FT {acc0:.3f} -> FT {acc:.3f}", flush=True)

    # Latency of the seed-0 models, single thread (what you'd ship on a small CPU).
    pin_threads(1)
    lat = []
    dense0 = [r for r in rows if r["seed"] == 0 and r["method"] == "unstructured"
              and r["target"] == 0.0][0]["model"]
    for r in rows:
        if r["seed"] != 0:
            continue
        impls = ["dense", "csr"] if r["method"] == "unstructured" else ["dense"]
        for impl in impls:
            for batch in (1, 8):
                t = latency(dense0, r["model"], impl, batch)
                ms = t["median_ms"]
                label = {"dense": "structured (smaller dense)" if r["method"] == "structured"
                         else "unstructured mask (dense kernel)",
                         "csr": "unstructured CSR"}[impl]
                lat.append(dict(method=r["method"], impl=impl, label=label, target=r["target"],
                                removed=r["removed"], batch=batch, latency_ms=ms,
                                dense_ms=t["base_median_ms"], speedup=t["speedup"],
                                speedup_lo=t["speedup_lo"], speedup_hi=t["speedup_hi"]))
                print(f"latency [{label:32s}] s={r['target']:4.2f} b={batch} {ms:7.3f} ms "
                      f"speedup {t['speedup']:5.2f}x [{t['speedup_lo']:.2f}, "
                      f"{t['speedup_hi']:.2f}]", flush=True)

    for r in rows:
        del r["model"]
    with open(os.path.join(OUT, "accuracy_vs_sparsity.json"), "w") as f:
        json.dump({"env": env_info(), "data_source": source, "rows": rows, "latency": lat}, f)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
