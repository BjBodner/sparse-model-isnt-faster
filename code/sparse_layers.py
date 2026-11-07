"""
sparse_layers.py -- four ways to make a layer "sparse" on CPU.

  dense_mask : unstructured magnitude mask, weights stay in a dense tensor
               and run through the normal dense kernel (zeros are just zeros).
  nm_mask    : N:M semi-structured mask (2:4, 1:4, ...) on the dense kernel.
  csr        : unstructured mask, weights converted to CSR and run through
               PyTorch's sparse matmul (MKL sparse BLAS on x86).
  structured : real structured pruning -- rows / channels / heads are removed
               and a smaller dense layer is run.

Each make_* function returns (fn, achieved_sparsity), where fn() runs one
forward pass of the block on a fixed input.
"""
import math

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------- masks
def unstructured_mask(W, s):
    """Keep the largest-|w| fraction (1 - s) of weights."""
    if s <= 0:
        return torch.ones_like(W, dtype=torch.bool)
    k = int(round(s * W.numel()))
    thr = W.abs().flatten().kthvalue(k).values
    return W.abs() > thr


def nm_mask(W, n, m):
    """Keep the n largest of every m consecutive weights along the input dim."""
    W2 = W.reshape(W.shape[0], -1)
    groups = W2.abs().reshape(-1, m)
    keep = groups.topk(n, dim=1).indices
    mask = torch.zeros_like(groups, dtype=torch.bool).scatter_(1, keep, True)
    return mask.reshape(W.shape)


NM_PATTERNS = [(2, 4), (1, 4), (1, 8), (1, 16)]   # 50%, 75%, 87.5%, 93.75%


def _mask_for(W, impl, s, nm):
    if impl == "nm_mask":
        return nm_mask(W, *nm)
    return unstructured_mask(W, s)


def _sparsity(*Ws):
    total = sum(w.numel() for w in Ws)
    zeros = sum((w == 0).sum().item() for w in Ws)
    return zeros / total


# ---------------------------------------------------------------- MLP block
def make_mlp(impl, s, batch, d=768, hidden=3072, nm=None, seed=0):
    """Transformer-style MLP: Linear(d, hidden) -> GELU -> Linear(hidden, d)."""
    g = torch.Generator().manual_seed(seed)
    W1 = torch.randn(hidden, d, generator=g) / math.sqrt(d)
    W2 = torch.randn(d, hidden, generator=g) / math.sqrt(hidden)
    b1, b2 = torch.zeros(hidden), torch.zeros(d)
    x = torch.randn(batch, d, generator=g)

    if impl == "structured":
        h = max(1, round(hidden * (1 - s)))
        keep = W1.norm(dim=1).topk(h).indices.sort().values   # keep strongest units
        W1s, b1s = W1[keep].contiguous(), b1[keep].contiguous()
        W2s = W2[:, keep].contiguous()
        fn = lambda: F.linear(F.gelu(F.linear(x, W1s, b1s)), W2s, b2)
        return fn, 1 - h / hidden

    W1m = W1 * _mask_for(W1, impl, s, nm)
    W2m = W2 * _mask_for(W2, impl, s, nm)
    ach = _sparsity(W1m, W2m)

    if impl in ("dense_mask", "nm_mask"):
        fn = lambda: F.linear(F.gelu(F.linear(x, W1m, b1)), W2m, b2)
    elif impl == "csr":
        W1c, W2c = W1m.to_sparse_csr(), W2m.to_sparse_csr()
        xT = x.t().contiguous()                      # (d, batch): CSR wants W @ X
        b1c, b2c = b1[:, None], b2[:, None]

        def fn():
            hT = F.gelu(torch.sparse.mm(W1c, xT) + b1c)
            return torch.sparse.mm(W2c, hT) + b2c    # (d, batch)
    else:
        raise ValueError(impl)
    return fn, ach


# ---------------------------------------------------------------- attention block
def make_attention(impl, s, batch, d=768, heads=12, seq=128, nm=None, seed=0):
    """Multi-head self-attention: fused QKV projection, SDPA, output projection.
    Sparsity applies to the projection weights (the only learned weights)."""
    g = torch.Generator().manual_seed(seed)
    dh = d // heads
    Wqkv = torch.randn(3 * d, d, generator=g) / math.sqrt(d)
    Wo = torch.randn(d, d, generator=g) / math.sqrt(d)
    x = torch.randn(batch * seq, d, generator=g)

    def core(qkv, n_heads):
        # qkv: (batch*seq, 3*n_heads*dh) -> attention -> (batch*seq, n_heads*dh)
        q, k, v = qkv.view(batch, seq, 3, n_heads, dh).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v)
        return o.transpose(1, 2).reshape(batch * seq, n_heads * dh)

    if impl == "structured":
        h = max(1, round(heads * (1 - s)))
        keep_heads = torch.arange(h)                     # head pruning: drop whole heads
        rows = torch.cat([torch.arange(p * d + hh * dh, p * d + (hh + 1) * dh)
                          for p in range(3) for hh in keep_heads])
        Wqkv_s = Wqkv[rows].contiguous()
        cols = torch.cat([torch.arange(hh * dh, (hh + 1) * dh) for hh in keep_heads])
        Wo_s = Wo[:, cols].contiguous()
        fn = lambda: F.linear(core(F.linear(x, Wqkv_s), h), Wo_s)
        return fn, 1 - h / heads

    Wqkv_m = Wqkv * _mask_for(Wqkv, impl, s, nm)
    Wo_m = Wo * _mask_for(Wo, impl, s, nm)
    ach = _sparsity(Wqkv_m, Wo_m)

    if impl in ("dense_mask", "nm_mask"):
        fn = lambda: F.linear(core(F.linear(x, Wqkv_m), heads), Wo_m)
    elif impl == "csr":
        Wqkv_c, Wo_c = Wqkv_m.to_sparse_csr(), Wo_m.to_sparse_csr()
        xT = x.t().contiguous()

        def fn():
            qkv = torch.sparse.mm(Wqkv_c, xT).t()          # (batch*seq, 3d) view
            o = core(qkv.contiguous(), heads)
            return torch.sparse.mm(Wo_c, o.t().contiguous())
    else:
        raise ValueError(impl)
    return fn, ach


# ---------------------------------------------------------------- conv layer
def make_conv(impl, s, batch, cin=64, cout=64, hw=56, k=3, nm=None, seed=0):
    """3x3 conv, ResNet-stage-1 shape: 64 -> 64 channels on 56x56."""
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(cout, cin, k, k, generator=g) / math.sqrt(cin * k * k)
    b = torch.zeros(cout)
    x = torch.randn(batch, cin, hw, hw, generator=g)

    if impl == "structured":
        c = max(1, round(cout * (1 - s)))
        keep = W.flatten(1).norm(dim=1).topk(c).indices.sort().values
        Ws, bs = W[keep].contiguous(), b[keep].contiguous()
        fn = lambda: F.conv2d(x, Ws, bs, padding=k // 2)
        return fn, 1 - c / cout

    Wm = W * _mask_for(W, impl, s, nm)
    ach = _sparsity(Wm)

    if impl in ("dense_mask", "nm_mask"):
        fn = lambda: F.conv2d(x, Wm, b, padding=k // 2)
    elif impl == "csr":
        Wc = Wm.reshape(cout, -1).to_sparse_csr()     # (cout, cin*k*k)
        bc = b[:, None]

        def fn():
            cols = F.unfold(x, k, padding=k // 2)                  # (B, cin*k*k, H*W)
            cols = cols.transpose(0, 1).reshape(cin * k * k, -1)   # (cin*k*k, B*H*W)
            out = torch.sparse.mm(Wc, cols) + bc                    # (cout, B*H*W)
            return out.view(cout, batch, hw, hw).transpose(0, 1)
    else:
        raise ValueError(impl)
    return fn, ach


def make_conv_im2col_dense(batch, cin=64, cout=64, hw=56, k=3, seed=0):
    """Diagnostic: the same im2col path as CSR, but with a dense GEMM.
    Separates 'unfold overhead' from 'sparse kernel overhead'."""
    g = torch.Generator().manual_seed(seed)
    W = (torch.randn(cout, cin, k, k, generator=g) / math.sqrt(cin * k * k)).reshape(cout, -1)
    x = torch.randn(batch, cin, hw, hw, generator=g)

    def fn():
        cols = F.unfold(x, k, padding=k // 2).transpose(0, 1).reshape(cin * k * k, -1)
        return (W @ cols).view(cout, batch, hw, hw).transpose(0, 1)
    return fn


BLOCKS = {"mlp": make_mlp, "attention": make_attention, "conv": make_conv}
