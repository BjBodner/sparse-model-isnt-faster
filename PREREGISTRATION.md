# Predictions log

## Original runs (Nov 5, 2026, cloud VM: Intel Xeon 2.10 GHz, 2 vCPUs)
The only prediction recorded in writing before the original runs was the CSR rule:
*"If CSR beats dense below 90% sparsity for some shapes, report it."*
Outcome: **fired** in 39 of 64 configurations of `02_csr_crossover.py` (reported in the article).

## Revision runs: `code/05_field_checks.py` (written 2026-11-06, before the full run)
Machine: Benjy's laptop (Intel i7-10870H, Windows 11, PyTorch 2.14.1+cpu, 1 thread).

**Disclosure:** a 28-second `--quick` smoke run (10 trials, machine at ~90% load from other jobs)
was seen before these predictions were written. Its numbers are noted next to each prediction
where they informed it. The full run waits for the machine to be quiet (`tools/run_when_quiet.py`)
and uses 60 trials of >= 20 ms.

| # | Prediction (direction + band) | Seen in smoke run | Falsifier / what the article does if it fails |
|---|---|---|---|
| A1 | `torch.nn.utils.prune` with hooks left on is **slower** than dense at batch 1: speedup < 0.8x | 0.21x | If >= 0.9x, drop the "slower" claim and keep only the size claim |
| A2 | Saved `state_dict` with hooks on is ~2x dense (weight_orig + weight_mask) | 18.9 -> 37.8 MB | Deterministic; n/a |
| A3 | After `prune.remove`: speedup 0.9x-1.1x, size equals dense | 0.94x, 18.9 MB | If outside the band, report it |
| C1 | MLP is 50-70% of one decoder layer's time (one token, 128-token cache) | 57% | Report whatever it is |
| C2 | 90% structured MLP pruning: MLP alone >= 7x, whole layer 1.6x-2.6x | 9.7x / 1.95x | If the layer gets >= 4x, the Amdahl beat is wrong and is cut |
| C3 | Measured layer speedup within +-25% of Amdahl's prediction from C1 | 1.95x vs 2.05x | Report the gap |
| D1 | Second machine, masks: >= 3 of the 4 mask rows (50/90/99%, 2:4) have CIs containing 1.0x | CIs too wide to judge | If masks are clearly faster or slower, say the laptop disagrees |
| D2 | Structured 50%: 1.6x-2.4x; structured 90%: >= 7x | 2.02x / 13.2x | Report |
| D3 | CSR at 90%, batch 1: 0.6x-1.5x (near break-even, as on the VM) | 0.83x | Report |
| D4 | int32 CSR indices are >= 10% faster than int64 at 90% and 99% | 1.91x vs 0.83x; 10.9x vs 6.8x (noisy) | If not, the article says index width is not the bottleneck |
| D5 | int8 dynamic quantization of the dense MLP is **faster** than fp32 at batch 1: 1.3x-3x (prior: memory-bound layer, 4x fewer weight bytes) | 0.63x (noisy) | If not faster, the article does not recommend it as the CPU fallback and says so |

### Added 2026-11-06, still before the full run
The citation check found that the `torch.sparse` docs say "If you want to use MKL-enabled
matrix operations, use torch.int32", while the default (used in every VM CSR run) is int64.
That threatens the article's PyTorch CSR numbers, so the laptop run now times int64 and
int32 CSR at 50%, 70%, 90% and 99%.

| # | Prediction | Seen in smoke run | Falsifier / what the article does |
|---|---|---|---|
| D6 | int32 CSR at **50%** is still slower than dense: 0.2x-0.8x | not run | If int32 CSR >= 1.0x at 50%, "CSR never wins at 50%" is wrong for int32 and the article says so plainly |
| D7 | int32 CSR at 70%: 0.5x-1.3x (break-even moves down, but not below ~60%) | not run | Report the new break-even honestly |
| D8 | SciPy CSR (int32 by default) already needed 75-96% on the VM, so int32 alone does not make CSR a 50%-sparsity win | (VM data) | n/a, used as an independent check |

## Revision runs: ResNet-18 on GTSRB (`code/09_resnet18_gtsrb.py`, `code/10_resnet_latency.py`)
Written 2026-11-06 ~21:00, before any full run. Only a 1-epoch / 3k-image smoke test (meaningless
accuracy) was run first. Benjy asked for a realistic vision benchmark instead of the small MLP on a
CIFAR-10 subset (48.5%), and preferred traffic signs or car types over CIFAR-10. GTSRB was chosen:
realistic CPU deployment (per-sign crops), simple, 43 classes. Recipe fixed in advance (20 epochs,
SGD one-cycle 0.1, 3-epoch fine-tune at 0.01 for every arm incl. the control, no flips); never tuned
on the test set. 3 seeds. Training on the GPU (GTX 1650 Ti); latency on the laptop CPU, 1 thread.

| # | Prediction | Falsifier / what the article does |
|---|---|---|
| G1 | Dense ResNet-18 reaches 97.0%-99.5% test accuracy | If < 95%, the recipe is broken; fix before any pruning claim |
| G2 | Control (3 extra epochs) is within +-0.3 points of dense | Report |
| G3 | Unstructured 90%: within 0.5 points of control; 98%: 0.5-3 points below | Report |
| G4 | Structured 50% of filters: within 0.5 points; 75%: 0.3-2 points below; 90%: 1-6 points below | Report |
| G5 | CPU batch-1 latency: masked 0.9x-1.1x at every level; structured 50% 1.5x-2.1x, 75% 2.5x-4x, 90% 4x-9x | If masks are faster, the headline is in trouble and the article says so |
| G6 | Thesis check: the first structured level that gives >= 2x loses <= 1 point vs the control | If it loses > 2 points, the article says plainly that on a real CNN the speed costs accuracy |

Outcomes are appended below after the full run, without editing the predictions.

## Outcomes

### GTSRB accuracy (3 seeds, `results/11_gtsrb_summary.txt`), appended 2026-11-06 23:10
- G1 HELD: dense 97.82% +- 0.06%.
- G2 HELD: control 97.79% (-0.03 vs dense).
- G3 FAILED (both halves): unstructured 90% was -0.62 points vs control (band: within 0.5); 98% was -20.77 (band: 0.5-3 below), a collapse to 77.02%.
- G4 PARTIAL: structured 50% -0.51 (band: within 0.5, missed by 0.01); 75% -0.75 (HELD, band 0.3-2); 90% -1.60 (HELD, band 1-6).
- G5 PARTIAL: masked 0.94x-1.01x (HELD); structured 50% 1.51x (HELD, band 1.5-2.1); 75% 2.35x (FAILED, band 2.5-4); 90% 3.48x (FAILED, band 4-9). The residual path keeps its width, so speedups trail the weight reduction.
- G6 HELD: the first structured level at >= 2x (75% of filters, 2.35x) loses 0.75 points vs the control (<= 1).

### Laptop field checks (`results/05_field_checks.txt`, `results/blog_walkthrough_06.txt`), run 2026-11-06 23:34-23:44
Runs started under `tools/run_when_quiet.py` after the fewer-flops launcher ended; the quiet threshold was raised from 10% to 25% because the idle baseline (OneDrive sync, screensaver, apps) stayed at 18-21%. Median background load: 19.4%, 23.3%, 20.3% (all under the 25% flag).
- A1 HELD: hooks on 0.19x [0.17, 0.21] (section 6 of the article's code: 0.21x [0.19, 0.25]).
- A2 HELD: 18.9 -> 37.8 MB.
- A3 HELD: after prune.remove 0.98x [0.85, 1.06], size 18.9 MB (section 6: 1.14x [0.89, 1.45], interval includes 1.0x).
- C1 HELD: MLP = 57% of the layer's time.
- C2 HELD: 90% structured MLP 26.96x; whole layer 2.18x [1.93, 2.36].
- C3 HELD: measured 2.18x vs Amdahl 2.20x.
- D1 HELD: masks 0.93x-0.97x, all four intervals reach 1.0x.
- D2 HELD: structured 50% 1.96x, 90% 25.58x.
- D3 HELD: CSR int64 at 90% 1.07x.
- D4 HELD (far beyond the band): int32 vs int64 CSR at 90% 2.44x vs 1.07x; at 99% 34.60x vs 14.64x.
- D5 FAILED: int8 dynamic quantization 1.13x [1.04, 1.22] (band 1.3x-3x); file 4.7 MB vs 18.9 MB.
- D6 HELD: int32 CSR at 50% 0.59x.
- D7 HELD: int32 CSR at 70% 0.88x.
