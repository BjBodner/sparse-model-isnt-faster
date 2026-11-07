# Your sparse model isn't faster

Reproducible CPU benchmarks behind the article *"Your sparse model isn't faster"* (link added on
publication). They answer one practical question: **when does pruning a neural network actually
make it run faster on a CPU?**

What's measured:
- Four ways to make a layer sparse (mask on a dense kernel, N:M/2:4 mask, CSR sparse kernel,
  structured pruning) on a transformer MLP block, an attention block and a 3x3 conv, from 0% to 99%
  sparsity, batch 1 and 8, 1 and 2 threads.
- Where CSR starts beating dense, across 16 matrix shapes, two libraries and two thread counts.
- Traps after the tutorial: `torch.nn.utils.prune`'s hooks, how many bytes each format really
  stores, int64 vs int32 CSR indices, Amdahl's law on a GPT-2-small-shaped layer, int8 dynamic
  quantization.
- A real model: ResNet-18 trained on GTSRB traffic signs (3 seeds), pruned unstructured vs
  structured, with batch-1 CPU latency of the same architectures.

Every timing uses **paired, interleaved trials** (baseline and candidate alternate, A B B A ...) with
a bootstrap 95% CI on the speedup; see `code/bench.py`. That one change turned 22 of 48 "significant"
differences between identical-math layers into 1 of 48.

## Machines

| Machine | Used for |
|---|---|
| Cloud VM: Intel Xeon @ 2.10 GHz, 2 vCPUs (KVM, AVX-512), Linux, PyTorch 2.15.0 | Sweeps 01-02 and `blog_walkthrough.py` sections 1-5 and 7 |
| Laptop: Intel i7-10870H (AVX2), Windows 11, PyTorch 2.14.1+cpu, 1 thread | `05_field_checks.py`, walkthrough section 6, `10_resnet_latency.py` |
| Laptop GPU: GTX 1650 Ti (4 GB), PyTorch 2.7.1+cu118 | ResNet-18 training on GTSRB (`09_resnet18_gtsrb.py`) |

Each `results/*.txt` starts with (or names) the environment it came from. Absolute times differ
across CPUs; the ratios are what should carry over.

## Run it

```bash
pip install -r requirements.txt
python code/blog_walkthrough.py                                  # the article's code, a few minutes
python code/01_latency_sweep.py  > results/01_latency_sweep.txt  # ~40 min on 2 cores
python code/02_csr_crossover.py  > results/02_csr_crossover.txt
python code/05_field_checks.py   > results/05_field_checks.txt   # --quick for a 1-minute version
python code/09a_prepare_gtsrb.py data/gtsrb                      # after downloading GTSRB (below)
python code/09_resnet18_gtsrb.py --seed 0 --data data/gtsrb/gtsrb32.npz   # ~30 min on a small GPU
python code/10_resnet_latency.py > results/10_resnet_latency.txt
python code/11_gtsrb_summary.py  > results/11_gtsrb_summary.txt
python code/06_quoted_numbers.py > results/06_quoted_numbers.txt # every summary number, from JSON
```

Time on a quiet machine, one timing script at a time. `tools/run_when_quiet.py` waits until the
background CPU load stays under a threshold and logs each run's median background load. The published
laptop runs used a 25% threshold and ran at 19% to 23% background load from light services such as
cloud sync (`results/laptop_timing_conditions.txt`); paired, interleaved timing absorbs that kind of noise.
Exact laptop package versions are in `requirements-lock.txt`.

## Data

- **GTSRB** (traffic signs) is not included. Download the three official files from the authors'
  archive, https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html :
  `GTSRB-Training_fixed.zip`, `GTSRB_Final_Test_Images.zip`, `GTSRB_Final_Test_GT.zip` (the same files
  `torchvision.datasets.GTSRB` uses; `09a_prepare_gtsrb.py` checks their MD5s). The authors state that
  the data is free to use and ask you to cite: J. Stallkamp, M. Schlipsing, J. Salmen and C. Igel,
  *The German Traffic Sign Recognition Benchmark: A multi-class classification competition*, IJCNN 2011.
- `03_accuracy_vs_sparsity.py` (an earlier small-MLP check on a CIFAR-10 subset) is kept for
  reproducibility of a previous version; the article uses the GTSRB experiment instead.

## Layout

| Path | What it is |
|---|---|
| `code/bench.py` | Timing harness: thread pinning (Linux, Windows; threads only on macOS), warmup, >= 5 ms trials, paired interleaved timing, bootstrap CIs |
| `code/sparse_layers.py` | MLP, attention and conv blocks under the four sparsity implementations |
| `code/blog_walkthrough.py` | The code shown in the article, sections 1-7 |
| `code/01_*` - `code/11_*` | Numbered experiments and summaries (docstring at the top of each) |
| `results/` | Captured stdout and raw JSON of every run (`results/superseded/` = earlier versions) |
| `images/` | Figures, drawn from the saved results |
| `PREREGISTRATION.md` | Predictions written before the runs, with outcomes |
| `SOURCES.md` | Papers and docs the article cites |

Code: MIT license (see `LICENSE`).
