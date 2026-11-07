#!/bin/bash
# Runs every experiment ONE AT A TIME (they must never compete for cores),
# then builds the figures. Total runtime on a 2-core VM: roughly an hour.
set -e
cd "$(dirname "$0")"
python3 -W ignore 01_latency_sweep.py          > ../results/01_latency_sweep.txt 2>&1
python3 -W ignore 02_csr_crossover.py          > ../results/02_csr_crossover.txt 2>&1
python3 -W ignore 03_accuracy_vs_sparsity.py   > ../results/03_accuracy_vs_sparsity.txt 2>&1
(cd .. && python3 -W ignore code/blog_walkthrough.py > results/blog_walkthrough.txt 2>&1)
python3 04_figures.py                          > ../results/04_figures.txt 2>&1
echo ALL_DONE
