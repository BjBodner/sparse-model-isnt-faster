"""
run_when_quiet.py -- run my CPU timing steps only when the laptop is quiet and free.

Timing is meaningless while other jobs load the CPU or memory bus, and two timing
runs at once spoil each other. So each step waits until:
  * no process matching any --defer pattern is alive (e.g. the other article's timing
    launcher, or my own GPU training), and
  * background CPU load (everything except this launcher's own tree) stays below
    --max-bg % for --quiet-min minutes (same rule the other session uses: 10%).
During each step the background load is sampled; a step whose median background
load exceeds --max-bg is marked INVALID in the log (results kept, flagged).
Outputs go through a temp file, swapped in only on success.

Usage:
  python tools/run_when_quiet.py --defer "venvs[\\/]fewer-flops.*run_when_quiet" --defer "09_resnet18_gtsrb" \
      --step "results/05_field_checks.txt::code/05_field_checks.py" \
      --step "results/blog_walkthrough_07.txt::tools/run_sections.py 1 2 3 7 --pin 1" \
      --step "results/10_resnet_latency.txt::code/10_resnet_latency.py"
"""
import argparse
import os
import re
import statistics
import subprocess
import sys
import threading
import time

import psutil

ap = argparse.ArgumentParser()
ap.add_argument("--max-bg", type=float, default=10.0)
ap.add_argument("--quiet-min", type=float, default=3.0)
ap.add_argument("--max-wait-min", type=float, default=240.0)
ap.add_argument("--defer", action="append", default=[])
ap.add_argument("--step", action="append", required=True, help="OUT::script args")
a = ap.parse_args()
NCPU = psutil.cpu_count()
ME = psutil.Process()
os.makedirs("logs", exist_ok=True)
LOG = "logs/run_when_quiet.log"


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def background(sample_s=10):
    tree = [ME] + ME.children(recursive=True)
    for p in tree:
        try:
            p.cpu_percent(None)
        except psutil.Error:
            pass
    psutil.cpu_percent(None)
    time.sleep(sample_s)
    total = psutil.cpu_percent(None)
    mine = 0.0
    for p in tree:
        try:
            mine += p.cpu_percent(None)
        except psutil.Error:
            pass
    return max(0.0, total - mine / NCPU)


def deferring():
    pats = [re.compile(d) for d in a.defer]
    skip = {ME.pid} | {q.pid for q in ME.parents()}      # never defer to myself or my shell
    for p in psutil.process_iter():
        if p.pid in skip:
            continue
        try:
            c = " ".join(p.cmdline())
        except psutil.Error:
            continue
        if any(pt.search(c) for pt in pats):
            return c[-80:]
    return None


deadline = time.time() + a.max_wait_min * 60
log(f"launcher start pid {ME.pid}; defer={a.defer}; max background {a.max_bg}%")
for step in a.step:
    out, cmdline = step.split("::", 1)
    streak, need, last_note = 0, int(a.quiet_min * 6), 0
    while True:
        d = deferring()
        bg = background()
        if d is None and bg < a.max_bg:
            streak += 1
        else:
            streak = 0
            if time.time() - last_note > 600:
                log(f"waiting: {'defer to ...' + d if d else f'background {bg:.0f}%'}")
                last_note = time.time()
        if streak >= need:
            break
        if time.time() > deadline:
            log("deadline reached; running anyway (flagged)")
            break
    log(f"start {out} <- {cmdline}")
    samples, stop = [], threading.Event()
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fo:
        proc = subprocess.Popen([sys.executable, "-W", "ignore"] + cmdline.split(), stdout=fo,
                                stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONUTF8="1"))

        def sampler():
            while not stop.is_set() and proc.poll() is None:
                samples.append(background(5))
        th = threading.Thread(target=sampler, daemon=True)
        th.start()
        rc = proc.wait()
        stop.set()
        th.join(timeout=15)
    med = statistics.median(samples) if samples else float("nan")
    valid = rc == 0 and med < a.max_bg
    if rc == 0:
        os.replace(tmp, out)
    log(f"done {out}: exit {rc}, median background {med:.1f}% -> {'VALID' if valid else 'INVALID'}")
log("ALL_STEPS_DONE")
