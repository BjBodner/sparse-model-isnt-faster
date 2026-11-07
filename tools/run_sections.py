"""
run_sections.py -- run chosen "# ---- n." sections of code/blog_walkthrough.py in one
namespace, in order, exactly as a reader who copies those blocks would.

Used for section 6 (the torch.nn.utils.prune trap), which was added in the Nov 2026
revision and timed on Benjy's laptop. Sections 1-3 only define helpers, weights and
the input; `--pin 1` reproduces the pin_threads(1) call that section 4 makes.

Usage: python tools/run_sections.py 1 2 3 6 --pin 1 > results/blog_walkthrough_06.txt
"""
import argparse
import os
import re

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ap = argparse.ArgumentParser()
ap.add_argument("sections", nargs="+", type=int)
ap.add_argument("--pin", type=int, default=None, help="call pin_threads(n) before the last section")
a = ap.parse_args()

src = open(os.path.join(ROOT, "code", "blog_walkthrough.py"), encoding="utf-8").read()
parts = re.split(r"(?m)^(?=# ---- \d+\.)", src)
sec = {int(re.match(r"# ---- (\d+)\.", p).group(1)): p for p in parts if p.startswith("# ----")}
ns = {"__name__": "__main__"}
os.chdir(ROOT)
for i, n in enumerate(a.sections):
    if a.pin is not None and i == len(a.sections) - 1:
        exec(f"pin_threads({a.pin})", ns)
    exec(compile(sec[n], f"blog_walkthrough.py#section{n}", "exec"), ns)
