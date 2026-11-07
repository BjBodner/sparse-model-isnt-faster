"""
08_redraw_hero.py -- redraw the hero chart from the captured log, no new timing.

Parses results/blog_walkthrough.txt (the printed output of Step 4) back into the
`results` dict and runs section 6 of blog_walkthrough.py, the plotting code shown
in the article, unchanged. Added in the Nov 2026 revision so every figure is drawn
with the same font on the same machine. Values are the printed 2-decimal ones.
Usage: python code/08_redraw_hero.py
"""
import os
import re

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
os.chdir(ROOT)
LINE = re.compile(r"^(mask|csr|structured|n:m)\s+sparsity\s+([\d.]+)%.*speedup\s+([\d.]+)x"
                  r"\s+\[95% CI ([\d.]+), ([\d.]+)\]")
results = {}
for line in open("results/blog_walkthrough.txt", encoding="utf-8"):
    m = LINE.match(line.strip())
    if m:
        impl, s, spd, lo, hi = m.groups()
        results.setdefault(impl, []).append((float(s) / 100, float(spd), float(lo), float(hi)))
results["n:m"] = [(0, 1.0, 1.0, 1.0)] + results["n:m"]     # same 0% anchor as Step 4
print({k: len(v) for k, v in results.items()})

src = open("code/blog_walkthrough.py", encoding="utf-8").read()
setup = src.split("# ---- 2.")[0]                          # imports only (section 1)
plot = re.split(r"(?m)^(?=# ---- \d+\.)", src)
plot = [p for p in plot if p.startswith("# ---- 7.")][0]
ns = {"results": results}
exec(setup.split("torch.manual_seed")[0], ns)              # imports: os, np, plt, ...
ns["results"] = results
exec(plot, ns)
print("wrote images/hero_latency_vs_sparsity.png")
