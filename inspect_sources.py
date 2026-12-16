"""
inspect_sources.py - quick look at the data (no training, takes a few seconds)

Prints, for every source (video / frame folder) in clips_cache.npz, how much
motion it has. If Normal and High_Risk sources are all mixed together in this
table, then no model can separate them with these motion features.

Run:  python inspect_sources.py
"""
from pathlib import Path
import numpy as np

CACHE = Path(__file__).resolve().parent / "clips_cache.npz"
d = np.load(CACHE)
X, g = d["X"], d["g"]

rows = []
for s in sorted(set(g)):
    clips = X[g == s].astype("float32")
    dx, dy, mag = clips[..., 0], clips[..., 1], clips[..., 2]
    cls = s.split("/")[0]
    rows.append((cls, s, len(clips),
                 float(mag.mean()),                         # average motion
                 float(np.percentile(mag, 95)),             # fastest motion
                 float(np.hypot(dx.mean(), dy.mean()) / (mag.mean() + 1e-6))))  # 1 = all move one way

rows.sort(key=lambda r: r[3])
print(f"{'class':10s} {'clips':>5s} {'avg':>6s} {'fast':>6s} {'same-dir':>8s}  source")
for cls, s, n, avg, p95, coh in rows:
    short = s if len(s) <= 62 else "..." + s[-59:]
    print(f"{cls:10s} {n:5d} {avg:6.3f} {p95:6.3f} {coh:8.2f}  {short}")

print("\nMedian 'avg' motion per class (sources sorted above from calm to fast):")
for cls in sorted(set(r[0] for r in rows)):
    v = [r[3] for r in rows if r[0] == cls]
    print(f"  {cls:10s} median {np.median(v):.3f}   min {min(v):.3f}   max {max(v):.3f}   ({len(v)} sources)")
