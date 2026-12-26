"""The reader without an overlay makes level 2 and coarser from the pyramid of the original. How far is this from the exact values?
Compares the reader without and with a written overlay on slices through the middle slab of the 7.91 um volume.
Usage: approx_levels.py <overlay folder> <out.json>"""
import json
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
from maskmend.reader import open_repaired

p = str(R / "patches/PHerc1667-7.91um.npz")
a, b = open_repaired(p), open_repaired(p, overlay=sys.argv[1])
r = {}
for lev in (0, 1, 2, 3, 4, 5):
    z = 4400 >> lev
    n = min(1024, 3300 >> lev)
    y = max(0, (1500 >> lev) - n // 2)
    q, e = (np.asarray(v[str(lev)][z, y:y + n, y:y + n]).astype(int) for v in (a, b))
    d = np.abs(q - e)
    r[f"level {lev}"] = dict(voxels=int(d.size), different_pct=float(100 * (d > 0).mean()), mean_abs_diff=float(d.mean()), p99=float(np.quantile(d, 0.99)), max=int(d.max()),
                             zero_against_nonzero_pct=float(100 * ((q == 0) != (e == 0)).mean()))
    print(lev, r[f"level {lev}"], flush=True)
json.dump(r, open(sys.argv[2], "w"), indent=1)
