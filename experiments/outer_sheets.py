"""Does the mask cut the outermost sheets? Share of the traced surface points that are bright (papyrus gray value) but outside the mask,
in the rebuilt slabs and in the published slices beside them (7.91 um volume, ten mask frames in each z range).
Usage: outer_sheets.py <cache> <tifxyz folder with idx.json> <out.csv>"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from maskmend.masks import Packed
from maskmend.repair import Patch

cache, folder, dest = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
P = Patch.load(Path(__file__).resolve().parents[1] / "patches/PHerc1667-7.91um.npz")
g, q = P.grid, np.load(cache / "mask_m7.npz")
pub, ct = Packed(q["bits"], q["shape"]), zarr.open_group(cache / "ct_m7.zarr", mode="r")["0"]
idx = json.load(open(folder / "idx.json"))
RANGES = [(1000, 1300), (1300, 1600), (1600, 1910), (1922, 2200), (2200, 2600), (2600, 3400), (3400, 4218), (4226, 4600), (4610, 5200), (5200, 7000)]
surf = {}
for key, e in idx.items():
    w = e["id"].split("-")[1][:4]
    if w in ("w028", "w029", "w030", "w031", "w032", "w033", "w034", "w035", "w036", "w037"):
        x, y, z = [tifffile.imread(folder / f"{key}_m7_{c}.tif").astype("f8") for c in "xyz"]
        ok = z > 0
        surf[w] = (g.frame(np.floor(z[ok] + 0.5).astype(int)), (y[ok] // g.f).astype(int), (x[ok] // g.f).astype(int))
rows = []
for a, b in RANGES:
    i = next((n for n, (c, d) in enumerate(P.gaps) if c <= a < d), None)
    for k in np.linspace(a // 4 + 1, b // 4 - 1, 10).astype(int):
        m, c = (pub if i is None else P.stacks[i]).frames(k, k + 1)[0], ct[k]
        for w, (kk, j, l) in surf.items():
            s = kk == k
            out = ~m[j[s], l[s]]
            rows.append(dict(segment=w, z0=a, z1=b, mask="published" if i is None else "rebuilt", points=int(s.sum()), outside=int(out.sum()),
                             bright_outside=int((out & (c[j[s], l[s]] > 71)).sum())))
d = pd.DataFrame(rows).groupby(["segment", "z0", "z1", "mask"], as_index=False).sum()
d["bright_outside_pct"] = (100 * d.bright_outside / d.points).round(2)
d.to_csv(dest, index=False)
print(d.pivot_table(index="segment", columns=["z0", "mask"], values="bright_outside_pct").to_string())
