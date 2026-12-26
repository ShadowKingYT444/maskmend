"""Check the rebuilt mask inside the REAL gaps with a third, independent mask.

The two 2023 masks were tracked separately and their gaps do not overlap everywhere. So the published 3.24 um mask can judge
the rebuilt 7.91 um mask inside its gaps, and the other way round. The same comparison on intact slabs gives the ceiling:
how well two published masks agree with each other.
Usage: real_gap_check.py <m7|m3> <cache folder> <out.csv>"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from maskmend.masks import Chain, Packed, Transform, clean, score, transfer
from maskmend.plan import load_pair
from maskmend.relation import Grid
from maskmend.repair import Patch

vol, cache, dest = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
R = Path(__file__).resolve().parents[1]
name = {"m7": "PHerc1667-7.91um", "m3": "PHerc1667-3.24um"}
P, Q = Patch.load(R / f"patches/{name[vol]}.npz"), Patch.load(R / f"patches/{name['m3' if vol == 'm7' else 'm7']}.npz")
r1 = Transform(load_pair(R / "pairs/PHerc1667-3.24um.json")["source"]["transforms"][0][0])        # 3.24 um -> 7.91 um
fn = Chain([(r1, "inv" if vol == "m7" else "fwd")])
load = lambda n: (lambda z: Packed(z["bits"], z["shape"]))(np.load(cache / f"mask_{n}.npz"))
own, other = load(vol), load("m3" if vol == "m7" else "m7")
ct = zarr.open_group(cache / f"ct_{vol}.zarr", mode="r")["0"]
g, og, um = P.grid, Q.grid, P.grid.f * P.info["voxel_um"]


def usable(k):
    """The other mask must be a published, intact one at this height (whole tilted slice)."""
    p = np.array([[x, y, k * g.f - 0.5] for y in (300, g.shape[1] - 300) for x in (300, g.shape[2] - 300)], float)
    z = fn(p)[:, 2]
    a, b = z.min() - 40, z.max() + 40
    return a > 0 and b < og.shape[0] and not Q.touches(int(a), int(b))


rows = []
for k in range(8, g.frames - 8, 8):
    if not usable(k):
        continue
    i = [n for n, x in enumerate(P.info["gaps"]) if x["frames"][0] <= k < x["frames"][1]]
    mine = P.stacks[i[0]].frames(k, k + 1)[0] if i else clean(own.frames(k, k + 1)[0])
    ref = clean(transfer(other, og.f, -0.5, g, k, k + 1, fn)[0] > 0.5)
    if min(mine.sum(), ref.sum()) < 2000:
        continue
    rows.append(dict(k=k, z=k * g.f, where=f"gap {P.gaps[i[0]]}" if i else "intact", **score(mine, ref, ct[k] > {'m7': 71, 'm3': 58}[vol], um)))
d = pd.DataFrame(rows)
d.to_csv(dest, index=False)
print(d.drop(columns=["k", "z"]).groupby("where").agg(["mean"]).round(3).to_string())
print(d.groupby("where").iou.describe().round(4).to_string())
