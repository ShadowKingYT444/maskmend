"""Is there papyrus in the blank ranges, or only air and the case? Measured on the ORIGINAL scan, frame by frame.

The outline does not come from this project: it is the published mask of the complete 2.4 um scan of the same scroll, carried over
with the published registration (no edge correction, no neighbour frames). Papyrus = CT above the Otsu threshold inside the outline.
The columns t-10 ... t+10 repeat the volume with a threshold that is up to 10 gray values (of 255) lower or higher.
Reference: the same numbers in the part of the scroll that the published volume does show.
Usage: end_evidence.py <pair name> <cache folder with mask_<v>.npz, ct_<v>.zarr, mask of the source> <m7|m3> <out.csv> [step]
       end_evidence.py <pair name> - - <out.csv> [step]      reads everything from the public servers"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from maskmend.masks import Chain, Packed, Transform, transfer
from maskmend.repair import Patch

name, cache, vol, dest = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4]
step = int(sys.argv[5]) if len(sys.argv) > 5 else 8
P = Patch.load(Path(__file__).resolve().parents[1] / f"patches/{name}.npz")
g, f, um = P.grid, P.grid.f, P.info["voxel_um"]
if str(cache) != "-":
    load = lambda n: (lambda z: Packed(z["bits"], z["shape"]))(np.load(cache / f"mask_{n}.npz"))
    pub, src = load(vol), load("m2")
    fn = Chain([(Transform(u), w) for u, w in P.info["source"]["transforms"]])
    ct = zarr.open_group(cache / f"ct_{vol}.zarr", mode="r")["0"]
    outline = lambda k: transfer(src, 16, 7.5, g, k, k + 1, fn)[0] > 0.5
    gray = lambda k: ct[k]
    shown = lambda k: pub.frames(k, k + 1)[0]
else:
    from maskmend.io import open_original
    from maskmend.masks import read_mask_frames
    from maskmend.plan import Source
    from maskmend.relation import window
    o, s_ = open_original(P.info["original"]), Source(P.info["source"], g)
    outline = lambda k: s_.soft(k, k + 1)[0] > 0.5
    shown = lambda k: read_mask_frames(P.info["masked"], g, k, k + 1)[0]

    def gray(k):
        z = min(k * f, o.shape[0] - 1)
        a = np.concatenate([o._rows(z, j) for j in range(o.nchunks[1])]) if hasattr(o, "_rows") else o.read(z, z + 1)[0]
        a = window(a[:g.shape[1], :g.shape[2]], *P.info["window"]).astype("f4")
        a = np.pad(a, [(0, -n % f) for n in a.shape], mode="edge")
        return a.reshape(a.shape[0] // f, f, a.shape[1] // f, f).mean((1, 3))
mid = 3 * g.frames // 5                                                        # an intact frame: Otsu threshold papyrus / air
THR = cv2.threshold(gray(mid)[outline(mid)].astype('u1').reshape(-1, 1), 0, 255, cv2.THRESH_OTSU)[0]
print('papyrus threshold', THR, flush=True)
cell = (f * um * 1e-4) ** 3                                                    # cm3
rows = []
for k in range(0, g.frames, step):
    s, u, m = outline(k), gray(k), shown(k)
    c = u > THR
    w = [f"{a}-{b}" for a, b in P.gaps if a <= k * f < b]
    rows.append(dict(k=k, z=k * f, where=w[0] if w else "shown", outline_cm3=s.sum() * cell * step, papyrus_cm3=(s & c).sum() * cell * step,
                     papyrus_shown_cm3=(s & c & m).sum() * cell * step, fill=(s & c).sum() / max(s.sum(), 1), mean_ct_in=float(u[s].mean()) if s.any() else 0,
                     threshold=THR, **{f"papyrus_cm3_t{d:+d}": (s & (u > THR + d)).sum() * cell * step for d in (-10, -5, 5, 10)}))
d = pd.DataFrame(rows)
d.to_csv(dest, index=False)
t = d.groupby("where")[["outline_cm3", "papyrus_cm3", "papyrus_shown_cm3"]].sum()
t["lost_pct"] = 100 * (1 - t.papyrus_shown_cm3 / t.papyrus_cm3)
t["fill_median"] = d[d.outline_cm3 > 0].groupby("where").fill.median()
t["z_with_papyrus"] = d[d.papyrus_cm3 > 0].groupby("where").z.agg(lambda q: f"{q.min()}-{q.max()}")
t["share_of_scroll_pct"] = 100 * t.papyrus_cm3 / t.papyrus_cm3.sum()
pd.set_option("display.width", 220)
print(t.round(3).to_string())
for c in [c for c in d if c.startswith('papyrus_cm3')]:                         # share of the scroll in the blank ranges, for each threshold
    q = d.groupby('where')[c].sum()
    print(c, round(100 * (1 - q['shown'] / q.sum()), 2), '% blank,', round(q.sum(), 2), 'cm3 in all')
