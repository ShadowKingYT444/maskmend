"""Raw evidence, slice by slice, for blank ranges: the published masked volume against the unmasked original.
For each z: share of zero voxels in the published slice (whole slice, and inside the scroll outline), and what the original holds there.
The outline is the published mask of another scan of the same scroll, moved with the published registration.
Usage: slice_evidence.py <pair name> <out.csv> <out.jpg> <z> [z ...]"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from maskmend.io import Array, open_original
from maskmend.plan import Source
from maskmend.relation import window
from maskmend.repair import Patch

name, dest, fig = sys.argv[1:4]
P = Patch.load(Path(__file__).resolve().parents[1] / f"patches/{name}.npz")
m, o, g = Array(P.info["masked"], 0), open_original(P.info["original"]), P.grid
src = Source(P.info["source"], g)
rows, ims = [], []
for z in map(int, sys.argv[4:]):
    k = int(g.frame(z))
    pub = m.read(z, z + 1)[0]
    full = np.concatenate([o._rows(z, j) for j in range(o.nchunks[1])]) if hasattr(o, "_rows") else o.read(z, z + 1)[0]
    w = window(full[:pub.shape[0], :pub.shape[1]], *P.info["window"])
    s = (src.soft(k, k + 1)[0] > 0.5).repeat(g.f, 0).repeat(g.f, 1)[:pub.shape[0], :pub.shape[1]]
    gap = [f"{a}-{b - 1}" for a, b in P.gaps if a <= z < b]
    rows.append(dict(z=z, blank_range=gap[0] if gap else "", published_zero_pct=100 * float((pub == 0).mean()),
                     outline_area_cm2=float(s.sum()) * (P.info["voxel_um"] * 1e-4) ** 2,
                     published_zero_in_outline_pct=100 * float((pub[s] == 0).mean()) if s.any() else np.nan,
                     original_zero_pct=100 * float((full == 0).mean()), original_papyrus_in_outline_pct=100 * float((w[s] > 71).mean()) if s.any() else np.nan))
    print(rows[-1], flush=True)
    pair = []
    for im, t in ((pub, "published"), (w, "original")):
        q = cv2.resize(im, (420, round(420 * im.shape[0] / im.shape[1])), interpolation=cv2.INTER_AREA)
        q = np.clip(q.astype(int) * 2, 0, 255).astype("u1")
        lab = np.full((30, 420), 255, "u1")
        cv2.putText(lab, f"{t}, z {z}", (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.58, 25, 1, cv2.LINE_AA)
        pair.append(np.vstack([lab, q]))
    ims.append(np.vstack(pair))
pd.DataFrame(rows).to_csv(dest, index=False)
cv2.imwrite(fig, np.hstack([np.pad(i, ((0, 0), (0, 6)), constant_values=255) for i in ims]), [cv2.IMWRITE_JPEG_QUALITY, 86])
