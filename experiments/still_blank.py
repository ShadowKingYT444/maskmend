"""Which material lies at the traced surface points that are still blank after the repair? Papyrus, film or air: decided by eye on the original scan.
The rule is in DETAILS.md. The crops show CT data, so the picture is only for your own use.
Usage: still_blank.py sample <cache> <tifxyz folder with idx.json> <points.csv> <montage.png> [points]
       still_blank.py count <points.csv with a filled column "label">"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from maskmend.io import open_original
from maskmend.relation import window
from maskmend.repair import Patch


def draw(cache, folder, dest, fig, n=96):
    P = Patch.load(Path(__file__).resolve().parents[1] / "patches/PHerc1667-7.91um.npz")
    f, pts, traced = P.grid.f, [], 0
    for key, e in json.load(open(Path(folder, "idx.json"))).items():
        if "m7" not in e or "merged" in e["id"]:
            continue
        q = np.stack([tifffile.imread(Path(folder, f"{key}_m7_{c}.tif")) for c in "zyx"], -1).reshape(-1, 3).astype(float)
        q = np.floor(q[(q > 0).all(1)] + 0.5).astype(int)
        q = q[(q < P.info["shape"]).all(1)]
        for (a, b), st in zip(P.gaps, P.stacks):
            s = q[(q[:, 0] >= a) & (q[:, 0] < b)]
            traced += len(s)
            s = s[~st[(P.grid.frame(s[:, 0]) - st.first, s[:, 1] // f, s[:, 2] // f)]]
            pts.append(pd.DataFrame(s, columns=["z", "y", "x"]).assign(segment=e["id"], slab=f"{a}-{b}"))
    d = pd.concat(pts, ignore_index=True)
    print("traced points in the slabs", traced, "still blank", len(d), round(100 * len(d) / traced, 1), "%")
    d = d.iloc[np.random.default_rng(11).choice(len(d), int(n), replace=False)].reset_index(drop=True)
    o, tiles, r = open_original(P.info["original"]), [], 60
    for i, p in d.iterrows():
        a = np.zeros((2 * r + 1,) * 2, "u1")
        y0, x0 = max(p.y - r, 0), max(p.x - r, 0)
        b = window(o.read(p.z, p.z + 1, (y0, p.y + r + 1, x0, p.x + r + 1))[0], *P.info["window"])
        a[y0 - p.y + r:y0 - p.y + r + b.shape[0], x0 - p.x + r:x0 - p.x + r + b.shape[1]] = b
        d.loc[i, "gray_at_point"] = int(a[r, r])
        t = cv2.cvtColor(cv2.resize(np.clip(a * 1.6, 0, 255).astype("u1"), (242, 242), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
        cv2.circle(t, (121, 121), 8, (0, 230, 0), 1)
        cv2.putText(t, f"{i} z{p.z}", (4, 14), 0, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(cv2.copyMakeBorder(t, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=(90, 90, 90)))
    cv2.imwrite(fig, np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles) // 8 * 8, 8)]))
    d["label"] = ""
    d.to_csv(dest, index=False)


def count(path):
    from scipy.stats import beta
    c = pd.read_csv(path).label.value_counts()
    n, k = int(c.sum()), int(c.get("papyrus", 0))
    print(c.to_dict(), "papyrus %.1f %%, 95 %% interval %.1f to %.1f %%" % (100 * k / n, 100 * (beta.ppf(0.025, k, n - k + 1) if k else 0), 100 * (beta.ppf(0.975, k + 1, n - k) if k < n else 1)))


{"sample": draw, "count": count}[sys.argv[1]](*sys.argv[2:])
