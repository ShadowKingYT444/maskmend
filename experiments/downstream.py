"""What the gaps cost in practice, before and after the repair. Two countings:
 segments  cm2 of public traced surface (tifxyz) and of public ink labels that lie on zeros, per z range
 stos      share of the public scribble points (Structure Tensor dataset labels, 2.4 um frame) that lie on zeros in the 7.91 um scan
"recovered" is counted as: zero in the published volume AND inside the rebuilt mask. Traced surfaces also run on in the air
outside the scroll; those stay zero in both and are not counted as lost.
Usage: downstream.py segments <m7|m3> <cache> <tifxyz folder with idx.json> <out.csv>
       downstream.py stos <cache> <points folder> <out.csv>       also writes <out>_summary.csv"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ni

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from maskmend.masks import Packed, Transform
from maskmend.plan import load_pair
from maskmend.repair import Patch

R = Path(__file__).resolve().parents[1]
NAME = {"m7": "PHerc1667-7.91um", "m3": "PHerc1667-3.24um"}


class Lookup:
    """Mask value at voxel positions of the published volume, before and after the repair."""

    def __init__(self, vol, cache):
        z = np.load(Path(cache) / f"mask_{vol}.npz")
        self.m, self.p = Packed(z["bits"], z["shape"]), Patch.load(R / f"patches/{NAME[vol]}.npz")
        self.g, self.um = self.p.grid, self.p.info["voxel_um"]

    def __call__(self, z, y, x):
        s = self.p.info["shape"]
        z, y, x = (np.floor(np.asarray(a, float) + 0.5).astype(np.int64) for a in (z, y, x))
        ok = (z >= 0) & (y >= 0) & (x >= 0) & (z < s[0]) & (y < s[1]) & (x < s[2])
        k, j, i = self.g.frame(z), y // self.g.f, x // self.g.f
        ok &= (k >= 0) & (k < self.m.shape[0]) & (j < self.m.shape[1]) & (i < self.m.shape[2])
        before = np.zeros(z.shape, bool)
        before[ok] = self.m[k[ok], j[ok], i[ok]]
        after, where = before.copy(), np.full(z.shape, "", object)
        for (a, b), st in zip(self.p.gaps, self.p.stacks):
            q = ok & (z >= a) & (z < b)
            where[(z >= a) & (z < b)] = f"{a}-{b}"
            if q.any():
                after[q] = st[k[q] - st.first, j[q], i[q]]
        return before, after, where


def area_map(x, y, z, um):
    ok = (z > 0) & (x > 0) & (y > 0)
    p = np.stack([x, y, z], -1)
    a = np.linalg.norm(np.cross(np.gradient(p, axis=1), np.gradient(p, axis=0)), axis=-1) * (um * 1e-4) ** 2
    inner = ni.binary_erosion(ok, border_value=1)
    a[~inner] = 0
    med = np.median(a[inner])
    return ok, np.where(ok & ~inner, med, np.minimum(a, 10 * med)) * ok


def segments(vol, cache, folder, dest):
    look, idx, rows = Lookup(vol, cache), json.load(open(Path(folder, "idx.json"))), []
    ct = None
    if (Path(cache) / f"ct_{vol}.zarr").exists():
        import zarr
        ct = zarr.open_group(Path(cache) / f"ct_{vol}.zarr", mode="r")["0"]
    for key, e in idx.items():
        if vol not in e:
            continue
        x, y, z = [tifffile.imread(Path(folder, f"{key}_{vol}_{c}.tif")).astype("f4") for c in "xyz"]
        ok, a = area_map(x, y, z, look.um)
        before, after, where = look(z, y, x)
        ink = np.zeros(ok.shape, "f4")
        if "ink" in e:
            f = Path(folder, f"{key}_{vol}_ink.npy")
            if f.exists():
                ink = np.load(f)
            else:
                import cv2
                import zarr
                g = zarr.open_group(f"https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/{e['ink']}inklabels.zarr", mode="r")
                q = g["3"][:].squeeze()
                ink = cv2.resize((q > 127 if q.max() > 1 else q > 0).astype("f4"), ok.shape[::-1], interpolation=cv2.INTER_AREA)
                np.save(f, ink)
        for w in ["", *(f"{p}-{q}" for p, q in look.p.gaps)]:
            s = ok & (where == w)
            rows.append(dict(segment=e["id"], volume=vol, where=w or "outside gaps", traced_cm2=a[s].sum(), shown_before_cm2=a[s & before].sum(),
                             shown_after_cm2=a[s & after].sum(), recovered_cm2=a[s & after & ~before].sum(), ink_cm2=(a * ink)[s].sum(),
                             ink_before_cm2=(a * ink)[s & before].sum(), ink_after_cm2=(a * ink)[s & after].sum()))
            if ct is not None and s.any():               # is the traced surface on material there? (original CT, no mask used)
                rng = np.random.default_rng(0)
                for label, t in (("inside_mask", s & after), ("outside_mask", s & ~after)):
                    n = np.flatnonzero(t)
                    if len(n) > 200:
                        n = np.sort(rng.choice(n, min(len(n), 3000), replace=False))
                        zz, yy, xx = (np.floor(v.ravel()[n] + 0.5).astype(int) for v in (z, y, x))
                        kk, jj, ii = look.g.frame(zz), yy // look.g.f, xx // look.g.f
                        t = (kk < ct.shape[0]) & (jj < ct.shape[1]) & (ii < ct.shape[2])
                        rows[-1][f"on_material_{label}"] = float((ct.vindex[kk[t], jj[t], ii[t]] > {'m7': 71, 'm3': 58}[vol]).mean())
        print(e["id"], flush=True)
        pd.DataFrame(rows).to_csv(dest, index=False)
    d = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(d.groupby("where").sum(numeric_only=True).round(2).to_string())
    print(d[d.segment.str.contains("w011")].round(2).to_string())


def stos(cache, folder, dest):
    meta, pts = json.load(open(Path(folder, "p1667.json"))), np.load(Path(folder, "p1667.npy"), mmap_mode="r")
    look = Lookup("m7", cache)
    t = Transform(load_pair(R / "pairs/PHerc1667-7.91um.json")["source"]["transforms"][0][0])
    rows, o = [], 0
    for item, label, grown, n in meta:
        a = pts[o:o + n]
        o += n
        a = np.asarray(a[::max(1, n // 2000)] if grown else a, float)
        q = t.fwd(a[:, ::-1])
        b, f, w = look(q[:, 2], q[:, 1], q[:, 0])
        rows.append(dict(item=item, label=label, grown=grown, points=n, sampled=len(a), zero_before=float((~b).mean()), zero_after=float((~f).mean()),
                         in_gap=float((w != "").mean())))
    d = pd.DataFrame(rows)
    d.to_csv(dest, index=False)
    for c in ("zero_before", "zero_after", "in_gap"):
        d[c] *= d.points
    s = d.groupby(["label", "grown"])[["points", "zero_before", "zero_after", "in_gap"]].sum()
    s["items"] = d.groupby(["label", "grown"]).size()
    for c in ("zero_before", "zero_after", "in_gap"):
        s[c + "_pct"] = 100 * s[c] / s.points
    s["items_on_zeros_before"], s["items_on_zeros_after"] = (d[d[c] > 0].groupby(["label", "grown"]).size().reindex(s.index, fill_value=0) for c in ("zero_before", "zero_after"))
    s["strokes"] = d.groupby(["label", "grown"]).item.nunique()                       # one stroke can have several rows in the label file
    s["strokes_on_zeros_before"] = d[d.zero_before > 0].groupby(["label", "grown"]).item.nunique().reindex(s.index, fill_value=0)
    s.round(4).to_csv(str(dest).replace(".csv", "_summary.csv"))
    print(s.round(3).to_string())


if sys.argv[1] == "segments":
    segments(*sys.argv[2:6])
else:
    stos(*sys.argv[2:5])
