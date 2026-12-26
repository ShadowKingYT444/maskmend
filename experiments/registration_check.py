"""How good is the published registration inside the blank ranges? Its landmarks come from the masked volume, so there are none there.
At random papyrus positions, a block of the ORIGINAL scan (96 voxels wide) is matched with the other scan, moved by the published transform.
The shift with the best normalized correlation is the local registration error.
Usage: registration_check.py <pair name> <out.csv> [positions per range]"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ni

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from maskmend.io import Array, open_original
from maskmend.masks import Chain, Transform, read_mask_frames
from maskmend.repair import Patch

name, dest, n = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8
P = Patch.load(Path(__file__).resolve().parents[1] / f"patches/{name}.npz")
g, um = P.grid, P.info["voxel_um"]
o, src = open_original(P.info["original"]), Array(P.info["source"]["masked"], 2)
fn = Chain([(Transform(u), w) for u, w in P.info["source"]["transforms"]])
rng = np.random.default_rng(0)
B, M = 24, 20                       # half block and search range, in steps of 2 voxels
mid = g.shape[0] // 2
ranges = [(f"blank {a}-{b}", a, b, i) for i, (a, b) in enumerate(P.gaps)] + [("shown", mid - 1500, mid + 1500, None)]
rows = []
for label, a, b, i in ranges:
    got = tries = 0
    while got < n and tries < 6 * n:
        tries += 1
        z = int(rng.integers(max(a, 60), min(b, g.shape[0] - 60)))
        k = int(g.frame(z))
        m = P.stacks[i].frames(k, k + 1)[0] if i is not None else read_mask_frames(P.info["masked"], g, k, k + 1)[0]
        m = ni.binary_erosion(m, iterations=16)
        c = np.argwhere(m)
        if not len(c):
            continue
        y, x = c[rng.integers(len(c))] * g.f
        lo = np.array([z, y, x]) - 2 * B
        if (lo < 0).any() or (lo + 4 * B > o.shape).any():
            continue
        box = np.zeros((4 * B,) * 3, "f4")
        for q in np.ndindex(*(((lo + 4 * B - 1) // 128 - lo // 128 + 1))):
            kk = lo // 128 + q
            s0, s1 = np.maximum(lo, kk * 128), np.minimum(lo + 4 * B, kk * 128 + 128)
            ch = o.chunk_slices(tuple(int(v) for v in kk), int(s0[0] - kk[0] * 128), int(s1[0] - kk[0] * 128))
            if ch is not None:
                box[tuple(slice(u - w, v - w) for u, v, w in zip(s0, s1, lo))] = ch[:, s0[1] - kk[1] * 128:s1[1] - kk[1] * 128, s0[2] - kk[2] * 128:s1[2] - kk[2] * 128]
        fixed = box.reshape(2 * B, 2, 2 * B, 2, 2 * B, 2).mean((1, 3, 5))
        t = (np.arange(-(B + M), B + M) + 0.5) * 2 - 0.5
        zz, yy, xx = np.meshgrid(z + t, y + t, x + t, indexing="ij")
        p = fn(np.stack([xx, yy, zz], -1).reshape(-1, 3).astype(float))[:, ::-1]
        p = (p + 0.5) / 4 - 0.5
        l, h = np.floor(p.min(0)).astype(int) - 1, np.ceil(p.max(0)).astype(int) + 2
        v = src.read(l[0], h[0], (l[1], h[1], l[2], h[2])).astype("f4")
        if v.shape != tuple(h - l) or (v > 0).mean() < 0.9:
            continue
        moving = ni.map_coordinates(ni.gaussian_filter(v, 0.8), (p - l).T, order=1).reshape(zz.shape)
        f = fixed - fixed.mean()
        S = moving.shape
        F = np.fft.rfftn(moving)
        num = np.fft.irfftn(F * np.conj(np.fft.rfftn(f, S)), S)
        box1 = np.fft.rfftn(np.ones(f.shape), S)
        s1, s2 = np.fft.irfftn(F * np.conj(box1), S), np.fft.irfftn(np.fft.rfftn(moving ** 2) * np.conj(box1), S)
        cc = (num / np.sqrt(np.maximum(s2 - s1 ** 2 / f.size, 1e-3) * (f ** 2).sum()))[:2 * M + 1, :2 * M + 1, :2 * M + 1]
        pk = np.array(np.unravel_index(cc.argmax(), cc.shape))
        d = (pk - M) * 2.0
        rows.append(dict(where=label, z=z, y=int(y), x=int(x), ncc=float(cc.max()), dz=d[0], dy=d[1], dx=d[2], shift_um=float(np.linalg.norm(d) * um),
                         ncc_without_shift=float(cc[M, M, M])))
        got += 1
    print(label, got, "positions", flush=True)
    pd.DataFrame(rows).to_csv(dest, index=False)
d = pd.DataFrame(rows)
good = d[d.ncc > 0.5]
print(good.groupby("where").agg(n=("ncc", "size"), ncc=("ncc", "median"), shift_um_median=("shift_um", "median"), shift_um_max=("shift_um", "max")).round(2).to_string())
print("rejected (correlation below 0.5):", len(d) - len(good))
