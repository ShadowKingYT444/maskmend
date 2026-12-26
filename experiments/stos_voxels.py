"""Real voxels under the public ink strokes, without any mask lookup. Ink points (2.4 um frame) are moved into the 7.91 um scan with the published
registration. Random points inside the blank slabs, and as many outside, are then read from the published volume, the repaired volume and the original.
Usage: stos_voxels.py <points folder> <out.json> [points]"""
import concurrent.futures as cf
import json
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
from maskmend.io import Array, open_original
from maskmend.masks import Transform
from maskmend.plan import load_pair
from maskmend.relation import window
from maskmend.repair import Builder, Patch

folder, dest, n = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2000
P = Patch.load(R / "patches/PHerc1667-7.91um.npz")
meta, pts = json.load(open(Path(folder, "p1667.json"))), np.load(Path(folder, "p1667.npy"), mmap_mode="r")
ink, o = [], 0
for _, label, grown, m in meta:
    if label == "ink" and not grown:
        ink.append(np.asarray(pts[o:o + m], float))
    o += m
ink = np.concatenate(ink)
q = Transform(load_pair(R / "pairs/PHerc1667-7.91um.json")["source"]["transforms"][0][0]).fwd(ink[:, ::-1])
v = np.floor(q[:, ::-1] + 0.5).astype(int)                                   # z, y, x: nearest voxel
inside = np.zeros(len(v), bool)
for a, b in P.gaps:
    inside |= (v[:, 0] >= a) & (v[:, 0] < b)
rng = np.random.default_rng(0)
b, pub, orig = Builder(P, None), Array(P.info["masked"], 0), open_original(P.info["original"])


def read(k):
    """The same chunk from the three volumes; a chunk that does not exist is zeros."""
    f = lambda c: np.zeros((128,) * 3, "u1") if c is None else c
    raw = orig.chunk(k)
    return f(pub.chunk(k)), f(b.chunk(0, k)), f(None if raw is None else window(raw, *P.info["window"]))


res = dict(ink_points=len(v), in_slabs=int(inside.sum()))
for name, sel in (("in the slabs", np.flatnonzero(inside)), ("outside the slabs", np.flatnonzero(~inside))):
    s = v[rng.choice(sel, min(n, len(sel)), replace=False)]
    keys, idx = np.unique(s // 128, axis=0, return_inverse=True)
    got = np.zeros((3, len(s)), int)
    with cf.ThreadPoolExecutor(3) as ex:
        for i, three in enumerate(ex.map(read, [tuple(int(t) for t in k) for k in keys])):
            w = np.flatnonzero(idx.ravel() == i)
            z, y, x = (s[w] % 128).T
            got[:, w] = [c[z, y, x] for c in three]
    a, r, c = got
    res[name] = dict(points=len(s), chunks=len(keys), published_zero=int((a == 0).sum()), repaired_zero=int((r == 0).sum()), original_zero=int((c == 0).sum()),
                     repaired_equals_original=int((r == c).sum()), published_equals_original=int((a == c).sum()))
    print(name, res[name], flush=True)
json.dump(res, open(dest, "w"), indent=1)
