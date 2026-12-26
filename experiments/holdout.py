"""Hold-out test. Blank an intact slab of the published mask, rebuild it, compare with the published mask.

Slabs are the original tracker batches (7.91 um: 96 frames) or slabs with the thickness of each real gap (3.24 um).
Development slabs were used to choose the method; the numbers in the README are from the test slabs only.
Usage: holdout.py two|one|cross  <volume>  <cache folder>  <out.csv>
Cache: mask_<v>.npz (bits, shape) for v in m7, m3, m2 and ct_<v>.zarr (original CT averaged on the mask grid, u8)."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from maskmend.masks import Chain, Packed, Transform, clean, reconstruct, score, transfer
from maskmend.plan import load_pair
from maskmend.relation import Grid

mode, vol, cache, dest = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4]
P = Path(__file__).resolve().parents[1] / "pairs"
PAIR = load_pair(P / {"m7": "PHerc1667-7.91um.json", "m3": "PHerc1667-3.24um.json"}[vol])
SHAPE, F = {"m7": ((11173, 3340, 3440), 4), "m3": ((26132, 7960, 8120), 8)}[vol]


def packed(n):
    z = np.load(cache / f"mask_{n}.npz")
    return Packed(z["bits"], z["shape"])


grid, um = Grid(F, SHAPE), F * PAIR["voxel_um"]
M, SRC = packed(vol), packed("m2")
ct = zarr.open_group(cache / f"ct_{vol}.zarr", mode="r")["0"]
fn = Chain([(Transform(u), w) for u, w in PAIR["source"]["transforms"]])
true = lambda k: clean(M.frames(k, k + 1)[0])


def soft_all(k0, k1, src=SRC, f=16, z0=7.5, mapfn=fn):
    s = transfer(src, f, z0, grid, k0, k1, mapfn)
    return lambda a, b: s[a - k0:b - k0]


mid = {"m7": 1500, "m3": 1700}[vol]
c = ct[mid][M.frames(mid, mid + 1)[0]]
THR = cv2.threshold(c.reshape(-1, 1), 0, 255, cv2.THRESH_OTSU)[0]
print("papyrus threshold (Otsu, windowed u8)", THR, flush=True)
rows = []


def add(split, a, n, k, name, pred):
    rows.append(dict(split=split, start=a, frames=n, k=k, method=name, **score(pred, true(k), ct[k] > THR, um)))


def two(slabs, step):
    for split, a, n in slabs:
        b = a + n
        before, after = true(a - 1), true(b)
        ks = list(range(a + step // 2, b, step))
        cache = {}

        def soft(k, k1):
            if k not in cache:
                cache[k] = soft_all(k, k + 1)(k, k + 1)
            return cache[k]
        plain = reconstruct(a, b, before, after, only=ks)
        res = reconstruct(a, b, before, after, soft, only=ks)
        for k in ks:
            add(split, a, n, k, "nearest good slice", before if k - a < b - k else after)
            add(split, a, n, k, "signed distance interpolation", plain[k - a])
            add(split, a, n, k, "transfer only", clean(soft(k, k + 1)[0] > 0.5))
            add(split, a, n, k, "transfer + edge residual", res[k - a])
        print(split, a, n, pd.DataFrame(rows).query("start==@a and frames==@n").groupby("method").iou.mean().round(4).to_dict(), flush=True)
        pd.DataFrame(rows).to_csv(dest, index=False)


def one(slabs, step):
    for split, a, n, side in slabs:
        b = a + n
        before, after = (true(a - 1), None) if side == "before" else (None, true(b))
        soft = soft_all(a - 1, b + 1)
        for name, decay in (("transfer only", 1e-6), ("residual held", None), ("residual decays over 32", 32), ("residual decays over 96", 96)):
            m = reconstruct(a, b, before, after, soft, decay=decay)
            for k in range(a + step // 2, b, step):
                add(split, a, n, k, name, m[k - a])
                rows[-1]["distance"] = k - a + 1 if side == "before" else b - k
        print(split, a, n, side, pd.DataFrame(rows).query("start==@a").groupby("method").iou.mean().round(4).to_dict(), flush=True)
        pd.DataFrame(rows).to_csv(dest, index=False)


if mode == "two" and vol == "m7":
    dev = (672, 1344, 1632, 2016, 2304)
    two([("dev" if a in dev else "test", a, 96) for a in [k * 96 for k in (*range(6, 10), *range(13, 26))]], 6)
elif mode == "two":
    good = [(100, 222), (354, 1390), (1410, 2414), (2450, 3090)]
    slabs = []
    for n, pos in ((16, range(420, 3080, 260)), (32, range(480, 3040, 260)), (48, range(540, 3000, 320)), (64, range(600, 3000, 360))):
        ok = [a // 16 * 16 for a in pos if any(g0 < a // 16 * 16 - 1 and a // 16 * 16 + n + 1 < g1 for g0, g1 in good)]
        slabs += [("dev" if i % 4 == 1 else "test", a, n) for i, a in enumerate(ok)]
    two(slabs, 4)
elif mode == "one":
    one([("dev", 480, 480, "after"), ("dev", 2112, 384, "before"), ("test", 1152, 480, "after"), ("test", 1728, 480, "after"),
         ("test", 1536, 480, "before"), ("test", 1248, 288, "before")], 12)
d = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(d.drop(columns=["start", "k"]).groupby(["split", "frames", "method"]).mean().round(3).to_string())
