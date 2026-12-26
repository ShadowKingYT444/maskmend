"""Real-data check of the repair path. Take slabs where the published volume is intact, blank them on paper, repair them with the
*published* mask, and compare every byte with the published chunks at several levels. Any difference means the relation is wrong.
Usage: bit_exact.py <pair name> <out.json> [chunks per level]"""
import concurrent.futures as cf
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from maskmend.masks import Packed, read_mask_frames
from maskmend.plan import load_pair, probe
from maskmend.relation import Grid
from maskmend.io import Array
from maskmend.repair import Builder, Patch

R = Path(__file__).resolve().parents[1]
pair, n = load_pair(R / "pairs" / f"{sys.argv[1]}.json"), int(sys.argv[3]) if len(sys.argv) > 3 else 6
info = probe(pair["masked"], pair["original"])
g = Grid(info["mask_grid"], Array(pair["masked"], 0).shape)
gaps = Patch.load(R / "patches" / f"{sys.argv[1]}.npz").gaps


def published(v, keys):
    """The keys whose chunk exists on the server, in the same order. Reads the folder lists, not the chunks."""
    rows = sorted({k[:2] for k in keys})
    with cf.ThreadPoolExecutor(8) as ex:
        names = dict(zip(rows, ex.map(lambda r: set(v._listdir(f"{r[0]}/{r[1]}") or []), rows)))
    return [k for k in keys if str(k[2]) in names[k[:2]]]


rng = np.random.default_rng(0)
res = {}
for frac in (0.25, 0.5, 0.75):
    k0 = int(g.frames * frac)
    n_fr = 128 // g.f
    while any(a < g.zrange(k0 - 16, k0 + 2 * n_fr)[1] and g.zrange(k0 - 16, k0)[0] < b for a, b in gaps):
        k0 += 16
    m = read_mask_frames(pair["masked"], g, k0, k0 + n_fr)
    meta = dict(name="t", masked=pair["masked"], original=pair["original"], voxel_um=1, shape=list(g.shape), window=info["window"],
                mask_grid=g.f, gaps=[dict(kind="inside", frames=[k0, k0 + n_fr], z=list(g.zrange(k0, k0 + n_fr)))], source=None)
    b = Builder(Patch(meta, [Packed.pack(m, k0)]), None)
    for lev in (0, 1, 2, 3):
        todo = published(b.levels[lev], b.touched(lev))
        for i in rng.choice(len(todo), min(len(todo), n if lev < 2 else 2 if lev == 2 else 1), replace=False):
            want = b.levels[lev].chunk(todo[i])
            got = b.chunk(lev, todo[i])
            r = res.setdefault(f"level {lev}", dict(chunks=0, voxels=0, nonzero=0, different=0, unreadable_mask=0, max_difference=0))
            r["chunks"] += 1
            r["voxels"] += want.size
            r["nonzero"] += int((want > 0).sum())
            bad = want != got
            r["different"] += int(bad.sum())
            if bad.any() and lev == 0:
                # The published mask is read from level 1. A mask cell whose level-1 voxels all round to 0 (very dark CT) looks empty.
                up = b.levels[1].chunk(tuple(i // 2 for i in todo[i]))
                o = [(j % 2) * 64 for j in todo[i]]
                l1 = np.zeros((64,) * 3, "u1") if up is None else up[o[0]:o[0] + 64, o[1]:o[1] + 64, o[2]:o[2] + 64]
                r["unreadable_mask"] += int((bad & (got == 0) & (l1.repeat(2, 0).repeat(2, 1).repeat(2, 2) == 0)).sum())
            r["max_difference"] = max(r["max_difference"], int(np.abs(want.astype(int) - got).max()))
    print(sys.argv[1], "slab z", g.zrange(k0, k0 + n_fr), res, flush=True)
json.dump(dict(info=info, result=res), open(sys.argv[2], "w"), indent=1)
