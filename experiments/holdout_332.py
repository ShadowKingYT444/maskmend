"""Open-end hold-out on PHerc. 332: does a second source scan help? Slabs of 96 mask frames next to the two real gaps (intact in the
published volume) are blanked and rebuilt from one side only, as at a real end. Sources: 2.4 um mask alone, 3.24 um mask alone, both joined.
Usage: holdout_332.py <out.csv>"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from maskmend.io import Array, open_original
from maskmend.masks import clean, read_mask_frames, reconstruct, score
from maskmend.plan import OPEN_END_MM, Source, join, load_pair
from maskmend.relation import Grid, window

pair = load_pair(Path(__file__).resolve().parents[1] / "pairs/PHerc0332-7.91um.json")
o = open_original(pair["original"])
g = Grid(4, Array(pair["masked"], 0).shape)
main = {k: v for k, v in pair["source"].items() if k != "also"}
SRC = {"2.4 um mask": Source(main, g), "3.24 um mask": Source(pair["source"]["also"][0], g)}
rows = []
for a, side in ((96, "after"), (192, "after"), (480, "after"), (2240, "before"), (2144, "before"), (1824, "before")):
    b = a + 96
    edge = clean(read_mask_frames(pair["masked"], g, *((b, b + 1) if side == "after" else (a - 1, a)))[0])
    frames = list(range(a + 8, b, 16))
    true = {k: clean(read_mask_frames(pair["masked"], g, k, k + 1)[0]) for k in frames}
    ct = {}
    for k in frames:
        full = np.concatenate([o._rows(k * 4, j) for j in range(o.nchunks[1])])[:g.shape[1], :g.shape[2]]
        u = window(full, 12160, 56960).astype("f4")
        u = np.pad(u, ((0, -u.shape[0] % 4), (0, -u.shape[1] % 4)), mode="edge")
        ct[k] = u.reshape(u.shape[0] // 4, 4, u.shape[1] // 4, 4).mean((1, 3)) > 71
    soft = {n: s.soft(a - 1, b + 1) for n, s in SRC.items()}
    soft["both joined"] = soft["2.4 um mask"].copy()
    join(soft["both joined"], soft["3.24 um mask"])
    for name, q in soft.items():
        m = reconstruct(a, b, None if side == "after" else edge, edge if side == "after" else None, lambda c, d: q[c - a + 1:d - a + 1],
                        decay=OPEN_END_MM * 1000 / (4 * 7.91))
        for k in frames:
            rows.append(dict(start=a, side=side, k=k, z=k * 4, source=name, **score(m[k - a], true[k], ct[k], 4 * 7.91)))
    d = pd.DataFrame(rows)
    d.to_csv(sys.argv[1], index=False)
    print(d.query("start == @a").groupby("source")[["iou", "border_p95_um", "papyrus_lost_pct", "extra_bright_pct"]].mean().round(3).to_string(), a, side, flush=True)
print(d.groupby("source")[["iou", "border_mean_um", "border_p95_um", "papyrus_lost_pct", "extra_bright_pct"]].agg(["mean", "max"]).round(3).to_string())
