"""Figures of the README. All before/after pairs use the same slice, the same scale and the same gray window.
Usage: figures.py section <pair name> <overlay or -> <level> <out.jpg> [y as a fraction] [gain]
       figures.py outlines <pair name> <cache or -> <m7|m3|-> <out.jpg> <z> [z ...]
       figures.py surface <pair name> <overlay or -> <x.tif y.tif z.tif prefix> <row0> <row1> <col0> <col1> <out.jpg> [gain]
       figures.py chart <holdout csv> <out.png>"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from maskmend.io import Array
from maskmend.reader import open_repaired
from maskmend.repair import Patch

R = Path(__file__).resolve().parents[1]
FONT = cv2.FONT_HERSHEY_SIMPLEX


def bar(w, texts, h=40, fg=25):
    im = np.full((h, w), 255, "u1")
    for x, t in texts:
        cv2.putText(im, t, (int(x), h - 13), FONT, 0.62, fg, 1, cv2.LINE_AA)
    return im


def scale_bar(im, um_per_px, mm, x=12, y=None):
    y = im.shape[0] - 14 if y is None else y
    n = int(round(mm * 1000 / um_per_px))
    cv2.rectangle(im, (x, y), (x + n, y + 5), 255, -1)
    cv2.putText(im, f"{mm:g} mm", (x, y - 8), FONT, 0.55, 255, 1, cv2.LINE_AA)


def section(name, overlay, level, dest, frac="0.5", gain="1.6"):
    """Cut along the height. `gain` brightens both sides by the same factor."""
    level, p = int(level), Patch.load(R / f"patches/{name}.npz")
    a = Array(p.info["masked"], level)
    y = int(a.shape[1] * float(frac))
    before = a.read(0, a.shape[0], (y, y + 1, 0, a.shape[2]))[:, 0]
    after = np.asarray(open_repaired(p, None if overlay == "-" else overlay)[str(level)][:, y])
    um = p.info["voxel_um"] * 2 ** level
    w = before.shape[1]
    marks = np.full((before.shape[0], 90), 255, "u1")
    for z0, z1 in p.gaps:
        q0, q1 = z0 / 2 ** level, z1 / 2 ** level
        cv2.rectangle(marks, (72, int(q0)), (80, int(q1)), 25, -1)
        cv2.putText(marks, str(z0), (2, int(max(12, q0 + 12))), FONT, 0.45, 25, 1, cv2.LINE_AA)
        if q1 - q0 > 26:
            cv2.putText(marks, str(z1), (2, int(q1) - 2), FONT, 0.45, 25, 1, cv2.LINE_AA)
    b, c = (np.clip(q * float(gain), 0, 255).astype("u1") for q in (before, after))
    scale_bar(b, um, 10)
    scale_bar(c, um, 10)
    body = np.hstack([marks, b, np.full((b.shape[0], 12), 255, "u1"), c])
    head = bar(body.shape[1], [(2, "z"), (92, "published masked volume"), (104 + w, "repaired")])
    cv2.imwrite(dest, np.vstack([head, body]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(dest, body.shape, "blank columns before", int((before.max(1) == 0).sum()), "after", int((after.max(1) == 0).sum()))


def outlines(name, cache, vol, dest, *zs):
    from maskmend.io import open_original
    from maskmend.relation import window
    p = Patch.load(R / f"patches/{name}.npz")
    f, (H, W) = p.grid.f, p.grid.yx
    if cache == "-":                       # slices of the original TIFF stack or zarr
        o = open_original(p.info["original"])

        def slice_(k):
            z = min(k * f, o.shape[0] - 1)
            full = np.concatenate([o._rows(z, j) for j in range(o.nchunks[1])]) if hasattr(o, "_rows") else o.read(z, z + 1)[0]
            u = window(full[:p.info["shape"][1], :p.info["shape"][2]], *p.info["window"])
            return cv2.resize(u, (W, H), interpolation=cv2.INTER_AREA)
    else:
        import zarr
        ct = zarr.open_group(Path(cache) / f"ct_{vol}.zarr", mode="r")["0"]
        slice_ = lambda k: ct[k]
    out = []
    for z in map(int, zs):
        k = int(p.grid.frame(z))
        i = [n for n, (a, b) in enumerate(p.gaps) if a <= z < b][0]
        m = p.stacks[i].frames(k, k + 1)[0]
        im = cv2.cvtColor(np.clip(slice_(k).astype(int) * 2, 0, 255).astype("u1"), cv2.COLOR_GRAY2BGR)
        cs, _ = cv2.findContours(m.astype("u1"), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(im, cs, -1, (70, 70, 236), 3)
        im = cv2.resize(im, None, fx=480 / im.shape[1], fy=480 / im.shape[1], interpolation=cv2.INTER_AREA)
        cv2.putText(im, f"z {z}", (10, 28), FONT, 0.75, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(im, f"z {z}", (10, 28), FONT, 0.75, (255, 255, 255), 1, cv2.LINE_AA)
        out.append(im)
    n = 4 if len(out) % 4 == 0 else 3
    cv2.imwrite(dest, np.vstack([np.hstack(out[i:i + n]) for i in range(0, len(out), n)]), [cv2.IMWRITE_JPEG_QUALITY, 86])
    print(dest)


def surface(name, overlay, prefix, r0, r1, c0, c1, dest, gain="1.6"):
    """Render of a traced surface (tifxyz, 20-voxel grid) from pyramid level 2, one layer, before and after."""
    import tifffile
    from scipy.ndimage import map_coordinates
    r0, r1, c0, c1 = map(int, (r0, r1, c0, c1))
    lev, s, gain = 2, 5, float(gain)                    # 20 voxels / 5 = 4 voxels per pixel = 1 voxel of level 2
    x, y, z = [tifffile.imread(f"{prefix}_{c}.tif")[r0:r1, c0:c1].astype("f4") for c in "xyz"]
    full = [cv2.resize(q, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR) for q in (z, y, x)]
    ok = cv2.resize((z > 0).astype("f4"), None, fx=s, fy=s) > 0.999
    big = [(q + 0.5) / 2 ** lev - 0.5 for q in full]
    p = Patch.load(R / f"patches/{name}.npz")
    vols = [zarr_open(p.info["masked"])[str(lev)], open_repaired(p, None if overlay == "-" else overlay)[str(lev)]]
    ims = []
    for v in vols:
        out = np.zeros(ok.shape, "f4")
        for i in range(0, ok.shape[0], 125):
            for j in range(0, ok.shape[1], 125):
                t = (slice(i, i + 125), slice(j, j + 125))
                if not ok[t].any():
                    continue
                q = [b[t] for b in big]
                lo = [int(max(0, np.floor(b[ok[t]].min()) - 1)) for b in q]
                hi = [int(np.ceil(b[ok[t]].max()) + 2) for b in q]
                box = np.asarray(v[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]])
                out[t] = map_coordinates(box, [b - l for b, l in zip(q, lo)], order=1) * ok[t]
        ims.append(np.where(ok, np.clip(out * gain, 0, 255), 0).astype("u1"))
        inside = ok & np.any([(full[0] >= a) & (full[0] < b) for a, b in p.gaps], 0)
        print("render", out.shape, "black share of the traced surface in the gaps", round(float((out[inside] == 0).mean()), 4), flush=True)
    cut = lambda im: cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    a, b = map(cut, ims)
    for im in (a, b):
        scale_bar(im, p.info["voxel_um"] * 8, 10)
    w = a.shape[1]
    cv2.imwrite(dest, np.vstack([bar(2 * w + 10, [(2, "published masked volume"), (w + 12, "repaired")]), np.hstack([a, np.full((a.shape[0], 10), 255, "u1"), b])]),
                [cv2.IMWRITE_JPEG_QUALITY, 88])


def zarr_open(root):
    import zarr
    return zarr.open_group(root, mode="r", zarr_format=2)


def chart(src, dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    d = pd.read_csv(src).query("split == 'test'")
    order = ["nearest good slice", "signed distance interpolation", "transfer only", "transfer + edge residual"]
    label = ["copy of the nearest good slice", "interpolation between the good slices", "other scan only", "this tool"]       # the names of the README
    color = dict(zip(order, ("#257de0", "#f47230", "#00b894", "#f2a600")))
    cols = [("papyrus_lost_pct", "Papyrus voxels lost (%)"), ("border_p95_um", "Border error, p95 (µm)")]
    s = d.groupby(["start", "method"])[[c for c, _ in cols]].mean().reset_index()
    fig, ax = plt.subplots(1, 2, figsize=(10, 2.9), sharey=True, constrained_layout=True)
    for a, (c, t) in zip(ax, cols):
        for i, m in enumerate(order[::-1]):
            v = s[s.method == m][c].to_numpy()
            a.barh(i, v.mean(), height=0.5, color=color[m], zorder=2)
            a.plot(v, np.full(len(v), i) + np.linspace(-0.17, 0.17, len(v)), "o", ms=3.6, mfc="#191919", mec="white", mew=0.6, zorder=3)
            a.annotate(f"{v.mean():.2f}" if "pct" in c else f"{v.mean():.0f}", (max(v.max(), v.mean()), i), (7, 0), textcoords="offset points",
                       va="center", color="#191919", fontsize=9)
        a.set_title(t, fontsize=10, loc="left", color="#191919")
        a.set_yticks(range(4), label[::-1], fontsize=9, color="#191919")
        a.spines[["top", "right", "left"]].set_visible(False)
        a.spines["bottom"].set_color("#cccccc")
        a.tick_params(axis="both", length=0, labelcolor="#666666", labelsize=8.5)
        a.grid(axis="x", color="#eeeeee", zorder=0)
        a.set_axisbelow(True)
        a.margins(x=0.12)
    fig.savefig(dest, dpi=160, facecolor="white")
    print(s.groupby("method")[[c for c, _ in cols]].agg(["mean", "std", "count"]).round(3).to_string())


globals()[sys.argv[1]](*sys.argv[2:])
