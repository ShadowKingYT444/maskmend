"""One surface window through a blank slab, rendered from three volumes: published masked, repaired, unmasked original.
Usage: ink_band.py render <pair name> <tifxyz prefix> <label .npy or zarr url> <gap index> <segments csv segment id> <out folder> [size]
       ink_band.py compare <out folder> <figure.jpg> <out.json>      rows: CT on the surface, ink probability, public ink label
The figure shows CT data and is only for your own use (see LICENSE).
The window rule is in DETAILS.md: rows centred on the slab, columns with the most ink label inside the slab."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
R = Path(__file__).resolve().parents[1]
LAYERS = 28


def render(name, prefix, label, gap, segment, out, size="1200"):
    import concurrent.futures as cf

    import tifffile
    import zarr
    from maskmend.io import Array
    from maskmend.relation import window
    from maskmend.repair import Builder, Patch
    from scipy.ndimage import map_coordinates
    size, out = int(size), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    p = Patch.load(R / f"patches/{name}.npz")
    z0, z1 = p.gaps[int(gap)]
    x, y, z = [tifffile.imread(f"{prefix}_{c}.tif").astype("f8") for c in "xyz"]
    s = 20
    g = zarr.open_group(label, mode="r")
    lab = g["2"][:].squeeze()
    lab = (lab > 127 if lab.max() > 1 else lab > 0).astype("f4")
    H, W = z.shape
    coarse = cv2.resize(lab, (W, H), interpolation=cv2.INTER_AREA)
    inside = (z >= z0) & (z < z1)
    n = size // s
    w = np.convolve((coarse * inside).sum(0), np.ones(n), "valid")        # label inside the slab for every window position
    c = int(w.argmax()) + n // 2
    col = z[:, c]
    r = int(np.argmin(np.where(col > 0, np.abs(col - (z0 + z1) / 2), 1e9)))
    r0, c0 = int(np.clip(r - n // 2, 0, H - n - 1)), int(np.clip(c - n // 2, 0, W - n - 1))
    sub = [q[r0:r0 + n + 1, c0:c0 + n + 1] for q in (z, y, x)]
    if min(q.min() for q in sub) <= 0:
        print("warning: the window has holes in the traced surface")
    ii, jj = np.meshgrid(np.arange(size) / s, np.arange(size) / s, indexing="ij")
    P = np.stack([map_coordinates(q, [ii, jj], order=1) for q in sub])                    # z, y, x of every pixel
    gr, gc = np.gradient(np.stack(sub), axis=1), np.gradient(np.stack(sub), axis=2)
    N = np.cross(gc, gr, axis=0)
    N = np.stack([map_coordinates(q, [ii, jj], order=1) for q in N])
    N /= np.linalg.norm(N, axis=0) + 1e-9
    lw = cv2.resize(lab, (W * s, H * s), interpolation=cv2.INTER_AREA)[r0 * s:r0 * s + size, c0 * s:c0 * s + size] > 0.5
    np.savez_compressed(out / "window.npz", z=P[0].astype("f4"), label=lw, gap=[z0, z1], um=p.info["voxel_um"])
    json.dump(dict(pair=name, segment=segment, gap=[z0, z1], row0=r0 * s, col0=c0 * s, size=size, layers=LAYERS, label_px=int(lw.sum()),
                   label_px_in_gap=int((lw & (P[0] >= z0) & (P[0] < z1)).sum()), um_per_px=p.info["voxel_um"]), open(out / "window.json", "w"), indent=1)
    offs = np.arange(LAYERS) - LAYERS // 2 + 0.5
    pos = lambda d: P + N * d
    keys = set()
    for d in offs:
        q = pos(d)
        for e in (0, 1):
            keys |= set(map(tuple, np.unique(((np.floor(q) + e) // 128).astype(int).reshape(3, -1).T, axis=0)))
    keys = sorted(k for k in keys if min(k) >= 0)
    b = Builder(p, None)
    orig = Array(p.info["original"], 0)
    zero = np.zeros((128,) * 3, "u1")
    pick = lambda q: zero if q is None else q
    get = dict(published=lambda k: pick(b.levels[0].chunk(k)), repaired=lambda k: b.chunk(0, k),
               original=lambda k: (lambda q: zero if q is None else window(q, b.lo, b.hi))(orig.chunk(k)))
    print("window", json.load(open(out / "window.json")), "chunks", len(keys), flush=True)
    lo = np.array(keys).min(0)
    index = np.full(np.array(keys).max(0) - lo + 1, -1)
    for i, k in enumerate(keys):
        index[tuple(np.array(k) - lo)] = i
    for name_, f in get.items():
        with cf.ThreadPoolExecutor(4) as ex:
            box = np.stack(list(ex.map(f, keys)))
        vol = np.zeros((LAYERS, size, size), "u1")
        for l, d in enumerate(offs):
            q = pos(d)
            a = np.floor(q).astype(int)
            t = (q - a).astype("f4")
            acc = np.zeros((size, size), "f4")
            for e in np.ndindex(2, 2, 2):
                v = a + np.array(e)[:, None, None]
                i = index[tuple(v // 128 - lo[:, None, None])]
                acc += box[(i, *(v % 128))] * np.prod([t[m] if e[m] else 1 - t[m] for m in range(3)], axis=0)
            vol[l] = np.rint(acc)
        zarr.create_array(str(out / f"{name_}.zarr"), shape=vol.shape, chunks=(LAYERS, 128, 128), dtype="u1", zarr_format=2, overwrite=True)[:] = vol
        print(name_, "zero share in the slab", float((vol[LAYERS // 2][(P[0] >= z0) & (P[0] < z1)] == 0).mean()), flush=True)
        del box


def compare(out, fig, dest):
    import tifffile
    import zarr
    from sklearn.metrics import average_precision_score
    out = Path(out)
    w = np.load(out / "window.npz")
    z, lab, (z0, z1), um = w["z"], w["label"], w["gap"], float(w["um"])
    maps = {n: tifffile.imread(out / f"{n}.tif").astype("f4") / 255 for n in ("published", "repaired", "original")}
    s = 20                                                                    # voxels between two points of the traced surface
    q = np.pad(z[::s, ::s] <= 0, ((0, 1), (0, 1)), mode="edge")               # holes in the traced surface: not evaluated, gray in the figure
    traced = ~(q[:-1, :-1] | q[1:, :-1] | q[:-1, 1:] | q[1:, 1:]).repeat(s, 0).repeat(s, 1)
    sl = (z >= z0) & (z < z1) & traced
    d = cv2.distanceTransform((~sl).astype("u1"), cv2.DIST_L2, 5)
    di = cv2.distanceTransform(sl.astype("u1"), cv2.DIST_L2, 5)
    zone = dict(inside_slab=sl, inside_slab_64px_at_edge=(di <= 64) & (di > 0), outside_slab_64px_at_edge=(d <= 64) & (d > 0) & traced, elsewhere=(d > 64) & traced)
    r = dict(json.load(open(out / "window.json")))
    for n in ("published", "repaired"):
        e = np.abs(maps[n] - maps["original"])
        r[f"{n}_against_original"] = {k: dict(pixels=int(m.sum()), mean_abs_diff=float(e[m].mean()), p99=float(np.quantile(e[m], 0.99)), max=float(e[m].max()))
                                      for k, m in zone.items() if m.any()}
    r["average_precision_in_slab"] = {n: float(average_precision_score(lab[sl], q[sl])) for n, q in maps.items()} if lab[sl].any() else None
    r["average_precision_window"] = {n: float(average_precision_score(lab[traced], q[traced])) for n, q in maps.items()}
    r["ink_pixels_above_0.5_in_slab"] = {n: int((q[sl] > 0.5).sum()) for n, q in maps.items()}
    r["zero_voxels_in_slab_pct"] = {n: 100 * float((zarr.open_array(out / f"{n}.zarr", mode="r")[LAYERS // 2][sl] == 0).mean()) for n in maps}
    r["label_share_in_slab"] = float(lab[sl].mean())
    json.dump(r, open(dest, "w"), indent=1)
    print(json.dumps(r, indent=1))
    cols = []
    for n, t in (("published", "published masked volume"), ("repaired", "repaired volume"), ("original", "unmasked original")):
        ct = zarr.open_array(out / f"{n}.zarr", mode="r")[LAYERS // 2].astype("f4")
        ims = [np.clip(ct * 1.6, 0, 255), np.clip((maps[n] - 0.25) / 0.5, 0, 1) * 255, lab * 255.0]
        tiles = []
        for im in ims:
            q = cv2.cvtColor(im.astype("u1"), cv2.COLOR_GRAY2BGR)
            q[~traced] = 205
            cs, _ = cv2.findContours(sl.astype("u1"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(q, cs, -1, (0, 166, 242), 2)
            tiles.append(cv2.resize(q, (560, 560), interpolation=cv2.INTER_AREA))
        head = np.full((34, 560, 3), 255, "u1")
        cv2.putText(head, t, (4, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (25, 25, 25), 1, cv2.LINE_AA)
        gap = np.full((6, 560, 3), 255, "u1")
        cols.append(np.vstack([head, tiles[0], gap, tiles[1], gap, tiles[2]]))
        cols.append(np.full((cols[0].shape[0], 8, 3), 255, "u1"))
    im = np.hstack(cols[:-1])
    px = int(round(2000 / um * 560 / z.shape[1]))
    x1, y1 = 560 - 14, 34 + 545
    cv2.rectangle(im, (x1 - px - 8, y1 - 32), (x1 + 8, y1 + 8), (0, 0, 0), -1)
    cv2.rectangle(im, (x1 - px, y1 - 5), (x1, y1), (255, 255, 255), -1)
    cv2.putText(im, "2 mm", (x1 - px, y1 - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(fig, im, [cv2.IMWRITE_JPEG_QUALITY, 88])


globals()[sys.argv[1]](*sys.argv[2:])
