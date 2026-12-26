"""One surface window through a blank slab: published, repaired and original side by side, with the same gray window. No ink model is needed."""
from __future__ import annotations

import concurrent.futures as cf
import io
import json

import cv2
import numpy as np
import tifffile
from scipy.ndimage import map_coordinates

from .io import get_bytes, is_url
from .relation import window
from .repair import Builder, Patch

# Public surface of the ink figure (PHerc. 1667, winding 18, traced points for the 7.91 um volume) and the window of that figure, in level-0 pixels.
SURFACE = ("https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1667/segments/20240304144031-w018_20240304144031_flatboi/"
           "mesh/20240304144031-on-20231117161658-7.91um.tifxyz")
ROW, COL, SIZE = 7380, 20, 1200


def surface_window(root, row, col, size):
    """(z, y, x) of size x size pixels, one pixel for each voxel. A tifxyz file holds one point for 1/scale voxels."""
    read = lambda n: get_bytes(f"{root}/{n}") if is_url(root) else open(f"{root}/{n}", "rb").read()
    s = int(round(1 / json.loads(read("meta.json"))["scale"][0]))
    r, c, n = row // s, col // s, size // s + 1
    grid = [tifffile.imread(io.BytesIO(read(f"{a}.tif"))).astype("f8")[r:r + n + 1, c:c + n + 1] for a in "zyx"]
    i, j = np.meshgrid(row / s - r + np.arange(size) / s, col / s - c + np.arange(size) / s, indexing="ij")
    traced = map_coordinates((np.min(grid, 0) > 0).astype("f4"), [i, j], order=1) > 0.999
    return np.stack([map_coordinates(g, [i, j], order=1) for g in grid]), traced


class Held:
    """A volume that keeps the chunks in use, so that no chunk is downloaded twice."""

    def __init__(self, src):
        self.src, self.kept = src, {}

    def __getattr__(self, name):
        return getattr(self.src, name)

    def chunk(self, k):
        if k not in self.kept:
            self.kept[k] = self.src.chunk(k)
        return self.kept[k]

    def chunk_slices(self, k, a, b):
        c = self.chunk(k)
        return None if c is None else c[a:b]


def sample(patch, pos, traced, workers=6):
    """Nearest voxel of the three volumes at every traced pixel: dict of u8 images."""
    b = Builder(patch, None)
    b.orig, b.levels[0] = Held(b.orig), Held(b.levels[0])
    v = np.floor(pos + 0.5).astype(int)
    ok = traced & np.all([(q >= 0) & (q < n) for q, n in zip(v, b.levels[0].shape)], axis=0)
    at = v[:, ok].T
    keys, idx = np.unique(at // 128, axis=0, return_inverse=True)
    idx = idx.ravel()
    names = ("published", "repaired", "original")
    out = {n: np.zeros(len(at), "u1") for n in names}

    def one(i):
        k, w = tuple(int(q) for q in keys[i]), np.flatnonzero(idx == i)
        p = tuple((at[w] % 128).T)
        raw, pub = b.orig.chunk(k), b.levels[0].chunk(k)
        if pub is not None:
            out["published"][w] = pub[p]
        out["repaired"][w] = b.chunk(0, k)[p]
        if raw is not None:
            out["original"][w] = window(raw, b.lo, b.hi)[p]
        for v_ in (b.orig, b.levels[0]):
            v_.kept.pop(k, None)

    with cf.ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, range(len(keys))))
    im = {n: np.zeros(ok.shape, "u1") for n in names}
    for n in names:
        im[n][ok] = out[n]
    return im, ok


def draw(im, ok, slab, um, width=560, gain=1.6):
    """Three panels in a row. Orange lines: border of the blank slab. Light gray: no traced surface."""
    cols = []
    edge = np.zeros(slab.shape, "u1")
    edge[1:] = (slab[1:] != slab[:-1]) & ok[1:] & ok[:-1]
    edge = cv2.dilate(edge, np.ones((3, 3), "u1")) > 0
    for n, title in (("published", "published masked volume"), ("repaired", "repaired volume"), ("original", "unmasked original")):
        q = cv2.cvtColor(np.clip(im[n] * gain, 0, 255).astype("u1"), cv2.COLOR_GRAY2BGR)
        q[~ok] = 205
        q[edge] = (0, 166, 242)
        head = np.full((34, width, 3), 255, "u1")
        cv2.putText(head, title, (4, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (25, 25, 25), 1, cv2.LINE_AA)
        cols += [np.vstack([head, cv2.resize(q, (width, width * q.shape[0] // q.shape[1]), interpolation=cv2.INTER_AREA)]), np.full((34 + width * q.shape[0] // q.shape[1], 8, 3), 255, "u1")]
    r = np.hstack(cols[:-1])
    px, y, x = int(round(2000 / um * width / slab.shape[1])), r.shape[0] - 15, width - 14
    cv2.rectangle(r, (x - px - 8, y - 32), (x + 8, y + 8), (0, 0, 0), -1)
    cv2.rectangle(r, (x - px, y - 5), (x, y), (255, 255, 255), -1)
    cv2.putText(r, "2 mm", (x - px, y - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return r


def picture(patch, dest, surface=SURFACE, row=ROW, col=COL, size=SIZE):
    """Writes the picture and returns the share of zero voxels in the slab for the three volumes."""
    p = patch if isinstance(patch, Patch) else Patch.load(patch)
    pos, traced = surface_window(surface, row, col, size)
    slab = np.zeros(traced.shape, bool)
    for a, b in p.gaps:
        slab |= (np.floor(pos[0] + 0.5) >= a) & (np.floor(pos[0] + 0.5) < b)
    if not (slab & traced).any():
        raise SystemExit("this window does not cross a slab of the patch")
    im, ok = sample(p, pos, traced)
    cv2.imwrite(str(dest), draw(im, ok, slab, p.info["voxel_um"]))
    s = slab & ok
    r = dict(pixels_in_slab=int(s.sum()), zero_in_slab_pct={n: round(100 * float((im[n][s] == 0).mean()), 2) for n in im},
             repaired_equals_original_pct=round(100 * float((im["repaired"][s] == im["original"][s]).mean()), 2),
             published_equals_original_outside_slab_pct=round(100 * float((im["published"][ok & ~slab] == im["original"][ok & ~slab]).mean()), 2))
    return r
