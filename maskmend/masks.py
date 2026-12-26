"""Masks on the mask grid: reading, signed distances, transfer from another scan, gap reconstruction."""
from __future__ import annotations

import json
import math

import cv2
import numpy as np
from scipy import ndimage as ni
from scipy.spatial.distance import cdist

from .io import Array, get_bytes, is_url
from .relation import Grid


class Packed:
    """Bit-packed boolean stack (frames, y, x). Unpacks only the frames you ask for."""

    def __init__(self, bits, shape, first=0):
        self.bits, self.shape, self.first = bits, tuple(int(s) for s in shape), int(first)

    @classmethod
    def pack(cls, m, first=0):
        return cls(np.packbits(m, axis=-1), m.shape, first)

    def frames(self, k0, k1):
        """Frames k0 ... k1-1 in absolute numbering; frames outside the stack are empty."""
        out = np.zeros((k1 - k0,) + self.shape[1:], bool)
        a, b = max(k0, self.first), min(k1, self.first + self.shape[0])
        if b > a:
            out[a - k0:b - k0] = np.unpackbits(self.bits[a - self.first:b - self.first], axis=-1)[..., :self.shape[2]]
        return out

    def __getitem__(self, idx):
        """Values at index arrays (frame inside the stack, y, x)."""
        k, y, x = idx
        return (self.bits[k, y, x >> 3] >> (7 - (x & 7)) & 1).astype(bool)

    def areas(self):
        return np.array([int(np.bitwise_count(q).sum()) for q in self.bits])


def read_mask_frames(masked_root, grid, k0, k1, workers=12):
    """Mask frames of a published masked volume. Pyramid level log2(f)-1 is used: there every 2x2x2 block has one mask value."""
    lev = int(math.log2(grid.f)) - 1
    if lev < 0:
        raise ValueError("mask grid must be at least 2x coarser than the scan")
    v = Array(masked_root, lev)
    k0, k1 = max(k0, 0), min(k1, grid.frames)
    out = np.zeros((k1 - k0,) + grid.yx, bool)
    step = v.chunks[0] // 2
    for a in range(k0, k1, step):
        b = min(k1, a + step)
        q = v.read(2 * a - 1, 2 * b - 1, workers=workers) > 0
        for i in range(len(q)):
            z = max(2 * a - 1, 0) + i
            s = np.pad(q[i], ((0, 2 * grid.yx[0] - q.shape[1]), (0, 2 * grid.yx[1] - q.shape[2])))
            out[(z + 1) // 2 - k0] |= s.reshape(grid.yx[0], 2, grid.yx[1], 2).any((1, 3))
    return out


def clean(m, minfrac=0.02):
    """Filled silhouette without specks."""
    m = ni.binary_fill_holes(m)
    lab, n = ni.label(m)
    if n > 1:
        c = np.bincount(lab.ravel())
        c[0] = 0
        m = np.isin(lab, np.nonzero(c >= minfrac * c.max())[0])
    return m


def _edt(m):
    return cv2.distanceTransform(m.astype("u1"), cv2.DIST_L2, 5)


def sdf(m):
    """Signed distance in cells, positive inside, zero on the border between cells."""
    if not m.any():
        return np.full(m.shape, -float(max(m.shape)), "f4")
    p = np.pad(m, 1)
    return np.where(p, _edt(p) - 0.5, 0.5 - _edt(~p))[1:-1, 1:-1].astype("f4")


class Transform:
    """Published registration file (villa transform_schema.json, 1.x): matrix plus optional thin-plate spline. Maps moving xyz -> fixed xyz.

    fixed = M p + [1 u] @ affine - sum_i weights[i] * |u - control_u[i]|,  u = (p - centre) / scale"""

    def __init__(self, src):
        d = src if isinstance(src, dict) else json.loads(get_bytes(src) if is_url(src) else open(src, "rb").read())
        self.m = np.array(d["transformation_matrix"], float)
        self.ai = np.linalg.inv(self.m[:, :3])
        self.landmarks = [np.array(d.get(k, []), float).reshape(-1, 3) for k in ("moving_landmarks", "fixed_landmarks")]
        self.d = None
        if d.get("deformation"):
            q = d["deformation"]
            if q["model"] != "thin-plate-spline" or q.get("kernel", "-r") != "-r":
                raise ValueError(f"unknown deformation: {q['model']} {q.get('kernel')}")
            c0, scale = np.array(q["centre"], float), float(q["scale"])
            self.d = (c0, scale, (np.array(q["control_points"], float) - c0) / scale, np.array(q["weights"], float), np.array(q["affine"], float))

    def fwd(self, p):
        p = np.asarray(p, float)
        q = p @ self.m[:, :3].T + self.m[:, 3]
        if self.d:
            c0, scale, c, w, a = self.d
            for i in range(0, len(p), 50000):
                u = (p[i:i + 50000] - c0) / scale
                q[i:i + 50000] += a[0] + u @ a[1:] - cdist(u, c) @ w
        return q

    def inv(self, q, tol=1e-3):
        """Exact inverse of fwd by iteration (the inverse spline in the file is a separate fit and has its own error)."""
        q = np.asarray(q, float)
        p = (q - self.m[:, 3]) @ self.ai.T
        for _ in range(50 if self.d else 0):
            step = (self.fwd(p) - q) @ self.ai.T
            p = p - step
            if len(p) == 0 or np.abs(step).max() < tol:
                break
        return p

    def landmark_rms(self):
        """RMS distance between the mapped and the published landmarks, in voxels of the fixed scan."""
        a, b = self.landmarks
        return float(np.sqrt(((self.fwd(a) - b) ** 2).sum(1).mean()))


class Chain:
    """Target xyz -> source xyz through a list of (transform, 'fwd' | 'inv') steps."""

    def __init__(self, steps):
        self.steps = steps

    def __call__(self, p):
        for t, way in self.steps:
            p = getattr(t, way)(p)
        return p


def transfer(src, src_f, src_z0, grid, k0, k1, mapfn, sigma=0.7, step=24, chunk=32):
    """Soft mask (0..1) of another scan resampled on this scan's mask grid, frames k0 ... k1-1.
    src: Packed on a grid of src_f voxels; the centre of its frame j is z = src_f*j + src_z0."""
    H, W = grid.yx
    out = np.zeros((k1 - k0, H, W), "f4")
    ny = np.unique(np.r_[np.arange(0, H - 1, step), H - 1])
    nx = np.unique(np.r_[np.arange(0, W - 1, step), W - 1])
    gy, gx = np.meshgrid(np.interp(np.arange(H), ny, np.arange(len(ny))),
                         np.interp(np.arange(W), nx, np.arange(len(nx))), indexing="ij")
    for a in range(k0, k1, chunk):
        b = min(k1, a + chunk)
        nz = np.array([a, max(b - 1, a + 1)], float)
        g = np.stack(np.meshgrid(nz, ny, nx, indexing="ij"), -1).reshape(-1, 3)
        p = mapfn(np.stack([g[:, 2] * grid.f + (grid.f - 1) / 2, g[:, 1] * grid.f + (grid.f - 1) / 2, g[:, 0] * grid.f - 0.5], -1))
        c = np.stack([(p[:, 2] - src_z0) / src_f, (p[:, 1] - (src_f - 1) / 2) / src_f, (p[:, 0] - (src_f - 1) / 2) / src_f])
        lo = np.maximum(np.floor(c.min(1)).astype(int) - 4, 0)
        hi = np.minimum(np.ceil(c.max(1)).astype(int) + 5, src.shape)
        if (hi - lo < 2).any():
            continue
        s = src.frames(lo[0], hi[0])[:, lo[1]:hi[1], lo[2]:hi[2]].astype("f4")
        if sigma:
            s = ni.gaussian_filter(s, sigma, truncate=2.5, mode="constant")
        c = (c - lo[:, None]).reshape(3, 2, len(ny), len(nx))
        full = [[ni.map_coordinates(c[i, e], [gy, gx], order=1).astype("f4") for e in (0, 1)] for i in range(3)]
        for k in range(a, b):
            t = (k - nz[0]) / (nz[1] - nz[0])
            out[k - k0] = ni.map_coordinates(s, [(1 - t) * u + t * v for u, v in full], order=1, mode="constant", prefilter=False)
    return out


def edge_sdf(frames):
    return np.mean([sdf(clean(f)) for f in frames], axis=0)


def reconstruct(k0, k1, before=None, after=None, soft=None, smooth=5.0, decay=None, only=None):
    """Mask frames k0 ... k1-1.

    before / after: good mask frame(s) next to the gap (k0-1, and k1), or None at an open end.
    soft:   function(ka, kb) -> transferred soft mask for frames ka ... kb-1, or None.
    With `soft`, the shape comes from the other scan, and only the *difference* to the good masks at the gap edges is
    interpolated. Without it, the signed distance itself is interpolated (needs both sides).
    decay:  open end only: the correction fades with exp(-distance / decay), in frames.
    only:   compute just these frames (for tests of closed gaps); the others stay empty."""
    if soft is None:
        if before is None or after is None:
            raise ValueError("an open end cannot be interpolated: a second scan is needed")
        s0, s1 = sdf(clean(before)), sdf(clean(after))
        base = lambda k: 0.0
    else:
        def base(k):
            return sdf(clean(soft(k, k + 1)[0] > 0.5))
        blur = lambda d: cv2.GaussianBlur(np.clip(d, -40, 40), (0, 0), smooth) if smooth else d
        s0 = None if before is None else blur(sdf(clean(before)) - base(k0 - 1))
        s1 = None if after is None else blur(sdf(clean(after)) - base(k1))
        # a neighbour that shows another object says nothing about the scroll
        agree = lambda f, k: (lambda p, q: (p & q).sum() > 0.5 * max((p | q).sum(), 1))(clean(f), base(k) > 0)
        if s0 is not None and not agree(before, k0 - 1):
            before = s0 = None
        if s1 is not None and not agree(after, k1):
            after = s1 = None
    out = None
    for k in range(k0, k1) if only is None else sorted(only):
        t = (k - (k0 - 1)) / (k1 - (k0 - 1))
        if s0 is not None and s1 is not None:
            r = (1 - t) * s0 + t * s1
        elif s0 is None and s1 is None:
            r = 0.0
        else:
            d = (k - k0 + 1) if s1 is None else (k1 - k)
            r = (s0 if s1 is None else s1) * (math.exp(-d / decay) if decay else 1.0)
        m = base(k) + r > 0
        if out is None:
            out = np.zeros((k1 - k0,) + m.shape, bool)
        out[k - k0] = m
    if (before is None) != (after is None):
        follow(out[::-1] if before is None else out, clean(after if before is None else before))
    return out


def follow(frames, start):
    """Open end: walk away from the good neighbour and keep only what touches the frame before. The mask of the other scan can
    hold specks beyond the end of the scroll. Works in place."""
    prev = start
    for m in frames:
        lab, n = ni.label(m)
        near = np.unique(lab[ni.binary_dilation(prev, iterations=2)])
        m &= np.isin(lab, near[near > 0])
        prev = m


def score(pred, true, bright, cell_um):
    """Agreement of one frame with the published mask. bright: papyrus-like voxels of the original CT."""
    i, u = (pred & true).sum(), (pred | true).sum()
    ep = pred & ~ni.binary_erosion(pred)
    et = true & ~ni.binary_erosion(true)
    d = np.r_[np.abs(sdf(true))[ep] - 0.5, np.abs(sdf(pred))[et] - 0.5] * cell_um
    n = max((true & bright).sum(), 1)
    return dict(iou=i / u, dice=2 * i / (pred.sum() + true.sum()), border_mean_um=d.mean(), border_p95_um=np.percentile(d, 95),
                papyrus_lost_pct=100 * (true & ~pred & bright).sum() / n, extra_bright_pct=100 * (pred & ~true & bright).sum() / n)
