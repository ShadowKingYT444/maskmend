"""How a masked u8 volume is made from its u16 original: value window, mask grid, pyramid."""
from __future__ import annotations

import numpy as np


def window(a, lo, hi):
    """u16 -> u8 as in the published volumes: linear window, clip, truncate (not round)."""
    lut = window_lut(lo, hi)
    return lut[a]


_LUT = {}


def window_lut(lo, hi):
    if (lo, hi) not in _LUT:
        v = (np.arange(65536, dtype="f8") - lo) / (hi - lo) * 255.0
        _LUT[(lo, hi)] = np.clip(v, 0, 255).astype("u1")
    return _LUT[(lo, hi)]


def infer_window(orig, masked):
    """Recover (lo, hi) from paired voxels. Every output value v gives a tight interval of input values;
    a line through the lower edges gives the window. Returns (lo, hi, fraction of voxels reproduced exactly)."""
    m = masked > 0
    x, y = orig[m].astype("i8"), masked[m].astype("i8")
    first = np.full(256, 1 << 40)
    np.minimum.at(first, y, x)
    v = np.nonzero((first < 1 << 40) & (np.bincount(y, minlength=256) > 50))[0]
    v = v[(v > 1) & (v < 255)]
    s, c = np.polyfit(v, first[v], 1)        # lower edge of value v is lo + v * (hi - lo) / 255
    best = (0, 0, -1.0)
    for step in (100, 20, 10, 1):             # published windows are round numbers: prefer the roundest exact one
        lo0, hi0 = round(c / step) * step, round((c + 255 * s) / step) * step
        for lo in (lo0 - step, lo0, lo0 + step):
            for hi in (hi0 - step, hi0, hi0 + step):
                if hi > lo:
                    f = float((window(x, lo, hi) == y).mean())
                    if f > best[2]:
                        best = (int(lo), int(hi), f)
        if best[2] == 1.0:
            break
    return best


def half_even_mean8(a):
    """Mean of 2x2x2 blocks, rounded half to even. An odd last plane is averaged over the voxels that exist."""
    a = np.pad(a, [(0, s & 1) for s in a.shape], mode="edge")
    z, y, x = (s // 2 for s in a.shape)
    s = a.reshape(z, 2, y, 2, x, 2).sum((1, 3, 5), dtype="u4")
    q, r = s >> 3, s & 7
    return (q + ((r > 4) | ((r == 4) & (q & 1 == 1)))).astype(a.dtype)


class Grid:
    """The mask was drawn on a grid `f` times coarser and enlarged with nearest neighbour.
    In z, frame k covers the slices f*k - f/2 ... f*k + f/2 - 1. In y and x, cell i covers f*i ... f*i + f - 1."""

    def __init__(self, f, shape):
        self.f, self.shape = int(f), tuple(shape)
        self.frames = (shape[0] - 1 + f // 2) // f + 1
        self.yx = (-(-shape[1] // f), -(-shape[2] // f))

    def frame(self, z):
        return (np.asarray(z) + self.f // 2) // self.f

    def zrange(self, k0, k1):
        """Voxel slices covered by the frames k0 ... k1-1."""
        return max(0, k0 * self.f - self.f // 2), min(self.shape[0], k1 * self.f - self.f // 2)

    def expand(self, bits, z0, z1, y0, y1, x0, x1):
        """bool mask for a voxel box. `bits(k0, k1)` returns the frames k0 ... k1-1."""
        k = self.frame(np.arange(z0, z1))
        m = bits(int(k[0]), int(k[-1]) + 1)[:, y0 // self.f:-(-y1 // self.f), x0 // self.f:-(-x1 // self.f)]
        m = m[k - k[0]]
        yi, xi = np.arange(y0, y1) // self.f - y0 // self.f, np.arange(x0, x1) // self.f - x0 // self.f
        return m[:, yi][:, :, xi]


def infer_grid(masked, orig8, k, candidates=(1, 2, 4, 8, 16)):
    """Find f from one chunk (index k) that the mask border crosses. Voxels whose windowed value is 0 carry no information.
    Returns the largest f for which every border step lies on the grid."""
    known, m = orig8 > 0, masked > 0
    z0 = k[0] * masked.shape[0]
    pos = []
    for ax in range(3):
        a = [slice(None)] * 3
        b = list(a)
        a[ax], b[ax] = slice(1, None), slice(None, -1)
        t = np.nonzero((m[tuple(a)] != m[tuple(b)]) & known[tuple(a)] & known[tuple(b)])[ax] + 1
        pos.append(t + (z0 if ax == 0 else 0))
    if sum(len(p) for p in pos) < 100:
        return None
    best = 1
    for f in candidates:
        ok = all(((p + (f // 2 if ax == 0 else 0)) % f == 0).all() for ax, p in enumerate(pos))
        if ok:
            best = f
    return best
