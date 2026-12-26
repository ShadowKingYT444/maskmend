"""Find blank slabs in a masked volume."""
from __future__ import annotations

import numpy as np

from .io import Array
from .masks import read_mask_frames


def runs(flag):
    """[(start, stop)] of True runs."""
    f = np.diff(np.r_[0, np.asarray(flag, bool).astype(int), 0])
    return list(zip(np.nonzero(f == 1)[0].tolist(), np.nonzero(f == -1)[0].tolist()))


def blank_runs(area, low=0.10, jump=0.15):
    """Classify the blank runs of a per-frame mask area curve.

    A frame is blank when its area is below `low` x the median area. A run inside the scroll is always a gap. A run at the
    start or end of the stack is a gap only when the area jumps by more than `jump` x median in one step: a real scroll end
    tapers, a dropped slab is cut flat. Returns [(start, stop, kind, jump_fraction)]."""
    area = np.asarray(area, float)
    if not (area > 0).any():
        return []
    med = np.median(area[area > 0.05 * area.max()])
    good = area >= low * med
    out = []
    for a, b in runs(~good):
        if a == 0 and b == len(area):
            continue
        if a == 0:
            j = (area[b] - area[b - 1]) / med
            if j > jump:
                out.append((a, b, "start", j))
        elif b == len(area):
            j = (area[a - 1] - area[a]) / med
            if j > jump:
                out.append((a, b, "end", j))
        else:
            out.append((a, b, "inside", min(area[a - 1] - area[a], area[b] - area[b - 1]) / med))
    return out


def coarse_area(root, level=None, max_mb=600):
    """Mask area per slice of the finest pyramid level that is small enough. Cheap first look at any masked volume."""
    if level is None:
        for level in range(6):
            try:
                v = Array(root, level)
            except FileNotFoundError:
                level -= 1
                break
            if np.prod([float(s) for s in v.shape]) * v.dtype.itemsize < max_mb * 1e6:
                break
    v = Array(root, level)
    area = np.zeros(v.shape[0], "i8")
    for z in range(0, v.shape[0], v.chunks[0]):
        q = v.read(z, z + v.chunks[0])
        area[z:z + len(q)] = (q > 0).sum((1, 2))
    return level, area


def detect(masked_root, grid, coarse_level=None, count_layers=True):
    """Exact gaps in mask frames. Coarse scan first, then the frames around each candidate edge are read."""
    level, area = coarse_area(masked_root, coarse_level)
    s = 2 ** level
    med = float(np.median(area[area > 0.05 * area.max()])) * s * s / grid.f ** 2     # median area in mask cells
    v0 = Array(masked_root, 0) if count_layers else None
    out = []

    def edge(z_first_good, side, ref):
        """Exact first good frame near a coarse position; side +1: good frames follow, -1: good frames precede.
        ref: usual area of the stray specks in this gap. A thin scroll tip next to a gap is small but much larger than specks."""
        c = int(grid.frame(z_first_good))
        w = 2 * s // grid.f + 2
        a, b = max(0, c - w), min(grid.frames, c + w)
        ok = read_mask_frames(masked_root, grid, a, b).sum((1, 2)) >= min(0.10 * med, max(5 * ref, 0.02 * med))
        i = np.nonzero(ok)[0]
        return int(a + (i[0] if side > 0 else i[-1]))

    for a, b, kind, j in blank_runs(area):
        ref = float(np.median(area[a:b])) * s * s / grid.f ** 2
        k0 = 0 if kind == "start" else edge((a - 1) * s + s // 2, -1, ref) + 1
        k1 = grid.frames if kind == "end" else edge(b * s + s // 2, +1, ref)
        z0, z1 = grid.zrange(k0, k1)
        g = dict(kind=kind, frames=[k0, k1], z=[z0, z1], jump=round(float(j), 3))
        if v0 is not None:
            c = v0.chunks[0]
            g["stored_chunks"] = {str(q): v0.layer_count(q) for q in range(z0 // c, (z1 - 1) // c + 1)}
            near = [q for q in ((z0 - 1) // c - 1, z1 // c + 1) if 0 <= q < v0.nchunks[0]]
            g["stored_chunks_next_to_gap"] = {str(q): v0.layer_count(q) for q in near}
        out.append(g)
    return dict(coarse_level=level, median_area_cells=round(med), gaps=out)
