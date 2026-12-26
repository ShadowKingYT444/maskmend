"""Check an overlay on disk. Two questions: is every chunk there that must be there, and are its voxels right?

The expected values are computed here a second time, directly from the formula, and not with the builder. The code that reads
files, TIFF slices and the patch is shared with the rest of the package."""
from __future__ import annotations

import concurrent.futures as cf
import json
from pathlib import Path

import numpy as np

from .io import Array, open_original
from .repair import Patch


def verify(patch, out, n=40, seed=0, z=None, level0=True, workers=8, complete=True):
    """patch: file or Patch. n: number of random level-0 chunks to compare, None for all. z: check only the gaps in this range.
    Every expected chunk must exist in all cases, only the comparison of voxels is a sample. Returns a dict with "ok".
    complete=False: for an overlay that is a sample on purpose. Missing chunks are not counted, and there is no "ok"."""
    p, out = (patch if isinstance(patch, Patch) else Patch.load(patch)).only(z), Path(out)
    info, f = p.info, p.info["mask_grid"]
    rng = np.random.default_rng(seed)
    pub = []
    for lev in range(16):
        try:
            pub.append(Array(info["masked"], lev))
        except FileNotFoundError:
            break
    orig = open_original(info["original"])
    lo, hi = info["window"]
    r = dict(expected_chunks=0, missing_chunks=0, unexpected_files=0, wrong_metadata=0, level0_files=0, level0_chunks=0, gap_voxels_inside_mask=0,
             gap_wrong_values=0, gap_nonzero_outside_mask=0, kept_voxels=0, kept_changed=0, pyramid_chunks=0, pyramid_wrong_voxels=0)
    example = {}

    def mask(z0, z1, y0, y1, x0, x1):
        """(slice is in a gap, voxel is inside the rebuilt mask) for a level-0 box, straight from the bit-packed frames."""
        inside, keep = np.zeros(z1 - z0, bool), np.zeros((z1 - z0, y1 - y0, x1 - x0), bool)
        for (a, b), st in zip(p.gaps, p.stacks):
            for v in range(max(a, z0), min(b, z1)):
                fr = np.unpackbits(st.bits[(v + f // 2) // f - st.first][y0 // f:(y1 - 1) // f + 1], axis=-1)
                inside[v - z0] = True
                keep[v - z0] = fr[np.arange(y0, y1) // f - y0 // f][:, np.arange(x0, x1) // f].astype(bool)
        return inside, keep

    def box(lev, k):
        s = 128 << lev
        return [q for i, m in zip(k, pub[0].shape) for q in (min(i * s, m), min((i + 1) * s, m))]

    def want0(k):
        """Level 0 as it must be, from the formula: published voxels outside the gaps, windowed original times mask inside."""
        z0, z1, y0, y1, x0, x1 = box(0, k)
        inside, keep = mask(z0, z1, y0, y1, x0, x1)
        old = None if inside.all() else pub[0].chunk(k)
        w = np.zeros((128,) * 3, "u1") if old is None else old.copy()
        w[:len(inside)][inside] = 0
        if keep.any():
            src = orig.chunk(k)
            if src is not None:
                src = src[:keep.shape[0], :keep.shape[1], :keep.shape[2]]
                v = np.floor(np.clip((src.astype("f8") - lo) / (hi - lo) * 255, 0, 255)).astype("u1")
                w[:keep.shape[0], :keep.shape[1], :keep.shape[2]][keep] = v[keep]
        return w, inside, keep

    def have(lev, k):
        q = out / str(lev) / pub[lev].key(k)
        return q if q.is_file() else None

    def finer(lev, k):
        """Mean of the 2 x 2 x 2 finer voxels, half to even. Finer chunks come from disk, or from the published volume beside the gaps."""
        a = pub[lev - 1]
        fine = np.zeros((256,) * 3, "f4")
        for d in np.ndindex(2, 2, 2):
            q = tuple(2 * u + v for u, v in zip(k, d))
            if any(u >= w for u, w in zip(q, a.nchunks)):
                continue
            s = 128 << (lev - 1)
            if not p.touches(q[0] * s, (q[0] + 1) * s):
                c = a.chunk(q)
            else:
                g = have(lev - 1, q)
                c = a.decode(g.read_bytes()) if g else want0(q)[0] if lev == 1 and not level0 else None
            if c is not None:
                fine[tuple(slice(v * 128, v * 128 + 128) for v in d)] = c
        m = [min(256, s - 256 * u) for s, u in zip(a.shape, k)]
        fine = np.pad(fine[:m[0], :m[1], :m[2]], [(0, s & 1) for s in m], mode="edge")
        h = [s // 2 for s in fine.shape]
        w = np.zeros((128,) * 3, "u1")
        w[:h[0], :h[1], :h[2]] = np.rint(fine.reshape(h[0], 2, h[1], 2, h[2], 2).mean((1, 3, 5)))
        return w

    with cf.ThreadPoolExecutor(workers) as ex:
        # 1. the complete list: a chunk must be there if a published chunk is there (it must be replaced), or if the mask reaches into it
        files = {}
        for lev, v in enumerate(pub):
            if lev == 0 and not level0:
                continue
            meta = out / str(lev) / ".zarray"
            if not meta.is_file() or json.loads(meta.read_text()) != v.meta:
                r["wrong_metadata"] += 1
            on_disk = {tuple(map(int, q.relative_to(out / str(lev)).parts)) for q in (out / str(lev)).glob("*/*/*") if q.name.isdigit()}
            layers = [z for z in range(v.nchunks[0]) if p.touches((z * 128) << lev, ((z + 1) * 128) << lev)]
            expected, published = set(), set()
            for z in layers:
                rows = [y for y in (v._listdir(str(z)) or []) if y.isdigit()]
                for y, names in zip(rows, ex.map(lambda y: v._listdir(f"{z}/{y}"), rows)):
                    published |= {(z, int(y), int(x)) for x in names or [] if x.isdigit()}
            s = (128 << lev) // f
            for z in layers:
                b = box(lev, (z, 0, 0))
                shape = np.zeros((-(-p.grid.yx[0] // s) * s, -(-p.grid.yx[1] // s) * s), bool)
                for (g0, g1), st in zip(p.gaps, p.stacks):
                    u0, u1 = max(g0, b[0]), min(g1, b[1])
                    if u0 < u1:
                        q = np.bitwise_or.reduce(st.bits[(u0 + f // 2) // f - st.first:(u1 - 1 + f // 2) // f - st.first + 1], axis=0)
                        shape[:p.grid.yx[0], :p.grid.yx[1]] |= np.unpackbits(q, axis=-1, count=p.grid.yx[1]).astype(bool)
                cells = shape.reshape(shape.shape[0] // s, s, shape.shape[1] // s, s).any((1, 3))
                expected |= {(z, int(y), int(x)) for y, x in zip(*np.nonzero(cells)) if y < v.nchunks[1] and x < v.nchunks[2]}
            expected |= published
            absent = sorted(expected - on_disk) if complete else []
            # The mask can reach into a chunk where all values are 0 after the window. The writer leaves such a chunk out.
            zero = [k for k, w in zip(absent, ex.map(lambda k: k not in published and not (want0(k)[0] if lev == 0 else finer(lev, k)).any(), absent)) if w]
            absent = sorted(set(absent) - set(zero))
            r["expected_chunks"] += len(expected) - len(zero)
            r["missing_chunks"] += len(absent)
            r["unexpected_files"] += len(on_disk - expected)
            if absent:
                example.setdefault("first_missing", f"{lev}/" + "/".join(map(str, absent[0])))
            files[lev] = sorted(on_disk & expected)
        # 2. the voxels
        pick = lambda q, m: q if m is None or m >= len(q) else [q[i] for i in sorted(rng.choice(len(q), m, replace=False))]
        r["level0_files"] = len(files.get(0, []))

        def one(k):
            c, (w, inside, keep) = pub[0].decode(have(0, k).read_bytes()), want0(k)
            q = c[:keep.shape[0], :keep.shape[1], :keep.shape[2]]
            t = w[:keep.shape[0], :keep.shape[1], :keep.shape[2]]
            return dict(level0_chunks=1, gap_voxels_inside_mask=int(keep.sum()), gap_wrong_values=int((q[keep] != t[keep]).sum()),
                        gap_nonzero_outside_mask=int((q[inside][~keep[inside]] > 0).sum()), kept_voxels=int((~inside).sum() * q[0].size),
                        kept_changed=int((c != w).sum() - (q[inside] != t[inside]).sum()))

        def coarse(a):
            lev, k = a
            return dict(pyramid_chunks=1, pyramid_wrong_voxels=int((pub[lev].decode(have(lev, k).read_bytes()) != finer(lev, k)).sum()))

        for d in ex.map(one, pick(files.get(0, []), n)):
            for q, v in d.items():
                r[q] += v
        rest = [(lev, k) for lev in sorted(files) if lev for k in pick(files[lev], None if n is None else max(6, n // 7))]
        for d in ex.map(coarse, rest):
            for q, v in d.items():
                r[q] += v
    r.update(example)
    if not complete:
        return {k: v for k, v in r.items() if k not in ("expected_chunks", "missing_chunks")}
    r["ok"] = bool(r["pyramid_chunks"] and (r["level0_chunks"] or not level0)) and not any(
        r[q] for q in ("missing_chunks", "unexpected_files", "wrong_metadata", "gap_wrong_values", "gap_nonzero_outside_mask", "kept_changed", "pyramid_wrong_voxels"))
    return r
