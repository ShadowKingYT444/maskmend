"""From a pair description (JSON) to a mask patch."""
from __future__ import annotations

import json
import math

import numpy as np
from scipy import ndimage as ni

from . import gaps as G
from .io import Array, open_original
from .masks import Chain, Packed, Transform, clean, read_mask_frames, reconstruct, transfer
from .relation import Grid, infer_grid, infer_window, window
from .repair import Patch

SOURCE_F = 16      # the source mask is read on a grid of 16 voxels (pyramid level 3)
OPEN_END_MM = 3.0  # at an open end the edge correction fades with this length (chosen on development slabs)
MIN_FRAMES = 8     # a wrong object must stay for this many mask frames, one odd frame is not a gap


def probe(masked_root, original_root, tries=60, workers=12):
    """Window and mask grid from real chunks. Takes chunks around the middle of the volume where the mask border passes."""
    m, o = Array(masked_root, 0), open_original(original_root)
    n = m.nchunks
    win = grid = None
    frac = []
    for t in range(tries):
        z = (n[0] * (3 + t % 5)) // 10
        k = (z, n[1] // 2, (t * 7 + 3) % n[2])
        a = m.chunk(k)
        if a is None or not a.any():
            continue
        b = o.chunk(k)
        if win is None and (a > 0).mean() > 0.05:
            win = infer_window(b, a)
            if win[2] < 1.0:
                raise ValueError(f"masked is not a windowed copy of the original (best match {win[2]:.4f})")
        if win:
            w = window(b, *win[:2])
            frac.append(float((a[a > 0] == w[a > 0]).mean()))
            if (a > 0).mean() < 0.97:
                g = infer_grid(a, w, k)
                grid = g if grid is None else (min(g, grid) if g else grid)
                if g and len(frac) > 3:
                    break
    return dict(window=list(win[:2]), mask_grid=grid, chunks_checked=len(frac), voxels_equal=min(frac))


class Source:
    """Mask of another masked scan of the same scroll, seen from the target volume.
    cfg["also"] can list more scans. Where such a mask shows the same object, the two shapes are joined: a tracker error in one
    scan then costs no papyrus."""

    def __init__(self, cfg, grid):
        self.cfg, self.grid = cfg, grid
        self.map = Chain([(Transform(u), way) for u, way in cfg["transforms"]])
        self.src_grid = Grid(SOURCE_F, Array(cfg["masked"], 0).shape)
        self.cache = {}
        self.also = [Source(c, grid) for c in cfg.get("also", [])]

    def _packed(self, k0, k1):
        H, W = self.grid.yx
        f = self.grid.f
        p = np.array([[x * f, y * f, k * f - 0.5] for k in (k0, k1) for y in (0, H) for x in (0, W)], float)
        z = (self.map(p)[:, 2] + 0.5) / SOURCE_F
        a, b = max(0, int(z.min()) - 5), min(self.src_grid.frames, int(z.max()) + 7)
        a -= a % 32
        parts = []
        for c in range(a, b, 32):
            if c not in self.cache:
                self.cache[c] = np.packbits(read_mask_frames(self.cfg["masked"], self.src_grid, c, min(c + 32, self.src_grid.frames)), axis=-1)
            parts.append(self.cache[c])
        if not parts:
            return None
        bits = np.concatenate(parts)
        return Packed(bits, (len(bits),) + self.src_grid.yx, a)

    def soft(self, k0, k1):
        s = self._packed(k0, k1)
        if s is None:                                  # the other scan ends before these frames
            return np.zeros((k1 - k0, *self.grid.yx), "f4")
        fn = self.map
        shifted = lambda p: fn(p) - np.array([0.0, 0.0, s.first * SOURCE_F])
        out = transfer(Packed(s.bits, s.shape, 0), SOURCE_F, -0.5, self.grid, k0, k1, shifted)
        for other in self.also:
            join(out, other.soft(k0, k1))
        return out


def join(a, b):
    """Union of two soft masks, frame by frame, in place in `a`. A frame of `b` is used only if it shows the same object."""
    for p, q in zip(a, b):
        u, v = p > 0.5, q > 0.5
        n = min(u.sum(), v.sum())
        if n and (u & v).sum() > 0.5 * n:
            np.maximum(p, q, out=p)


def wrong_object(m, x, blank=0.1):
    """Published frame `m` against the silhouette `x` from the other scan. True if `m` is nearly empty, or if it shows something
    else (less than half of the smaller shape is common). A mask that is only tighter than `x` is fine: `x` can include air."""
    if not x.any():
        return False
    m = clean(m) if m.any() else m
    if m.any():                                        # `m` covers one whole piece of `x`: correct, the other pieces of `x` are case or holder
        lab, n = ni.label(x)
        c = np.bincount(lab[m], minlength=n + 1)
        c[0] = 0
        i = int(c.argmax())
        if c[i] > 0.5 * max(m.sum(), (lab == i).sum()):
            return False
    return m.sum() < blank * x.sum() or (m & x).sum() < 0.5 * min(m.sum(), x.sum())


def partial_frames(masked_root, grid, src, k0, k1):
    """Frames in k0 ... k1-1 where the published mask does not show the scroll."""
    out = []
    for a in range(k0, k1, 32):
        b = min(k1, a + 32)
        x = src.soft(a, b) > 0.5
        m = read_mask_frames(masked_root, grid, a, b)
        out += [a + i for i in range(b - a) if wrong_object(m[i], x[i])]
    return out


def _coarse(root, level):
    """Finest pyramid level up to `level`, whole volume, as a boolean stack."""
    for lev in range(level, -1, -1):
        try:
            v = Array(root, lev)
        except FileNotFoundError:
            continue
        return 1 << lev, v.read(0, v.shape[0]) > 0
    raise FileNotFoundError(root)


def lost_batches(masked_root, grid, src, every=128):
    """Compare one slice in every `every` slices with the other scan (small pyramid levels, seconds) and list the mask frames
    that do not show the scroll. This also finds places where the tracker followed another object, so the slice is not blank."""
    s, pub = _coarse(masked_root, 5)
    fs, other = _coarse(src.cfg["masked"], 6)
    other = Packed.pack(other)
    out = []
    n = s // grid.f
    for j in range(every // s // 2, len(pub), max(1, every // s)):
        k = (2 * j + 1) * s // (2 * grid.f)                  # mask frame at the centre of the coarse slice
        if n < 2 or k >= grid.frames:
            continue
        x = transfer(other, fs, (fs - 1) / 2, grid, k, k + 1, src.map, sigma=0.5)[0] > 0.5
        m = np.pad(pub[j].repeat(n, 0).repeat(n, 1), ((0, n), (0, n)))[:x.shape[0], :x.shape[1]]
        if x.sum() > 0.05 * x.size and wrong_object(m, x):
            out.append(k)
    return out


def make_patch(pair, log=print, extra=(), z=None):
    """Detect gaps and rebuild the mask in them. `pair` is the dict of a pair file. z = (z0, z1): only gaps that touch these slices."""
    info = probe(pair["masked"], pair["original"])
    log(f"window {info['window']}, mask grid {info['mask_grid']}, {info['voxels_equal']:.6f} of the masked voxels reproduced")
    v = Array(pair["masked"], 0)
    grid = Grid(info["mask_grid"], v.shape)
    decay = pair.get("open_end_mm", OPEN_END_MM) * 1000 / (grid.f * pair["voxel_um"])
    found = G.detect(pair["masked"], grid)["gaps"] + [dict(g) for g in extra]
    chosen = lambda g, reach=0: z is None or (g["z"][0] < z[1] + reach and z[0] - reach < g["z"][1])
    span = max(16, 256 // grid.f)            # a gap is widened by up to `span` frames, so gaps this near to the range count too
    every = found
    if z is not None:
        log(f"all blank ranges: {[tuple(g['z']) for g in found]}")
        found = [g for g in found if chosen(g, span * grid.f)]
    src = Source(pair["source"], grid) if pair.get("source") else None
    if src and pair.get("wrong_object_check", True):
        for k in lost_batches(pair["masked"], grid, src):
            if not any(g["frames"][0] <= k < g["frames"][1] for g in every) and chosen(dict(z=grid.zrange(k, k + 1)), span * grid.f):
                log(f"frame {k} (z {grid.zrange(k, k + 1)}) is not blank but shows another object")
                near = [g for g in found if g["frames"][1] == k // 16 * 16 or g["frames"][0] == k // 16 * 16 + 16]
                if not near:
                    found.append(dict(kind="inside", frames=[k, k + 1], z=list(grid.zrange(k, k + 1)), wrong_object=True))
    # a gap may continue in frames that are not blank but show another object
    for g in found:
        if src and pair.get("wrong_object_check", True):
            k0, k1 = g["frames"]
            up = partial_frames(pair["masked"], grid, src, k1, min(grid.frames, k1 + span))
            dn = partial_frames(pair["masked"], grid, src, max(0, k0 - span), k0)
            while up and up[0] == k1:
                k1 += 1
                up.pop(0)
            while dn and dn[-1] == k0 - 1:
                k0 -= 1
                dn.pop()
            if [k0, k1] != g["frames"]:
                log(f"frames {g['frames']} widened to {[k0, k1]}: the neighbour frames do not show the scroll")
                g["blank_frames"], g["frames"] = g["frames"], [k0, k1]
                g["z"] = list(grid.zrange(k0, k1))
    found = [g for g in found if not g.get("wrong_object") or g["frames"][1] - g["frames"][0] >= MIN_FRAMES]
    found.sort(key=lambda g: g["frames"][0])
    merged = []
    for g in found:                  # widened gaps can touch
        if merged and g["frames"][0] <= merged[-1]["frames"][1]:
            merged[-1]["frames"][1] = max(merged[-1]["frames"][1], g["frames"][1])
            merged[-1]["z"] = list(grid.zrange(*merged[-1]["frames"]))
        else:
            merged.append(g)
    stacks, kept = [], []
    for g in filter(chosen, merged):
        k0, k1 = g["frames"]
        one = lambda k: read_mask_frames(pair["masked"], grid, k, k + 1)[0] if 0 <= k < grid.frames else None
        before, after = (None if g["kind"] == "start" else one(k0 - 1)), (None if g["kind"] == "end" else one(k1))
        if src is None and (before is None or after is None):
            log(f"skip {g['kind']} gap {g['z']}: no second scan to take the shape from")
            continue
        soft = None
        if src:
            pad0, pad1 = max(0, k0 - 1), min(grid.frames, k1 + 1)
            block = {}
            def soft(a, b, lo=pad0, hi=pad1, block=block):
                s = lo + (a - lo) // 32 * 32
                if s not in block:
                    block.clear()
                    block[s] = src.soft(s, min(hi, s + 32))
                return block[s][a - s:b - s]
        m = reconstruct(k0, k1, before, after, soft, decay=decay)
        log(f"{g['kind']} gap z {g['z'][0]}-{g['z'][1]}: mask rebuilt, mean area {m.mean() * m[0].size:.0f} cells")
        stacks.append(Packed.pack(m, k0))
        kept.append(g)
    meta = dict(name=pair["name"], masked=pair["masked"], original=pair["original"], voxel_um=pair["voxel_um"], shape=list(v.shape),
                window=info["window"], mask_grid=info["mask_grid"], gaps=kept, source=pair.get("source"),
                method="transfer + edge residual" if src else "signed distance interpolation")
    return Patch(meta, stacks)


def load_pair(path):
    return json.load(open(path))
