"""Mask patch (small file) -> repaired chunks (overlay zarr), for all pyramid levels."""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import os
import threading
from pathlib import Path

import numpy as np

from .io import Array, get_bytes, is_url, open_original
from .masks import Packed
from .relation import Grid, half_even_mean8, window


class Patch:
    """Everything that is needed to repair one volume: gap masks (bit-packed) + where the two volumes are."""

    def __init__(self, info, stacks):
        self.info, self.stacks = info, stacks
        self.grid = Grid(info["mask_grid"], info["shape"])
        self.gaps = [tuple(g["z"]) for g in info["gaps"]]

    def save(self, path):
        d = {f"gap{i}": s.bits for i, s in enumerate(self.stacks)}
        np.savez_compressed(path, info=np.array(json.dumps(self.info)), **d)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            info = json.loads(str(z["info"]))
            st = [Packed(z[f"gap{i}"], (g["frames"][1] - g["frames"][0],) + Grid(info["mask_grid"], info["shape"]).yx, g["frames"][0])
                  for i, g in enumerate(info["gaps"])]
        return cls(info, st)

    def only(self, z):
        """The same patch with only the gaps that touch the slices z = (z0, z1). None keeps all gaps."""
        if z is None:
            return self
        keep = [i for i, g in enumerate(self.gaps) if g[0] < z[1] and z[0] < g[1]]
        if not keep:
            raise SystemExit(f"no gap in z {z[0]}-{z[1]}; gaps: {self.gaps}")
        return Patch(dict(self.info, gaps=[self.info["gaps"][i] for i in keep]), [self.stacks[i] for i in keep])

    def touches(self, z0, z1):
        return any(a < z1 and z0 < b for a, b in self.gaps)

    def mask_box(self, z0, z1, y0, y1, x0, x1):
        """(gap, keep): which slices are repaired, and the mask there."""
        gap = np.zeros(z1 - z0, bool)
        keep = np.zeros((z1 - z0, y1 - y0, x1 - x0), bool)
        for (a, b), s in zip(self.gaps, self.stacks):
            a, b = max(a, z0), min(b, z1)
            if a < b:
                gap[a - z0:b - z0] = True
                keep[a - z0:b - z0] = self.grid.expand(s.frames, a, b, y0, y1, x0, x1)
        return gap, keep


class Builder:
    """Makes repaired chunks. Slices outside the gaps are copied from the published masked volume, bit for bit."""

    def __init__(self, patch, out=None, masked=None, original=None, workers=12, keep_level0=True):
        self.p, self.out = patch, None if out is None else Path(out)
        self.masked_root, self.original_root = masked or patch.info["masked"], original or patch.info["original"]
        self.levels = []
        for lev in range(16):
            try:
                self.levels.append(Array(self.masked_root, lev))
            except FileNotFoundError:
                break
        self.orig = open_original(self.original_root)
        self.lo, self.hi = patch.info["window"]
        self.pool = cf.ThreadPoolExecutor(workers)
        self.keep_level0 = keep_level0
        self.done, self._lock = {}, threading.Lock()
        self.stats = dict(built=0, resumed=0, empty=0, original_missing=0)
        if self.out:
            self.out.mkdir(parents=True, exist_ok=True)
            self._log = self.out / ".maskmend.jsonl"
            if self._log.exists():
                if not self._log.read_bytes().endswith(b"\n"):
                    with open(self._log, "a") as f:      # an interruption can cut the last line
                        f.write("\n")
                for line in open(self._log):
                    try:
                        r = json.loads(line)
                    except ValueError:      # a line cut by an interruption
                        continue
                    self.done[(r["l"], *r["k"])] = r["sha256"]
            self._write_meta()

    # ---- output ----
    def _path(self, lev, k):
        return self.out / str(lev) / self.levels[lev].key(k)

    def _atomic(self, path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{threading.get_ident()}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)

    def _write_meta(self):
        for lev, a in enumerate(self.levels):
            self._atomic(self.out / str(lev) / ".zarray", json.dumps(a.meta, indent=1).encode())
        for f in (".zgroup", ".zattrs"):
            raw = get_bytes(f"{self.masked_root}/{f}") if is_url(self.masked_root) else Path(self.masked_root, f).read_bytes() if Path(self.masked_root, f).exists() else None
            if raw:
                self._atomic(self.out / f, raw)

    def _store(self, lev, k, c):
        """Logs the sha256 of the voxel data ("empty" for an all-zero chunk). Empty chunks are written only where a published object must be replaced."""
        if self.out is None:
            return
        empty = not c.any()
        write = (self.keep_level0 or lev > 0)
        if write:
            if not empty or self._published(lev, k):
                self._atomic(self._path(lev, k), self.levels[lev].encode(c))
        h = "empty" if empty else hashlib.sha256(c.tobytes()).hexdigest()
        with self._lock:
            self.done[(lev, *k)] = h
            with open(self._log, "a") as f:
                f.write(json.dumps(dict(l=lev, k=[int(q) for q in k], sha256=h, saved=bool(write))) + "\n")

    def _published(self, lev, k):
        return self.levels[lev].chunk_slices(k, 0, 1) is not None

    def _load(self, lev, k):
        """Chunk from the overlay, or None if the file is damaged."""
        try:
            return self.levels[lev].decode(self._path(lev, k).read_bytes())
        except Exception:
            return None

    def _resume(self, lev, k):
        h = self.done.get((lev, *k))
        if h is None:
            return None
        if h == "empty":
            return np.zeros(self.levels[lev].chunks, self.levels[lev].dtype)
        if (self.keep_level0 or lev > 0) and self._path(lev, k).exists():
            c = self._load(lev, k)
            if c is not None and hashlib.sha256(c.tobytes()).hexdigest() == h:
                return c
        return None

    # ---- content ----
    def zspan(self, lev, kz):
        c = self.levels[lev].chunks[0] << lev
        return kz * c, min((kz + 1) * c, self.levels[0].shape[0])

    def level0(self, k):
        v = self.levels[0]
        box = [(i * c, min((i + 1) * c, s)) for i, c, s in zip(k, v.chunks, v.shape)]
        gap, keep = self.p.mask_box(*(q for b in box for q in b))
        out = np.zeros(v.chunks, v.dtype)
        nz, ny, nx = keep.shape
        if not gap.all():
            old = v.chunk(k)
            if old is not None:
                g = np.nonzero(~gap)[0]
                out[g] = old[g]
        rows = np.nonzero(keep.any((1, 2)))[0]
        if len(rows):
            a, b = int(rows[0]), int(rows[-1]) + 1
            src = self.orig.chunk_slices(k, a, b)
            if src is None:
                with self._lock:
                    self.stats["original_missing"] += 1
            else:
                out[a:b, :ny, :nx] = np.where(gap[a:b, None, None], window(src[:, :ny, :nx], self.lo, self.hi) * keep[a:b], out[a:b, :ny, :nx])
        return out

    def chunk(self, lev, k):
        """Repaired chunk at any level. Coarse levels are averaged from the finer repaired level, like the source pyramid."""
        v = self.levels[lev]
        if any(i >= n for i, n in zip(k, v.nchunks)):
            return np.zeros(v.chunks, v.dtype)
        if not self.p.touches(*self.zspan(lev, k[0])):
            c = v.chunk(k)
            return np.zeros(v.chunks, v.dtype) if c is None else c
        c = self._resume(lev, k)
        if c is not None:
            self.stats["resumed"] += 1
            return c
        if lev == 0:
            c = self.level0(k)
        else:
            f = self.levels[lev - 1]
            kids = [(2 * k[0] + i, 2 * k[1] + j, 2 * k[2] + l) for i in (0, 1) for j in (0, 1) for l in (0, 1)]
            kids = [q for q in kids if all(a < n for a, n in zip(q, f.nchunks))]
            got = list(self.pool.map(lambda q: self.chunk(0, q), kids)) if lev == 1 else [self.chunk(lev - 1, q) for q in kids]
            c = np.zeros(v.chunks, v.dtype)
            for q, g in zip(kids, got):
                n = [min(m, s - i * m) for i, m, s in zip(q, f.chunks, f.shape)]
                h = half_even_mean8(g[:n[0], :n[1], :n[2]])
                o = [(i & 1) * (m // 2) for i, m in zip(q, f.chunks)]
                c[o[0]:o[0] + h.shape[0], o[1]:o[1] + h.shape[1], o[2]:o[2] + h.shape[2]] = h
        self._store(lev, k, c)
        self.stats["built"] += 1
        self.stats["empty"] += not c.any()
        return c

    # ---- quick coarse levels for the on-the-fly reader ----
    def coverage(self, lev, k):
        """Per voxel of a level-`lev` chunk: (share of its volume in a gap, share in a gap and inside the rebuilt mask)."""
        s, f, v = 1 << lev, self.p.grid.f, self.levels[lev]
        n = [min(c, q - i * c) for i, c, q in zip(k, v.chunks, v.shape)]
        H, W = self.p.grid.yx
        half = max(1, f // 2)                          # frame borders are multiples of f/2
        sub = max(1, s // half)
        gap, cov = np.zeros(n[0], "f4"), np.zeros(n, "f4")
        y0, x0 = k[1] * v.chunks[1] * s, k[2] * v.chunks[2] * s
        for z in range(n[0]):
            for i in range(sub):
                zz = (k[0] * v.chunks[0] + z) * s + i * (s // sub)
                for (a, b), st in zip(self.p.gaps, self.p.stacks):
                    if a <= zz < b:
                        gap[z] += 1 / sub
                        fr = st.frames(int(self.p.grid.frame(zz)), int(self.p.grid.frame(zz)) + 1)[0]
                        if s <= f:
                            m = fr[(y0 + np.arange(n[1]) * s) // f][:, (x0 + np.arange(n[2]) * s) // f]
                        else:
                            r = s // f
                            q = np.zeros((n[1] * r, n[2] * r), "f4")
                            t = fr[y0 // f:min(H, y0 // f + n[1] * r), x0 // f:min(W, x0 // f + n[2] * r)]
                            q[:t.shape[0], :t.shape[1]] = t
                            m = q.reshape(n[1], r, n[2], r).mean((1, 3))
                        cov[z] += m / sub
        return gap, cov

    def approx(self, lev, k):
        """Coarse chunk from the same level of the original pyramid: one small download instead of 8^lev chunks.
        The window is applied after averaging instead of before, so values can differ slightly from the exact chunk."""
        v = self.levels[lev]
        if any(i >= n for i, n in zip(k, v.nchunks)) or not self.p.touches(*self.zspan(lev, k[0])):
            return self.chunk(lev, k)
        gap, cov = self.coverage(lev, k)
        n = cov.shape
        old = v.chunk(k)
        out = np.zeros(v.chunks, v.dtype)
        part = np.zeros(n, "f4") if old is None else old[:n[0], :n[1], :n[2]] * (gap[:, None, None] < 1)
        if cov.any():
            src = Array(self.original_root, lev).chunk(k)
            if src is not None:
                part = part + window(src[:n[0], :n[1], :n[2]], self.lo, self.hi) * cov
        out[:n[0], :n[1], :n[2]] = np.clip(np.rint(part), 0, 255)
        return out

    def touched(self, lev):
        v = self.levels[lev]
        zs = [z for z in range(v.nchunks[0]) if self.p.touches(*self.zspan(lev, z))]
        return [(z, y, x) for z in zs for y in range(v.nchunks[1]) for x in range(v.nchunks[2])]

    def recheck(self):
        """Rebuild chunks that the log promises but that are missing or damaged on disk."""
        bad = []
        for (lev, *k), h in list(self.done.items()):
            if h == "empty" or (lev == 0 and not self.keep_level0):
                continue
            c = self._load(lev, k) if self._path(lev, k).exists() else None
            if c is None or hashlib.sha256(c.tobytes()).hexdigest() != h:
                bad.append((lev, *k))
        for b in bad:
            del self.done[b]
        for lev, *k in sorted(bad):
            self.chunk(lev, tuple(k))
        return len(bad)

    def run(self, progress=None, lanes=2):
        """Level 1 first (each chunk pulls its eight level-0 chunks), then the coarser levels from the saved finer ones.
        Memory: about lanes x 8 original chunks."""
        self.stats["rebuilt_damaged"] = self.recheck()
        todo = self.touched(1)
        with cf.ThreadPoolExecutor(lanes) as ex:
            for i, _ in enumerate(ex.map(lambda k: self.chunk(1, k) is None, todo)):
                if progress and (i % 20 == 19 or i + 1 == len(todo)):
                    progress(i + 1, len(todo), self.stats)
        for lev in range(2, len(self.levels)):
            for k in self.touched(lev):
                self.chunk(lev, k)
        return self.stats


def write_manifest(out):
    """sha256 list (voxel data, C order) of all chunks from the log (last entry wins), sorted. Same input gives the same file."""
    out = Path(out)
    last = {}
    for line in open(out / ".maskmend.jsonl"):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        last[(r["l"], *r["k"])] = r
    lines = [f"{r['sha256']}  {k[0]}/{k[1]}/{k[2]}/{k[3]}{'' if r['saved'] else '  (not saved)'}" for k, r in sorted(last.items())]
    (out / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n")
    return len(lines)


def write_references(out, patch, dest=None, overlay_url=None):
    """fsspec 'reference' JSON: every chunk of the repaired volume -> overlay file (repaired) or published URL (rest)."""
    out = Path(out)
    link = lambda root: root if "://" in str(root) else "file://" + str(Path(root).resolve())
    base = overlay_url.rstrip("/") if overlay_url else link(out)
    refs = {}
    for f in (".zgroup", ".zattrs"):
        if (out / f).exists():
            refs[f] = (out / f).read_text()
    b = Builder(patch, None)
    for lev, v in enumerate(b.levels):
        refs[f"{lev}/.zarray"] = json.dumps(v.meta)
        bad = {z for z in range(v.nchunks[0]) if patch.touches(*b.zspan(lev, z))}
        def names(z):
            r = []
            for y in v._listdir(str(z)) or []:
                if y.isdigit():
                    r += [f"{z}/{y}/{x}" for x in v._listdir(f"{z}/{y}") if x.isdigit()]
            return r
        for ns in b.pool.map(names, range(v.nchunks[0])):          # published chunks first: the overlay may hold only some of the slabs
            for n in ns:
                refs[f"{lev}/{n}"] = [f"{link(v.base)}/{n}"]
        for z in sorted(bad):
            for p in sorted((out / str(lev) / str(z)).glob("*/*")):
                if p.name.isdigit():
                    n = f"{lev}/{z}/{p.parent.name}/{p.name}"
                    refs[n] = [f"{base}/{n}"]
    dest = Path(dest or out / "repaired.refs.json")
    dest.write_text(json.dumps({"version": 1, "refs": refs}))
    return dest, len(refs)
