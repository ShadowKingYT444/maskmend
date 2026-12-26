"""Zarr v2 arrays (raw or compressed chunks) and TIFF stacks, over HTTP(S) or on local disk."""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import re
import threading
import time
from pathlib import Path

import numpy as np
import requests

_tls = threading.local()
traffic = {"bytes": 0}                       # downloaded so far, for the report at the end of a command
_traffic_lock = threading.Lock()


def session():
    if not hasattr(_tls, "s"):
        _tls.s = requests.Session()
    return _tls.s


def is_url(root):
    return str(root).startswith(("http://", "https://"))


def get_bytes(url, start=None, stop=None, tries=6):
    """GET with retries. Returns None only for a real 404. Any other failure raises: a network error is never a gap."""
    headers = {} if start is None else {"Range": f"bytes={start}-{stop - 1}"}
    for t in range(tries):
        try:
            r = session().get(url, headers=headers, timeout=120)
            if r.status_code == 404:
                return None
            if r.status_code == (200 if start is None else 206):
                want = r.headers.get("Content-Length")
                if want is None or r.headers.get("Content-Encoding") or int(want) == len(r.content):
                    if start is None or len(r.content) == stop - start:
                        with _traffic_lock:
                            traffic["bytes"] += len(r.content)
                        return r.content
            err = f"HTTP {r.status_code}, {len(r.content)} bytes"
        except requests.RequestException as e:
            err = repr(e)
        time.sleep(min(30, 0.5 * 2 ** t))
    raise IOError(f"{url}: {err}")


class Array:
    """One level of a zarr v2 volume (C order)."""

    def __init__(self, root, level=0):
        self.root, self.level = str(root).rstrip("/"), int(level)
        self.base = f"{self.root}/{self.level}"
        raw = self._get(".zarray")
        if raw is None:
            raise FileNotFoundError(f"{self.base}/.zarray")
        self.meta = m = json.loads(raw)
        if m.get("filters") or m.get("order", "C") != "C":
            raise ValueError(f"{self.base}: filters and Fortran order are not supported")
        self.codec = None
        if m.get("compressor"):
            import numcodecs
            self.codec = numcodecs.get_codec(m["compressor"])
        self.shape, self.chunks = tuple(m["shape"]), tuple(m["chunks"])
        self.dtype, self.sep = np.dtype(m["dtype"]), m.get("dimension_separator", ".")
        self.nchunks = tuple(-(-s // c) for s, c in zip(self.shape, self.chunks))

    def _get(self, rel, a=None, b=None):
        if is_url(self.base):
            return get_bytes(f"{self.base}/{rel}", a, b)
        p = Path(self.base, rel)
        if not p.exists():
            return None
        with open(p, "rb") as f:
            if a is None:
                return f.read()
            f.seek(a)
            return f.read(b - a)

    def key(self, k):
        return self.sep.join(str(int(q)) for q in k)

    def decode(self, raw):
        """Stored bytes -> chunk."""
        return np.frombuffer(self.codec.decode(raw) if self.codec else raw, self.dtype).reshape(self.chunks)

    def encode(self, c):
        """Chunk -> stored bytes, with the same compressor as the volume."""
        return bytes(self.codec.encode(np.ascontiguousarray(c))) if self.codec else c.tobytes()

    def chunk(self, k):
        """Full chunk, or None when the object does not exist (a zarr reader would silently return fill_value)."""
        raw = self._get(self.key(k))
        return None if raw is None else self.decode(raw)

    def chunk_slices(self, k, a, b):
        """Slices a..b (inside the chunk), by one byte range if the chunks are not compressed."""
        if self.codec:
            c = self.chunk(k)
            return None if c is None else c[a:b]
        n = self.chunks[1] * self.chunks[2] * self.dtype.itemsize
        raw = self._get(self.key(k), a * n, b * n)
        return None if raw is None else np.frombuffer(raw, self.dtype).reshape(b - a, *self.chunks[1:])

    def read(self, z0, z1, yx=None, workers=12):
        """Dense [z0:z1, y, x] box. yx = (y0, y1, x0, x1). Missing chunks are zero."""
        y0, y1, x0, x1 = yx or (0, self.shape[1], 0, self.shape[2])
        z0, y0, x0 = max(z0, 0), max(y0, 0), max(x0, 0)
        z1, y1, x1 = min(z1, self.shape[0]), min(y1, self.shape[1]), min(x1, self.shape[2])
        out = np.zeros((max(z1 - z0, 0), max(y1 - y0, 0), max(x1 - x0, 0)), self.dtype)
        if not out.size:
            return out
        cz, cy, cx = self.chunks

        def one(k):
            a, b = max(z0, k[0] * cz), min(z1, (k[0] + 1) * cz)
            q = self.chunk_slices(k, a - k[0] * cz, b - k[0] * cz)
            if q is None:
                return
            c, d = max(y0, k[1] * cy), min(y1, (k[1] + 1) * cy)
            e, f = max(x0, k[2] * cx), min(x1, (k[2] + 1) * cx)
            out[a - z0:b - z0, c - y0:d - y0, e - x0:f - x0] = q[:, c - k[1] * cy:d - k[1] * cy, e - k[2] * cx:f - k[2] * cx]

        ks = [(k, j, i) for k in range(z0 // cz, -(-z1 // cz)) for j in range(y0 // cy, -(-y1 // cy))
              for i in range(x0 // cx, -(-x1 // cx))]
        with cf.ThreadPoolExecutor(workers) as ex:
            list(ex.map(one, ks))
        return out

    # ---- which chunks exist, without reading them ----
    def _listdir(self, rel):
        """Names under a prefix: S3 list API, HTML index page, or local directory. None if listing is not possible."""
        if not is_url(self.base):
            p = Path(self.base, rel)
            return sorted(os.listdir(p)) if p.is_dir() else []
        m = re.match(r"(https://[^/]*amazonaws\.com)/(.*)", self.base)
        if m:
            names, token = [], ""
            while True:
                u = f"{m[1]}/?list-type=2&delimiter=/&prefix={m[2]}/{rel}/" + (f"&continuation-token={requests.utils.quote(token, safe='')}" if token else "")
                t = get_bytes(u).decode()
                names += [q.rstrip("/").rsplit("/", 1)[-1] for q in re.findall(r"<(?:Key|Prefix)>([^<]+)</", t) if not q.endswith(f"/{rel}/")]
                nx = re.search(r"<NextContinuationToken>([^<]+)<", t)
                if not nx:
                    return names
                token = nx[1]
        t = get_bytes(f"{self.base}/{rel}/")
        if t is None:
            return []
        if b"Index of" not in t:
            return None
        return [q.rstrip("/") for q in re.findall(r'href="([^"?]+)"', t.decode()) if q not in ("../", "/") and not q.startswith("/")]

    def layer_count(self, z, workers=12):
        """Number of stored chunks in chunk layer z (listing only; HEAD requests if the host has no listing)."""
        if self.sep != "/":
            raise ValueError("listing needs '/' separated chunk keys")
        rows = self._listdir(str(z))
        with cf.ThreadPoolExecutor(workers) as ex:
            if rows is None:
                ks = [(z, y, x) for y in range(self.nchunks[1]) for x in range(self.nchunks[2])]
                return sum(ex.map(lambda k: session().head(f"{self.base}/{self.key(k)}", timeout=60).status_code == 200, ks))
            rows = [r for r in rows if r.isdigit()]
            return sum(len([q for q in (n or []) if q.isdigit()]) for n in ex.map(lambda r: self._listdir(f"{z}/{r}"), rows))


class TiffStack:
    """Original scan stored as one uncompressed TIFF per slice (0000.tif ...), seen as 128^3 chunks.
    Only the needed rows are fetched. Rows are cached, so visit chunks with x as the fastest index."""

    level, dtype, chunks = 0, np.dtype("<u2"), (128, 128, 128)

    def __init__(self, root, cache_mb=900):
        self.root = str(root).rstrip("/")
        read = (lambda n, a=None, b=None: get_bytes(f"{self.root}/{n}", a, b)) if is_url(root) else self._local
        self._read = read
        m = json.loads(read("meta.json"))
        self.shape = (m["slices"], m["height"], m["width"])
        self.nchunks = tuple(-(-s // 128) for s in self.shape)
        self.digits = len(str(m["slices"] - 1))
        self.offset = None
        self.cache, self.order, self.lock = {}, [], threading.Lock()
        self.limit = max(256, int(cache_mb * 1e6 / (128 * self.shape[2] * 2)))

    def _local(self, name, a=None, b=None):
        p = Path(self.root, name)
        if not p.exists():
            return None
        d = p.read_bytes()
        return d if a is None else d[a:b]

    def _data_offset(self):
        if self.offset is None:
            import io as _io

            import tifffile
            with tifffile.TiffFile(_io.BytesIO(self._read(f"{0:0{self.digits}d}.tif"))) as t:
                p = t.pages[0]
                if p.compression != 1 or p.shape != self.shape[1:] or p.dtype != np.uint16 or not p.is_contiguous:
                    raise ValueError("only plain uncompressed u16 slices are supported")
                self.offset, self.dtype = int(p.dataoffsets[0]), np.dtype(t.byteorder + "u2")
        return self.offset

    def _rows(self, z, ky):
        with self.lock:
            if (z, ky) in self.cache:
                return self.cache[(z, ky)]
        w, o = self.shape[2], self._data_offset()
        y0, y1 = ky * 128, min(ky * 128 + 128, self.shape[1])
        raw = self._read(f"{z:0{self.digits}d}.tif", o + y0 * w * 2, o + y1 * w * 2)
        if raw is None:
            raise IOError(f"{self.root}: slice {z} is missing")
        a = np.frombuffer(raw, self.dtype).reshape(y1 - y0, w)
        with self.lock:
            if (z, ky) not in self.cache:
                self.cache[(z, ky)] = a
                self.order.append((z, ky))
                while len(self.order) > self.limit:
                    self.cache.pop(self.order.pop(0), None)
        return a

    def chunk_slices(self, k, a, b):
        self._data_offset()
        out = np.zeros((b - a, 128, 128), "<u2")
        zs = [z for z in range(k[0] * 128 + a, k[0] * 128 + b) if z < self.shape[0]]
        with cf.ThreadPoolExecutor(8) as ex:
            for i, r in enumerate(ex.map(lambda z: self._rows(z, k[1]), zs)):
                q = r[:, k[2] * 128:k[2] * 128 + 128]
                out[i, :q.shape[0], :q.shape[1]] = q
        return out

    def chunk(self, k):
        return self.chunk_slices(k, 0, 128)


def open_original(root):
    """Zarr volume or folder of TIFF slices."""
    try:
        return Array(root, 0)
    except FileNotFoundError:
        return TiffStack(root)
