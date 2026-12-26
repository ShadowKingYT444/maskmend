"""Open a repaired volume without a full download.

    from maskmend.reader import open_repaired
    level0 = open_repaired("patches/PHerc1667-7.91um.npz")["0"]      # repaired on the fly, nothing to download first
    level0 = open_repaired("patches/PHerc1667-7.91um.npz", overlay="/data/overlay.zarr")["0"]
"""
from __future__ import annotations

import asyncio
import json

import numpy as np
import zarr
from zarr.abc.store import RangeByteRequest, OffsetByteRequest, SuffixByteRequest, Store
from zarr.core.buffer import default_buffer_prototype

from .io import Array, get_bytes, is_url
from .repair import Builder, Patch


class RepairedStore(Store):
    """Read-only zarr store. Chunks outside the gaps come from the published volume, unchanged. Chunks in a gap come
    from the overlay if they are there; otherwise they are computed from the original scan and the mask patch.
    Level 0 and 1 are always exact. Without an overlay the coarser levels use the pyramid of the original (see Builder.approx);
    pass exact=True to average them from level 0 (slow: one level-3 chunk needs up to 512 level-0 chunks)."""

    supports_writes = supports_deletes = supports_partial_writes = False
    supports_listing = True

    def __init__(self, patch, overlay=None, workers=8, exact=False, **kw):
        super().__init__(read_only=True)
        self.patch = patch if isinstance(patch, Patch) else Patch.load(patch)
        self.overlay = overlay
        self.b = Builder(self.patch, None, workers=workers, **kw)
        self.exact = exact or not isinstance(self.b.orig, Array)      # a TIFF stack has no pyramid

    def __eq__(self, other):
        return self is other

    def fetch(self, key):
        root = self.b.masked_root
        parts = key.split("/")
        if len(parts) == 4 and all(p.isdigit() for p in parts):
            lev, k = int(parts[0]), tuple(int(p) for p in parts[1:])
            if lev < len(self.b.levels) and self.patch.touches(*self.b.zspan(lev, k[0])):
                if self.overlay:
                    if is_url(self.overlay):
                        raw = get_bytes(f"{str(self.overlay).rstrip('/')}/{key}")
                    else:
                        try:
                            raw = open(f"{self.overlay}/{key}", "rb").read()
                        except FileNotFoundError:
                            raw = None
                    if raw is not None:
                        return raw
                c = self.b.chunk(lev, k) if lev < 2 or self.exact else self.b.approx(lev, k)
                return self.b.levels[lev].encode(c) if c.any() else None
            if lev < len(self.b.levels):
                return self.b.levels[lev]._get(self.b.levels[lev].key(k))
        if parts[-1] in (".zarray", ".zgroup", ".zattrs"):
            if is_url(root):
                return get_bytes(f"{root}/{key}")
            try:
                return open(f"{root}/{key}", "rb").read()
            except FileNotFoundError:
                return None
        return None

    async def get(self, key, prototype=None, byte_range=None):
        raw = await asyncio.to_thread(self.fetch, key)
        if raw is None:
            return None
        if isinstance(byte_range, RangeByteRequest):
            raw = raw[byte_range.start:byte_range.end]
        elif isinstance(byte_range, OffsetByteRequest):
            raw = raw[byte_range.offset:]
        elif isinstance(byte_range, SuffixByteRequest):
            raw = raw[-byte_range.suffix:]
        return (prototype or default_buffer_prototype()).buffer.from_bytes(raw)

    async def get_partial_values(self, prototype, key_ranges):
        return [await self.get(k, prototype, r) for k, r in key_ranges]

    async def exists(self, key):
        return await self.get(key) is not None

    async def set(self, key, value):
        raise PermissionError("read-only")

    async def delete(self, key):
        raise PermissionError("read-only")

    async def list_dir(self, prefix):
        """The group and its levels, so that `list(volume)` works. There is no list of the single chunks here (see `maskmend refs`)."""
        if prefix.strip("/"):
            raise NotImplementedError("the reader cannot list chunks; write a reference file with `maskmend refs`")
        for name in (".zgroup", ".zattrs", *map(str, range(len(self.b.levels)))):
            yield name

    async def list_prefix(self, prefix):
        raise NotImplementedError("the reader cannot list chunks; write a reference file with `maskmend refs`")
        yield

    def list(self):
        return self.list_prefix("")


def open_repaired(patch, overlay=None, **kw):
    return zarr.open_group(RepairedStore(patch, overlay, **kw), mode="r", zarr_format=2)


def open_refs(path):
    """Open the reference file of `maskmend refs`: overlay files on disk or on a server, the rest from the published volume."""
    from fsspec.implementations.asyn_wrapper import AsyncFileSystemWrapper
    from fsspec.implementations.local import LocalFileSystem
    from fsspec.implementations.reference import ReferenceFileSystem
    fs = {"file": AsyncFileSystemWrapper(LocalFileSystem(), asynchronous=True)}
    if '"https://' in open(path).read():
        from fsspec.implementations.http import HTTPFileSystem
        fs["https"] = HTTPFileSystem(asynchronous=True, client_kwargs={"trust_env": True})
    return zarr.open_group(zarr.storage.FsspecStore(ReferenceFileSystem(str(path), fs=fs, asynchronous=True), read_only=True, path=""), mode="r")
