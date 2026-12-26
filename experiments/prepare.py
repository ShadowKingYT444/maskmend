"""Download the inputs of the experiments from the public servers into a cache folder. Everything is streamed.

  prepare.py masks m7|m3|m2 <cache> [z0 z1]   published mask frames, bit-packed -> mask_<v>.npz  (z0 z1: only these chunk layers, for a test)
  prepare.py ct m7|m3 <cache> [z0 z1]         original scan, averaged on the mask grid, value window applied -> ct_<v>.zarr
  prepare.py segments <folder>                public surfaces of PHerc. 1667 in both 2023 scans -> <id>_<v>_<x|y|z>.tif and idx.json
  prepare.py stos <folder>                    public scribble points of PHerc. 1667 -> p1667.npy and p1667.json
  prepare.py scan <out.csv>                   mask area curve of every public masked volume, with the gap rule of the tool

m7 = PHerc. 1667 at 7.91 um, m3 = at 3.24 um, m2 = at 2.4 um (complete mask, source of the shape)."""
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
from maskmend.gaps import blank_runs, coarse_area
from maskmend.io import Array, get_bytes
from maskmend.plan import load_pair

S3 = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
STOS = "https://huggingface.co/buckets/scrollprize/datasets/resolve/stos/stos_ink_labels.parquet"
PAIR = {v: load_pair(R / f"pairs/PHerc1667-{n}um.json") for v, n in (("m7", "7.91"), ("m3", "3.24"))}
WINDOW = {"m7": (12240, 59440), "m3": (12460, 61260)}


def masks(v, cache, *zz):
    """One bit per mask cell. The level is chosen so that every mask cell has 2x2x2 voxels."""
    root, lev = {"m7": (PAIR["m7"]["masked"], 1), "m3": (PAIR["m3"]["masked"], 2), "m2": (PAIR["m7"]["source"]["masked"], 3)}[v]
    a = Array(root, lev)
    Z, Y, X = a.shape
    half = v != "m2"                                      # the 2023 masks have frames shifted by half a cell in z
    nf, ny, nx = (Z + 1) // 2 + 1, (Y + 1) // 2, (X + 1) // 2
    out = np.zeros((nf, ny, (nx + 7) // 8), "u1")
    z0, z1 = map(int, zz) if zz else (0, Z)
    for s in range(z0 // 128 * 128, z1, 128):
        q = a.read(s, min(Z, s + 128))
        for i in range(len(q)):
            b = (np.pad(q[i], ((0, 2 * ny - Y), (0, 2 * nx - X))) > 0).reshape(ny, 2, nx, 2).any((1, 3))
            out[(s + i + 1) // 2 if half else (s + i) // 2] |= np.packbits(b, axis=-1)
        print(v, s, "of", Z, flush=True)
    np.savez_compressed(Path(cache, f"mask_{v}.npz"), bits=out, shape=(nf, ny, nx))


def ct(v, cache, *zz):
    """Frame k is centred on z = f*k - 0.5, so it is the mean of two slices of the pyramid level with the cell size f."""
    import numcodecs
    import zarr
    a = Array(PAIR[v]["original"], {"m7": 2, "m3": 3}[v])
    Z, Y, X = a.shape
    out = zarr.open_group(Path(cache, f"ct_{v}.zarr"), mode="w", zarr_format=2).create_array(
        "0", shape=(Z + 1, Y, X), chunks=(16, 256, 256), dtype="u1", compressors=numcodecs.Blosc("zstd", 3, numcodecs.Blosc.BITSHUFFLE))
    z0, z1 = map(int, zz) if zz else (0, Z)
    lo, hi = WINDOW[v]
    win = lambda q: np.clip((q - lo) * (255 / (hi - lo)), 0, 255).astype("u1")    # q: mean of two slices, float
    prev = None
    for s in range(z0 // 128 * 128, z1, 128):
        q = a.read(s, min(Z, s + 128))
        f = np.empty(q.shape, "u1")
        for i in range(len(q)):
            p = q[i - 1] if i else (q[0] if prev is None else prev)
            f[i] = win((p.astype("f4") + q[i]) / 2)
        out[s:s + len(q)] = f
        prev = q[-1].copy()
        print(v, s, "of", Z, flush=True)
    if s + len(q) == Z:
        out[Z:Z + 1] = win(prev.astype("f4"))[None]


def catalog():
    b = get_bytes(S3 + "metadata.json")
    return json.loads(gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b)["samples"]


def segments(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    idx = {}
    for key, x in catalog()["PHerc1667"]["segments"].items():
        e = {"id": x["long_id"]}
        for t in x["data"]:
            p = t["origins"][0]["path"]
            if t["type"] == "tifxyz-transformed" and "-on-2023" in p:
                v = "m7" if "7.91um" in p else "m3"
                for c in "xyz":
                    f = folder / f"{key}_{v}_{c}.tif"
                    if not f.exists():
                        f.write_bytes(get_bytes(f"{S3}{p}{c}.tif"))
                e[v] = json.loads(get_bytes(f"{S3}{p}meta.json")).get("scale")
            if t["type"] == "ink-labels":
                e["ink"] = p
        idx[key] = e
        print(key, e, flush=True)
    json.dump(idx, open(folder / "idx.json", "w"))


def stos(folder):
    """The label file has very long rows, so it is read in small batches and written to disk at once."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import requests
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    src = folder / "labels.parquet"
    if not src.exists():
        with requests.get(STOS, stream=True, timeout=300) as r, open(src, "wb") as f:
            r.raise_for_status()
            for b in r.iter_content(1 << 20):
                f.write(b)
    pa.set_cpu_count(1)
    meta, raw = [], folder / "p1667.bin"
    with open(raw, "wb") as out:
        for b in pq.ParquetFile(src, buffer_size=1 << 20, pre_buffer=False).iter_batches(batch_size=16, use_threads=False):
            cols = [b.column(c).to_pylist() for c in ("scroll", "scribble_id", "label", "grown")]
            for i, (sc, sid, label, grown) in enumerate(zip(*cols)):
                if sc == "PHerc1667":
                    a = b.column("points_zyx")[i].values.flatten().to_numpy(zero_copy_only=False).reshape(-1, 3).astype("f4")
                    out.write(a.tobytes())
                    meta.append((sid, label, grown, len(a)))
    n = sum(m[3] for m in meta)
    a, p = np.memmap(raw, "f4", "r", shape=(n, 3)), np.lib.format.open_memmap(folder / "p1667.npy", "w+", "f4", (n, 3))
    for s in range(0, n, 1 << 22):
        p[s:s + (1 << 22)] = a[s:s + (1 << 22)]
    p.flush()
    raw.unlink()
    json.dump(meta, open(folder / "p1667.json", "w"))
    print(len(meta), "items,", n, "points")


def scan(dest):
    """A blank run is a candidate when the mask area falls suddenly. The three confirmed volumes were then compared with their originals by hand."""
    roots = []
    for x in catalog().values():
        for vol in x["volumes"].values():
            for e in vol["data"]:
                if e["type"] == "ome-zarr":
                    for o in e["origins"]:
                        roots.append(o["access_roots"][0]["url"].replace("s3://vesuvius-challenge-open-data", S3.rstrip("/")) + "/" + o["path"].rstrip("/"))
    rows = []
    for u in [r for r in roots if "masked" in r]:
        try:
            lev, area = coarse_area(u, max_mb=40)
        except Exception as e:
            print("not read:", u, repr(e)[:120], flush=True)
            continue
        s = 2 ** lev
        g = [dict(z=[a * s, b * s], kind=k, jump=round(float(j), 2)) for a, b, k, j in blank_runs(area)]
        big = any(q["jump"] >= 0.3 or (q["z"][1] - q["z"][0] > 300 and q["jump"] >= 0.15) for q in g)
        rows.append([u.split("/")[-3], u.split("/")[-1], lev, json.dumps(g), "sudden change of the mask area" if big else "small runs only" if g else "no gap"])
        print(*rows[-1], flush=True)
    csv.writer(open(dest, "w")).writerows([["scroll", "volume", "pyramid_level_read", "candidates", "rule"], *rows])


globals()[sys.argv[1]](*sys.argv[2:])
