"""Command line: python -m maskmend <command> --help"""
from __future__ import annotations

import argparse
import json
import sys
import time

from .io import traffic


def cmd_scan(a):
    from .gaps import blank_runs, coarse_area
    for root in a.masked:
        lev, area = coarse_area(root, a.level, a.max_mb)
        s = 2 ** lev
        r = [dict(z=[x * s, y * s], kind=k, jump=round(float(j), 3)) for x, y, k, j in blank_runs(area)]
        print(json.dumps(dict(volume=root, level=lev, gaps=r)))


def cmd_detect(a):
    from .gaps import detect
    from .io import Array
    from .plan import load_pair, probe
    from .relation import Grid
    p = load_pair(a.pair)
    i = probe(p["masked"], p["original"])
    r = detect(p["masked"], Grid(i["mask_grid"], Array(p["masked"], 0).shape))
    print(json.dumps(dict(**i, **r), indent=1))


def cmd_mask(a):
    from pathlib import Path

    from .plan import load_pair, make_patch
    p = make_patch(load_pair(a.pair), log=lambda s: print(s, flush=True), z=a.z)
    if not p.gaps:
        sys.exit("no blank slab was found in this range, so no patch was written")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    p.save(a.out)
    print("wrote", a.out)


def cmd_repair(a):
    from .repair import Builder, Patch, write_manifest
    p = Patch.load(a.patch).only(a.z)
    b = Builder(p, a.out, workers=a.workers, keep_level0=not a.no_level0)
    t = time.time()

    def prog(i, n, s):
        print(f"{i}/{n} level-1 chunks, {s}, {time.time() - t:.0f} s", flush=True)
    b.run(prog)
    print("manifest lines:", write_manifest(a.out))


def cmd_picture(a):
    from pathlib import Path

    from .picture import picture
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    print(json.dumps(picture(a.patch, a.out, a.surface, a.row, a.col, a.size), indent=1))
    print("wrote", a.out)


def cmd_refs(a):
    from .repair import Patch, write_references
    print("wrote %s, %d keys" % write_references(a.out, Patch.load(a.patch), a.dest, a.overlay_url))


def cmd_verify(a):
    """Check of the files on disk: is every expected chunk there, and are its voxels right?"""
    from .verify import verify
    r = verify(a.patch, a.out, None if a.all else a.n, a.seed, a.z, not a.no_level0)
    print(json.dumps(r, indent=1))
    if r["missing_chunks"] and not a.z:
        print("Chunks are missing. If you repaired only some slabs, give the same --z here.", file=sys.stderr)
    return 0 if r["ok"] else 1


def main(argv=None):
    q = argparse.ArgumentParser(prog="maskmend", description="Find and repair blank slabs in masked scroll volumes.")
    s = q.add_subparsers(required=True)
    c = s.add_parser("scan", help="quick look for blank slabs in any masked volume (small pyramid level only)")
    c.add_argument("masked", nargs="+")
    c.add_argument("--level", type=int)
    c.add_argument("--max-mb", type=float, default=600, help="read the finest level below this size")
    c.set_defaults(f=cmd_scan)
    c = s.add_parser("detect", help="exact gaps, value window and mask grid of a masked / original pair")
    c.add_argument("pair")
    c.set_defaults(f=cmd_detect)
    c = s.add_parser("mask", help="rebuild the mask in the gaps and save a small patch file")
    c.add_argument("pair")
    c.add_argument("-o", "--out", required=True)
    c.add_argument("--z", type=int, nargs=2, metavar=("Z0", "Z1"), help="only gaps that touch these level-0 slices")
    c.set_defaults(f=cmd_mask)
    c = s.add_parser("repair", help="write the repaired chunks of all levels as an overlay zarr (streams, resumes)")
    c.add_argument("patch")
    c.add_argument("-o", "--out", required=True)
    c.add_argument("--z", type=int, nargs=2, metavar=("Z0", "Z1"), help="only gaps that touch these level-0 slices")
    c.add_argument("--workers", type=int, default=12)
    c.add_argument("--no-level0", action="store_true", help="write only the levels 1 and coarser (level 0 gets checksums only)")
    c.set_defaults(f=cmd_repair)
    from .picture import COL, ROW, SIZE, SURFACE
    c = s.add_parser("picture", help="one surface window through a blank slab: published, repaired and original side by side")
    c.add_argument("patch")
    c.add_argument("-o", "--out", default="out/slab.png")
    c.add_argument("--surface", default=SURFACE, help="tifxyz folder (default: public surface w018 of PHerc. 1667 for the 7.91 um volume)")
    c.add_argument("--row", type=int, default=ROW, help="first row of the window in voxels")
    c.add_argument("--col", type=int, default=COL)
    c.add_argument("--size", type=int, default=SIZE)
    c.set_defaults(f=cmd_picture)
    c = s.add_parser("refs", help="write an fsspec reference file: overlay + published volume as one zarr")
    c.add_argument("patch")
    c.add_argument("out", help="overlay folder")
    c.add_argument("--dest")
    c.add_argument("--overlay-url", help="URL of the overlay on your own private server (do not host it in public, see LICENSE)")
    c.set_defaults(f=cmd_refs)
    c = s.add_parser("verify", help="check an overlay: every expected chunk is there, and the voxels agree with both public volumes")
    c.add_argument("patch")
    c.add_argument("out")
    c.add_argument("--z", type=int, nargs=2, metavar=("Z0", "Z1"), help="the same range as in repair")
    c.add_argument("-n", type=int, default=40, help="number of random level-0 chunks whose voxels are compared (default 40)")
    c.add_argument("--all", action="store_true", help="compare the voxels of all chunks")
    c.add_argument("--no-level0", action="store_true", help="the overlay was written with repair --no-level0")
    c.add_argument("--seed", type=int, default=0)
    c.set_defaults(f=cmd_verify)
    a = q.parse_args(argv)
    t = time.time()
    rc = a.f(a)
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    except ImportError:                                # Windows
        peak = float("nan")
    if a.f in (cmd_mask, cmd_repair, cmd_picture, cmd_refs) and not rc:
        print("These files come from EduceLab-Scrolls data. Do not share them (see LICENSE).", file=sys.stderr)
    print(f"{time.time() - t:.0f} s, {traffic['bytes'] / 1e9:.2f} GB downloaded, {peak / 1e9:.1f} GB peak memory", file=sys.stderr)
    sys.exit(rc or 0)


if __name__ == "__main__":
    main()
