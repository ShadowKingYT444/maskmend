"""For volumes whose full overlay is too large for a test machine: build a random sample of repaired chunks (level 1 with their
level-0 parts) in every gap, then check them with maskmend.verify, which computes the voxels a second time with its own code.
Usage: sample_check.py <pair name> <temporary folder> <out.json> [level-1 chunks per gap]"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from maskmend.repair import Builder, Patch, write_manifest
from maskmend.verify import verify

name, tmp, dest, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 4
patch = Path(__file__).resolve().parents[1] / "patches" / f"{name}.npz"
b = Builder(Patch.load(patch), tmp)
rng = np.random.default_rng(0)
todo, share = b.touched(1), {}
for (z0, z1), st in zip(b.p.gaps, b.p.stacks):
    inside = []
    for k in todo:
        a, c = b.zspan(1, k[0])
        if a < z1 and z0 < c:
            m = b.p.mask_box(max(a, z0), min(c, z1), *(q for i, s in zip(k[1:], b.p.info["shape"][1:]) for q in (i * 256, min(i * 256 + 256, s))))[1][::16, ::8, ::8]
            if m.any():
                inside.append(k)
    share[f"{z0}-{z1}"] = len(inside)
    for i in rng.choice(len(inside), min(n, len(inside)), replace=False):
        b.chunk(1, inside[i])
    print(name, z0, z1, "level-1 chunks with papyrus:", len(inside), "built", min(n, len(inside)), b.stats, flush=True)
write_manifest(tmp)
r = verify(patch, tmp, n=None, complete=False)          # only a sample was written, so most chunks are missing on purpose
r.update(level1_chunks_with_scroll_per_gap=share, original_missing=b.stats["original_missing"])
json.dump(r, open(dest, "w"), indent=1)
print(json.dumps(r, indent=1))
