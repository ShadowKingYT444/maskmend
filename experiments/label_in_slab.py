"""Public ink-label area (cm2) of each segment inside a z range of the 7.91 um volume. Used by the window rule in DETAILS.md.
Usage: label_in_slab.py <tifxyz folder with idx.json> <z0> <z1>"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import tifffile
import zarr

folder, z0, z1 = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
for key, e in json.load(open(folder / "idx.json")).items():
    if "ink" not in e:
        continue
    x, y, z = [tifffile.imread(folder / f"{key}_m7_{c}.tif").astype("f8") for c in "xyz"]
    p = np.stack([x, y, z], -1)
    a = np.linalg.norm(np.cross(np.gradient(p, axis=1), np.gradient(p, axis=0)), axis=-1) * (7.91e-4) ** 2
    q = zarr.open_group(f"https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/{e['ink']}inklabels.zarr", mode="r")["3"][:].squeeze()
    ink = cv2.resize((q > 127 if q.max() > 1 else q > 0).astype("f4"), z.shape[::-1], interpolation=cv2.INTER_AREA)
    np.save(folder / f"{key}_m7_ink.npy", ink)
    s = (z >= z0) & (z < z1)
    print(key, e["id"][15:19], "label in slab cm2", round(float((a * ink)[s].sum()), 4), "surface in slab cm2", round(float(a[s].sum()), 2), flush=True)
