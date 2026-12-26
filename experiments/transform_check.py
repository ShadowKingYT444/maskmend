"""Do we read the published registration files correctly? RMS distance between the mapped and the published landmarks, for every file in pairs/.
"without_affine" is the first version of this package, which left out the affine part of the spline by mistake.
Usage: transform_check.py <out.json>"""
import json
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
from maskmend.io import get_bytes
from maskmend.masks import Transform

urls = sorted({u for f in (R / "pairs").glob("*.json") for u in __import__("re").findall(r'"(https:[^"]*transform\.json)"', f.read_text())})
rows = []
for u in urls:
    d = json.loads(get_bytes(u))
    t = Transform(d)
    r = dict(file=u.split("/transforms/")[1].split("/")[0], landmarks=len(t.landmarks[0]), rms_voxel=t.landmark_rms(), recorded=d.get("fit", {}).get("in_sample_rms"))
    if t.d:
        r["recorded_deformation"] = {k: v for k, v in d["deformation"].items() if "rms" in k or "trip" in k}
        full, a = t.fwd(t.landmarks[0]), t.d[4]
        t.d = (*t.d[:4], a * 0)
        r["rms_voxel_without_affine"] = t.landmark_rms()
        r["shift_from_affine_voxel"] = float(np.linalg.norm(full - t.fwd(t.landmarks[0]), axis=1).mean())
        t.d = (*t.d[:4], a)
    p = t.landmarks[0]
    r["inverse_error_voxel"] = float(np.linalg.norm(t.inv(t.fwd(p)) - p, axis=1).max())
    rows.append(r)
    print(r, flush=True)
json.dump(rows, open(sys.argv[1], "w"), indent=1)
