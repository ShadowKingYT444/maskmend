"""How stable is the published mask itself? IoU of neighbour frames, inside a tracker batch and across a batch border.
Usage: mask_noise.py <mask .npz with bits and shape> <batch length in frames> <out.json>"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from maskmend.masks import Packed

z = np.load(sys.argv[1])
p, batch = Packed(z["bits"], z["shape"]), int(sys.argv[2])
inside, border, last = [], [], None
for k in range(int(z["shape"][0])):
    m = p.frames(k, k + 1)[0]
    if last is not None and min(m.sum(), last.sum()) > 0.1 * m.size:
        (border if k % batch == 0 else inside).append(float((m & last).sum() / (m | last).sum()))
    last = m
r = {n: dict(pairs=len(v), median=float(np.median(v)), p10=float(np.quantile(v, 0.1)), min=float(min(v))) for n, v in (("inside_batch", inside), ("batch_border", border))}
json.dump(r, open(sys.argv[3], "w"), indent=1)
print(r)
