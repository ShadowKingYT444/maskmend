"""What the official catalog (metadata.json in the bucket) says about the three masked volumes: value window, process names, licences. Compared with
the window that maskmend finds from the voxels alone.
Usage: catalog_check.py <out.json>"""
import gzip
import json
import re
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
from maskmend.io import get_bytes
from maskmend.plan import probe

b = get_bytes("https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/metadata.json")
cat = json.loads(gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b)["samples"]
out = {}
for f in sorted((R / "pairs").glob("*.json")):
    p = json.loads(f.read_text())
    sample, vid = p["masked"].split("/samples/")[1].split("/")[0], p["masked"].split("/")[-1][:14]
    m = (cat[sample]["volumes"][vid].get("creation") or {}).get("metadata") or {}
    ours = probe(p["masked"], p["original"])
    out[f.stem] = dict(found_from_voxels=ours["window"], catalog={k: v for k, v in m.items() if any(w in k for w in ("window", "mask", "process", "workflow"))}, all_keys=sorted(m))
    used = {sample: [vid]}                          # licence of every volume that the pair file uses
    for q in re.findall(r"/(PHerc\d+)/(?:volumes|transforms)/(\d{14})", f.read_text()):
        used.setdefault(q[0], []).append(q[1])
    out[f.stem]["licences"] = {v: cat[s]["volumes"][v]["properties"]["license"]["name"] for s, vs in used.items() for v in sorted(set(vs))}
    print(f.stem, json.dumps(out[f.stem], indent=1), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
