"""The numbers in the README must be the numbers in the result files. Reads files only."""
import json
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")

R = Path(__file__).resolve().parents[1]
README = R / "README.md"
pytestmark = pytest.mark.skipif(not README.exists(), reason="no README")
text = README.read_text() if README.exists() else ""
details = (R / "DETAILS.md").read_text() if README.exists() else ""
csv = lambda n: pd.read_csv(R / "results" / n)


def has(s, where=None):
    assert s in (text if where is None else where), f"not in the text: {s}"


def test_no_open_places():
    for f in ("README.md", "DETAILS.md"):
        t = (R / f).read_text()
        assert "PENDING" not in t and "{{" not in t


def test_labels_on_zeros():
    d = csv("stos_7um_summary.csv")                # zero_before and zero_after are numbers of points here
    q = d[(d.label == "ink") & ~d.grown].iloc[0]
    has(f"{q.zero_before:,.0f} of {q.points:,} public ink-stroke points ({100 * q.zero_before / q.points:.1f} %)")
    has(f"{100 * q.zero_after / q.points:.1f} % after the repair")
    has(f"({q.strokes_on_zeros_before} of {q.strokes:,} strokes)")


def test_papyrus_share():
    for name in ("PHerc1667-7.91um", "PHerc0332-7.91um", "PHerc1667-3.24um"):
        d = csv(f"end_evidence_{name}.csv")
        s = 100 * d[d["where"] != "shown"].papyrus_cm3.sum() / d.papyrus_cm3.sum()
        has(f"**{s:.1f} %**")
        if name == "PHerc1667-7.91um":
            has(f"**{s:.1f} % of the papyrus of the scroll is blank**")


@pytest.mark.parametrize("file,column,method,split", [
    ("holdout_7um_two_sided.csv", "method", "transfer + edge residual", True), ("holdout_7um_two_sided.csv", "method", "signed distance interpolation", True),
    ("holdout_7um_open_end.csv", "method", "residual decays over 96", True), ("holdout_332_open_end.csv", "source", "both joined", False),
    ("holdout_332_open_end.csv", "source", "3.24 um mask", False), ("holdout_3um_two_sided.csv", "method", "transfer + edge residual", True),
    ("holdout_3um_two_sided.csv", "method", "signed distance interpolation", True)])
def test_holdout(file, column, method, split):
    d = csv(file)
    d = d[(d[column] == method) & ((d.split == "test") if split else True)]
    m = d[["papyrus_lost_pct", "extra_bright_pct", "border_mean_um", "border_p95_um", "iou"]].mean()
    row = f"{m.iloc[0]:.2f} % | {m.iloc[1]:.2f} % | {m.iloc[2]:.0f} µm | {m.iloc[3]:.0f} µm | {m.iloc[4]:.3f}"
    has(row, details)
    if method == "3.24 um mask":                   # the simpler method with the better border: named in a sentence of the README
        has(f"the 3.24 µm scan alone has a border error of {m.iloc[3]:.0f} µm (p95, IoU {m.iloc[4]:.3f})")
    else:
        has(row)


def test_surfaces():
    d = csv("segments_7um.csv")
    d = d[~d.segment.str.contains("merged")]
    g = d[d["where"] != "outside gaps"]
    has(f"with {g.traced_cm2.sum():.0f} cm² (of {d.traced_cm2.sum():,.0f} cm²)")
    has(f"{g.shown_after_cm2.sum():.0f} cm² ({100 * g.shown_after_cm2.sum() / g.traced_cm2.sum():.0f} %")


def test_ink_and_voxels():
    k = json.load(open(R / "results/ink_through_slab.json"))["average_precision_in_slab"]
    has(f"is {k['published']:.3f} for the published volume")
    has(f"{k['repaired']:.3f} for the repaired volume and {k['original']:.3f} for the unmasked original")
    b = json.load(open(R / "results/bit_exact_PHerc1667-7.91um.json"))["result"]["level 0"]
    has(f"{b['different']} of {b['voxels'] / 1e6:.1f} million voxels differ")
    v = json.load(open(R / "results/stos_voxels.json"))["in the slabs"]
    has(f"{v['points']:,} random ink points in the slabs: {v['published_zero']:,} are 0 in the published volume", details)


def test_still_blank():
    c = csv("still_blank_7um.csv").label.value_counts()
    has(f"{c['air']} lie in air, {c['film']} on the smooth wrapping film or another solid block, and {c.get('papyrus', 0)} on papyrus")


def test_every_written_chunk_was_checked():
    v = json.load(open(R / "results/overlay_check_PHerc1667-7.91um.json"))
    assert v["ok"] and v["missing_chunks"] == 0 and v["level0_chunks"] == v["level0_files"] > 0
    has(f"{v['level0_chunks']:,} of {v['level0_files']:,} level-0 chunks and {v['pyramid_chunks']:,} coarser chunks compared, 0 wrong voxels", details)
    assert v["gap_wrong_values"] == v["gap_nonzero_outside_mask"] == v["kept_changed"] == v["pyramid_wrong_voxels"] == 0


def test_licences():
    for volumes in json.load(open(R / "results/catalog_check.json")).values():
        for name, licence in volumes["licences"].items():
            assert licence == ("CC BY-NC 4.0" if name.startswith("2025") else "EduceLab Data License"), name
