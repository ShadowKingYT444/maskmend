# maskmend

Repair blank bands in masked CT scans of the Herculaneum scrolls.

[Quick start](#quick-start) · [Affected scans](#affected-scans) · [Accuracy](#how-close-is-the-repair) · [Other repairs](#other-repairs-of-the-same-fault) · [Data licence](#licence-and-data)

On slice 4400 of PHerc. 1667, the [Python example below](#read-the-repair-in-python) reads a patch a thousand pixels across. The published volume returns a million zeros without a single error. In the original scan, you can still see the papyrus.

The problem is the mask, the outline that tells the software which parts of the scan to keep. `maskmend` borrows that outline from a finer scan of the same scroll and fits it to the intact slices around the gap. The **CT values come from the original scan**. You can read the result as one Zarr volume.

In the 7.91 µm volume, **20.7 % of the papyrus of the scroll is blank**. Most of the loss is at the ends. The smaller gap in the middle cuts through one in ten labelled ink points.

## Quick start

Try the middle gap first. You'll need **Python 3.12+** and about **2.7 GB** of downloads. Read and accept the [data licence](#licence-and-data) before running the example.

```bash
git clone https://github.com/ShadowKingYT444/maskmend
cd maskmend
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy opencv-python-headless "zarr>=3" requests numcodecs tifffile imagecodecs
```

Rebuild the mask for slices 4222 through 4605, then draw the same patch of surface w018 three ways.

```bash
python -m maskmend mask pairs/PHerc1667-7.91um.json \
  -o patches/PHerc1667-7.91um.npz --z 4222 4606
python -m maskmend picture patches/PHerc1667-7.91um.npz -o out/slab.png
```

Open **`out/slab.png`**. Look between the orange lines. The left panel has a black band. In the middle panel you should see the same texture as in the original on the right.

| Published mask | Repaired mask | Unmasked original |
|---:|---:|---:|
| 100% zero values | 1.84% zero values | 1.84% zero values |

These percentages cover 418,657 points in the gap, sampled at the nearest voxel. The repaired and original panels matched pixel for pixel in this window.

<details>
<summary>Download size, timings and memory</summary>

| Command | Download | Laptop | Cloud CPU | Cloud peak memory |
|---|---:|---:|---:|---:|
| `mask` | 1.94 GB | 195.62 s | 4–6 min | 0.8 GB |
| `picture` | 0.73 GB | 32.36 s | 15 s | 0.5 GB |

Codex ran the [laptop check](results/laptop_quick_start.json) on 27 December 2026 using four logical CPUs on a Linux laptop with an Intel Core i7-12650H. The cloud timings used two cores on a shared four-core machine. Download times depend on your connection.

</details>

### Read the repair in Python

The patch stores the mask. The reader builds repaired chunks as you request them, so you can inspect slice 4400 without writing the whole volume to disk.

```python
from maskmend.reader import open_repaired

volume = open_repaired("patches/PHerc1667-7.91um.npz")
patch = volume["0"][4400, 1000:2000, 1000:2000]
print((patch > 0).mean())  # About 0.989, up from zero in the published volume
```

To repair every gap, omit `--z`. The [overlay guide](DETAILS.md#use-the-overlay) covers writing chunks to disk, verifying them and opening the result in other tools. Use an overlay if you need exact values at pyramid levels 2 and above.

## Affected scans

Slice numbers below include both endpoints at full resolution. The percentages estimate how much of each scroll falls inside the gaps.

| Scroll | Resolution | Missing slices | Estimated papyrus | Share |
|---|---:|---|---:|---:|
| PHerc. 1667 | 7.91 µm | 0–1917 (start) | 1.342 cm³ | 15.0 % |
| | | 4222–4605 (middle) | 0.336 cm³ | 3.8 % |
| | | 10366–11172 (end) | 0.180 cm³ | 2.0 % |
| | | **All three gaps** | **1.859 cm³** | **20.7 %** |
| PHerc. 332 | 7.91 µm | 0–381 and 9342–9776 (both tips) | 0.091 cm³ | **0.8 %** |
| PHerc. 1667 | 3.24 µm | [Six thin gaps](DETAILS.md#the-thin-slabs) | 0.354 cm³ | **5.2 %** |

We counted material above a [brightness threshold](DETAILS.md#papyrus-volume) in the original scan, inside the outline from the 2.4 µm scan. Totals use unrounded measurements. The gaps in PHerc. 1667 line up with [masking batch boundaries](DETAILS.md#is-it-a-defect-or-cut-on-purpose). Only the team that ran the masking job can confirm the cause.

## How close is the repair?

We hid 46 intact sections, rebuilt their masks and compared them with the published masks. For a 3 mm gap in PHerc. 1667, the repair cut away **0.25%** of the papyrus on average. Interpolating between the two intact edges cut away **0.76%**.

![Four repair methods on 12 hidden sections of PHerc. 1667. Maskmend lost the least papyrus and had the smallest 95th-percentile border error.](figures/holdout_7um.png)

Each dot represents one hidden section. Shorter bars are better. The published masks are the reference here, so the test measures how well we can reproduce them.

<details>
<summary>All 46 test sections, including the cases where simpler methods work well</summary>

A closed gap has intact slices on both sides. At an open end only one side is available. We chose settings on separate sections for PHerc. 1667. PHerc. 332 had no separate tuning set.

| Scroll and gap | Count | Method | Papyrus lost | Extra | Mean error | p95 error | IoU |
|---|---:|---|---:|---:|---:|---:|---:|
| 1667 · 7.91 µm · closed | 12 | maskmend | 0.25 % | 0.35 % | 93 µm | 298 µm | 0.978 |
| | 12 | Interpolation | 0.76 % | 0.22 % | 140 µm | 434 µm | 0.969 |
| 1667 · 7.91 µm · end | 4 | maskmend | 0.33 % | 0.19 % | 153 µm | 495 µm | 0.966 |
| 332 · 7.91 µm · end | 6 | maskmend | 0.13 % | 0.54 % | 131 µm | 525 µm | 0.969 |
| 1667 · 3.24 µm · closed | 24 | maskmend | 0.75 % | 0.34 % | 121 µm | 365 µm | 0.974 |
| | 24 | Interpolation | 0.91 % | 0.32 % | 136 µm | 416 µm | 0.971 |

**Extra** measures bright material retained outside the published mask. **p95** is the 95th percentile of the distance between borders on each slice, averaged over slices. **IoU** measures overlap between masks, with 1 meaning a perfect match.

- For thin gaps at 3.24 µm, interpolation came close. At open ends of PHerc. 1667, using the other scan's outline alone gave a p95 error of 531 µm, close to 495 µm after adjustment.
- For **PHerc. 332**, the 3.24 µm scan alone has a border error of 358 µm (p95, IoU 0.975). Combining two scans gave 525 µm, mostly because the mask included empty space inside the roll on slice 416. We kept the combined mask because it lost less papyrus and the single scan followed the wrong object at the actual tip. That choice still needs a separate test.

[Compare all methods and gap widths](DETAILS.md#hold-out-all-methods)

</details>

## What changes for ink detection?

PHerc. 1667 has public ink labels at a resolution close to that of many unread scrolls. That's what makes the 7.91 µm scan useful for training. For reading PHerc. 1667 itself, use the finer 2.4 µm scan.

In the [stos dataset](https://huggingface.co/buckets/scrollprize/datasets/tree/stos), 43,825 of 432,544 public ink-stroke points (10.1 %) fell on zeros. Every affected point was in the middle gap (118 of 1,349 strokes). The [share of points on zeros](results/stos_7um_summary.csv) fell to 0.0 % after the repair.

We ran [the same ink model](DETAILS.md#the-ink-map) on a 9.5 × 9.5 mm window of surface w018. Inside the gap, average precision is 0.234 for the published volume, 0.685 for the repaired volume and 0.683 for the unmasked original. Chance is 0.28. The training data included this scroll, and models helped produce the label. These scores tell us how the three inputs compare on this window.

<details>
<summary>Why some traced surfaces still look blank</summary>

We started with 284 cm² (of 1,345 cm²) hidden by the gaps across 19 public surfaces. The repair revealed 209 cm² (73 %). Some traces extend beyond the edge of the scroll.

An AI assistant classified [96 random points](results/still_blank_7um.csv) that stayed blank. Of those, 75 lie in air, 20 on the smooth wrapping film or another solid block, and 1 on papyrus.

The repository owner checked the first 24 points by eye and agreed with all 24 labels. A [second AI review](results/still_blank_review_24.csv) also agreed, although the reviewer had seen nine labels beforehand. The remaining 72 points have had no human review.

</details>

## Limits

- **Check the far end of PHerc. 1667 by eye.** At 7.91 µm, overlap with a separate mask drops from 0.96 at slice 10368 to 0.64–0.83 from slice 10624 onward. This region holds about 0.5% of the papyrus.
- We [verified every written chunk](results/overlay_check_PHerc1667-7.91um.json) in the middle gap and sampled the other gaps. In a separate [reconstruction check](DETAILS.md#voxel-check) on intact sections, 34 of 37.7 million voxels differ because very dark cells rounded to zero. Outside the gaps the tool copies the published values directly.
- Only the tips of PHerc. 332 are blank. No public surface crosses them. A [survey of 77 volumes](results/public_volume_scan.csv) found 16 other abrupt changes in mask area, but without the originals we can't tell whether papyrus is missing.

## Other repairs of the same fault

[nerln reported the blank bands](https://github.com/ScrollPrize/villa/issues/3146) on 25 December 2026 and suggested masking the original scans again. Several groups worked on the problem independently.

If you're working inside the five inner bands of PHerc. 1667 and would prefer to leave uncertain edges blank, start with [pherc1667-bands](https://github.com/ckchmod/pherc1667-bands) for a Zarr overlay or [pherc1667-rescue](https://github.com/sqa2022/pherc1667-rescue) for crops and profiles. [pherc1667-profiles](https://github.com/NicholasWierenga/vesuvius-pherc1667-profiles) builds on the overlay to sample six public traces.

Use `maskmend` when you need the scroll ends, PHerc. 332 or a complete volume. It estimates the border on every missing slice, so some material outside the scroll can slip through. This comparison is based on the projects' READMEs as of 28 December 2026. We haven't run their code.

## Licence and data

The [MIT licence](LICENSE) covers the code, text and numerical tables. See [NOTICE.md](NOTICE.md) for attribution. The repository contains no scan data. **Do not share or host generated patches, overlays or pictures without written approval from the Vesuvius Challenge.**

The 7.91 µm and 3.24 µm scans use the [EduceLab Data License](https://dl.ash2txt.org/LICENSE.txt). The 2.4 µm scans use [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The Vesuvius Challenge provided the masks, registrations, surfaces, labels and [ink_9um model](https://huggingface.co/scrollprize/ink_9um).

Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., & Seales, W. B. (2023). *EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT.* [arXiv:2304.02084](https://doi.org/10.48550/arXiv.2304.02084)

[Method and checks](DETAILS.md) · [Experiment script](experiments/make_all.sh) · [Raw results](results/)

This project was developed with AI assistance.
