# maskmend: get back the blank slabs of masked scroll volumes

In three public masked volumes, whole slabs of the scroll are blank: the original scan shows papyrus there, the masked volume almost only zeros. A program that reads them gets no error. In the 7.91 µm volume of PHerc. 1667:

- **20.7 % of the papyrus of the scroll is blank**: 15.0 % at the start, 3.8 % in the middle, 2.0 % at the end.
- **One in ten public ink-stroke points lies on zeros** (10.1 %). They are all in the middle slab, so this is a part of the same loss, not a second one.

`maskmend` finds these slabs, rebuilds the mask in them from another public scan, and gives you one complete volume.

| PHerc. 1667, 7.91 µm | Published volume | Repaired | Unmasked original |
|---|---|---|---|
| Public ink-stroke points on zeros | 10.1 % | 0.0 % | 0.0 % |
| Zero voxels on surface w018, inside the middle slab | 99.7 % | 0.4 % | 0.4 % |
| Average precision of one public ink model there (chance is 0.28) | 0.234 | 0.685 | 0.683 |

**nerln** reported the blank bands of PHerc. 1667 first (villa issue #3146, 25 December 2026), and wrote that masking the originals again may be enough. This is that repair, finished and measured. It adds the blank scroll ends, slices where the mask follows a wrong object, and PHerc. 332. [Other people](#other-repairs-of-the-same-fault) published repairs of the inner bands in the same days.

## Quick start

You need Python 3.12 or newer. This package holds no scan data and no pictures of the scrolls: the program makes them on your computer from the public servers. First read the [licence of the data](#licence-and-data).

```bash
git clone https://github.com/ShadowKingYT444/maskmend && cd maskmend
pip install numpy scipy opencv-python-headless "zarr>=3" requests numcodecs tifffile imagecodecs
python -m maskmend mask pairs/PHerc1667-7.91um.json -o patches/PHerc1667-7.91um.npz --z 4222 4606
python -m maskmend picture patches/PHerc1667-7.91um.npz -o out/slab.png
```

| Step | Time | Download | Memory |
|---|---|---|---|
| `mask`: the mask of the middle slab | 4 to 6 min | 1.9 GB | 0.8 GB |
| `picture`: 9.5 x 9.5 mm of surface w018, published (a black band), repaired and original side by side | 15 s | 0.7 GB | 0.5 GB |

Measured in a new folder with a new environment, on 2 cores of a 4-core cloud machine with other jobs beside it (load 3 to 7). `picture` also prints the zeros in the slab: 100 % published, 1.8 % repaired, 1.8 % original. It reads single voxels; the table above uses values between voxels, so it shows 0.4 %.

**Laptop check, 27 December 2026.** On a Linux laptop with an Intel Core i7-12650H limited to four logical CPUs, Codex ran `mask` in 195.62 s and `picture` in 32.36 s. The black band disappeared. The repaired and original panels matched pixel for pixel in this window. Of 418,657 sampled positions in the gap, 100% were zero in the published scan and 1.84% were zero in both the repair and the original. [Commands and measurements](results/laptop_quick_start.json)

Read the repaired volume in Python. Chunks in the slabs are computed when you read them:

```python
from maskmend.reader import open_repaired
vol = open_repaired("patches/PHerc1667-7.91um.npz")   # a normal zarr group, all levels
sl = vol["0"][4400, 1000:2000, 1000:2000]             # only zeros in the published volume
print((sl > 0).mean())                                # 0.989
```

[DETAILS.md](DETAILS.md#use-the-overlay) shows how to write and check the repaired chunks on disk, repair all slabs, and use another volume.

## What is blank

| Volume | Slices without the scroll (level-0 z) | Where | Papyrus in the slab | Share of the scroll | Border error, p95 |
|---|---|---|---|---|---|
| PHerc. 1667, 7.91 µm | 0 to 1917 | start of the scroll | 1.342 cm³ | 15.0 % | 495 µm |
|  | 4222 to 4605 | middle | 0.336 cm³ | 3.8 % | 298 µm |
|  | 10366 to 11172 | end of the scroll | 0.180 cm³ | 2.0 % | 495 µm (see Limits) |
| | **together** | | **1.859 cm³** | **20.7 %** | |
| PHerc. 332, 7.91 µm | 0 to 381, 9342 to 9776 | both tips of the scroll | 0.091 cm³ | **0.8 %** | 525 µm |
| PHerc. 1667, 3.24 µm | [6 thin slabs](DETAILS.md#the-thin-slabs) | two near the start, four in the middle | 0.354 cm³ | **5.2 %** | 365 µm |

Papyrus: volume above a [gray threshold](DETAILS.md#papyrus-volume) of the *original* scan, inside the scroll outline of the 2.4 µm scan. Border error: see the next section.

The cuts in PHerc. 1667 lie on exact multiples of the batch length of the mask. So we think that the mask program lost the scroll in whole batches. This is support, not proof; only the team can confirm it ([evidence](DETAILS.md#is-it-a-defect-or-cut-on-purpose)).

## How good is the rebuilt mask?

We blanked intact slabs, rebuilt them, and compared the result with the published mask. Settings were chosen on other slabs, except for PHerc. 332.

| Volume | Kind of slab | Test slabs | Method | Papyrus lost | Extra | Border error, mean | Border error, p95 | IoU |
|---|---|---|---|---|---|---|---|---|
| PHerc. 1667, 7.91 µm | closed, 3.0 mm | 12 | **this tool** | 0.25 % | 0.35 % | 93 µm | 298 µm | 0.978 |
| PHerc. 1667, 7.91 µm | closed, 3.0 mm | 12 | interpolation between the good slices | 0.76 % | 0.22 % | 140 µm | 434 µm | 0.969 |
| PHerc. 1667, 7.91 µm | open end, 9 to 15 mm | 4 | **this tool** | 0.33 % | 0.19 % | 153 µm | 495 µm | 0.966 |
| PHerc. 332, 7.91 µm | open end, 3.0 mm | 6 | **this tool** (two other scans) | 0.13 % | 0.54 % | 131 µm | 525 µm | 0.969 |
| PHerc. 1667, 3.24 µm | closed, 0.4 to 1.7 mm | 24 | **this tool** | 0.75 % | 0.34 % | 121 µm | 365 µm | 0.974 |
| PHerc. 1667, 3.24 µm | closed, 0.4 to 1.7 mm | 24 | interpolation between the good slices | 0.91 % | 0.32 % | 136 µm | 416 µm | 0.971 |

Papyrus lost: papyrus that the repair cuts away. Extra: bright material outside the published mask that it keeps. p95: 95 % of the border of a slice lies closer than this (mean over the slices).

- In the thin slabs at 3.24 µm, simple interpolation is almost as good as our method. At open ends, interpolation is not possible, and the gain over the outline of the other scan alone is small (p95 495 against 531 µm).
- **On PHerc. 332, a simpler method has a better border than ours:** the 3.24 µm scan alone has a border error of 358 µm (p95, IoU 0.975), our joined mask 525 µm (IoU 0.969). The median slice is equal (316 µm). The mean is worse mostly because of one of the 36 slices (z 416, beside the blank start): there our mask also covers the empty space inside the roll. We still join two scans: this loses less papyrus, and in the real blank start the 3.24 µm mask follows a wrong object. This choice has no separate test.
- [DETAILS.md](DETAILS.md#hold-out-all-methods) has all methods and the numbers of our first version.

**Voxel values:** outside the slabs, the published voxels are copied. Inside, they follow the published formula. In 18 rebuilt chunks of intact slabs, 34 of 37.7 million voxels differ from the published ones, for a reason that cannot occur in the repair ([details](DETAILS.md#voxel-check)).

## What it changes

- **Labels** ([`stos`](https://huggingface.co/buckets/scrollprize/datasets/tree/stos) data set): 43,825 of 432,544 public ink-stroke points (10.1 %) lie on zeros in the published volume, 0.0 % after the repair (118 of 1,349 strokes).
- **Surfaces:** 19 public surfaces cross the blank slabs with 284 cm² (of 1,345 cm²). The published volume shows nothing of it, the repaired volume 209 cm² (73 %; outside the slabs the published mask shows 86 %). The rest stays blank mostly because the traced surfaces run on outside the scroll. Of 96 random points there, 75 lie in air, 20 on the smooth wrapping film or another solid block, and 1 on papyrus (judged by eye by the AI assistant that wrote this tool).
  A [second AI review of the first 24 points](results/still_blank_review_24.csv) agreed on all 24 labels (21 air, 3 film). That reviewer had already seen the first nine labels. The owner of this repository also judged these 24 points by eye and agreed with all 24 labels. No person has checked the other 72 points.
- **Ink map:** one public ink model on one window of surface w018. The rule for the window was written, and corrected once, before we saw any ink map ([details](DETAILS.md#the-ink-map)). Inside the slab, the average precision against the public ink label is 0.234 for the published volume (chance is 0.28), 0.685 for the repaired volume and 0.683 for the unmasked original.

**Why not simply use the unmasked original?** You can, if you know about the fault. The repair is not better than the original. It makes the volume complete that the official data browser lists and that existing programs use ([more](DETAILS.md#why-not-use-the-unmasked-original)).

Old results are not damaged: the public ink maps come from finer scans, and to read PHerc. 1667 itself, use the 2.4 µm scan. The 7.91 µm volume matters as training data with labels, close to the resolution of most unread scrolls.

## Other repairs of the same fault

Three other projects appeared between 25 and 27 December 2026. We made `maskmend` without them. This table follows their READMEs of 28 December 2026; we did not run their code.

| Project | What it gives | Scroll border in the blank slices | Blank scroll ends and PHerc. 332 |
|---|---|---|---|
| **maskmend** | the complete volume as one zarr, for 3 volumes | estimated for every blank slice, from another scan | yes: 17 of the 20.7 percentage points at 7.91 µm are at the ends |
| [pherc1667-bands](https://github.com/ckchmod/pherc1667-bands) (ckchmod, 25 December) | a zarr overlay for the five inner bands of PHerc. 1667 | left blank where it is uncertain | not mentioned |
| [pherc1667-profiles](https://github.com/NicholasWierenga/vesuvius-pherc1667-profiles) (NicholasWierenga) | voxel profiles along six public traces; builds on pherc1667-bands | left blank where it is uncertain | not mentioned |
| [pherc1667-rescue](https://github.com/sqa2022/pherc1667-rescue) (sqa2022, 27 December) | crops and surface profiles in the five inner bands | a careful rule at chosen places near the border | not mentioned |

**Which one to use?** If you need only the inside of the five bands and no wrong voxel at the border, use pherc1667-bands or pherc1667-rescue: with their careful settings they report no or almost no wrong voxels in their tests, and they leave a part of the border blank. Our outline covers the whole slice, but it is an estimate: it also keeps some material outside the published mask (0.13 to 0.75 % of the papyrus lost, 0.19 to 0.54 % extra in the tests above). If you need the scroll ends, PHerc. 332 or a complete volume, use `maskmend`.

## Limits

- The rebuilt mask is an estimate, tested against the published mask and not against a hand-made truth. A new run of the failed batches by the team would be better.
- **The last slices of the 7.91 µm volume are weak.** A separate mask (3.24 µm scan) agrees with the rebuilt one with IoU 0.96 at z 10368, but only 0.64 to 0.83 from z 10624 on. 0.5 % of the papyrus of the scroll lies there. Check these slices by eye before you use them.
- We wrote the full middle slab of PHerc. 1667 at 7.91 µm and checked every chunk of it. Of the other slabs we checked random samples only; the full output is too large for our machine ([numbers](DETAILS.md#voxel-check)).
- The ink label is partly made with models, and the ink model was trained on this scroll. So the average precision only compares three inputs.
- In PHerc. 332 only the two tips are blank; no layer is missing inside the scroll, as nerln wrote. No public surface crosses the tips, so we show no effect there.
- Of 77 public masked volumes, 16 others show a sudden change of the mask area. They have no public original, so we cannot say if papyrus is missing there ([list](results/public_volume_scan.csv)).

## Licence and data

Code, texts and tables of numbers: MIT ([LICENSE](LICENSE), [NOTICE.md](NOTICE.md)). **The scan data are not part of this package.** The official catalog gives two licences for the scans that the program reads:

| Scans | Licence |
|---|---|
| 7.91 µm and 3.24 µm, both scrolls | [EduceLab Data License](https://dl.ash2txt.org/LICENSE.txt); you must accept it before you use the data |
| 2.4 µm, both scrolls | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |

Patches, overlays and pictures are made from both kinds, so we follow the stricter one: do not share or host these files without the written approval of the Vesuvius Challenge.

Data: Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., & Seales, W. B. (2023). *EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT.* [arXiv:2304.02084](https://doi.org/10.48550/arXiv.2304.02084). First report of the fault: nerln. Masks, registrations, surfaces, labels and the [`ink_9um`](https://huggingface.co/scrollprize/ink_9um) model: Vesuvius Challenge. Made with AI assistance. Scripts for all numbers: `experiments/make_all.sh`. Raw tables: `results/`.
