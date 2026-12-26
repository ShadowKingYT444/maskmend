# maskmend: details

The short version is in [README.md](README.md).

## How it works

1. **Find the slabs.** The tool reads a small pyramid level and looks for a sudden fall of the mask area. Then it reads the exact mask frames at each edge. It also compares the mask with the mask of another scan, so it finds slices where the mask
   follows the case and not the scroll. Only a real HTTP 404 counts as a missing chunk; any other network error stops the program.
2. **Learn the relation.** Outside the slabs, the published volume is `trunc(clip((original - min) / (max - min) * 255, 0, 255)) * mask`. The tool finds `min` and `max` from the voxels and stops if one voxel does not fit. The official catalog (`metadata.json` in the
   root of the S3 bucket, `creation.metadata.window_u16_min` and `window_u16_max`) gives the same values: 12240 to 59440 (PHerc. 1667, 7.91 µm), 12460 to 61260 (PHerc. 1667, 3.24 µm), 12160 to 56960 (PHerc. 332) (`results/catalog_check.json`). The mask is a small mask, enlarged 4x (7.91 µm) or 8x (3.24 µm). Each coarser pyramid level is the mean of 2x2x2 voxels, rounded half to even.
3. **Rebuild the mask.** The shape comes from the complete public mask of another scan of the same scroll, moved with the published registration. At each good edge of the slab, we measure the difference to the published mask and interpolate only this
   difference through the slab. At an open end it fades out (3 mm).
4. **Write the repair.** Inside a slab: original x window x rebuilt mask. Outside: a bit-exact copy of the published voxels. All pyramid levels follow the rule of the source. The work streams, continues after a stop, and a second run changes nothing.

**The step between the scans.** The registration files hold a matrix and a thin-plate spline. We read both. As a test of the code, we moved the published landmarks: the RMS distance is 0.39 voxel for the 342 landmarks of PHerc. 1667 and 0.75 voxel for the 435 landmarks of PHerc. 332 (7.91 µm voxels) (`results/transform_check.json`). This says nothing about the quality of the repair. The published registration has no landmarks inside the blank slabs, so we checked it there. At 24 random papyrus positions in the three slabs, small blocks of the two scans match with a shift of 0 µm (median) and 16 µm (maximum); the step of the search is 16 µm. The moved outline alone has a mean border error of 152 µm (hold-out table, "other scan only"). So the shape of the other mask, and not the registration, is the main error.

## Hold-out, all methods

| Volume | Kind of slab | Test slabs / slices | Method | Papyrus lost | Extra | Border error, mean | Border error, p95 | IoU |
|---|---|---|---|---|---|---|---|---|
| PHerc. 1667, 7.91 µm | closed, 3.0 mm | 12 / 192 | **this tool** | 0.25 % | 0.35 % | 93 µm | 298 µm | 0.978 |
| PHerc. 1667, 7.91 µm | closed, 3.0 mm | 12 / 192 | interpolation between the good slices | 0.76 % | 0.22 % | 140 µm | 434 µm | 0.969 |
| PHerc. 1667, 7.91 µm | closed, 3.0 mm | 12 / 192 | other scan only | 0.38 % | 0.18 % | 152 µm | 449 µm | 0.967 |
| PHerc. 1667, 7.91 µm | closed, 3.0 mm | 12 / 192 | copy of the nearest good slice | 1.20 % | 0.56 % | 194 µm | 582 µm | 0.959 |
| PHerc. 1667, 7.91 µm | open end, 9 to 15 mm | 4 / 144 | **this tool** | 0.33 % | 0.19 % | 153 µm | 495 µm | 0.966 |
| PHerc. 1667, 7.91 µm | open end, 9 to 15 mm | 4 / 144 | other scan only | 0.36 % | 0.18 % | 168 µm | 531 µm | 0.964 |
| PHerc. 1667, 7.91 µm | open end, 9 to 15 mm | 4 / 144 | other scan, edge correction without fading | 0.48 % | 0.35 % | 145 µm | 486 µm | 0.968 |
| PHerc. 332, 7.91 µm | open end, 3.0 mm | 6 / 36 | **this tool** (two other scans) | 0.13 % | 0.54 % | 131 µm | 525 µm | 0.969 |
| PHerc. 332, 7.91 µm | open end, 3.0 mm | 6 / 36 | 3.24 µm scan only | 0.16 % | 0.45 % | 105 µm | 358 µm | 0.975 |
| PHerc. 332, 7.91 µm | open end, 3.0 mm | 6 / 36 | 2.4 µm scan only | 0.32 % | 0.48 % | 171 µm | 709 µm | 0.960 |
| PHerc. 1667, 3.24 µm | closed, 0.4 to 1.7 mm | 24 / 212 | **this tool** | 0.75 % | 0.34 % | 121 µm | 365 µm | 0.974 |
| PHerc. 1667, 3.24 µm | closed, 0.4 to 1.7 mm | 24 / 212 | interpolation between the good slices | 0.91 % | 0.32 % | 136 µm | 416 µm | 0.971 |
| PHerc. 1667, 3.24 µm | closed, 0.4 to 1.7 mm | 24 / 212 | other scan only | 2.42 % | 0.11 % | 276 µm | 642 µm | 0.944 |
| PHerc. 1667, 3.24 µm | closed, 0.4 to 1.7 mm | 24 / 212 | copy of the nearest good slice | 1.03 % | 0.44 % | 167 µm | 529 µm | 0.965 |

- **Border error:** for each point of both borders, the distance to the other border. p95 is the 95 % point of these distances in one slice. The table gives the mean of the slice values. The largest slice value of p95 for this tool is 0.6 mm (1667 at 7.91 µm, closed), 1.3 mm (open end), 6.5 mm (PHerc. 332), 1.1 mm (1667 at 3.24 µm).
- **The worst slice.** The largest value, 6.5 mm in PHerc. 332, is one slice (z 416, IoU 0.75), 35 slices after the blank start. The papyrus has the shape of a C there. The mask of the 2.4 µm scan also covers the empty space inside the C, and so does our joined mask. The papyrus lost in this slice is 0.2 %. The next largest value is 1.4 mm. We also drew the rebuilt outline on four slices inside the blank start (z 200, 300, 360 and 372): it follows the papyrus there, judged by eye by the AI assistant that wrote this tool.
- **Papyrus** in this table: voxels of the original scan above a fixed gray value of 255: 71 for the 7.91 µm volumes (set by Otsu's method on PHerc. 1667 and also used for PHerc. 332), 58 for the 3.24 µm volume.
- **Every test slice counts the same.** The written protocol did not fix this, so we give both: if every slab counts the same, the papyrus lost in the 3.24 µm rows changes to 0.58 % (this tool) and 0.69 % (interpolation), because the longer slabs
  are harder. The 7.91 µm closed slabs all have the same length. The 3.24 µm slabs have 16 to 64 mask frames, like the real ones, and some slabs overlap.
- The published mask has its own noise: neighbour frames have a median IoU of 0.995 inside a batch and 0.981 across a batch border (`results/mask_noise_PHerc1667-7.91um.json`). A repair cannot be measured much better than that.
- In 1 of the 12 closed test slabs of the 7.91 µm volume, interpolation has a better IoU than our method. At open ends, the variant without fading has a slightly better border (p95 486 against 495 µm), but it loses more papyrus (0.48 against 0.33 %).
- We also tried to move the outline to edges in the CT. It did not help (development slabs: 0.33 to 0.41 % papyrus lost, against 0.24 %). This was a quick test with the first version, and its script is not included.

![hold-out](figures/holdout_7um.png)

*PHerc. 1667, 7.91 µm, closed slabs. Bars and numbers: mean of the 12 test slabs. Dots: single slabs.*

**A check in the real slabs.** The public mask of the 3.24 µm scan was made separately, and the repair of the 7.91 µm volume does not use it. We moved it into the 7.91 µm frame and compared:

| 7.91 µm mask against the 3.24 µm mask | Slices | IoU | Border difference, mean | Border difference, p95 | Papyrus of the 3.24 µm mask that is lost |
|---|---|---|---|---|---|
| intact slices, published mask | 244 | 0.960 | 191 µm | 511 µm | 2.0 % |
| start slab, rebuilt mask | 33 | 0.946 | 186 µm | 604 µm | 1.0 % |
| middle slab, rebuilt mask | 12 | 0.968 | 159 µm | 428 µm | 1.3 % |
| end slab, rebuilt mask | 15 | 0.848 | 333 µm | 1142 µm | 4.0 % |

In the middle slab, the rebuilt mask agrees with the other scan as well as the published mask does in intact slices. At the start it is a little worse, and at the end of the scroll clearly worse: IoU 0.96, 0.94, 0.95, 0.95, 0.93, 0.93, 0.93, 0.89, 0.68, 0.79, 0.64, 0.78, 0.82, 0.83, 0.69 for z 10368 to 10816 in steps of 32. The hold-out number for open ends is therefore too good for the end slab. The 3.24 µm mask can also be wrong there. Slices after z 10816 could not be compared, because the 3.24 µm scan ends.

**First version, corrected.** The first version of this package read the registration without the affine part of its spline, so all points were about 1 voxel off (6 to 9 µm). A review by another AI assistant found this. We fixed it, made all three masks again and repeated every run that uses the registration. The rule was: report the new numbers as they
come. Old and new, this tool:

| First version / now | Papyrus lost | Extra | Border error, mean | Border error, p95 | IoU |
|---|---|---|---|---|---|
| PHerc. 1667, 7.91 µm, closed | 0.25 / 0.25 % | 0.35 / 0.35 % | 93 / 93 µm | 298 / 298 µm | 0.978 / 0.978 |
| PHerc. 1667, 7.91 µm, open end | 0.32 / 0.33 % | 0.19 / 0.19 % | 152 / 153 µm | 494 / 495 µm | 0.967 / 0.966 |
| PHerc. 332, open end | 0.13 / 0.13 % | 0.55 / 0.54 % | 130 / 131 µm | 525 / 525 µm | 0.969 / 0.969 |
| PHerc. 1667, 3.24 µm, closed | 0.75 / 0.75 % | 0.34 / 0.34 % | 121 / 121 µm | 365 / 365 µm | 0.974 / 0.974 |

The check in the real slabs, on the slices that both runs have (IoU, border difference p95):

| First version / now | IoU | p95 |
|---|---|---|
| start slab | 0.947 / 0.946 | 601 / 604 µm |
| middle slab | 0.968 / 0.968 | 429 / 428 µm |
| end slab | 0.860 / 0.859 | 1175 / 1175 µm |

The new run has one more slice, z 10816 in the end slab, with a low IoU (0.69). The first run left it out, because it used an earlier patch of the 3.24 µm volume that wrongly called z 26028 to 26131 a gap. This is not an effect of the registration. The tables above include this slice; it lowers the mean IoU of the end slab from 0.859 to 0.848.

In the registration check inside the three slabs, the mean shift between the scans is 8 µm in the first version and 1 µm now (24 positions). So the fix makes the code correct, but it does not improve the result.

## The thin slabs

PHerc. 1667 at 3.24 µm has six slabs without the scroll. Level-0 slices z: 28 to 251 (in 28 to 123 the mask shows another object), 508 to 763 (in 636 to 763 the mask shows another object), 1788 to 2299, 2428 to 2811, 11132 to 11259, 19324 to 19579.

## Papyrus volume

The volume counts cells of the original scan (32 µm for the 7.91 µm scan, 26 µm for the 3.24 µm scan) above a gray threshold, inside the outline of the complete 2.4 µm mask. The threshold is set by Otsu's method inside the outline of one intact slice of each volume (at 3/5 of the length): 67 of 255 for PHerc. 1667 at 7.91 µm, 59 at 3.24 µm, and 75 for PHerc. 332. The first version used a fixed threshold of 71 for PHerc. 1667 at 7.91 µm; the volume was then 8.3 cm³ and the blank share 20.7 %. With other thresholds, the volume changes much and the blank share changes little:

| Threshold | PHerc. 1667, 7.91 µm | PHerc. 1667, 3.24 µm | PHerc. 332, 7.91 µm |
|---|---|---|---|
| Otsu -10 | 10.6 cm³, 20.7 % blank | 9.9 cm³, 5.2 % blank | 12.4 cm³, 0.84 % blank |
| Otsu -5 | 9.8 cm³, 20.7 % blank | 8.2 cm³, 5.2 % blank | 11.7 cm³, 0.84 % blank |
| Otsu | 9.0 cm³, 20.7 % blank | 6.7 cm³, 5.2 % blank | 11.0 cm³, 0.83 % blank |
| Otsu +5 | 8.2 cm³, 20.8 % blank | 5.2 cm³, 5.3 % blank | 10.2 cm³, 0.82 % blank |
| Otsu +10 | 7.3 cm³, 20.8 % blank | 3.7 cm³, 5.4 % blank | 9.4 cm³, 0.82 % blank |

A review by another AI assistant, with its own code and thresholds, found 20 to 22.5 % for PHerc. 1667 at 7.91 µm. That code is not in this package.

The two scans of PHerc. 1667 give different papyrus volumes for the same scroll (9.0 and 6.7 cm³). The volume inside the outline is almost the same (27.6 and 26.4 cm³; the 3.24 µm scan is 3.7 mm shorter). We think that the difference comes from the threshold: the scans have other X-ray energies (53 and 88 keV), other value windows and other cell sizes, so "half papyrus, half air" cells fall on different sides. Therefore we compare shares inside one volume, and not cm³ between volumes.

## What is still blank after the repair

284 cm² of the 19 traced surfaces lie in the slabs, and 75 cm² (27 %) stay blank after the repair. We drew 96 random points of this part (every traced point has the same chance) and looked at the original scan around each one (0.96 x 0.96 mm). The rule was written before the draw. One label for the material within 3 voxels (24 µm) of the point: *papyrus* (layered or fibrous), *film* (smooth, constant thickness, or a solid block: wrapping, case, glue), *air*, or *unclear*.

| Air | Film or solid block | Papyrus | Unclear |
|---|---|---|---|
| 75 | 20 | 1 | 0 |

So 1 % of the blank part is papyrus (95 % interval 0.0 to 5.7 %). The points were judged by eye by the AI assistant that wrote this tool (two labels were changed from film to air after a look at the gray values), and a review by another AI assistant found the same for another sample: all of 32 bright points of w035 to w037 lay on or between film. The points and the labels are in `results/still_blank_7um.csv`, and `experiments/still_blank.py` draws the pictures again on your computer.

An earlier version of this text said that the mask cuts the outermost sheets. That was wrong. The bright points outside the mask are film (w035 to w037: 13 % of the traced points in the slabs, 8 % in the published slices up to z 4218; `results/outer_sheets_7um.csv`).

## Voxel check

We rebuilt 18 level-0 chunks (37.7 million voxels) and 27 chunks of coarser levels in intact slabs, with only the original and the mask as input. The coarser levels have 0 different voxels. At level 0, 34 voxels differ, by at most 4 gray values. We read the published mask from level 1, and in a few very dark mask cells all values there round to 0, so the cell looks empty. All 34 voxels are of this kind. This can happen only outside the slabs, and there the tool copies the published voxels. So no voxel of the repaired volume has this error. The same test for the other volumes. PHerc. 332, 7.91 µm: 0 of 25.2 million level-0 voxels differ, and 0 in 21 coarser chunks. PHerc. 1667, 3.24 µm: 0 of 25.2 million level-0 voxels differ, and 0 in 21 coarser chunks.

**Written files.** `verify` makes the complete list of chunks that must exist (a mask cell reaches into the chunk, or the published volume has it) and fails if one is missing. Then it computes the voxels a second time from the formula, with its own code, and compares. It shares with the builder only the code that reads files and patches. Full middle slab of the 7.91 µm volume, `--all`: 2,151 chunks expected, 0 missing, 1,829 of 1,829 level-0 chunks and 322 coarser chunks compared, 0 wrong voxels. Random samples from every slab: PHerc. 1667, 7.91 µm: 108 level-0 chunks and 18 coarser chunks, 0 wrong voxels; PHerc. 332, 7.91 µm: 48 level-0 chunks and 12 coarser chunks, 0 wrong voxels; PHerc. 1667, 3.24 µm: 230 level-0 chunks and 36 coarser chunks, 0 wrong voxels.

## The ink map

We rendered the same window of a public surface (segment w018, 9.5 x 9.5 mm) from the published masked volume, from the repaired volume, and from the unmasked original. Then we ran the same public ink model ([`ink_9um`](https://huggingface.co/scrollprize/ink_9um), file `hybrid_3d2d-seed42/step-075000.pth`) on all three. The rule for the window was written down before we saw any ink map: segment with the largest ink label area inside the middle slab, 1200 rows centred on the slab, and the 1200 columns with the most ink label inside the slab. The first version of the rule took the centre of mass of the label for the columns. We corrected this once, also before the first map, because that window had no label inside the slab. The depth direction of the model (forward) was chosen on the unmasked original only.

| Inside the blank slab | Published | Repaired | Unmasked original |
|---|---|---|---|
| Voxels that are zero (middle layer) | 99.7 % | 0.4 % | 0.4 % |
| Pixels with ink probability above 0.5 | 1,022 | 71,523 | 71,870 |
| Average precision against the [public ink label](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1667/segments/20240304144031-w018_20240304144031_flatboi/ink-labels/2.399um-volume-20251217075048/20260918/inklabels.zarr/) (chance is 0.28) | 0.234 | 0.685 | 0.683 |
| Mean difference of the ink probability to the original | 0.226 | 0.0010 | |
| The same, 0.5 mm strip outside the slab | 0.113 | 0.0018 | |

The model was trained on this scroll, also with this segment. The public label is partly made with models, so it is not independent either. So this compares three inputs. It is not a new reading, and the average precision is not a test score of the model. It is one window of one segment. The group `ink` in `experiments/make_all.sh` makes the ink map and the label row of the picture on your computer.

## Labels and surfaces

The public scribble labels of PHerc. 1667 ([`stos`](https://huggingface.co/buckets/scrollprize/datasets/tree/stos) data set) are in the 2.4 µm frame. We moved them into the 7.91 µm scan with the published registration. "Zero" is read from the mask of each volume.

| Label points | Number | On zeros, published | On zeros, repaired |
|---|---|---|---|
| Ink strokes | 432,544 | 10.1 % (118 of 1,349 strokes) | 0.0 % |
| Ink strokes, grown | 48.2 million | 9.1 % | 0.0 % |
| No-ink strokes | 587,743 | 11.2 % | 0.0 % |
| No-ink strokes, grown | 72.2 million | 11.3 % | 0.0 % |

Real voxels at 2,000 random ink points in the slabs: 2,000 are 0 in the published volume, and 2,000 are equal to the original in the repaired one. That every ink point in the slabs lies inside the rebuilt mask is only a weak check of the mask, because the labels lie well inside the scroll.

Traced surface inside the blank slabs, for each public segment (cm²). The published volume shows 0 cm² of it. The merged w011 surface contains large parts of other segments, so the README counts the other 19 segments only.

| Segment | Start | Middle | End | All | Shown after the repair | Public ink label on zeros before the repair |
|---|---|---|---|---|---|---|
| w011 | 3.5 | 1.0 | 0.2 | 4.7 | 4.2 | 0.000 |
| w011 (merged) | 175.9 | 52.6 | 26.7 | 255.2 | 190.4 | 0.000 |
| w012 | 3.6 | 1.1 | 0.2 | 4.9 | 4.5 | 0.000 |
| w013 | 24.7 | 6.3 | 8.6 | 39.6 | 30.3 | 0.163 |
| w018 | 31.3 | 8.1 | 11.2 | 50.6 | 37.6 | 0.171 |
| w023 | 32.8 | 8.2 | 9.4 | 50.3 | 34.5 | 0.166 |
| w028 | 6.6 | 2.3 | 0.0 | 8.8 | 8.4 | 0.034 |
| w029 | 6.9 | 2.3 | 0.0 | 9.2 | 8.6 | 0.033 |
| w030 | 7.2 | 2.4 | 0.0 | 9.6 | 8.7 | 0.000 |
| w031 | 7.1 | 2.3 | 0.0 | 9.4 | 8.6 | 0.131 |
| w032 | 7.1 | 2.4 | 0.0 | 9.5 | 8.8 | 0.000 |
| w033 | 5.9 | 2.3 | 0.0 | 8.2 | 7.4 | 0.000 |
| w034 | 6.6 | 2.5 | 0.0 | 9.0 | 7.9 | 0.000 |
| w035 | 8.9 | 2.7 | 0.0 | 11.6 | 8.1 | 0.000 |
| w036 | 9.6 | 2.6 | 0.0 | 12.2 | 7.5 | 0.000 |
| w037 | 7.7 | 2.5 | 0.0 | 10.2 | 6.5 | 0.000 |
| w038 | 7.8 | 2.6 | 0.0 | 10.4 | 6.0 | 0.000 |
| w039 | 8.4 | 2.5 | 0.0 | 10.9 | 5.6 | 0.000 |
| w040 | 7.1 | 2.1 | 0.0 | 9.2 | 4.0 | 0.000 |
| w041 | 4.2 | 1.7 | 0.0 | 5.9 | 1.8 | 0.000 |
| **all but merged** | 196.8 | 57.9 | 29.6 | 284.3 | 209.0 | 0.70 |

## PHerc. 332, slice by slice

Raw data near the two cuts. The outline is the mask of the 2.4 µm and 3.24 µm scans, moved with the published registration.

| z | Zero voxels, published, whole slice | Zero voxels, published, inside the outline | Zero voxels, original, whole slice | Papyrus-bright voxels in the original, inside the outline | Area of the outline |
|---|---|---|---|---|---|
| 200 (blank) | 99.8 % | 100.0 % | 0.01 % | 41 % | 0.33 cm² |
| 300 (blank) | 99.6 % | 100.0 % | 0.01 % | 33 % | 1.69 cm² |
| 381 (blank) | 99.6 % | 100.0 % | 0.01 % | 38 % | 2.67 cm² |
| 382 | 71.6 % | 21.8 % | 0.01 % | 37 % | 2.73 cm² |
| 9341 | 75.6 % | 1.2 % | 0.01 % | 35 % | 1.36 cm² |
| 9342 (blank) | 99.6 % | 100.0 % | 0.01 % | 36 % | 1.35 cm² |
| 9400 (blank) | 99.6 % | 100.0 % | 0.01 % | 30 % | 1.23 cm² |
| 9480 (blank) | 99.6 % | 100.0 % | 0.01 % | 16 % | 0.63 cm² |

At z 200 the published mask shows a piece of the case. The loss is small in this scroll: only its two tips are blank, and no layer is missing inside it. `experiments/slice_evidence.py` draws these slices side by side on your computer.

## Is it a defect, or cut on purpose?

We cannot prove it from outside; only the team can confirm. The evidence for a failed mask run:

- In both volumes of PHerc. 1667 the cuts lie on exact multiples of the batch length of the mask (96 mask frames in the 7.91 µm volume, 16 in the 3.24 µm volume; the first slab of the 3.24 µm volume starts at z 28 only because the scroll starts there). In the 7.91 µm volume, the mask area changes from one frame to the next from 405,944 to 982 cells, and at the other edge of the
  same slab from 5,967 to 397,260 cells. For PHerc. 332 the first cut is at one batch (96 frames); the second cut is at frame 2336, a multiple of 32 but not of 96.
- The official catalog names the workflows that made the masks: `mask-layers-sam2long-1667-1658`, `mask-layers-sam2long-pherc-1667-20231107190228-run6` and `mask-layers-sam2long-0332-3551-run3`. SAM2Long is a video object tracker. A tracker can lose its object and stay wrong until it starts again, for example at the next batch.
- The blank slabs are not fully empty. The mask still holds small specks there, like a tracker that has lost its object. In the 3.24 µm volume and in PHerc. 332, the mask shows pieces of the case instead of the scroll in some of these frames.
- The original scans show papyrus in the slabs, also at the two ends (table "What is blank" in the README).
- All 20 public surfaces of PHerc. 1667 have the 7.91 µm scan as original volume and cross the blank slabs.
- We found no note about a crop in the data catalog, the metadata, or the docs.

Against it: the ends of a scroll could be cut on purpose, because they hold little text. We found no sign of this.

## Why not use the unmasked original?

You can, if you know about the fault. The published volume has 8 bits, a value window and a mask, and existing programs use it. The original has 16 bits and still shows the case. The index of the official data browser (villa, `scrollprize.org/static/data_browser/index.json`, commit 54e1f07) lists only the masked zarr for all three scans, and we found no note about blank slabs. For PHerc. 332, the unmasked zarr on the old server has another, clipped gray scale; only its TIFF slices have the right values.

## Other volumes

We scanned 77 public masked volumes at a coarse level. Besides the 3 volumes here, 16 show a sudden change of the mask area, often because the sample holder is inside the mask. They have no public original, so we cannot say if papyrus is missing there (`results/public_volume_scan.csv`).

## Use the overlay

The overlay and the patches come from EduceLab-Scrolls data. Use them on your own computer. **Do not host or share them without the written approval of the Vesuvius Challenge** ([licence](https://dl.ash2txt.org/LICENSE.txt)).

Write the repaired chunks to disk (middle slab: 4.3 GB on disk, 7.6 GB of download, 5 minutes), and check every one of them:

```bash
python -m maskmend repair patches/PHerc1667-7.91um.npz -o out/overlay --z 4222 4606
python -m maskmend verify patches/PHerc1667-7.91um.npz out/overlay --z 4222 4606 --all
```

The check reads 9.5 GB in about 4 minutes. To repair all slabs of a volume, run `mask` and `repair` without `--z`. Cost of `mask` for all slabs, measured like the quick start:

| Pair file | Time | Download | Memory |
|---|---|---|---|
| `pairs/PHerc1667-7.91um.json` | 10 to 13 min | 4.0 GB | 1.3 GB |
| `pairs/PHerc0332-7.91um.json` | 5 to 6 min | 2.5 GB | 1.4 GB |
| `pairs/PHerc1667-3.24um.json` | 9 to 12 min | 4.7 GB | 0.8 GB |

Three ways to use the overlay:

1. In Python: `open_repaired("patches/PHerc1667-7.91um.npz", overlay="out/overlay")`. Chunks that are not in the overlay are computed when you read them.
2. As a reference file for fsspec: `python -m maskmend refs patches/PHerc1667-7.91um.npz out/overlay`. It joins the overlay and the published volume. Slabs that are not in the overlay stay blank. Open it with `maskmend.reader.open_refs("out/overlay/repaired.refs.json")` (needs `pip install fsspec aiohttp`).
3. On top of your own copy of the published volume: `rsync -a --exclude '.maskmend.jsonl' out/overlay/ volume.zarr/`. The result is a normal OME-Zarr folder for VC3D or any other program. The owner of the public volume can use `aws s3 sync out/overlay/ <volume>` in the same way.

Without an overlay, the reader makes level 2 and coarser from the pyramid of the original. In test slices through the middle slab, 10 to 15 % of these voxels differ from the exact ones, by 0.2 gray values on average and 28 at most. Levels 0 and 1 are always exact.

`list(vol)` gives the pyramid levels. The reader has no list of the single chunks; the reference file has one.

For another volume, write a pair file (see `pairs/`) and run `detect`, `mask`, `repair` and `verify`. `python -m maskmend scan <url>` is a quick first look at any masked volume.

## Where the volumes are

The 2023 masked volumes are not in the S3 bucket (villa issue #1949). They are on `data.aws.ash2txt.org`; the unmasked originals are on `dl.ash2txt.org`.

| Volume | Masked | Unmasked original |
|---|---|---|
| PHerc. 1667, 7.91 µm | [masked](https://data.aws.ash2txt.org/samples/PHerc1667/volumes/20231117161658-7.910um-53keV-masked.zarr/) | [zarr](https://dl.ash2txt.org/full-scrolls/Scroll4/PHerc1667.volpkg/volumes_zarr/20231117161658.zarr/) |
| PHerc. 1667, 3.24 µm | [masked](https://data.aws.ash2txt.org/samples/PHerc1667/volumes/20231107190228-3.240um-88keV-masked.zarr/) | [zarr](https://dl.ash2txt.org/full-scrolls/Scroll4/PHerc1667.volpkg/volumes_zarr/20231107190228.zarr/) |
| PHerc. 332, 7.91 µm | [masked](https://data.aws.ash2txt.org/samples/PHerc0332/volumes/20231117143551-7.910um-53keV-masked.zarr/) | [TIFF slices](https://dl.ash2txt.org/full-scrolls/Scroll3/PHerc332.volpkg/volumes/20231117143551/); [zarr with another gray scale](https://dl.ash2txt.org/full-scrolls/Scroll3/PHerc332.volpkg/volumes_zarr_standardized/53keV_7.91um_Scroll3.zarr/) |

The registrations are read from the official files when the program runs (`pairs/` holds only their addresses with id and revision).

## Files

- `maskmend/`: the tool. `pairs/`: descriptions of the three volumes.
- `tests/`: offline tests with synthetic data (`pip install pytest pandas`, then `python -m pytest -q tests`, about 40 s). `test_readme.py` compares the numbers in the README with `results/`. `test_no_data.py` fails if a file with scan data is in the package.
- `experiments/`: scripts for all numbers. `bash experiments/make_all.sh` prints every command with its time and download size, and runs nothing.
- `results/`: tables of measured numbers. `figures/`: one chart of these numbers.
