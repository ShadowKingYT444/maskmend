#!/usr/bin/env bash
# All commands behind the tables and figures, in order.
#
#   bash experiments/make_all.sh                          print the list: time, download, output. Runs nothing.
#   bash experiments/make_all.sh run <work folder> [group]   run one group, or all groups
#
# Groups: inputs masks holdout evidence repair voxels effect ink figures. "inputs" and "masks" must run first, and "voxels" needs the overlay
# of "repair". The rebuilt masks go to patches/ in this package, because the scripts read them there. All other new files go to the work folder
# (results/ and figures/), so you can compare them with results/ of this package.
# The figures and all other files in the work folder and in patches/ come from the scan data. Do not share them (see LICENSE).
#
# Time: taken from our job log (4 shared CPU cores, 2 threads for each job, about 30 MB/s). Other jobs ran at the same time, so most values are upper limits.
# Download: a value without "~" was counted. "~" is an estimate from the size and the number of chunks. "cache" = only small files.
# Disk: 5 GB for "inputs" and 4.3 GB for the overlay. Memory: below 4 GB.
# Needs: pip install -r experiments/requirements.txt. The group "ink" also needs the vesuvius package (github.com/ScrollPrize/villa, folder
# vesuvius) and the model file. We ran the model with our own CPU program, which gives the same map as this command (at most 1 of 255 gray
# levels different on the windows that we compared).
set -eu
cd "$(dirname "$0")/.."
MODE=${1:-list}; W=${2:-WORK}; ONLY=${3:-all}
C=$W/cache; SEG=$W/seg; STOS=$W/stos; INK=$W/ink; OV=$W/overlay; OUT=$W/results; FIG=$W/figures; PAT=patches
S3=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com
LABEL=$S3/PHerc1667/segments/20240304144031-w018_20240304144031_flatboi/ink-labels/2.399um-volume-20251217075048/20260918/inklabels.zarr
CKPT=$INK/hybrid_3d2d-seed42/step-075000.pth                 # huggingface.co/scrollprize/ink_9um
INFER="python -m vesuvius.ink_detection.inference.infer"
A=PHerc1667-7.91um; B=PHerc1667-3.24um; D=PHerc0332-7.91um
E="python -W ignore experiments"
[ "$MODE" = run ] && mkdir -p "$C" "$SEG" "$STOS" "$INK" "$OUT" "$FIG" "$PAT"

group() { G=$1; [ "$ONLY" = all ] || [ "$ONLY" = "$G" ] || return 0; printf '\n== %s: %s\n' "$G" "$2"; }
step() { # <time> <download> <command ...>
  [ "$ONLY" = all ] || [ "$ONLY" = "$G" ] || return 0
  local t=$1 d=$2; shift 2
  printf '%-8s %-8s %s\n' "$t" "$d" "$*"
  if [ "$MODE" = run ]; then "$@"; fi
}

group inputs "published masks, original scans on the mask grid, surfaces, label points"
step "6 min"   "8.4 GB"  $E/prepare.py masks m7 $C
step "10 min"  "17.2 GB" $E/prepare.py masks m3 $C
step "5 min"   "5.6 GB"  $E/prepare.py masks m2 $C
step "3 min"   "4.0 GB"  $E/prepare.py ct m7 $C
step "5 min"   "6.7 GB"  $E/prepare.py ct m3 $C
step "2 min"   "0.9 GB"  $E/prepare.py segments $SEG
step "5 min"   "0.3 GB"  $E/prepare.py stos $STOS

group masks "the rebuilt masks (patches/)"
step "13 min"  "4.0 GB"  python -m maskmend mask pairs/$A.json -o $PAT/$A.npz      # with --z 4222 4606: only the middle slab
step "12 min"  "4.7 GB"  python -m maskmend mask pairs/$B.json -o $PAT/$B.npz
step "6 min"   "2.5 GB"  python -m maskmend mask pairs/$D.json -o $PAT/$D.npz

group holdout "hold-out table, check in the real slabs, noise of the published mask"
step "9 min"   "cache"   $E/holdout.py two m7 $C $OUT/holdout_7um_two_sided.csv
step "20 min"  "cache"   $E/holdout.py one m7 $C $OUT/holdout_7um_open_end.csv
step "11 min"  "cache"   $E/holdout.py two m3 $C $OUT/holdout_3um_two_sided.csv
step "15 min"  "~8 GB"   $E/holdout_332.py $OUT/holdout_332_open_end.csv
step "4 min"   "cache"   $E/real_gap_check.py m7 $C $OUT/real_gap_7um.csv
step "1 min"   "cache"   $E/mask_noise.py $C/mask_m7.npz 96 $OUT/mask_noise_$A.json

group evidence "papyrus in the blank slabs, slices of PHerc. 332, registration, other public volumes"
step "8 min"   "cache"   $E/end_evidence.py $A $C m7 $OUT/end_evidence_$A.csv
step "10 min"  "cache"   $E/end_evidence.py $B $C m3 $OUT/end_evidence_$B.csv 8
step "30 min"  "~6 GB"   $E/end_evidence.py $D - - $OUT/end_evidence_$D.csv 32
step "2 min"   "~1 GB"   $E/slice_evidence.py $D $OUT/slice_evidence_$D.csv $FIG/${D}_slices.jpg 200 300 381 382 9341 9342 9400 9480
step "1 min"   "cache"   $E/transform_check.py $OUT/transform_check.json
step "1 min"   "cache"   $E/catalog_check.py $OUT/catalog_check.json
step "11 min"  "~1 GB"   $E/registration_check.py $A $OUT/registration_$A.csv 8
step "13 min"  "~2 GB"   $E/prepare.py scan $OUT/public_volume_scan.csv

group repair "the middle slab on disk, and its check"
step "5 min"   "7.6 GB"  python -m maskmend repair patches/$A.npz -o $OV --z 4222 4606
step "4 min"   "9.5 GB"   python -m maskmend verify patches/$A.npz $OV --z 4222 4606 --all      # prints the numbers of results/overlay_check_$A.json

group voxels "voxel checks"
step "2 min"   "~1 GB"   $E/bit_exact.py $A $OUT/bit_exact_$A.json
step "12 min"  "~1 GB"   $E/bit_exact.py $D $OUT/bit_exact_$D.json 4
step "3 min"   "~1 GB"   $E/bit_exact.py $B $OUT/bit_exact_$B.json 4
step "13 min"  "~1 GB"   $E/sample_check.py $A $W/sample7 $OUT/sample_check_$A.json 6
step "7 min"   "~1 GB"   $E/sample_check.py $D $W/sample0 $OUT/sample_check_$D.json 6
step "17 min"   "~2 GB"   $E/sample_check.py $B $W/sample3 $OUT/sample_check_$B.json 6
step "2 min"   "~0.1 GB" $E/approx_levels.py $OV $OUT/approx_levels_$A.json

group effect "public labels and surfaces before and after"
step "2 min"   "cache"   $E/downstream.py stos $C $STOS $OUT/stos_7um.csv
step "7 min"   "~7 GB"   $E/stos_voxels.py $STOS $OUT/stos_voxels.json 2000
step "1 min"   "cache"   $E/downstream.py segments m7 $C $SEG $OUT/segments_7um.csv
step "2 min"   "cache"   $E/outer_sheets.py $C $SEG $OUT/outer_sheets_7um.csv
step "1 min"   "~0.1 GB" $E/still_blank.py sample $C $SEG $OUT/still_blank_points.csv $FIG/still_blank.png      # then fill the column "label" by eye
step "1 min"   "-"       $E/still_blank.py count results/still_blank_7um.csv

group ink "the main picture (first line), and one ink map from three volumes (the other lines)"
step "1 min"   "0.7 GB"  python -m maskmend picture patches/$A.npz -o $FIG/slab.png
step "1 min"   "0.1 GB"  hf download scrollprize/ink_9um hybrid_3d2d-seed42/step-075000.pth --local-dir $INK
step "2 min"   "cache"   $E/label_in_slab.py $SEG 4222 4606
step "4 min"   "~3 GB"   $E/ink_band.py render $A $SEG/20240304144031_m7 $LABEL 1 w018 $INK
# The depth direction was chosen on the original only: both.tif (forward) has average precision 0.363, both_reverse.tif has 0.209.
step "2 min"   "cache"   $INFER $INK/original.zarr $CKPT $INK/both.tif --device cpu --direction both
for n in published repaired original; do
  step "2 min" "cache"   $INFER $INK/$n.zarr $CKPT $INK/$n.tif --device cpu --direction forward
done
step "1 min"   "cache"   $E/ink_band.py compare $INK $FIG/ink_through_slab.jpg $OUT/ink_through_slab.json

group figures "the other figures (slices of PHerc. 332: group evidence)"
step "1 min"   "~0.5 GB" $E/figures.py section $A - 3 $FIG/${A}_xz.jpg
step "1 min"   "~0.5 GB" $E/figures.py section $B - 4 $FIG/${B}_xz.jpg
step "2 min"   "cache"   $E/figures.py outlines $A $C m7 $FIG/${A}_outlines.jpg 160 400 800 1880 4400 10400 10640 10880
step "1 min"   "cache"   $E/figures.py outlines $B $C m3 $FIG/${B}_outlines.jpg 200 560 740 2000 2600 11200
step "1 min"   "~0.3 GB" $E/figures.py outlines $D - - $FIG/${D}_outlines.jpg 40 120 200 372 9352 9480 9600 9720
step "6 min"   "~1 GB"   $E/figures.py surface $A - $SEG/20251212185248_m7 300 576 55 465 $FIG/${A}_w029.jpg
step "1 min"   "cache"   $E/figures.py chart results/holdout_7um_two_sided.csv $FIG/holdout_7um.png
