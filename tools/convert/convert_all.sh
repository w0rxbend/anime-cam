#!/usr/bin/env bash
# Rebuild every stylizer model that ships in models/ from the upstream weights.
#
#   1. download.sh          upstream weights, sha256-pinned            -> $WORK/dl      (never committed)
#   2. pb2ncnn.py           DCT-Net frozen TF graph -> ncnn            (numpy only)
#   3. export_facepaint.py  AnimeGANv2 face_paint_512_v2 .pt -> ncnn   (torch + onnx + pnnx)
#   4. make_alpha.py        alpha.jpg -> models/dctnet_alpha_288.gray  (opencv)
#   5. parity.py            shipped (fp16 weights) vs fp32-weight baseline on CPU / Vulkan fp32 /
#                           Vulkan fp16, optionally vs TensorFlow / PyTorch          (PARITY=1)
#   6. sha256 of the result against models/SHA256SUMS                               (CHECK=1, default)
#
# usage: tools/convert/convert_all.sh
#   env  PY=python3        interpreter with the packages below
#        WORK=<dir>        scratch directory (default: build-convert/ in the repo root, git-ignored)
#        OUT=<dir>         where the models go (default: <repo>/models)
#        PARITY=0|1        run the parity checker (default 0)
#        REFERENCE=0|1     with PARITY=1 also compare against TensorFlow / PyTorch (default 0)
#        TESTSET=<json>    landmarks JSON for parity (default tools/convert/testset.json = models/test.jpg)
#        CHECK=0|1         compare the output with models/SHA256SUMS (default 1)
#
# Python packages (versions the shipped files were produced with, Python 3.12):
#   always        numpy 2.5.5
#   face_paint    torch 2.16.0 (CPU build is enough), onnx 1.24.0, pnnx 20261020
#   alpha mask    opencv-python-headless 5.1.0
#   PARITY=1      opencv, plus the ncnn Python binding built WITH VULKAN from the commit pinned in
#                 CMakeLists.txt (ANIMECAM_NCNN_COMMIT):
#                     git clone --recursive https://github.com/Tencent/ncnn && cd ncnn
#                     git checkout <commit> && git submodule update --init --recursive
#                     CMAKE_ARGS="-DNCNN_VULKAN=ON" pip install .
#                 (the PyPI ncnn wheel also works for the CPU numbers: --backends cpu)
#   REFERENCE=1   tensorflow-cpu 2.22.1 (DCT-Net reference) and torch (face_paint reference)
#
# One-liner:  uv venv .venv && uv pip install --python .venv/bin/python numpy torch onnx pnnx opencv-python-headless
#
# The DCT-Net files are byte-reproducible (pure numpy). The face_paint .bin depends on the
# torch / pnnx versions, and dctnet_alpha_288.gray on the JPEG decoder inside OpenCV, so with
# other versions CHECK may report a mismatch for those two; run PARITY=1 to judge the result.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
PY=${PY:-python3}
WORK=${WORK:-$REPO/build-convert}
OUT=${OUT:-$REPO/models}
PARITY=${PARITY:-0}
REFERENCE=${REFERENCE:-0}
TESTSET=${TESTSET:-$HERE/testset.json}
CHECK=${CHECK:-1}
DL=$WORK/dl
BASE=$WORK/fp32
mkdir -p "$WORK" "$OUT" "$BASE"

# shipped stem              upstream file (relative to $DL/dctnet)   parity kind
DCTNET_MODELS="
dctnet_anime_h              anime/cartoon_anime_h.pb                 dctnet_head
dctnet_anime_bg             anime/cartoon_anime_bg.pb                dctnet_bg
dctnet_3d_h                 3d/cartoon_h.pb                          dctnet_head
dctnet_handdrawn_h          handdrawn/cartoon_h.pb                   dctnet_head
dctnet_handdrawn_bg         handdrawn/cartoon_bg.pb                  dctnet_bg
dctnet_sketch_h             sketch/cartoon_h.pb                      dctnet_head
dctnet_artstyle_h           artstyle/cartoon_h.pb                    dctnet_head
dctnet_design_h             sd-design/cartoon_h.pb                   dctnet_head
dctnet_design_bg            sd-design/cartoon_bg.pb                  dctnet_bg
dctnet_illustration_h       sd-illustration/cartoon_h.pb             dctnet_head
"

"$HERE/download.sh" "$DL"

echo "$DCTNET_MODELS" | while read -r stem pb kind; do
  [ -z "$stem" ] && continue
  "$PY" "$HERE/pb2ncnn.py" "$DL/dctnet/$pb" "$OUT/$stem.ncnn" --weights fp16
  "$PY" "$HERE/pb2ncnn.py" "$DL/dctnet/$pb" "$BASE/$stem.ncnn" --weights fp32 > /dev/null
done

FP=face_paint_512_v2
"$PY" "$HERE/export_facepaint.py" "$DL/facepaint/$FP.pt" "$OUT/$FP.ncnn" --weights fp16 --work "$WORK/facepaint"
"$PY" "$HERE/export_facepaint.py" "$DL/facepaint/$FP.pt" "$BASE/$FP.ncnn" --weights fp32 --work "$WORK/facepaint"

"$PY" "$HERE/make_alpha.py" "$DL/dctnet/anime/alpha.jpg" "$OUT/dctnet_alpha_288.gray"

status=0
if [ "$PARITY" = 1 ]; then
  mkdir -p "$WORK/parity"
  while read -r stem pb kind; do
    [ -z "$stem" ] && continue
    ref=(); [ "$REFERENCE" = 1 ] && ref=(--reference "$DL/dctnet/$pb")
    "$PY" "$HERE/parity.py" "$kind" "$OUT/$stem.ncnn.param" "$BASE/$stem.ncnn.param" "${ref[@]}" \
        --testset "$TESTSET" --label "$stem" --json "$WORK/parity/$stem.json" 2> "$WORK/parity/$stem.log" || status=1
  done <<< "$DCTNET_MODELS"
  ref=(); [ "$REFERENCE" = 1 ] && ref=(--reference "$DL/facepaint/$FP.pt")
  "$PY" "$HERE/parity.py" facepaint "$OUT/$FP.ncnn.param" "$BASE/$FP.ncnn.param" "${ref[@]}" \
      --testset "$TESTSET" --label "$FP" --json "$WORK/parity/$FP.json" 2> "$WORK/parity/$FP.log" || status=1
fi

if [ "$CHECK" = 1 ] && [ -f "$REPO/models/SHA256SUMS" ]; then
  # only the files this script produces (SHA256SUMS also lists the SCRFD detector files)
  (cd "$OUT" && grep -E ' (dctnet_|face_paint_)' "$REPO/models/SHA256SUMS" | sha256sum -c --quiet -) \
    && echo "sha256: all converted files match models/SHA256SUMS" || status=1
fi
exit $status
