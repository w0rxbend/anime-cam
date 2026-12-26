#!/usr/bin/env bash
# Fetch and convert the OPTIONAL "ghibli" full-frame style: AnimeGANv3 large Ghibli_c1 (e299).
#
# The weights are NOT part of anime-cam: they are not in the repository and not embedded in the
# binary, because their licence is the AnimeGANv3 non-commercial one (see NOTICE below). This
# script downloads the upstream ONNX from the author's GitHub release, verifies its sha256,
# converts it to ncnn with agv3_to_ncnn.py and installs
#
#     <target_dir>/agv3_ghibli_c1.ncnn.param
#     <target_dir>/agv3_ghibli_c1.ncnn.bin
#     <target_dir>/agv3_ghibli_c1.LICENCE.txt
#
# anime-cam finds the model there on its own: `anime-cam --list-styles` then reports the style as
# "external: installed (<target_dir>)" and `anime-cam --style ghibli` works. A non-default
# <target_dir> must be one the binary searches: export ANIME_CAM_MODELS=<target_dir>.
#
# usage: fetch_ghibli.sh [--accept-licence] [--force] [<target_dir>]
#
#   <target_dir>       default: ${XDG_DATA_HOME:-$HOME/.local/share}/anime-cam/models
#   --accept-licence   accept the non-commercial terms without the interactive y/N question
#                      (required when stdin is not a terminal); --accept-license also works
#   --force            download and convert even if the model is already installed
#
# Requirements: bash, curl, sha256sum, and a python (>= 3.9) that has numpy, onnx and onnxsim:
#
#     python3 -m venv /tmp/agv3-venv && /tmp/agv3-venv/bin/pip install numpy onnx onnxsim
#     PY=/tmp/agv3-venv/bin/python tools/convert/fetch_ghibli.sh
#
# PY selects the interpreter (default: python3). Verified with python 3.12, numpy 2.5,
# onnx 1.24, onnxsim 0.9. ncnn is not needed for the conversion.
set -euo pipefail

URL=https://github.com/TachibanaYoshino/AnimeGANv3_Portrait_Inference/releases/download/1.0/AnimeGANv3_large_Ghibli_c1_e299.onnx
ONNX_SHA256=ad950eabe2a556424b1cacf0f4b7847777ea44033482e673771da878054c1e37
# sha256 of the reference conversion (parity-checked against onnxruntime: max_abs 8e-5 on CPU,
# 0.02 on Vulkan fp16). Another onnx/onnxsim version may name or order layers differently, so
# a mismatch is reported as a warning, not as an error.
PARAM_SHA256=c54d757dd40a45e93551741d740d65e34b6f4f2a78654d566a771b850ee15428
BIN_SHA256=f455f0e3622666b3858a2f31b8584003967a16fa7aebd4fc437aff853ded3470
STEM=agv3_ghibli_c1

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PY=${PY:-python3}

usage() { sed -n '2,/^set -euo/{/^set -euo/d;s/^# \{0,1\}//;p}' "${BASH_SOURCE[0]}"; }
die() { echo "fetch_ghibli.sh: $*" >&2; exit 1; }
sha_of() { sha256sum "$1" | cut -d' ' -f1; }

accept=0
force=0
target=
while [ $# -gt 0 ]; do
  case $1 in
    --accept-licence|--accept-license) accept=1 ;;
    --force) force=1 ;;
    -h|--help) usage; exit 0 ;;
    --) shift; [ $# -le 1 ] || die "too many arguments"; target=${1:-$target}; break ;;
    -*) die "unknown option: $1 (see --help)" ;;
    *) [ -z "$target" ] || die "more than one target directory given"; target=$1 ;;
  esac
  shift
done
target=${target:-${XDG_DATA_HOME:-$HOME/.local/share}/anime-cam/models}

cat <<EOF
NOTICE - AnimeGANv3 large Ghibli_c1 (e299), by Asher Chan (TachibanaYoshino)
  source : $URL
  licence: AnimeGANv3 licence, NON-COMMERCIAL USE ONLY. Upstream wording:

    "This repo is made freely available to academic and non-academic entities for
     non-commercial purposes such as academic research, teaching, scientific
     publications. Permission is granted to use the AnimeGANv3 given that you agree
     to my license terms. Regarding the request for commercial use, please contact
     us via email to help you obtain the authorization letter."
     -- https://github.com/TachibanaYoshino/AnimeGANv3#scroll-license

  anime-cam does not ship this model. It will be downloaded to this machine and the
  converted copy stays under the same terms: do not redistribute it and do not use
  the "ghibli" style commercially (which includes monetised streams) without the
  author's authorisation.
  install to: $target

EOF

if [ "$accept" -ne 1 ]; then
  [ -t 0 ] || die "licence not accepted: re-run with --accept-licence (stdin is not a terminal)"
  read -r -p "Do you accept these non-commercial terms? [y/N] " answer
  case $answer in
    y|Y|yes|YES|Yes) ;;
    *) die "licence not accepted, nothing downloaded" ;;
  esac
fi

param=$target/$STEM.ncnn.param
bin=$target/$STEM.ncnn.bin
if [ "$force" -ne 1 ] && [ -f "$param" ] && [ -f "$bin" ] &&
   [ "$(sha_of "$param")" = "$PARAM_SHA256" ] && [ "$(sha_of "$bin")" = "$BIN_SHA256" ]; then
  echo "already installed and verified: $param"
  exit 0
fi

command -v curl >/dev/null || die "curl not found"
command -v sha256sum >/dev/null || die "sha256sum not found"
command -v "$PY" >/dev/null || die "python interpreter '$PY' not found (set PY=/path/to/venv/bin/python)"
"$PY" -c 'import numpy, onnx, onnxsim' 2>/dev/null ||
  die "'$PY' lacks numpy/onnx/onnxsim. Create a venv: python3 -m venv V && V/bin/pip install numpy onnx onnxsim; then PY=V/bin/python $0"

work=$(mktemp -d "${TMPDIR:-/tmp}/fetch_ghibli.XXXXXX")
trap 'rm -rf "$work"' EXIT

echo "downloading ..."
curl -fL --retry 3 --progress-bar -A curl -o "$work/ghibli_c1.onnx" "$URL" || die "download failed: $URL"
got=$(sha_of "$work/ghibli_c1.onnx")
[ "$got" = "$ONNX_SHA256" ] ||
  die "sha256 mismatch for the downloaded ONNX (got $got, expected $ONNX_SHA256); nothing installed"
echo "sha256 ok: $ONNX_SHA256"

echo "converting ..."
mkdir "$work/out"
"$PY" "$HERE/agv3_to_ncnn.py" "$work/ghibli_c1.onnx" "$work/out/$STEM.ncnn" 512 >"$work/convert.log" 2>&1 || {
  cat "$work/convert.log" >&2
  die "conversion failed"
}
[ -s "$work/out/$STEM.ncnn.param" ] && [ -s "$work/out/$STEM.ncnn.bin" ] || die "converter wrote no output"
[ "$(head -n 1 "$work/out/$STEM.ncnn.param")" = 7767517 ] || die "converter output is not an ncnn param file"

if [ "$(sha_of "$work/out/$STEM.ncnn.param")" = "$PARAM_SHA256" ] &&
   [ "$(sha_of "$work/out/$STEM.ncnn.bin")" = "$BIN_SHA256" ]; then
  echo "conversion matches the reference (param $PARAM_SHA256)"
else
  echo "WARNING: converted files differ from the reference conversion (different onnx/onnxsim" >&2
  echo "         version?). They are installed anyway; check the picture before relying on them." >&2
fi

cat >"$work/out/$STEM.LICENCE.txt" <<EOF
$STEM.ncnn.param / $STEM.ncnn.bin
  ncnn conversion of AnimeGANv3_large_Ghibli_c1_e299.onnx (sha256 $ONNX_SHA256)
  from $URL
  made by anime-cam tools/convert/fetch_ghibli.sh

Licence: AnimeGANv3 licence (Asher Chan), non-commercial use only:
  "This repo is made freely available to academic and non-academic entities for
   non-commercial purposes such as academic research, teaching, scientific publications.
   Permission is granted to use the AnimeGANv3 given that you agree to my license terms.
   Regarding the request for commercial use, please contact us via email to help you
   obtain the authorization letter."
  https://github.com/TachibanaYoshino/AnimeGANv3#scroll-license

Not part of anime-cam; do not redistribute.
EOF

mkdir -p "$target"
for f in "$STEM.LICENCE.txt" "$STEM.ncnn.bin" "$STEM.ncnn.param"; do   # param last: it is what the app looks for
  cp "$work/out/$f" "$target/.$f.part"
  mv -f "$target/.$f.part" "$target/$f"
done
echo "installed:"
ls -l "$target/$STEM.ncnn.param" "$target/$STEM.ncnn.bin" "$target/$STEM.LICENCE.txt"
echo "note: anime-cam does not have a 'ghibli' style yet (see 'anime-cam --list-styles'), and it"
echo "      does not read $target; the converted files are for a later version."
