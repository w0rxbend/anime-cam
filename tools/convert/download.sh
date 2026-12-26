#!/usr/bin/env bash
# Download the upstream weights and verify their sha256. Nothing here is committed to the
# repository: the files land in <dl_dir> (convert_all.sh uses its work directory).
#
#   DCT-Net   (Apache-2.0)  frozen TF graphs + alpha.jpg from ModelScope, damo/cv_unet_person-image-cartoon*
#   AnimeGANv2 (MIT)        face_paint_512_v2.pt from github.com/bryandlee/animegan2-pytorch
#
# usage: download.sh <dl_dir>
set -euo pipefail
DL=${1:?usage: download.sh <dl_dir>}
mkdir -p "$DL"

fetch() { # url out sha256
  local url=$1 out=$2 sha=$3
  mkdir -p "$(dirname "$out")"
  if [ ! -f "$out" ] || [ "$(sha256sum "$out" | cut -d' ' -f1)" != "$sha" ]; then
    curl -fsSL --retry 3 -A curl -o "$out.part" "$url"
    mv "$out.part" "$out"
  fi
  echo "$sha  $out" | sha256sum -c -
}

modelscope() { # dir repo file sha256
  fetch "https://modelscope.cn/api/v1/models/damo/$2/repo?Revision=master&FilePath=$3" "$DL/dctnet/$1/$3" "$4"
}

P=cv_unet_person-image-cartoon
# Upstream facts worth knowing:
#   * anime repo: cartoon_h.pb == cartoon_anime_h.pb and cartoon_bg.pb == cartoon_anime_bg.pb (same sha256).
#   * 3d / sketch / artstyle / sd-illustration: cartoon_bg.pb is byte-identical to cartoon_h.pb, i.e. those
#     styles have no distinct background model. Only anime, handdrawn and sd-design do.
#   * alpha.jpg (head blend mask, 320x320 gray) is the same file in every repo.
modelscope anime           ${P}_compound-models                 cartoon_anime_h.pb  338e7bf7ab4014ba9da864c2dda104f26d8af6c7f468038782d92ccc8e2dedda
modelscope anime           ${P}_compound-models                 cartoon_anime_bg.pb 71efec51b4566cce3a3123822fb4e17794ad062c3e324b33f2a65df850c037ad
modelscope anime           ${P}_compound-models                 alpha.jpg           cfde5c765d2ade4a4e968bbe4149682c2557d5e84f5ae48e9e20f48499faac2e
modelscope 3d              ${P}-3d_compound-models              cartoon_h.pb        bca966dded317de32b6870b758fd01c6ab8f6ab76a285149fbf450a71624fe80
modelscope handdrawn       ${P}-handdrawn_compound-models       cartoon_h.pb        b5c8c54cfc96420feacdde140c7c81c3b8e6612162d58bc70a6fd4d35b340ce2
modelscope handdrawn       ${P}-handdrawn_compound-models       cartoon_bg.pb       fc1553a316698b1e7fa85a286bd2994e29ae8ece233004cb42192b5b17accc64
modelscope sketch          ${P}-sketch_compound-models          cartoon_h.pb        a6acab53c080318a6c8f0571e8db0f7922ad6bd84005ae30115a4dc6c89ed90f
modelscope artstyle        ${P}-artstyle_compound-models        cartoon_h.pb        34ceb2100f1fcb665afa9af44d2bd49f280a4a031fc74681370303e61993bec9
modelscope sd-design       ${P}-sd-design_compound-models       cartoon_h.pb        a9f0ebcdce3152429b1169d3c5501ffd8b3ab7614622a5f420620056fb50f1cf
modelscope sd-design       ${P}-sd-design_compound-models       cartoon_bg.pb       45f2fcb2421d9f288c53e7bba21c7d6e14adfc077ea36295da7fbeb5d7bb1c7a
modelscope sd-illustration ${P}-sd-illustration_compound-models cartoon_h.pb        17e2103006c5fb289ce4e109c255f588a1ae19645cc459fa31474586fb8084a6

fetch https://github.com/bryandlee/animegan2-pytorch/raw/main/weights/face_paint_512_v2.pt \
      "$DL/facepaint/face_paint_512_v2.pt" 06b88a204eb230889444ad868ee5608f4fce5d4ff7b7738acaa4209c2b8fdca7
