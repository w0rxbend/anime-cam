# Models

Everything here is loaded by ncnn. A model is the pair `<stem>.ncnn.param` + `<stem>.ncnn.bin`;
the build embeds the stems listed in `ANIMECAM_EMBED_MODEL_NAMES` (top-level `CMakeLists.txt`)
into the binary. `SHA256SUMS` lists the checksum of every shipped file (`sha256sum -c SHA256SUMS`
in this directory).

The anime-cam source code is MIT. **The model weights are not**: each keeps the terms of its
authors, listed below. In particular the SCRFD face detector is limited to non-commercial
research use, and it is embedded in every binary.

## Licences and provenance

| Files | Upstream | Licence |
|---|---|---|
| `dctnet_*` (10 models) and `dctnet_alpha_288.gray` | [DCT-Net](https://github.com/menyifang/DCT-Net) (Men et al., SIGGRAPH 2022), weights published by DAMO Academy on ModelScope: `damo/cv_unet_person-image-cartoon*_compound-models` | Apache-2.0 (the GitHub repository and all seven ModelScope model cards declare it) |
| `face_paint_512_v2` | [bryandlee/animegan2-pytorch](https://github.com/bryandlee/animegan2-pytorch), `weights/face_paint_512_v2.pt` | MIT (repository licence, Copyright (c) 2021 Bryan Lee) |
| `scrfd_2.5g_kps`, `scrfd_10g_kps` | [InsightFace SCRFD](https://github.com/deepinsight/insightface/tree/master/detection/scrfd), ncnn files from [nihui/ncnn-android-scrfd](https://github.com/nihui/ncnn-android-scrfd) (same files as the sibling obs-smartcam project) | InsightFace code is MIT, but its [model zoo](https://github.com/deepinsight/insightface/blob/master/model_zoo/README.md) makes the pretrained models available **for non-commercial research purposes only**. A binary that embeds them is not cleared for commercial use. |
| `agv3_ghibli_c1` (style `ghibli`; **not in this directory, not embedded**, see [below](#optional-external-model-not-in-this-directory)) | [TachibanaYoshino/AnimeGANv3](https://github.com/TachibanaYoshino/AnimeGANv3), large Ghibli_c1 e299 by Asher Chan | [AnimeGANv3 licence](https://github.com/TachibanaYoshino/AnimeGANv3#scroll-license): **non-commercial use only**; commercial use needs the author's written authorisation. Not redistributed by this project: each user downloads it from the author's release. |
| `test.jpg` | test image shared with obs-smartcam (one frontal face, 640x427) | used by tests and by `tools/convert/parity.py` only |

## Stylizer models

ModelScope download URL pattern:
`https://modelscope.cn/api/v1/models/damo/<repo>/repo?Revision=master&FilePath=<file>`
with `<repo>` = `cv_unet_person-image-cartoon` + the suffix in the table.

| Stem | Style (`--style`) | Role | Upstream repo suffix / file | Upstream sha256 | `.bin` bytes | `.bin` sha256 |
|---|---|---|---|---|---|---|
| `dctnet_anime_h` | `anime` | head | `_compound-models` / `cartoon_anime_h.pb` | `338e7bf7ab4014ba9da864c2dda104f26d8af6c7f468038782d92ccc8e2dedda` | 2939036 | `61720ba158ca1eb677e17d744c98be4dc9c33af2e11ce0c1f45900ebdc334dcd` |
| `dctnet_anime_bg` | `anime` | background | `_compound-models` / `cartoon_anime_bg.pb` | `71efec51b4566cce3a3123822fb4e17794ad062c3e324b33f2a65df850c037ad` | 2939036 | `8d420334b8b00fc1e2c388f6f3837b065fc7d9cc4cbc8b94fe6a12e8df55b8f4` |
| `dctnet_3d_h` | `3d` | head | `-3d_compound-models` / `cartoon_h.pb` | `bca966dded317de32b6870b758fd01c6ab8f6ab76a285149fbf450a71624fe80` | 2939036 | `ade1094b6119779ff414c1f9132c93ec5881f827db0337b556a78a2a059f0387` |
| `dctnet_handdrawn_h` | `handdrawn` | head | `-handdrawn_compound-models` / `cartoon_h.pb` | `b5c8c54cfc96420feacdde140c7c81c3b8e6612162d58bc70a6fd4d35b340ce2` | 2939036 | `ff4ae426bac8caa5049019cd100276b2db8a6b8b765cb8bfec757b4633bd688a` |
| `dctnet_handdrawn_bg` | `handdrawn` | background | `-handdrawn_compound-models` / `cartoon_bg.pb` | `fc1553a316698b1e7fa85a286bd2994e29ae8ece233004cb42192b5b17accc64` | 2939036 | `b43b328fffcef9e7c846378488d40a08c238bcdb344e8083a9e851a83e98c567` |
| `dctnet_sketch_h` | `sketch` | head | `-sketch_compound-models` / `cartoon_h.pb` | `a6acab53c080318a6c8f0571e8db0f7922ad6bd84005ae30115a4dc6c89ed90f` | 2939036 | `6804688b59e7d025f2c5681d7017d78baef27684659f6221fb0b364c42d20392` |
| `dctnet_artstyle_h` | `artstyle` | head | `-artstyle_compound-models` / `cartoon_h.pb` | `34ceb2100f1fcb665afa9af44d2bd49f280a4a031fc74681370303e61993bec9` | 2939036 | `20d43b7cdc8e7a46c7636874cd50a75ab574eaafa536c24ce07176487de3a47e` |
| `dctnet_design_h` | `design` | head | `-sd-design_compound-models` / `cartoon_h.pb` | `a9f0ebcdce3152429b1169d3c5501ffd8b3ab7614622a5f420620056fb50f1cf` | 2939036 | `830f8dc77032ab7c486138aa9a581715bc1f0211590d2e7d72c4ebbdd4119886` |
| `dctnet_design_bg` | `design` | background | `-sd-design_compound-models` / `cartoon_bg.pb` | `45f2fcb2421d9f288c53e7bba21c7d6e14adfc077ea36295da7fbeb5d7bb1c7a` | 2939036 | `d6ec404c2ef296c8c114d8c2378a16eff124680d7885ebea4e815f8b66bc1ec8` |
| `dctnet_illustration_h` | `illustration` | head | `-sd-illustration_compound-models` / `cartoon_h.pb` | `17e2103006c5fb289ce4e109c255f588a1ae19645cc459fa31474586fb8084a6` | 2939036 | `2633c59636ad15127bb2007e1d2bec0ce5889a7c065f49bb2bd1bf2402e15768` |
| `face_paint_512_v2` | `paint` | head | `github.com/bryandlee/animegan2-pytorch/raw/main/weights/face_paint_512_v2.pt` | `06b88a204eb230889444ad868ee5608f4fce5d4ff7b7738acaa4209c2b8fdca7` | 4313572 | `bf884c185ec70827fbf43e85fb7b3a8076bb7255af826976d2c10eeefd5c1aae` |

The upstream checksums are the ones `tools/convert/download.sh` verifies.

- All ten `dctnet_*.ncnn.param` files are the same file (6732 bytes, sha256
  `a14ff35a9961998c5ca1f4c8df462bddba46141e269eb685dd09e55cee83243f`): every DCT-Net model is one
  architecture and only the weights differ. `face_paint_512_v2.ncnn.param` is 8299 bytes, sha256
  `1ee250606d098b2356281e723d050c010c001096d0919b35529b53217eba6f3c`.
- Styles `3d`, `sketch`, `artstyle` and `illustration` have no separate background file: upstream
  does ship a `cartoon_bg.pb` for them, but it is byte-identical to `cartoon_h.pb`. Their
  background is still stylized: the head model is run a second time on the downscaled full frame
  (`--list-styles` shows `background model: yes`). Only `paint` has no background model at all
  and keeps the camera image.
- In the anime repository `cartoon_h.pb` is byte-identical to `cartoon_anime_h.pb`.

### DCT-Net conventions (`dctnet_*_h`, `dctnet_*_bg`)

| | |
|---|---|
| Input blob `in0` | 3 x H x W planar, **BGR**, raw 0..255 float. No normalisation by the caller: `x/127.5 - 1` is inside the graph. H and W must be multiples of 4; the size is dynamic. |
| Output blob `out0` | 3 x H x W planar, BGR, float 0..255 (guided filter, clip and rescale are inside the graph). Convert to 8 bit by **truncation**, as the official code does. |
| Head model input | The official aligned crop, **288 x 288**: `warp_and_crop_face` with ratio 0.75 and the `default_square` reference points, bilinear, white border. In 288 space the five reference points are (111.78,137.63) (179.74,137.25) (145.98,176.28) (118.06,216.06) (174.34,215.75). The matrix is the inverse of a least-squares similarity fit reference -> landmarks, not a forward fit. `tools/convert/align.py` (`dctnet_crop`, `dctnet_matrix`) is the reference implementation. Larger crops run but look worse: the style is tied to this face scale. |
| Background model input | The whole frame, downscaled (640x360 is the intended working size); the output is upscaled bilinearly. |
| Head blend | `res = m*head + (1-m)*base`, `m = dctnet_alpha_288.gray / 255`, with the head output and the mask both inverse-warped into the frame (bilinear, border 0). `base` is the background-model output, or the original frame. |
| Layers | 63, all with a Vulkan implementation (Convolution, DeconvolutionDepthWise, Padding, Pooling, BinaryOp, UnaryOp, Clip, Split). |

`dctnet_alpha_288.gray` is the official `alpha.jpg` (320x320, upstream sha256 `cfde5c765d2ade4a4e968bbe4149682c2557d5e84f5ae48e9e20f48499faac2e`)
resized to 288x288 with `INTER_AREA` and converted to gray, exactly as `cartoonize.py` does:
82944 bytes, one byte per pixel, row-major, no header, sha256
`53cd997fa6674a2ace09a62f6da230014c8689f793b4b025104c99ba2095255b`.

### face_paint_512_v2 conventions

| | |
|---|---|
| Input blob `in0` | 3 x H x W planar, **RGB**, `x/127.5 - 1`. H and W multiples of 4; the size is dynamic (two `Interp` x2 layers with `align_corner=1`, no size constants). |
| Output blob `out0` | 3 x H x W planar, RGB in [-1, 1]; pixel = `(y + 1) * 127.5`. |
| Input crop | FFHQ 5-point template (`tools/convert/align.py`, `ffhq_crop`) at 384 x 384, scale 1.0. |
| Blend | No upstream mask: an analytic feathered ellipse (`align.ellipse_mask`). |

### Weight storage and parity

The `.bin` files store convolution kernels as half floats (ncnn tag `0x01306B47`); biases stay
float32. That halves the DCT-Net files from 5871836 to 2939036 bytes
(face_paint: 8574308 to 4313572). ncnn expands the kernels to float32 when it loads the model.

Measured with ncnn at the pinned commit (`404c75f8`) on an RX 580 (RADV), 7 test faces, pixel scale
0..255. "fp32 file" is the same conversion with float32 kernels; "reference" is TensorFlow 2.22
running the upstream `.pb` (DCT-Net) or PyTorch 2.16 running the upstream `.pt` (face_paint).
Head models on the 288 crop, background models at 640x360, face_paint at 384. Each cell is
max / mean absolute difference.

| Stem | CPU: shipped vs fp32 file | Vulkan fp16: shipped vs fp32 file | Vulkan fp16: shipped vs reference | Vulkan fp16: fp32 file vs reference |
|---|---|---|---|---|
| `dctnet_anime_h` | 0.41 / 0.019 | 2.44 / 0.062 | 2.17 / 0.078 | 2.17 / 0.070 |
| `dctnet_anime_bg` | 0.51 / 0.019 | 2.50 / 0.039 | 1.62 / 0.058 | 1.77 / 0.054 |
| `dctnet_3d_h` | 0.85 / 0.017 | 3.75 / 0.055 | 2.34 / 0.065 | 5.83 / 0.063 |
| `dctnet_handdrawn_h` | 1.18 / 0.031 | 2.75 / 0.078 | 4.04 / 0.092 | 3.65 / 0.091 |
| `dctnet_handdrawn_bg` | 0.22 / 0.014 | 1.13 / 0.044 | 2.13 / 0.057 | 2.20 / 0.056 |
| `dctnet_sketch_h` | 0.23 / 0.020 | 1.50 / 0.067 | 3.17 / 0.104 | 3.17 / 0.104 |
| `dctnet_artstyle_h` | 0.25 / 0.012 | 1.81 / 0.049 | 1.72 / 0.060 | 1.84 / 0.061 |
| `dctnet_design_h` | 0.74 / 0.015 | 9.00 / 0.055 | 7.89 / 0.061 | 3.54 / 0.061 |
| `dctnet_design_bg` | 0.41 / 0.014 | 1.25 / 0.037 | 2.28 / 0.047 | 2.78 / 0.046 |
| `dctnet_illustration_h` | 0.76 / 0.029 | 3.00 / 0.080 | 3.20 / 0.091 | 2.76 / 0.089 |
| `face_paint_512_v2` | 0.70 / 0.012 | 1.95 / 0.029 | 2.17 / 0.037 | 2.69 / 0.037 |

Reading the table:

- The half-float kernels cost at most 0.031 / 255 mean on the CPU and Vulkan fp32 paths. There the
  fp32 file matches the reference to 0.004 max for DCT-Net and 0.19 max (0.015 mean) for
  face_paint. All outputs are finite.
- On the Vulkan fp16 path, which is what the application uses on the GPU, the error against the
  reference is the same for the shipped file and for the fp32 file (means within 0.01 of each
  other): it comes from half-float activations, not from the stored kernels. The maxima are
  isolated pixels where the guided filter amplifies a rounding step; the worst case is
  `dctnet_design_h`: on the face with the 9.0 maximum, 31 of 248832 output values differ by more
  than 2 between the two files.
- Every model stays far below the 2 / 255 mean limit, so all eleven ship with half-float kernels.

## Face detector

| Stem | Use | `.bin` bytes | `.bin` sha256 | `.param` sha256 |
|---|---|---|---|---|
| `scrfd_2.5g_kps` | default detector, embedded | 1640500 | `b76dfa38cafe3d9c9581fbfa284c6de58b08090aceee4cc21b3dd38fcf3f3f74` | `119a1a4ec81631646b67e0023c709006f44077726f86f4ddf20658465d5a578f` |
| `scrfd_10g_kps` | larger, more accurate alternative; in the tree, not embedded by default | 8461336 | `39ff61a8b996b0ceae9746aed97904c3955398b8fcd80084c4d952f7c9adc0c2` | `1c950b7ef2e83e3fb5644f64350176a7d0032bb73fb34bf3e9391ef6cf0905ca` |

Input blob `input.1`: 3 x H x W planar RGB, `(x - 127.5) / 128`, the frame resized so its long side
is the target size and zero-padded to a multiple of 32. Outputs per stride 8 / 16 / 32:
`score_<s>`, `bbox_<s>`, `kps_<s>` (2 anchors per cell; boxes are distances and keypoints are
offsets, both in units of the stride). The five keypoints are left eye, right eye, nose, left
mouth corner, right mouth corner, where "left" is the left side of the image.

## Rebuilding the stylizer models

```
PY=/path/to/python tools/convert/convert_all.sh             # download, convert, compare with SHA256SUMS
PY=... PARITY=1 REFERENCE=1 tools/convert/convert_all.sh    # also the columns of the parity table above
```

The script writes straight into `models/` (set `OUT=<dir>` to convert somewhere else), so the
shipped files are replaced before anything is checked; `git status` / `SHA256SUMS` tell whether the
result differs. `PARITY=1` compares the freshly converted fp16 files with an fp32 conversion of
the same upstream weights (and, with `REFERENCE=1`, with TensorFlow / PyTorch). It does not
compare against the previously shipped files. The table above was measured on a private set of
7 faces that is not in the repository; the bundled `tools/convert/testset.json` holds one face
(`models/test.jpg`), so the numbers it gives are of the same kind but not the same. Pass
`TESTSET=<json>` to use your own landmark set.

`tools/convert/convert_all.sh` documents the Python packages. The upstream `.pb` / `.pt` files go
to a work directory (`build-convert/` by default, git-ignored) and are never committed. The
DCT-Net conversion (`pb2ncnn.py`) needs only numpy and is byte-reproducible. The face_paint
conversion goes through torch, ONNX and pnnx, and the alpha mask through OpenCV's JPEG decoder, so
those two files are reproducible only with the package versions named in the script.

## Optional external model (not in this directory)

`agv3_ghibli_c1` (style `ghibli`) is AnimeGANv3 large Ghibli_c1 (e299) by Asher Chan, from
[TachibanaYoshino/AnimeGANv3](https://github.com/TachibanaYoshino/AnimeGANv3). Its licence allows
non-commercial use only ("academic research, teaching, scientific publications"; commercial use
needs an authorisation letter from the author), so it is neither committed here nor embedded in
the binary, and it is not part of any release asset. Do not redistribute the converted files.

`tools/convert/fetch_ghibli.sh` shows the licence and asks for confirmation, then downloads and
converts the model on the user's machine:

| | |
|---|---|
| Upstream file | `AnimeGANv3_large_Ghibli_c1_e299.onnx` from the `1.0` release of [TachibanaYoshino/AnimeGANv3_Portrait_Inference](https://github.com/TachibanaYoshino/AnimeGANv3_Portrait_Inference/releases/tag/1.0), sha256 `ad950eabe2a556424b1cacf0f4b7847777ea44033482e673771da878054c1e37` |
| Converter | `tools/convert/agv3_to_ncnn.py` (needs numpy, onnx, onnxsim; no ncnn) |
| Installed files | `agv3_ghibli_c1.ncnn.param`, `agv3_ghibli_c1.ncnn.bin`, `agv3_ghibli_c1.LICENCE.txt` in `${XDG_DATA_HOME:-~/.local/share}/anime-cam/models`, or the directory given as argument |
| Reference conversion | `.param` sha256 `c54d757dd40a45e93551741d740d65e34b6f4f2a78654d566a771b850ee15428`, `.bin` sha256 `f455f0e3622666b3858a2f31b8584003967a16fa7aebd4fc437aff853ded3470`. Other onnx / onnxsim versions may produce different but equivalent files; the script warns and installs them anyway |
| Input blob `in0` | 3 x H x W planar, **RGB**, `x/127.5 - 1`. H and W must be multiples of 8; the size is dynamic. anime-cam feeds the whole frame scaled to 512 px wide by default |
| Output blob `out0` | 3 x H x W planar, RGB in [-1, 1]; pixel = `(y + 1) * 127.5` |

The binary looks for the two model files in `--models-dir`, `$ANIME_CAM_MODELS`,
`${XDG_DATA_HOME:-~/.local/share}/anime-cam/models`, `<dir>/anime-cam/models` for each entry of
`${XDG_DATA_DIRS:-/usr/local/share:/usr/share}` and `<binary dir>/../share/anime-cam/models`.
`anime-cam --list-styles` reports `external: installed (<dir>)` or `external: not installed`.
