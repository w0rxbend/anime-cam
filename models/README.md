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
| `dctnet_*` (6 models) and `dctnet_alpha_288.gray` | [DCT-Net](https://github.com/menyifang/DCT-Net) (Men et al., SIGGRAPH 2022), weights published by DAMO Academy on ModelScope: `damo/cv_unet_person-image-cartoon*_compound-models` | Apache-2.0 (the GitHub repository and all five ModelScope model cards declare it) |
| `face_paint_512_v2` | [bryandlee/animegan2-pytorch](https://github.com/bryandlee/animegan2-pytorch), `weights/face_paint_512_v2.pt` | MIT (repository licence, Copyright (c) 2021 Bryan Lee) |
| `scrfd_2.5g_kps`, `scrfd_10g_kps` | [InsightFace SCRFD](https://github.com/deepinsight/insightface/tree/master/detection/scrfd), ncnn files from [nihui/ncnn-android-scrfd](https://github.com/nihui/ncnn-android-scrfd) (same files as the sibling obs-smartcam project) | InsightFace code is MIT, but its [model zoo](https://github.com/deepinsight/insightface/blob/master/model_zoo/README.md) makes the pretrained models available **for non-commercial research purposes only**. A binary that embeds them is not cleared for commercial use. |
| `matting_large` (person matte for `--backdrop`, the default on the GPU) | [Longpipe](https://github.com/sb2702/longpipe), an open-source browser video-effects SDK: official ONNX export `large/matting_landscape.onnx` from `https://cdn.longpipe.dev/models/v/0.0.5/onnx/` (checkpoint `20260709-001-large-hr-d-face`), converted by `tools/convert/convert_matting.py` | MIT, Copyright (c) 2026 Sam Bhattacharyya (`licenses/longpipe-WEIGHTS_LICENSE.txt`). The licence file names the SDK's `.bin` weight files "and any copies or derivatives thereof"; that the ONNX exports are covered as well is stated in the project's documentation, not in the licence file itself. |
| `pphumanseg` (person mask for `--backdrop`, the default with `--cpu`) | [PP-HumanSeg](https://github.com/PaddlePaddle/PaddleSeg/tree/release/2.9/contrib/PP-HumanSeg) (PaddleSeg, PaddlePaddle authors), ONNX from [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/human_segmentation_pphumanseg) `human_segmentation_pphumanseg`, converted to ncnn (same files as the sibling obs-smartcam project) | Apache-2.0 |
| `test.jpg` | test image shared with obs-smartcam (one frontal face, 640x427) | used by tests and by `tools/convert/parity.py` only |

## Stylizer models

ModelScope download URL pattern:
`https://modelscope.cn/api/v1/models/damo/<repo>/repo?Revision=master&FilePath=<file>`
with `<repo>` = `cv_unet_person-image-cartoon` + the suffix in the table.

| Stem | Style (`--style`) | Role | Upstream repo suffix / file | Upstream sha256 | `.bin` bytes | `.bin` sha256 |
|---|---|---|---|---|---|---|
| `dctnet_3d_h` | `3d` | head | `-3d_compound-models` / `cartoon_h.pb` | `bca966dded317de32b6870b758fd01c6ab8f6ab76a285149fbf450a71624fe80` | 2939036 | `ade1094b6119779ff414c1f9132c93ec5881f827db0337b556a78a2a059f0387` |
| `dctnet_handdrawn_h` | `handdrawn` | head | `-handdrawn_compound-models` / `cartoon_h.pb` | `b5c8c54cfc96420feacdde140c7c81c3b8e6612162d58bc70a6fd4d35b340ce2` | 2939036 | `ff4ae426bac8caa5049019cd100276b2db8a6b8b765cb8bfec757b4633bd688a` |
| `dctnet_handdrawn_bg` | `handdrawn` | background | `-handdrawn_compound-models` / `cartoon_bg.pb` | `fc1553a316698b1e7fa85a286bd2994e29ae8ece233004cb42192b5b17accc64` | 2939036 | `b43b328fffcef9e7c846378488d40a08c238bcdb344e8083a9e851a83e98c567` |
| `dctnet_sketch_h` | `sketch` | head | `-sketch_compound-models` / `cartoon_h.pb` | `a6acab53c080318a6c8f0571e8db0f7922ad6bd84005ae30115a4dc6c89ed90f` | 2939036 | `6804688b59e7d025f2c5681d7017d78baef27684659f6221fb0b364c42d20392` |
| `dctnet_artstyle_h` | `artstyle` | head | `-artstyle_compound-models` / `cartoon_h.pb` | `34ceb2100f1fcb665afa9af44d2bd49f280a4a031fc74681370303e61993bec9` | 2939036 | `20d43b7cdc8e7a46c7636874cd50a75ab574eaafa536c24ce07176487de3a47e` |
| `dctnet_illustration_h` | `illustration` | head | `-sd-illustration_compound-models` / `cartoon_h.pb` | `17e2103006c5fb289ce4e109c255f588a1ae19645cc459fa31474586fb8084a6` | 2939036 | `2633c59636ad15127bb2007e1d2bec0ce5889a7c065f49bb2bd1bf2402e15768` |
| `face_paint_512_v2` | `paint` | head | `github.com/bryandlee/animegan2-pytorch/raw/main/weights/face_paint_512_v2.pt` | `06b88a204eb230889444ad868ee5608f4fce5d4ff7b7738acaa4209c2b8fdca7` | 4313572 | `bf884c185ec70827fbf43e85fb7b3a8076bb7255af826976d2c10eeefd5c1aae` |

The upstream checksums are the ones `tools/convert/download.sh` verifies.

- All six `dctnet_*.ncnn.param` files are the same file (6732 bytes, sha256
  `a14ff35a9961998c5ca1f4c8df462bddba46141e269eb685dd09e55cee83243f`): every DCT-Net model is one
  architecture and only the weights differ. `face_paint_512_v2.ncnn.param` is 8299 bytes, sha256
  `1ee250606d098b2356281e723d050c010c001096d0919b35529b53217eba6f3c`.
- Styles `3d`, `sketch`, `artstyle` and `illustration` have no separate background file: upstream
  does ship a `cartoon_bg.pb` for them, but it is byte-identical to `cartoon_h.pb`. Their
  background is still stylized: the head model is run a second time on the downscaled full frame
  (`--list-styles` shows `background model: yes`). Only `paint` has no background model at all
  and keeps the camera image.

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
| `dctnet_3d_h` | 0.85 / 0.017 | 3.75 / 0.055 | 2.34 / 0.065 | 5.83 / 0.063 |
| `dctnet_handdrawn_h` | 1.18 / 0.031 | 2.75 / 0.078 | 4.04 / 0.092 | 3.65 / 0.091 |
| `dctnet_handdrawn_bg` | 0.22 / 0.014 | 1.13 / 0.044 | 2.13 / 0.057 | 2.20 / 0.056 |
| `dctnet_sketch_h` | 0.23 / 0.020 | 1.50 / 0.067 | 3.17 / 0.104 | 3.17 / 0.104 |
| `dctnet_artstyle_h` | 0.25 / 0.012 | 1.81 / 0.049 | 1.72 / 0.060 | 1.84 / 0.061 |
| `dctnet_illustration_h` | 0.76 / 0.029 | 3.00 / 0.080 | 3.20 / 0.091 | 2.76 / 0.089 |
| `face_paint_512_v2` | 0.70 / 0.012 | 1.95 / 0.029 | 2.17 / 0.037 | 2.69 / 0.037 |

Reading the table:

- The half-float kernels cost at most 0.031 / 255 mean on the CPU and Vulkan fp32 paths. There the
  fp32 file matches the reference to 0.004 max for DCT-Net and 0.19 max (0.015 mean) for
  face_paint. All outputs are finite.
- On the Vulkan fp16 path, which is what the application uses on the GPU, the error against the
  reference is the same for the shipped file and for the fp32 file (means within 0.01 of each
  other): it comes from half-float activations, not from the stored kernels. The maxima are
  isolated pixels where the guided filter amplifies a rounding step.
- Every model stays far below the 2 / 255 mean limit, so all seven ship with half-float kernels.

## Person segmentation (virtual background)

`--backdrop` needs to know which pixels are the person. Two networks are embedded;
`--matting-model auto` (the default) takes `matting_large` on the GPU and `pphumanseg` with
`--cpu` or when Vulkan is not usable.

| Stem | `.bin` bytes | `.bin` sha256 | `.param` sha256 |
|---|---|---|---|
| `matting_large` | 7476800 | `a106f4fb684ac50371a46d0e77c4af6032233c27ffe728e9456f810f8fb86e61` | `58c6b51bb6eb6a35cf422e63bc4e52efed583d3761b4004d12a40b846fd1ba9a` |
| `pphumanseg` | 3165360 | `7e243c6ba737779716b1c98ec2892197657a6bb2d5de34edfdc1fedcf0ce8231` | `2f9f4e6aab77d2bdc98c733c1e1816d23edee2e7f36929d585dfe71dbb21cf60` |

| | `matting_large` | `pphumanseg` |
|---|---|---|
| Input blob `in0` | 3 x 400 x 640 planar RGB, `x / 255`. The size is fixed (the `Interp` layers carry their target sizes); the whole frame is stretched to 640x400, no letterbox | 3 x 192 x 192 planar RGB, `(x - 127.5) / 127.5`, the whole frame stretched |
| Output blob `out0` | 1 x 400 x 640 alpha, 0..1 (the sigmoid is inside the graph): a soft matte, used as it is | 2 x 192 x 192 logits; person probability = softmax channel 1, then tightened (0.2..0.8 -> 0..1) and brought to frame size by a guided filter on the frame's luma |
| Memory | none: the GRU state of the upstream graph is baked in as zeros, so each frame is judged alone | none |
| Over time | the application smooths the alpha with a motion-aware moving average | same |
| Cost at 1280x720 on an RX 580 (Vulkan fp16) / on 4 CPU threads | about 6-9 ms / 36-51 ms | about 6 ms (+ 2 ms upsampling) / 12 ms |

`matting_large` is the upstream file converted with onnxsim + pnnx and half-float kernels
(upstream ONNX: 14209298 bytes, sha256
`2dab0b195cd712477a1549d38465e28dcca4ad05efe407c9406f08caa6c6e4da`); against onnxruntime the
shipped file differs by at most 0.018 (mean 0.00007) on the Vulkan fp16 path. Rebuild it with
`tools/convert/convert_matting.py --tier large --check` (needs numpy, onnx, onnxsim, pnnx; `--check`
also onnxruntime and ncnn). Upstream's `medium` tier is not used: it marks a black frame as 76 %
person. The training data named by upstream (P3M-10k, AISegment, COCO, OpenImages, synthetic
pictures, consented webcam video, BiRefNet pseudo-labels) is its own statement and was not audited
here.

Neither network is reliable with nobody in the picture: both can mark a poster, a flag or a
picture-in-picture as a person.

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
