# Third-party notices

The anime-cam source code is MIT (see `LICENSE`). A released anime-cam binary also contains the
third-party libraries and model weights listed here, each under its own terms. The full licence
texts are in `licenses/`; `scripts/package.sh` joins this file and those texts into
`THIRD-PARTY-NOTICES.txt` in the release tarball and appends them to the `.deb` copyright file.

**The binary as a whole is not cleared for commercial use**, because the SCRFD face detector
weights embedded in it are published for non-commercial research purposes only (see below).

## Statically linked libraries

| Component | Licence | Text |
|---|---|---|
| [ncnn](https://github.com/Tencent/ncnn), Copyright (C) 2017 Tencent. All rights reserved. | BSD-3-Clause | `licenses/ncnn-LICENSE.txt` |
| Third-party code inside ncnn, as listed in its licence file: `neon_mathfun.h` / `sse_mathfun.h` (Julien Pommier) and `avx_mathfun.h` (Giovanni Garberoglio) under the zlib licence; squeezenet and `caffe.proto` under BSD-2-Clause; `android.toolchain.cmake` under BSD-3-Clause | zlib, BSD-2-Clause, BSD-3-Clause | `licenses/ncnn-LICENSE.txt` |
| [glslang](https://github.com/KhronosGroup/glslang) (the ncnn submodule), Copyright The Khronos Group Inc., LunarG, Google, 3Dlabs, NVIDIA, ARM and other contributors | BSD-3-Clause, BSD-2-Clause, MIT, Apache-2.0, and the other permissive terms listed in its licence file | `licenses/glslang-LICENSE.txt` |
| [libjpeg-turbo](https://libjpeg-turbo.org/) (the distribution's `libturbojpeg.a`; Ubuntu 22.04 for release builds) | IJG licence, Modified BSD-3-Clause, zlib | `licenses/libjpeg-turbo-LICENSE.md`, `licenses/libjpeg-turbo-README.ijg` |
| GCC runtime (`libstdc++`, `libgcc`), linked with `-static-libstdc++ -static-libgcc` | GPL-3.0-or-later with the GCC Runtime Library Exception 3.1, which permits distributing the linked binary under other terms | https://www.gnu.org/licenses/gcc-exception-3.1.html |

This software is based in part on the work of the Independent JPEG Group.

The binary links glibc dynamically and loads the system Vulkan loader (`libvulkan.so.1`) at run
time; neither is distributed with anime-cam.

## Embedded model weights

| Component | Licence | Text |
|---|---|---|
| DCT-Net stylizer weights (`dctnet_*`, six models) and the blend mask `dctnet_alpha_288.gray`: [menyifang/DCT-Net](https://github.com/menyifang/DCT-Net) (Men et al., SIGGRAPH 2022), published by DAMO Academy on ModelScope | Apache-2.0 | `licenses/Apache-2.0.txt` |
| `face_paint_512_v2` weights (style `paint`): [bryandlee/animegan2-pytorch](https://github.com/bryandlee/animegan2-pytorch), Copyright (c) 2021 Bryan Lee | MIT | `licenses/animegan2-pytorch-LICENSE.txt` |
| Longpipe matting weights (`matting_large`, the person matte behind `--backdrop`): [sb2702/longpipe](https://github.com/sb2702/longpipe), Copyright (c) 2026 Sam Bhattacharyya | MIT | `licenses/longpipe-WEIGHTS_LICENSE.txt` |
| PP-HumanSeg weights (`pphumanseg`, the person mask behind `--backdrop` on the CPU): [PaddleSeg](https://github.com/PaddlePaddle/PaddleSeg/tree/release/2.9/contrib/PP-HumanSeg), PaddlePaddle authors, ONNX from [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/human_segmentation_pphumanseg) | Apache-2.0 | `licenses/Apache-2.0.txt` |
| SCRFD face detector weights (`scrfd_2.5g_kps`): [InsightFace](https://github.com/deepinsight/insightface/tree/master/detection/scrfd), ncnn files from [nihui/ncnn-android-scrfd](https://github.com/nihui/ncnn-android-scrfd) | InsightFace model zoo terms: **non-commercial research purposes only** | https://github.com/deepinsight/insightface/blob/master/model_zoo/README.md |

### DCT-Net (Apache-2.0, section 4)

- A copy of the Apache License 2.0 is distributed with every release (`licenses/Apache-2.0.txt`).
- The files are modified: the upstream TensorFlow graphs (`cartoon_*.pb`) were converted to the
  ncnn format with half-float kernels by `tools/convert/pb2ncnn.py`, and the upstream `alpha.jpg`
  was resized to 288x288 and stored as raw 8-bit gray by `tools/convert/make_alpha.py`. The
  upstream files and their checksums are listed in `models/README.md`.
- Upstream ships no `NOTICE` file (neither the GitHub repository nor the ModelScope model
  repositories), so there are no additional attribution notices to reproduce.

### Longpipe matting weights (MIT)

The file is modified: the upstream ONNX export `large/matting_landscape.onnx` was simplified and
converted to the ncnn format with half-float kernels by `tools/convert/convert_matting.py`. The
copyright and permission notice travels with every release as
`licenses/longpipe-WEIGHTS_LICENSE.txt` (a verbatim copy of the repository's `WEIGHTS_LICENSE`).

### PP-HumanSeg (Apache-2.0, section 4)

The file is modified: the ONNX model published by OpenCV Zoo was converted to the ncnn format. The
Apache License 2.0 text is the one already distributed for DCT-Net.

### SCRFD / InsightFace

The InsightFace code is MIT, but the pretrained models are not. The InsightFace model zoo states
that its models are available for non-commercial research purposes only. The detector is embedded
in every anime-cam binary and is needed by every face style, so a stock anime-cam binary must not
be used commercially. Commercial use needs either a licence from InsightFace or a build with a
different face detector.

## Provenance of the licence texts

The ncnn and glslang texts were copied from the ncnn commit pinned in `CMakeLists.txt`
(`ANIMECAM_NCNN_COMMIT`, with its glslang submodule), the libjpeg-turbo texts from a libjpeg-turbo
installation, `longpipe-WEIGHTS_LICENSE.txt` from the main branch of the Longpipe repository, and
`Apache-2.0.txt` from the SPDX licence list. Update them when the pinned
versions change. Provenance and checksums of the model files are in `models/README.md`.
