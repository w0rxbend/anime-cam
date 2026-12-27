# Licence texts

The licence texts of the third-party components that a released anime-cam binary contains. What
each one covers, and the terms of the embedded model weights, is in
[`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md). `scripts/package.sh` joins that file and
the texts here into `THIRD-PARTY-NOTICES.txt` in the tarball and appends them to the `.deb`
copyright file.

| File | Component |
|---|---|
| `ncnn-LICENSE.txt` | ncnn and the third-party code inside it |
| `glslang-LICENSE.txt` | glslang (bundled with ncnn) |
| `libjpeg-turbo-LICENSE.md`, `libjpeg-turbo-README.ijg` | libjpeg-turbo |
| `Apache-2.0.txt` | DCT-Net stylizer weights, PP-HumanSeg person-mask weights |
| `longpipe-WEIGHTS_LICENSE.txt` | Longpipe matting weights (`matting_large`) |
| `animegan2-pytorch-LICENSE.txt` | `face_paint_512_v2` weights |
