#!/usr/bin/env python3
"""Person matting model: download the official ONNX export, verify it, convert it to ncnn.

  upstream ONNX (cdn.longpipe.dev, MIT weights)  --sha256-->  onnxsim  -->  pnnx (fp16 weights)
  -->  <out>/matting_<tier>.ncnn.param + <out>/matting_<tier>.ncnn.bin

The shipped model is tier `large` (models/matting_large.ncnn.*). The other tiers convert the same
way and were measured too (see models/README.md), but are not shipped.

Upstream: Longpipe, an open-source browser video-effects SDK (https://github.com/sb2702/longpipe).
Its trained weights are MIT licensed, Copyright (c) 2026 Sam Bhattacharyya (WEIGHTS_LICENSE in
that repository; a copy is in licenses/longpipe-WEIGHTS_LICENSE.txt). The ONNX files are the
project's own exports, listed with shapes and checksums in
https://cdn.longpipe.dev/models/v/0.0.5/onnx/manifest.json ; the sha256 values below are the ones
from that manifest.

Conventions of the converted model (all tiers):
  input  blob `in0`   3 x H x W planar, RGB, float 0..1 (pixel / 255, no mean/std). Fixed size:
                      the frame is resized (stretched, bilinear) to W x H; the Interp layers have
                      the sizes baked in, so no other input size works.
  output blob `out0`  1 x H x W, alpha 0..1 (sigmoid inside the graph), 1 = person.
  tier    W x H      upstream file
  small   384 x 224  small/matting_landscape.onnx
  medium  512 x 320  medium/matting_landscape.onnx
  large   640 x 400  large/matting_landscape.onnx

usage: convert_matting.py [--tier large] [--out ../../models] [--work DIR] [--onnx FILE]
                          [--weights fp16|fp32] [--check]

  --onnx FILE   use an already downloaded file (its sha256 is still verified)
  --check       compare the converted model with onnxruntime on a fixed pseudo-random input and
                on models/test.jpg if Pillow is installed (needs onnxruntime and the ncnn wheel)

Dependencies: numpy, onnx, onnxsim, pnnx; for --check also onnxruntime, ncnn, optionally pillow.
Verified with python 3.12, numpy 2.5.5, onnx 1.24.0, onnxsim (current PyPI), pnnx 20261020,
onnxruntime 1.32.0, ncnn 1.0.20261020. Other pnnx versions may name layers differently; the
blob names in0/out0 are what the application relies on.
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request

BASE_URL = 'https://cdn.longpipe.dev/models/v/0.0.5/onnx/'
TIERS = {
    # tier: (height, width, upstream sha256)
    'small': (224, 384, 'e6aca89d9df1cfe26670693eaf138d615b3b74979fe613f8f0195e9f5da14a90'),
    'medium': (320, 512, 'a0b385d6690b2d08c1e393ff2258b6f3b3065d8bee0f1ff0f0ce2d68a0ce0cf7'),
    'large': (400, 640, '2dab0b195cd712477a1549d38465e28dcca4ad05efe407c9406f08caa6c6e4da'),
}
MAX_BYTES = 64 << 20


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def download(url, dst):
    req = urllib.request.Request(url, headers={'User-Agent': 'model-fetch/1.0'})
    with urllib.request.urlopen(req, timeout=120) as r, open(dst, 'wb') as f:
        total = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_BYTES:
                raise SystemExit(f'{url}: larger than {MAX_BYTES} bytes, refusing')
            f.write(chunk)


def find_pnnx():
    exe = os.path.join(os.path.dirname(os.path.abspath(sys.executable)), 'pnnx')
    return exe if os.path.exists(exe) else shutil.which('pnnx')


def check(onnx_path, param, bin_path, h, w, here):
    import numpy as np
    import onnxruntime as ort
    sys.path.insert(0, here)
    import ncnn_run
    inputs = {'random': np.random.default_rng(0).random((3, h, w), dtype=np.float32)}
    test_jpg = os.path.join(here, '..', '..', 'models', 'test.jpg')
    try:
        from PIL import Image
        im = Image.open(test_jpg).convert('RGB').resize((w, h), Image.BILINEAR)
        inputs['test.jpg'] = np.ascontiguousarray(np.asarray(im, np.float32).transpose(2, 0, 1) / 255)
    except (ImportError, OSError) as e:
        print(f'check: skipping test.jpg ({e})')
    sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    backends = [('cpu', dict(vulkan=False, fp16=True))]
    if ncnn_run.gpu_info():
        backends.append(('vulkan fp16', dict(vulkan=True, fp16=True, fp16_arithmetic=False)))
    for name, x in inputs.items():
        ref = sess.run(None, {'rgb': x[None]})[0][0]
        for label, kw in backends:
            y = ncnn_run.infer(ncnn_run.load(param, bin_path, **kw), x)
            d = np.abs(y - ref)
            print(f'check: {name:9s} {label:12s} max_abs {d.max():.2e}  mean_abs {d.mean():.2e}')


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tier', default='large', choices=sorted(TIERS))
    ap.add_argument('--out', default=os.path.join(here, '..', '..', 'models'), help='directory for the .ncnn.param/.bin')
    ap.add_argument('--work', help='directory for the download and the intermediate files (default: a temp dir)')
    ap.add_argument('--onnx', help='already downloaded upstream ONNX file')
    ap.add_argument('--weights', default='fp16', choices=['fp16', 'fp32'], help='weight storage in the .bin')
    ap.add_argument('--check', action='store_true', help='compare with onnxruntime after converting')
    a = ap.parse_args()

    import onnx
    import onnxsim

    pnnx_exe = find_pnnx()
    if not pnnx_exe:
        raise SystemExit('pnnx not found: pip install pnnx')
    h, w, want = TIERS[a.tier]
    stem = f'matting_{a.tier}'
    out_dir = os.path.abspath(a.out)
    os.makedirs(out_dir, exist_ok=True)
    work = os.path.abspath(a.work) if a.work else tempfile.mkdtemp(prefix='matting-')
    os.makedirs(work, exist_ok=True)
    try:
        src = os.path.abspath(a.onnx) if a.onnx else os.path.join(work, f'{stem}.upstream.onnx')
        if not a.onnx and not (os.path.exists(src) and sha256_of(src) == want):
            url = f'{BASE_URL}{a.tier}/matting_landscape.onnx'
            print('downloading', url)
            download(url, src)
        got = sha256_of(src)
        if got != want:
            raise SystemExit(f'{src}: sha256 {got}, expected {want}')
        print('upstream sha256 ok:', got)

        model = onnx.load(src)
        shape = [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim]
        if model.graph.input[0].name != 'rgb' or shape != [1, 3, h, w] or model.graph.output[0].name != 'alpha':
            raise SystemExit(f'unexpected graph interface: {model.graph.input[0].name} {shape}')
        simplified, ok = onnxsim.simplify(model)
        if not ok:
            raise SystemExit('onnxsim could not validate the simplified graph')
        onnx.save(simplified, os.path.join(work, stem + '.onnx'))
        # pnnx writes its outputs next to the input file.
        run = subprocess.run([pnnx_exe, stem + '.onnx', f'inputshape=[1,3,{h},{w}]', f'fp16={int(a.weights == "fp16")}'],
                             cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
        if run.returncode != 0 or not os.path.exists(os.path.join(work, stem + '.ncnn.bin')):
            raise SystemExit(f'pnnx failed ({run.returncode}):\n{run.stdout}')
        with open(os.path.join(work, stem + '.ncnn.param'), encoding='utf-8') as f:
            param_text = f.read()
        layers = {line.split()[0] for line in param_text.splitlines()[2:] if line.strip()}
        allowed = {'Input', 'Convolution', 'ConvolutionDepthWise', 'BinaryOp', 'Concat', 'Interp', 'MemoryData',
                   'Sigmoid', 'Slice', 'Split', 'TanH', 'ReLU', 'Clip'}
        if layers - allowed:
            raise SystemExit(f'unexpected ncnn layers (pnnx version?): {sorted(layers - allowed)}')
        if ' in0\n' not in param_text or ' out0 ' not in param_text:
            raise SystemExit('converted model has no in0/out0 blobs')
        for ext in ('.ncnn.param', '.ncnn.bin'):
            dst = os.path.join(out_dir, stem + ext)
            shutil.copyfile(os.path.join(work, stem + ext), dst)
            print(f'{sha256_of(dst)}  {stem + ext}  ({os.path.getsize(dst)} bytes)')
        if a.check:
            check(src, os.path.join(out_dir, stem + '.ncnn.param'), os.path.join(out_dir, stem + '.ncnn.bin'), h, w, here)
    finally:
        if not a.work:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == '__main__':
    main()
