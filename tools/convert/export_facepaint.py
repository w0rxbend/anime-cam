#!/usr/bin/env python3
"""AnimeGANv2 face_paint weights (bryandlee/animegan2-pytorch, MIT) -> ncnn .param/.bin

  upstream .pt --(facepaint_model.py: upstream Generator, strict state-dict load, upsample as
  scale_factor=2 / align_corners=True)--> ONNX opset 17 (torch.onnx.export, dynamo=False)
  --> pnnx --> ncnn

The graph is traced at 256x256 but holds no size constants (two Interp layers with scale 2.0,
align_corner=1), so it runs at any H, W that are multiples of 4. For such sizes the
scale_factor=2 forward is bit-identical to the upstream default forward (explicit size).

ncnn conventions: in0 = 3 x H x W RGB, x/127.5-1; out0 = 3 x H x W RGB in [-1,1]
(image = (y+1)*127.5).

Dependencies: torch, onnx, pnnx (PyPI wheel 20261020 was used for the shipped file).

usage: export_facepaint.py face_paint_512_v2.pt out_prefix [--weights fp16|fp32] [--work DIR]
       writes out_prefix.param and out_prefix.bin
"""
import argparse
import os
import shutil
import sys
import tempfile

import torch
import pnnx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import facepaint_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('weights_pt')
    ap.add_argument('out_prefix', help='writes <out_prefix>.param and <out_prefix>.bin')
    ap.add_argument('--weights', default='fp16', choices=['fp16', 'fp32'], help='weight storage in the .bin')
    ap.add_argument('--work', help='directory for the intermediate ONNX / pnnx files (default: a temp dir)')
    a = ap.parse_args()

    model = facepaint_model.load(os.path.abspath(a.weights_pt), 'ac')
    out_prefix = os.path.abspath(a.out_prefix)
    work = os.path.abspath(a.work) if a.work else tempfile.mkdtemp(prefix='facepaint_export_')
    os.makedirs(work, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(work)                                      # pnnx writes next to its input
    try:
        name = 'facepaint_' + a.weights
        torch.manual_seed(0)
        x = torch.rand(1, 3, 256, 256) * 2 - 1
        torch.onnx.export(model, (x,), name + '.onnx', input_names=['in0'], output_names=['out0'],
                          opset_version=17, dynamo=False)
        pnnx.convert(name + '.onnx', x, fp16=a.weights == 'fp16')
        for ext in ('param', 'bin'):
            shutil.copyfile(f'{name}.ncnn.{ext}', f'{out_prefix}.{ext}')
    finally:
        os.chdir(cwd)
        if not a.work:
            shutil.rmtree(work, ignore_errors=True)
    print(f'wrote {out_prefix}.param + .bin ({os.path.getsize(out_prefix + ".bin")} bytes, {a.weights} weights)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
