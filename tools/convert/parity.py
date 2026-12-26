#!/usr/bin/env python3
"""Parity checker for the shipped stylizer models.

Runs a CANDIDATE ncnn model (normally the fp16-weight file that ships) and a BASELINE
ncnn model (the fp32-weight file from the same conversion) on real aligned face crops,
on every backend the application can end up on:

    cpu    use_vulkan_compute=0, fp16 off
    vk32   Vulkan, fp16 packed/storage/arithmetic off
    vk16   Vulkan, fp16 packed/storage on (what the app uses on the GPU)

and reports |candidate - baseline| per backend on the 0..255 pixel scale. With
--reference it also compares both against the original framework running the upstream
weights (TensorFlow on the frozen .pb for DCT-Net, PyTorch on the .pt for face_paint).

Kinds / inputs (identical to what the C++ pipeline feeds):
    dctnet_head   official 288x288 DCT-Net head crop (align.dctnet_crop), BGR 0..255
    dctnet_bg     whole frame resized to 640x360 (INTER_AREA), BGR 0..255
    facepaint     FFHQ 5-point crop (align.ffhq_crop) 384x384 scale 1.0, RGB x/127.5-1

The test set is a JSON {name: {"image": path relative to the JSON, "lm5": 5x[x,y]}}
(SCRFD landmark order). The default, testset.json, is the one image in the repository
(models/test.jpg); pass --testset for a larger landmarks.json.

Exit status 1 when an output is non-finite or the candidate drifts from the baseline by
more than --max-mean (mean abs, default 2.0 / 255) on any backend.

Dependencies: numpy, opencv, the ncnn Python binding (built from the pinned commit, with
Vulkan); tensorflow / torch only for --reference.

usage: parity.py KIND CANDIDATE.param BASELINE.param [--reference FILE] [--testset JSON]
                 [--backends cpu,vk32,vk16] [--max-mean 2.0] [--json OUT]
       (the .bin is found next to each .param: x.param -> x.bin)
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import align  # noqa: E402
import ncnn_run  # noqa: E402

BACKENDS = {'cpu': dict(vulkan=False, fp16=False),
            'vk32': dict(vulkan=True, fp16=False),
            'vk16': dict(vulkan=True, fp16=True)}


def bin_of(param):
    assert param.endswith('.param'), param
    return param[:-len('param')] + 'bin'


def make_input(kind, img, lm5):
    """-> (blob 3xHxW float32 as fed to ncnn, HxWx3 uint8 BGR image for the reference)"""
    if kind == 'dctnet_head':
        crop, _ = align.dctnet_crop(img, lm5)
        return np.ascontiguousarray(crop.transpose(2, 0, 1).astype(np.float32)), crop
    if kind == 'dctnet_bg':
        frame = cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(frame.transpose(2, 0, 1).astype(np.float32)), frame
    crop, _ = align.ffhq_crop(img, lm5, size=384, scale=1.0)
    return ncnn_run.image_to_blob(crop, None, 'chw', 'pm1', rgb=True), crop


def to_pixels(kind, y):
    """ncnn / reference output (3xHxW) -> float 0..255 pixel scale."""
    return y if kind.startswith('dctnet') else (y + 1.0) * 127.5


def to_u8(kind, p):
    if kind.startswith('dctnet'):
        return p.astype(np.uint8)                       # official DCT-Net cast truncates
    return np.clip(p + 0.5, 0, 255).astype(np.uint8)


class Reference:
    def __init__(self, kind, path):
        self.kind = kind
        if kind.startswith('dctnet'):
            os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
            import tensorflow as tf
            self.graph = tf.Graph()
            with self.graph.as_default():
                gd = tf.compat.v1.GraphDef()
                with open(path, 'rb') as f:
                    gd.ParseFromString(f.read())
                tf.import_graph_def(gd, name='m')
            self.sess = tf.compat.v1.Session(graph=self.graph)
        else:
            import facepaint_model
            self.model = facepaint_model.load(os.path.abspath(path), 'orig')   # upstream default forward

    def run(self, blob, bgr):
        """-> 3xHxW float in the same convention as the ncnn output."""
        if self.kind.startswith('dctnet'):
            y = self.sess.run('m/mul_6:0', {'m/input_image:0': bgr})
            return np.ascontiguousarray(y.transpose(2, 0, 1))
        import torch
        with torch.no_grad():
            return self.model(torch.from_numpy(blob)[None])[0].numpy()


class Stat:
    def __init__(self):
        self.max_abs = self.sum_mean = self.sum_u8 = 0.0
        self.u8_max = self.n = 0

    def add(self, kind, a, b):
        d = np.abs(a - b)
        du = np.abs(to_u8(kind, a).astype(np.int32) - to_u8(kind, b).astype(np.int32))
        self.max_abs = max(self.max_abs, float(d.max()))
        self.u8_max = max(self.u8_max, int(du.max()))
        self.sum_mean += float(d.mean())
        self.sum_u8 += float(du.mean())
        self.n += 1

    def result(self):
        return dict(max_abs=self.max_abs, mean_abs=self.sum_mean / self.n,
                    u8_max=self.u8_max, u8_mean=self.sum_u8 / self.n, n=self.n)


def fmt(r):
    return (f"max {r['max_abs']:8.4f}  mean {r['mean_abs']:8.5f}  |  uint8 max {r['u8_max']:3d}  "
            f"mean {r['u8_mean']:.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('kind', choices=['dctnet_head', 'dctnet_bg', 'facepaint'])
    ap.add_argument('candidate', help='candidate .param (the file that ships)')
    ap.add_argument('baseline', help='baseline .param (fp32 weights)')
    ap.add_argument('--reference', help='upstream weights (.pb / .pt) to also compare against')
    ap.add_argument('--testset', default=os.path.join(HERE, 'testset.json'))
    ap.add_argument('--backends', default='cpu,vk32,vk16')
    ap.add_argument('--max-mean', type=float, default=2.0, help='allowed mean |candidate-baseline| (0..255)')
    ap.add_argument('--label', help='name printed in front of every line (default: candidate file name)')
    ap.add_argument('--json', help='write the numbers to this file')
    a = ap.parse_args()

    label = a.label or os.path.basename(a.candidate)[:-len('.param')]
    backends = [b for b in a.backends.split(',') if b]
    with open(a.testset) as f:
        testset = json.load(f)
    root = os.path.dirname(os.path.abspath(a.testset))
    ref = Reference(a.kind, a.reference) if a.reference else None

    stats = {b: {k: Stat() for k in ('cand_vs_base', 'cand_vs_ref', 'base_vs_ref')} for b in backends}
    cross = Stat()                                      # candidate: vk16 vs cpu
    finite = True
    for name, d in sorted(testset.items()):
        img = cv2.imread(os.path.join(root, d['image']), cv2.IMREAD_COLOR)
        if img is None:
            sys.exit(f"cannot read {d['image']} (test set {a.testset})")
        blob, bgr = make_input(a.kind, img, np.array(d['lm5'], np.float64))
        r = to_pixels(a.kind, ref.run(blob, bgr)) if ref else None
        cand = {}
        for b in backends:
            yc = to_pixels(a.kind, ncnn_run.run(a.candidate, bin_of(a.candidate), blob, **BACKENDS[b]))
            yb = to_pixels(a.kind, ncnn_run.run(a.baseline, bin_of(a.baseline), blob, **BACKENDS[b]))
            assert yc.shape == yb.shape == blob.shape, (yc.shape, yb.shape, blob.shape)
            if not (np.isfinite(yc).all() and np.isfinite(yb).all()):
                finite = False
                print(f'{label} {b}: NON-FINITE output on {name}')
                continue
            cand[b] = yc
            stats[b]['cand_vs_base'].add(a.kind, yc, yb)
            if r is not None:
                stats[b]['cand_vs_ref'].add(a.kind, yc, r)
                stats[b]['base_vs_ref'].add(a.kind, yb, r)
        if 'cpu' in cand and 'vk16' in cand:
            cross.add(a.kind, cand['vk16'], cand['cpu'])

    ok = finite
    out = {'kind': a.kind, 'candidate': a.candidate, 'baseline': a.baseline, 'faces': len(testset),
           'backends': {}}
    for b in backends:
        out['backends'][b] = {}
        for k, s in stats[b].items():
            if s.n == 0:
                continue
            res = s.result()
            out['backends'][b][k] = res
            print(f'{label:26s} {b:5s} {k:13s} n={res["n"]}  {fmt(res)}')
        cb = out['backends'][b].get('cand_vs_base')
        if cb is None or cb['mean_abs'] > a.max_mean:
            ok = False
    if cross.n:
        out['cand_vk16_vs_cpu'] = cross.result()
        print(f'{label:26s} {"":5s} {"vk16_vs_cpu":13s} n={cross.n}  {fmt(out["cand_vk16_vs_cpu"])}')
    out['ok'] = ok
    print(f'{label:26s} {"PASS" if ok else "FAIL"} (limit: mean |candidate-baseline| <= {a.max_mean} / 255, finite)')
    if a.json:
        with open(a.json, 'w') as f:
            json.dump(out, f, indent=1)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
