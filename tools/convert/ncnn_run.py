#!/usr/bin/env python3
"""ncnn_run - run / benchmark an ncnn .param/.bin through the ncnn Python binding
(Vulkan or CPU). Build the binding from the same pinned ncnn commit as the app
(see convert_all.sh) so the numbers match what the binary does.

Module API
    import ncnn_run
    y  = ncnn_run.run(param, bin, x, in_name='in0', out_name='out0', vulkan=True, fp16=True)
    ms = ncnn_run.bench(param, bin, x, ..., warmup=5, n=20)          # median ms
    y, ms = ncnn_run.run_bench(param, bin, x, ...)                    # both, one model load
    x  = ncnn_run.image_to_blob(bgr, size=512, layout='chw', norm='pm1', rgb=True)
    im = ncnn_run.blob_to_image(y, layout='chw', norm='pm1', rgb=True)

x is a float32 ndarray WITHOUT batch dim (a leading dim of 1 on a 4-D array is
dropped). ncnn sees it as (c,h,w) = x.shape.

CLI
    python ncnn_run.py PARAM BIN --image face.png --size 512 --layout chw --norm pm1 \
        --out-image out.png [--out-npy out.npy] [--cpu] [--no-fp16] [--bench]
    python ncnn_run.py PARAM BIN --shape 3,288,288 --norm 255 --bench   # random input, timing only
"""
import argparse
import os
import sys
import time

import numpy as np
import ncnn

_NETS = {}


def gpu_info():
    n = ncnn.get_gpu_count()
    out = []
    for i in range(n):
        gi = ncnn.get_gpu_info(i)
        d = dict(index=i, name=gi.device_name())
        for k in ('support_fp16_packed', 'support_fp16_storage', 'support_fp16_arithmetic'):
            if hasattr(gi, k):          # not exposed by every binding version
                d[k[8:]] = bool(getattr(gi, k)())
        out.append(d)
    return out


def load(param, bin, vulkan=True, fp16=True, threads=None, gpu=None, cache=True,
         fp16_arithmetic=None):
    """Load (and cache) an ncnn.Net. fp16=True keeps use_fp16_packed/storage ON
    (and use_fp16_arithmetic ON, which ncnn silently drops on devices without
    shaderFloat16 such as the RX 580). fp16=False turns all three OFF (fp32)."""
    key = (os.path.abspath(param), os.path.abspath(bin), bool(vulkan), bool(fp16),
           threads, gpu, fp16_arithmetic)
    if cache and key in _NETS:
        return _NETS[key]
    if vulkan and ncnn.get_gpu_count() == 0:
        raise RuntimeError('vulkan requested but ncnn.get_gpu_count() == 0')
    net = ncnn.Net()
    net.opt.use_vulkan_compute = bool(vulkan)
    net.opt.use_fp16_packed = bool(fp16)
    net.opt.use_fp16_storage = bool(fp16)
    net.opt.use_fp16_arithmetic = bool(fp16 if fp16_arithmetic is None else fp16_arithmetic)
    net.opt.num_threads = threads or min(8, os.cpu_count() or 4)
    if vulkan and gpu is not None:
        net.set_vulkan_device(int(gpu))
    if net.load_param(param) != 0:
        raise RuntimeError('load_param failed: ' + param)
    if net.load_model(bin) != 0:
        raise RuntimeError('load_model failed: ' + bin)
    if cache:
        _NETS[key] = net
    return net


def _prep(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 4 and x.shape[0] == 1:
        x = x[0]
    return np.ascontiguousarray(x)


def infer(net, x, in_name='in0', out_name='out0'):
    """One forward pass. x: ndarray or dict name->ndarray. out_name: str or list.
    The returned arrays are copies (fully downloaded from the GPU)."""
    ex = net.create_extractor()
    feeds = x if isinstance(x, dict) else {in_name: x}
    for k, v in feeds.items():
        # ncnn.Mat(ndarray) only BORROWS the numpy buffer: keep `arr` referenced
        # until clone() has copied it (ncnn.Mat(temp_expr).clone() is a use-after-free).
        arr = _prep(v)
        mat = ncnn.Mat(arr).clone()
        del arr
        r = ex.input(k, mat)
        if r != 0:
            raise RuntimeError(f'input blob {k!r} not found (ret={r})')
    names = [out_name] if isinstance(out_name, str) else list(out_name)
    outs = []
    for nme in names:
        ret, m = ex.extract(nme)
        if ret != 0:
            raise RuntimeError(f'extract {nme!r} failed (ret={ret})')
        outs.append(np.array(m, dtype=np.float32, copy=True))
    return outs[0] if isinstance(out_name, str) else outs


def run(param, bin, chw_float32, in_name='in0', out_name='out0', vulkan=True,
        fp16=True, threads=None, gpu=None):
    net = load(param, bin, vulkan, fp16, threads, gpu)
    return infer(net, chw_float32, in_name, out_name)


def bench(param, bin, chw_float32, in_name='in0', out_name='out0', vulkan=True,
          fp16=True, warmup=5, n=20, threads=None, gpu=None, full=False):
    """Median wall ms of upload + inference + download. full=True returns
    dict(median, min, mean, max, p90)."""
    net = load(param, bin, vulkan, fp16, threads, gpu)
    x = _prep(chw_float32) if not isinstance(chw_float32, dict) else chw_float32
    for _ in range(warmup):
        infer(net, x, in_name, out_name)
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        infer(net, x, in_name, out_name)
        ts.append((time.perf_counter() - t) * 1e3)
    ts = np.array(ts)
    if full:
        return dict(median=float(np.median(ts)), min=float(ts.min()), mean=float(ts.mean()),
                    max=float(ts.max()), p90=float(np.percentile(ts, 90)))
    return float(np.median(ts))


def run_bench(param, bin, chw_float32, in_name='in0', out_name='out0', vulkan=True,
              fp16=True, warmup=5, n=20, threads=None, gpu=None):
    ms = bench(param, bin, chw_float32, in_name, out_name, vulkan, fp16, warmup, n, threads, gpu)
    return run(param, bin, chw_float32, in_name, out_name, vulkan, fp16, threads, gpu), ms


def unload(param=None):
    """Drop cached nets (all, or those whose param path matches) to free VRAM."""
    for k in [k for k in _NETS if param is None or k[0] == os.path.abspath(param)]:
        del _NETS[k]


# ---------------------------------------------------------------- image helpers
_NORMS = ('pm1', '01', '255')


def image_to_blob(bgr, size=None, layout='chw', norm='pm1', rgb=True):
    """uint8 BGR HxWx3 -> float32 blob. size: int or (w,h) to resize (INTER_AREA
    when shrinking). norm: 'pm1' -> x/127.5-1, '01' -> x/255, '255' -> raw."""
    import cv2
    im = bgr
    if size is not None:
        w, h = (size, size) if isinstance(size, int) else size
        if (im.shape[1], im.shape[0]) != (w, h):
            shrink = w < im.shape[1]
            im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)
    if rgb:
        im = im[:, :, ::-1]
    x = im.astype(np.float32)
    if norm == 'pm1':
        x = x / 127.5 - 1.0
    elif norm == '01':
        x = x / 255.0
    elif norm != '255':
        raise ValueError(norm)
    if layout == 'chw':
        x = x.transpose(2, 0, 1)
    elif layout != 'hwc':
        raise ValueError(layout)
    return np.ascontiguousarray(x)


def blob_to_image(y, layout='chw', norm='pm1', rgb=True):
    """Inverse of image_to_blob: float blob -> uint8 BGR HxWx3."""
    y = np.asarray(y, np.float32)
    if y.ndim == 4:
        y = y[0]
    if layout == 'chw':
        y = y.transpose(1, 2, 0)
    if norm == 'pm1':
        y = (y + 1.0) * 127.5
    elif norm == '01':
        y = y * 255.0
    y = np.clip(y + 0.5, 0, 255).astype(np.uint8)
    if rgb:
        y = y[:, :, ::-1]
    return np.ascontiguousarray(y)


def main(argv=None):
    ap = argparse.ArgumentParser(description='run/bench an ncnn model')
    ap.add_argument('param'); ap.add_argument('bin')
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--image', help='input image (any OpenCV-readable file)')
    src.add_argument('--npy', help='input float32 .npy without batch dim (CHW, or HWC for NHWC graphs)')
    src.add_argument('--shape', help='random uniform(-1,1) input, e.g. 3,512,512')
    ap.add_argument('--in-name', default='in0'); ap.add_argument('--out-name', default='out0')
    ap.add_argument('--size', type=int, help='resize image to SIZExSIZE')
    ap.add_argument('--layout', choices=['chw', 'hwc'], default='chw')
    ap.add_argument('--out-layout', choices=['chw', 'hwc'], help='default: same as --layout')
    ap.add_argument('--norm', choices=_NORMS, default='pm1')
    ap.add_argument('--out-norm', choices=_NORMS, help='default: same as --norm')
    ap.add_argument('--bgr', action='store_true', help='feed BGR instead of RGB (and read output as BGR)')
    ap.add_argument('--cpu', action='store_true', help='CPU instead of Vulkan')
    ap.add_argument('--no-fp16', action='store_true', help='fp32: disable fp16 packed/storage/arithmetic')
    ap.add_argument('--threads', type=int); ap.add_argument('--gpu', type=int)
    ap.add_argument('--bench', action='store_true'); ap.add_argument('--warmup', type=int, default=5)
    ap.add_argument('-n', type=int, default=20)
    ap.add_argument('--out-npy'); ap.add_argument('--out-image')
    a = ap.parse_args(argv)

    if a.image:
        import cv2
        im = cv2.imread(a.image, cv2.IMREAD_COLOR)
        if im is None:
            sys.exit('cannot read ' + a.image)
        x = image_to_blob(im, a.size, a.layout, a.norm, rgb=not a.bgr)
    elif a.npy:
        x = np.load(a.npy).astype(np.float32)
    else:
        x = np.random.default_rng(0).uniform(-1, 1, [int(v) for v in a.shape.split(',')]).astype(np.float32)

    vk, fp16 = not a.cpu, not a.no_fp16
    kw = dict(in_name=a.in_name, out_name=a.out_name, vulkan=vk, fp16=fp16, threads=a.threads, gpu=a.gpu)
    y = run(a.param, a.bin, x, **kw)
    dev = 'cpu'
    if vk:
        g = gpu_info()[a.gpu or ncnn.get_default_gpu_index()]
        dev = f"vulkan[{g['name']}]"
    print(f'ncnn {ncnn.__version__} {dev} fp16={"on" if fp16 else "off"} in{tuple(x.shape)} -> '
          f'out{tuple(y.shape)} min={y.min():.4f} max={y.max():.4f} mean={y.mean():.4f} '
          f'finite={bool(np.isfinite(y).all())}')
    if a.bench:
        r = bench(a.param, a.bin, x, warmup=a.warmup, n=a.n, full=True, **kw)
        print(f"median_ms={r['median']:.2f} min_ms={r['min']:.2f} p90_ms={r['p90']:.2f} "
              f"fps={1000 / r['median']:.1f} (warmup {a.warmup}, n {a.n})")
    if a.out_npy:
        np.save(a.out_npy, y)
    if a.out_image:
        import cv2
        cv2.imwrite(a.out_image, blob_to_image(y, a.out_layout or a.layout, a.out_norm or a.norm,
                                               rgb=not a.bgr))


if __name__ == '__main__':
    main()
