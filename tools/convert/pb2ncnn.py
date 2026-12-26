#!/usr/bin/env python3
"""DCT-Net frozen TensorFlow GraphDef (cartoon_*_h.pb / cartoon_*_bg.pb) -> ncnn .param/.bin

Dependencies: numpy only. The GraphDef is read with a ~60 line protobuf wire-format
reader (no TensorFlow, no protobuf package), and the ncnn graph is written directly
(no ONNX / pnnx in between). Every DCT-Net model is the same White-box-Cartoonization
U-Net followed by a guided filter (r=1, eps=5e-3); the weights are read by name and
the script refuses any graph that is not exactly that one.

ncnn graph conventions (blob names in0 / out0):

  * input  in0 : 3 x H x W, BGR, raw 0..255 float (H, W multiples of 4). The x/127.5-1
    normalisation is inside the graph.
  * output out0: 3 x H x W, BGR, float 0..255 == TF tensor 'mul_6:0'. The official
    uint8 result is a truncating cast (not rounding).
  * TF SAME on the two stride-2 3x3 convs = pad (top,left)=0, (bottom,right)=1 (even input).
  * tf.image.resize_bilinear(align_corners=False, half_pixel_centers=False) x2 (TF1 legacy,
    src = dst*0.5): out[2i]=in[i], out[2i+1]=(in[i]+in[i+1])/2, last = in[n-1]. ncnn Interp
    cannot do that, so it is emitted as Padding(replicate right/bottom 1) + a fixed
    DeconvolutionDepthWise(k3, s2, kernel outer([.5,1,.5]), crop l/t=1 r/b=2): bit exact.
  * guided-filter box mean (constant 3x3 depthwise conv of x divided by the same conv of
    ones) = AvgPool 3x3 s1 p1 with count_include_pad=0.

Weight storage (--weights):
  fp16 (default)  convolution kernels as IEEE half floats (ncnn per-blob tag 0x01306B47,
                  data padded to 4 bytes); biases stay fp32 (ncnn reads them untagged).
                  Halves the .bin. ncnn expands them to fp32 at load time, and its Vulkan
                  fp16-storage path rounds fp32 weights to the very same half floats, so
                  on a fp16 GPU path the result is identical to the fp32 file.
  fp32            raw float32 kernels (tag 0).

usage: pb2ncnn.py in.pb out_prefix [--weights fp16|fp32] [--no-gf] [--upsample deconv|pool]
       writes out_prefix.param and out_prefix.bin
"""
import argparse
import struct
import sys

import numpy as np

FP16_TAG = 0x01306B47


# --------------------------------------------------------------------------------------
# minimal protobuf wire-format reader for tensorflow.GraphDef
# --------------------------------------------------------------------------------------
def _varint(buf, pos):
    result = shift = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, pos
        shift += 7


def _fields(buf):
    """Yield (field_number, wire_type, value) for one serialized message."""
    pos, end = 0, len(buf)
    while pos < end:
        key, pos = _varint(buf, pos)
        num, wt = key >> 3, key & 7
        if wt == 0:
            val, pos = _varint(buf, pos)
        elif wt == 1:
            val = buf[pos:pos + 8]
            pos += 8
        elif wt == 2:
            n, pos = _varint(buf, pos)
            val = buf[pos:pos + n]
            pos += n
        elif wt == 5:
            val = buf[pos:pos + 4]
            pos += 4
        else:
            raise ValueError(f'unsupported protobuf wire type {wt}')
        yield num, wt, val
    if pos != end:
        raise ValueError('truncated protobuf message')


def _packed_varints(val, wt):
    if wt == 0:
        return [val]
    out, pos = [], 0
    while pos < len(val):
        v, pos = _varint(val, pos)
        out.append(v)
    return out


def _signed64(v):
    return v - (1 << 64) if v >= (1 << 63) else v


_DTYPES = {1: np.dtype('<f4'), 2: np.dtype('<f8'), 3: np.dtype('<i4'), 9: np.dtype('<i8')}


def _tensor(buf):
    """tensorflow.TensorProto -> ndarray (same result as tensor_util.MakeNdarray)."""
    dtype, shape, content, vals = None, [], None, []
    for num, wt, val in _fields(buf):
        if num == 1:
            dtype = val
        elif num == 2:                                   # TensorShapeProto
            for n2, _, dim in _fields(val):
                if n2 == 2:
                    size = 0
                    for n3, _, v in _fields(dim):
                        if n3 == 1:
                            size = _signed64(v)
                    shape.append(size)
        elif num == 4:
            content = bytes(val)
        elif num == 5:                                   # float_val
            vals += list(np.frombuffer(bytes(val), '<f4')) if wt == 2 else [struct.unpack('<f', bytes(val))[0]]
        elif num == 6:                                   # double_val
            vals += list(np.frombuffer(bytes(val), '<f8')) if wt == 2 else [struct.unpack('<d', bytes(val))[0]]
        elif num in (7, 10):                             # int_val / int64_val
            vals += [_signed64(v) for v in _packed_varints(val, wt)]
    if dtype not in _DTYPES:
        raise ValueError(f'unsupported TensorProto dtype {dtype}')
    dt = _DTYPES[dtype]
    if content is not None and len(content):
        return np.frombuffer(content, dt).reshape(shape).copy()
    n = int(np.prod(shape)) if shape else 1
    if not vals:
        return np.zeros(shape, dt)
    vals = vals + [vals[-1]] * (n - len(vals))           # protobuf "repeat the last value" rule
    return np.array(vals, dt).reshape(shape)


def _attr(buf):
    """tensorflow.AttrValue -> python value (only the kinds this graph uses)."""
    for num, wt, val in _fields(buf):
        if num == 2:
            return bytes(val)                            # s
        if num == 3:
            return _signed64(val)                        # i
        if num == 4:
            return struct.unpack('<f', bytes(val))[0]    # f
        if num == 5:
            return bool(val)                             # b
        if num == 8:
            return _tensor(val)                          # tensor
        if num == 1:                                     # list (ints only are needed)
            ints = []
            for n2, wt2, v2 in _fields(val):
                if n2 == 3:
                    ints += [_signed64(v) for v in _packed_varints(v2, wt2)]
            return ints
    return None                                          # type / shape / empty (proto3 default)


class Node:
    __slots__ = ('name', 'op', 'input', 'attr')

    def __init__(self):
        self.name, self.op, self.input, self.attr = '', '', [], {}


def load_graph(pb_path):
    """-> (consts: name -> ndarray, nodes: name -> Node)"""
    with open(pb_path, 'rb') as f:
        data = memoryview(f.read())
    consts, nodes = {}, {}
    for num, _, val in _fields(data):
        if num != 1:                                     # GraphDef.node
            continue
        n = Node()
        for n2, _, v2 in _fields(val):
            if n2 == 1:
                n.name = bytes(v2).decode()
            elif n2 == 2:
                n.op = bytes(v2).decode()
            elif n2 == 3:
                n.input.append(bytes(v2).decode())
            elif n2 == 5:                                # map<string, AttrValue> entry
                key, value = '', None
                for n3, _, v3 in _fields(v2):
                    if n3 == 1:
                        key = bytes(v3).decode()
                    elif n3 == 2:
                        value = _attr(v3)
                n.attr[key] = value
        nodes[n.name] = n
        if n.op == 'Const':
            consts[n.name] = n.attr['value']
    return consts, nodes


# --------------------------------------------------------------------------------------
# graph validation + ncnn emitter
# --------------------------------------------------------------------------------------
def check_graph(consts, nodes):
    """Refuse anything that is not the exact graph this emitter was written for."""
    exp_ops = {'Add': 9, 'BiasAdd': 18, 'Cast': 1, 'Const': 84, 'Conv2D': 18,
               'DepthwiseConv2dNative': 7, 'Fill': 1, 'Identity': 36, 'LeakyRelu': 13,
               'Maximum': 1, 'Minimum': 1, 'Mul': 11, 'Pack': 3, 'Placeholder': 1,
               'RealDiv': 8, 'ResizeBilinear': 2, 'Shape': 5, 'StridedSlice': 9, 'Sub': 4}
    ops = {}
    for n in nodes.values():
        ops[n.op] = ops.get(n.op, 0) + 1
    assert ops == exp_ops, f'unexpected graph: {ops}'
    for n in nodes.values():
        if n.op == 'Conv2D':
            assert n.attr['padding'] == b'SAME' and n.attr.get('data_format', b'NHWC') == b'NHWC', n.name
            want = [1, 2, 2, 1] if n.name in ('generator/Conv_1/Conv2D', 'generator/Conv_3/Conv2D') else [1, 1, 1, 1]
            assert n.attr['strides'] == want, (n.name, n.attr['strides'])
        if n.op == 'LeakyRelu':
            assert abs(n.attr['alpha'] - 0.2) < 1e-7, n.name
        if n.op == 'ResizeBilinear':
            assert not n.attr.get('align_corners') and not n.attr.get('half_pixel_centers'), n.name
        if n.op == 'DepthwiseConv2dNative':
            f = consts[n.input[1]]                      # constant box kernel (1/9); it cancels in box(x)/box(1)
            assert f.shape[:2] == (3, 3) and np.all(f == f.flat[0]) and f.flat[0] > 0, n.name
    assert abs(float(consts['truediv/y']) - 127.5) < 1e-6 and float(consts['sub/y']) == 1.0
    assert float(consts['mul_6/y']) == 127.5 and float(consts['add_2/y']) == 1.0
    assert list(consts['strided_slice/stack_2']) == [1, 1, 1]   # no channel flip inside the graph


class NcnnGraph:
    def __init__(self, fp16):
        self.layers = []      # [type, name, [in], [out], params]
        self.bin = bytearray()
        self.fp16 = fp16
        self.n = 0
        self.max_fp16_err = 0.0

    def add(self, typ, ins, params='', nout=1, name=None):
        self.n += 1
        name = name or f'{typ.lower()}_{self.n}'
        outs = [name + (f'_o{i}' if nout > 1 else '_o') for i in range(nout)]
        self.layers.append([typ, name, list(ins), outs, params])
        return outs[0] if nout == 1 else outs

    def weight(self, arr):
        """Tagged weight blob (ncnn ModelBin::load type 0)."""
        arr = np.ascontiguousarray(arr, dtype='<f4')
        if self.fp16:
            assert float(np.abs(arr).max()) < 65504.0, 'weight does not fit fp16'
            h = arr.astype('<f2')
            self.max_fp16_err = max(self.max_fp16_err, float(np.abs(h.astype('<f4') - arr).max()))
            raw = h.tobytes()
            self.bin += struct.pack('<I', FP16_TAG) + raw + b'\0' * (-len(raw) % 4)
        else:
            self.bin += struct.pack('<I', 0) + arr.tobytes()

    def raw(self, arr):
        """Untagged float32 blob (ncnn ModelBin::load type 1, e.g. biases)."""
        self.bin += np.ascontiguousarray(arr, dtype='<f4').tobytes()

    def finalize(self, out_blob, out_name='out0'):
        # rename the output blob, insert Split for multi-consumer blobs
        for L in self.layers:
            L[3] = [out_name if o == out_blob else o for o in L[3]]
        use = {}
        for L in self.layers:
            for i in L[2]:
                use[i] = use.get(i, 0) + 1
        res, cnt = [], {}
        for L in self.layers:
            ins = []
            for i in L[2]:
                if use[i] > 1:
                    k = cnt.get(i, 0)
                    cnt[i] = k + 1
                    ins.append(f'{i}_s{k}')
                else:
                    ins.append(i)
            res.append([L[0], L[1], ins, L[3], L[4]])
            for o in L[3]:
                if use.get(o, 0) > 1:
                    res.append(['Split', f'split_{o}', [o], [f'{o}_s{k}' for k in range(use[o])], ''])
        blobs = sum(len(L[3]) for L in res)
        lines = ['7767517', f'{len(res)} {blobs}']
        for typ, name, ins, outs, p in res:
            lines.append(f'{typ:<24} {name:<24} {len(ins)} {len(outs)} ' + ' '.join(ins + outs) + (' ' + p if p else ''))
        return '\n'.join(lines) + '\n'


def build(consts, fp16=True, gf=True, upsample='deconv'):
    g = NcnnGraph(fp16)

    def conv(x, tfname, stride=1, act=True):
        w = consts[f'generator/{tfname}/weights']       # HWIO
        b = consts[f'generator/{tfname}/biases']
        kh, kw, _, co = w.shape
        assert kh == kw
        p = f'0={co} 1={kh} 2=1 3={stride} 5=1 6={w.size}'
        if stride == 1:
            p += f' 4={kh // 2}'
        else:                                           # TF SAME, even input, k=3, s=2
            assert kh == 3 and stride == 2
            p += ' 4=0 15=1 14=0 16=1'
        if act:
            p += ' 9=2 -23310=1,2.000000e-01'
        o = g.add('Convolution', [x], p, name=tfname.replace('/', '_'))
        g.weight(w.transpose(3, 2, 0, 1))
        g.raw(b)
        return o

    def up2(x, c, name):
        if upsample == 'deconv':
            x = g.add('Padding', [x], '0=0 1=1 2=0 3=1 4=1', name=name + '_pad')     # replicate bottom/right
            o = g.add('DeconvolutionDepthWise', [x],
                      f'0={c} 1=3 2=1 3=2 4=1 15=2 14=1 16=2 5=0 6={c * 9} 7={c}', name=name)
            k = np.outer([.5, 1, .5], [.5, 1, .5]).astype(np.float32)
            g.weight(np.tile(k[None], (c, 1, 1)))       # 0.25 / 0.5 / 1 are exact in fp16
            return o
        # nearest x2 -> replicate pad -> 2x2 mean (identical maths)
        x = g.add('Interp', [x], '0=1 1=2.0 2=2.0', name=name + '_nn')
        x = g.add('Padding', [x], '0=0 1=1 2=0 3=1 4=1', name=name + '_pad')
        return g.add('Pooling', [x], '0=1 1=2 2=1 3=0 5=1', name=name)

    def bop(a, b, op, name=None):
        return g.add('BinaryOp', [a, b], f'0={op}', name=name)

    def bops(a, op, s, name=None):
        return g.add('BinaryOp', [a], f'0={op} 1=1 2={s:.9e}', name=name)

    def box(x, name):
        return g.add('Pooling', [x], '0=1 1=3 2=1 3=1 5=1 6=0', name=name)

    g.add('Input', [], name='in0')
    g.layers[-1][3] = ['in0']
    x = bops('in0', 3, 127.5, 'norm_div')
    x = bops(x, 1, 1.0, 'norm_sub')
    c0 = conv(x, 'Conv')
    c1 = conv(c0, 'Conv_1', 2)
    c2 = conv(c1, 'Conv_2')
    c3 = conv(c2, 'Conv_3', 2)
    h = conv(c3, 'Conv_4')
    for i in range(4):
        r = conv(h, f'block_{i}/conv1')
        r = conv(r, f'block_{i}/conv2', act=False)
        h = bop(r, h, 0, f'block_{i}_add')
    h = conv(h, 'Conv_5')
    h = up2(h, 64, 'up1')
    h = bop(h, c2, 0, 'add_up1')
    h = conv(h, 'Conv_6')
    h = conv(h, 'Conv_7')
    h = up2(h, 32, 'up2')
    h = bop(h, c0, 0, 'add_up2')
    h = conv(h, 'Conv_8')
    y = conv(h, 'Conv_9', act=False)
    if gf:
        eps = float(consts['add/y'])
        mean_x = box(x, 'gf_mean_x')
        mean_y = box(y, 'gf_mean_y')
        cov = bop(box(bop(x, y, 2, 'gf_xy'), 'gf_mean_xy'), bop(mean_x, mean_y, 2, 'gf_mxmy'), 1, 'gf_cov')
        xx = g.add('UnaryOp', [x], '0=4', name='gf_xx')
        var = bop(box(xx, 'gf_mean_xx'), g.add('UnaryOp', [mean_x], '0=4', name='gf_mxmx'), 1, 'gf_var')
        A = bop(cov, bops(var, 0, eps, 'gf_var_eps'), 3, 'gf_A')
        b = bop(mean_y, bop(A, mean_x, 2, 'gf_Amx'), 1, 'gf_b')
        y = bop(bop(box(A, 'gf_mean_A'), x, 2, 'gf_Ax'), box(b, 'gf_mean_b'), 0, 'gf_out')
    lo, hi = float(consts['clip_by_value/y']), float(consts['clip_by_value/Minimum/y'])
    y = g.add('Clip', [y], f'0={lo:.9e} 1={hi:.9e}', name='clip')
    y = bops(y, 0, 1.0, 'post_add')
    y = bops(y, 2, 127.5, 'post_mul')
    return g, y


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('pb')
    ap.add_argument('out_prefix', help='writes <out_prefix>.param and <out_prefix>.bin')
    ap.add_argument('--weights', default='fp16', choices=['fp16', 'fp32'], help='kernel storage in the .bin')
    ap.add_argument('--no-gf', action='store_true', help='drop the guided filter (NOT reference-equivalent)')
    ap.add_argument('--upsample', default='deconv', choices=['deconv', 'pool'])
    a = ap.parse_args()
    consts, nodes = load_graph(a.pb)
    check_graph(consts, nodes)
    g, y = build(consts, fp16=a.weights == 'fp16', gf=not a.no_gf, upsample=a.upsample)
    with open(a.out_prefix + '.param', 'w') as f:
        f.write(g.finalize(y))
    with open(a.out_prefix + '.bin', 'wb') as f:
        f.write(bytes(g.bin))
    extra = f', max |fp16(w)-w| = {g.max_fp16_err:.3e}' if a.weights == 'fp16' else ''
    print(f'wrote {a.out_prefix}.param + .bin ({len(g.bin)} bytes, {a.weights} kernels{extra})')
    return 0


if __name__ == '__main__':
    sys.exit(main())
