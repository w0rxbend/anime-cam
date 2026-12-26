#!/usr/bin/env python3
"""AnimeGANv3 (tf2onnx, NHWC) ONNX -> clean NCHW ncnn .param/.bin, written directly (no pnnx),
so that every layer has an ncnn Vulkan path and the result matches onnxruntime.

usage: agv3_to_ncnn.py IN.onnx OUT_PREFIX [SIZE] [--up deconv|interp]

    writes OUT_PREFIX.param and OUT_PREFIX.bin
    SIZE (default 512) is the square size used for shape inference only. Models without the
    external-attention block (large Ghibli_c1, tiny_Cute) produce the same bytes for every
    SIZE and run at any HxW that is a multiple of 8. JP_face has the attention block, whose
    Reshape bakes SIZE in, so that model is fixed-size.

Dependencies (python >= 3.9; versions are the ones this was verified with):
    numpy 2.x, onnx 1.24, onnxsim 0.9   ->  pip install numpy onnx onnxsim
ncnn itself is NOT needed to convert. tools/convert/fetch_ghibli.sh drives this script.

The converted network:
    input  blob "in0"  : planar RGB, 3 x H x W, value = pixel / 127.5 - 1
    output blob "out0" : planar RGB, 3 x H x W, range [-1, 1], same H x W as the input

Licence: the AnimeGANv3 weights are released for non-commercial use only (see
https://github.com/TachibanaYoshino/AnimeGANv3#scroll-license). Converted files inherit
those terms; do not commit them to this repository and do not embed them in the binary.

What is rewritten compared with a plain pnnx conversion:
  * boundary NHWC Transposes are dropped (see the blob layout above).
  * TF resize_bilinear (ONNX Upsample-9 'linear' / Resize 'asymmetric') is NOT ncnn's
    Interp (half-pixel); pnnx's Interp gives max_abs ~1.5 against onnxruntime. It is
    emitted as Padding(replicate, right/bottom 1) + DeconvolutionDepthWise(k=3, s=2,
    w=[.5,1,.5]x[.5,1,.5], crop l/t=1 r/b=2), which is exact for 2x and size independent.
    (--up interp: Interp(align_corner=1, out=2N-1) + Padding(replicate 1), also exact but
    fixed-size.)
  * tf.contrib LayerNorm written as ReduceMean[C,H,W]/Sub/Mul/.../Add (11 ops, JP_face)
    -> one GroupNorm(group=1, eps=1e-12, affine).
  * decomposed InstanceNorm (GlobalAveragePool based) -> InstanceNorm.
  * External-attention block (Transpose/Reshape/Squeeze/Unsqueeze/Softmax/ReduceSum)
    -> Conv1x1, Reshape(C,HW), Softmax, Reshape, Conv1x1(all ones) (=channel sum), Div,
    Conv1x1. Plain fp16 storage is fine there; do not add a per-layer featmask (31=2 on
    Softmax..Div returns NaN on ncnn Vulkan).
  * 'AdaIN' tail of Ghibli_c1 / tiny_Cute: (x-mean_x)/std_x * std_y + mean_y with
    y = conv1x1(x) -> InstanceNorm(x, affine=0) and Pooling/BinaryOp on y.
  * Conv + LeakyRelu fused (activation_type=2).
"""
import argparse
import collections
import struct

import numpy as np
import onnx
import onnxsim
from onnx import numpy_helper as nh


def attrs(n):
    d = {}
    for a in n.attribute:
        d[a.name] = (a.s.decode() if a.type == 3 else a.i if a.type == 2 else list(a.ints) if a.type == 7
                     else a.f if a.type == 1 else None)
    return d


class Emitter:
    def __init__(self):
        self.layers = []   # dict(type,name,ins,outs,params(str),weights[list of bytes])
        self.k = 0

    def blob(self):
        self.k += 1
        return f'b{self.k}'

    def add(self, typ, ins, params='', weights=(), out=None, name=None):
        out = out or self.blob()
        self.layers.append(dict(type=typ, name=name or f'{typ.lower()}_{len(self.layers)}', ins=list(ins),
                                outs=[out], params=params, weights=list(weights)))
        return out

    def finalize(self):
        """insert Split layers for blobs with several consumers"""
        cnt = {}
        for l in self.layers:
            for i in l['ins']:
                cnt[i] = cnt.get(i, 0) + 1
        out = []
        ren = {}   # blob -> list of split outputs still unused
        for l in self.layers:
            l = dict(l)
            l['ins'] = [ren[i].pop(0) if i in ren else i for i in l['ins']]
            out.append(l)
            for o in l['outs']:
                if cnt.get(o, 0) > 1:
                    outs = [f'{o}_s{j}' for j in range(cnt[o])]
                    out.append(dict(type='Split', name=f'split_{o}', ins=[o], outs=list(outs), params='', weights=[]))
                    ren[o] = outs
        return out


def tagged(w):   # ncnn weight blob with the "raw float32" flag
    return struct.pack('<I', 0) + np.ascontiguousarray(w, np.float32).tobytes()


def raw(w):
    return np.ascontiguousarray(w, np.float32).tobytes()


def convert(path, prefix, S=512, up='deconv'):
    m = onnx.load(path)
    inits = {i.name for i in m.graph.initializer}
    inp = [i.name for i in m.graph.input if i.name not in inits][0]
    m, ok = onnxsim.simplify(m, overwrite_input_shapes={inp: [1, S, S, 3]})
    assert ok
    g = m.graph
    W = {i.name: nh.to_array(i) for i in g.initializer}
    for n in g.node:
        if n.op_type == 'Constant':
            W[n.output[0]] = nh.to_array(n.attribute[0].t)
    vi = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(g.value_info) + list(g.input) + list(g.output)}
    cons = {}
    for n in g.node:
        for i in dict.fromkeys(n.input):
            cons.setdefault(i, []).append(n)
    outname = g.output[0].name

    def only(name, op=None):
        c = cons.get(name, [])
        assert len(c) == 1, (name, [x.op_type for x in c])
        if op: assert c[0].op_type == op, (name, c[0].op_type, op)
        return c[0]

    def find(name, op):
        c = [x for x in cons.get(name, []) if x.op_type == op]
        assert len(c) == 1, (name, op, [x.op_type for x in cons.get(name, [])])
        return c[0]

    E = Emitter()
    B = {inp: 'in0'}      # onnx tensor -> ncnn blob
    E.layers.append(dict(type='Input', name='in0', ins=[], outs=['in0'], params='', weights=[]))
    done = set()
    stats = dict(groupnorm=0, instnorm=0, adain=0, attention=0, upsample=0, fused_act=0)

    def mark(*ns):
        for n in ns: done.add(id(n))

    def emit_conv(n, x, act=None):
        w = W[n.input[1]]; a = attrs(n)
        assert a.get('group', 1) == 1 and a.get('dilations', [1, 1]) == [1, 1]
        assert a.get('pads', [0, 0, 0, 0]) == [0, 0, 0, 0] and a.get('auto_pad', 'NOTSET') in ('NOTSET', 'VALID')
        bias = W[n.input[2]] if len(n.input) > 2 else None
        p = f'0={w.shape[0]} 1={w.shape[3]} 11={w.shape[2]} 2=1 3={a["strides"][1]} 13={a["strides"][0]} 4=0 5={int(bias is not None)} 6={w.size}'
        if act is not None:
            p += f' 9=2 -23310=1,{act:.6e}'
        ws = [tagged(w)] + ([raw(bias)] if bias is not None else [])
        return E.add('Convolution', [x], p, ws)

    def norm_chain(n1):
        """n1: ReduceMean/GlobalAveragePool giving the mean of x. Returns dict describing the chain."""
        x = n1.input[0]; mname = n1.output[0]
        sub = [c for c in cons[mname] if c.op_type == 'Sub' and c.input[0] == x][0]
        sq = find(sub.output[0], 'Mul')
        assert sq.op_type == 'Mul' and sq.input[0] == sq.input[1]
        n2 = only(sq.output[0]); assert n2.op_type == n1.op_type
        add = only(n2.output[0], 'Add'); eps = float(W[add.input[1]].ravel()[0])
        sqrt = only(add.output[0], 'Sqrt')
        nxt = only(sqrt.output[0])
        return dict(x=x, mean=mname, sub=sub, sq=sq, n2=n2, add=add, eps=eps, sqrt=sqrt, nxt=nxt)

    for n in g.node:
        if id(n) in done or n.op_type == 'Constant':
            continue
        t = n.op_type; a = attrs(n)
        if t == 'Pad':
            pads = a.get('pads') or W[n.input[1]].tolist()
            assert a['mode'] == 'reflect'
            shp = vi[n.input[0]]
            if n.input[0] == inp:      # NHWC
                assert pads[0] == pads[3] == pads[4] == pads[7] == 0
                top, left, bottom, right = pads[1], pads[2], pads[5], pads[6]
            else:                      # NCHW
                assert pads[0] == pads[1] == pads[4] == pads[5] == 0
                top, left, bottom, right = pads[2], pads[3], pads[6], pads[7]
            if top == left == bottom == right == 0:
                B[n.output[0]] = B[n.input[0]]
            else:
                B[n.output[0]] = E.add('Padding', [B[n.input[0]]], f'0={top} 1={bottom} 2={left} 3={right} 4=2')
        elif t == 'Transpose':
            src = n.input[0]
            if a['perm'] == [0, 3, 1, 2] and vi[src][3] == 3 and src in B:           # input NHWC->NCHW
                B[n.output[0]] = B[src]
            elif a['perm'] == [0, 2, 3, 1] and n.output[0] == outname:               # output NCHW->NHWC
                B[outname] = B[src]
            elif a['perm'] == [0, 2, 3, 1] and only(n.output[0]).op_type == 'Reshape':  # external attention
                C, H, Wd = vi[src][1:]
                chain = [n]
                cur = n
                ops = ['Reshape', 'Transpose', 'Conv', 'Squeeze', 'Softmax', 'Transpose']
                for op in ops:
                    cur = only(cur.output[0], op); chain.append(cur)
                conv1 = chain[3]; sm = chain[5]; tr = chain[6]
                assert attrs(sm)['axis'] == 2
                rs = find(tr.output[0], 'ReduceSum'); assert attrs(rs)['axes'] == [2]
                addn = only(rs.output[0], 'Add')
                eps = float([W[i] for i in addn.input if i in W][0])
                div = only(addn.output[0], 'Div'); assert div.input[0] == tr.output[0]
                cur = div; tail = []
                for op in ['Unsqueeze', 'Transpose', 'Conv', 'Squeeze', 'Transpose', 'Reshape', 'Transpose']:
                    cur = only(cur.output[0], op); tail.append(cur)
                conv2 = tail[2]
                mark(*chain, rs, addn, div, *tail)
                b = emit_conv(conv1, B[src])
                b = E.add('Reshape', [b], f'0={H * Wd} 1={C}')
                b = E.add('Softmax', [b], '0=1 1=1')
                b = E.add('Reshape', [b], f'0={Wd} 1={H} 2={C}')
                ones = np.ones((C, C, 1, 1), np.float32)
                s = E.add('Convolution', [b], f'0={C} 1=1 11=1 2=1 3=1 13=1 4=0 5=1 6={C * C}',
                          [tagged(ones), raw(np.full(C, eps, np.float32))])
                b = E.add('BinaryOp', [b, s], '0=3')
                b = emit_conv(conv2, b)
                B[cur.output[0]] = b
                stats['attention'] += 1
            else:
                raise RuntimeError('unhandled Transpose ' + n.name)
        elif t == 'Conv':
            c = cons.get(n.output[0], [])
            if len(c) == 1 and c[0].op_type == 'LeakyRelu':
                B[c[0].output[0]] = emit_conv(n, B[n.input[0]], act=attrs(c[0])['alpha'])
                mark(c[0]); stats['fused_act'] += 1
            else:
                B[n.output[0]] = emit_conv(n, B[n.input[0]])
        elif t == 'LeakyRelu':
            B[n.output[0]] = E.add('ReLU', [B[n.input[0]]], f'0={a["alpha"]:.6e}')
        elif t == 'Tanh':
            B[n.output[0]] = E.add('TanH', [B[n.input[0]]])
        elif t == 'Add':
            assert n.input[0] in B and n.input[1] in B, n.name
            assert vi[n.input[0]] == vi[n.input[1]]
            B[n.output[0]] = E.add('BinaryOp', [B[n.input[0]], B[n.input[1]]], '0=0')
        elif t in ('Upsample', 'Resize'):
            x = n.input[0]; C, H, Wd = vi[x][1:]
            assert vi[n.output[0]][2:] == [2 * H, 2 * Wd] and a['mode'] == 'linear'
            if t == 'Resize': assert a['coordinate_transformation_mode'] == 'asymmetric'
            if up == 'deconv':
                p = E.add('Padding', [B[x]], '0=0 1=1 2=0 3=1 4=1')
                k1 = np.array([0.5, 1.0, 0.5], np.float32)
                k = np.tile(np.outer(k1, k1)[None], (C, 1, 1))
                B[n.output[0]] = E.add('DeconvolutionDepthWise', [p],
                                       f'0={C} 1=3 11=3 2=1 3=2 13=2 4=1 15=2 14=1 16=2 5=0 6={C * 9} 7={C}', [tagged(k)])
            else:
                p = E.add('Interp', [B[x]], f'0=2 3={2 * H - 1} 4={2 * Wd - 1} 6=1')
                B[n.output[0]] = E.add('Padding', [p], '0=0 1=1 2=0 3=1 4=1')
            stats['upsample'] += 1
        elif t in ('ReduceMean', 'GlobalAveragePool'):
            ch = norm_chain(n)
            x = ch['x']; C = vi[x][1]
            if ch['nxt'].op_type == 'Reciprocal':
                rec = ch['nxt']
                mg = only(rec.output[0], 'Mul'); gamma = W[[i for i in mg.input if i in W][0]].ravel()
                mm = [c for c in cons[mg.output[0]] if c.input[0] == ch['mean'] or c.input[1] == ch['mean']][0]
                sb = only(mm.output[0], 'Sub'); beta = W[sb.input[0]].ravel()
                mx = [c for c in cons[mg.output[0]] if c is not mm][0]; assert x in mx.input
                fin = only(mx.output[0], 'Add'); assert sb.output[0] in fin.input
                mark(ch['sub'], ch['sq'], ch['n2'], ch['add'], ch['sqrt'], rec, mg, mm, sb, mx, fin)
                assert gamma.size == C and beta.size == C
                if t == 'ReduceMean':
                    assert sorted(a['axes']) == [1, 2, 3]
                    B[fin.output[0]] = E.add('GroupNorm', [B[x]], f'0=1 1={C} 2={ch["eps"]:.6e} 3=1', [raw(gamma), raw(beta)])
                    stats['groupnorm'] += 1
                else:
                    B[fin.output[0]] = E.add('InstanceNorm', [B[x]], f'0={C} 1={ch["eps"]:.6e} 2=1', [raw(gamma), raw(beta)])
                    stats['instnorm'] += 1
            else:
                # AdaIN tail. this chain is either on x (its Sub also feeds Transpose->Div) or on y=conv1x1(x)
                assert ch['nxt'].op_type == 'Reshape' and t == 'GlobalAveragePool'
                mark(ch['sub'], ch['sq'], ch['n2'], ch['add'], ch['sqrt'], ch['nxt'])
                subc = cons[ch['sub'].output[0]]
                if len(subc) == 2:     # x branch
                    tr = [c for c in subc if c.op_type == 'Transpose'][0]
                    div = only(tr.output[0], 'Div'); assert div.input[1] == ch['nxt'].output[0]
                    mark(tr, div)
                    B[div.output[0]] = E.add('InstanceNorm', [B[x]], f'0={C} 1={ch["eps"]:.6e} 2=0')
                else:                  # y branch: out = xn * std_y + mean_y
                    mul = only(ch['nxt'].output[0], 'Mul'); xn = [i for i in mul.input if i != ch['nxt'].output[0]][0]
                    tr = only(mul.output[0], 'Transpose'); fin = only(tr.output[0], 'Add'); assert ch['mean'] in fin.input
                    mark(mul, tr, fin)
                    my = E.add('Pooling', [B[x]], '0=1 4=1')
                    dy = E.add('BinaryOp', [B[x], my], '0=1')
                    sqy = E.add('UnaryOp', [dy], '0=4')
                    vy = E.add('Pooling', [sqy], '0=1 4=1')
                    vy = E.add('BinaryOp', [vy], f'0=0 1=1 2={ch["eps"]:.6e}')
                    sy = E.add('UnaryOp', [vy], '0=5')
                    o = E.add('BinaryOp', [B[xn], sy], '0=2')
                    B[fin.output[0]] = E.add('BinaryOp', [o, my], '0=0')
                    stats['adain'] += 1
        else:
            raise RuntimeError(f'unhandled op {t} {n.name}')

    # rename output
    ob = B[outname]
    for l in E.layers:
        l['outs'] = ['out0' if o == ob else o for o in l['outs']]
        l['ins'] = ['out0' if o == ob else o for o in l['ins']]
    layers = E.finalize()
    nblobs = sum(len(l['outs']) for l in layers)
    with open(prefix + '.param', 'w') as f:
        f.write(f'7767517\n{len(layers)} {nblobs}\n')
        for l in layers:
            f.write(f"{l['type']:<24} {l['name']:<24} {len(l['ins'])} {len(l['outs'])} {' '.join(l['ins'] + l['outs'])} {l['params']}".rstrip() + '\n')
    with open(prefix + '.bin', 'wb') as f:
        for l in layers:
            for w in l['weights']:
                f.write(w)
    print(prefix, 'layers', len(layers), dict(collections.Counter(l['type'] for l in layers)), stats)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='AnimeGANv3 ONNX -> ncnn .param/.bin')
    ap.add_argument('onnx')
    ap.add_argument('prefix', help='output prefix; writes PREFIX.param and PREFIX.bin')
    ap.add_argument('size', type=int, nargs='?', default=512, help='shape-inference size (default 512)')
    ap.add_argument('--up', default='deconv', choices=['deconv', 'interp'])
    a = ap.parse_args()
    convert(a.onnx, a.prefix, a.size, a.up)
