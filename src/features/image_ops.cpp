#include "features/image_ops.hpp"

#include "features/parallel_for.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>

namespace acam {

namespace {

constexpr int kFracBits = 24;                 // sub-pixel precision of warp coordinates
constexpr double kFracOne = 16777216.0;       // 2^24
constexpr double kMaxCoord = 1.0e9;           // |source coordinate| limit (keeps int64 math exact)
constexpr int kRowGrain = 16;                 // minimum rows per parallel task (resize, warps)
constexpr int kMirrorRowGrain = 64;           // ... for the cheap per-row loops
constexpr int kBlendRowGrain = 32;

bool valid_image(const void* p, int w, int h, int stride, int channels) {
    return p != nullptr && w > 0 && h > 0 && w <= kMaxImageSide && h <= kMaxImageSide &&
           stride >= w * channels;
}

// ---------------------------------------------------------------- resize ----

// The two byte-wise inner loops below work on fixed-size blocks through a local
// buffer: with a constant trip count and no possible aliasing the compiler
// vectorises them with 16-bit lanes even at -O2 (baseline SSE2).
constexpr int kBlock = 256;

// d[i] = (a[i] * w0 + b[i] * w1) / 65536 / 256 rounded; a, b are 8.8 fixed point,
// w0 + w1 == 65536 with both weights in 1..65535.
void vlerp_row(const uint16_t* a, const uint16_t* b, uint32_t w0, uint32_t w1, uint8_t* d, int n) {
    int i = 0;
    for (; i + kBlock <= n; i += kBlock) {
        uint8_t tmp[kBlock];
        for (int k = 0; k < kBlock; ++k) {
            const uint16_t hi_a = static_cast<uint16_t>((static_cast<uint32_t>(a[i + k]) * w0) >> 16);
            const uint16_t hi_b = static_cast<uint16_t>((static_cast<uint32_t>(b[i + k]) * w1) >> 16);
            tmp[k] = static_cast<uint8_t>(static_cast<uint16_t>(hi_a + hi_b + 128U) >> 8);
        }
        std::memcpy(d + i, tmp, kBlock);
    }
    for (; i < n; ++i) {
        const uint32_t hi_a = (static_cast<uint32_t>(a[i]) * w0) >> 16;
        const uint32_t hi_b = (static_cast<uint32_t>(b[i]) * w1) >> 16;
        d[i] = static_cast<uint8_t>((hi_a + hi_b + 128U) >> 8);
    }
}

// d[i] = (a[i] + 128) >> 8 for 8.8 fixed point input.
void vcopy_row(const uint16_t* a, uint8_t* d, int n) {
    int i = 0;
    for (; i + kBlock <= n; i += kBlock) {
        uint8_t tmp[kBlock];
        for (int k = 0; k < kBlock; ++k) {
            tmp[k] = static_cast<uint8_t>(static_cast<uint16_t>(a[i + k] + 128U) >> 8);
        }
        std::memcpy(d + i, tmp, kBlock);
    }
    for (; i < n; ++i) {
        d[i] = static_cast<uint8_t>((a[i] + 128U) >> 8);
    }
}

// d[i] = (a[i] * wa + b[i] * wb + 128) >> 8 with wa + wb == 256. d may alias a or b.
void blend_row(const uint8_t* a, const uint8_t* b, uint32_t wa, uint32_t wb, uint8_t* d, size_t n) {
    const uint16_t ka = static_cast<uint16_t>(wa);
    const uint16_t kb = static_cast<uint16_t>(wb);
    size_t i = 0;
    for (; i + kBlock <= n; i += kBlock) {
        uint8_t ta[kBlock];
        uint8_t tb[kBlock];
        std::memcpy(ta, a + i, kBlock);
        std::memcpy(tb, b + i, kBlock);
        for (int k = 0; k < kBlock; ++k) {
            ta[k] = static_cast<uint8_t>(static_cast<uint16_t>(ta[k] * ka + tb[k] * kb + 128U) >> 8);
        }
        std::memcpy(d + i, ta, kBlock);
    }
    for (; i < n; ++i) {
        d[i] = static_cast<uint8_t>((a[i] * wa + b[i] * wb + 128U) >> 8);
    }
}

struct AxisTable {
    std::vector<int> i0; // first tap index (pixels)
    std::vector<int> i1; // second tap index (pixels)
    std::vector<uint16_t> f; // weight of the second tap, 0..256
};

AxisTable make_axis(int src_n, int dst_n) {
    AxisTable t;
    t.i0.resize(static_cast<size_t>(dst_n));
    t.i1.resize(static_cast<size_t>(dst_n));
    t.f.resize(static_cast<size_t>(dst_n));
    const double ratio = static_cast<double>(src_n) / static_cast<double>(dst_n);
    for (int i = 0; i < dst_n; ++i) {
        double s = (static_cast<double>(i) + 0.5) * ratio - 0.5;
        s = std::clamp(s, 0.0, static_cast<double>(src_n - 1));
        int a = static_cast<int>(s);
        int w = static_cast<int>(std::lround((s - static_cast<double>(a)) * 256.0));
        if (w >= 256) {
            w = 0;
            ++a;
        }
        a = std::min(a, src_n - 1);
        const int b = std::min(a + 1, src_n - 1);
        t.i0[static_cast<size_t>(i)] = a;
        t.i1[static_cast<size_t>(i)] = b;
        t.f[static_cast<size_t>(i)] = static_cast<uint16_t>(w);
    }
    return t;
}

// Horizontal pass of one source row into 8.8 fixed point.
template <int C>
void hresize_row(const uint8_t* s, const AxisTable& xt, int dst_w, uint16_t* out) {
    const int* i0 = xt.i0.data();
    const int* i1 = xt.i1.data();
    const uint16_t* f = xt.f.data();
    for (int x = 0; x < dst_w; ++x) {
        const uint8_t* p0 = s + static_cast<ptrdiff_t>(i0[x]) * C;
        const uint8_t* p1 = s + static_cast<ptrdiff_t>(i1[x]) * C;
        const unsigned w1 = f[x];
        const unsigned w0 = 256U - w1;
        for (int c = 0; c < C; ++c) {
            out[x * C + c] = static_cast<uint16_t>(p0[c] * w0 + p1[c] * w1);
        }
    }
}

template <int C>
bool resize_bilinear(const uint8_t* src, int sw, int sh, int sstride,
                     uint8_t* dst, int dw, int dh, int dstride, int threads) {
    if (!valid_image(src, sw, sh, sstride, C) || !valid_image(dst, dw, dh, dstride, C)) {
        return false;
    }
    if (sw == dw && sh == dh) {
        for (int y = 0; y < dh; ++y) {
            std::memcpy(dst + static_cast<ptrdiff_t>(y) * dstride,
                        src + static_cast<ptrdiff_t>(y) * sstride, static_cast<size_t>(dw) * C);
        }
        return true;
    }
    const AxisTable xt = make_axis(sw, dw);
    const AxisTable yt = make_axis(sh, dh);
    const int n = dw * C;

    parallel_for(0, dh, threads, kRowGrain, [&](int y_lo, int y_hi) {
        // Two cached horizontally-resized source rows per task.
        std::vector<uint16_t> buf(static_cast<size_t>(n) * 2);
        uint16_t* row_a = buf.data();
        uint16_t* row_b = buf.data() + n;
        int have_a = -1;
        int have_b = -1;
        for (int y = y_lo; y < y_hi; ++y) {
            const int ya = yt.i0[static_cast<size_t>(y)];
            const int yb = yt.i1[static_cast<size_t>(y)];
            if (have_a != ya) {
                if (have_b == ya) {
                    std::swap(row_a, row_b);
                    std::swap(have_a, have_b);
                } else {
                    hresize_row<C>(src + static_cast<ptrdiff_t>(ya) * sstride, xt, dw, row_a);
                    have_a = ya;
                }
            }
            const uint32_t w1 = static_cast<uint32_t>(yt.f[static_cast<size_t>(y)]) * 256U; // 0..65280
            const bool need_b = w1 != 0U && yb != ya;
            if (need_b && have_b != yb) {
                hresize_row<C>(src + static_cast<ptrdiff_t>(yb) * sstride, xt, dw, row_b);
                have_b = yb;
            }
            uint8_t* d = dst + static_cast<ptrdiff_t>(y) * dstride;
            if (!need_b) {
                vcopy_row(row_a, d, n);
            } else {
                vlerp_row(row_a, row_b, 65536U - w1, w1, d, n);
            }
        }
    });
    return true;
}

// ------------------------------------------------------------ warp shared ----

struct Map {
    // source = (a*x + b*y + tx, c*x + d*y + ty), double precision
    double a = 1.0, b = 0.0, tx = 0.0, c = 0.0, d = 1.0, ty = 0.0;
};

bool to_map(const Affine& m, Map& out) {
    if (!m.finite()) {
        return false;
    }
    out = Map{m.a, m.b, m.tx, m.c, m.d, m.ty};
    return true;
}

bool invert_map(const Map& m, Map& out) {
    const double det = m.a * m.d - m.b * m.c;
    if (!std::isfinite(det) || std::fabs(det) < 1e-12) {
        return false;
    }
    const double inv = 1.0 / det;
    Map r;
    r.a = m.d * inv;
    r.b = -m.b * inv;
    r.c = -m.c * inv;
    r.d = m.a * inv;
    r.tx = -(r.a * m.tx + r.b * m.ty);
    r.ty = -(r.c * m.tx + r.d * m.ty);
    if (!std::isfinite(r.a) || !std::isfinite(r.b) || !std::isfinite(r.c) || !std::isfinite(r.d) ||
        !std::isfinite(r.tx) || !std::isfinite(r.ty)) {
        return false;
    }
    out = r;
    return true;
}

// Largest source coordinate magnitude the map can produce over a w x h grid.
bool map_in_range(const Map& m, int w, int h) {
    const double ex = static_cast<double>(w);
    const double ey = static_cast<double>(h);
    const double u = std::fabs(m.a) * ex + std::fabs(m.b) * ey + std::fabs(m.tx);
    const double v = std::fabs(m.c) * ex + std::fabs(m.d) * ey + std::fabs(m.ty);
    return std::isfinite(u) && std::isfinite(v) && u < kMaxCoord && v < kMaxCoord;
}

int64_t to_fixed(double v) {
    return static_cast<int64_t>(std::llround(v * kFracOne));
}

// Narrow [x0, x1) to the x for which lo <= u0 + du * x <= hi. An empty result
// is returned as [x0, x0) with the ORIGINAL x0, so callers can always process
// [original x0, x0) and [x1, original x1) as the "outside" parts.
void clip_interval(double u0, double du, double lo, double hi, int& x0, int& x1) {
    if (x1 <= x0) {
        x1 = x0;
        return;
    }
    if (std::fabs(du) < 1e-12) {
        if (!(u0 >= lo && u0 <= hi)) {
            x1 = x0;
        }
        return;
    }
    double xa = (lo - u0) / du;
    double xb = (hi - u0) / du;
    if (xa > xb) {
        std::swap(xa, xb);
    }
    xa = std::clamp(xa, -1.0e9, 1.0e9);
    xb = std::clamp(xb, -1.0e9, 1.0e9);
    const int n0 = std::max(x0, static_cast<int>(std::ceil(xa)));
    const int n1 = std::min(x1, static_cast<int>(std::floor(xb)) + 1);
    if (n1 <= n0) {
        x1 = x0;
        return;
    }
    x0 = n0;
    x1 = n1;
}

// Shrink [x0, x1) until the fixed-point coordinates at both ends have their
// integer part inside [lo, hi] (coordinates are monotonic in x, so the interior
// follows). Guards the unchecked fast paths against rounding at the interval ends.
void tighten(int64_t u0, int64_t du, int lo, int hi, int& x0, int& x1) {
    auto inside = [&](int x) {
        const int64_t i = (u0 + du * x) >> kFracBits;
        return i >= lo && i <= hi;
    };
    while (x0 < x1 && !inside(x0)) {
        ++x0;
    }
    while (x1 > x0 && !inside(x1 - 1)) {
        --x1;
    }
}

// The 8 fractional bits below the integer part of a fixed-point coordinate: the
// bilinear weight (0..255) of the next pixel.
inline uint32_t frac8(int64_t coord) {
    return static_cast<uint32_t>(coord >> (kFracBits - 8)) & 0xFFU;
}

struct Image3 {
    const uint8_t* data = nullptr;
    int w = 0;
    int h = 0;
    int stride = 0;
};

// Bilinear sample with all four taps known to be inside. Returns 8.8 fixed point
// per channel in out[3] (0..65280).
inline void sample_inside(const Image3& s, int64_t u, int64_t v, uint32_t out[3]) {
    const int iu = static_cast<int>(u >> kFracBits);
    const int iv = static_cast<int>(v >> kFracBits);
    const uint32_t fu = frac8(u);
    const uint32_t fv = frac8(v);
    const uint8_t* p = s.data + static_cast<ptrdiff_t>(iv) * s.stride + static_cast<ptrdiff_t>(iu) * 3;
    const uint8_t* q = p + s.stride;
    const uint32_t w00 = (256U - fu) * (256U - fv);
    const uint32_t w10 = fu * (256U - fv);
    const uint32_t w01 = (256U - fu) * fv;
    const uint32_t w11 = fu * fv;
    for (int c = 0; c < 3; ++c) {
        out[c] = (p[c] * w00 + p[3 + c] * w10 + q[c] * w01 + q[3 + c] * w11 + 128U) >> 8;
    }
}

// Same with per-tap border handling.
inline void sample_border(const Image3& s, int64_t u, int64_t v, BorderMode mode, Rgb8 border,
                          uint32_t out[3]) {
    const int64_t iu = u >> kFracBits;
    const int64_t iv = v >> kFracBits;
    const uint32_t fu = frac8(u);
    const uint32_t fv = frac8(v);
    const uint8_t bc[3] = {border.c0, border.c1, border.c2};
    const uint8_t* taps[4];
    for (int k = 0; k < 4; ++k) {
        int64_t x = iu + (k & 1);
        int64_t y = iv + (k >> 1);
        if (mode == BorderMode::Replicate) {
            x = std::clamp<int64_t>(x, 0, s.w - 1);
            y = std::clamp<int64_t>(y, 0, s.h - 1);
        }
        if (x < 0 || y < 0 || x >= s.w || y >= s.h) {
            taps[k] = bc;
        } else {
            taps[k] = s.data + static_cast<ptrdiff_t>(y) * s.stride + static_cast<ptrdiff_t>(x) * 3;
        }
    }
    const uint32_t w00 = (256U - fu) * (256U - fv);
    const uint32_t w10 = fu * (256U - fv);
    const uint32_t w01 = (256U - fu) * fv;
    const uint32_t w11 = fu * fv;
    for (int c = 0; c < 3; ++c) {
        out[c] = (taps[0][c] * w00 + taps[1][c] * w10 + taps[2][c] * w01 + taps[3][c] * w11 + 128U) >> 8;
    }
}

// Add one bilinear sample per destination pixel of a row into acc (8.8 per
// channel). (u0, v0) is the source position of x = 0, (du, dv) the step per x.
void accumulate_row(const Image3& s, double u0, double v0, double du, double dv, int dst_w,
                    BorderMode mode, Rgb8 border, uint32_t* acc) {
    int x0 = 0;
    int x1 = dst_w;
    clip_interval(u0, du, 0.0, static_cast<double>(s.w - 1), x0, x1);
    clip_interval(v0, dv, 0.0, static_cast<double>(s.h - 1), x0, x1);
    const int64_t fu0 = to_fixed(u0);
    const int64_t fv0 = to_fixed(v0);
    const int64_t fdu = to_fixed(du);
    const int64_t fdv = to_fixed(dv);
    if (s.w >= 2 && s.h >= 2) {
        tighten(fu0, fdu, 0, s.w - 2, x0, x1);
        tighten(fv0, fdv, 0, s.h - 2, x0, x1);
    } else {
        x1 = x0;
    }
    uint32_t px[3];
    // [0, x0) and [x1, dst_w): at least one tap may fall outside the source.
    const auto border_run = [&](int xa, int xb) {
        for (int x = xa; x < xb; ++x) {
            sample_border(s, fu0 + fdu * x, fv0 + fdv * x, mode, border, px);
            acc[x * 3] += px[0];
            acc[x * 3 + 1] += px[1];
            acc[x * 3 + 2] += px[2];
        }
    };
    border_run(0, x0);
    int64_t u = fu0 + fdu * x0;
    int64_t v = fv0 + fdv * x0;
    for (int x = x0; x < x1; ++x) {
        sample_inside(s, u, v, px);
        acc[x * 3] += px[0];
        acc[x * 3 + 1] += px[1];
        acc[x * 3 + 2] += px[2];
        u += fdu;
        v += fdv;
    }
    border_run(x1, dst_w);
}

// The alpha plane composite_face() pastes with: one byte per crop pixel, or no
// plane at all (data == nullptr) for "255 everywhere inside the crop".
struct CropMask {
    const uint8_t* data = nullptr;
    int stride = 0;
    int w = 0; // crop size
    int h = 0;
};

// Bilinear mask sample (0..255) with zero outside the crop.
inline uint32_t mask_border(const CropMask& mask, int64_t u, int64_t v) {
    const int64_t iu = u >> kFracBits;
    const int64_t iv = v >> kFracBits;
    const uint32_t fu = frac8(u);
    const uint32_t fv = frac8(v);
    const auto tap = [&mask](int64_t x, int64_t y) -> uint32_t {
        if (x < 0 || y < 0 || x >= mask.w || y >= mask.h) {
            return 0U;
        }
        return mask.data != nullptr ? mask.data[static_cast<ptrdiff_t>(y) * mask.stride + x] : 255U;
    };
    const uint32_t sum = tap(iu, iv) * (256U - fu) * (256U - fv) + tap(iu + 1, iv) * fu * (256U - fv) +
                         tap(iu, iv + 1) * (256U - fu) * fv + tap(iu + 1, iv + 1) * fu * fv;
    return (sum + 32768U) >> 16;
}

// Same with all four taps known to be inside the crop.
inline uint32_t mask_inside(const CropMask& mask, int64_t u, int64_t v) {
    if (mask.data == nullptr) {
        return 255U;
    }
    const int iu = static_cast<int>(u >> kFracBits);
    const int iv = static_cast<int>(v >> kFracBits);
    const uint32_t fu = frac8(u);
    const uint32_t fv = frac8(v);
    const uint8_t* p = mask.data + static_cast<ptrdiff_t>(iv) * mask.stride + iu;
    const uint8_t* q = p + mask.stride;
    const uint32_t sum = p[0] * (256U - fu) * (256U - fv) + p[1] * fu * (256U - fv) +
                         q[0] * (256U - fu) * fv + q[1] * fu * fv;
    return (sum + 32768U) >> 16;
}

// d = d + alpha * (px - d) for one pixel. px: 8.8 colour, m: mask 0..255,
// gain: strength * fade as 0..256.
inline void blend_pixel(uint8_t* d, const uint32_t px[3], uint32_t m, uint32_t gain) {
    const uint32_t alpha = (m * gain * 257U + 32768U) >> 16; // 0..256
    for (int c = 0; c < 3; ++c) {
        const uint32_t s8 = (px[c] + 128U) >> 8;
        d[c] = static_cast<uint8_t>((s8 * alpha + d[c] * (256U - alpha) + 128U) >> 8);
    }
}

// Frame pixels a crop_w x crop_h crop can reach when pasted with `fwd`
// (crop -> frame): the bounding box of the crop area widened by the one-pixel
// bilinear fringe, i.e. crop coordinates (-1, crop_w) x (-1, crop_h), clipped to
// the frame.
enum class Footprint {
    Invalid, // a corner does not map to a finite position
    Empty,   // entirely outside the frame
    Visible, // x0..y1 hold the inclusive-exclusive pixel box
};

Footprint crop_footprint(const Map& fwd, int crop_w, int crop_h, int frame_w, int frame_h,
                         int& x0, int& x1, int& y0, int& y1) {
    double min_x = 1e300, max_x = -1e300, min_y = 1e300, max_y = -1e300;
    const double corners[4][2] = {
        {-1.0, -1.0},
        {static_cast<double>(crop_w), -1.0},
        {-1.0, static_cast<double>(crop_h)},
        {static_cast<double>(crop_w), static_cast<double>(crop_h)},
    };
    for (const auto& p : corners) {
        const double x = fwd.a * p[0] + fwd.b * p[1] + fwd.tx;
        const double y = fwd.c * p[0] + fwd.d * p[1] + fwd.ty;
        if (!std::isfinite(x) || !std::isfinite(y)) {
            return Footprint::Invalid;
        }
        min_x = std::min(min_x, x);
        max_x = std::max(max_x, x);
        min_y = std::min(min_y, y);
        max_y = std::max(max_y, y);
    }
    if (max_x < 0.0 || max_y < 0.0 || min_x > frame_w - 1.0 || min_y > frame_h - 1.0) {
        return Footprint::Empty;
    }
    x0 = static_cast<int>(std::max(0.0, std::ceil(min_x)));
    x1 = static_cast<int>(std::min(static_cast<double>(frame_w - 1), std::floor(max_x))) + 1;
    y0 = static_cast<int>(std::max(0.0, std::ceil(min_y)));
    y1 = static_cast<int>(std::min(static_cast<double>(frame_h - 1), std::floor(max_y))) + 1;
    return x1 > x0 && y1 > y0 ? Footprint::Visible : Footprint::Empty;
}

} // namespace

bool resize_bilinear_rgb(const uint8_t* src, int src_w, int src_h, int src_stride,
                         uint8_t* dst, int dst_w, int dst_h, int dst_stride, int threads) {
    return resize_bilinear<3>(src, src_w, src_h, src_stride, dst, dst_w, dst_h, dst_stride, threads);
}

bool resize_bilinear_gray(const uint8_t* src, int src_w, int src_h, int src_stride,
                          uint8_t* dst, int dst_w, int dst_h, int dst_stride, int threads) {
    return resize_bilinear<1>(src, src_w, src_h, src_stride, dst, dst_w, dst_h, dst_stride, threads);
}

bool mirror_horizontal_rgb(uint8_t* img, int w, int h, int stride, int threads) {
    if (!valid_image(img, w, h, stride, 3)) {
        return false;
    }
    parallel_for(0, h, threads, kMirrorRowGrain, [&](int y_lo, int y_hi) {
        for (int y = y_lo; y < y_hi; ++y) {
            uint8_t* l = img + static_cast<ptrdiff_t>(y) * stride;
            uint8_t* r = l + static_cast<ptrdiff_t>(w - 1) * 3;
            for (int i = 0; i < w / 2; ++i) {
                const uint8_t t0 = l[0];
                const uint8_t t1 = l[1];
                const uint8_t t2 = l[2];
                l[0] = r[0];
                l[1] = r[1];
                l[2] = r[2];
                r[0] = t0;
                r[1] = t1;
                r[2] = t2;
                l += 3;
                r -= 3;
            }
        }
    });
    return true;
}

bool warp_affine_rgb(const uint8_t* src, int src_w, int src_h, int src_stride,
                     uint8_t* dst, int dst_w, int dst_h, int dst_stride,
                     const Affine& dst_to_src, BorderMode border, Rgb8 border_color,
                     int supersample, int threads) {
    if (!valid_image(src, src_w, src_h, src_stride, 3) || !valid_image(dst, dst_w, dst_h, dst_stride, 3)) {
        return false;
    }
    Map m;
    if (!to_map(dst_to_src, m) || !map_in_range(m, dst_w + 1, dst_h + 1)) {
        return false;
    }
    int n = supersample;
    if (n <= 0) {
        // Source pixels covered by one destination pixel along each axis.
        const double scale = std::sqrt(std::fabs(m.a * m.d - m.b * m.c));
        n = scale > 3.2 ? 4 : scale > 2.2 ? 3 : scale > 1.25 ? 2 : 1;
    }
    n = std::clamp(n, 1, 4);
    const Image3 s{src, src_w, src_h, src_stride};
    const uint32_t div = static_cast<uint32_t>(n * n) * 256U;
    const uint32_t half = div / 2U;

    parallel_for(0, dst_h, threads, kRowGrain, [&](int y_lo, int y_hi) {
        std::vector<uint32_t> acc(static_cast<size_t>(dst_w) * 3);
        for (int y = y_lo; y < y_hi; ++y) {
            std::fill(acc.begin(), acc.end(), 0U);
            for (int sy = 0; sy < n; ++sy) {
                const double oy = (static_cast<double>(sy) + 0.5) / n - 0.5;
                for (int sx = 0; sx < n; ++sx) {
                    const double ox = (static_cast<double>(sx) + 0.5) / n - 0.5;
                    const double yy = static_cast<double>(y) + oy;
                    const double u0 = m.a * ox + m.b * yy + m.tx;
                    const double v0 = m.c * ox + m.d * yy + m.ty;
                    accumulate_row(s, u0, v0, m.a, m.c, dst_w, border, border_color, acc.data());
                }
            }
            uint8_t* d = dst + static_cast<ptrdiff_t>(y) * dst_stride;
            const uint32_t* a = acc.data();
            const int count = dst_w * 3;
            for (int i = 0; i < count; ++i) {
                d[i] = static_cast<uint8_t>((a[i] + half) / div);
            }
        }
    });
    return true;
}

bool composite_face(uint8_t* frame, int frame_w, int frame_h, int frame_stride,
                    const uint8_t* crop, int crop_w, int crop_h, int crop_stride,
                    const uint8_t* mask, int mask_stride,
                    const Affine& crop_to_frame, float strength, float fade, int threads) {
    if (!valid_image(frame, frame_w, frame_h, frame_stride, 3) ||
        !valid_image(crop, crop_w, crop_h, crop_stride, 3)) {
        return false;
    }
    if (mask != nullptr && mask_stride < crop_w) {
        return false;
    }
    if (!std::isfinite(strength) || !std::isfinite(fade)) {
        return false;
    }
    Map fwd;
    Map inv; // frame -> crop
    if (!to_map(crop_to_frame, fwd) || !invert_map(fwd, inv)) {
        return false;
    }
    const double k = static_cast<double>(std::clamp(strength, 0.0f, 1.0f)) *
                     static_cast<double>(std::clamp(fade, 0.0f, 1.0f));
    const uint32_t gain = static_cast<uint32_t>(std::lround(k * 256.0)); // 0..256
    if (gain == 0U) {
        return true;
    }

    int bx0 = 0, bx1 = 0, by0 = 0, by1 = 0;
    switch (crop_footprint(fwd, crop_w, crop_h, frame_w, frame_h, bx0, bx1, by0, by1)) {
    case Footprint::Invalid:
        return false;
    case Footprint::Empty:
        return true; // nothing to paste
    case Footprint::Visible:
        break;
    }
    if (!map_in_range(inv, frame_w + 1, frame_h + 1)) {
        return false;
    }

    const Image3 cimg{crop, crop_w, crop_h, crop_stride};
    const CropMask alpha{mask, mask_stride, crop_w, crop_h};
    const int64_t fdu = to_fixed(inv.a);
    const int64_t fdv = to_fixed(inv.c);
    const bool can_fast = crop_w >= 2 && crop_h >= 2;

    parallel_for(by0, by1, threads, kRowGrain, [&](int y_lo, int y_hi) {
        uint32_t px[3];
        for (int y = y_lo; y < y_hi; ++y) {
            const double u0 = inv.b * y + inv.tx; // crop position of frame x = 0
            const double v0 = inv.d * y + inv.ty;
            // Pixels that touch the crop at all: crop coords in (-1, size).
            int x0 = bx0;
            int x1 = bx1;
            clip_interval(u0, inv.a, -1.0, static_cast<double>(crop_w), x0, x1);
            clip_interval(v0, inv.c, -1.0, static_cast<double>(crop_h), x0, x1);
            if (x1 <= x0) {
                continue;
            }
            // Pixels whose four taps are all inside the crop.
            int i0 = x0;
            int i1 = x1;
            const int64_t fu0 = to_fixed(u0);
            const int64_t fv0 = to_fixed(v0);
            if (can_fast) {
                clip_interval(u0, inv.a, 0.0, static_cast<double>(crop_w - 1), i0, i1);
                clip_interval(v0, inv.c, 0.0, static_cast<double>(crop_h - 1), i0, i1);
                tighten(fu0, fdu, 0, crop_w - 2, i0, i1);
                tighten(fv0, fdv, 0, crop_h - 2, i0, i1);
            } else {
                i1 = i0;
            }
            uint8_t* row = frame + static_cast<ptrdiff_t>(y) * frame_stride;
            auto edge = [&](int xa, int xb) {
                for (int x = xa; x < xb; ++x) {
                    const int64_t u = fu0 + fdu * x;
                    const int64_t v = fv0 + fdv * x;
                    const uint32_t m = mask_border(alpha, u, v);
                    if (m == 0U) {
                        continue;
                    }
                    sample_border(cimg, u, v, BorderMode::Replicate, kBlack, px);
                    blend_pixel(row + static_cast<ptrdiff_t>(x) * 3, px, m, gain);
                }
            };
            edge(x0, i0);
            int64_t u = fu0 + fdu * i0;
            int64_t v = fv0 + fdv * i0;
            uint8_t* d = row + static_cast<ptrdiff_t>(i0) * 3;
            for (int x = i0; x < i1; ++x) {
                const uint32_t m = mask_inside(alpha, u, v);
                if (m != 0U) {
                    sample_inside(cimg, u, v, px);
                    blend_pixel(d, px, m, gain);
                }
                u += fdu;
                v += fdv;
                d += 3;
            }
            edge(i1, x1);
        }
    });
    return true;
}

bool blend_frames(uint8_t* dst, int dst_stride, const uint8_t* a, int a_stride,
                  const uint8_t* b, int b_stride, int w, int h, float t, int channels, int threads) {
    if (channels < 1 || channels > 4 || !std::isfinite(t)) {
        return false;
    }
    if (!valid_image(dst, w, h, dst_stride, channels) || !valid_image(a, w, h, a_stride, channels) ||
        !valid_image(b, w, h, b_stride, channels)) {
        return false;
    }
    const uint32_t wb = static_cast<uint32_t>(std::lround(static_cast<double>(std::clamp(t, 0.0f, 1.0f)) * 256.0));
    const uint32_t wa = 256U - wb;
    const size_t n = static_cast<size_t>(w) * static_cast<size_t>(channels);
    parallel_for(0, h, threads, kBlendRowGrain, [&](int y_lo, int y_hi) {
        for (int y = y_lo; y < y_hi; ++y) {
            uint8_t* d = dst + static_cast<ptrdiff_t>(y) * dst_stride;
            const uint8_t* pa = a + static_cast<ptrdiff_t>(y) * a_stride;
            const uint8_t* pb = b + static_cast<ptrdiff_t>(y) * b_stride;
            if (wb == 0U) {
                if (d != pa) {
                    std::memmove(d, pa, n);
                }
            } else if (wb == 256U) {
                if (d != pb) {
                    std::memmove(d, pb, n);
                }
            } else {
                blend_row(pa, pb, wa, wb, d, n);
            }
        }
    });
    return true;
}

std::vector<uint8_t> make_ellipse_mask(int w, int h, float rx, float ry, float cx, float cy, float feather,
                                       bool seamless) {
    if (w <= 0 || h <= 0 || w > kMaxImageSide || h > kMaxImageSide) {
        return {};
    }
    auto pick = [](float v, float fallback, float lo, float hi) {
        return std::isfinite(v) ? std::clamp(v, lo, hi) : fallback;
    };
    const double erx = pick(rx, 0.42f, 1e-3f, 10.0f);
    const double ery = pick(ry, 0.46f, 1e-3f, 10.0f);
    const double ecx = pick(cx, 0.5f, -10.0f, 10.0f);
    const double ecy = pick(cy, 0.5f, -10.0f, 10.0f);
    const double efeather = pick(feather, 0.10f, 0.0f, 10.0f);
    const double f = std::max(1e-6, efeather / std::min(erx, ery));
    // Width in pixels of the fade towards the crop border (seamless only).
    const double rim = std::max(1.0, efeather * std::min(w, h));
    std::vector<uint8_t> out(static_cast<size_t>(w) * static_cast<size_t>(h));
    for (int y = 0; y < h; ++y) {
        const double ny = (y + 0.5 - ecy * h) / (ery * h);
        uint8_t* row = out.data() + static_cast<size_t>(y) * static_cast<size_t>(w);
        for (int x = 0; x < w; ++x) {
            const double nx = (x + 0.5 - ecx * w) / (erx * w);
            const double r = std::sqrt(nx * nx + ny * ny); // 1.0 on the ellipse
            const double a = std::clamp((1.0 + f - r) / (2.0 * f), 0.0, 1.0);
            double alpha = a * a * (3.0 - 2.0 * a);
            if (seamless) {
                // Distance of the pixel centre from the outermost pixel centres.
                const double edge = std::min(std::min(x, w - 1 - x), std::min(y, h - 1 - y));
                const double e = std::clamp(edge / rim, 0.0, 1.0);
                alpha *= e * e * (3.0 - 2.0 * e);
            }
            row[x] = static_cast<uint8_t>(std::lround(alpha * 255.0));
        }
    }
    return out;
}

} // namespace acam
