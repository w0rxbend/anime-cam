#include "features/skin_smooth.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace acam {

namespace {

// ---- tuning -----------------------------------------------------------------
// Lengths are in units of the face scale s = max(eye distance, eye-to-mouth
// distance); "face coordinates" have their origin between the eyes, x along the
// eye line and y towards the mouth.

constexpr int kMaxFrameDim = 1 << 20;
constexpr float kMaxLandmark = 1.0e6f; // |coordinate| limit, frame pixels
constexpr float kMinFaceScale = 12.0f; // frame pixels
constexpr int kGridTarget = 112;       // long side of the statistics grid, cells
constexpr int kGridKeepLo = 84;        // keep the previous reduction factor while the
constexpr int kGridKeepHi = 128;       // grid's long side stays inside this range
constexpr int kMaxScale = 128;
constexpr int kMaxGrid = 512;

// Face oval.
constexpr float kOvalTop = 1.15f;     // above the eye line
constexpr float kOvalChin = 0.72f;    // below the mouth
constexpr float kOvalHalfW = 1.18f;
constexpr float kOvalFeather = 0.30f; // fraction of the radius used by the soft edge
constexpr float kOvalNoseShift = 0.35f;

// Cut-outs: one ellipse per eye that also covers the eyebrow, one for the mouth.
constexpr float kEyeRaise = 0.10f;
constexpr float kEyeRx = 0.42f;
constexpr float kEyeRy = 0.34f;
constexpr float kMouthPadX = 0.20f; // beyond the mouth corners
constexpr float kMouthRy = 0.25f;
constexpr float kCutFeather = 0.40f;

// Detector box guard: oval with these half-axes (fractions of the box size).
constexpr float kBoxHalf = 0.64f;

// Skin colour model.
constexpr float kSigmaMin = 4.5f;
constexpr float kSigmaMax = 9.0f;
constexpr float kChromaFull = 2.5f; // sigmas: likelihood 1 up to here ...
constexpr float kChromaZero = 4.5f; // ... 0 from here
constexpr float kLumaZero = 0.30f;  // fraction of the skin luma: likelihood 0 below ...
constexpr float kLumaFull = 0.50f;  // ... 1 above
constexpr float kModelBlend = 0.2f; // per-call adaptation of the colour model
constexpr int kMinSamples = 6;
constexpr size_t kSampleStride = 4; // floats per skin sample: Y, Cb, Cr, cell luma variance

// Texture / edge protection (8-bit luma variance).
constexpr float kFineBase = 20.0f;  // eps_fine = clamp(kFineBase + kFineGain * skin texture)
constexpr float kFineGain = 3.0f;
constexpr float kFineMin = 30.0f;
constexpr float kFineMax = 160.0f;
constexpr float kCoarseEps = 350.0f;

constexpr float kWindow = 0.07f;     // smoothing window radius
constexpr int kWindowMinCells = 1;
constexpr int kWindowMaxCells = 8;
constexpr float kToneWindow = 0.30f; // even-tone neighbourhood radius
constexpr int kToneWindowMinCells = 2;
constexpr int kToneWindowMaxCells = 32;
constexpr float kToneGain = 0.7f;
constexpr float kBrightenGain = 48.0f; // peak lift = gain / 4 levels at mid grey

// Fixed point of the per-pixel pass.
constexpr int kGainBits = 14;  // G: 0..1
constexpr int kOffsetBits = 6; // B: 0..255
constexpr int kLerpBits = 8;

enum Plane : int {
    kMeanR = 0,
    kMeanG,
    kMeanB,
    kMeanY,
    kFineVar,
    kMask,
    kMuR,
    kMuG,
    kMuB,
    kMuY,
    kEyy,
    kTexture,
    kA,
    kBr,
    kBg,
    kBb,
    kWideR,
    kWideG,
    kWideB,
    kWideW,
    kScratch,
    kPlaneCount
};

bool finite(Vec2 p) {
    return std::isfinite(p.x) && std::isfinite(p.y);
}

float smoothstep(float t) {
    t = std::clamp(t, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

float pick(float v, float fallback) {
    return std::isfinite(v) ? std::clamp(v, 0.0f, 1.0f) : fallback;
}

float dot(Vec2 a, Vec2 b) {
    return a.x * b.x + a.y * b.y;
}

// alpha = 1 inside the inner (1 - feather) part of the ellipse, 0 on and outside it.
float ellipse_alpha(float dx, float dy, float rx, float ry, float feather) {
    const float d = std::hypot(dx / rx, dy / ry);
    return smoothstep((1.0f - d) / feather);
}

struct Geometry {
    Vec2 origin{}; // between the eyes, frame pixels
    Vec2 right{};  // unit vectors of the face axes in the frame
    Vec2 down{};
    float s = 0.0f;
    // Everything below is in face coordinates, frame pixels.
    float oval_cx = 0.0f, oval_cy = 0.0f, oval_rx = 0.0f, oval_ry = 0.0f;
    Vec2 eye[2]{};
    float eye_rx = 0.0f, eye_ry = 0.0f;
    Vec2 mouth{};
    float mouth_rx = 0.0f, mouth_ry = 0.0f;
    // Skin sample discs (centre, radius).
    Vec2 sample[3]{};
    float sample_r[3]{};
    // Detector box guard in frame coordinates (rx <= 0: none).
    float box_cx = 0.0f, box_cy = 0.0f, box_rx = 0.0f, box_ry = 0.0f;

    Vec2 to_face(float px, float py) const {
        const Vec2 d{px - origin.x, py - origin.y};
        return Vec2{dot(d, right), dot(d, down)};
    }

    float alpha(float px, float py) const {
        const Vec2 p = to_face(px, py);
        float a = ellipse_alpha(p.x - oval_cx, p.y - oval_cy, oval_rx, oval_ry, kOvalFeather);
        if (a <= 0.0f) {
            return 0.0f;
        }
        if (box_rx > 0.0f) {
            a *= ellipse_alpha(px - box_cx, py - box_cy, box_rx, box_ry, kOvalFeather);
        }
        float cut = ellipse_alpha(p.x - mouth.x, p.y - mouth.y, mouth_rx, mouth_ry, kCutFeather);
        for (const Vec2& e : eye) {
            cut = std::max(cut, ellipse_alpha(p.x - e.x, p.y - e.y, eye_rx, eye_ry, kCutFeather));
        }
        return a * (1.0f - cut);
    }
};

bool make_geometry(const SkinFace& face, Geometry& g) {
    const Landmarks5& lm = face.landmarks;
    for (const Vec2& p : lm) {
        if (!finite(p) || std::fabs(p.x) > kMaxLandmark || std::fabs(p.y) > kMaxLandmark) {
            return false;
        }
    }
    const Vec2 e{0.5f * (lm[0].x + lm[1].x), 0.5f * (lm[0].y + lm[1].y)};
    const Vec2 m{0.5f * (lm[3].x + lm[4].x), 0.5f * (lm[3].y + lm[4].y)};
    const Vec2 ev{lm[1].x - lm[0].x, lm[1].y - lm[0].y};
    const Vec2 dv{m.x - e.x, m.y - e.y};
    const float iod = std::hypot(ev.x, ev.y);
    const float em = std::hypot(dv.x, dv.y);
    const float s = std::max(iod, em);
    if (!(s >= kMinFaceScale)) {
        return false;
    }
    if (iod >= 0.25f * em) {
        g.right = Vec2{ev.x / iod, ev.y / iod};
        g.down = Vec2{-g.right.y, g.right.x};
        if (dot(g.down, dv) < 0.0f) {
            g.down = Vec2{-g.down.x, -g.down.y};
        }
    } else { // near profile: the eye line is unreliable, take the eye -> mouth axis
        g.down = Vec2{dv.x / em, dv.y / em};
        g.right = Vec2{g.down.y, -g.down.x};
    }
    g.origin = e;
    g.s = s;

    const float mouth_y = std::max(dot(dv, g.down), 0.3f * s);
    const float mouth_x = std::clamp(dot(dv, g.right), -0.5f * s, 0.5f * s);
    const float nose_x = std::clamp(dot(Vec2{lm[2].x - e.x, lm[2].y - e.y}, g.right), -0.6f * s, 0.6f * s);
    const float nose_y = std::clamp(dot(Vec2{lm[2].x - e.x, lm[2].y - e.y}, g.down), 0.3f * mouth_y, 0.8f * mouth_y);

    const float top = -kOvalTop * s;
    const float bottom = mouth_y + kOvalChin * s;
    g.oval_cx = -kOvalNoseShift * nose_x;
    g.oval_cy = 0.5f * (top + bottom);
    g.oval_rx = kOvalHalfW * s;
    g.oval_ry = 0.5f * (bottom - top);

    const float half_eyes = 0.5f * dot(ev, g.right);
    g.eye[0] = Vec2{-half_eyes, -kEyeRaise * s};
    g.eye[1] = Vec2{half_eyes, -kEyeRaise * s};
    g.eye_rx = kEyeRx * s;
    g.eye_ry = kEyeRy * s;

    const float mouth_w = std::min(std::hypot(lm[4].x - lm[3].x, lm[4].y - lm[3].y), 1.2f * s);
    g.mouth = Vec2{mouth_x, mouth_y + 0.02f * s};
    g.mouth_rx = 0.5f * mouth_w + kMouthPadX * s;
    g.mouth_ry = kMouthRy * s;

    // Cheeks: under each eye at nose height (above the usual beard line), and the
    // nose bridge.
    const float out = 0.06f * s;
    g.sample[0] = Vec2{-std::fabs(half_eyes) - out, nose_y};
    g.sample[1] = Vec2{std::fabs(half_eyes) + out, nose_y};
    g.sample[2] = Vec2{0.6f * nose_x, 0.55f * nose_y};
    g.sample_r[0] = g.sample_r[1] = 0.17f * s;
    g.sample_r[2] = 0.10f * s;

    g.box_rx = 0.0f;
    if (std::isfinite(face.box_x) && std::isfinite(face.box_y) && std::isfinite(face.box_w) &&
        std::isfinite(face.box_h) && face.box_w > 0.0f && face.box_h > 0.0f) {
        g.box_cx = face.box_x + 0.5f * face.box_w;
        g.box_cy = face.box_y + 0.5f * face.box_h;
        g.box_rx = std::max(kBoxHalf * face.box_w, 1.0f);
        g.box_ry = std::max(kBoxHalf * face.box_h, 1.0f);
    }
    return true;
}

// Mean over the (2r+1)^2 window, truncated at the borders. src and dst may be the
// same plane; tmp needs w * h floats.
void box_mean(const float* src, float* dst, int w, int h, int r, float* tmp) {
    if (r <= 0) {
        if (dst != src) {
            std::copy(src, src + static_cast<size_t>(w) * static_cast<size_t>(h), dst);
        }
        return;
    }
    for (int y = 0; y < h; ++y) { // horizontal: src -> tmp
        const float* s = src + static_cast<size_t>(y) * static_cast<size_t>(w);
        float* t = tmp + static_cast<size_t>(y) * static_cast<size_t>(w);
        float sum = 0.0f;
        const int first = std::min(r, w - 1);
        for (int x = 0; x <= first; ++x) {
            sum += s[x];
        }
        for (int x = 0; x < w; ++x) {
            const int lo = std::max(x - r, 0);
            const int hi = std::min(x + r, w - 1);
            t[x] = sum / static_cast<float>(hi - lo + 1);
            if (x + r + 1 < w) {
                sum += s[x + r + 1];
            }
            if (x - r >= 0) {
                sum -= s[x - r];
            }
        }
    }
    for (int x = 0; x < w; ++x) { // vertical: tmp -> dst
        float sum = 0.0f;
        const int first = std::min(r, h - 1);
        for (int y = 0; y <= first; ++y) {
            sum += tmp[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)];
        }
        for (int y = 0; y < h; ++y) {
            const int lo = std::max(y - r, 0);
            const int hi = std::min(y + r, h - 1);
            dst[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)] =
                sum / static_cast<float>(hi - lo + 1);
            if (y + r + 1 < h) {
                sum += tmp[static_cast<size_t>(y + r + 1) * static_cast<size_t>(w) + static_cast<size_t>(x)];
            }
            if (y - r >= 0) {
                sum -= tmp[static_cast<size_t>(y - r) * static_cast<size_t>(w) + static_cast<size_t>(x)];
            }
        }
    }
}

// Median of v[0..n) (n > 0); reorders v.
float median(float* v, size_t n) {
    float* mid = v + n / 2;
    std::nth_element(v, mid, v + n);
    return *mid;
}

// Median and a robust sigma (1.4826 * MAD) of every stride-th value starting at
// v[offset]; work needs n floats.
void robust_stats(const float* v, size_t n, size_t stride, size_t offset, float* work, float& med, float& sigma) {
    for (size_t i = 0; i < n; ++i) {
        work[i] = v[i * stride + offset];
    }
    med = median(work, n);
    for (size_t i = 0; i < n; ++i) {
        work[i] = std::fabs(v[i * stride + offset] - med);
    }
    sigma = 1.4826f * median(work, n);
}

} // namespace

bool skin_face_from_tracked(const TrackedFace& face, const CropSpec& crop, SkinFace& out) {
    if (!face.visible || !face.crop_to_frame.finite() || crop.size <= 0 || !std::isfinite(crop.scale)) {
        return false;
    }
    const Landmarks5 ref = crop_reference_points(crop);
    SkinFace f;
    for (size_t i = 0; i < ref.size(); ++i) {
        f.landmarks[i] = face.crop_to_frame.apply(ref[i]);
        if (!finite(f.landmarks[i])) {
            return false;
        }
    }
    f.box_x = face.box_x;
    f.box_y = face.box_y;
    f.box_w = face.box_w;
    f.box_h = face.box_h;
    f.opacity = pick(face.fade, 0.0f);
    out = f;
    return true;
}

SkinFace skin_face_from_observation(const FaceObservation& obs) {
    SkinFace f;
    f.landmarks = obs.landmarks;
    f.box_x = obs.x;
    f.box_y = obs.y;
    f.box_w = obs.w;
    f.box_h = obs.h;
    f.opacity = 1.0f;
    return f;
}

void SkinSmoother::reset() {
    color_ = ColorModel{};
    last_scale_ = 0;
}

bool SkinSmoother::apply(uint8_t* rgb, int width, int height, int stride, const SkinFace& face,
                         const SkinSmoothParams& params) {
    if (rgb == nullptr || width <= 0 || height <= 0 || width > kMaxFrameDim || height > kMaxFrameDim ||
        stride < width * 3) {
        return false;
    }
    const SkinSmoothParams defaults{};
    const float strength = pick(params.strength, defaults.strength);
    const float detail = pick(params.detail, defaults.detail);
    const float even_tone = pick(params.even_tone, defaults.even_tone);
    const float brighten = pick(params.brighten, defaults.brighten);
    const float opacity = pick(face.opacity, 0.0f);
    if (strength * opacity <= 0.0f) {
        return false;
    }

    Geometry geo;
    if (!make_geometry(face, geo)) {
        return false;
    }

    // ---- region of interest: bounding box of the oval, on a frame-anchored grid ----
    const Vec2 centre{geo.origin.x + geo.right.x * geo.oval_cx + geo.down.x * geo.oval_cy,
                      geo.origin.y + geo.right.y * geo.oval_cx + geo.down.y * geo.oval_cy};
    const float half_x = std::hypot(geo.oval_rx * geo.right.x, geo.oval_ry * geo.down.x);
    const float half_y = std::hypot(geo.oval_rx * geo.right.y, geo.oval_ry * geo.down.y);
    const double fx0 = std::floor(static_cast<double>(centre.x) - half_x);
    const double fy0 = std::floor(static_cast<double>(centre.y) - half_y);
    const double fx1 = std::ceil(static_cast<double>(centre.x) + half_x) + 1.0;
    const double fy1 = std::ceil(static_cast<double>(centre.y) + half_y) + 1.0;
    if (!(fx1 > 0.0 && fy1 > 0.0 && fx0 < width && fy0 < height)) {
        return false;
    }
    const double long_side = std::max(fx1 - fx0, fy1 - fy0);
    int scale = last_scale_;
    if (scale < 2 || long_side < static_cast<double>(scale) * kGridKeepLo ||
        long_side > static_cast<double>(scale) * kGridKeepHi) {
        scale = static_cast<int>(std::clamp(std::ceil(long_side / kGridTarget), 2.0, static_cast<double>(kMaxScale)));
    }
    int x0 = static_cast<int>(std::max(fx0, 0.0));
    int y0 = static_cast<int>(std::max(fy0, 0.0));
    int x1 = static_cast<int>(std::min(fx1, static_cast<double>(width)));
    int y1 = static_cast<int>(std::min(fy1, static_cast<double>(height)));
    x0 = x0 / scale * scale;
    y0 = y0 / scale * scale;
    x1 = std::min(width, (x1 + scale - 1) / scale * scale);
    y1 = std::min(height, (y1 + scale - 1) / scale * scale);
    const int rw = x1 - x0;
    const int rh = y1 - y0;
    const int gw = (rw + scale - 1) / scale;
    const int gh = (rh + scale - 1) / scale;
    if (rw <= 0 || rh <= 0 || gw > kMaxGrid || gh > kMaxGrid) {
        return false;
    }
    last_scale_ = scale;
    const size_t n = static_cast<size_t>(gw) * static_cast<size_t>(gh);

    planes_.resize(n * kPlaneCount);
    tmp_.resize(n);
    const auto plane = [&](int p) { return planes_.data() + n * static_cast<size_t>(p); };

    // ---- reduce: per cell mean R, G, B, luma and the luma variance inside the cell ----
    acc_.assign(static_cast<size_t>(gw) * 5, 0u);
    for (int gy = 0; gy < gh; ++gy) {
        const int ya = y0 + gy * scale;
        const int yb = std::min(ya + scale, y1);
        std::fill(acc_.begin(), acc_.end(), 0u);
        for (int y = ya; y < yb; ++y) {
            const uint8_t* px = rgb + static_cast<size_t>(y) * static_cast<size_t>(stride) +
                                static_cast<size_t>(x0) * 3;
            uint32_t* a = acc_.data();
            for (int gx = 0; gx < gw; ++gx, a += 5) {
                const int count = std::min(scale, rw - gx * scale);
                uint32_t sr = 0, sg = 0, sb = 0, sy = 0, syy = 0;
                for (int k = 0; k < count; ++k, px += 3) {
                    const uint32_t r = px[0], g = px[1], b = px[2];
                    const uint32_t luma = (77u * r + 150u * g + 29u * b + 128u) >> 8;
                    sr += r;
                    sg += g;
                    sb += b;
                    sy += luma;
                    syy += luma * luma;
                }
                a[0] += sr;
                a[1] += sg;
                a[2] += sb;
                a[3] += sy;
                a[4] += syy;
            }
        }
        const size_t row = static_cast<size_t>(gy) * static_cast<size_t>(gw);
        for (int gx = 0; gx < gw; ++gx) {
            const uint32_t* a = acc_.data() + static_cast<size_t>(gx) * 5;
            const float inv = 1.0f / static_cast<float>((yb - ya) * std::min(scale, rw - gx * scale));
            const size_t i = row + static_cast<size_t>(gx);
            const float my = static_cast<float>(a[3]) * inv;
            plane(kMeanR)[i] = static_cast<float>(a[0]) * inv;
            plane(kMeanG)[i] = static_cast<float>(a[1]) * inv;
            plane(kMeanB)[i] = static_cast<float>(a[2]) * inv;
            plane(kMeanY)[i] = my;
            plane(kFineVar)[i] = std::max(static_cast<float>(a[4]) * inv - my * my, 0.0f);
        }
    }

    const float cell = static_cast<float>(scale);
    const auto cell_x = [&](int gx) { return static_cast<float>(x0) + (static_cast<float>(gx) + 0.5f) * cell - 0.5f; };
    const auto cell_y = [&](int gy) { return static_cast<float>(y0) + (static_cast<float>(gy) + 0.5f) * cell - 0.5f; };

    // ---- skin colour model from the cheeks and the nose bridge ----
    samples_.clear();
    for (int k = 0; k < 3; ++k) {
        const Vec2 c{geo.origin.x + geo.right.x * geo.sample[k].x + geo.down.x * geo.sample[k].y,
                     geo.origin.y + geo.right.y * geo.sample[k].x + geo.down.y * geo.sample[k].y};
        const float r = std::max(geo.sample_r[k], 0.75f * cell);
        const int ga = std::max(static_cast<int>(std::floor((c.x - r - static_cast<float>(x0)) / cell)), 0);
        const int gb = std::min(static_cast<int>(std::ceil((c.x + r - static_cast<float>(x0)) / cell)), gw - 1);
        const int gc = std::max(static_cast<int>(std::floor((c.y - r - static_cast<float>(y0)) / cell)), 0);
        const int gd = std::min(static_cast<int>(std::ceil((c.y + r - static_cast<float>(y0)) / cell)), gh - 1);
        for (int gy = gc; gy <= gd; ++gy) {
            for (int gx = ga; gx <= gb; ++gx) {
                if (std::hypot(cell_x(gx) - c.x, cell_y(gy) - c.y) > r) {
                    continue;
                }
                const size_t i = static_cast<size_t>(gy) * static_cast<size_t>(gw) + static_cast<size_t>(gx);
                const float R = plane(kMeanR)[i], G = plane(kMeanG)[i], B = plane(kMeanB)[i];
                const float Y = 0.299f * R + 0.587f * G + 0.114f * B;
                samples_.push_back(Y);
                samples_.push_back(128.0f + 0.564f * (B - Y));
                samples_.push_back(128.0f + 0.713f * (R - Y));
                samples_.push_back(plane(kFineVar)[i]);
            }
        }
    }
    const size_t sample_count = samples_.size() / kSampleStride;
    float skin_texture = 0.0f;
    if (sample_count >= static_cast<size_t>(kMinSamples)) {
        if (tmp_.size() < sample_count) {
            tmp_.resize(sample_count);
        }
        ColorModel now;
        float unused = 0.0f;
        robust_stats(samples_.data(), sample_count, kSampleStride, 0, tmp_.data(), now.y, unused);
        robust_stats(samples_.data(), sample_count, kSampleStride, 1, tmp_.data(), now.cb, now.sigma_cb);
        robust_stats(samples_.data(), sample_count, kSampleStride, 2, tmp_.data(), now.cr, now.sigma_cr);
        robust_stats(samples_.data(), sample_count, kSampleStride, 3, tmp_.data(), skin_texture, unused);
        now.sigma_cb = std::clamp(now.sigma_cb, kSigmaMin, kSigmaMax);
        now.sigma_cr = std::clamp(now.sigma_cr, kSigmaMin, kSigmaMax);
        const bool same_face = color_.valid &&
                               std::hypot(centre.x - color_.cx, centre.y - color_.cy) <= color_.size &&
                               geo.s <= 2.0f * color_.size && color_.size <= 2.0f * geo.s;
        if (same_face) {
            const float t = kModelBlend;
            color_.y += (now.y - color_.y) * t;
            color_.cb += (now.cb - color_.cb) * t;
            color_.cr += (now.cr - color_.cr) * t;
            color_.sigma_cb += (now.sigma_cb - color_.sigma_cb) * t;
            color_.sigma_cr += (now.sigma_cr - color_.sigma_cr) * t;
            color_.texture += (skin_texture - color_.texture) * t;
        } else {
            color_.y = now.y;
            color_.cb = now.cb;
            color_.cr = now.cr;
            color_.sigma_cb = now.sigma_cb;
            color_.sigma_cr = now.sigma_cr;
            color_.texture = skin_texture;
        }
        color_.valid = true;
        color_.cx = centre.x;
        color_.cy = centre.y;
        color_.size = geo.s;
    }
    // Without a single usable sample (face mostly outside the frame) an older
    // model is reused; with none at all only the landmark mask applies.
    const bool gate = color_.valid && color_.y > 1.0f;

    // ---- mask = landmark geometry x smoothed skin likelihood ----
    float* mask = plane(kMask);
    float* like = plane(kScratch);
    for (int gy = 0; gy < gh; ++gy) {
        const float py = cell_y(gy);
        for (int gx = 0; gx < gw; ++gx) {
            const size_t i = static_cast<size_t>(gy) * static_cast<size_t>(gw) + static_cast<size_t>(gx);
            mask[i] = geo.alpha(cell_x(gx), py);
            float l = 1.0f;
            if (gate && mask[i] > 0.0f) {
                const float R = plane(kMeanR)[i], G = plane(kMeanG)[i], B = plane(kMeanB)[i];
                const float Y = 0.299f * R + 0.587f * G + 0.114f * B;
                const float dcb = (128.0f + 0.564f * (B - Y) - color_.cb) / color_.sigma_cb;
                const float dcr = (128.0f + 0.713f * (R - Y) - color_.cr) / color_.sigma_cr;
                const float d = std::sqrt(dcb * dcb + dcr * dcr);
                l = (1.0f - smoothstep((d - kChromaFull) / (kChromaZero - kChromaFull))) *
                    smoothstep((Y / color_.y - kLumaZero) / (kLumaFull - kLumaZero));
            }
            like[i] = l;
        }
    }
    if (gate) {
        box_mean(like, like, gw, gh, 1, tmp_.data());
        for (size_t i = 0; i < n; ++i) {
            mask[i] *= like[i];
        }
    }

    // ---- edge-preserving low band (guided filter with a texture-driven gain) ----
    const int radius = std::clamp(static_cast<int>(std::lround(kWindow * geo.s / cell)), kWindowMinCells,
                                  kWindowMaxCells);
    box_mean(plane(kMeanR), plane(kMuR), gw, gh, radius, tmp_.data());
    box_mean(plane(kMeanG), plane(kMuG), gw, gh, radius, tmp_.data());
    box_mean(plane(kMeanB), plane(kMuB), gw, gh, radius, tmp_.data());
    box_mean(plane(kMeanY), plane(kMuY), gw, gh, radius, tmp_.data());
    {
        float* yy = plane(kEyy);
        const float* my = plane(kMeanY);
        for (size_t i = 0; i < n; ++i) {
            yy[i] = my[i] * my[i];
        }
        box_mean(yy, yy, gw, gh, radius, tmp_.data());
    }
    box_mean(plane(kFineVar), plane(kTexture), gw, gh, radius, tmp_.data());

    // `keep` (the guided filter's a): 1 where fine texture (beard, lashes, hair) or
    // a real edge is present, 0 on plain skin. The fine threshold follows the
    // texture level of this face's own cheeks, so a noisy camera still smooths.
    const float eps_fine = std::clamp(kFineBase + kFineGain * (color_.valid ? color_.texture : 0.0f), kFineMin, kFineMax);
    const float eps_fine2 = eps_fine * eps_fine;
    const float eps_coarse2 = kCoarseEps * kCoarseEps;
    {
        float* a = plane(kA);
        const float* tex = plane(kTexture);
        const float* yy = plane(kEyy);
        const float* muy = plane(kMuY);
        for (size_t i = 0; i < n; ++i) {
            const float t2 = tex[i] * tex[i];
            const float vc = std::max(yy[i] - muy[i] * muy[i], 0.0f);
            const float vc2 = vc * vc;
            const float keep_fine = t2 / (t2 + eps_fine2);
            const float keep_edge = vc2 / (vc2 + eps_coarse2);
            a[i] = 1.0f - (1.0f - keep_fine) * (1.0f - keep_edge);
            plane(kBr)[i] = (1.0f - a[i]) * plane(kMuR)[i];
            plane(kBg)[i] = (1.0f - a[i]) * plane(kMuG)[i];
            plane(kBb)[i] = (1.0f - a[i]) * plane(kMuB)[i];
        }
    }
    box_mean(plane(kA), plane(kA), gw, gh, radius, tmp_.data());
    box_mean(plane(kBr), plane(kBr), gw, gh, radius, tmp_.data());
    box_mean(plane(kBg), plane(kBg), gw, gh, radius, tmp_.data());
    box_mean(plane(kBb), plane(kBb), gw, gh, radius, tmp_.data());

    // ---- optional: skin-weighted wide average for tone evening ----
    const bool tone = even_tone > 0.0f;
    if (tone) {
        const int wide = std::clamp(static_cast<int>(std::lround(kToneWindow * geo.s / cell)), kToneWindowMinCells,
                                        kToneWindowMaxCells);
        for (size_t i = 0; i < n; ++i) {
            plane(kWideR)[i] = mask[i] * plane(kMuR)[i];
            plane(kWideG)[i] = mask[i] * plane(kMuG)[i];
            plane(kWideB)[i] = mask[i] * plane(kMuB)[i];
        }
        box_mean(plane(kWideR), plane(kWideR), gw, gh, wide, tmp_.data());
        box_mean(plane(kWideG), plane(kWideG), gw, gh, wide, tmp_.data());
        box_mean(plane(kWideB), plane(kWideB), gw, gh, wide, tmp_.data());
        box_mean(mask, plane(kWideW), gw, gh, wide, tmp_.data());
    }

    // ---- per cell coefficients:  out = in - G * in + B  ----
    //   G = k (1 - a) (1 - detail)
    //   B = k (b - detail (1 - a) cell_mean) + tone / brighten terms,   k = opacity * strength * mask
    // i.e. the mid band (cell mean - low) goes completely, the fine band
    // (in - cell mean) keeps the `detail` fraction.
    coef_.resize(n * 4);
    info_.mask.resize(n);
    const float gain_one = static_cast<float>(1 << kGainBits);
    const float offset_one = static_cast<float>(1 << kOffsetBits);
    const float offset_max = 255.0f * offset_one;
    bool any = false;
    for (size_t i = 0; i < n; ++i) {
        const float m = mask[i];
        info_.mask[i] = static_cast<uint8_t>(std::lround(std::clamp(m, 0.0f, 1.0f) * 255.0f));
        int16_t* c = coef_.data() + i * 4;
        if (m <= 0.0f) {
            c[0] = c[1] = c[2] = c[3] = 0;
            continue;
        }
        const float smooth = 1.0f - std::clamp(plane(kA)[i], 0.0f, 1.0f);
        const float k = opacity * strength * m;
        const float g = k * smooth * (1.0f - detail);
        c[0] = static_cast<int16_t>(std::lround(std::clamp(g, 0.0f, 1.0f) * gain_one));
        for (int ch = 0; ch < 3; ++ch) {
            const float mu = plane(kMuR + ch)[i];
            float b = k * (plane(kBr + ch)[i] - detail * smooth * plane(kMeanR + ch)[i]);
            if (tone) {
                const float w = plane(kWideW)[i];
                if (w > 1.0e-3f) {
                    b += opacity * m * smooth * even_tone * kToneGain * (plane(kWideR + ch)[i] / w - mu);
                }
            }
            if (brighten > 0.0f) {
                const float x = std::clamp(mu / 255.0f, 0.0f, 1.0f);
                b += opacity * m * brighten * kBrightenGain * x * (1.0f - x);
            }
            c[1 + ch] = static_cast<int16_t>(std::lround(std::clamp(b * offset_one, 0.0f, offset_max)));
        }
        any = any || c[0] != 0 || c[1] != 0 || c[2] != 0 || c[3] != 0;
    }

    info_.x0 = x0;
    info_.y0 = y0;
    info_.x1 = x1;
    info_.y1 = y1;
    info_.scale = scale;
    info_.mask_w = gw;
    info_.mask_h = gh;
    info_.skin_y = color_.valid ? color_.y : 0.0f;
    info_.skin_cb = color_.valid ? color_.cb : 0.0f;
    info_.skin_cr = color_.valid ? color_.cr : 0.0f;
    if (!any) {
        return true; // nothing skin-like under the mask: frame stays as it is
    }

    // ---- full resolution pass: bilinear coefficients, one multiply-add per channel ----
    const int lerp_one = 1 << kLerpBits;
    xmap_.resize(static_cast<size_t>(rw) * 2);
    for (int x = 0; x < rw; ++x) {
        const float u = (static_cast<float>(x) + 0.5f) / cell - 0.5f;
        const int i0 = std::clamp(static_cast<int>(std::floor(u)), 0, gw - 1);
        const float frac = std::clamp(u - static_cast<float>(i0), 0.0f, 1.0f);
        xmap_[static_cast<size_t>(x) * 2] = static_cast<uint16_t>(i0 * 4);
        xmap_[static_cast<size_t>(x) * 2 + 1] =
            static_cast<uint16_t>(i0 + 1 < gw ? std::lround(frac * static_cast<float>(lerp_one)) : 0);
    }
    row_.resize((static_cast<size_t>(gw) + 1) * 4);
    const int out_shift = kGainBits + kLerpBits;                     // G * in
    const int offset_up = kGainBits - kOffsetBits;                   // B -> same scale
    const int32_t round = 1 << (out_shift - 1);
    for (int y = 0; y < rh; ++y) {
        const float v = (static_cast<float>(y) + 0.5f) / cell - 0.5f;
        const int j0 = std::clamp(static_cast<int>(std::floor(v)), 0, gh - 1);
        const int j1 = std::min(j0 + 1, gh - 1);
        const int wy = j1 > j0 ? static_cast<int>(std::lround(std::clamp(v - static_cast<float>(j0), 0.0f, 1.0f) *
                                                              static_cast<float>(lerp_one)))
                               : 0;
        const int16_t* c0 = coef_.data() + static_cast<size_t>(j0) * static_cast<size_t>(gw) * 4;
        const int16_t* c1 = coef_.data() + static_cast<size_t>(j1) * static_cast<size_t>(gw) * 4;
        int16_t* r = row_.data();
        int32_t row_any = 0;
        for (int k = 0; k < gw * 4; ++k) {
            const int32_t val = (c0[k] * (lerp_one - wy) + c1[k] * wy + (lerp_one >> 1)) >> kLerpBits;
            r[k] = static_cast<int16_t>(val);
            row_any |= val;
        }
        if (row_any == 0) {
            continue;
        }
        for (int k = 0; k < 4; ++k) { // pad: the last cell's right neighbour is itself
            r[gw * 4 + k] = r[(gw - 1) * 4 + k];
        }
        uint8_t* px = rgb + static_cast<size_t>(y0 + y) * static_cast<size_t>(stride) + static_cast<size_t>(x0) * 3;
        const uint16_t* xm = xmap_.data();
        for (int x = 0; x < rw; ++x, px += 3, xm += 2) {
            const int16_t* a = r + xm[0];
            const int32_t wx = xm[1];
            const int32_t iw = lerp_one - wx;
            const int32_t g = a[0] * iw + a[4] * wx;
            const int32_t br = a[1] * iw + a[5] * wx;
            const int32_t bg = a[2] * iw + a[6] * wx;
            const int32_t bb = a[3] * iw + a[7] * wx;
            if ((g | br | bg | bb) == 0) {
                continue;
            }
            const int32_t o0 = px[0] + (((br << offset_up) - g * px[0] + round) >> out_shift);
            const int32_t o1 = px[1] + (((bg << offset_up) - g * px[1] + round) >> out_shift);
            const int32_t o2 = px[2] + (((bb << offset_up) - g * px[2] + round) >> out_shift);
            px[0] = static_cast<uint8_t>(std::clamp(o0, 0, 255));
            px[1] = static_cast<uint8_t>(std::clamp(o1, 0, 255));
            px[2] = static_cast<uint8_t>(std::clamp(o2, 0, 255));
        }
    }
    return true;
}

} // namespace acam
