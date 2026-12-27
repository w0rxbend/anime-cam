#include "features/face_align.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace acam {

namespace {

// facexlib FaceRestoreHelper template for face_size = 512.
constexpr double kFfhq512[5][2] = {
    {192.98138, 239.94708}, {318.90277, 240.1936}, {256.63416, 314.01935},
    {201.26117, 371.41043}, {313.08905, 371.15118},
};

// DCT-Net align_trans.py REFERENCE_FACIAL_POINTS for a 96x112 crop.
constexpr double kDctRef96x112[5][2] = {
    {30.29459953, 51.69630051}, {65.53179932, 51.50139999}, {48.02519989, 71.73660278},
    {33.54930115, 92.3655014},  {62.72990036, 92.20410156},
};

constexpr int kMaxCropSize = 16384;

bool all_finite(const double* v, int n) {
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(v[i])) {
            return false;
        }
    }
    return true;
}

// cv2.invertAffineTransform semantics, but reports singular input.
bool invert_d(const double m[6], double out[6]) {
    const double det = m[0] * m[4] - m[1] * m[3];
    if (!std::isfinite(det) || det == 0.0) {
        return false;
    }
    const double inv = 1.0 / det;
    const double a = m[4] * inv;
    const double b = -m[1] * inv;
    const double c = -m[3] * inv;
    const double d = m[0] * inv;
    const double tx = -a * m[2] - b * m[5];
    const double ty = -c * m[2] - d * m[5];
    const double r[6] = {a, b, tx, c, d, ty};
    if (!all_finite(r, 6)) {
        return false;
    }
    for (int i = 0; i < 6; ++i) {
        out[i] = r[i];
    }
    return true;
}

void dctnet_reference_d(int size, double ratio, double out_xy[10]) {
    for (int i = 0; i < 5; ++i) {
        // +1 (dx = dy = 1 of the reference table), +8 px in x for default_square
        // (96x112 -> 112x112), shrink around the centre by ratio, scale to size.
        const double x = kDctRef96x112[i][0] + 1.0 + 8.0;
        const double y = kDctRef96x112[i][1] + 1.0;
        out_xy[2 * i] = ((x - 56.0) * ratio + 56.0) * (static_cast<double>(size) / 112.0);
        out_xy[2 * i + 1] = ((y - 56.0) * ratio + 56.0) * (static_cast<double>(size) / 112.0);
    }
}

void ffhq_reference_d(int size, double scale, double out_xy[10]) {
    const double k = static_cast<double>(size) / 512.0;
    const double centre = static_cast<double>(size) / 2.0;
    for (int i = 0; i < 5; ++i) {
        out_xy[2 * i] = (kFfhq512[i][0] * k - centre) * scale + centre;
        out_xy[2 * i + 1] = (kFfhq512[i][1] * k - centre) * scale + centre;
    }
}

void landmarks_d(const Landmarks5& lm, double out_xy[10]) {
    for (int i = 0; i < 5; ++i) {
        out_xy[2 * i] = static_cast<double>(lm[static_cast<size_t>(i)].x);
        out_xy[2 * i + 1] = static_cast<double>(lm[static_cast<size_t>(i)].y);
    }
}

bool valid_crop_args(int size, float scale) {
    return size > 0 && size <= kMaxCropSize && std::isfinite(scale) && scale > 0.0f;
}

bool dctnet_transform_d(const Landmarks5& lm, int size, float ratio, double out[6]) {
    if (!valid_crop_args(size, ratio)) {
        return false;
    }
    double ref[10];
    dctnet_reference_d(size, static_cast<double>(ratio), ref);
    // The official code hands float32 reference points to the solver.
    for (double& v : ref) {
        v = static_cast<double>(static_cast<float>(v));
    }
    double pts[10];
    landmarks_d(lm, pts);
    double crop_to_frame[6];
    if (!estimate_similarity_d(ref, pts, 5, crop_to_frame)) {
        return false;
    }
    return invert_d(crop_to_frame, out);
}

bool ffhq_transform_d(const Landmarks5& lm, int size, float scale, double out[6]) {
    if (!valid_crop_args(size, scale)) {
        return false;
    }
    double ref[10];
    ffhq_reference_d(size, static_cast<double>(scale), ref);
    double pts[10];
    landmarks_d(lm, pts);
    return estimate_similarity_d(pts, ref, 5, out);
}

bool crop_transform_d(const CropSpec& spec, const Landmarks5& lm, double out[6]) {
    switch (spec.kind) {
    case StyleInfo::Crop::DctNet288:
        return dctnet_transform_d(lm, spec.size, spec.scale, out);
    case StyleInfo::Crop::Ffhq:
        return ffhq_transform_d(lm, spec.size, spec.scale, out);
    }
    return false;
}

bool to_affine(const double m[6], Affine& out) {
    Affine r;
    r.a = static_cast<float>(m[0]);
    r.b = static_cast<float>(m[1]);
    r.tx = static_cast<float>(m[2]);
    r.c = static_cast<float>(m[3]);
    r.d = static_cast<float>(m[4]);
    r.ty = static_cast<float>(m[5]);
    if (!r.finite()) {
        return false;
    }
    out = r;
    return true;
}

bool finite(const CropPose& p) {
    return std::isfinite(p.cx) && std::isfinite(p.cy) && std::isfinite(p.log_scale) && std::isfinite(p.rotation);
}

Landmarks5 to_landmarks(const double xy[10]) {
    Landmarks5 out{};
    for (int i = 0; i < 5; ++i) {
        out[static_cast<size_t>(i)] = Vec2{static_cast<float>(xy[2 * i]), static_cast<float>(xy[2 * i + 1])};
    }
    return out;
}

} // namespace

bool Affine::finite() const {
    return std::isfinite(a) && std::isfinite(b) && std::isfinite(tx) &&
           std::isfinite(c) && std::isfinite(d) && std::isfinite(ty);
}

bool Affine::invert(Affine& out) const {
    if (!finite()) {
        return false;
    }
    const double m[6] = {a, b, tx, c, d, ty};
    double inv[6];
    if (!invert_d(m, inv)) {
        return false;
    }
    return to_affine(inv, out);
}

Affine Affine::compose(const Affine& outer, const Affine& inner) {
    const double oa = outer.a, ob = outer.b, oc = outer.c, od = outer.d;
    Affine r;
    r.a = static_cast<float>(oa * inner.a + ob * inner.c);
    r.b = static_cast<float>(oa * inner.b + ob * inner.d);
    r.tx = static_cast<float>(oa * inner.tx + ob * inner.ty + outer.tx);
    r.c = static_cast<float>(oc * inner.a + od * inner.c);
    r.d = static_cast<float>(oc * inner.b + od * inner.d);
    r.ty = static_cast<float>(oc * inner.tx + od * inner.ty + outer.ty);
    return r;
}

float Affine::scale() const {
    const double det = static_cast<double>(a) * d - static_cast<double>(b) * c;
    return static_cast<float>(std::sqrt(std::fabs(det)));
}

bool estimate_similarity_d(const double* src_xy, const double* dst_xy, int n, double out[6]) {
    if (src_xy == nullptr || dst_xy == nullptr || out == nullptr || n < 2) {
        return false;
    }
    if (!all_finite(src_xy, 2 * n) || !all_finite(dst_xy, 2 * n)) {
        return false;
    }
    double msx = 0.0, msy = 0.0, mdx = 0.0, mdy = 0.0;
    for (int i = 0; i < n; ++i) {
        msx += src_xy[2 * i];
        msy += src_xy[2 * i + 1];
        mdx += dst_xy[2 * i];
        mdy += dst_xy[2 * i + 1];
    }
    const double inv_n = 1.0 / static_cast<double>(n);
    msx *= inv_n;
    msy *= inv_n;
    mdx *= inv_n;
    mdy *= inv_n;

    // For a 2D rotation + uniform scale the Umeyama SVD solution has the closed
    // form  a = sum(x*u + y*v) / sum(x^2 + y^2),  b = sum(x*v - y*u) / sum(...)
    // on centred coordinates; the reflection case cannot be selected.
    double dot = 0.0, cross = 0.0, var = 0.0, magnitude = 0.0;
    for (int i = 0; i < n; ++i) {
        const double x = src_xy[2 * i] - msx;
        const double y = src_xy[2 * i + 1] - msy;
        const double u = dst_xy[2 * i] - mdx;
        const double v = dst_xy[2 * i + 1] - mdy;
        dot += x * u + y * v;
        cross += x * v - y * u;
        var += x * x + y * y;
        magnitude += std::fabs(src_xy[2 * i]) + std::fabs(src_xy[2 * i + 1]);
    }
    // Coincident source points (relative to their own magnitude) carry no
    // orientation or scale information.
    const double spread_floor = 1e-18 * (1.0 + magnitude * magnitude);
    if (!std::isfinite(var) || var <= spread_floor) {
        return false;
    }
    const double a = dot / var;
    const double b = cross / var;
    const double scale_sq = a * a + b * b;
    if (!std::isfinite(scale_sq) || scale_sq < 1e-18) {
        return false;
    }
    const double r[6] = {a, -b, mdx - (a * msx - b * msy), b, a, mdy - (b * msx + a * msy)};
    if (!all_finite(r, 6)) {
        return false;
    }
    for (int i = 0; i < 6; ++i) {
        out[i] = r[i];
    }
    return true;
}

bool estimate_similarity(std::span<const Vec2> src, std::span<const Vec2> dst, Affine& out) {
    constexpr size_t kMaxPoints = 64;
    const size_t n = std::min(std::min(src.size(), dst.size()), kMaxPoints);
    if (n < 2) {
        return false;
    }
    double s[2 * kMaxPoints];
    double d[2 * kMaxPoints];
    for (size_t i = 0; i < n; ++i) {
        s[2 * i] = static_cast<double>(src[i].x);
        s[2 * i + 1] = static_cast<double>(src[i].y);
        d[2 * i] = static_cast<double>(dst[i].x);
        d[2 * i + 1] = static_cast<double>(dst[i].y);
    }
    double m[6];
    if (!estimate_similarity_d(s, d, static_cast<int>(n), m)) {
        return false;
    }
    return to_affine(m, out);
}

Landmarks5 dctnet_reference_points(int size, float ratio) {
    double xy[10];
    dctnet_reference_d(size, static_cast<double>(ratio), xy);
    return to_landmarks(xy);
}

Landmarks5 ffhq_reference_points(int size, float scale) {
    double xy[10];
    ffhq_reference_d(size, static_cast<double>(scale), xy);
    return to_landmarks(xy);
}

Landmarks5 crop_reference_points(const CropSpec& spec) {
    return spec.kind == StyleInfo::Crop::Ffhq ? ffhq_reference_points(spec.size, spec.scale)
                                              : dctnet_reference_points(spec.size, spec.scale);
}

bool dctnet_crop_transform(const Landmarks5& landmarks, Affine& frame_to_crop, int size, float ratio) {
    double m[6];
    return dctnet_transform_d(landmarks, size, ratio, m) && to_affine(m, frame_to_crop);
}

bool ffhq_crop_transform(const Landmarks5& landmarks, int size, float scale, Affine& frame_to_crop) {
    double m[6];
    return ffhq_transform_d(landmarks, size, scale, m) && to_affine(m, frame_to_crop);
}

bool crop_transform(const CropSpec& spec, const Landmarks5& landmarks, Affine& frame_to_crop) {
    double m[6];
    return crop_transform_d(spec, landmarks, m) && to_affine(m, frame_to_crop);
}

bool crop_pose(const CropSpec& spec, const Landmarks5& landmarks, CropPose& pose) {
    double f2c[6];
    double c2f[6];
    if (!crop_transform_d(spec, landmarks, f2c) || !invert_d(f2c, c2f)) {
        return false;
    }
    const double half = static_cast<double>(spec.size) / 2.0;
    const double scale = std::hypot(c2f[0], c2f[3]);
    CropPose p;
    p.cx = c2f[0] * half + c2f[1] * half + c2f[2];
    p.cy = c2f[3] * half + c2f[4] * half + c2f[5];
    p.log_scale = std::log(scale);
    p.rotation = std::atan2(c2f[3], c2f[0]);
    if (!(scale > 0.0) || !finite(p)) {
        return false;
    }
    pose = p;
    return true;
}

bool pose_to_transforms(const CropPose& pose, int crop_size, Affine& crop_to_frame, Affine& frame_to_crop) {
    if (crop_size <= 0 || !finite(pose)) {
        return false;
    }
    const double s = std::exp(pose.log_scale);
    const double half = static_cast<double>(crop_size) / 2.0;
    const double a = s * std::cos(pose.rotation);
    const double b = s * std::sin(pose.rotation);
    const double c2f[6] = {a, -b, pose.cx - (a * half - b * half), b, a, pose.cy - (b * half + a * half)};
    double f2c[6];
    Affine fwd;
    Affine inv;
    if (!invert_d(c2f, f2c) || !to_affine(c2f, fwd) || !to_affine(f2c, inv)) {
        return false;
    }
    crop_to_frame = fwd;
    frame_to_crop = inv;
    return true;
}

} // namespace acam
