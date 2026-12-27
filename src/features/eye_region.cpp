#include "features/eye_region.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace acam {

namespace {

constexpr int kMaxCrop = 8192;
// Limits shared by the two timestamp-driven filters (colour match, visibility).
constexpr int64_t kMaxTimeConstantMs = 60'000;
constexpr int64_t kMinResetGapMs = 1;
constexpr int64_t kMaxResetGapMs = 3'600'000;

bool finite(Vec2 p) {
    return std::isfinite(p.x) && std::isfinite(p.y);
}

bool finite(const EyePoints& e) {
    return finite(e.left) && finite(e.right);
}

double smoothstep(double t) {
    t = std::clamp(t, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

float pick(float v, float fallback, float lo, float hi) {
    return std::isfinite(v) ? std::clamp(v, lo, hi) : fallback;
}

float unit_weight(float w) {
    return std::isfinite(w) ? std::clamp(w, 0.0f, 1.0f) : 0.0f;
}

// 1 - exp(-dt / tau), with the degenerate cases resolved to "take the target".
double ema_alpha(int64_t dt_ms, int64_t tau_ms) {
    if (tau_ms <= 0) {
        return 1.0;
    }
    if (dt_ms <= 0) {
        return 0.0;
    }
    return 1.0 - std::exp(-static_cast<double>(dt_ms) / static_cast<double>(tau_ms));
}

// Whether a timestamp-driven filter that last stepped at last_ms starts over at
// now_ms: first step, clock went backwards, or a gap longer than reset_gap_ms.
bool filter_restarts(bool has_time, int64_t last_ms, int64_t now_ms, int64_t reset_gap_ms) {
    return !has_time || now_ms < last_ms || now_ms - last_ms > reset_gap_ms;
}

void render_eye(int size, Vec2 centre, double rx, double ry, double feather, std::vector<uint8_t>& plane,
                PixelRect& box) {
    plane.assign(static_cast<size_t>(size) * static_cast<size_t>(size), 0);
    box = PixelRect{};
    if (!finite(centre) || !(rx > 0.0) || !(ry > 0.0)) {
        return;
    }
    const double cx = centre.x;
    const double cy = centre.y;
    // Pixels with d < 1 lie strictly inside this rectangle.
    const double fx0 = std::floor(cx - rx);
    const double fy0 = std::floor(cy - ry);
    const double fx1 = std::ceil(cx + rx) + 1.0;
    const double fy1 = std::ceil(cy + ry) + 1.0;
    if (fx1 <= 0.0 || fy1 <= 0.0 || fx0 >= size || fy0 >= size) {
        return;
    }
    const int x0 = static_cast<int>(std::max(fx0, 0.0));
    const int y0 = static_cast<int>(std::max(fy0, 0.0));
    const int x1 = static_cast<int>(std::min(fx1, static_cast<double>(size)));
    const int y1 = static_cast<int>(std::min(fy1, static_cast<double>(size)));
    int bx0 = size;
    int by0 = size;
    int bx1 = 0;
    int by1 = 0;
    for (int y = y0; y < y1; ++y) {
        const double ny = (y - cy) / ry;
        uint8_t* row = plane.data() + static_cast<size_t>(y) * static_cast<size_t>(size);
        for (int x = x0; x < x1; ++x) {
            const double nx = (x - cx) / rx;
            const double d = std::sqrt(nx * nx + ny * ny);
            const auto a = static_cast<uint8_t>(std::lround(smoothstep((1.0 - d) / feather) * 255.0));
            if (a != 0) {
                row[x] = a;
                bx0 = std::min(bx0, x);
                bx1 = std::max(bx1, x + 1);
                by0 = std::min(by0, y);
                by1 = std::max(by1, y + 1);
            }
        }
    }
    if (bx1 > bx0 && by1 > by0) {
        box = PixelRect{bx0, by0, bx1, by1};
    }
}

struct RingSums {
    double stylized[3] = {0.0, 0.0, 0.0};
    double original[3] = {0.0, 0.0, 0.0};
    long count = 0;
};

RingSums ring_sums(const uint8_t* stylized, int stylized_stride, const uint8_t* original, int original_stride,
                   const std::vector<uint8_t>& plane, const PixelRect& box, int size, int lo, int hi) {
    RingSums s;
    for (int y = box.y0; y < box.y1; ++y) {
        const uint8_t* m = plane.data() + static_cast<size_t>(y) * static_cast<size_t>(size);
        const uint8_t* sp = stylized + static_cast<ptrdiff_t>(y) * stylized_stride;
        const uint8_t* op = original + static_cast<ptrdiff_t>(y) * original_stride;
        for (int x = box.x0; x < box.x1; ++x) {
            const int a = m[x];
            if (a <= lo || a >= hi) {
                continue;
            }
            for (int c = 0; c < 3; ++c) {
                s.stylized[c] += sp[3 * x + c];
                s.original[c] += op[3 * x + c];
            }
            ++s.count;
        }
    }
    return s;
}

bool images_ok(const uint8_t* stylized, int stylized_stride, const uint8_t* original, int original_stride,
               const EyeMasks& masks) {
    if (stylized == nullptr || original == nullptr || !masks.valid()) {
        return false;
    }
    const int min_stride = masks.size * 3;
    return stylized_stride >= min_stride && original_stride >= min_stride;
}

EyeColorMatchConfig sanitize(const EyeColorMatchConfig& in) {
    const EyeColorMatchConfig def;
    EyeColorMatchConfig c = in;
    c.ring_lo = pick(c.ring_lo, def.ring_lo, 0.0f, 1.0f);
    c.ring_hi = pick(c.ring_hi, def.ring_hi, 0.0f, 1.01f);
    if (c.ring_hi <= c.ring_lo) {
        c.ring_lo = def.ring_lo;
        c.ring_hi = def.ring_hi;
    }
    c.min_ring_pixels = std::max(c.min_ring_pixels, 1);
    c.time_constant_ms = std::clamp<int64_t>(c.time_constant_ms, 0, kMaxTimeConstantMs);
    c.reset_gap_ms = std::clamp<int64_t>(c.reset_gap_ms, kMinResetGapMs, kMaxResetGapMs);
    c.jump = std::isfinite(c.jump) ? std::max(c.jump, 0.0f) : def.jump;
    c.max_offset = pick(c.max_offset, def.max_offset, 0.0f, 255.0f);
    if (c.mode != EyeColorMatchConfig::Mode::Offset && c.mode != EyeColorMatchConfig::Mode::Gain) {
        c.mode = def.mode;
    }
    c.min_gain = pick(c.min_gain, def.min_gain, 0.01f, 1.0f);
    c.max_gain = pick(c.max_gain, def.max_gain, 1.0f, 16.0f);
    c.strength = pick(c.strength, def.strength, 0.0f, 1.0f);
    return c;
}

// Advance one eye's smoothed ring means towards a measurement.
void step_eye(EyeRingStats& state, const EyeRingStats& target, double alpha, float jump) {
    if (!target.valid) {
        return; // hold
    }
    bool snap = !state.valid;
    if (!snap && jump > 0.0f) {
        for (size_t c = 0; c < 3; ++c) {
            const float now = target.original[c] - target.stylized[c];
            const float was = state.original[c] - state.stylized[c];
            snap = snap || std::fabs(now - was) > jump;
        }
    }
    if (snap) {
        state = target;
        return;
    }
    auto mix = [alpha](float from, float to) {
        return static_cast<float>(from + (static_cast<double>(to) - from) * alpha);
    };
    for (size_t c = 0; c < 3; ++c) {
        state.original[c] = mix(state.original[c], target.original[c]);
        state.stylized[c] = mix(state.stylized[c], target.stylized[c]);
    }
}

} // namespace

float EyePoints::distance() const {
    const float d = std::hypot(right.x - left.x, right.y - left.y);
    return std::isfinite(d) ? d : 0.0f;
}

EyePoints template_eye_points(const CropSpec& spec) {
    const Landmarks5 ref = crop_reference_points(spec);
    return EyePoints{ref[0], ref[1]};
}

EyePoints tracked_eye_points(const CropSpec& spec, const Affine& frame_to_crop, const Landmarks5& landmarks,
                             float max_shift) {
    const EyePoints ref = template_eye_points(spec);
    if (!frame_to_crop.finite() || !finite(landmarks[0]) || !finite(landmarks[1]) || !finite(ref)) {
        return ref;
    }
    const float limit = pick(max_shift, 0.0f, 0.0f, 10.0f) * ref.distance();
    auto limited = [limit](Vec2 p, Vec2 anchor) {
        if (!finite(p)) {
            return anchor;
        }
        const float dx = p.x - anchor.x;
        const float dy = p.y - anchor.y;
        const float d = std::hypot(dx, dy);
        if (!std::isfinite(d)) {
            return anchor;
        }
        if (d <= limit || d <= 0.0f) {
            return p;
        }
        const float k = limit / d;
        return Vec2{anchor.x + dx * k, anchor.y + dy * k};
    };
    return EyePoints{limited(frame_to_crop.apply(landmarks[0]), ref.left),
                     limited(frame_to_crop.apply(landmarks[1]), ref.right)};
}

EyePoints snap_eye_points(const EyePoints& previous, const EyePoints& current, float deadzone) {
    if (!finite(previous)) {
        return current;
    }
    if (!finite(current)) {
        return previous;
    }
    const float dz = pick(deadzone, 0.0f, 0.0f, 1.0e6f);
    const float dl = std::hypot(current.left.x - previous.left.x, current.left.y - previous.left.y);
    const float dr = std::hypot(current.right.x - previous.right.x, current.right.y - previous.right.y);
    return (dl > dz || dr > dz) ? current : previous;
}

bool EyeMasks::valid() const {
    if (size <= 0 || size > kMaxCrop) {
        return false;
    }
    const size_t n = static_cast<size_t>(size) * static_cast<size_t>(size);
    auto box_ok = [this](const PixelRect& b) {
        return b.empty() || (b.x0 >= 0 && b.y0 >= 0 && b.x1 <= size && b.y1 <= size);
    };
    return left.size() == n && right.size() == n && box_ok(left_box) && box_ok(right_box);
}

EyeMasks make_eye_masks(int crop_size, const EyePoints& eyes, const EyeMaskParams& params) {
    EyeMasks out;
    if (crop_size <= 0 || crop_size > kMaxCrop) {
        return out;
    }
    const EyeMaskParams def;
    out.size = crop_size;
    const double dist = eyes.distance();
    const double rx = static_cast<double>(pick(params.rx, def.rx, 1.0e-3f, 10.0f)) * dist;
    const double ry = static_cast<double>(pick(params.ry, def.ry, 1.0e-3f, 10.0f)) * dist;
    const double feather = pick(params.feather, def.feather, 1.0e-3f, 1.0f);
    const float raise = pick(params.raise, def.raise, -10.0f, 10.0f) * static_cast<float>(dist);
    const bool ok = finite(eyes);
    const float nan = std::nanf("");
    const Vec2 l = ok ? Vec2{eyes.left.x, eyes.left.y - raise} : Vec2{nan, nan};
    const Vec2 r = ok ? Vec2{eyes.right.x, eyes.right.y - raise} : Vec2{nan, nan};
    render_eye(crop_size, l, rx, ry, feather, out.left, out.left_box);
    render_eye(crop_size, r, rx, ry, feather, out.right, out.right_box);
    return out;
}

bool combine_eye_masks(const EyeMasks& masks, float weight_left, float weight_right, std::vector<uint8_t>& out) {
    if (!masks.valid()) {
        return false;
    }
    const auto size = static_cast<size_t>(masks.size);
    out.assign(size * size, 0);
    auto paint = [&](const std::vector<uint8_t>& plane, const PixelRect& box, float weight) {
        const float w = unit_weight(weight);
        if (w <= 0.0f || box.empty()) {
            return;
        }
        for (int y = box.y0; y < box.y1; ++y) {
            const uint8_t* src = plane.data() + static_cast<size_t>(y) * size;
            uint8_t* dst = out.data() + static_cast<size_t>(y) * size;
            for (int x = box.x0; x < box.x1; ++x) {
                const auto v = static_cast<uint8_t>(std::lround(static_cast<float>(src[x]) * w));
                dst[x] = std::max(dst[x], v);
            }
        }
    };
    paint(masks.left, masks.left_box, weight_left);
    paint(masks.right, masks.right_box, weight_right);
    return true;
}

std::vector<uint8_t> make_eye_mask(int crop_size, const EyePoints& eyes, const EyeMaskParams& params,
                                   float weight_left, float weight_right) {
    std::vector<uint8_t> out;
    // Invalid masks leave `out` empty, which is this function's failure value.
    (void)combine_eye_masks(make_eye_masks(crop_size, eyes, params), weight_left, weight_right, out);
    return out;
}

// ---------------------------------------------------------- colour matching ----

EyeColorMatcher::EyeColorMatcher(const EyeColorMatchConfig& cfg) : cfg_(sanitize(cfg)) {}

void EyeColorMatcher::set_config(const EyeColorMatchConfig& cfg) {
    cfg_ = sanitize(cfg);
}

void EyeColorMatcher::reset() {
    state_ = EyeStats{};
    has_time_ = false;
    last_ms_ = 0;
}

bool EyeColorMatcher::measure(const uint8_t* stylized, int stylized_stride, const uint8_t* original,
                              int original_stride, const EyeMasks& masks, const EyeColorMatchConfig& cfg_in,
                              EyeStats& out) {
    if (!images_ok(stylized, stylized_stride, original, original_stride, masks)) {
        return false;
    }
    const EyeColorMatchConfig cfg = sanitize(cfg_in);
    // Alpha strictly between the two thresholds, on the 0..255 scale.
    const int lo = static_cast<int>(std::floor(cfg.ring_lo * 255.0f));
    const int hi = static_cast<int>(std::ceil(cfg.ring_hi * 255.0f));
    EyeStats result;
    auto one = [&](const std::vector<uint8_t>& plane, const PixelRect& box, EyeRingStats& stats) {
        if (box.empty()) {
            return;
        }
        const RingSums s = ring_sums(stylized, stylized_stride, original, original_stride, plane, box,
                                     masks.size, lo, hi);
        if (s.count < cfg.min_ring_pixels) {
            return;
        }
        for (size_t c = 0; c < 3; ++c) {
            stats.original[c] = static_cast<float>(s.original[c] / static_cast<double>(s.count));
            stats.stylized[c] = static_cast<float>(s.stylized[c] / static_cast<double>(s.count));
        }
        stats.valid = true;
    };
    one(masks.left, masks.left_box, result.left);
    one(masks.right, masks.right_box, result.right);
    out = result;
    return true;
}

EyeCorrection EyeColorMatcher::correction_for(const EyeRingStats& stats, const EyeColorMatchConfig& cfg_in) {
    EyeCorrection out;
    if (!stats.valid) {
        return out;
    }
    const EyeColorMatchConfig cfg = sanitize(cfg_in);
    for (size_t c = 0; c < 3; ++c) {
        const float o = stats.original[c];
        const float s = stats.stylized[c];
        if (!std::isfinite(o) || !std::isfinite(s)) {
            continue;
        }
        float gain = 1.0f;
        if (cfg.mode == EyeColorMatchConfig::Mode::Gain) {
            gain = std::clamp((o + 1.0f) / (std::max(s, 0.0f) + 1.0f), cfg.min_gain, cfg.max_gain);
        }
        const float offset = std::clamp(o - gain * s, -cfg.max_offset, cfg.max_offset);
        out.gain[c] = 1.0f + (gain - 1.0f) * cfg.strength;
        out.offset[c] = offset * cfg.strength;
    }
    return out;
}

bool EyeColorMatcher::apply(uint8_t* stylized, int stylized_stride, const uint8_t* original, int original_stride,
                            const EyeMasks& masks, int64_t now_ms) {
    EyeStats measured;
    if (!measure(stylized, stylized_stride, original, original_stride, masks, cfg_, measured)) {
        return false;
    }

    const bool restart = filter_restarts(has_time_, last_ms_, now_ms, cfg_.reset_gap_ms);
    if (restart) {
        state_ = EyeStats{};
    }
    const double alpha = restart ? 1.0 : ema_alpha(now_ms - last_ms_, cfg_.time_constant_ms);
    has_time_ = true;
    last_ms_ = now_ms;
    step_eye(state_.left, measured.left, alpha, cfg_.jump);
    step_eye(state_.right, measured.right, alpha, cfg_.jump);

    if ((!state_.left.valid && !state_.right.valid) || cfg_.strength <= 0.0f) {
        return true; // nothing known yet / switched off: leave the crop alone
    }
    // An eye that never had a ring borrows the other eye's correction.
    const EyeCorrection cl = correction_for(state_.left.valid ? state_.left : state_.right, cfg_);
    const EyeCorrection cr = correction_for(state_.right.valid ? state_.right : state_.left, cfg_);

    const auto size = static_cast<size_t>(masks.size);
    // Left box: mix by alpha where the right mask is present too. Right box:
    // only the pixels the left pass did not already handle.
    auto pass = [&](const PixelRect& box, bool is_left) {
        for (int y = box.y0; y < box.y1; ++y) {
            const uint8_t* ml = masks.left.data() + static_cast<size_t>(y) * size;
            const uint8_t* mr = masks.right.data() + static_cast<size_t>(y) * size;
            uint8_t* px = stylized + static_cast<ptrdiff_t>(y) * stylized_stride;
            for (int x = box.x0; x < box.x1; ++x) {
                const int wl = ml[x];
                const int wr = mr[x];
                if (is_left ? wl == 0 : (wr == 0 || wl != 0)) {
                    continue;
                }
                const float kl = static_cast<float>(wl) / static_cast<float>(wl + wr);
                const float kr = 1.0f - kl;
                for (size_t c = 0; c < 3; ++c) {
                    uint8_t& v = px[3 * static_cast<size_t>(x) + c];
                    const float r = static_cast<float>(v) * (cl.gain[c] * kl + cr.gain[c] * kr) +
                                    (cl.offset[c] * kl + cr.offset[c] * kr);
                    v = static_cast<uint8_t>(std::clamp(std::lround(r), 0L, 255L));
                }
            }
        }
    };
    pass(masks.left_box, true);
    pass(masks.right_box, false);
    return true;
}

// --------------------------------------------------------------- visibility ----

EyeWeights eye_visibility(const Landmarks5& landmarks, const EyeVisibilityParams& params) {
    for (const Vec2& p : landmarks) {
        if (!finite(p)) {
            return EyeWeights{0.0f, 0.0f};
        }
    }
    const EyeVisibilityParams def;
    const double ex = static_cast<double>(landmarks[1].x) - landmarks[0].x;
    const double ey = static_cast<double>(landmarks[1].y) - landmarks[0].y;
    const double len2 = ex * ex + ey * ey;
    if (!std::isfinite(len2) || len2 < 1.0e-6) {
        return EyeWeights{0.0f, 0.0f};
    }
    // Nose position along the eye line: 0 at the left eye, 1 at the right eye.
    const double t = ((static_cast<double>(landmarks[2].x) - landmarks[0].x) * ex +
                      (static_cast<double>(landmarks[2].y) - landmarks[0].y) * ey) / len2;

    double start = pick(params.fade_start, def.fade_start, 0.0f, 0.5f);
    double end = pick(params.fade_end, def.fade_end, -1.0f, 0.5f);
    if (end >= start) {
        end = start - 1.0e-3;
    }
    auto side = [&](double dist_to_eye) { return smoothstep((dist_to_eye - end) / (start - end)); };

    // Near-profile guard: eye distance against the eye-line-to-mouth distance.
    const double mx = (static_cast<double>(landmarks[3].x) + landmarks[4].x) * 0.5 -
                      (static_cast<double>(landmarks[0].x) + landmarks[1].x) * 0.5;
    const double my = (static_cast<double>(landmarks[3].y) + landmarks[4].y) * 0.5 -
                      (static_cast<double>(landmarks[0].y) + landmarks[1].y) * 0.5;
    const double mouth = std::sqrt(mx * mx + my * my);
    double both = 1.0;
    if (std::isfinite(mouth) && mouth > 1.0e-6) {
        double r0 = pick(params.min_eye_ratio_start, def.min_eye_ratio_start, 0.0f, 10.0f);
        double r1 = pick(params.min_eye_ratio_end, def.min_eye_ratio_end, 0.0f, 10.0f);
        if (r1 >= r0) {
            r1 = r0 - 1.0e-3;
        }
        both = smoothstep((std::sqrt(len2) / mouth - r1) / (r0 - r1));
    }
    return EyeWeights{static_cast<float>(side(t) * both), static_cast<float>(side(1.0 - t) * both)};
}

EyeWeightSmoother::EyeWeightSmoother(int64_t time_constant_ms, int64_t reset_gap_ms)
    : time_constant_ms_(std::clamp<int64_t>(time_constant_ms, 0, kMaxTimeConstantMs)),
      reset_gap_ms_(std::clamp<int64_t>(reset_gap_ms, kMinResetGapMs, kMaxResetGapMs)) {}

void EyeWeightSmoother::reset() {
    value_ = EyeWeights{};
    has_time_ = false;
    last_ms_ = 0;
}

EyeWeights EyeWeightSmoother::update(const EyeWeights& target, int64_t now_ms) {
    const EyeWeights t{unit_weight(target.left), unit_weight(target.right)};
    const bool restart = filter_restarts(has_time_, last_ms_, now_ms, reset_gap_ms_);
    const double alpha = restart ? 1.0 : ema_alpha(now_ms - last_ms_, time_constant_ms_);
    has_time_ = true;
    last_ms_ = now_ms;
    value_.left = static_cast<float>(value_.left + (static_cast<double>(t.left) - value_.left) * alpha);
    value_.right = static_cast<float>(value_.right + (static_cast<double>(t.right) - value_.right) * alpha);
    return value_;
}

} // namespace acam
