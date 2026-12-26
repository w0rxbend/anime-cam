#include "features/eye_region.hpp"
#include "features/face_align.hpp"
#include "test_macros.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

using namespace acam;

namespace {

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr float kInf = std::numeric_limits<float>::infinity();

bool near(double a, double b, double tol) {
    return std::fabs(a - b) <= tol;
}

CropSpec dct_spec() {
    return CropSpec{StyleInfo::Crop::DctNet288, 288, 0.75f};
}

std::vector<uint8_t> solid(int size, uint8_t c0, uint8_t c1, uint8_t c2) {
    std::vector<uint8_t> img(static_cast<size_t>(size) * static_cast<size_t>(size) * 3);
    for (size_t i = 0; i < img.size(); i += 3) {
        img[i] = c0;
        img[i + 1] = c1;
        img[i + 2] = c2;
    }
    return img;
}

// Left half one colour, right half another (per channel the same value).
std::vector<uint8_t> halves(int size, uint8_t left, uint8_t right) {
    std::vector<uint8_t> img(static_cast<size_t>(size) * static_cast<size_t>(size) * 3);
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            const uint8_t v = x < size / 2 ? left : right;
            for (int c = 0; c < 3; ++c) {
                img[(static_cast<size_t>(y) * static_cast<size_t>(size) + static_cast<size_t>(x)) * 3 +
                    static_cast<size_t>(c)] = v;
            }
        }
    }
    return img;
}

// Mean of channel c over the statistics ring (alpha in (5, 128)) of one mask.
double ring_mean(const std::vector<uint8_t>& img, const std::vector<uint8_t>& mask, int c) {
    double sum = 0.0;
    long n = 0;
    for (size_t i = 0; i < mask.size(); ++i) {
        if (mask[i] > 5 && mask[i] < 128) {
            sum += img[i * 3 + static_cast<size_t>(c)];
            ++n;
        }
    }
    CHECK(n > 0);
    return sum / static_cast<double>(n);
}

EyeColorMatchConfig config(EyeColorMatchConfig::Mode mode) {
    EyeColorMatchConfig cfg;
    cfg.mode = mode;
    return cfg;
}

// ------------------------------------------------------------------ points ----

void test_template_points() {
    const EyePoints dct = template_eye_points(dct_spec());
    CHECK(near(dct.left.x, 111.78, 0.01) && near(dct.left.y, 137.63, 0.01));
    CHECK(near(dct.right.x, 179.74, 0.01) && near(dct.right.y, 137.25, 0.01));
    CHECK(near(dct.distance(), 67.96, 0.01));

    // Always the very points face_align aligns to, for both conventions.
    const Landmarks5 dref = dctnet_reference_points(288, 0.75f);
    CHECK(dct.left.x == dref[0].x && dct.left.y == dref[0].y);
    CHECK(dct.right.x == dref[1].x && dct.right.y == dref[1].y);

    const CropSpec ffhq{StyleInfo::Crop::Ffhq, 384, 0.8f};
    const EyePoints f = template_eye_points(ffhq);
    const Landmarks5 fref = ffhq_reference_points(384, 0.8f);
    CHECK(f.left.x == fref[0].x && f.left.y == fref[0].y);
    CHECK(f.right.x == fref[1].x && f.right.y == fref[1].y);
    CHECK(f.left.x < f.right.x);

    // Scaling the crop scales the points.
    const EyePoints half = template_eye_points(CropSpec{StyleInfo::Crop::DctNet288, 144, 0.75f});
    CHECK(near(half.left.x * 2.0, dct.left.x, 1e-3) && near(half.right.y * 2.0, dct.right.y, 1e-3));

    EyePoints bad;
    bad.left.x = kNaN;
    CHECK(bad.distance() == 0.0f);
}

void test_tracked_points() {
    const CropSpec spec = dct_spec();
    const EyePoints ref = template_eye_points(spec);
    Landmarks5 lm = dctnet_reference_points(288, 0.75f);
    const Affine identity{};

    EyePoints p = tracked_eye_points(spec, identity, lm);
    CHECK(near(p.left.x, ref.left.x, 1e-4) && near(p.right.y, ref.right.y, 1e-4));

    // A small real displacement is followed ...
    lm[0].x -= 3.0f;
    lm[0].y += 2.0f;
    p = tracked_eye_points(spec, identity, lm);
    CHECK(near(p.left.x, ref.left.x - 3.0, 1e-3) && near(p.left.y, ref.left.y + 2.0, 1e-3));
    CHECK(near(p.right.x, ref.right.x, 1e-4));

    // ... a wild one is limited to max_shift inter-eye distances from the template.
    lm[0].x = ref.left.x - 100.0f;
    lm[0].y = ref.left.y;
    p = tracked_eye_points(spec, identity, lm, 0.2f);
    CHECK(near(p.left.x, ref.left.x - 0.2 * ref.distance(), 1e-2));
    CHECK(near(p.left.y, ref.left.y, 1e-3));

    // max_shift 0 or NaN: always the template.
    p = tracked_eye_points(spec, identity, lm, 0.0f);
    CHECK(near(p.left.x, ref.left.x, 1e-4));
    p = tracked_eye_points(spec, identity, lm, kNaN);
    CHECK(near(p.left.x, ref.left.x, 1e-4));

    // The transform is honoured.
    Affine shift{};
    shift.tx = 5.0f;
    lm = dctnet_reference_points(288, 0.75f);
    p = tracked_eye_points(spec, shift, lm);
    CHECK(near(p.left.x, ref.left.x + 5.0, 1e-3) && near(p.right.x, ref.right.x + 5.0, 1e-3));

    // Non-finite input falls back to the template.
    lm[1].x = kNaN;
    p = tracked_eye_points(spec, identity, lm);
    CHECK(near(p.left.x, ref.left.x, 1e-4) && near(p.right.x, ref.right.x, 1e-4));
    Affine broken{};
    broken.a = kInf;
    lm = dctnet_reference_points(288, 0.75f);
    p = tracked_eye_points(spec, broken, lm);
    CHECK(near(p.left.x, ref.left.x, 1e-4) && near(p.right.y, ref.right.y, 1e-4));
}

void test_snap_points() {
    const EyePoints a{Vec2{100.0f, 140.0f}, Vec2{170.0f, 140.0f}};
    EyePoints b = a;
    b.left.x += 1.0f;
    EyePoints r = snap_eye_points(a, b, 1.5f);
    CHECK(r.left.x == a.left.x); // inside the dead-zone: unchanged
    b.right.y += 2.0f;
    r = snap_eye_points(a, b, 1.5f);
    CHECK(r.left.x == b.left.x && r.right.y == b.right.y); // one eye moved: both follow
    EyePoints bad;
    bad.left.x = kNaN;
    r = snap_eye_points(bad, a);
    CHECK(r.left.x == a.left.x);
    r = snap_eye_points(a, bad);
    CHECK(r.left.x == a.left.x);
}

// -------------------------------------------------------------------- mask ----

void test_mask_shape() {
    const int size = 288;
    const EyePoints eyes = template_eye_points(dct_spec());
    const EyeMasks masks = make_eye_masks(size, eyes);
    CHECK(masks.valid());
    CHECK(masks.size == size);
    CHECK(masks.left.size() == static_cast<size_t>(size) * size);
    CHECK(masks.right.size() == masks.left.size());

    const std::vector<uint8_t> mask = make_eye_mask(size, eyes);
    CHECK(mask.size() == masks.left.size());

    // Zero on the whole crop border (and well inside it).
    for (int i = 0; i < size; ++i) {
        for (int k = 0; k < 40; ++k) {
            CHECK(mask[static_cast<size_t>(k) * size + static_cast<size_t>(i)] == 0);
            CHECK(mask[static_cast<size_t>(size - 1 - k) * size + static_cast<size_t>(i)] == 0);
            CHECK(mask[static_cast<size_t>(i) * size + static_cast<size_t>(k)] == 0);
            CHECK(mask[static_cast<size_t>(i) * size + static_cast<size_t>(size - 1 - k)] == 0);
        }
    }
    // Opaque on both eyes, transparent between the brows / on the nose / mouth.
    auto at = [&](const std::vector<uint8_t>& m, double x, double y) {
        return m[static_cast<size_t>(std::lround(y)) * size + static_cast<size_t>(std::lround(x))];
    };
    CHECK(at(mask, eyes.left.x, eyes.left.y) == 255);
    CHECK(at(mask, eyes.right.x, eyes.right.y) == 255);
    CHECK(at(mask, 144, 190) == 0);
    CHECK(at(mask, 144, 230) == 0);
    CHECK(at(mask, 144, 80) == 0);
    // Each plane only knows its own eye.
    CHECK(at(masks.left, eyes.left.x, eyes.left.y) == 255);
    CHECK(at(masks.left, eyes.right.x, eyes.right.y) == 0);
    CHECK(at(masks.right, eyes.right.x, eyes.right.y) == 255);
    CHECK(at(masks.right, eyes.left.x, eyes.left.y) == 0);

    // Combined = per-pixel maximum; the boxes are tight.
    for (size_t i = 0; i < mask.size(); ++i) {
        CHECK(mask[i] == std::max(masks.left[i], masks.right[i]));
    }
    auto check_box = [&](const std::vector<uint8_t>& plane, const PixelRect& box) {
        CHECK(!box.empty());
        int x0 = size, y0 = size, x1 = 0, y1 = 0;
        for (int y = 0; y < size; ++y) {
            for (int x = 0; x < size; ++x) {
                if (plane[static_cast<size_t>(y) * size + static_cast<size_t>(x)] != 0) {
                    x0 = std::min(x0, x);
                    y0 = std::min(y0, y);
                    x1 = std::max(x1, x + 1);
                    y1 = std::max(y1, y + 1);
                }
            }
        }
        CHECK(box.x0 == x0 && box.y0 == y0 && box.x1 == x1 && box.y1 == y1);
    };
    check_box(masks.left, masks.left_box);
    check_box(masks.right, masks.right_box);

    // The patch is an ellipse of the documented size: alpha reaches 0 at rx / ry.
    const EyeMaskParams p; // defaults
    const double d = eyes.distance();
    const int w = masks.left_box.x1 - masks.left_box.x0;
    const int h = masks.left_box.y1 - masks.left_box.y0;
    CHECK(near(w, 2.0 * p.rx * d, 4.0));
    CHECK(near(h, 2.0 * p.ry * d, 4.0));
    CHECK(w > h);

    // Monotonic falloff from the centre outwards along a row.
    const int cy = static_cast<int>(std::lround(eyes.left.y - p.raise * d));
    int prev = 255;
    for (int x = static_cast<int>(std::lround(eyes.left.x)); x >= 0; --x) {
        const int v = masks.left[static_cast<size_t>(cy) * size + static_cast<size_t>(x)];
        CHECK(v <= prev);
        prev = v;
    }
    CHECK(prev == 0);
}

void test_mask_symmetry_and_scale() {
    // Points mirrored about the crop's vertical axis (x -> size - 1 - x) on
    // integer pixels: the mask must be exactly mirror symmetric, also up / down.
    const int size = 200;
    const EyePoints eyes{Vec2{70.0f, 90.0f}, Vec2{129.0f, 90.0f}};
    EyeMaskParams p;
    p.raise = 0.0f;
    const EyeMasks masks = make_eye_masks(size, eyes, p);
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            const size_t i = static_cast<size_t>(y) * size + static_cast<size_t>(x);
            const size_t mirrored = static_cast<size_t>(y) * size + static_cast<size_t>(size - 1 - x);
            CHECK(masks.left[i] == masks.right[mirrored]);
            const int yy = 180 - y; // mirror about row 90
            if (yy >= 0 && yy < size) {
                CHECK(masks.left[i] == masks.left[static_cast<size_t>(yy) * size + static_cast<size_t>(x)]);
            }
        }
    }
    CHECK(masks.left_box.x0 == size - masks.right_box.x1);
    CHECK(masks.left_box.y0 == masks.right_box.y0 && masks.left_box.y1 == masks.right_box.y1);

    // raise moves the patch up.
    EyeMaskParams raised = p;
    raised.raise = 0.1f;
    const EyeMasks up = make_eye_masks(size, eyes, raised);
    CHECK(up.left_box.y0 < masks.left_box.y0 && up.left_box.y1 < masks.left_box.y1);

    // Radii follow the inter-eye distance, not the crop size: doubling the
    // points doubles the patch, whatever the crop.
    const EyePoints wide{Vec2{140.0f, 180.0f}, Vec2{258.0f, 180.0f}};
    const EyeMasks big = make_eye_masks(400, wide, p);
    const int w1 = masks.left_box.x1 - masks.left_box.x0;
    const int w2 = big.left_box.x1 - big.left_box.x0;
    CHECK(std::abs(w2 - 2 * w1) <= 3);

    // Wider radii / softer feather behave as documented.
    EyeMaskParams hard = p;
    hard.feather = 0.05f;
    const EyeMasks h = make_eye_masks(size, eyes, hard);
    long soft_sum = 0;
    long hard_sum = 0;
    for (size_t i = 0; i < h.left.size(); ++i) {
        soft_sum += masks.left[i];
        hard_sum += h.left[i];
    }
    CHECK(hard_sum > soft_sum);
}

void test_mask_weights_and_degenerate() {
    const int size = 288;
    const EyePoints eyes = template_eye_points(dct_spec());
    const EyeMasks masks = make_eye_masks(size, eyes);
    std::vector<uint8_t> out;

    CHECK(combine_eye_masks(masks, 1.0f, 0.0f, out));
    CHECK(out == masks.left);
    CHECK(combine_eye_masks(masks, 0.0f, 1.0f, out));
    CHECK(out == masks.right);
    CHECK(combine_eye_masks(masks, 0.0f, 0.0f, out));
    CHECK(std::all_of(out.begin(), out.end(), [](uint8_t v) { return v == 0; }));
    CHECK(combine_eye_masks(masks, 0.5f, 1.0f, out));
    const size_t lc = static_cast<size_t>(std::lround(eyes.left.y)) * size + static_cast<size_t>(std::lround(eyes.left.x));
    const size_t rc = static_cast<size_t>(std::lround(eyes.right.y)) * size + static_cast<size_t>(std::lround(eyes.right.x));
    CHECK(out[lc] == 128 && out[rc] == 255);
    // Out-of-range / NaN weights are clamped.
    CHECK(combine_eye_masks(masks, 7.0f, -3.0f, out));
    CHECK(out == masks.left);
    CHECK(combine_eye_masks(masks, kNaN, kInf, out));
    CHECK(out[lc] == 0);
    CHECK(make_eye_mask(size, eyes, EyeMaskParams{}, 0.0f, 1.0f) == masks.right);

    // Invalid sizes.
    CHECK(!make_eye_masks(0, eyes).valid());
    CHECK(!make_eye_masks(-5, eyes).valid());
    CHECK(!make_eye_masks(100000, eyes).valid());
    CHECK(make_eye_mask(0, eyes).empty());
    std::vector<uint8_t> untouched{1, 2, 3};
    CHECK(!combine_eye_masks(EyeMasks{}, 1.0f, 1.0f, untouched));
    CHECK(untouched.size() == 3);
    EyeMasks torn = masks;
    torn.left.pop_back();
    CHECK(!torn.valid());
    torn = masks;
    torn.left_box.x1 = size + 1;
    CHECK(!torn.valid());

    // Non-finite points / coincident eyes: valid, all-zero masks.
    EyePoints bad = eyes;
    bad.right.x = kNaN;
    EyeMasks m = make_eye_masks(size, bad);
    CHECK(m.valid() && m.left_box.empty() && m.right_box.empty());
    CHECK(std::all_of(m.left.begin(), m.left.end(), [](uint8_t v) { return v == 0; }));
    bad = eyes;
    bad.left.y = kInf;
    m = make_eye_masks(size, bad);
    CHECK(m.valid() && m.left_box.empty() && m.right_box.empty());
    m = make_eye_masks(size, EyePoints{Vec2{50.0f, 50.0f}, Vec2{50.0f, 50.0f}});
    CHECK(m.valid() && m.left_box.empty());

    // Non-finite parameters fall back to the defaults.
    EyeMaskParams nan_params;
    nan_params.rx = kNaN;
    nan_params.ry = kInf;
    nan_params.feather = kNaN;
    nan_params.raise = kNaN;
    EyeMasks d = make_eye_masks(size, eyes, nan_params);
    CHECK(d.left == masks.left && d.right == masks.right);
    EyeMaskParams zero;
    zero.rx = 0.0f;
    zero.ry = -1.0f;
    zero.feather = 0.0f;
    d = make_eye_masks(size, eyes, zero);
    CHECK(d.valid());

    // Eyes outside the crop, tiny crops, patches cut by the border.
    m = make_eye_masks(64, EyePoints{Vec2{-500.0f, 20.0f}, Vec2{-450.0f, 20.0f}});
    CHECK(m.valid() && m.left_box.empty() && m.right_box.empty());
    m = make_eye_masks(64, EyePoints{Vec2{2.0f, 2.0f}, Vec2{61.0f, 61.0f}});
    CHECK(m.valid() && !m.left_box.empty() && m.left_box.x0 == 0 && m.right_box.x1 == 64);
    for (int s = 1; s <= 6; ++s) {
        const EyePoints tiny = template_eye_points(CropSpec{StyleInfo::Crop::DctNet288, s, 0.75f});
        m = make_eye_masks(s, tiny);
        CHECK(m.valid());
        CHECK(combine_eye_masks(m, 1.0f, 1.0f, out));
        CHECK(out.size() == static_cast<size_t>(s) * static_cast<size_t>(s));
    }
}

// ----------------------------------------------------------------- matcher ----

void test_matcher_equalises_ring_means() {
    const int size = 288;
    const EyeMasks masks = make_eye_masks(size, template_eye_points(dct_spec()));
    for (const auto mode : {EyeColorMatchConfig::Mode::Offset, EyeColorMatchConfig::Mode::Gain}) {
        // The camera sees the left half darker than the right half; the network
        // paints the same pale skin everywhere.
        const std::vector<uint8_t> original = halves(size, 90, 150);
        std::vector<uint8_t> stylized = solid(size, 240, 235, 230);
        // A dark "iris" in the core of each eye.
        const EyePoints eyes = template_eye_points(dct_spec());
        for (const Vec2 e : {eyes.left, eyes.right}) {
            for (int dy = -3; dy <= 3; ++dy) {
                for (int dx = -3; dx <= 3; ++dx) {
                    const size_t i = (static_cast<size_t>(std::lround(e.y) + dy) * size +
                                      static_cast<size_t>(std::lround(e.x) + dx)) * 3;
                    stylized[i] = stylized[i + 1] = stylized[i + 2] = 30;
                }
            }
        }
        const std::vector<uint8_t> before = stylized;

        EyeColorMatcher matcher(config(mode));
        CHECK(matcher.apply(stylized.data(), size * 3, original.data(), size * 3, masks, 1000));

        // Each eye got its own correction.
        for (int c = 0; c < 3; ++c) {
            CHECK(near(ring_mean(stylized, masks.left, c), 90.0, 1.0));
            CHECK(near(ring_mean(stylized, masks.right, c), 150.0, 1.0));
        }
        CHECK(matcher.stats().left.valid && matcher.stats().right.valid);
        CHECK(near(matcher.stats().left.original[0], 90.0, 1e-3));
        CHECK(near(matcher.stats().left.stylized[0], 240.0, 1e-3));
        CHECK(near(matcher.stats().right.original[2], 150.0, 1e-3));
        CHECK(near(matcher.stats().right.stylized[2], 230.0, 1e-3));

        // Nothing outside the masks changed; everything inside did.
        for (size_t i = 0; i < masks.left.size(); ++i) {
            const bool inside = masks.left[i] != 0 || masks.right[i] != 0;
            const bool same = stylized[3 * i] == before[3 * i] && stylized[3 * i + 1] == before[3 * i + 1] &&
                              stylized[3 * i + 2] == before[3 * i + 2];
            CHECK(inside != same);
        }

        // The iris: Offset subtracts it into black, Gain keeps it visible.
        const size_t iris = (static_cast<size_t>(std::lround(eyes.left.y)) * size +
                             static_cast<size_t>(std::lround(eyes.left.x))) * 3;
        if (mode == EyeColorMatchConfig::Mode::Offset) {
            CHECK(stylized[iris] == 0);
        } else {
            CHECK(stylized[iris] >= 8 && stylized[iris] <= 20); // 30 * 90 / 240 = 11
        }
    }

    // The raw measurement agrees and does not modify anything.
    const std::vector<uint8_t> original = solid(size, 10, 20, 30);
    const std::vector<uint8_t> stylized = solid(size, 110, 100, 90);
    EyeStats stats;
    CHECK(EyeColorMatcher::measure(stylized.data(), size * 3, original.data(), size * 3, masks,
                                   EyeColorMatchConfig{}, stats));
    CHECK(stats.left.valid && stats.right.valid);
    CHECK(near(stats.left.original[1], 20.0, 1e-4) && near(stats.right.stylized[2], 90.0, 1e-4));

    // Padded strides.
    const int stride = size * 3 + 7;
    std::vector<uint8_t> padded_o(static_cast<size_t>(stride) * size, 60);
    std::vector<uint8_t> padded_s(static_cast<size_t>(stride) * size, 200);
    EyeColorMatcher matcher;
    CHECK(matcher.apply(padded_s.data(), stride, padded_o.data(), stride, masks, 0));
    const EyePoints eyes = template_eye_points(dct_spec());
    const size_t centre = static_cast<size_t>(std::lround(eyes.left.y)) * static_cast<size_t>(stride) +
                          static_cast<size_t>(std::lround(eyes.left.x)) * 3;
    CHECK(std::abs(static_cast<int>(padded_s[centre]) - 60) <= 1);
    CHECK(padded_s[static_cast<size_t>(stride) * 100 + static_cast<size_t>(size) * 3 + 3] == 200); // padding
}

void test_correction_for() {
    EyeRingStats s;
    EyeCorrection c = EyeColorMatcher::correction_for(s, EyeColorMatchConfig{});
    CHECK(c.gain[0] == 1.0f && c.offset[0] == 0.0f); // invalid stats: identity

    s.valid = true;
    s.original = {100.0f, 100.0f, 100.0f};
    s.stylized = {200.0f, 100.0f, 50.0f};
    c = EyeColorMatcher::correction_for(s, config(EyeColorMatchConfig::Mode::Offset));
    CHECK(c.gain[0] == 1.0f && near(c.offset[0], -100.0, 1e-4) && near(c.offset[1], 0.0, 1e-4) &&
          near(c.offset[2], 50.0, 1e-4));

    c = EyeColorMatcher::correction_for(s, config(EyeColorMatchConfig::Mode::Gain));
    for (size_t i = 0; i < 3; ++i) {
        CHECK(c.gain[i] >= 0.30f && c.gain[i] <= 1.50f);
        CHECK(near(s.stylized[i] * c.gain[i] + c.offset[i], 100.0, 1e-3)); // ring means meet exactly
    }
    CHECK(near(c.gain[0], 0.5, 0.01) && near(c.gain[2], 1.5, 1e-6));

    // A black stylized ring cannot be scaled up: the offset takes over.
    s.stylized = {0.0f, 0.0f, 0.0f};
    c = EyeColorMatcher::correction_for(s, config(EyeColorMatchConfig::Mode::Gain));
    CHECK(near(c.gain[0], 1.5, 1e-6) && near(c.offset[0], 100.0, 1e-3));

    // strength scales the whole correction; NaN stats are ignored.
    EyeColorMatchConfig half = config(EyeColorMatchConfig::Mode::Offset);
    half.strength = 0.5f;
    s.stylized = {200.0f, 200.0f, 200.0f};
    c = EyeColorMatcher::correction_for(s, half);
    CHECK(near(c.offset[0], -50.0, 1e-4));
    s.original[1] = kNaN;
    c = EyeColorMatcher::correction_for(s, EyeColorMatchConfig{});
    CHECK(c.gain[1] == 1.0f && c.offset[1] == 0.0f);
    CHECK(std::isfinite(c.gain[0]) && std::isfinite(c.offset[2]));
}

void test_matcher_ema() {
    const int size = 288;
    const EyeMasks masks = make_eye_masks(size, template_eye_points(dct_spec()));
    const std::vector<uint8_t> stylized_src = solid(size, 200, 200, 200);
    auto run = [&](EyeColorMatcher& m, uint8_t original_level, int64_t now_ms) {
        const std::vector<uint8_t> original = solid(size, original_level, original_level, original_level);
        std::vector<uint8_t> stylized = stylized_src;
        CHECK(m.apply(stylized.data(), size * 3, original.data(), size * 3, masks, now_ms));
        return stylized;
    };

    EyeColorMatcher m; // tau = 150 ms, jump = 40 levels
    // First frame: taken at once.
    std::vector<uint8_t> out = run(m, 100, 10'000);
    CHECK(near(m.stats().left.original[0], 100.0, 1e-3));
    CHECK(near(ring_mean(out, masks.left, 0), 100.0, 1.0));

    // Step of +30 levels (below the jump threshold): after one time constant the
    // state has covered 1 - 1/e of it.
    out = run(m, 130, 10'150);
    const double expect = 100.0 + 30.0 * (1.0 - std::exp(-1.0));
    CHECK(near(m.stats().left.original[0], expect, 0.01));
    CHECK(near(m.stats().right.original[2], expect, 0.01));
    CHECK(near(m.stats().left.stylized[1], 200.0, 0.01));
    CHECK(near(ring_mean(out, masks.left, 0), expect, 1.0));
    // Same timestamp again: no time passed, no movement.
    run(m, 130, 10'150);
    CHECK(near(m.stats().left.original[0], expect, 0.01));
    // It converges, monotonically.
    double prev = expect;
    for (int i = 1; i <= 40; ++i) {
        run(m, 130, 10'150 + i * 33);
        const double v = m.stats().left.original[0];
        CHECK(v >= prev - 1e-4 && v <= 130.0 + 1e-3);
        prev = v;
    }
    CHECK(near(prev, 130.0, 0.1));

    // Frame-rate independence: 5 steps of 30 ms == 1 step of 150 ms.
    EyeColorMatcher a;
    EyeColorMatcher b;
    run(a, 100, 0);
    run(b, 100, 0);
    for (int i = 1; i <= 5; ++i) {
        run(a, 130, i * 30);
    }
    run(b, 130, 150);
    CHECK(near(a.stats().left.original[0], b.stats().left.original[0], 0.01));

    // A big jump (lamp switched) is taken at once.
    run(m, 20, 12'000);
    CHECK(near(m.stats().left.original[0], 20.0, 1e-3));

    // reset(): the next frame snaps even for a small change.
    run(m, 40, 12'033);
    CHECK(m.stats().left.original[0] < 39.0f);
    m.reset();
    CHECK(!m.stats().left.valid && !m.stats().right.valid);
    run(m, 50, 12'066);
    CHECK(near(m.stats().left.original[0], 50.0, 1e-3));

    // A long gap or a clock going backwards restarts the filter as well.
    run(m, 70, 12'100);
    CHECK(m.stats().left.original[0] < 69.0f);
    run(m, 90, 20'000);
    CHECK(near(m.stats().left.original[0], 90.0, 1e-3));
    run(m, 100, 20'033);
    CHECK(m.stats().left.original[0] < 99.0f);
    run(m, 110, 5'000);
    CHECK(near(m.stats().left.original[0], 110.0, 1e-3));

    // Smoothing switched off.
    EyeColorMatchConfig raw;
    raw.time_constant_ms = 0;
    EyeColorMatcher direct(raw);
    run(direct, 100, 0);
    run(direct, 120, 1);
    CHECK(near(direct.stats().left.original[0], 120.0, 1e-3));

    // jump <= 0: never snaps.
    EyeColorMatchConfig slow;
    slow.jump = 0.0f;
    EyeColorMatcher s(slow);
    run(s, 10, 0);
    run(s, 250, 150);
    CHECK(near(s.stats().left.original[0], 10.0 + 240.0 * (1.0 - std::exp(-1.0)), 0.05));
}

void test_matcher_degenerate() {
    const int size = 96;
    const CropSpec spec{StyleInfo::Crop::DctNet288, size, 0.75f};
    const EyeMasks masks = make_eye_masks(size, template_eye_points(spec));
    const std::vector<uint8_t> original = solid(size, 80, 80, 80);
    std::vector<uint8_t> stylized = solid(size, 200, 200, 200);
    const std::vector<uint8_t> pristine = stylized;
    EyeColorMatcher m;

    // Invalid arguments: false, nothing touched.
    CHECK(!m.apply(nullptr, size * 3, original.data(), size * 3, masks, 0));
    CHECK(!m.apply(stylized.data(), size * 3, nullptr, size * 3, masks, 0));
    CHECK(!m.apply(stylized.data(), size * 3 - 1, original.data(), size * 3, masks, 0));
    CHECK(!m.apply(stylized.data(), size * 3, original.data(), 0, masks, 0));
    CHECK(!m.apply(stylized.data(), size * 3, original.data(), size * 3, EyeMasks{}, 0));
    EyeMasks torn = masks;
    torn.right.clear();
    CHECK(!m.apply(stylized.data(), size * 3, original.data(), size * 3, torn, 0));
    EyeStats stats;
    stats.left.valid = true;
    CHECK(!EyeColorMatcher::measure(nullptr, size * 3, original.data(), size * 3, masks, EyeColorMatchConfig{},
                                    stats));
    CHECK(stats.left.valid); // out untouched
    CHECK(stylized == pristine);
    CHECK(!m.stats().left.valid);

    // Empty rings (no eye in the crop): fine, nothing changes.
    const EyeMasks none = make_eye_masks(size, EyePoints{Vec2{-900.0f, 0.0f}, Vec2{-880.0f, 0.0f}});
    CHECK(m.apply(stylized.data(), size * 3, original.data(), size * 3, none, 0));
    CHECK(stylized == pristine);
    CHECK(!m.stats().left.valid && !m.stats().right.valid);

    // Hard-edged masks have no ring either (alpha is only 0 or 255).
    EyeMasks hard = masks;
    for (uint8_t& v : hard.left) {
        v = v > 0 ? 255 : 0;
    }
    for (uint8_t& v : hard.right) {
        v = v > 0 ? 255 : 0;
    }
    CHECK(m.apply(stylized.data(), size * 3, original.data(), size * 3, hard, 33));
    CHECK(stylized == pristine);

    // Only the left eye has a ring: the right eye borrows its correction.
    EyeMasks one = masks;
    one.right = hard.right;
    CHECK(m.apply(stylized.data(), size * 3, original.data(), size * 3, one, 66));
    CHECK(m.stats().left.valid && !m.stats().right.valid);
    const EyePoints eyes = template_eye_points(spec);
    const size_t rc = (static_cast<size_t>(std::lround(eyes.right.y)) * size +
                       static_cast<size_t>(std::lround(eyes.right.x))) * 3;
    CHECK(std::abs(static_cast<int>(stylized[rc]) - 80) <= 1);

    // An eye that loses its ring keeps the last state instead of popping.
    EyeColorMatcher keep;
    stylized = pristine;
    CHECK(keep.apply(stylized.data(), size * 3, original.data(), size * 3, masks, 0));
    CHECK(keep.stats().right.valid);
    stylized = pristine;
    CHECK(keep.apply(stylized.data(), size * 3, original.data(), size * 3, one, 33));
    CHECK(keep.stats().right.valid && near(keep.stats().right.original[0], 80.0, 1e-3));
    CHECK(std::abs(static_cast<int>(stylized[rc]) - 80) <= 1);

    // strength 0: measured but not applied.
    EyeColorMatchConfig off;
    off.strength = 0.0f;
    EyeColorMatcher disabled(off);
    stylized = pristine;
    CHECK(disabled.apply(stylized.data(), size * 3, original.data(), size * 3, masks, 0));
    CHECK(stylized == pristine);
    CHECK(disabled.stats().left.valid);

    // Garbage configuration is sanitised, results stay finite and in range.
    EyeColorMatchConfig junk;
    junk.ring_lo = kNaN;
    junk.ring_hi = -kInf;
    junk.min_ring_pixels = -4;
    junk.time_constant_ms = -100;
    junk.reset_gap_ms = -1;
    junk.jump = kNaN;
    junk.max_offset = kInf;
    junk.strength = kNaN;
    junk.min_gain = kNaN;
    junk.max_gain = -kInf;
    EyeColorMatcher j(junk);
    CHECK(j.config().ring_lo < j.config().ring_hi);
    CHECK(j.config().min_ring_pixels >= 1 && j.config().time_constant_ms == 0 && j.config().reset_gap_ms >= 1);
    CHECK(std::isfinite(j.config().jump) && std::isfinite(j.config().max_offset));
    CHECK(j.config().strength == 1.0f && j.config().min_gain > 0.0f && j.config().max_gain >= 1.0f);
    stylized = pristine;
    CHECK(j.apply(stylized.data(), size * 3, original.data(), size * 3, masks, 0));
    CHECK(near(ring_mean(stylized, masks.left, 0), 80.0, 1.0));
    EyeColorMatchConfig swapped;
    swapped.ring_lo = 0.6f;
    swapped.ring_hi = 0.2f;
    j.set_config(swapped);
    CHECK(j.config().ring_lo < j.config().ring_hi);

    // Extremes clamp instead of wrapping.
    const std::vector<uint8_t> white = solid(size, 255, 255, 255);
    const std::vector<uint8_t> black = solid(size, 0, 0, 0);
    for (const auto mode : {EyeColorMatchConfig::Mode::Offset, EyeColorMatchConfig::Mode::Gain}) {
        EyeColorMatcher e(config(mode));
        stylized = black;
        CHECK(e.apply(stylized.data(), size * 3, white.data(), size * 3, masks, 0));
        CHECK(stylized[rc] >= 150); // limited by max_offset, never wrapped
        e.reset();
        stylized = white;
        CHECK(e.apply(stylized.data(), size * 3, black.data(), size * 3, masks, 0));
        CHECK(stylized[rc] <= 105);
    }

    // Tiny crops never crash.
    for (int s = 1; s <= 8; ++s) {
        const CropSpec tiny_spec{StyleInfo::Crop::DctNet288, s, 0.75f};
        const EyeMasks tm = make_eye_masks(s, template_eye_points(tiny_spec));
        const std::vector<uint8_t> o = solid(s, 50, 60, 70);
        std::vector<uint8_t> st = solid(s, 150, 160, 170);
        EyeColorMatcher t;
        CHECK(t.apply(st.data(), s * 3, o.data(), s * 3, tm, 0));
    }

    // Overlapping patches (eyes close together): still exact on a flat image.
    const EyePoints close{Vec2{40.0f, 48.0f}, Vec2{56.0f, 48.0f}};
    EyeMaskParams fat;
    fat.rx = 1.2f;
    fat.ry = 0.9f;
    const EyeMasks overlap = make_eye_masks(size, close, fat);
    stylized = pristine;
    EyeColorMatcher o;
    CHECK(o.apply(stylized.data(), size * 3, original.data(), size * 3, overlap, 0));
    for (size_t i = 0; i < overlap.left.size(); ++i) {
        const bool inside = overlap.left[i] != 0 || overlap.right[i] != 0;
        CHECK(std::abs(static_cast<int>(stylized[3 * i]) - (inside ? 80 : 200)) <= 1);
    }
}

// -------------------------------------------------------------- visibility ----

void test_visibility() {
    const Landmarks5 frontal = dctnet_reference_points(288, 0.75f);
    EyeWeights w = eye_visibility(frontal);
    CHECK(w.left == 1.0f && w.right == 1.0f);

    // In-plane rotation, scale and translation do not matter.
    Affine sim{};
    sim.a = 1.2f;
    sim.b = -0.9f;
    sim.c = 0.9f;
    sim.d = 1.2f;
    sim.tx = 300.0f;
    sim.ty = -40.0f;
    Landmarks5 rotated{};
    for (size_t i = 0; i < 5; ++i) {
        rotated[i] = sim.apply(frontal[i]);
    }
    w = eye_visibility(rotated);
    CHECK(w.left == 1.0f && w.right == 1.0f);

    // Head turned towards image-left: the nose slides to the left eye, which is
    // the far eye; it fades, the near eye stays.
    auto turned = [&](float t) {
        Landmarks5 lm = frontal;
        lm[2].x = frontal[0].x + (frontal[1].x - frontal[0].x) * t;
        return eye_visibility(lm);
    };
    CHECK(turned(0.40f).left == 1.0f && turned(0.40f).right == 1.0f);
    CHECK(turned(0.30f).left == 1.0f);
    const EyeWeights mid = turned(0.19f);
    CHECK(mid.left > 0.2f && mid.left < 0.8f && mid.right == 1.0f);
    CHECK(turned(0.10f).left == 0.0f && turned(0.10f).right == 1.0f);
    CHECK(turned(-0.2f).left == 0.0f);
    CHECK(turned(0.90f).right == 0.0f && turned(0.90f).left == 1.0f);
    CHECK(turned(1.30f).right == 0.0f);
    // Monotonic.
    float prev = 0.0f;
    for (int i = 0; i <= 50; ++i) {
        const float v = turned(static_cast<float>(i) / 100.0f).left;
        CHECK(v >= prev);
        prev = v;
    }

    // Near profile: the eyes collapse onto each other, both patches go.
    Landmarks5 profile = frontal;
    const float mid_x = (frontal[0].x + frontal[1].x) * 0.5f;
    profile[0].x = mid_x - 3.0f;
    profile[1].x = mid_x + 3.0f;
    profile[2].x = mid_x;
    w = eye_visibility(profile);
    CHECK(w.left == 0.0f && w.right == 0.0f);

    // Degenerate input: nothing is shown.
    Landmarks5 bad = frontal;
    bad[2].y = kNaN;
    w = eye_visibility(bad);
    CHECK(w.left == 0.0f && w.right == 0.0f);
    bad = frontal;
    bad[4].x = kInf;
    w = eye_visibility(bad);
    CHECK(w.left == 0.0f && w.right == 0.0f);
    bad = frontal;
    bad[1] = bad[0];
    w = eye_visibility(bad);
    CHECK(w.left == 0.0f && w.right == 0.0f);
    w = eye_visibility(Landmarks5{});
    CHECK(w.left == 0.0f && w.right == 0.0f);

    // Garbage parameters fall back to something sane.
    EyeVisibilityParams junk;
    junk.fade_start = kNaN;
    junk.fade_end = kInf;
    junk.min_eye_ratio_start = kNaN;
    junk.min_eye_ratio_end = kNaN;
    w = eye_visibility(frontal, junk);
    CHECK(w.left == 1.0f && w.right == 1.0f);
    EyeVisibilityParams inverted;
    inverted.fade_start = 0.1f;
    inverted.fade_end = 0.3f;
    w = eye_visibility(frontal, inverted);
    CHECK(std::isfinite(w.left) && w.left >= 0.0f && w.left <= 1.0f);
}

void test_weight_smoother() {
    EyeWeightSmoother s(100, 500);
    EyeWeights v = s.update(EyeWeights{1.0f, 0.0f}, 1000);
    CHECK(v.left == 1.0f && v.right == 0.0f); // first sample as is
    v = s.update(EyeWeights{0.0f, 1.0f}, 1100);
    CHECK(near(v.left, std::exp(-1.0), 1e-4) && near(v.right, 1.0 - std::exp(-1.0), 1e-4));
    CHECK(near(s.value().left, v.left, 1e-9));
    for (int i = 1; i <= 30; ++i) {
        v = s.update(EyeWeights{0.0f, 1.0f}, 1100 + i * 33);
    }
    CHECK(v.left < 0.01f && v.right > 0.99f);
    // Gap -> snap; reset -> snap; clamping of the target.
    v = s.update(EyeWeights{1.0f, 1.0f}, 9000);
    CHECK(v.left == 1.0f);
    v = s.update(EyeWeights{0.0f, 0.0f}, 9010);
    CHECK(v.left > 0.8f);
    s.reset();
    v = s.update(EyeWeights{0.25f, 0.75f}, 9020);
    CHECK(v.left == 0.25f && v.right == 0.75f);
    s.reset();
    v = s.update(EyeWeights{kNaN, 5.0f}, 0);
    CHECK(v.left == 0.0f && v.right == 1.0f);
    // No smoothing.
    EyeWeightSmoother direct(0);
    direct.update(EyeWeights{1.0f, 1.0f}, 0);
    v = direct.update(EyeWeights{0.0f, 0.5f}, 1);
    CHECK(v.left == 0.0f && v.right == 0.5f);
}

} // namespace

int main() {
    test_template_points();
    test_tracked_points();
    test_snap_points();
    test_mask_shape();
    test_mask_symmetry_and_scale();
    test_mask_weights_and_degenerate();
    test_matcher_equalises_ring_means();
    test_correction_for();
    test_matcher_ema();
    test_matcher_degenerate();
    test_visibility();
    test_weight_smoother();
    std::cout << "eye_region_test: OK\n";
    return 0;
}
