#include "features/skin_smooth.hpp"
#include "test_helpers.hpp"
#include "test_macros.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

using namespace acam;

namespace {

using test_helpers::kInf;
using test_helpers::kNaN;

constexpr int kW = 640;
constexpr int kH = 480;

// Deterministic noise in -amp..amp.
struct Lcg {
    uint32_t state = 0x1234567u;
    int next(int amp) {
        state = state * 1664525u + 1013904223u;
        return static_cast<int>((state >> 10) % static_cast<uint32_t>(2 * amp + 1)) - amp;
    }
};

struct Rect {
    int x0, y0, x1, y1;
    bool contains(int x, int y) const { return x >= x0 && x < x1 && y >= y0 && y < y1; }
};

// The synthetic face: eyes 120 px apart, upright, centred.
SkinFace test_face() {
    SkinFace f;
    f.landmarks = Landmarks5{Vec2{260, 200}, Vec2{380, 200}, Vec2{320, 265}, Vec2{275, 320}, Vec2{365, 320}};
    f.box_x = 215;
    f.box_y = 95;
    f.box_w = 210;
    f.box_h = 310;
    return f;
}

const Rect kCheek{240, 248, 290, 290};       // plain noisy skin (left cheek)
const Rect kCheek2{350, 248, 400, 290};      // right cheek
const Rect kEye{240, 188, 280, 212};         // left eye
const Rect kMouth{285, 310, 355, 330};       // lips
const Rect kBeard{270, 362, 370, 392};       // stubble on the chin
const Rect kHairPatch{290, 100, 350, 140};   // dark hair hanging into the forehead
const Rect kBluePatch{410, 250, 440, 290};   // non-skin colour inside the face oval

void put(std::vector<uint8_t>& img, int stride, int x, int y, int r, int g, int b) {
    uint8_t* p = img.data() + static_cast<size_t>(y) * static_cast<size_t>(stride) + static_cast<size_t>(x) * 3;
    p[0] = static_cast<uint8_t>(std::clamp(r, 0, 255));
    p[1] = static_cast<uint8_t>(std::clamp(g, 0, 255));
    p[2] = static_cast<uint8_t>(std::clamp(b, 0, 255));
}

// Green noisy background, a skin-coloured noisy oval, textured eyes and mouth, a
// stubble patch, a hair patch and a blue patch. Padding bytes are 0xA5.
std::vector<uint8_t> make_scene(int stride = kW * 3) {
    std::vector<uint8_t> img(static_cast<size_t>(stride) * kH, 0xA5);
    Lcg rng;
    for (int y = 0; y < kH; ++y) {
        for (int x = 0; x < kW; ++x) {
            const float ex = (static_cast<float>(x) - 320.0f) / 125.0f;
            const float ey = (static_cast<float>(y) - 250.0f) / 170.0f;
            const int n = rng.next(9);
            const int n2 = rng.next(40);
            if (ex * ex + ey * ey > 1.0f) {
                put(img, stride, x, y, 40 + n2, 110 + n2, 50 + n2); // background
            } else if (kHairPatch.contains(x, y)) {
                put(img, stride, x, y, 45 + n2, 32 + n2, 26 + n2);
            } else if (kBluePatch.contains(x, y)) {
                put(img, stride, x, y, 50 + n, 80 + n, 200 + n2);
            } else if (kEye.contains(x, y) || Rect{360, 188, 400, 212}.contains(x, y)) {
                const int v = ((x / 2 + y / 2) % 2) != 0 ? 235 : 30; // lashes / iris: hard texture
                put(img, stride, x, y, v, v, v);
            } else if (kMouth.contains(x, y)) {
                const int v = (y % 4) < 2 ? 0 : 35;
                put(img, stride, x, y, 175 + v, 70 + v, 80 + v);
            } else if (kBeard.contains(x, y) && ((x * 7 + y * 13) % 5) < 2) {
                put(img, stride, x, y, 95 + n, 72 + n, 60 + n); // a hair
            } else {
                // Skin with pores (per-pixel noise) and soft blotches.
                const int blotch = static_cast<int>(6.0f * std::sin(static_cast<float>(x) * 0.21f) *
                                                    std::sin(static_cast<float>(y) * 0.17f));
                put(img, stride, x, y, 210 + n + blotch, 165 + n + blotch, 140 + n + blotch);
            }
        }
    }
    return img;
}

double luma(const uint8_t* p) {
    return 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2];
}

double variance(const std::vector<uint8_t>& img, int stride, const Rect& r) {
    double sum = 0.0, sum2 = 0.0;
    long n = 0;
    for (int y = r.y0; y < r.y1; ++y) {
        for (int x = r.x0; x < r.x1; ++x) {
            const double v = luma(img.data() + static_cast<size_t>(y) * static_cast<size_t>(stride) +
                                  static_cast<size_t>(x) * 3);
            sum += v;
            sum2 += v * v;
            ++n;
        }
    }
    const double mean = sum / static_cast<double>(n);
    return sum2 / static_cast<double>(n) - mean * mean;
}

double mean_channel(const std::vector<uint8_t>& img, int stride, const Rect& r, int c) {
    double sum = 0.0;
    long n = 0;
    for (int y = r.y0; y < r.y1; ++y) {
        for (int x = r.x0; x < r.x1; ++x) {
            sum += img[static_cast<size_t>(y) * static_cast<size_t>(stride) + static_cast<size_t>(x) * 3 +
                       static_cast<size_t>(c)];
            ++n;
        }
    }
    return sum / static_cast<double>(n);
}

double mean_abs_diff(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, int stride, const Rect& r) {
    double sum = 0.0;
    long n = 0;
    for (int y = r.y0; y < r.y1; ++y) {
        for (int x = r.x0 * 3; x < r.x1 * 3; ++x) {
            const size_t i = static_cast<size_t>(y) * static_cast<size_t>(stride) + static_cast<size_t>(x);
            sum += std::abs(static_cast<int>(a[i]) - static_cast<int>(b[i]));
            ++n;
        }
    }
    return sum / static_cast<double>(n);
}

Rect shrink(const Rect& r, int by) {
    return Rect{r.x0 + by, r.y0 + by, r.x1 - by, r.y1 - by};
}

void test_strength_zero_is_identity() {
    const std::vector<uint8_t> src = make_scene();
    std::vector<uint8_t> img = src;
    SkinSmoother sm;
    SkinSmoothParams p;
    p.strength = 0.0f;
    p.even_tone = 1.0f; // the optional terms are off as well
    p.brighten = 1.0f;
    CHECK(!sm.apply(img.data(), kW, kH, kW * 3, test_face(), p));
    CHECK(img == src);

    // Zero opacity (a face that has faded out) is the same.
    SkinFace faded = test_face();
    faded.opacity = 0.0f;
    CHECK(!sm.apply(img.data(), kW, kH, kW * 3, faded, SkinSmoothParams{}));
    CHECK(img == src);
}

void test_smooths_skin_only() {
    const int stride = kW * 3 + 5; // padding must survive
    const std::vector<uint8_t> src = make_scene(stride);
    std::vector<uint8_t> img = src;
    SkinSmoother sm;
    CHECK(sm.apply(img.data(), kW, kH, stride, test_face(), SkinSmoothParams{}));
    const SkinSmoothInfo& info = sm.info();
    CHECK(info.scale >= 2);
    CHECK(info.x0 >= 0 && info.y0 >= 0 && info.x1 <= kW && info.y1 <= kH);
    CHECK(info.x0 < info.x1 && info.y0 < info.y1);
    CHECK(info.mask.size() == static_cast<size_t>(info.mask_w) * static_cast<size_t>(info.mask_h));
    CHECK(info.mask_w == (info.x1 - info.x0 + info.scale - 1) / info.scale);
    // The colour model found the synthetic skin (210, 165, 140).
    CHECK(std::fabs(info.skin_y - 175.6f) < 6.0f);
    CHECK(info.skin_cr > 140.0f && info.skin_cb < 120.0f);

    // Everything outside the reported rectangle, the row padding, and every pixel
    // whose mask cell and all neighbouring cells are zero is bit-identical.
    long zero_mask_pixels = 0;
    for (int y = 0; y < kH; ++y) {
        const size_t row = static_cast<size_t>(y) * static_cast<size_t>(stride);
        for (int x = 0; x < kW; ++x) {
            bool must_match = !Rect{info.x0, info.y0, info.x1, info.y1}.contains(x, y);
            if (!must_match) {
                const int gx = (x - info.x0) / info.scale;
                const int gy = (y - info.y0) / info.scale;
                int around = 0;
                for (int j = std::max(gy - 1, 0); j <= std::min(gy + 1, info.mask_h - 1); ++j) {
                    for (int i = std::max(gx - 1, 0); i <= std::min(gx + 1, info.mask_w - 1); ++i) {
                        around |= info.mask[static_cast<size_t>(j) * static_cast<size_t>(info.mask_w) +
                                            static_cast<size_t>(i)];
                    }
                }
                must_match = around == 0;
                zero_mask_pixels += must_match ? 1 : 0;
            }
            if (must_match) {
                for (size_t c = 0; c < 3; ++c) {
                    CHECK(img[row + static_cast<size_t>(x) * 3 + c] == src[row + static_cast<size_t>(x) * 3 + c]);
                }
            }
        }
        for (int k = kW * 3; k < stride; ++k) {
            CHECK(img[row + static_cast<size_t>(k)] == 0xA5);
        }
    }
    CHECK(zero_mask_pixels > 1000); // the rectangle's corners, the eyes, the patches

    // Skin got smoother, on both cheeks, and kept its tone.
    for (const Rect& cheek : {kCheek, kCheek2}) {
        const double before = variance(src, stride, cheek);
        const double after = variance(img, stride, cheek);
        CHECK(before > 30.0);
        CHECK(after < 0.6 * before);
        CHECK(after > 0.1 * before); // default settings keep some texture
        for (int c = 0; c < 3; ++c) {
            CHECK(std::fabs(mean_channel(img, stride, cheek, c) - mean_channel(src, stride, cheek, c)) < 1.0);
        }
    }

    // Eyes, mouth, the hair in the forehead and the non-skin patch are left alone.
    const double cheek_change = mean_abs_diff(img, src, stride, kCheek);
    CHECK(cheek_change > 1.0);
    CHECK(mean_abs_diff(img, src, stride, kEye) < 0.1 * cheek_change);
    CHECK(mean_abs_diff(img, src, stride, kMouth) < 0.1 * cheek_change);
    CHECK(mean_abs_diff(img, src, stride, shrink(kHairPatch, 8)) < 0.05 * cheek_change);
    CHECK(mean_abs_diff(img, src, stride, shrink(kBluePatch, 8)) < 0.05 * cheek_change);
    // The background behind the head too, although the oval reaches over it.
    CHECK(mean_abs_diff(img, src, stride, Rect{150, 150, 190, 350}) < 0.05 * cheek_change);
}

void test_beard_is_preserved() {
    const std::vector<uint8_t> src = make_scene();
    std::vector<uint8_t> img = src;
    SkinSmoother sm;
    SkinSmoothParams p;
    p.strength = 1.0f; // worst case
    p.detail = 0.0f;
    CHECK(sm.apply(img.data(), kW, kH, kW * 3, test_face(), p));
    const Rect beard = shrink(kBeard, 6);
    const double before = variance(src, kW * 3, beard);
    const double after = variance(img, kW * 3, beard);
    CHECK(before > 1000.0);
    CHECK(after > 0.85 * before);
    // ... while plain skin is flattened almost completely at these settings.
    CHECK(variance(img, kW * 3, kCheek) < 0.2 * variance(src, kW * 3, kCheek));
}

void test_strength_and_detail_are_monotonic() {
    const std::vector<uint8_t> src = make_scene();
    const auto cheek_variance = [&](float strength, float detail) {
        std::vector<uint8_t> img = src;
        SkinSmoother sm;
        SkinSmoothParams p;
        p.strength = strength;
        p.detail = detail;
        CHECK(sm.apply(img.data(), kW, kH, kW * 3, test_face(), p));
        return variance(img, kW * 3, kCheek);
    };
    const double v_src = variance(src, kW * 3, kCheek);
    const double v25 = cheek_variance(0.25f, 0.35f);
    const double v50 = cheek_variance(0.5f, 0.35f);
    const double v100 = cheek_variance(1.0f, 0.35f);
    CHECK(v25 < v_src && v50 < v25 && v100 < v50);
    // More detail keeps more of the fine texture.
    CHECK(cheek_variance(1.0f, 0.0f) < v100);
    CHECK(cheek_variance(1.0f, 1.0f) > v100);
    // Out-of-range values are clamped, NaN falls back to the default.
    CHECK(cheek_variance(7.0f, 0.35f) == v100);
    CHECK(cheek_variance(kNaN, kNaN) == v50);
}

void test_tone_and_brighten() {
    const std::vector<uint8_t> src = make_scene();
    std::vector<uint8_t> plain = src, bright = src;
    SkinSmoother a, b;
    SkinSmoothParams p;
    CHECK(a.apply(plain.data(), kW, kH, kW * 3, test_face(), p));
    p.brighten = 1.0f;
    CHECK(b.apply(bright.data(), kW, kH, kW * 3, test_face(), p));
    const double lift = mean_channel(bright, kW * 3, kCheek, 1) - mean_channel(plain, kW * 3, kCheek, 1);
    CHECK(lift > 4.0 && lift < 14.0);
    // Still nothing outside the skin.
    CHECK(mean_abs_diff(bright, src, kW * 3, kEye) < 0.5);
    CHECK(mean_abs_diff(bright, src, kW * 3, Rect{0, 0, kW, 60}) == 0.0);

    std::vector<uint8_t> toned = src;
    SkinSmoother c;
    p = SkinSmoothParams{};
    p.even_tone = 1.0f;
    CHECK(c.apply(toned.data(), kW, kH, kW * 3, test_face(), p));
    // Evening the tone removes more of the blotches than smoothing alone.
    CHECK(variance(toned, kW * 3, kCheek) < variance(plain, kW * 3, kCheek));
}

void test_deterministic_and_stable() {
    const std::vector<uint8_t> src = make_scene();
    std::vector<uint8_t> a = src, b = src, c = src;
    SkinSmoother s1, s2;
    CHECK(s1.apply(a.data(), kW, kH, kW * 3, test_face()));
    CHECK(s2.apply(b.data(), kW, kH, kW * 3, test_face()));
    CHECK(a == b);
    // The same frame again through a smoother that already has state.
    CHECK(s1.apply(c.data(), kW, kH, kW * 3, test_face()));
    CHECK(c == a);
    CHECK(s1.info().mask == s2.info().mask);

    // Sub-pixel landmark jitter barely moves the result.
    SkinFace jitter = test_face();
    for (Vec2& p : jitter.landmarks) {
        p.x += 0.3f;
        p.y -= 0.2f;
    }
    std::vector<uint8_t> d = src;
    SkinSmoother s3;
    CHECK(s3.apply(d.data(), kW, kH, kW * 3, jitter));
    CHECK(mean_abs_diff(d, a, kW * 3, Rect{0, 0, kW, kH}) < 0.02);

    s1.reset();
    std::vector<uint8_t> e = src;
    CHECK(s1.apply(e.data(), kW, kH, kW * 3, test_face()));
    CHECK(e == a);
}

void test_degenerate_input_is_safe() {
    const std::vector<uint8_t> src = make_scene();
    std::vector<uint8_t> img = src;
    SkinSmoother sm;
    const SkinSmoothParams p;

    // Invalid arguments.
    CHECK(!sm.apply(nullptr, kW, kH, kW * 3, test_face(), p));
    CHECK(!sm.apply(img.data(), 0, kH, kW * 3, test_face(), p));
    CHECK(!sm.apply(img.data(), kW, -1, kW * 3, test_face(), p));
    CHECK(!sm.apply(img.data(), kW, kH, kW * 3 - 1, test_face(), p));

    // Collapsed, non-finite, tiny and absurd landmarks.
    SkinFace f = test_face();
    f.landmarks.fill(Vec2{300, 200});
    CHECK(!sm.apply(img.data(), kW, kH, kW * 3, f, p));
    f = test_face();
    f.landmarks[2].x = kNaN;
    CHECK(!sm.apply(img.data(), kW, kH, kW * 3, f, p));
    f = test_face();
    f.landmarks[4].y = kInf;
    CHECK(!sm.apply(img.data(), kW, kH, kW * 3, f, p));
    f = test_face();
    for (Vec2& q : f.landmarks) { // 6 px between the eyes
        q.x = 300.0f + (q.x - 300.0f) * 0.05f;
        q.y = 200.0f + (q.y - 200.0f) * 0.05f;
    }
    CHECK(!sm.apply(img.data(), kW, kH, kW * 3, f, p));
    f = test_face();
    for (Vec2& q : f.landmarks) {
        q.x *= 1.0e9f;
        q.y *= 1.0e9f;
    }
    CHECK(!sm.apply(img.data(), kW, kH, kW * 3, f, p));
    f = test_face();
    for (Vec2& q : f.landmarks) { // completely outside the frame
        q.x += 5000.0f;
    }
    CHECK(!sm.apply(img.data(), kW, kH, kW * 3, f, p));
    f = test_face();
    for (Vec2& q : f.landmarks) {
        q.y -= 5000.0f;
    }
    CHECK(!sm.apply(img.data(), kW, kH, kW * 3, f, p));
    CHECK(img == src);

    // Odd but usable input must not crash or write outside the frame (run under
    // the sanitizers): all eyes on one point, upside down, mirrored labels, a
    // broken box, a face hanging over each frame border, a huge face, a 1-row
    // frame.
    f = test_face();
    f.landmarks[1] = f.landmarks[0];
    (void)sm.apply(img.data(), kW, kH, kW * 3, f, p);
    f = test_face();
    std::swap(f.landmarks[0], f.landmarks[1]);
    std::swap(f.landmarks[3], f.landmarks[4]);
    CHECK(sm.apply(img.data(), kW, kH, kW * 3, f, p));
    f = test_face();
    for (Vec2& q : f.landmarks) {
        q.y = 480.0f - q.y;
    }
    CHECK(sm.apply(img.data(), kW, kH, kW * 3, f, p));
    f = test_face();
    f.box_w = kNaN;
    f.box_x = -kInf;
    CHECK(sm.apply(img.data(), kW, kH, kW * 3, f, p));
    for (const Vec2 shift : {Vec2{-300, 0}, Vec2{300, 0}, Vec2{0, -230}, Vec2{0, 230}, Vec2{-330, -260},
                             Vec2{318, 228}}) {
        f = test_face();
        f.box_w = 0.0f;
        for (Vec2& q : f.landmarks) {
            q.x += shift.x;
            q.y += shift.y;
        }
        (void)sm.apply(img.data(), kW, kH, kW * 3, f, p);
    }
    f = test_face();
    f.box_w = 0.0f;
    for (Vec2& q : f.landmarks) { // eyes 6000 px apart
        q.x = 320.0f + (q.x - 320.0f) * 50.0f;
        q.y = 240.0f + (q.y - 240.0f) * 50.0f;
    }
    (void)sm.apply(img.data(), kW, kH, kW * 3, f, p);
    f = test_face();
    for (Vec2& q : f.landmarks) { // eyes 100000 px apart
        q.x = 320.0f + (q.x - 320.0f) * 800.0f;
        q.y = 240.0f + (q.y - 240.0f) * 800.0f;
    }
    (void)sm.apply(img.data(), kW, kH, kW * 3, f, p);
    std::vector<uint8_t> strip(static_cast<size_t>(kW) * 3, 180);
    (void)sm.apply(strip.data(), kW, 1, kW * 3, test_face(), p);
    f = test_face();
    for (Vec2& q : f.landmarks) {
        q.y -= 200.0f;
    }
    (void)sm.apply(strip.data(), kW, 1, kW * 3, f, p);
    std::vector<uint8_t> dot(3, 200);
    f.landmarks = Landmarks5{Vec2{-20, -10}, Vec2{20, -10}, Vec2{0, 10}, Vec2{-15, 30}, Vec2{15, 30}};
    (void)sm.apply(dot.data(), 1, 1, 3, f, p);
}

void test_tracked_face_helpers() {
    const CropSpec spec{StyleInfo::Crop::DctNet288, 288, 0.75f};
    TrackedFace t;
    SkinFace out;
    out.opacity = 0.25f;
    CHECK(!skin_face_from_tracked(t, spec, out)); // not visible
    CHECK(out.opacity == 0.25f);

    // Crop placed at 2x scale with its top-left corner at (100, 50).
    t.visible = true;
    t.fade = 0.5f;
    t.crop_to_frame = Affine{2.0f, 0.0f, 100.0f, 0.0f, 2.0f, 50.0f};
    t.box_x = 300;
    t.box_y = 200;
    t.box_w = 200;
    t.box_h = 260;
    CHECK(skin_face_from_tracked(t, spec, out));
    const Landmarks5 ref = dctnet_reference_points(288, 0.75f);
    for (size_t i = 0; i < ref.size(); ++i) {
        CHECK(std::fabs(out.landmarks[i].x - (2.0f * ref[i].x + 100.0f)) < 1.0e-3f);
        CHECK(std::fabs(out.landmarks[i].y - (2.0f * ref[i].y + 50.0f)) < 1.0e-3f);
    }
    CHECK(out.opacity == 0.5f);
    CHECK(out.box_x == 300 && out.box_y == 200 && out.box_w == 200 && out.box_h == 260);

    const CropSpec ffhq{StyleInfo::Crop::Ffhq, 512, 1.0f};
    CHECK(skin_face_from_tracked(t, ffhq, out));
    CHECK(out.landmarks[1].x > out.landmarks[0].x && out.landmarks[3].y > out.landmarks[0].y);

    t.crop_to_frame.tx = kNaN;
    out.opacity = 0.25f;
    CHECK(!skin_face_from_tracked(t, spec, out));
    CHECK(out.opacity == 0.25f);

    FaceObservation obs;
    obs.x = 10;
    obs.y = 20;
    obs.w = 30;
    obs.h = 40;
    obs.landmarks = test_face().landmarks;
    const SkinFace f = skin_face_from_observation(obs);
    CHECK(f.box_x == 10 && f.box_y == 20 && f.box_w == 30 && f.box_h == 40 && f.opacity == 1.0f);
    CHECK(f.landmarks[2].x == 320.0f && f.landmarks[2].y == 265.0f);
}

} // namespace

int main() {
    test_strength_zero_is_identity();
    test_smooths_skin_only();
    test_beard_is_preserved();
    test_strength_and_detail_are_monotonic();
    test_tone_and_brighten();
    test_deterministic_and_stable();
    test_degenerate_input_is_safe();
    test_tracked_face_helpers();
    std::cout << "skin_smooth_test OK\n";
    return 0;
}
