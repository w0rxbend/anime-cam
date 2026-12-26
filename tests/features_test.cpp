#include "features/face_align.hpp"
#include "features/face_tracker.hpp"
#include "features/image_ops.hpp"
#include "features/one_euro.hpp"
#include "features/parallel_for.hpp"
#include "features/style_registry.hpp"
#include "test_macros.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace acam;

namespace {

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr float kInf = std::numeric_limits<float>::infinity();

bool near(double a, double b, double tol) {
    return std::fabs(a - b) <= tol;
}

bool affine_near(const Affine& m, const double ref[6], double tol) {
    return near(m.a, ref[0], tol) && near(m.b, ref[1], tol) && near(m.tx, ref[2], tol) &&
           near(m.c, ref[3], tol) && near(m.d, ref[4], tol) && near(m.ty, ref[5], tol);
}

bool affine_finite(const Affine& m) {
    return m.finite();
}

// Deterministic pseudo-random numbers in [-1, 1).
struct Lcg {
    uint32_t state = 0x1234567U;
    float next() {
        state = state * 1664525U + 1013904223U;
        return static_cast<float>(state >> 8) / 8388608.0f - 1.0f;
    }
};

// ---------------------------------------------------------------- registry ----

// Sizes fed to a full-frame network: both sides on the model's multiple, or
// ncnn silently returns garbage.
void test_model_input_size() {
    int w = -1;
    int h = -1;
    // The case that goes wrong with plain scaling: 480 wide of a 16:9 frame is 270 high.
    CHECK(model_input_size(1280, 720, 480, 8, w, h) && w == 480 && h == 272);
    CHECK(model_input_size(1280, 720, 512, 8, w, h) && w == 512 && h == 288);
    CHECK(model_input_size(1280, 720, 640, 8, w, h) && w == 640 && h == 360);
    CHECK(model_input_size(1920, 1080, 384, 8, w, h) && w == 384 && h == 216);
    CHECK(model_input_size(640, 480, 512, 8, w, h) && w == 512 && h == 384);
    CHECK(model_input_size(480, 270, 512, 8, w, h) && w == 480 && h == 272); // never wider than the frame
    CHECK(model_input_size(1280, 720, 500, 8, w, h) && w == 504 && h == 280); // 283.5 -> 280
    CHECK(model_input_size(1280, 720, 644, 8, w, h) && w == 648 && h == 368); // 644 -> 648, 364.5 -> 368
    CHECK(model_input_size(641, 361, 1280, 8, w, h) && w == 640 && h == 360); // odd frame
    CHECK(model_input_size(1279, 719, 1280, 8, w, h) && w == 1280 && h == 720);
    // The DCT-Net background models keep their multiple of 4.
    CHECK(model_input_size(1280, 720, 640, 4, w, h) && w == 640 && h == 360);
    CHECK(model_input_size(1280, 720, 480, 4, w, h) && w == 480 && h == 272); // 270 rounds half up
    CHECK(model_input_size(640, 427, 256, 4, w, h) && w == 256 && h == 172);
    // Limits: 32..2048 on the multiple.
    CHECK(model_input_size(4000, 100, 4000, 8, w, h) && w == 2048 && h == 48);
    CHECK(model_input_size(20, 20, 512, 8, w, h) && w == 32 && h == 32);
    CHECK(model_input_size(100, 4000, 100, 8, w, h) && w == 104 && h == 2048);
    CHECK(model_input_size(8192, 8192, 1280, 1, w, h) && w == 1280 && h == 1280);
    // Everything it returns is on the multiple, for any frame.
    for (const int multiple : {1, 4, 8, 16, 32}) {
        for (int fw = 33; fw < 2000; fw += 97) {
            for (int fh = 35; fh < 1500; fh += 113) {
                for (const int target : {256, 333, 512, 640, 1280}) {
                    CHECK(model_input_size(fw, fh, target, multiple, w, h));
                    CHECK(w % multiple == 0 && h % multiple == 0);
                    CHECK(w >= 32 && w <= 2048 && h >= 32 && h <= 2048);
                }
            }
        }
    }
    // Bad arguments leave the outputs alone.
    w = 7;
    h = 9;
    CHECK(!model_input_size(0, 720, 512, 8, w, h));
    CHECK(!model_input_size(1280, 0, 512, 8, w, h));
    CHECK(!model_input_size(1280, 720, 0, 8, w, h));
    CHECK(!model_input_size(1280, 720, 512, 0, w, h));
    CHECK(!model_input_size(1280, 720, 512, 64, w, h));
    CHECK(!model_input_size(-5, -5, -5, -5, w, h));
    CHECK(w == 7 && h == 9);
}

void test_style_registry() {
    const auto styles = all_styles();
    CHECK(styles.size() == 9);

    std::set<std::string> names;
    for (const StyleInfo& s : styles) {
        CHECK(!s.name.empty());
        CHECK(!s.label.empty());
        CHECK(!s.description.empty());
        CHECK(!s.licence.empty());
        CHECK(names.insert(std::string(s.name)).second);
        if (s.full_frame()) {
            // One network for the whole picture: no head model, no face crop.
            CHECK(s.head_model.empty());
            CHECK(s.has_background_model());
            CHECK(s.crop_size == 0);
        } else {
            CHECK(!s.head_model.empty());
            CHECK(s.crop_size >= 128 && s.crop_size % 4 == 0);
            CHECK(s.crop_scale > 0.0f);
            CHECK(s.bg_size_multiple == 4 && s.default_bg_width == 0);
        }
        CHECK(s.external == !s.install_script.empty());
        CHECK(s.bg_size_multiple >= 1 && s.bg_size_multiple <= 32);
        CHECK(find_style(s.name) == &s);
        for (const char ch : s.name) {
            CHECK((ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9'));
        }
    }
    for (const char* expected : {"anime", "3d", "handdrawn", "sketch", "artstyle", "design", "illustration", "paint",
                                 "ghibli"}) {
        CHECK(find_style(expected) != nullptr);
    }

    CHECK(default_style().name == "artstyle");
    CHECK(&default_style() == find_style("artstyle"));
    CHECK(!default_style().external && !default_style().full_frame());
    CHECK(find_style("") == nullptr);
    CHECK(find_style("Anime") == nullptr);
    CHECK(find_style("sd-design") == nullptr);
    CHECK(find_style("soft") == nullptr);

    const StyleInfo& anime = *find_style("anime");
    CHECK(anime.head_model == "dctnet_anime_h");
    CHECK(anime.bg_model == "dctnet_anime_bg");
    CHECK(anime.crop == StyleInfo::Crop::DctNet288);
    CHECK(anime.crop_size == 288);
    CHECK(anime.crop_scale == 0.75f);
    CHECK(anime.color == StyleColor::Bgr);
    CHECK(anime.range == StyleRange::Byte);
    CHECK(anime.mask == StyleInfo::Mask::DctNetAlpha);
    CHECK(anime.has_background_model());

    // Styles whose official background model is the head model itself.
    for (const char* shared : {"3d", "sketch", "artstyle", "illustration"}) {
        const StyleInfo* s = find_style(shared);
        CHECK(s != nullptr);
        CHECK(s->bg_model == s->head_model);
    }
    CHECK(find_style("handdrawn")->bg_model == "dctnet_handdrawn_bg");
    CHECK(find_style("design")->head_model == "dctnet_design_h");
    CHECK(find_style("design")->bg_model == "dctnet_design_bg");
    CHECK(find_style("illustration")->head_model == "dctnet_illustration_h");

    const StyleInfo& paint = *find_style("paint");
    CHECK(paint.head_model == "face_paint_512_v2");
    CHECK(paint.bg_model.empty());
    CHECK(!paint.has_background_model());
    CHECK(paint.crop == StyleInfo::Crop::Ffhq);
    CHECK(paint.crop_size == 384);
    CHECK(paint.crop_scale == 1.0f);
    CHECK(paint.color == StyleColor::Rgb);
    CHECK(paint.range == StyleRange::SignedUnit);
    CHECK(paint.mask == StyleInfo::Mask::Ellipse);

    // The optional full-frame style: external weights, RGB [-1, 1], sizes in
    // multiples of 8, its own default processing width.
    const StyleInfo& ghibli = *find_style("ghibli");
    CHECK(ghibli.kind == StyleInfo::Kind::FullFrame && ghibli.full_frame());
    CHECK(ghibli.bg_model == "agv3_ghibli_c1");
    CHECK(ghibli.color == StyleColor::Rgb);
    CHECK(ghibli.range == StyleRange::SignedUnit);
    CHECK(ghibli.bg_size_multiple == 8);
    CHECK(ghibli.default_bg_width == 512);
    CHECK(ghibli.external);
    CHECK(ghibli.install_script == "tools/convert/fetch_ghibli.sh");
    CHECK(ghibli.licence.find("non-commercial") != std::string_view::npos);
    for (const StyleInfo& s : styles) {
        CHECK(s.external == (s.name == "ghibli"));
        CHECK(s.full_frame() == (s.name == "ghibli"));
    }

    CHECK(is_valid_region("face"));
    CHECK(is_valid_region("eyes"));
    CHECK(!is_valid_region("Eyes"));
    CHECK(!is_valid_region(""));
    CHECK(!is_valid_region("mouth"));
    CHECK(kDefaultRegion == "face");

    CHECK(is_valid_background("stylized"));
    CHECK(is_valid_background("original"));
    CHECK(!is_valid_background("soft"));
    CHECK(!is_valid_background(""));
    CHECK(kDefaultBackground == "stylized");

    const std::string csv = style_names_csv();
    CHECK(csv.rfind("anime, 3d, ", 0) == 0);
    CHECK(csv.find("paint") != std::string::npos);
    CHECK(csv.find("ghibli") != std::string::npos);

    const std::string json = styles_json_array();
    CHECK(json.front() == '[' && json.back() == ']');
    CHECK(json.find("{\"name\":\"anime\",\"label\":\"Anime\",") == 1);
    for (const StyleInfo& s : styles) {
        CHECK(json.find("\"name\":\"" + std::string(s.name) + "\"") != std::string::npos);
    }
    CHECK(json.find("\"name\":\"paint\"") < json.find("\"background\":false"));
    CHECK(json.find("\"kind\":\"face\",\"external\":false}") != std::string::npos);
    CHECK(json.find("\"name\":\"ghibli\"") < json.find("\"kind\":\"frame\",\"external\":true}"));
    CHECK(json.find("\"kind\":\"frame\"") == json.rfind("\"kind\":\"frame\""));
    size_t objects = 0;
    int depth = 0;
    for (const char ch : json) {
        if (ch == '{') {
            ++depth;
            ++objects;
        } else if (ch == '}') {
            --depth;
        }
        CHECK(depth >= 0 && depth <= 1);
        CHECK(static_cast<unsigned char>(ch) >= 0x20);
    }
    CHECK(depth == 0 && objects == styles.size());
}

// --------------------------------------------------------------- alignment ----

void test_affine_basics() {
    const Affine id{};
    const Vec2 p = id.apply(Vec2{3.5f, -2.0f});
    CHECK(p.x == 3.5f && p.y == -2.0f);
    CHECK(id.scale() == 1.0f);

    const Affine m{1.2f, -0.5f, 30.0f, 0.5f, 1.2f, -7.0f};
    Affine inv;
    CHECK(m.invert(inv));
    const Affine round_trip = Affine::compose(inv, m);
    const double identity[6] = {1, 0, 0, 0, 1, 0};
    CHECK(affine_near(round_trip, identity, 1e-5));
    const Vec2 q = inv.apply(m.apply(Vec2{123.0f, 45.0f}));
    CHECK(near(q.x, 123.0, 1e-3) && near(q.y, 45.0, 1e-3));
    CHECK(near(m.scale(), 1.3, 1e-6));

    // compose(outer, inner) applies inner first.
    const Affine shift{1, 0, 10, 0, 1, 0};
    const Affine twice{2, 0, 0, 0, 2, 0};
    CHECK(near(Affine::compose(twice, shift).apply(Vec2{1, 1}).x, 22.0, 1e-6));
    CHECK(near(Affine::compose(shift, twice).apply(Vec2{1, 1}).x, 12.0, 1e-6));

    Affine untouched{9, 9, 9, 9, 9, 9};
    const Affine singular{1, 2, 0, 2, 4, 0};
    CHECK(!singular.invert(untouched));
    CHECK(untouched.a == 9.0f && untouched.ty == 9.0f);
    const Affine bad{kNaN, 0, 0, 0, 1, 0};
    CHECK(!bad.finite());
    CHECK(!bad.invert(untouched));
    CHECK(untouched.a == 9.0f);
}

void test_similarity_estimation() {
    const std::vector<Vec2> src = {{10, 20}, {110, 25}, {60, 80}, {20, 130}, {100, 128}};

    // Known rotation + scale + translation is recovered.
    const double angle = 0.5235987755982988; // 30 degrees
    const double scale = 1.7;
    const double a = scale * std::cos(angle);
    const double b = scale * std::sin(angle);
    const double want[6] = {a, -b, 40.0, b, a, -15.0};
    std::vector<Vec2> dst;
    for (const Vec2& p : src) {
        dst.push_back(Vec2{static_cast<float>(a * p.x - b * p.y + 40.0), static_cast<float>(b * p.x + a * p.y - 15.0)});
    }
    Affine m;
    CHECK(estimate_similarity(src, dst, m));
    CHECK(affine_near(m, want, 1e-4));
    CHECK(near(m.scale(), 1.7, 1e-5));

    // Identity, and a pure translation from just two points.
    CHECK(estimate_similarity(src, src, m));
    const double identity[6] = {1, 0, 0, 0, 1, 0};
    CHECK(affine_near(m, identity, 1e-6));
    const std::vector<Vec2> two_a = {{0, 0}, {10, 0}};
    const std::vector<Vec2> two_b = {{5, 7}, {15, 7}};
    CHECK(estimate_similarity(two_a, two_b, m));
    const double shifted[6] = {1, 0, 5, 0, 1, 7};
    CHECK(affine_near(m, shifted, 1e-6));

    // Mirrored target: the best proper rotation is returned, never a reflection.
    std::vector<Vec2> mirrored;
    for (const Vec2& p : src) {
        mirrored.push_back(Vec2{-p.x, p.y});
    }
    CHECK(estimate_similarity(src, mirrored, m));
    CHECK(static_cast<double>(m.a) * m.d - static_cast<double>(m.b) * m.c > 0.0);
    CHECK(m.a == m.d && m.b == -m.c);

    // Least squares with noise stays close to the generating transform.
    Lcg rng;
    std::vector<Vec2> noisy = dst;
    for (Vec2& p : noisy) {
        p.x += 0.5f * rng.next();
        p.y += 0.5f * rng.next();
    }
    CHECK(estimate_similarity(src, noisy, m));
    CHECK(near(m.a, a, 0.02) && near(m.c, b, 0.02) && near(m.tx, 40.0, 2.0) && near(m.ty, -15.0, 2.0));

    // Degenerate inputs fail and leave the output untouched.
    Affine keep{7, 7, 7, 7, 7, 7};
    const std::vector<Vec2> same(5, Vec2{50, 50});
    CHECK(!estimate_similarity(same, dst, keep));          // no spread in the source
    CHECK(!estimate_similarity(src, same, keep));          // collapses to zero scale
    CHECK(!estimate_similarity(std::span<const Vec2>(src.data(), 1), std::span<const Vec2>(dst.data(), 1), keep));
    CHECK(!estimate_similarity(std::span<const Vec2>(), std::span<const Vec2>(), keep));
    std::vector<Vec2> with_nan = src;
    with_nan[2].y = kNaN;
    CHECK(!estimate_similarity(with_nan, dst, keep));
    CHECK(!estimate_similarity(src, with_nan, keep));
    std::vector<Vec2> with_inf = src;
    with_inf[0].x = kInf;
    CHECK(!estimate_similarity(with_inf, dst, keep));
    std::vector<Vec2> huge(5, Vec2{3.0e38f, 3.0e38f});
    huge[1].x = -3.0e38f;
    CHECK(!estimate_similarity(huge, dst, keep) || keep.finite());
    CHECK(keep.a == 7.0f && keep.b == 7.0f && keep.tx == 7.0f && keep.ty == 7.0f);
    double out6[6] = {0};
    CHECK(!estimate_similarity_d(nullptr, nullptr, 5, out6));
}

// Reference values produced by the Python shoot-out code (align.py:
// dctnet_matrix(lm) and umeyama(lm, ffhq_template(size, scale))) for three
// faces of its test set: frontal, glasses with roll, three-quarter view.
struct TemplateCase {
    Landmarks5 lm;
    double dct288[6];
    double ffhq384[6];
    double ffhq512_s08[6];
};

const TemplateCase kTemplateCases[] = {
    {{{{355.234772f, 172.523529f}, {440.150757f, 172.604507f}, {400.601837f, 221.518936f},
       {366.178619f, 257.247253f}, {430.990082f, 257.224854f}}},
     {0.885368347, -0.000316111429, -206.888077, 0.000316111429, 0.885368347, -14.9693661},
     {1.1686687, -0.00155878837, -273.100494, 0.00155878837, 1.1686687, -22.8071406},
     {1.24657994, -0.00166270759, -240.107193, 0.00166270759, 1.24657994, 26.8723833}},
    {{{{168.804489f, 187.187927f}, {241.824051f, 181.133377f}, {208.244186f, 224.487167f},
       {179.507187f, 261.829773f}, {243.654068f, 256.447174f}}},
     {0.98193568, -0.0764944777, -41.6646614, 0.0764944777, 0.98193568, -57.5504837},
     {1.2986349, -0.101530432, -55.6522622, 0.101530432, 1.2986349, -79.2302457},
     {1.38521056, -0.108299128, -8.16241297, 0.108299128, 1.38521056, -33.312262}},
    {{{{318.787933f, 227.746582f}, {413.723999f, 202.898148f}, {397.707581f, 271.647461f},
       {353.293945f, 333.918335f}, {426.823822f, 313.221436f}}},
     {0.690566182, -0.160644457, -74.5080948, 0.160644457, 0.690566182, -71.1570663},
     {0.897969063, -0.215629932, -92.4588918, 0.215629932, 0.897969063, -94.2265641},
     {0.957833667, -0.23000526, -47.4228179, 0.23000526, 0.957833667, -49.3083351}},
};

void test_crop_templates() {
    // Reference points (align.dctnet_ref_points() / ffhq_template()).
    const Landmarks5 dct = dctnet_reference_points();
    CHECK(near(dct[0].x, 111.78244195, 1e-4) && near(dct[0].y, 137.62857956, 1e-4));
    CHECK(near(dct[2].x, 145.97717122, 1e-4) && near(dct[2].y, 176.27773393, 1e-4));
    CHECK(near(dct[4].x, 174.33623641, 1e-4) && near(dct[4].y, 215.75076729, 1e-4));
    const Landmarks5 ffhq = ffhq_reference_points(512, 1.0f);
    CHECK(near(ffhq[0].x, 192.98138, 1e-4) && near(ffhq[4].y, 371.15118, 1e-4));
    const Landmarks5 ffhq_small = ffhq_reference_points(384, 0.8f);
    CHECK(near(ffhq_small[0].x, (192.98138 * 0.75 - 192.0) * 0.8 + 192.0, 1e-4));

    for (const TemplateCase& tc : kTemplateCases) {
        Affine m;
        CHECK(dctnet_crop_transform(tc.lm, m));
        CHECK(affine_near(m, tc.dct288, 1e-3));
        CHECK(ffhq_crop_transform(tc.lm, 384, 1.0f, m));
        CHECK(affine_near(m, tc.ffhq384, 1e-3));
        CHECK(ffhq_crop_transform(tc.lm, 512, 0.8f, m));
        CHECK(affine_near(m, tc.ffhq512_s08, 1e-3));

        // Dispatch by spec, and the pose round trip used by the tracker.
        Affine via_spec;
        const CropSpec dct_spec{StyleInfo::Crop::DctNet288, 288, 0.75f};
        const CropSpec ffhq_spec{StyleInfo::Crop::Ffhq, 384, 1.0f};
        CHECK(crop_transform(dct_spec, tc.lm, via_spec));
        CHECK(affine_near(via_spec, tc.dct288, 1e-3));
        CHECK(crop_transform(ffhq_spec, tc.lm, via_spec));
        CHECK(affine_near(via_spec, tc.ffhq384, 1e-3));

        for (const CropSpec& spec : {dct_spec, ffhq_spec}) {
            CropPose pose;
            CHECK(crop_pose(spec, tc.lm, pose));
            Affine c2f;
            Affine f2c;
            CHECK(pose_to_transforms(pose, spec.size, c2f, f2c));
            CHECK(affine_near(f2c, spec.kind == StyleInfo::Crop::Ffhq ? tc.ffhq384 : tc.dct288, 1e-3));
            const double identity[6] = {1, 0, 0, 0, 1, 0};
            CHECK(affine_near(Affine::compose(f2c, c2f), identity, 2e-4));
            const Vec2 centre = c2f.apply(Vec2{spec.size * 0.5f, spec.size * 0.5f});
            CHECK(near(centre.x, pose.cx, 1e-2) && near(centre.y, pose.cy, 1e-2));
        }

        // The eyes land roughly on the template's eye line.
        CHECK(dctnet_crop_transform(tc.lm, m));
        const Vec2 left_eye = m.apply(tc.lm[0]);
        const Vec2 right_eye = m.apply(tc.lm[1]);
        CHECK(near(left_eye.y, dct[0].y, 12.0) && near(right_eye.y, dct[1].y, 12.0));
        CHECK(left_eye.x < right_eye.x);
    }

    CHECK(crop_spec_for(*find_style("paint")) == (CropSpec{StyleInfo::Crop::Ffhq, 384, 1.0f}));
    CHECK(crop_spec_for(default_style()) == CropSpec{});

    // Degenerate landmarks and arguments.
    Affine keep{5, 5, 5, 5, 5, 5};
    Landmarks5 collapsed;
    collapsed.fill(Vec2{100, 100});
    CHECK(!dctnet_crop_transform(collapsed, keep));
    CHECK(!ffhq_crop_transform(collapsed, 384, 1.0f, keep));
    Landmarks5 nan_lm = kTemplateCases[0].lm;
    nan_lm[3].x = kNaN;
    CHECK(!dctnet_crop_transform(nan_lm, keep));
    CHECK(!ffhq_crop_transform(nan_lm, 384, 1.0f, keep));
    CHECK(!ffhq_crop_transform(kTemplateCases[0].lm, 0, 1.0f, keep));
    CHECK(!ffhq_crop_transform(kTemplateCases[0].lm, 384, 0.0f, keep));
    CHECK(!ffhq_crop_transform(kTemplateCases[0].lm, 384, kNaN, keep));
    CHECK(!dctnet_crop_transform(kTemplateCases[0].lm, keep, -288));
    CropPose pose;
    CHECK(!crop_pose(CropSpec{}, collapsed, pose));
    CHECK(keep.a == 5.0f && keep.ty == 5.0f);
    Affine c2f;
    Affine f2c;
    CropPose bad;
    bad.cx = std::numeric_limits<double>::quiet_NaN();
    CHECK(!pose_to_transforms(bad, 288, c2f, f2c));
    CHECK(!pose_to_transforms(CropPose{}, 0, c2f, f2c));
}

// ---------------------------------------------------------------- One-Euro ----

void test_one_euro() {
    OneEuroFilter f(1.0, 0.0);
    CHECK(!f.initialized());
    CHECK(f.filter(5.0, 0.033) == 5.0); // the first sample passes through
    CHECK(f.initialized());
    for (int i = 0; i < 50; ++i) {
        CHECK(f.filter(5.0, 0.033) == 5.0); // constant input: exactly constant output
    }

    // Garbage is ignored.
    CHECK(f.filter(std::numeric_limits<double>::quiet_NaN(), 0.033) == 5.0);
    CHECK(f.filter(std::numeric_limits<double>::infinity(), 0.033) == 5.0);
    CHECK(f.filter(9.0, 0.0) == 5.0);
    CHECK(f.filter(9.0, -1.0) == 5.0);
    CHECK(f.filter(9.0, std::numeric_limits<double>::quiet_NaN()) == 5.0);
    f.set_params(std::numeric_limits<double>::quiet_NaN(), -3.0, 0.0);
    CHECK(f.filter(5.0, 0.033) == 5.0);

    // Step response: monotonic, no overshoot, converges.
    double prev = 5.0;
    for (int i = 0; i < 300; ++i) {
        const double v = f.filter(15.0, 0.033);
        CHECK(v >= prev && v <= 15.0);
        prev = v;
    }
    CHECK(near(prev, 15.0, 1e-3));

    // Jitter is attenuated strongly at rest...
    OneEuroFilter rest(1.0, 0.0);
    Lcg rng;
    double max_dev = 0.0;
    rest.filter(100.0, 0.033);
    for (int i = 0; i < 400; ++i) {
        const double v = rest.filter(100.0 + rng.next(), 0.033);
        if (i > 30) {
            max_dev = std::max(max_dev, std::fabs(v - 100.0));
        }
    }
    CHECK(max_dev < 0.45);

    // ...while beta makes the filter follow fast motion with far less lag.
    OneEuroFilter slow(1.0, 0.0);
    OneEuroFilter fast(1.0, 0.5);
    slow.filter(0.0, 0.033);
    fast.filter(0.0, 0.033);
    double x = 0.0;
    double lag_slow = 0.0;
    double lag_fast = 0.0;
    for (int i = 0; i < 60; ++i) {
        x += 10.0; // 300 units per second
        lag_slow = x - slow.filter(x, 0.033);
        lag_fast = x - fast.filter(x, 0.033);
    }
    CHECK(lag_fast > 0.0 && lag_fast < lag_slow * 0.1);

    f.reset();
    CHECK(!f.initialized());
    f.reset(3.0);
    CHECK(f.initialized() && f.value() == 3.0);
    f.offset(2.0);
    CHECK(f.value() == 5.0);
}

// ----------------------------------------------------------------- tracker ----

// A synthetic face: the DCT-Net template landmarks placed with a similarity.
FaceObservation make_face(float cx, float cy, float scale, float rotation = 0.0f, float score = 0.9f) {
    const Landmarks5 ref = dctnet_reference_points();
    const float c = std::cos(rotation) * scale;
    const float s = std::sin(rotation) * scale;
    FaceObservation f;
    for (size_t i = 0; i < 5; ++i) {
        const float x = ref[i].x - 144.0f;
        const float y = ref[i].y - 144.0f;
        f.landmarks[i] = Vec2{cx + c * x - s * y, cy + s * x + c * y};
    }
    const float half = 70.0f * scale; // detector box around the face
    f.x = cx - half;
    f.y = cy - half * 1.2f;
    f.w = 2.0f * half;
    f.h = 2.4f * half;
    f.score = score;
    return f;
}

TrackedFace feed(FaceTracker& t, const FaceObservation& f, int64_t now) {
    return t.update(std::span<const FaceObservation>(&f, 1), 1280, 720, now);
}

TrackedFace feed_none(FaceTracker& t, int64_t now) {
    return t.update(std::span<const FaceObservation>(), 1280, 720, now);
}

void test_tracker_still_head() {
    FaceTracker tracker;
    const FaceObservation face = make_face(640.0f, 360.0f, 1.4f, 0.05f);

    // Exactly repeated input: exactly repeated output, from the first frame on.
    int64_t now = 1000;
    const TrackedFace first = feed(tracker, face, now);
    CHECK(first.track_id == 1);
    CHECK(first.detected && !first.holding);
    CHECK(affine_finite(first.frame_to_crop) && affine_finite(first.crop_to_frame));
    Affine expect;
    CHECK(dctnet_crop_transform(face.landmarks, expect));
    const double expect6[6] = {expect.a, expect.b, expect.tx, expect.c, expect.d, expect.ty};
    CHECK(affine_near(first.frame_to_crop, expect6, 2e-3));
    CHECK(near(first.center.x, 640.0, 0.05) && near(first.center.y, 360.0, 0.05));
    CHECK(near(first.scale, 1.4, 1e-3) && near(first.rotation, 0.05, 1e-4));
    for (int i = 0; i < 90; ++i) {
        now += 33;
        const TrackedFace r = feed(tracker, face, now);
        CHECK(r.frame_to_crop == first.frame_to_crop);
        CHECK(r.crop_to_frame == first.crop_to_frame);
        CHECK(r.track_id == 1);
    }

    // Detector jitter of +-0.4 px on every landmark coordinate: after the
    // filters settle the transform is bit-identical frame after frame.
    FaceTracker jittery;
    Lcg rng;
    now = 5000;
    TrackedFace settled;
    int changes_after_settle = 0;
    for (int i = 0; i < 240; ++i) {
        FaceObservation noisy = face;
        for (Vec2& p : noisy.landmarks) {
            p.x += 0.4f * rng.next();
            p.y += 0.4f * rng.next();
        }
        noisy.x += rng.next();
        noisy.w += rng.next();
        const TrackedFace r = feed(jittery, noisy, now);
        now += (i % 3 == 0) ? 34 : 33;
        CHECK(r.visible || i == 0);
        if (i == 45) {
            settled = r;
        } else if (i > 45) {
            if (!(r.frame_to_crop == settled.frame_to_crop) || !(r.crop_to_frame == settled.crop_to_frame)) {
                ++changes_after_settle;
            }
        }
    }
    CHECK(changes_after_settle == 0);
    CHECK(near(settled.center.x, 640.0, 1.0) && near(settled.center.y, 360.0, 1.0));

    // smoothing = 0 is the raw detector transform on every frame.
    FaceTrackerConfig raw_cfg;
    raw_cfg.smoothing = 0.0f;
    FaceTracker raw(raw_cfg);
    now = 9000;
    int raw_changes = 0;
    Affine prev{};
    for (int i = 0; i < 30; ++i) {
        FaceObservation noisy = face;
        for (Vec2& p : noisy.landmarks) {
            p.x += 0.4f * rng.next();
            p.y += 0.4f * rng.next();
        }
        const TrackedFace r = feed(raw, noisy, now);
        now += 33;
        Affine want;
        CHECK(dctnet_crop_transform(noisy.landmarks, want));
        const double want6[6] = {want.a, want.b, want.tx, want.c, want.d, want.ty};
        CHECK(affine_near(r.frame_to_crop, want6, 2e-3));
        if (i > 0 && !(r.frame_to_crop == prev)) {
            ++raw_changes;
        }
        prev = r.frame_to_crop;
    }
    CHECK(raw_changes > 20);
}

void test_tracker_step_response() {
    FaceTracker tracker;
    int64_t now = 0;
    for (int i = 0; i < 30; ++i) {
        feed(tracker, make_face(500.0f, 360.0f, 1.4f), now);
        now += 33;
    }
    // The head jumps 60 px to the right, grows and tilts.
    const FaceObservation moved = make_face(560.0f, 350.0f, 1.6f, 0.2f);
    TrackedFace r = feed(tracker, moved, now);
    CHECK(r.track_id == 1); // same face, not a new track
    CHECK(r.center.x > 500.5f && r.center.x < 560.0f); // on its way, not yet there
    float prev_x = r.center.x;
    for (int i = 0; i < 20; ++i) {
        now += 33;
        r = feed(tracker, moved, now);
        CHECK(r.center.x >= prev_x - 1e-3f && r.center.x <= 560.01f); // monotonic, no overshoot
        prev_x = r.center.x;
    }
    // ~0.7 s later it has arrived (up to the dead-zone).
    CHECK(near(r.center.x, 560.0, 1.5) && near(r.center.y, 350.0, 1.5));
    CHECK(near(r.scale, 1.6, 0.02) && near(r.rotation, 0.2, 0.01));

    // Continuous motion is followed with little lag: 300 px/s for one second.
    FaceTracker moving;
    now = 0;
    float x = 300.0f;
    float worst_lag = 0.0f;
    for (int i = 0; i < 30; ++i) {
        r = feed(moving, make_face(x, 360.0f, 1.4f), now);
        if (i > 10) {
            worst_lag = std::max(worst_lag, x - r.center.x);
        }
        now += 33;
        x += 10.0f;
    }
    CHECK(worst_lag >= 0.0f && worst_lag < 8.0f);

    // A full turn of roll crossing +-pi does not spin the crop the long way round.
    FaceTracker rolling;
    now = 0;
    float angle = 3.0f;
    for (int i = 0; i < 40; ++i) {
        r = feed(rolling, make_face(640.0f, 360.0f, 1.4f, angle), now);
        const float wrapped = std::remainder(angle - r.rotation, 6.2831853f);
        CHECK(std::fabs(wrapped) < 0.12f);
        now += 33;
        angle += 0.02f;
        if (angle > 3.14159265f) {
            angle -= 6.2831853f;
        }
    }
}

void test_tracker_dropout() {
    FaceTrackerConfig cfg;
    cfg.hold_ms = 300;
    cfg.fade_out_ms = 150;
    cfg.fade_in_ms = 120;
    FaceTracker tracker(cfg);
    const FaceObservation face = make_face(640.0f, 360.0f, 1.4f);

    // Fade in: starts transparent, rises monotonically to 1 in about 120 ms.
    int64_t now = 10'000;
    TrackedFace r = feed(tracker, face, now);
    CHECK(r.fade == 0.0f && !r.visible && r.detected);
    float prev_fade = 0.0f;
    bool saw_partial = false;
    for (int i = 0; i < 6; ++i) {
        now += 33;
        r = feed(tracker, face, now);
        CHECK(r.fade >= prev_fade);
        saw_partial = saw_partial || (r.fade > 0.0f && r.fade < 1.0f);
        prev_fade = r.fade;
    }
    CHECK(saw_partial && r.fade == 1.0f && r.visible);
    const TrackedFace steady = r;

    // Detector drops out: the last transform is held, fully opaque, for hold_ms.
    const int64_t lost_at = now;
    for (int i = 0; i < 9; ++i) { // up to 297 ms
        now += 33;
        r = feed_none(tracker, now);
        CHECK(r.visible && r.holding && !r.detected);
        CHECK(r.fade == 1.0f);
        CHECK(r.frame_to_crop == steady.frame_to_crop && r.crop_to_frame == steady.crop_to_frame);
        CHECK(r.track_id == steady.track_id);
    }
    // Then it fades out gradually instead of popping.
    int partial_frames = 0;
    prev_fade = 1.0f;
    int64_t gone_at = 0;
    for (int i = 0; i < 12; ++i) {
        now += 33;
        r = feed_none(tracker, now);
        CHECK(r.fade <= prev_fade);
        prev_fade = r.fade;
        if (r.fade > 0.0f && r.fade < 1.0f) {
            ++partial_frames;
            CHECK(r.visible && r.holding);
            CHECK(r.frame_to_crop == steady.frame_to_crop);
        }
        if (r.fade == 0.0f && gone_at == 0) {
            gone_at = now;
            CHECK(!r.visible);
        }
    }
    CHECK(partial_frames >= 3);
    CHECK(gone_at - lost_at >= 300 + 120 && gone_at - lost_at <= 300 + 150 + 2 * 33);

    // A face that comes back gets a new track and fades in again.
    now += 33;
    r = feed(tracker, face, now);
    CHECK(r.track_id == steady.track_id + 1);
    CHECK(r.fade < 1.0f);
    for (int i = 0; i < 6; ++i) {
        now += 33;
        r = feed(tracker, face, now);
    }
    CHECK(r.fade == 1.0f && r.visible);

    // A short dropout is bridged: the track survives, opacity never dips.
    for (int i = 0; i < 5; ++i) {
        now += 33;
        r = feed_none(tracker, now);
        CHECK(r.fade == 1.0f && r.holding);
    }
    const uint64_t id = r.track_id;
    now += 33;
    r = feed(tracker, make_face(644.0f, 362.0f, 1.4f), now);
    CHECK(r.track_id == id && r.fade == 1.0f && r.detected && !r.holding);

    // Coming back in the middle of the fade-out: opacity turns around smoothly.
    for (int i = 0; i < 11; ++i) {
        now += 33;
        r = feed_none(tracker, now);
    }
    CHECK(r.fade > 0.0f && r.fade < 1.0f);
    const float mid = r.fade;
    now += 33;
    r = feed(tracker, face, now);
    CHECK(r.fade > mid && r.detected);

    // fade_in_ms = 0 (one-shot image mode): opaque on the very first frame.
    FaceTrackerConfig instant;
    instant.fade_in_ms = 0;
    FaceTracker one_shot(instant);
    r = feed(one_shot, face, 0);
    CHECK(r.visible && r.fade == 1.0f);
}

void test_tracker_detect_every_n() {
    // Detection on every 5th frame only, hold_ms shorter than the detection
    // interval: the face must stay opaque with an unchanged transform between
    // detection passes.
    FaceTrackerConfig cfg;
    cfg.hold_ms = 50;
    FaceTracker tracker(cfg);
    const FaceObservation face = make_face(640.0f, 360.0f, 1.4f);
    int64_t now = 0;
    TrackedFace last;
    for (int frame = 0; frame < 60; ++frame) {
        TrackedFace r;
        if (frame % 5 == 0) {
            r = feed(tracker, face, now);
        } else {
            r = tracker.advance(1280, 720, now);
            CHECK(r.frame_to_crop == last.frame_to_crop);
            CHECK(r.detected && !r.holding);
        }
        if (frame > 10) {
            CHECK(r.visible && r.fade == 1.0f);
        }
        last = r;
        now += 33;
    }
    // Once a detection pass misses, the hold / fade clock runs on advance() too.
    TrackedFace r = feed_none(tracker, now);
    CHECK(r.holding && r.fade == 1.0f);
    bool faded_out = false;
    float prev_fade = 1.0f;
    for (int i = 0; i < 10; ++i) {
        now += 33;
        r = tracker.advance(1280, 720, now);
        CHECK(r.fade <= prev_fade);
        prev_fade = r.fade;
        faded_out = faded_out || !r.visible;
    }
    CHECK(faded_out);

    // advance() before any detection is harmless.
    FaceTracker fresh;
    r = fresh.advance(1280, 720, 0);
    CHECK(!r.visible && r.fade == 0.0f && r.track_id == 0);
}

void test_tracker_primary_face() {
    FaceTrackerConfig cfg;
    cfg.switch_after_ms = 1000;
    cfg.switch_area_ratio = 1.6f;
    cfg.hold_ms = 300;
    FaceTracker tracker(cfg);
    const FaceObservation a = make_face(400.0f, 360.0f, 1.2f);
    const FaceObservation b_small = make_face(900.0f, 360.0f, 1.0f);
    const FaceObservation b_similar = make_face(900.0f, 360.0f, 1.3f); // a bit larger than A
    const FaceObservation b_big = make_face(900.0f, 360.0f, 1.9f);     // 2.5x the area of A

    // With two faces at start the larger one is chosen, whatever the order.
    int64_t now = 0;
    std::vector<FaceObservation> both = {b_small, a};
    TrackedFace r = tracker.update(both, 1280, 720, now);
    CHECK(near(r.center.x, 400.0, 1.0));
    const uint64_t id = r.track_id;

    // A slightly larger second face does not steal the track, however long.
    both = {b_similar, a};
    for (int i = 0; i < 90; ++i) {
        now += 33;
        r = tracker.update(both, 1280, 720, now);
        CHECK(r.track_id == id && near(r.center.x, 400.0, 1.0));
    }

    // The tracked face drops out briefly while the other stays: hold, no jump.
    std::vector<FaceObservation> only_b = {b_similar};
    for (int i = 0; i < 6; ++i) {
        now += 33;
        r = tracker.update(only_b, 1280, 720, now);
        CHECK(r.track_id == id && r.holding && near(r.center.x, 400.0, 1.0));
    }
    now += 33;
    r = tracker.update(both, 1280, 720, now);
    CHECK(r.track_id == id && r.detected && near(r.center.x, 400.0, 1.0));

    // A clearly dominant face takes over, but only after switch_after_ms.
    both = {a, b_big};
    const int64_t challenge_start = now + 33;
    int64_t switched_at = 0;
    for (int i = 0; i < 45; ++i) {
        now += 33;
        r = tracker.update(both, 1280, 720, now);
        if (r.track_id != id && switched_at == 0) {
            switched_at = now;
            CHECK(near(r.center.x, 900.0, 1.0));
        }
    }
    CHECK(switched_at != 0);
    CHECK(switched_at - challenge_start >= 1000 && switched_at - challenge_start <= 1000 + 66);
    CHECK(r.track_id == id + 1 && near(r.center.x, 900.0, 1.0));

    // A dominant face that only flickers in never accumulates the switch time.
    FaceTracker flicker(cfg);
    now = 0;
    for (int i = 0; i < 120; ++i) {
        std::vector<FaceObservation> faces = {a};
        if (i % 20 >= 10) {
            faces.push_back(b_big);
        }
        r = flicker.update(faces, 1280, 720, now);
        CHECK(r.track_id == 1 && near(r.center.x, 400.0, 1.0));
        now += 33;
    }

    // The tracked face leaves for good: after the hold the other is adopted.
    FaceTracker leave(cfg);
    now = 0;
    both = {a, b_small};
    for (int i = 0; i < 10; ++i) {
        r = leave.update(both, 1280, 720, now);
        now += 33;
    }
    CHECK(near(r.center.x, 400.0, 1.0));
    std::vector<FaceObservation> only_small = {b_small};
    bool adopted = false;
    for (int i = 0; i < 15; ++i) {
        r = leave.update(only_small, 1280, 720, now);
        now += 33;
        if (r.track_id == 2) {
            adopted = true;
            CHECK(near(r.center.x, 900.0, 1.0));
            CHECK(i * 33 >= 300 - 33);
        } else {
            CHECK(near(r.center.x, 400.0, 1.0));
        }
    }
    CHECK(adopted);
}

void test_tracker_robustness() {
    FaceTracker tracker;
    const FaceObservation face = make_face(640.0f, 360.0f, 1.4f);
    int64_t now = 0;
    TrackedFace good;
    for (int i = 0; i < 20; ++i) {
        good = feed(tracker, face, now);
        now += 33;
    }
    CHECK(good.visible && good.fade == 1.0f);

    // Garbage observations are treated as "not seen": no NaN leaks out.
    FaceObservation nan_lm = face;
    nan_lm.landmarks[1].x = kNaN;
    FaceObservation inf_box = face;
    inf_box.w = kInf;
    FaceObservation nan_box = face;
    nan_box.x = kNaN;
    FaceObservation collapsed = face;
    collapsed.landmarks.fill(Vec2{640.0f, 360.0f});
    FaceObservation negative = face;
    negative.w = -50.0f;
    FaceObservation far_away = face;
    far_away.landmarks[0].x = 3.0e30f;
    const std::vector<FaceObservation> junk = {nan_lm, inf_box, nan_box, collapsed, negative, far_away};
    for (int i = 0; i < 4; ++i) {
        const TrackedFace r = tracker.update(junk, 1280, 720, now);
        now += 33;
        CHECK(r.holding && r.visible);
        CHECK(r.frame_to_crop == good.frame_to_crop);
        CHECK(affine_finite(r.frame_to_crop) && affine_finite(r.crop_to_frame));
        CHECK(std::isfinite(r.fade) && std::isfinite(r.scale) && std::isfinite(r.rotation));
    }
    // A valid face next to the junk continues the track.
    std::vector<FaceObservation> mixed = junk;
    mixed.push_back(face);
    TrackedFace r = tracker.update(mixed, 1280, 720, now);
    CHECK(r.detected && r.track_id == good.track_id);

    // Timestamps going backwards, repeating, or jumping far ahead.
    now += 33;
    r = feed(tracker, face, now);
    r = feed(tracker, face, now); // dt = 0
    CHECK(r.visible && affine_finite(r.frame_to_crop));
    r = feed(tracker, face, now - 5000); // backwards
    CHECK(r.visible && affine_finite(r.frame_to_crop) && r.track_id == good.track_id);
    r = feed(tracker, make_face(660.0f, 360.0f, 1.4f), now - 4967);
    CHECK(r.visible && affine_finite(r.frame_to_crop));
    r = feed(tracker, face, now + 3'600'000); // long gap: restart, fade in again
    CHECK(affine_finite(r.frame_to_crop) && r.fade < 1.0f && r.track_id == good.track_id + 1);
    for (const int64_t t : {std::numeric_limits<int64_t>::max(), std::numeric_limits<int64_t>::min(),
                            int64_t{0}, std::numeric_limits<int64_t>::max() - 1, int64_t{-1}}) {
        r = feed(tracker, face, t);
        CHECK(std::isfinite(r.fade) && r.fade >= 0.0f && r.fade <= 1.0f);
        CHECK(affine_finite(r.frame_to_crop) && affine_finite(r.crop_to_frame));
        r = feed_none(tracker, t);
        CHECK(std::isfinite(r.fade));
        r = tracker.advance(1280, 720, t);
        CHECK(std::isfinite(r.fade));
    }

    // Resolution change resets the track.
    FaceTracker res;
    now = 0;
    for (int i = 0; i < 10; ++i) {
        r = feed(res, face, now);
        now += 33;
    }
    CHECK(r.track_id == 1 && r.fade == 1.0f);
    r = res.update(std::span<const FaceObservation>(&face, 1), 1920, 1080, now);
    CHECK(r.track_id == 2 && r.fade < 1.0f);
    r = res.update(std::span<const FaceObservation>(&face, 1), 0, -5, now + 33);
    CHECK(std::isfinite(r.fade));

    // A hostile configuration is sanitised.
    FaceTrackerConfig bad;
    bad.smoothing = kNaN;
    bad.hold_ms = -100;
    bad.fade_out_ms = std::numeric_limits<int64_t>::min();
    bad.fade_in_ms = std::numeric_limits<int64_t>::max();
    bad.position_min_cutoff_hz = 0.0f;
    bad.position_beta = kInf;
    bad.shape_min_cutoff_hz = kNaN;
    bad.shape_beta = -1.0f;
    bad.derivative_cutoff_hz = -kInf;
    bad.deadzone = kNaN;
    bad.match_iou = kNaN;
    bad.match_center = kInf;
    bad.switch_area_ratio = 0.0f;
    bad.switch_after_ms = -1;
    bad.reset_gap_ms = 0;
    FaceTracker hostile(bad);
    CHECK(hostile.config().smoothing == 1.0f);
    CHECK(hostile.config().hold_ms == 0);
    CHECK(hostile.config().fade_out_ms == 0);
    CHECK(hostile.config().position_min_cutoff_hz > 0.0f);
    CHECK(std::isfinite(hostile.config().deadzone));
    now = 0;
    for (int i = 0; i < 20; ++i) {
        r = feed(hostile, make_face(600.0f + 3.0f * static_cast<float>(i), 360.0f, 1.4f), now);
        CHECK(affine_finite(r.frame_to_crop) && std::isfinite(r.fade));
        now += 33;
    }
    for (const float s : {0.0f, 0.25f, 4.0f, 100.0f, -3.0f}) {
        FaceTrackerConfig c;
        c.smoothing = s;
        hostile.set_config(c);
        CHECK(hostile.config().smoothing >= 0.0f && hostile.config().smoothing <= 4.0f);
        r = feed(hostile, face, now);
        now += 33;
        CHECK(affine_finite(r.frame_to_crop));
    }

    // Style switch: the transform snaps to the new template, the track goes on.
    FaceTracker style;
    now = 0;
    for (int i = 0; i < 10; ++i) {
        r = feed(style, face, now);
        now += 33;
    }
    const uint64_t id = r.track_id;
    const CropSpec ffhq{StyleInfo::Crop::Ffhq, 384, 1.0f};
    style.set_crop(ffhq);
    CHECK(style.crop() == ffhq);
    r = style.advance(1280, 720, now); // old-template transform must not be handed out
    CHECK(!r.visible);
    now += 33;
    r = feed(style, face, now);
    Affine want;
    CHECK(ffhq_crop_transform(face.landmarks, 384, 1.0f, want));
    const double want6[6] = {want.a, want.b, want.tx, want.c, want.d, want.ty};
    CHECK(affine_near(r.frame_to_crop, want6, 2e-3));
    CHECK(r.track_id == id && r.visible && r.fade == 1.0f);

    // reset() forgets the face.
    style.reset();
    r = style.advance(1280, 720, now + 33);
    CHECK(!r.visible && r.fade == 0.0f);
}

// --------------------------------------------------------------- image ops ----

struct Image {
    int w = 0;
    int h = 0;
    int stride = 0;
    std::vector<uint8_t> buf; // with guard rows before and after
    static constexpr int kGuard = 64;
    static constexpr uint8_t kCanary = 0xA5;

    Image(int width, int height, int pad = 0)
        : w(width), h(height), stride(width * 3 + pad),
          buf(static_cast<size_t>(stride) * static_cast<size_t>(height) + 2 * kGuard, kCanary) {}

    uint8_t* data() { return buf.data() + kGuard; }
    const uint8_t* data() const { return buf.data() + kGuard; }
    uint8_t* px(int x, int y) { return data() + static_cast<ptrdiff_t>(y) * stride + x * 3; }
    const uint8_t* px(int x, int y) const { return data() + static_cast<ptrdiff_t>(y) * stride + x * 3; }

    void fill(uint8_t r, uint8_t g, uint8_t b) {
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                px(x, y)[0] = r;
                px(x, y)[1] = g;
                px(x, y)[2] = b;
            }
        }
    }

    void pattern(uint32_t seed) {
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const uint32_t v = (static_cast<uint32_t>(x) * 73856093U) ^ (static_cast<uint32_t>(y) * 19349663U) ^ seed;
                px(x, y)[0] = static_cast<uint8_t>(v);
                px(x, y)[1] = static_cast<uint8_t>(v >> 8);
                px(x, y)[2] = static_cast<uint8_t>(v >> 16);
            }
        }
    }

    // Smooth content (bilinear-friendly).
    void gradient() {
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                px(x, y)[0] = static_cast<uint8_t>((x * 255) / std::max(1, w - 1));
                px(x, y)[1] = static_cast<uint8_t>((y * 255) / std::max(1, h - 1));
                px(x, y)[2] = static_cast<uint8_t>(((x + y) * 255) / std::max(1, w + h - 2));
            }
        }
    }

    bool guards_intact() const {
        for (int i = 0; i < kGuard; ++i) {
            if (buf[static_cast<size_t>(i)] != kCanary || buf[buf.size() - 1 - static_cast<size_t>(i)] != kCanary) {
                return false;
            }
        }
        // Row padding must never be written either.
        for (int y = 0; y < h; ++y) {
            for (int i = w * 3; i < stride; ++i) {
                if (data()[static_cast<ptrdiff_t>(y) * stride + i] != kCanary) {
                    return false;
                }
            }
        }
        return true;
    }

    bool same_pixels(const Image& o) const {
        if (w != o.w || h != o.h) {
            return false;
        }
        for (int y = 0; y < h; ++y) {
            if (std::memcmp(px(0, y), o.px(0, y), static_cast<size_t>(w) * 3) != 0) {
                return false;
            }
        }
        return true;
    }
};

bool pixel_is(const Image& img, int x, int y, int r, int g, int b, int tol = 0) {
    const uint8_t* p = img.px(x, y);
    return std::abs(p[0] - r) <= tol && std::abs(p[1] - g) <= tol && std::abs(p[2] - b) <= tol;
}

void test_parallel_for() {
    CHECK(hardware_threads() >= 1);
    for (const int threads : {1, 2, 4, 9}) {
        for (const int n : {0, 1, 7, 64, 1000}) {
            std::vector<std::atomic<int>> hits(static_cast<size_t>(n));
            std::atomic<int> calls{0};
            parallel_for(0, n, threads, 4, [&](int lo, int hi) {
                CHECK(lo < hi && lo >= 0 && hi <= n);
                calls.fetch_add(1);
                for (int i = lo; i < hi; ++i) {
                    hits[static_cast<size_t>(i)].fetch_add(1);
                }
            });
            for (int i = 0; i < n; ++i) {
                CHECK(hits[static_cast<size_t>(i)].load() == 1);
            }
            CHECK(n == 0 ? calls.load() == 0 : calls.load() >= 1);
        }
    }
    // Offset range, and a nested call (runs inline, must not deadlock).
    std::atomic<long> sum{0};
    parallel_for(100, 300, 4, 1, [&](int lo, int hi) {
        parallel_for(lo, hi, 4, 1, [&](int a, int b) {
            for (int i = a; i < b; ++i) {
                sum.fetch_add(i);
            }
        });
    });
    CHECK(sum.load() == (100 + 299) * 200 / 2);
    // Many small jobs in a row (worker wake-up / hand-over paths).
    for (int rep = 0; rep < 2000; ++rep) {
        std::atomic<int> count{0};
        parallel_for(0, 64, 4, 1, [&](int lo, int hi) { count.fetch_add(hi - lo); });
        CHECK(count.load() == 64);
    }
}

void test_resize() {
    for (const int threads : {1, 4}) {
        // A constant image stays exactly constant at any scale.
        Image flat(64, 36, 5);
        flat.fill(201, 17, 99);
        for (const auto& [dw, dh] : {std::pair{128, 72}, std::pair{31, 17}, std::pair{64, 36}, std::pair{200, 9},
                                      std::pair{1, 1}, std::pair{640, 360}}) {
            Image out(dw, dh, 3);
            CHECK(resize_bilinear_rgb(flat.data(), flat.w, flat.h, flat.stride, out.data(), dw, dh, out.stride, threads));
            for (int y = 0; y < dh; ++y) {
                for (int x = 0; x < dw; ++x) {
                    CHECK(pixel_is(out, x, y, 201, 17, 99));
                }
            }
            CHECK(out.guards_intact());
        }

        // Same size is a copy.
        Image noise(37, 23, 2);
        noise.pattern(1);
        Image copy(37, 23);
        CHECK(resize_bilinear_rgb(noise.data(), 37, 23, noise.stride, copy.data(), 37, 23, copy.stride, threads));
        CHECK(copy.same_pixels(noise));

        // Exact 2x reduction is the 2x2 box average.
        Image src(40, 24);
        src.pattern(7);
        Image half(20, 12);
        CHECK(resize_bilinear_rgb(src.data(), 40, 24, src.stride, half.data(), 20, 12, half.stride, threads));
        for (int y = 0; y < 12; ++y) {
            for (int x = 0; x < 20; ++x) {
                for (int c = 0; c < 3; ++c) {
                    const int avg = (src.px(2 * x, 2 * y)[c] + src.px(2 * x + 1, 2 * y)[c] +
                                     src.px(2 * x, 2 * y + 1)[c] + src.px(2 * x + 1, 2 * y + 1)[c] + 2) / 4;
                    CHECK(std::abs(half.px(x, y)[c] - avg) <= 1);
                }
            }
        }

        // 2x enlargement: half-pixel-centre bilinear (cv::resize convention).
        Image small(4, 2);
        small.fill(0, 0, 0);
        small.px(1, 0)[0] = 200;
        Image big(8, 4);
        CHECK(resize_bilinear_rgb(small.data(), 4, 2, small.stride, big.data(), 8, 4, big.stride, threads));
        // dst x=2 -> src 0.75, x=3 -> 1.25; dst y=0 -> src 0 (clamped), y=1 -> 0.25
        CHECK(std::abs(big.px(2, 0)[0] - 150) <= 1);
        CHECK(std::abs(big.px(3, 0)[0] - 150) <= 1);
        CHECK(std::abs(big.px(1, 0)[0] - 50) <= 1);
        CHECK(std::abs(big.px(2, 1)[0] - 113) <= 2);
        CHECK(big.px(7, 3)[0] == 0);

        // The result does not depend on the thread count.
        Image frame(160, 90);
        frame.pattern(3);
        Image up1(321, 181);
        Image upn(321, 181);
        CHECK(resize_bilinear_rgb(frame.data(), 160, 90, frame.stride, up1.data(), 321, 181, up1.stride, 1));
        CHECK(resize_bilinear_rgb(frame.data(), 160, 90, frame.stride, upn.data(), 321, 181, upn.stride, threads));
        CHECK(up1.same_pixels(upn));
    }

    // Single-channel variant.
    std::vector<uint8_t> mask(320 * 320, 77);
    std::vector<uint8_t> out(288 * 288, 0);
    CHECK(resize_bilinear_gray(mask.data(), 320, 320, 320, out.data(), 288, 288, 288, 2));
    for (const uint8_t v : out) {
        CHECK(v == 77);
    }

    // Invalid arguments.
    Image a(8, 8);
    Image b(8, 8);
    CHECK(!resize_bilinear_rgb(nullptr, 8, 8, 24, b.data(), 8, 8, 24));
    CHECK(!resize_bilinear_rgb(a.data(), 8, 8, 24, nullptr, 8, 8, 24));
    CHECK(!resize_bilinear_rgb(a.data(), 0, 8, 24, b.data(), 8, 8, 24));
    CHECK(!resize_bilinear_rgb(a.data(), 8, 8, 24, b.data(), 8, -1, 24));
    CHECK(!resize_bilinear_rgb(a.data(), 8, 8, 23, b.data(), 8, 8, 24));
    CHECK(!resize_bilinear_rgb(a.data(), 8, 8, 24, b.data(), 4, 4, 11));
}

void test_mirror() {
    for (const int w : {1, 2, 7, 64, 129}) {
        Image img(w, 70, 4);
        img.pattern(static_cast<uint32_t>(w));
        Image orig = img;
        CHECK(mirror_horizontal_rgb(img.data(), w, 70, img.stride, w > 60 ? 4 : 1));
        for (int y = 0; y < 70; ++y) {
            for (int x = 0; x < w; ++x) {
                CHECK(std::memcmp(img.px(x, y), orig.px(w - 1 - x, y), 3) == 0);
            }
        }
        CHECK(img.guards_intact());
        CHECK(mirror_horizontal_rgb(img.data(), w, 70, img.stride, 3)); // involution
        CHECK(img.same_pixels(orig));
    }
    CHECK(!mirror_horizontal_rgb(nullptr, 4, 4, 12));
}

void test_warp() {
    Image src(48, 40, 6);
    src.pattern(11);

    for (const int threads : {1, 4}) {
        // Identity is an exact copy, in every supersampling mode that maps to 1.
        Image out(48, 40, 2);
        CHECK(warp_affine_rgb(src.data(), 48, 40, src.stride, out.data(), 48, 40, out.stride, Affine{},
                              BorderMode::Constant, kWhite, 1, threads));
        CHECK(out.same_pixels(src));
        CHECK(out.guards_intact());
        CHECK(warp_affine_rgb(src.data(), 48, 40, src.stride, out.data(), 48, 40, out.stride, Affine{},
                              BorderMode::Replicate, kBlack, 0, threads)); // auto -> 1 at scale 1
        CHECK(out.same_pixels(src));

        // Integer translation: exact pixels, white where the source runs out.
        const Affine shift{1, 0, 10, 0, 1, -5}; // dst(x, y) = src(x + 10, y - 5)
        CHECK(warp_affine_rgb(src.data(), 48, 40, src.stride, out.data(), 48, 40, out.stride, shift,
                              BorderMode::Constant, kWhite, 1, threads));
        for (int y = 0; y < 40; ++y) {
            for (int x = 0; x < 48; ++x) {
                const int sx = x + 10;
                const int sy = y - 5;
                if (sx >= 0 && sx < 48 && sy >= 0 && sy < 40) {
                    CHECK(std::memcmp(out.px(x, y), src.px(sx, sy), 3) == 0);
                } else {
                    CHECK(pixel_is(out, x, y, 255, 255, 255));
                }
            }
        }
        // Same with edge replication.
        CHECK(warp_affine_rgb(src.data(), 48, 40, src.stride, out.data(), 48, 40, out.stride, shift,
                              BorderMode::Replicate, kWhite, 1, threads));
        for (int y = 0; y < 40; ++y) {
            for (int x = 0; x < 48; ++x) {
                const int sx = std::clamp(x + 10, 0, 47);
                const int sy = std::clamp(y - 5, 0, 39);
                CHECK(std::memcmp(out.px(x, y), src.px(sx, sy), 3) == 0);
            }
        }

        // Half-pixel shift blends neighbours; the constant border bleeds in by half.
        Image flat(16, 16);
        flat.fill(100, 100, 100);
        Image half(16, 16);
        const Affine half_shift{1, 0, 0.5f, 0, 1, 0};
        CHECK(warp_affine_rgb(flat.data(), 16, 16, flat.stride, half.data(), 16, 16, half.stride, half_shift,
                              BorderMode::Constant, Rgb8{200, 0, 100}, 1, threads));
        CHECK(pixel_is(half, 3, 3, 100, 100, 100));
        CHECK(pixel_is(half, 15, 3, 150, 50, 100, 1));

        // A constant image stays constant under rotation, scaling and every
        // supersampling factor (replicated border).
        const Affine rot{1.9f, -0.8f, -7.3f, 0.8f, 1.9f, 2.1f};
        for (const int ss : {0, 1, 2, 3, 4, 9}) {
            Image o(33, 29, 1);
            CHECK(warp_affine_rgb(flat.data(), 16, 16, flat.stride, o.data(), 33, 29, o.stride, rot,
                                  BorderMode::Replicate, kBlack, ss, threads));
            for (int y = 0; y < 29; ++y) {
                for (int x = 0; x < 33; ++x) {
                    CHECK(pixel_is(o, x, y, 100, 100, 100));
                }
            }
            CHECK(o.guards_intact());
        }

        // Entirely outside the source: all border.
        const Affine away{1, 0, 5000, 0, 1, 5000};
        CHECK(warp_affine_rgb(src.data(), 48, 40, src.stride, out.data(), 48, 40, out.stride, away,
                              BorderMode::Constant, Rgb8{1, 2, 3}, 1, threads));
        for (int y = 0; y < 40; ++y) {
            for (int x = 0; x < 48; ++x) {
                CHECK(pixel_is(out, x, y, 1, 2, 3));
            }
        }
    }

    // Thread count does not change the result; supersampling a smooth image
    // stays close to plain bilinear.
    Image grad(200, 150);
    grad.gradient();
    const Affine m{2.2f, 0.3f, 4.0f, -0.3f, 2.2f, 20.0f};
    Image a(72, 60);
    Image b(72, 60);
    Image c(72, 60);
    CHECK(warp_affine_rgb(grad.data(), 200, 150, grad.stride, a.data(), 72, 60, a.stride, m, BorderMode::Constant, kWhite, 0, 1));
    CHECK(warp_affine_rgb(grad.data(), 200, 150, grad.stride, b.data(), 72, 60, b.stride, m, BorderMode::Constant, kWhite, 0, 4));
    CHECK(a.same_pixels(b));
    CHECK(warp_affine_rgb(grad.data(), 200, 150, grad.stride, c.data(), 72, 60, c.stride, m, BorderMode::Replicate, kWhite, 1, 1));
    for (int y = 2; y < 58; ++y) {
        for (int x = 2; x < 60; ++x) {
            const Vec2 s = m.apply(Vec2{static_cast<float>(x), static_cast<float>(y)});
            if (s.x > 2 && s.y > 2 && s.x < 197 && s.y < 147) {
                for (int ch = 0; ch < 3; ++ch) {
                    CHECK(std::abs(a.px(x, y)[ch] - c.px(x, y)[ch]) <= 3);
                }
            }
        }
    }

    // Invalid arguments leave the destination untouched.
    Image keep(48, 40);
    keep.fill(9, 9, 9);
    const Image before = keep;
    CHECK(!warp_affine_rgb(src.data(), 48, 40, src.stride, keep.data(), 48, 40, keep.stride,
                           Affine{kNaN, 0, 0, 0, 1, 0}));
    CHECK(!warp_affine_rgb(src.data(), 48, 40, src.stride, keep.data(), 48, 40, keep.stride,
                           Affine{1, 0, kInf, 0, 1, 0}));
    CHECK(!warp_affine_rgb(src.data(), 48, 40, src.stride, keep.data(), 48, 40, keep.stride,
                           Affine{1e30f, 0, 0, 0, 1e30f, 0}));
    CHECK(!warp_affine_rgb(nullptr, 48, 40, src.stride, keep.data(), 48, 40, keep.stride, Affine{}));
    CHECK(!warp_affine_rgb(src.data(), 48, 40, 10, keep.data(), 48, 40, keep.stride, Affine{}));
    CHECK(keep.same_pixels(before));

    // Degenerate but finite transforms are fine (everything samples one point).
    CHECK(warp_affine_rgb(src.data(), 48, 40, src.stride, keep.data(), 48, 40, keep.stride,
                          Affine{0, 0, 5, 0, 0, 6}, BorderMode::Constant, kWhite, 0, 2));
    CHECK(std::memcmp(keep.px(0, 0), src.px(5, 6), 3) == 0);
    CHECK(std::memcmp(keep.px(47, 39), src.px(5, 6), 3) == 0);
    // 1-pixel source.
    Image dot(1, 1);
    dot.fill(40, 50, 60);
    CHECK(warp_affine_rgb(dot.data(), 1, 1, dot.stride, keep.data(), 48, 40, keep.stride,
                          Affine{0.1f, 0, -2, 0, 0.1f, -2}, BorderMode::Replicate, kWhite, 1, 1));
    CHECK(pixel_is(keep, 20, 20, 40, 50, 60));
}

void test_composite() {
    const int cs = 32;
    Image crop(cs, cs, 3);
    crop.pattern(5);
    const std::vector<uint8_t> full(static_cast<size_t>(cs) * cs, 255);
    const std::vector<uint8_t> none(static_cast<size_t>(cs) * cs, 0);

    Image base(96, 64, 5);
    base.pattern(21);

    for (const int threads : {1, 4}) {
        // Strength 0 / fade 0 / empty mask: frame untouched.
        Image frame = base;
        const Affine place{1, 0, 20, 0, 1, 10}; // crop (0,0) -> frame (20,10)
        CHECK(composite_face(frame.data(), 96, 64, frame.stride, crop.data(), cs, cs, crop.stride,
                             full.data(), cs, place, 0.0f, 1.0f, threads));
        CHECK(frame.same_pixels(base));
        CHECK(composite_face(frame.data(), 96, 64, frame.stride, crop.data(), cs, cs, crop.stride,
                             full.data(), cs, place, 1.0f, 0.0f, threads));
        CHECK(frame.same_pixels(base));
        CHECK(composite_face(frame.data(), 96, 64, frame.stride, crop.data(), cs, cs, crop.stride,
                             none.data(), cs, place, 1.0f, 1.0f, threads));
        CHECK(frame.same_pixels(base));

        // Full mask, strength 1: the crop pixels exactly, nothing else touched.
        for (const uint8_t* mask : {full.data(), static_cast<const uint8_t*>(nullptr)}) {
            frame = base;
            CHECK(composite_face(frame.data(), 96, 64, frame.stride, crop.data(), cs, cs, crop.stride,
                                 mask, cs, place, 1.0f, 1.0f, threads));
            for (int y = 0; y < 64; ++y) {
                for (int x = 0; x < 96; ++x) {
                    const int cx = x - 20;
                    const int cy = y - 10;
                    if (cx >= 0 && cx < cs && cy >= 0 && cy < cs) {
                        CHECK(std::memcmp(frame.px(x, y), crop.px(cx, cy), 3) == 0);
                    } else {
                        CHECK(std::memcmp(frame.px(x, y), base.px(x, y), 3) == 0);
                    }
                }
            }
            CHECK(frame.guards_intact());
        }

        // Half strength, and strength * fade, give the midpoint.
        Image flat_frame(96, 64);
        flat_frame.fill(100, 100, 100);
        Image flat_crop(cs, cs);
        flat_crop.fill(200, 0, 100);
        for (const auto& [strength, fade] : {std::pair{0.5f, 1.0f}, std::pair{1.0f, 0.5f}}) {
            Image f = flat_frame;
            CHECK(composite_face(f.data(), 96, 64, f.stride, flat_crop.data(), cs, cs, flat_crop.stride,
                                 full.data(), cs, place, strength, fade, threads));
            CHECK(pixel_is(f, 30, 20, 150, 50, 100, 1));
            CHECK(pixel_is(f, 19, 20, 100, 100, 100));
        }
        // The mask weights the blend per pixel.
        std::vector<uint8_t> ramp(static_cast<size_t>(cs) * cs);
        for (int y = 0; y < cs; ++y) {
            for (int x = 0; x < cs; ++x) {
                ramp[static_cast<size_t>(y) * cs + x] = static_cast<uint8_t>(x * 255 / (cs - 1));
            }
        }
        {
            Image f = flat_frame;
            CHECK(composite_face(f.data(), 96, 64, f.stride, flat_crop.data(), cs, cs, flat_crop.stride,
                                 ramp.data(), cs, place, 1.0f, 1.0f, threads));
            CHECK(pixel_is(f, 20, 20, 100, 100, 100));
            CHECK(pixel_is(f, 20 + 31, 20, 200, 0, 100));
            CHECK(pixel_is(f, 20 + 16, 20, 100 + 100 * 16 / 31, 100 - 100 * 16 / 31, 100, 2));
        }
        // Out-of-range strength is clamped.
        {
            Image f = flat_frame;
            CHECK(composite_face(f.data(), 96, 64, f.stride, flat_crop.data(), cs, cs, flat_crop.stride,
                                 full.data(), cs, place, 7.0f, 3.0f, threads));
            CHECK(pixel_is(f, 30, 20, 200, 0, 100));
            f = flat_frame;
            CHECK(composite_face(f.data(), 96, 64, f.stride, flat_crop.data(), cs, cs, flat_crop.stride,
                                 full.data(), cs, place, -2.0f, 1.0f, threads));
            CHECK(f.same_pixels(flat_frame));
        }

        // Crop partly outside each frame edge, rotated and scaled: in bounds,
        // guards intact, pixels far from the crop untouched.
        const Affine partial[] = {
            {1, 0, -16, 0, 1, -16},        // top-left corner
            {1, 0, 80, 0, 1, 48},          // bottom-right corner
            {2.5f, 0.7f, 60, -0.7f, 2.5f, -20}, // enlarged, rotated, hanging over the top/right
            {0.3f, 0, 92.5f, 0, 0.3f, 60.5f},   // tiny, over the bottom-right corner
            {-1, 0, 50, 0, 1, 20},         // mirrored placement
            {40, 0, -500, 0, 40, -500},    // the frame is deep inside a huge crop
        };
        for (const Affine& m : partial) {
            Image f = base;
            CHECK(composite_face(f.data(), 96, 64, f.stride, crop.data(), cs, cs, crop.stride,
                                 full.data(), cs, m, 1.0f, 1.0f, threads));
            CHECK(f.guards_intact());
            Affine inv;
            CHECK(m.invert(inv));
            int changed = 0;
            for (int y = 0; y < 64; ++y) {
                for (int x = 0; x < 96; ++x) {
                    const Vec2 c = inv.apply(Vec2{static_cast<float>(x), static_cast<float>(y)});
                    const bool far_outside = c.x < -1.5f || c.y < -1.5f || c.x > cs + 0.5f || c.y > cs + 0.5f;
                    const bool is_changed = std::memcmp(f.px(x, y), base.px(x, y), 3) != 0;
                    CHECK(!(far_outside && is_changed));
                    changed += is_changed ? 1 : 0;
                }
            }
            CHECK(changed > 0);
        }
        // Completely outside the frame on every side: nothing happens.
        const Affine outside[] = {
            {1, 0, -200, 0, 1, 10}, {1, 0, 300, 0, 1, 10}, {1, 0, 20, 0, 1, -200}, {1, 0, 20, 0, 1, 500},
            {1, 0, 1.0e7f, 0, 1, -1.0e7f}, {3, 2, -4000, -2, 3, 9000},
        };
        for (const Affine& m : outside) {
            Image f = base;
            CHECK(composite_face(f.data(), 96, 64, f.stride, crop.data(), cs, cs, crop.stride,
                                 full.data(), cs, m, 1.0f, 1.0f, threads));
            CHECK(f.same_pixels(base));
            CHECK(f.guards_intact());
        }
    }

    // Thread count does not change the result (rotated, feathered mask).
    Image big(320, 200);
    big.pattern(33);
    Image styl(96, 96);
    styl.gradient();
    const std::vector<uint8_t> ellipse = make_ellipse_mask(96, 96);
    const Affine rot{1.7f, -0.5f, 90.3f, 0.5f, 1.7f, 10.7f};
    Image one = big;
    Image four = big;
    CHECK(composite_face(one.data(), 320, 200, one.stride, styl.data(), 96, 96, styl.stride, ellipse.data(), 96, rot, 0.9f, 0.8f, 1));
    CHECK(composite_face(four.data(), 320, 200, four.stride, styl.data(), 96, 96, styl.stride, ellipse.data(), 96, rot, 0.9f, 0.8f, 4));
    CHECK(one.same_pixels(four));
    CHECK(!one.same_pixels(big));
    // The centre of the face is (almost) pure crop, scaled by strength * fade = 0.72.
    {
        const Vec2 centre = rot.apply(Vec2{48.0f, 48.0f});
        const int x = static_cast<int>(std::lround(centre.x));
        const int y = static_cast<int>(std::lround(centre.y));
        for (int ch = 0; ch < 3; ++ch) {
            const double expect = 0.72 * styl.px(48, 48)[ch] + 0.28 * big.px(x, y)[ch];
            CHECK(std::fabs(one.px(x, y)[ch] - expect) <= 4.0);
        }
    }

    // Invalid arguments: false, frame untouched.
    Image f = base;
    CHECK(!composite_face(f.data(), 96, 64, f.stride, crop.data(), cs, cs, crop.stride, full.data(), cs,
                          Affine{kNaN, 0, 0, 0, 1, 0}));
    CHECK(!composite_face(f.data(), 96, 64, f.stride, crop.data(), cs, cs, crop.stride, full.data(), cs,
                          Affine{0, 0, 10, 0, 0, 10})); // singular
    CHECK(!composite_face(f.data(), 96, 64, f.stride, crop.data(), cs, cs, crop.stride, full.data(), cs,
                          Affine{}, kNaN, 1.0f));
    CHECK(!composite_face(f.data(), 96, 64, f.stride, crop.data(), cs, cs, crop.stride, full.data(), cs,
                          Affine{}, 1.0f, kInf));
    CHECK(!composite_face(nullptr, 96, 64, f.stride, crop.data(), cs, cs, crop.stride, full.data(), cs, Affine{}));
    CHECK(!composite_face(f.data(), 96, 64, f.stride, nullptr, cs, cs, crop.stride, full.data(), cs, Affine{}));
    CHECK(!composite_face(f.data(), 96, 64, f.stride, crop.data(), cs, cs, crop.stride, full.data(), cs - 1, Affine{}));
    CHECK(!composite_face(f.data(), 96, 64, f.stride, crop.data(), 0, cs, crop.stride, full.data(), cs, Affine{}));
    CHECK(f.same_pixels(base));
    // Tiny scale (a huge frame area maps into the crop many times over) is safe.
    CHECK(composite_face(f.data(), 96, 64, f.stride, crop.data(), cs, cs, crop.stride, full.data(), cs,
                         Affine{1e-4f, 0, 40, 0, 1e-4f, 30}));
    CHECK(f.guards_intact());
    // 1x1 crop.
    Image dot(1, 1);
    dot.fill(10, 20, 30);
    const uint8_t dot_mask = 255;
    f = base;
    CHECK(composite_face(f.data(), 96, 64, f.stride, dot.data(), 1, 1, dot.stride, &dot_mask, 1,
                         Affine{1, 0, 40, 0, 1, 30}));
    CHECK(pixel_is(f, 40, 30, 10, 20, 30));
    CHECK(std::memcmp(f.px(42, 30), base.px(42, 30), 3) == 0);
}

void test_blend_frames() {
    Image a(50, 40, 2);
    Image b(50, 40, 7);
    a.pattern(1);
    b.pattern(2);
    for (const int threads : {1, 4}) {
        Image out(50, 40, 1);
        CHECK(blend_frames(out.data(), out.stride, a.data(), a.stride, b.data(), b.stride, 50, 40, 0.0f, 3, threads));
        CHECK(out.same_pixels(a));
        CHECK(blend_frames(out.data(), out.stride, a.data(), a.stride, b.data(), b.stride, 50, 40, 1.0f, 3, threads));
        CHECK(out.same_pixels(b));
        CHECK(blend_frames(out.data(), out.stride, a.data(), a.stride, b.data(), b.stride, 50, 40, 5.0f, 3, threads));
        CHECK(out.same_pixels(b)); // clamped
        CHECK(blend_frames(out.data(), out.stride, a.data(), a.stride, b.data(), b.stride, 50, 40, 0.25f, 3, threads));
        for (int y = 0; y < 40; ++y) {
            for (int x = 0; x < 50; ++x) {
                for (int c = 0; c < 3; ++c) {
                    const double expect = 0.75 * a.px(x, y)[c] + 0.25 * b.px(x, y)[c];
                    CHECK(std::fabs(out.px(x, y)[c] - expect) <= 1.0);
                }
            }
        }
        CHECK(out.guards_intact());

        // In place over either input.
        Image in_a = a;
        CHECK(blend_frames(in_a.data(), in_a.stride, in_a.data(), in_a.stride, b.data(), b.stride, 50, 40, 0.25f, 3, threads));
        CHECK(in_a.same_pixels(out));
        Image in_b = b;
        CHECK(blend_frames(in_b.data(), in_b.stride, a.data(), a.stride, in_b.data(), in_b.stride, 50, 40, 0.25f, 3, threads));
        CHECK(in_b.same_pixels(out));
        Image same = a;
        CHECK(blend_frames(same.data(), same.stride, same.data(), same.stride, b.data(), b.stride, 50, 40, 0.0f, 3, threads));
        CHECK(same.same_pixels(a));
    }
    Image out(50, 40);
    CHECK(!blend_frames(out.data(), out.stride, a.data(), a.stride, b.data(), b.stride, 50, 40, kNaN));
    CHECK(!blend_frames(out.data(), out.stride, nullptr, a.stride, b.data(), b.stride, 50, 40, 0.5f));
    CHECK(!blend_frames(out.data(), out.stride, a.data(), a.stride, b.data(), b.stride, 50, 40, 0.5f, 0));
    CHECK(!blend_frames(out.data(), out.stride, a.data(), 10, b.data(), b.stride, 50, 40, 0.5f));
}

void test_ellipse_mask() {
    const int n = 288;
    const std::vector<uint8_t> m = make_ellipse_mask(n, n);
    CHECK(m.size() == static_cast<size_t>(n) * n);
    auto at = [&](int x, int y) { return static_cast<int>(m[static_cast<size_t>(y) * n + x]); };
    CHECK(at(n / 2, n / 2) == 255);
    // Exactly the Python reference: its soft edge is clipped by the crop border.
    CHECK(at(n / 2, 0) == 63 && at(n / 2, n - 1) == 63);
    CHECK(at(0, n / 2) == 8 && at(n - 1, n / 2) == 8);
    CHECK(at(0, 0) == 0 && at(n - 1, n - 1) == 0);
    // seamless: zero on the whole border, unchanged in the middle.
    const std::vector<uint8_t> seamless = make_ellipse_mask(n, n, 0.42f, 0.46f, 0.5f, 0.5f, 0.10f, true);
    for (int i = 0; i < n; ++i) {
        CHECK(seamless[static_cast<size_t>(i)] == 0 && seamless[static_cast<size_t>(n - 1) * n + i] == 0);
        CHECK(seamless[static_cast<size_t>(i) * n] == 0 && seamless[static_cast<size_t>(i) * n + n - 1] == 0);
    }
    for (int y = 0; y < n; ++y) {
        for (int x = 0; x < n; ++x) {
            const int s = seamless[static_cast<size_t>(y) * n + x];
            CHECK(s <= at(x, y));
            if (x >= 30 && x < n - 30 && y >= 30 && y < n - 30) {
                CHECK(s == at(x, y));
            }
        }
    }
    // Symmetric, and monotonically falling from the centre outwards.
    for (int y = 0; y < n; ++y) {
        for (int x = 0; x < n / 2; ++x) {
            CHECK(at(x, y) == at(n - 1 - x, y));
            CHECK(at(y, x) == at(y, n - 1 - x));
        }
    }
    for (int x = n / 2; x + 1 < n; ++x) {
        CHECK(at(x + 1, n / 2) <= at(x, n / 2));
    }
    // Values of the Python reference ellipse_mask(288) (rx .42, ry .46, feather .10):
    // alpha = 0.5 where the normalised radius is 1.
    const int edge_x = static_cast<int>(0.5 * n + 0.42 * n); // x + 0.5 just past the contour
    CHECK(std::abs(at(edge_x, n / 2) - 128) <= 6);
    const int edge_y = static_cast<int>(0.5 * n + 0.46 * n);
    CHECK(std::abs(at(n / 2, edge_y) - 128) <= 6);
    // Fully opaque inside r = 1 - f, f = 0.10 / 0.42.
    CHECK(at(n / 2 + static_cast<int>(0.42 * n * 0.75), n / 2) == 255);
    CHECK(at(n / 2 + static_cast<int>(0.42 * n * 0.80), n / 2) < 255);

    // Rectangular and custom parameters, invalid sizes, hostile parameters.
    const std::vector<uint8_t> wide = make_ellipse_mask(64, 32, 0.3f, 0.3f, 0.25f, 0.5f, 0.05f);
    CHECK(wide.size() == 64U * 32U);
    CHECK(wide[16 * 64 + 16] == 255 && wide[16 * 64 + 60] == 0);
    CHECK(make_ellipse_mask(0, 10).empty());
    CHECK(make_ellipse_mask(10, -1).empty());
    const std::vector<uint8_t> hostile = make_ellipse_mask(16, 16, kNaN, 0.0f, kInf, -kInf, kNaN);
    CHECK(hostile.size() == 256U);
    const std::vector<uint8_t> hard = make_ellipse_mask(16, 16, 0.4f, 0.4f, 0.5f, 0.5f, 0.0f);
    CHECK(hard[8 * 16 + 8] == 255 && hard[0] == 0);
}

} // namespace

int main() {
    test_style_registry();
    test_model_input_size();
    test_affine_basics();
    test_similarity_estimation();
    test_crop_templates();
    test_one_euro();
    test_tracker_still_head();
    test_tracker_step_response();
    test_tracker_dropout();
    test_tracker_detect_every_n();
    test_tracker_primary_face();
    test_tracker_robustness();
    test_parallel_for();
    test_resize();
    test_mirror();
    test_warp();
    test_composite();
    test_blend_frames();
    test_ellipse_mask();
    std::cout << "features_test: OK\n";
    return 0;
}
