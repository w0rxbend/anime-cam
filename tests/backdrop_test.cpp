#include "features/backdrop.hpp"
#include "test_macros.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace acam;

namespace {

constexpr uint8_t kGuard = 0xAB;

std::vector<uint8_t> solid(int w, int h, Rgb8 c) {
    std::vector<uint8_t> img(static_cast<size_t>(w) * static_cast<size_t>(h) * 3);
    for (size_t i = 0; i < img.size(); i += 3) {
        img[i] = c.c0;
        img[i + 1] = c.c1;
        img[i + 2] = c.c2;
    }
    return img;
}

const uint8_t* px(const std::vector<uint8_t>& img, int w, int x, int y) {
    return &img[(static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 3];
}

bool is_color(const uint8_t* p, Rgb8 c, int tol = 0) {
    return std::abs(p[0] - c.c0) <= tol && std::abs(p[1] - c.c1) <= tol && std::abs(p[2] - c.c2) <= tol;
}

bool all_color(const std::vector<uint8_t>& img, Rgb8 c, int tol = 0) {
    for (size_t i = 0; i < img.size(); i += 3) {
        if (!is_color(&img[i], c, tol)) {
            return false;
        }
    }
    return true;
}

// The blend the compositor promises: round((p * a + b * (255 - a)) / 255).
uint8_t blend_ref(int p, int b, int a) {
    return static_cast<uint8_t>((p * a + b * (255 - a) + 127) / 255);
}

BackdropSpec animated(BackdropPreset preset) {
    BackdropSpec spec;
    spec.kind = BackdropKind::Animated;
    spec.preset = preset;
    return spec;
}

BackdropSpec color_spec(Rgb8 c) {
    BackdropSpec spec;
    spec.kind = BackdropKind::Color;
    spec.color = c;
    return spec;
}

std::vector<uint8_t> render(BackdropPainter& painter, int w, int h, double t, int threads = 1) {
    std::vector<uint8_t> out(static_cast<size_t>(w) * static_cast<size_t>(h) * 3, kGuard);
    CHECK(painter.render(out.data(), w, h, w * 3, t, threads));
    return out;
}

std::vector<uint8_t> render(const BackdropSpec& spec, uint32_t seed, int w, int h, double t, int threads = 1) {
    BackdropPainter painter(spec, seed);
    return render(painter, w, h, t, threads);
}

void test_registry() {
    const auto reg = backdrop_registry();
    CHECK(reg.size() >= 8);
    std::set<std::string> names;
    int animated_count = 0;
    for (const BackdropInfo& info : reg) {
        CHECK(!info.name.empty());
        CHECK(!info.label.empty());
        CHECK(!info.description.empty());
        for (char c : info.name) {
            CHECK(c >= 'a' && c <= 'z');
        }
        CHECK(names.insert(std::string(info.name)).second);
        CHECK(find_backdrop(info.name) == &info);
        CHECK(info.animated == (info.kind == BackdropKind::Animated));
        animated_count += info.animated ? 1 : 0;
    }
    for (const char* required : {"none", "blur", "aurora", "sunset", "sakura", "starfield", "speedlines", "bokeh",
                                 "sky", "neon", "rain", "trails", "echo", "ripples", "ink", "fireflies", "aura"}) {
        CHECK(find_backdrop(required) != nullptr);
    }
    int interactive_count = 0;
    for (const BackdropInfo& info : reg) {
        if (info.interactive) {
            CHECK(info.animated);
            ++interactive_count;
        }
    }
    CHECK(animated_count >= 15);
    CHECK(interactive_count >= 6);
    CHECK(find_backdrop("Aurora") == nullptr); // exact, lower-case lookup
    CHECK(find_backdrop("") == nullptr);
    const std::string all = backdrop_names();
    CHECK(all.find("aurora") != std::string::npos);
    CHECK(all.find("blur") != std::string::npos);
}

void test_parse_color() {
    Rgb8 c;
    CHECK(parse_hex_color("#ff8000", c));
    CHECK(c.c0 == 255 && c.c1 == 128 && c.c2 == 0);
    CHECK(parse_hex_color("#0A1b2C", c));
    CHECK(c.c0 == 0x0a && c.c1 == 0x1b && c.c2 == 0x2c);
    CHECK(parse_hex_color("#f80", c));
    CHECK(c.c0 == 255 && c.c1 == 136 && c.c2 == 0);
    CHECK(parse_hex_color("#000000", c));
    CHECK(c.c0 == 0 && c.c1 == 0 && c.c2 == 0);
    const Rgb8 before{1, 2, 3};
    c = before;
    for (const char* bad : {"", "#", "ff8000", "#ff800", "#ff80000", "#ggg", "#12345g", "# ff800", "#ff", "#ffff"}) {
        CHECK(!parse_hex_color(bad, c));
        CHECK(c.c0 == 1 && c.c1 == 2 && c.c2 == 3);
    }
}

void test_parse_backdrop() {
    std::string err;
    BackdropSpec spec;
    for (const char* none : {"", "none", "off", "  NONE  "}) {
        spec.kind = BackdropKind::Blur;
        CHECK(parse_backdrop(none, spec, err));
        CHECK(spec.kind == BackdropKind::None);
    }
    CHECK(parse_backdrop("blur", spec, err));
    CHECK(spec.kind == BackdropKind::Blur && spec.blur == 1.0f);
    CHECK(parse_backdrop("blur:2.5", spec, err));
    CHECK(spec.kind == BackdropKind::Blur && spec.blur == 2.5f);
    CHECK(parse_backdrop(" Sakura\n", spec, err));
    CHECK(spec.kind == BackdropKind::Animated && spec.preset == BackdropPreset::Sakura);
    CHECK(parse_backdrop("SPEEDLINES", spec, err));
    CHECK(spec.kind == BackdropKind::Animated && spec.preset == BackdropPreset::Speedlines);
    CHECK(parse_backdrop("#102030", spec, err));
    CHECK(spec.kind == BackdropKind::Color);
    CHECK(spec.color.c0 == 0x10 && spec.color.c1 == 0x20 && spec.color.c2 == 0x30);
    CHECK(parse_backdrop("#FFF", spec, err));
    CHECK(spec.kind == BackdropKind::Color && spec.color.c0 == 255 && spec.color.c2 == 255);
    CHECK(parse_backdrop("green", spec, err));
    CHECK(spec.kind == BackdropKind::Color && spec.color.c0 == 0 && spec.color.c1 == 177 && spec.color.c2 == 64);
    CHECK(parse_backdrop("Pictures/My Room.JPG", spec, err));
    CHECK(spec.kind == BackdropKind::Image && spec.path == "Pictures/My Room.JPG");
    CHECK(parse_backdrop("room.jpg", spec, err));
    CHECK(spec.kind == BackdropKind::Image && spec.path == "room.jpg");
    CHECK(parse_backdrop("/abs/dir/aurora", spec, err)); // a path wins over nothing: not a preset name
    CHECK(spec.kind == BackdropKind::Image && spec.path == "/abs/dir/aurora");

    // Failures name the problem and leave the output alone.
    CHECK(parse_backdrop("bokeh", spec, err));
    for (const char* bad : {"bogus", "#12345", "#zzzzzz", "blur:", "blur:0", "blur:99", "blur:abc", "blur:1x",
                            "blur:nan", "blur:inf"}) {
        err.clear();
        CHECK(!parse_backdrop(bad, spec, err));
        CHECK(!err.empty());
        CHECK(spec.kind == BackdropKind::Animated && spec.preset == BackdropPreset::Bokeh);
    }
    err.clear();
    CHECK(!parse_backdrop("bogus", spec, err));
    CHECK(err.find("bogus") != std::string::npos && err.find("aurora") != std::string::npos);

    // Canonical text round-trips.
    for (const BackdropInfo& info : backdrop_registry()) {
        BackdropSpec a;
        CHECK(parse_backdrop(info.name, a, err));
        CHECK(a.kind == info.kind);
        CHECK(backdrop_to_string(a) == info.name);
    }
    // POST /api/control and the camera page URL take a colour as bare hex digits
    // (backdrop=ff8800) and check that before the names: no name may read as one.
    {
        std::vector<std::string_view> names = {"none", "off", "image", "green", "blue", "black", "white",
                                               "gray", "grey"};
        for (const BackdropInfo& info : backdrop_registry()) {
            names.push_back(info.name);
        }
        for (const std::string_view name : names) {
            Rgb8 ignored{};
            CHECK(!parse_hex_color("#" + std::string(name), ignored));
        }
    }
    for (const char* text : {"#102030", "blur:2.5", "blur:0.25", "some/dir/room.jpg"}) {
        BackdropSpec a;
        CHECK(parse_backdrop(text, a, err));
        CHECK(backdrop_to_string(a) == text);
    }
}

void test_determinism() {
    constexpr int w = 192;
    constexpr int h = 108;
    for (const BackdropInfo& info : backdrop_registry()) {
        if (!info.animated) {
            continue;
        }
        const BackdropSpec spec = animated(info.preset);
        const std::vector<uint8_t> a = render(spec, 7, w, h, 12.34);
        // Same arguments, another painter, another thread count: the same bytes.
        CHECK(render(spec, 7, w, h, 12.34) == a);
        CHECK(render(spec, 7, w, h, 12.34, 4) == a);
        CHECK(render(spec, 7, w, h, 12.34, 16) == a);
        // No state carried from frame to frame.
        BackdropPainter painter(spec, 7);
        const std::vector<uint8_t> other_time = render(painter, w, h, 55.5);
        CHECK(render(painter, w, h, 12.34) == a);
        const std::vector<uint8_t> other_size = render(painter, 64, 36, 12.34);
        CHECK(other_size.size() == static_cast<size_t>(64) * 36 * 3);
        CHECK(render(painter, w, h, 12.34) == a);
        // It moves, and the seed changes the layout.
        CHECK(other_time != a);
        CHECK(render(spec, 7, w, h, 13.34) != a);
        CHECK(render(spec, 8, w, h, 12.34) != a);
        painter.set_seed(8);
        CHECK(painter.seed() == 8);
        CHECK(render(painter, w, h, 12.34) == render(spec, 8, w, h, 12.34));
        painter.set_seed(7);
        CHECK(render(painter, w, h, 12.34) == a);
        // A picture, not a flat fill.
        const auto [lo, hi] = std::minmax_element(a.begin(), a.end());
        CHECK(*hi - *lo > 60);
        // set_spec switches the preset in place.
        BackdropPainter switched(color_spec({1, 2, 3}), 7);
        switched.set_spec(spec);
        CHECK(switched.spec().kind == BackdropKind::Animated);
        CHECK(render(switched, w, h, 12.34) == a);
    }
    // Presets differ from one another.
    CHECK(render(animated(BackdropPreset::Aurora), 0, w, h, 1.0) !=
          render(animated(BackdropPreset::Starfield), 0, w, h, 1.0));
}

void test_time_wraparound() {
    constexpr int w = 160;
    constexpr int h = 90;
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    constexpr double inf = std::numeric_limits<double>::infinity();
    for (const BackdropInfo& info : backdrop_registry()) {
        if (!info.animated) {
            continue;
        }
        const BackdropSpec spec = animated(info.preset);
        const std::vector<uint8_t> at = render(spec, 3, w, h, 3.25);
        // The loop is seamless: one period later is the very same frame.
        CHECK(render(spec, 3, w, h, 3.25 + kBackdropLoopSeconds) == at);
        CHECK(render(spec, 3, w, h, 3.25 + 1000.0 * kBackdropLoopSeconds) == at);
        CHECK(render(spec, 3, w, h, 3.25 - kBackdropLoopSeconds) == at);
        CHECK(render(spec, 3, w, h, 3.25 - 7.0 * kBackdropLoopSeconds) == at);
        // Days of uptime keep full precision: 1e12 s is 40 s into the loop.
        CHECK(render(spec, 3, w, h, 1e12) == render(spec, 3, w, h, 40.0));
        // The end of the loop runs into its start without a jump.
        const std::vector<uint8_t> start = render(spec, 3, w, h, 0.0);
        CHECK(render(spec, 3, w, h, kBackdropLoopSeconds) == start);
        CHECK(render(spec, 3, w, h, -0.0) == start);
        const std::vector<uint8_t> before = render(spec, 3, w, h, kBackdropLoopSeconds - 1e-4);
        const std::vector<uint8_t> after = render(spec, 3, w, h, 1e-4);
        size_t moved = 0;
        for (size_t i = 0; i < start.size(); ++i) {
            moved += std::abs(before[i] - after[i]) > 24 ? 1 : 0;
        }
        CHECK(moved * 200 < start.size()); // under 0.5 % of the bytes change visibly
        // Garbage timestamps are treated as zero.
        CHECK(render(spec, 3, w, h, nan) == start);
        CHECK(render(spec, 3, w, h, inf) == start);
        CHECK(render(spec, 3, w, h, -inf) == start);
        // Extremes still render.
        (void)render(spec, 3, w, h, std::numeric_limits<double>::max());
        (void)render(spec, 3, w, h, -std::numeric_limits<double>::max());
        (void)render(spec, 3, w, h, std::numeric_limits<double>::denorm_min());
    }
}

void test_bounds() {
    constexpr int w = 53;
    constexpr int h = 31;
    constexpr int stride = w * 3 + 7;
    std::string err;
    std::vector<uint8_t> camera(static_cast<size_t>(stride) * h, 90);
    std::vector<uint8_t> mask(static_cast<size_t>(8) * 5, 128);
    const MaskView mv{mask.data(), 8, 5, 8};
    const std::vector<uint8_t> image = solid(9, 9, {10, 200, 30});
    std::vector<std::string> names = {"blur", "#204060", "room.jpg"};
    for (const BackdropInfo& info : backdrop_registry()) {
        if (info.animated) {
            names.emplace_back(info.name);
        }
    }
    for (const std::string& name : names) {
        BackdropSpec spec;
        CHECK(parse_backdrop(name, spec, err));
        BackdropPainter painter(spec, 1);
        CHECK(painter.active());
        if (spec.kind == BackdropKind::Image) {
            CHECK(painter.set_image(image.data(), 9, 9, 27));
        }
        // Guard rows before and after, and padding at the end of every row.
        std::vector<uint8_t> buf(static_cast<size_t>(stride) * (h + 2), kGuard);
        uint8_t* dst = buf.data() + stride;
        CHECK(painter.render(dst, w, h, stride, 2.0, 3, camera.data(), stride, &mv));
        const auto guards_intact = [&] {
            for (int i = 0; i < stride; ++i) {
                if (buf[static_cast<size_t>(i)] != kGuard ||
                    buf[static_cast<size_t>(stride) * (h + 1) + static_cast<size_t>(i)] != kGuard) {
                    return false;
                }
            }
            for (int y = 0; y < h; ++y) {
                for (int i = w * 3; i < stride; ++i) {
                    if (dst[static_cast<size_t>(y) * stride + static_cast<size_t>(i)] != kGuard) {
                        return false;
                    }
                }
            }
            return true;
        };
        CHECK(guards_intact());
        // Every pixel was written (three guard bytes in a row would be a miracle).
        int untouched = 0;
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const uint8_t* p = dst + static_cast<size_t>(y) * stride + static_cast<size_t>(x) * 3;
                untouched += (p[0] == kGuard && p[1] == kGuard && p[2] == kGuard) ? 1 : 0;
            }
        }
        CHECK(untouched == 0);
        std::fill(buf.begin(), buf.end(), kGuard);
        CHECK(painter.composite(dst, stride, camera.data(), stride, w, h, mv, 2.0, {}, 3));
        CHECK(guards_intact());
    }
}

void test_tiny_sizes() {
    std::string err;
    const std::vector<uint8_t> image = solid(3, 2, {10, 200, 30});
    const std::pair<int, int> sizes[] = {{1, 1}, {2, 1}, {1, 2}, {1, 7}, {9, 1}, {3, 3}, {17, 5}, {5, 33}};
    std::vector<std::string> names = {"blur", "blur:4", "#204060", "room.jpg"};
    for (const BackdropInfo& info : backdrop_registry()) {
        if (info.animated) {
            names.emplace_back(info.name);
        }
    }
    for (const std::string& name : names) {
        BackdropSpec spec;
        CHECK(parse_backdrop(name, spec, err));
        BackdropPainter painter(spec, 5);
        if (spec.kind == BackdropKind::Image) {
            CHECK(painter.set_image(image.data(), 3, 2, 9));
        }
        for (const auto& [w, h] : sizes) {
            const std::vector<uint8_t> camera = solid(w, h, {40, 50, 60});
            std::vector<uint8_t> out(camera.size(), kGuard);
            CHECK(painter.render(out.data(), w, h, w * 3, 1.5, 4, camera.data(), w * 3));
            for (int mw : {1, 2, 5}) {
                const std::vector<uint8_t> mask(static_cast<size_t>(mw) * static_cast<size_t>(mw), 255);
                const MaskView mv{mask.data(), mw, mw, mw};
                CompositeOptions opt;
                opt.edge_lo = 0.2f;
                opt.light_wrap = 0.5f;
                opt.wrap_radius = 0.25f;
                CHECK(painter.composite(out.data(), w * 3, camera.data(), w * 3, w, h, mv, 1.5, opt, 4));
                CHECK(out == camera); // all person
            }
        }
    }
    // The smallest render height is clamped, not rejected.
    BackdropPainter painter(animated(BackdropPreset::Sky), 0);
    CHECK(painter.max_render_height() == 360);
    painter.set_max_render_height(1);
    CHECK(painter.max_render_height() == 16);
    (void)render(painter, 64, 48, 0.0);
    painter.set_max_render_height(100000);
    CHECK(painter.max_render_height() == 2160);
    (void)render(painter, 64, 48, 0.0);
}

void test_composite_maths() {
    constexpr int w = 40;
    constexpr int h = 24;
    const Rgb8 person_c{200, 100, 50};
    const Rgb8 back_c{16, 32, 48};
    const std::vector<uint8_t> person = solid(w, h, person_c);
    const std::vector<uint8_t> back = solid(w, h, back_c);
    BackdropPainter painter(color_spec(back_c), 0);

    for (int mw : {1, 4, 40, 64}) {
        const int mh = mw == 40 ? 24 : std::max(1, mw / 2);
        for (int alpha : {0, 255, 128, 1, 254, 64}) {
            const std::vector<uint8_t> mask(static_cast<size_t>(mw) * static_cast<size_t>(mh),
                                            static_cast<uint8_t>(alpha));
            const MaskView mv{mask.data(), mw, mh, mw};
            const Rgb8 want{blend_ref(person_c.c0, back_c.c0, alpha), blend_ref(person_c.c1, back_c.c1, alpha),
                            blend_ref(person_c.c2, back_c.c2, alpha)};
            std::vector<uint8_t> out(person.size(), kGuard);
            CHECK(composite_over_backdrop(out.data(), w * 3, person.data(), w * 3, back.data(), w * 3, w, h, mv));
            CHECK(all_color(out, want));
            std::fill(out.begin(), out.end(), kGuard);
            CHECK(painter.composite(out.data(), w * 3, person.data(), w * 3, w, h, mv, 0.0, {}, 4));
            CHECK(all_color(out, want));
            if (alpha == 0) {
                CHECK(out == back); // exactly the backdrop
            }
            if (alpha == 255) {
                CHECK(out == person); // exactly the person
            }
            if (alpha == 128) {
                CHECK(want.c0 == 108 && want.c1 == 66 && want.c2 == 49);
            }
        }
    }

    // A two-pixel mask: backdrop on the left, person on the right, a smooth
    // monotonic ramp in between.
    const uint8_t two[2] = {0, 255};
    const MaskView half{two, 2, 1, 2};
    std::vector<uint8_t> out(person.size(), kGuard);
    CHECK(painter.composite(out.data(), w * 3, person.data(), w * 3, w, h, half, 0.0));
    CHECK(is_color(px(out, w, 0, 0), back_c));
    CHECK(is_color(px(out, w, w - 1, h - 1), person_c));
    for (int x = 1; x < w; ++x) {
        CHECK(px(out, w, x, 5)[0] >= px(out, w, x - 1, 5)[0]);
        CHECK(px(out, w, x, 5)[0] - px(out, w, x - 1, 5)[0] <= 12);
    }
    CHECK(std::abs(px(out, w, w / 2, 5)[0] - 108) <= 6);

    // In place gives the same bytes as out of place, for every thread count.
    std::vector<uint8_t> gradient(person.size());
    for (size_t i = 0; i < gradient.size(); ++i) {
        gradient[i] = static_cast<uint8_t>((i * 37) & 0xff);
    }
    std::vector<uint8_t> mask(static_cast<size_t>(16) * 9);
    for (size_t i = 0; i < mask.size(); ++i) {
        mask[i] = static_cast<uint8_t>((i * 53) & 0xff);
    }
    const MaskView mv{mask.data(), 16, 9, 16};
    BackdropPainter sky(animated(BackdropPreset::Sky), 0);
    std::vector<uint8_t> separate(person.size(), kGuard);
    CHECK(sky.composite(separate.data(), w * 3, gradient.data(), w * 3, w, h, mv, 4.0));
    for (int threads : {1, 2, 8}) {
        std::vector<uint8_t> in_place = gradient;
        CHECK(sky.composite(in_place.data(), w * 3, in_place.data(), w * 3, w, h, mv, 4.0, {}, threads));
        CHECK(in_place == separate);
    }
    // The one-pass composite equals rendering the backdrop and blending it.
    const std::vector<uint8_t> backdrop = render(sky, w, h, 4.0);
    std::vector<uint8_t> two_step(person.size(), kGuard);
    CHECK(composite_over_backdrop(two_step.data(), w * 3, gradient.data(), w * 3, backdrop.data(), w * 3, w, h, mv));
    CHECK(two_step == separate);
    // ... which may also write over the backdrop buffer.
    std::vector<uint8_t> over = backdrop;
    CHECK(composite_over_backdrop(over.data(), w * 3, gradient.data(), w * 3, over.data(), w * 3, w, h, mv));
    CHECK(over == separate);

    // Kind None leaves the camera picture alone.
    BackdropPainter none;
    CHECK(!none.active());
    std::fill(out.begin(), out.end(), kGuard);
    CHECK(none.composite(out.data(), w * 3, gradient.data(), w * 3, w, h, MaskView{}, 0.0));
    CHECK(out == gradient);
}

void test_edge_options() {
    constexpr int w = 64;
    constexpr int h = 32;
    const Rgb8 person_c{250, 250, 250};
    const Rgb8 back_c{0, 0, 0};
    const std::vector<uint8_t> person = solid(w, h, person_c);
    BackdropPainter painter(color_spec(back_c), 0);
    std::vector<uint8_t> out(person.size());

    // Levels: everything at or below edge_lo is backdrop, at or above edge_hi person.
    CompositeOptions levels;
    levels.edge_lo = 0.5f;
    levels.edge_hi = 0.75f;
    for (const auto& [alpha, expect] : {std::pair<int, int>{0, 0}, {100, 0}, {127, 0}, {192, 250}, {255, 250}}) {
        const std::vector<uint8_t> mask(static_cast<size_t>(8) * 4, static_cast<uint8_t>(alpha));
        const MaskView mv{mask.data(), 8, 4, 8};
        CHECK(painter.composite(out.data(), w * 3, person.data(), w * 3, w, h, mv, 0.0, levels));
        CHECK(all_color(out, Rgb8{static_cast<uint8_t>(expect), static_cast<uint8_t>(expect),
                                  static_cast<uint8_t>(expect)}));
        std::vector<uint8_t> back = solid(w, h, back_c);
        CHECK(composite_over_backdrop(out.data(), w * 3, person.data(), w * 3, back.data(), w * 3, w, h, mv, levels));
        CHECK(px(out, w, 3, 3)[0] == expect);
    }
    {
        const std::vector<uint8_t> mask(static_cast<size_t>(8) * 4, 160); // 0.627 -> (0.627 - 0.5) / 0.25
        const MaskView mv{mask.data(), 8, 4, 8};
        CHECK(painter.composite(out.data(), w * 3, person.data(), w * 3, w, h, mv, 0.0, levels));
        CHECK(std::abs(px(out, w, 10, 10)[0] - 127) <= 3);
    }
    // Nonsense options are clamped rather than trusted.
    {
        CompositeOptions bad;
        bad.edge_lo = std::numeric_limits<float>::quiet_NaN();
        bad.edge_hi = -3.0f;
        bad.light_wrap = std::numeric_limits<float>::infinity();
        bad.wrap_radius = std::numeric_limits<float>::quiet_NaN();
        const std::vector<uint8_t> mask(static_cast<size_t>(8) * 4, 255);
        const MaskView mv{mask.data(), 8, 4, 8};
        CHECK(painter.composite(out.data(), w * 3, person.data(), w * 3, w, h, mv, 0.0, bad));
        CHECK(all_color(out, person_c));
        bad.edge_lo = 0.9f;
        bad.edge_hi = 0.1f;
        CHECK(painter.composite(out.data(), w * 3, person.data(), w * 3, w, h, mv, 0.0, bad));
        CHECK(all_color(out, person_c));
    }

    // Light wrap: person on the right half of a full-size mask.
    std::vector<uint8_t> mask(static_cast<size_t>(w) * h, 0);
    for (int y = 0; y < h; ++y) {
        for (int x = w / 2; x < w; ++x) {
            mask[static_cast<size_t>(y) * w + static_cast<size_t>(x)] = 255;
        }
    }
    const MaskView mv{mask.data(), w, h, w};
    CHECK(painter.composite(out.data(), w * 3, person.data(), w * 3, w, h, mv, 0.0));
    CHECK(px(out, w, w / 2, 16)[0] == 250);     // hard edge without wrap
    CHECK(px(out, w, w / 2 - 1, 16)[0] == 0);
    CompositeOptions wrap;
    wrap.light_wrap = 1.0f;
    wrap.wrap_radius = 0.125f; // 4 mask pixels
    CHECK(painter.composite(out.data(), w * 3, person.data(), w * 3, w, h, mv, 0.0, wrap));
    const int edge = px(out, w, w / 2, 16)[0];
    CHECK(edge > 60 && edge < 200);              // the backdrop bleeds over the rim
    CHECK(px(out, w, w / 2 + 2, 16)[0] > edge);  // less so further in
    CHECK(px(out, w, w / 2 + 6, 16)[0] == 250);  // and not at all beyond the radius
    CHECK(px(out, w, w - 1, 16)[0] == 250);
    CHECK(px(out, w, w / 2 - 1, 16)[0] == 0);    // the backdrop itself is untouched
    CHECK(px(out, w, 0, 16)[0] == 0);
    CompositeOptions weak = wrap;
    weak.light_wrap = 0.3f;
    CHECK(painter.composite(out.data(), w * 3, person.data(), w * 3, w, h, mv, 0.0, weak));
    CHECK(px(out, w, w / 2, 16)[0] > edge);
    CHECK(px(out, w, w / 2, 16)[0] < 250);
}

void test_blur() {
    constexpr int w = 320;
    constexpr int h = 180;
    BackdropSpec spec;
    spec.kind = BackdropKind::Blur;
    BackdropPainter painter(spec, 0);
    CHECK(painter.needs_camera());

    // A flat room stays flat.
    const std::vector<uint8_t> flat = solid(w, h, {77, 120, 200});
    std::vector<uint8_t> out(flat.size(), kGuard);
    CHECK(painter.render(out.data(), w, h, w * 3, 0.0, 2, flat.data(), w * 3));
    CHECK(all_color(out, {77, 120, 200}, 1));

    // A hard step turns into a wide ramp.
    std::vector<uint8_t> step = solid(w, h, {0, 0, 0});
    for (int y = 0; y < h; ++y) {
        for (int x = w / 2; x < w; ++x) {
            uint8_t* p = &step[(static_cast<size_t>(y) * w + static_cast<size_t>(x)) * 3];
            p[0] = p[1] = p[2] = 240;
        }
    }
    CHECK(painter.render(out.data(), w, h, w * 3, 0.0, 2, step.data(), w * 3));
    CHECK(px(out, w, 4, 90)[0] <= 4);
    CHECK(px(out, w, w - 5, 90)[0] >= 236);
    CHECK(std::abs(px(out, w, w / 2, 90)[0] - 120) <= 16);
    CHECK(px(out, w, w / 2 - 12, 90)[0] > 20);  // well away from the step and still mixed
    CHECK(px(out, w, w / 2 + 12, 90)[0] < 220);
    for (int x = 1; x < w; ++x) {
        CHECK(px(out, w, x, 90)[0] >= px(out, w, x - 1, 90)[0]);
    }
    // A stronger blur spreads further.
    const int normal = px(out, w, w / 2 - 20, 90)[0];
    spec.blur = 3.0f;
    painter.set_spec(spec);
    CHECK(painter.render(out.data(), w, h, w * 3, 0.0, 2, step.data(), w * 3));
    CHECK(px(out, w, w / 2 - 20, 90)[0] > normal);
    spec.blur = 1.0f;
    painter.set_spec(spec);

    // A bright person on a dark room: with the mask they are kept out of the
    // blur, without it they glow through.
    std::vector<uint8_t> scene = solid(w, h, {10, 10, 10});
    std::vector<uint8_t> mask(static_cast<size_t>(80) * 45, 0);
    for (int y = 40; y < 140; ++y) {
        for (int x = 120; x < 200; ++x) {
            uint8_t* p = &scene[(static_cast<size_t>(y) * w + static_cast<size_t>(x)) * 3];
            p[0] = p[1] = p[2] = 250;
            mask[static_cast<size_t>(y / 4) * 80 + static_cast<size_t>(x / 4)] = 255;
        }
    }
    const MaskView mv{mask.data(), 80, 45, 80};
    CHECK(painter.render(out.data(), w, h, w * 3, 0.0, 2, scene.data(), w * 3));
    CHECK(px(out, w, 160, 90)[0] > 120);
    CHECK(px(out, w, 110, 90)[0] > 40); // halo next to the person
    CHECK(painter.render(out.data(), w, h, w * 3, 0.0, 2, scene.data(), w * 3, &mv));
    // Everywhere the blur can still reach some room, it shows only the room
    // (deep inside the person there is nothing else to show, and the mask
    // hides that part anyway).
    for (int x = 0; x < w; ++x) {
        if (x < 132 || x >= 188) {
            CHECK(px(out, w, x, 90)[0] >= 8 && px(out, w, x, 90)[0] <= 14);
        }
    }
    for (int y = 0; y < h; ++y) {
        CHECK(px(out, w, 60, y)[0] >= 8 && px(out, w, 60, y)[0] <= 14);
    }

    // Composite: the person is kept sharp, the room behind is blurred.
    CHECK(painter.composite(out.data(), w * 3, scene.data(), w * 3, w, h, mv, 0.0));
    CHECK(px(out, w, 160, 90)[0] == 250);
    CHECK(px(out, w, 100, 90)[0] <= 14);

    // Blur without a camera frame cannot be rendered.
    CHECK(!painter.render(out.data(), w, h, w * 3, 0.0));
}

void test_image() {
    BackdropSpec spec;
    spec.kind = BackdropKind::Image;
    spec.color = {9, 8, 7};
    spec.path = "room.jpg";
    BackdropPainter painter(spec, 0);
    CHECK(!painter.has_image());
    CHECK(!painter.needs_camera());
    // Without pixels the fallback colour is used.
    CHECK(all_color(render(painter, 21, 13, 0.0), {9, 8, 7}));

    const std::vector<uint8_t> flat = solid(10, 4, {30, 60, 90});
    CHECK(painter.set_image(flat.data(), 10, 4, 30));
    CHECK(painter.has_image());
    CHECK(all_color(render(painter, 37, 21, 0.0), {30, 60, 90}));
    CHECK(all_color(render(painter, 3, 50, 0.0), {30, 60, 90}));
    CHECK(all_color(render(painter, 10, 4, 0.0), {30, 60, 90}));

    // Rows with padding are read with their stride.
    std::vector<uint8_t> padded(static_cast<size_t>(35) * 4, 255);
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 10; ++x) {
            uint8_t* p = &padded[static_cast<size_t>(y) * 35 + static_cast<size_t>(x) * 3];
            p[0] = 30;
            p[1] = 60;
            p[2] = 90;
        }
    }
    CHECK(painter.set_image(padded.data(), 10, 4, 35));
    CHECK(all_color(render(painter, 37, 21, 0.0), {30, 60, 90}));

    // Cover fit: a wide picture (red up to column 29, green 30..39, blue from 40)
    // on a square frame keeps only its middle 20 of 80 columns, so red is
    // cropped away and the seam between green and blue lands in the centre.
    std::vector<uint8_t> wide(static_cast<size_t>(80) * 20 * 3);
    for (int y = 0; y < 20; ++y) {
        for (int x = 0; x < 80; ++x) {
            uint8_t* p = &wide[(static_cast<size_t>(y) * 80 + static_cast<size_t>(x)) * 3];
            p[0] = x < 30 ? 255 : 0;
            p[1] = (x >= 30 && x < 40) ? 255 : 0;
            p[2] = x >= 40 ? 255 : 0;
        }
    }
    CHECK(painter.set_image(wide.data(), 80, 20, 240));
    std::vector<uint8_t> out = render(painter, 20, 20, 0.0);
    CHECK(is_color(px(out, 20, 2, 10), {0, 255, 0}));   // columns 30..39 of the source
    CHECK(is_color(px(out, 20, 17, 10), {0, 0, 255}));  // columns 40..49
    CHECK(is_color(px(out, 20, 2, 0), {0, 255, 0}));
    CHECK(is_color(px(out, 20, 17, 19), {0, 0, 255}));
    // A tall frame crops the other way: full height, a thin slice of the width.
    out = render(painter, 10, 40, 0.0);
    CHECK(px(out, 10, 1, 20)[1] > 200 && px(out, 10, 8, 20)[2] > 200);

    // Shrinking averages instead of aliasing: a one-pixel checkerboard goes grey.
    std::vector<uint8_t> checker(static_cast<size_t>(400) * 400 * 3);
    for (int y = 0; y < 400; ++y) {
        for (int x = 0; x < 400; ++x) {
            const uint8_t v = ((x + y) & 1) != 0 ? 255 : 0;
            uint8_t* p = &checker[(static_cast<size_t>(y) * 400 + static_cast<size_t>(x)) * 3];
            p[0] = p[1] = p[2] = v;
        }
    }
    CHECK(painter.set_image(checker.data(), 400, 400, 1200));
    out = render(painter, 23, 23, 0.0, 4);
    const auto [lo, hi] = std::minmax_element(out.begin(), out.end());
    CHECK(*lo >= 110 && *hi <= 145);
    // Thread count does not change the result, and the cached fit is reused.
    CHECK(render(painter, 23, 23, 0.0, 1) == out);
    CHECK(render(painter, 23, 23, 5.0, 1) == out);

    // Enlarging interpolates between the source pixels.
    const uint8_t two[6] = {0, 0, 0, 200, 200, 200};
    CHECK(painter.set_image(two, 2, 1, 6));
    out = render(painter, 40, 20, 0.0);
    CHECK(px(out, 40, 0, 10)[0] == 0 && px(out, 40, 39, 10)[0] == 200);
    for (int x = 1; x < 40; ++x) {
        CHECK(px(out, 40, x, 10)[0] >= px(out, 40, x - 1, 10)[0]);
    }
    CHECK(std::abs(px(out, 40, 20, 10)[0] - 100) <= 12);

    painter.clear_image();
    CHECK(!painter.has_image());
    CHECK(all_color(render(painter, 21, 13, 0.0), {9, 8, 7}));

    // Bad pixels are refused and leave the painter as it was.
    CHECK(!painter.set_image(nullptr, 4, 4, 12));
    CHECK(!painter.set_image(flat.data(), 0, 4, 30));
    CHECK(!painter.set_image(flat.data(), 10, -1, 30));
    CHECK(!painter.set_image(flat.data(), 10, 4, 29));
    CHECK(!painter.has_image());
}

void test_invalid_arguments() {
    constexpr int w = 16;
    constexpr int h = 8;
    const std::vector<uint8_t> person = solid(w, h, {1, 2, 3});
    std::vector<uint8_t> out(person.size(), kGuard);
    const std::vector<uint8_t> untouched = out;
    const std::vector<uint8_t> mask(4, 128);
    const MaskView mv{mask.data(), 2, 2, 2};
    BackdropPainter painter(animated(BackdropPreset::Bokeh), 0);

    CHECK(!painter.render(nullptr, w, h, w * 3, 0.0));
    CHECK(!painter.render(out.data(), 0, h, w * 3, 0.0));
    CHECK(!painter.render(out.data(), w, -4, w * 3, 0.0));
    CHECK(!painter.render(out.data(), w, h, w * 3 - 1, 0.0));
    CHECK(!painter.render(out.data(), 1 << 20, h, (1 << 20) * 3, 0.0));
    CHECK(!painter.composite(nullptr, w * 3, person.data(), w * 3, w, h, mv, 0.0));
    CHECK(!painter.composite(out.data(), w * 3, nullptr, w * 3, w, h, mv, 0.0));
    CHECK(!painter.composite(out.data(), w * 3 - 1, person.data(), w * 3, w, h, mv, 0.0));
    CHECK(!painter.composite(out.data(), w * 3, person.data(), w * 3, w, h, MaskView{}, 0.0));
    CHECK(!painter.composite(out.data(), w * 3, person.data(), w * 3, w, h, MaskView{mask.data(), 2, 2, 1}, 0.0));
    CHECK(!painter.composite(out.data(), w * 3, person.data(), w * 3, w, h, MaskView{mask.data(), 0, 2, 2}, 0.0));
    // Partial overlap of source and destination is refused.
    std::vector<uint8_t> shared(person.size() + 64, 0);
    CHECK(!painter.composite(shared.data() + 3, w * 3, shared.data(), w * 3, w, h, mv, 0.0));
    CHECK(painter.composite(shared.data(), w * 3, shared.data(), w * 3, w, h, mv, 0.0));

    CHECK(!composite_over_backdrop(nullptr, w * 3, person.data(), w * 3, person.data(), w * 3, w, h, mv));
    CHECK(!composite_over_backdrop(out.data(), w * 3, nullptr, w * 3, person.data(), w * 3, w, h, mv));
    CHECK(!composite_over_backdrop(out.data(), w * 3, person.data(), w * 3, nullptr, w * 3, w, h, mv));
    CHECK(!composite_over_backdrop(out.data(), w * 3, person.data(), w * 3, person.data(), w * 3, w, 0, mv));
    CHECK(!composite_over_backdrop(out.data(), w * 3, person.data(), w * 3, person.data(), w * 3, w, h, MaskView{}));
    CHECK(out == untouched);

    // Kind None has nothing to render.
    BackdropPainter none;
    CHECK(!none.render(out.data(), w, h, w * 3, 0.0));
    CHECK(out == untouched);

    // An unusable mask handed to render() is ignored rather than read.
    BackdropSpec blur;
    blur.kind = BackdropKind::Blur;
    BackdropPainter blurred(blur, 0);
    const MaskView broken{nullptr, 4, 4, 4};
    CHECK(blurred.render(out.data(), w, h, w * 3, 0.0, 1, person.data(), w * 3, &broken));
    CHECK(all_color(out, {1, 2, 3}, 1));

    // Painters can be moved.
    BackdropPainter a(color_spec({5, 6, 7}), 3);
    BackdropPainter b(std::move(a));
    CHECK(b.spec().kind == BackdropKind::Color && b.seed() == 3);
    BackdropPainter c;
    c = std::move(b);
    CHECK(all_color(render(c, w, h, 0.0), {5, 6, 7}));
}

void test_interactive_motion() {
    constexpr int w = 160;
    constexpr int h = 90;
    constexpr int mw = 80;
    constexpr int mh = 45;
    const std::vector<uint8_t> person = solid(w, h, {210, 175, 145});

    // Builds a circular silhouette mask centred at (cx, cy) in mask pixels.
    const auto circle_mask = [&](int cx, int cy, int r) {
        std::vector<uint8_t> m(static_cast<size_t>(mw) * static_cast<size_t>(mh), 0);
        for (int y = 0; y < mh; ++y) {
            for (int x = 0; x < mw; ++x) {
                const int dx = x - cx;
                const int dy = y - cy;
                if (dx * dx + dy * dy <= r * r) {
                    m[static_cast<size_t>(y) * mw + static_cast<size_t>(x)] = 255;
                }
            }
        }
        return m;
    };

    const auto mean_diff_box = [&](const std::vector<uint8_t>& a, const std::vector<uint8_t>& b,
                                   int x0, int y0, int x1, int y1) {
        double sum = 0.0;
        size_t count = 0;
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                const uint8_t* pa = px(a, w, x, y);
                const uint8_t* pb = px(b, w, x, y);
                sum += std::abs(static_cast<int>(pa[0]) - static_cast<int>(pb[0])) +
                       std::abs(static_cast<int>(pa[1]) - static_cast<int>(pb[1])) +
                       std::abs(static_cast<int>(pa[2]) - static_cast<int>(pb[2]));
                count += 3;
            }
        }
        return count > 0 ? sum / static_cast<double>(count) : 0.0;
    };

    for (const BackdropInfo& info : backdrop_registry()) {
        if (!info.interactive) {
            continue;
        }
        const BackdropSpec spec = animated(info.preset);
        BackdropPainter moving(spec, 5);
        BackdropPainter moving_mt(spec, 5);
        BackdropPainter still(spec, 5);
        std::vector<uint8_t> out_move(person.size(), kGuard);
        std::vector<uint8_t> out_move_mt(person.size(), kGuard);
        std::vector<uint8_t> out_still(person.size(), kGuard);

        // Move a silhouette steadily from left (x = 22) to right (x = 58) at 30 FPS.
        const std::vector<uint8_t> mask_end = circle_mask(58, 22, 11);
        double t = 1.0;
        for (int step = 0; step < 12; ++step) {
            const int cx = 22 + (step * 36) / 11;
            const std::vector<uint8_t> m = circle_mask(cx, 22, 11);
            const MaskView mv{m.data(), mw, mh, mw};
            const MaskView mv_still{mask_end.data(), mw, mh, mw};
            CHECK(moving.composite(out_move.data(), w * 3, person.data(), w * 3, w, h, mv, t, {}, 1));
            CHECK(moving_mt.composite(out_move_mt.data(), w * 3, person.data(), w * 3, w, h, mv, t, {}, 4));
            CHECK(out_move == out_move_mt); // thread-count independent
            CHECK(still.composite(out_still.data(), w * 3, person.data(), w * 3, w, h, mv_still, t, {}, 1));
            t += 1.0 / 30.0;
        }

        // The vacated path on the left/centre (frame x in [24..100], y in [14..76])
        // must show a clear trace compared to a stationary silhouette at the end position.
        const double trace_diff = mean_diff_box(out_move, out_still, 24, 14, 100, 76);
        CHECK(trace_diff > 4.0);

        // Hold still for several seconds: the trace decays smoothly.
        const MaskView mv_hold{mask_end.data(), mw, mh, mw};
        for (int step = 0; step < 180; ++step) {
            CHECK(moving.composite(out_move.data(), w * 3, person.data(), w * 3, w, h, mv_hold, t, {}, 1));
            CHECK(still.composite(out_still.data(), w * 3, person.data(), w * 3, w, h, mv_hold, t, {}, 1));
            t += 1.0 / 30.0;
        }
        const double decayed_diff = mean_diff_box(out_move, out_still, 24, 14, 100, 76);
        CHECK(decayed_diff < trace_diff * 0.5 + 2.0);

        // reset_interaction() clears accumulated motion state immediately.
        moving.reset_interaction();
        still.reset_interaction();
        CHECK(moving.composite(out_move.data(), w * 3, person.data(), w * 3, w, h, mv_hold, t, {}, 1));
        CHECK(still.composite(out_still.data(), w * 3, person.data(), w * 3, w, h, mv_hold, t, {}, 1));
        CHECK(out_move == out_still);

        // Backward time jump and non-finite timestamp reset cleanly without failing.
        CHECK(moving.composite(out_move.data(), w * 3, person.data(), w * 3, w, h, mv_hold, 0.5, {}, 2));
        CHECK(moving.composite(out_move.data(), w * 3, person.data(), w * 3, w, h, mv_hold,
                               std::numeric_limits<double>::quiet_NaN(), {}, 2));
    }
}

} // namespace

int main() {
    test_registry();
    test_parse_color();
    test_parse_backdrop();
    test_determinism();
    test_time_wraparound();
    test_bounds();
    test_tiny_sizes();
    test_composite_maths();
    test_edge_options();
    test_blur();
    test_image();
    test_invalid_arguments();
    test_interactive_motion();
    return 0;
}
