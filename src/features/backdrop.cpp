#include "features/backdrop.hpp"

#include "features/parallel_for.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace acam {

namespace {

constexpr int kRowGrain = 16;     // minimum rows per parallel task (cheap byte rows)
constexpr int kHeavyRowGrain = 8; // the same for the float-heavy loops
constexpr float kPi = 3.14159265358979323846f;
constexpr float kHalfPi = 1.57079632679489661923f;
constexpr float kTau = 6.28318530717958647692f;

// BackdropSpec::blur range, as documented in the header.
constexpr float kBlurMin = 0.1f;
constexpr float kBlurMax = 4.0f;
constexpr std::string_view kBlurPrefix = "blur:";

// BackdropPainter::set_max_render_height() range and default.
constexpr int kMinRenderHeight = 16;
constexpr int kMaxRenderHeight = 2160;
constexpr int kDefaultRenderHeight = 360;

bool valid_image(const void* p, int w, int h, int stride, int channels) {
    return p != nullptr && w > 0 && h > 0 && w <= kMaxImageSide && h <= kMaxImageSide &&
           stride >= w * channels;
}

bool valid_mask(const MaskView& m) {
    return valid_image(m.data, m.width, m.height, m.stride, 1);
}

// ------------------------------------------------------------- registry ----

constexpr BackdropInfo kRegistry[] = {
    {"none", "None", "Keep the real background", BackdropKind::None, BackdropPreset::Aurora, false, false},
    {"blur", "Blur", "The real room, strongly blurred", BackdropKind::Blur, BackdropPreset::Aurora,
     false, false},
    {"aurora", "Aurora", "Night sky with slowly flowing green and violet aurora curtains",
     BackdropKind::Animated, BackdropPreset::Aurora, true, false},
    {"sunset", "Sunset", "Evening sky over the sea with a low sun and drifting clouds",
     BackdropKind::Animated, BackdropPreset::Sunset, true, false},
    {"sakura", "Sakura", "Soft pink sky, cherry blossom and slowly falling petals",
     BackdropKind::Animated, BackdropPreset::Sakura, true, false},
    {"starfield", "Starfield", "Deep night sky with twinkling stars drifting in parallax",
     BackdropKind::Animated, BackdropPreset::Starfield, true, false},
    {"speedlines", "Speed lines", "Anime action burst: radial speed lines around the centre",
     BackdropKind::Animated, BackdropPreset::Speedlines, true, false},
    {"bokeh", "Bokeh", "Dark evening backdrop with large drifting discs of light",
     BackdropKind::Animated, BackdropPreset::Bokeh, true, false},
    {"sky", "Sky", "Summer sky with big drifting cumulus clouds over green hills",
     BackdropKind::Animated, BackdropPreset::Sky, true, false},
    {"neon", "Neon", "Synthwave sunset with a sliced sun, mountains and a scrolling neon grid",
     BackdropKind::Animated, BackdropPreset::Neon, true, false},
    {"rain", "Rain", "Rainy night city with warm streetlight bokeh and falling rain streaks",
     BackdropKind::Animated, BackdropPreset::Rain, true, false},
    {"trails", "Neon trails", "Motion-reactive neon ribbons that glow and shift colour behind movement",
     BackdropKind::Animated, BackdropPreset::Trails, true, true},
    {"echo", "Afterimage", "Motion-reactive anime silhouette echoes trailing behind movement",
     BackdropKind::Animated, BackdropPreset::Echo, true, true},
    {"ripples", "Water ripples", "Motion-reactive moonlit water with expanding ripples from movement",
     BackdropKind::Animated, BackdropPreset::Ripples, true, true},
    {"ink", "Sumi-e ink", "Motion-reactive dark ink and vermilion wash blooming on warm paper",
     BackdropKind::Animated, BackdropPreset::Ink, true, true},
    {"fireflies", "Fireflies", "Motion-reactive twilight forest where movement scatters and spawns fireflies",
     BackdropKind::Animated, BackdropPreset::Fireflies, true, true},
    {"aura", "Spirit aura", "Motion-reactive anime energy flames rising around your outline",
     BackdropKind::Animated, BackdropPreset::Aura, true, true},
};

bool is_interactive_preset(BackdropPreset preset) {
    for (const BackdropInfo& info : kRegistry) {
        if (info.kind == BackdropKind::Animated && info.preset == preset) {
            return info.interactive;
        }
    }
    return false;
}

struct NamedColor {
    std::string_view name;
    Rgb8 color;
};

constexpr NamedColor kNamedColors[] = {
    {"green", {0, 177, 64}}, // chroma key green
    {"blue", {0, 71, 187}},  // chroma key blue
    {"black", {0, 0, 0}},
    {"white", {255, 255, 255}},
    {"gray", {128, 128, 128}},
    {"grey", {128, 128, 128}},
};

std::string_view trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) {
        s.remove_prefix(1);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\n' || s.back() == '\r')) {
        s.remove_suffix(1);
    }
    return s;
}

std::string to_lower(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
    }
    return out;
}

int hex_digit(char c) {
    if (c >= '0' && c <= '9') {
        return c - '0';
    }
    if (c >= 'a' && c <= 'f') {
        return c - 'a' + 10;
    }
    if (c >= 'A' && c <= 'F') {
        return c - 'A' + 10;
    }
    return -1;
}

// ----------------------------------------------------------- small math ----

struct V3 {
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
};

inline V3 operator+(V3 a, V3 b) {
    return {a.r + b.r, a.g + b.g, a.b + b.b};
}
inline V3 operator-(V3 a, V3 b) {
    return {a.r - b.r, a.g - b.g, a.b - b.b};
}
inline V3 operator*(V3 a, float s) {
    return {a.r * s, a.g * s, a.b * s};
}
inline float saturate(float x) {
    return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x);
}
inline float smoothstep(float e0, float e1, float x) {
    const float t = saturate((x - e0) / (e1 - e0));
    return t * t * (3.0f - 2.0f * t);
}
inline float mixf(float a, float b, float t) {
    return a + (b - a) * t;
}
inline V3 mix(V3 a, V3 b, float t) {
    return {a.r + (b.r - a.r) * t, a.g + (b.g - a.g) * t, a.b + (b.b - a.b) * t};
}
// 1 / (1 + q^2)^2: a cheap bell with a long soft tail.
inline float bell(float q) {
    const float d = 1.0f / (1.0f + q * q);
    return d * d;
}

struct Stop {
    float t;
    V3 c;
};

// Piecewise-linear colour ramp over ascending stops.
template <size_t N>
V3 ramp(const std::array<Stop, N>& stops, float t) {
    if (t <= stops[0].t) {
        return stops[0].c;
    }
    for (size_t i = 1; i < N; ++i) {
        if (t <= stops[i].t) {
            const float f = (t - stops[i - 1].t) / (stops[i].t - stops[i - 1].t);
            return mix(stops[i - 1].c, stops[i].c, f);
        }
    }
    return stops[N - 1].c;
}

uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

// Uniform in [0, 1), a pure function of its three arguments.
float rnd(uint32_t seed, uint32_t stream, uint32_t index) {
    const uint32_t h = hash_u32(hash_u32(hash_u32(seed ^ 0x9e3779b9U) + stream * 0x85ebca6bU) + index);
    return static_cast<float>(h >> 8) * (1.0f / 16777216.0f);
}

// Position inside the animation loop. Every motion is a whole number of cycles
// per loop, which is what makes the presets wrap seamlessly.
struct Clock {
    double u = 0.0; // 0..1

    // fract(cycles * u + phase)
    float cyc(int cycles, float phase = 0.0f) const {
        const double p = static_cast<double>(cycles) * u + static_cast<double>(phase);
        return static_cast<float>(p - std::floor(p));
    }
    // sin of the same, -1..1
    float wave(int cycles, float phase = 0.0f) const { return std::sin(kTau * cyc(cycles, phase)); }
};

Clock make_clock(double t_seconds) {
    Clock c;
    if (!std::isfinite(t_seconds)) {
        return c;
    }
    double r = std::fmod(t_seconds, kBackdropLoopSeconds);
    if (r < 0.0) {
        r += kBackdropLoopSeconds;
    }
    c.u = r / kBackdropLoopSeconds;
    if (!(c.u >= 0.0 && c.u < 1.0)) {
        c.u = 0.0;
    }
    return c;
}

// Smooth value noise on a 64 x 64 lattice, periodic in x with any period up to
// 64 cells (so a drift of exactly one period per loop is seamless) and in y
// with period 64.
constexpr int kNoiseN = 64;

struct NoiseTable {
    std::array<float, kNoiseN * kNoiseN> v{};

    void build(uint32_t seed) {
        for (int i = 0; i < kNoiseN * kNoiseN; ++i) {
            v[static_cast<size_t>(i)] = rnd(seed, 0x6e6f6973U, static_cast<uint32_t>(i));
        }
    }

    float sample(float x, float y, int period_x) const {
        const float fx = std::floor(x);
        const float fy = std::floor(y);
        float tx = x - fx;
        float ty = y - fy;
        tx = tx * tx * (3.0f - 2.0f * tx);
        ty = ty * ty * (3.0f - 2.0f * ty);
        int x0 = static_cast<int>(fx) % period_x;
        if (x0 < 0) {
            x0 += period_x;
        }
        const int x1 = x0 + 1 == period_x ? 0 : x0 + 1;
        const int y0 = static_cast<int>(fy) & (kNoiseN - 1);
        const int y1 = (y0 + 1) & (kNoiseN - 1);
        const float* r0 = &v[static_cast<size_t>(y0) * kNoiseN];
        const float* r1 = &v[static_cast<size_t>(y1) * kNoiseN];
        const float a = r0[x0] + (r0[x1] - r0[x0]) * tx;
        const float b = r1[x0] + (r1[x1] - r1[x0]) * tx;
        return a + (b - a) * ty;
    }

    // Two octaves, 0..1. x is periodic with `period_x` cells.
    float fbm2(float x, float y, int period_x) const {
        return sample(x, y, period_x) * 0.64f +
               sample(x * 2.0f + 11.3f, y * 2.0f + 5.7f, period_x * 2) * 0.36f;
    }
};

// ------------------------------------------------------------ the scene ----

struct Sprite {
    enum class Type : uint8_t {
        Disc,   // soft disc, screen-blended (p0 = edge softness 0..1, p1 = rim gain)
        Star,   // round glow, additive (p0 = cross sparkle strength)
        Petal,  // rotated teardrop, alpha-blended (p0 = cos, p1 = sin, p2 = half width in px)
        Puff,   // crisp disc, alpha-blended, cut off below the row p0 (flat cloud base)
        Streak, // rotated soft line segment, additive (p0 = cos, p1 = sin, p2 = half thickness in px)
    };
    Type type = Type::Disc;
    float cx = 0.0f; // centre, pixels of the low-resolution canvas
    float cy = 0.0f;
    float ext = 1.0f; // radius (Disc / Star) or half length (Petal / Streak), pixels
    V3 col;
    float alpha = 1.0f;
    float p0 = 0.0f;
    float p1 = 0.0f;
    float p2 = 0.0f;
};

struct Wedge {
    float off = 0.0f;   // centre of the line inside its wedge, -0.5..0.5
    float hw = 0.0f;    // half width at the rim, wedge units
    float r0 = 0.0f;    // radius where the line starts (its tip)
    float len = 1.0f;   // radial distance over which it grows to full width
    float alpha = 0.0f; // 0 = no line in this wedge
};

constexpr int kWedgesA = 84; // dark lines
constexpr int kWedgesB = 52; // white streaks

// Lightweight per-frame motion simulation shared by the interactive presets.
// Updated sequentially once per composite() call on a coarse grid (~160x90)
// and read-only during parallel_for shading.
struct MotionParticle {
    float x = 0.0f;    // normalized 0..1
    float y = 0.0f;    // normalized 0..1
    float vx = 0.0f;   // normalized units / s
    float vy = 0.0f;
    float age = 0.0f;  // seconds
    float life = 1.0f; // seconds
    float size = 0.02f;
    float phase = 0.0f;
    uint8_t variant = 0;
};

struct MotionState {
    static constexpr int kMaxSimHeight = 90;
    static constexpr int kEchoSlots = 6;
    static constexpr int kEchoLayers = kEchoSlots - 1;
    static constexpr float kEchoInterval = 0.075f;
    static constexpr size_t kMaxParticles = 140;

    int w = 0;
    int h = 0;
    bool initialized = false;
    bool has_time = false;
    double last_t = 0.0;
    float activity = 0.0f; // smoothed global motion energy, 0..1
    float time_acc = 0.0f;
    uint32_t seq = 0;

    std::vector<float> cur_mask;
    std::vector<float> prev_mask;
    std::vector<float> enter;
    std::vector<float> leave;
    std::vector<float> motion;
    std::vector<float> rim;
    std::vector<float> dil_tmp;

    // Two-channel advected/diffused field (Trails, Ink, Fireflies wake, Aura).
    std::vector<float> field_a;
    std::vector<float> field_b;
    std::vector<float> field_tmp_a;
    std::vector<float> field_tmp_b;

    // 2D damped wave tank (Ripples).
    std::vector<float> wave_cur;
    std::vector<float> wave_prev;
    std::vector<float> wave_next;
    float drop_timer = 0.0f;

    // Time-spaced silhouette ring buffer (Echo) + pre-blended RGBA grid for fast shading.
    std::array<std::vector<float>, kEchoSlots> echo_ring;
    std::vector<float> echo_rgba; // 4 floats per cell: premultiplied RGB + alpha
    int echo_head = 0;
    float echo_accum = 0.0f;

    // Interactive particle pool (Fireflies, Aura sparks).
    std::vector<MotionParticle> particles;

    void reset() {
        initialized = false;
        has_time = false;
        last_t = 0.0;
        activity = 0.0f;
        time_acc = 0.0f;
        drop_timer = 0.0f;
        echo_head = 0;
        echo_accum = 0.0f;
        particles.clear();
        std::fill(cur_mask.begin(), cur_mask.end(), 0.0f);
        std::fill(prev_mask.begin(), prev_mask.end(), 0.0f);
        std::fill(enter.begin(), enter.end(), 0.0f);
        std::fill(leave.begin(), leave.end(), 0.0f);
        std::fill(motion.begin(), motion.end(), 0.0f);
        std::fill(rim.begin(), rim.end(), 0.0f);
        std::fill(field_a.begin(), field_a.end(), 0.0f);
        std::fill(field_b.begin(), field_b.end(), 0.0f);
        std::fill(wave_cur.begin(), wave_cur.end(), 0.0f);
        std::fill(wave_prev.begin(), wave_prev.end(), 0.0f);
        for (auto& slot : echo_ring) {
            std::fill(slot.begin(), slot.end(), 0.0f);
        }
        std::fill(echo_rgba.begin(), echo_rgba.end(), 0.0f);
    }

    bool ready() const { return initialized && w > 0 && h > 0; }

    // Bilinear sample of a w x h grid at normalized coordinates px, py in [0, 1].
    float sample(const std::vector<float>& g, float px, float py) const {
        if (g.empty() || w <= 0 || h <= 0) {
            return 0.0f;
        }
        const float gx = std::clamp(px * static_cast<float>(w) - 0.5f, 0.0f, static_cast<float>(w - 1));
        const float gy = std::clamp(py * static_cast<float>(h) - 0.5f, 0.0f, static_cast<float>(h - 1));
        const int x0 = std::min(static_cast<int>(gx), w - 1);
        const int y0 = std::min(static_cast<int>(gy), h - 1);
        const int x1 = std::min(x0 + 1, w - 1);
        const int y1 = std::min(y0 + 1, h - 1);
        const float tx = gx - static_cast<float>(x0);
        const float ty = gy - static_cast<float>(y0);
        const size_t r0 = static_cast<size_t>(y0) * static_cast<size_t>(w);
        const size_t r1 = static_cast<size_t>(y1) * static_cast<size_t>(w);
        const float a = g[r0 + static_cast<size_t>(x0)] +
                        (g[r0 + static_cast<size_t>(x1)] - g[r0 + static_cast<size_t>(x0)]) * tx;
        const float b = g[r1 + static_cast<size_t>(x0)] +
                        (g[r1 + static_cast<size_t>(x1)] - g[r1 + static_cast<size_t>(x0)]) * tx;
        return a + (b - a) * ty;
    }

    // Bilinear sample of pre-blended RGBA echo grid (4 floats per cell).
    void sample_echo_rgba(float px, float py, V3& out_rgb, float& out_a) const {
        if (!ready() || echo_rgba.empty()) {
            out_rgb = {};
            out_a = 0.0f;
            return;
        }
        const float gx = std::clamp(px * static_cast<float>(w) - 0.5f, 0.0f, static_cast<float>(w - 1));
        const float gy = std::clamp(py * static_cast<float>(h) - 0.5f, 0.0f, static_cast<float>(h - 1));
        const int x0 = std::min(static_cast<int>(gx), w - 1);
        const int y0 = std::min(static_cast<int>(gy), h - 1);
        const int x1 = std::min(x0 + 1, w - 1);
        const int y1 = std::min(y0 + 1, h - 1);
        const float tx = gx - static_cast<float>(x0);
        const float ty = gy - static_cast<float>(y0);
        const float* p00 = &echo_rgba[(static_cast<size_t>(y0) * static_cast<size_t>(w) + static_cast<size_t>(x0)) * 4];
        const float* p10 = &echo_rgba[(static_cast<size_t>(y0) * static_cast<size_t>(w) + static_cast<size_t>(x1)) * 4];
        const float* p01 = &echo_rgba[(static_cast<size_t>(y1) * static_cast<size_t>(w) + static_cast<size_t>(x0)) * 4];
        const float* p11 = &echo_rgba[(static_cast<size_t>(y1) * static_cast<size_t>(w) + static_cast<size_t>(x1)) * 4];
        float v[4];
        for (int c = 0; c < 4; ++c) {
            const float top = p00[c] + (p10[c] - p00[c]) * tx;
            const float bot = p01[c] + (p11[c] - p01[c]) * tx;
            v[c] = top + (bot - top) * ty;
        }
        out_rgb = {v[0], v[1], v[2]};
        out_a = v[3];
    }

    void ensure_grid(int low_w, int low_h) {
        const int nh = std::clamp(std::min(low_h, kMaxSimHeight), 1, kMaxSimHeight);
        const int nw = std::clamp(static_cast<int>(std::lround(static_cast<double>(low_w) * nh / low_h)),
                                  1, std::max(1, low_w));
        if (nw == w && nh == h && cur_mask.size() == static_cast<size_t>(nw) * static_cast<size_t>(nh)) {
            return;
        }
        w = nw;
        h = nh;
        const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
        cur_mask.assign(n, 0.0f);
        prev_mask.assign(n, 0.0f);
        enter.assign(n, 0.0f);
        leave.assign(n, 0.0f);
        motion.assign(n, 0.0f);
        rim.assign(n, 0.0f);
        dil_tmp.assign(n, 0.0f);
        field_a.assign(n, 0.0f);
        field_b.assign(n, 0.0f);
        field_tmp_a.assign(n, 0.0f);
        field_tmp_b.assign(n, 0.0f);
        wave_cur.assign(n, 0.0f);
        wave_prev.assign(n, 0.0f);
        wave_next.assign(n, 0.0f);
        for (auto& slot : echo_ring) {
            slot.assign(n, 0.0f);
        }
        echo_rgba.assign(n * 4, 0.0f);
        reset();
    }

    void downsample_mask(const MaskView& mask) {
        for (int y = 0; y < h; ++y) {
            const int my = std::clamp(
                static_cast<int>((static_cast<double>(y) + 0.5) * mask.height / static_cast<double>(h)),
                0, mask.height - 1);
            const uint8_t* mrow = mask.data + static_cast<ptrdiff_t>(my) * mask.stride;
            float* drow = cur_mask.data() + static_cast<size_t>(y) * static_cast<size_t>(w);
            for (int x = 0; x < w; ++x) {
                const int mx = std::clamp(
                    static_cast<int>((static_cast<double>(x) + 0.5) * mask.width / static_cast<double>(w)),
                    0, mask.width - 1);
                drow[x] = static_cast<float>(mrow[mx]) * (1.0f / 255.0f);
            }
        }
    }

    void compute_rim() {
        // Separable 5-tap max dilation gives a clean ~2-cell outer silhouette rim.
        const int r = std::min(2, std::max(0, std::min(w, h) - 1));
        for (int y = 0; y < h; ++y) {
            const float* src = cur_mask.data() + static_cast<size_t>(y) * static_cast<size_t>(w);
            float* dst = dil_tmp.data() + static_cast<size_t>(y) * static_cast<size_t>(w);
            for (int x = 0; x < w; ++x) {
                float m = src[x];
                for (int k = -r; k <= r; ++k) {
                    m = std::max(m, src[std::clamp(x + k, 0, w - 1)]);
                }
                dst[x] = m;
            }
        }
        for (int y = 0; y < h; ++y) {
            const size_t row = static_cast<size_t>(y) * static_cast<size_t>(w);
            for (int x = 0; x < w; ++x) {
                float m = dil_tmp[row + static_cast<size_t>(x)];
                for (int k = -r; k <= r; ++k) {
                    const int yy = std::clamp(y + k, 0, h - 1);
                    m = std::max(m, dil_tmp[static_cast<size_t>(yy) * static_cast<size_t>(w) +
                                            static_cast<size_t>(x)]);
                }
                rim[row + static_cast<size_t>(x)] = saturate((m - cur_mask[row + static_cast<size_t>(x)]) * 1.6f);
            }
        }
    }

    void advect_diffuse(std::vector<float>& a, std::vector<float>& b, float adv_x_cells, float adv_y_cells,
                        float wave_x_cells, float diff, float decay_a, float decay_b, float age_shift_b) {
        const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
        field_tmp_a.resize(n);
        field_tmp_b.resize(n);
        const float keep = 1.0f - diff;
        for (int y = 0; y < h; ++y) {
            const float wx = wave_x_cells != 0.0f
                                 ? wave_x_cells * std::sin(static_cast<float>(y) * 0.32f + time_acc * 6.5f)
                                 : 0.0f;
            for (int x = 0; x < w; ++x) {
                const float sx = std::clamp(static_cast<float>(x) + adv_x_cells + wx, 0.0f,
                                            static_cast<float>(w - 1));
                const float sy =
                    std::clamp(static_cast<float>(y) + adv_y_cells, 0.0f, static_cast<float>(h - 1));
                const int x0 = std::min(static_cast<int>(sx), w - 1);
                const int y0 = std::min(static_cast<int>(sy), h - 1);
                const int x1 = std::min(x0 + 1, w - 1);
                const int y1 = std::min(y0 + 1, h - 1);
                const float tx = sx - static_cast<float>(x0);
                const float ty = sy - static_cast<float>(y0);
                const size_t r0 = static_cast<size_t>(y0) * static_cast<size_t>(w);
                const size_t r1 = static_cast<size_t>(y1) * static_cast<size_t>(w);
                const auto bilerp = [&](const std::vector<float>& f) {
                    const float top = f[r0 + static_cast<size_t>(x0)] +
                                      (f[r0 + static_cast<size_t>(x1)] - f[r0 + static_cast<size_t>(x0)]) * tx;
                    const float bot = f[r1 + static_cast<size_t>(x0)] +
                                      (f[r1 + static_cast<size_t>(x1)] - f[r1 + static_cast<size_t>(x0)]) * tx;
                    return top + (bot - top) * ty;
                };
                const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x);
                field_tmp_a[idx] = bilerp(a);
                field_tmp_b[idx] = bilerp(b);
            }
        }
        for (int y = 0; y < h; ++y) {
            const int ym = std::max(0, y - 1);
            const int yp = std::min(h - 1, y + 1);
            const size_t r = static_cast<size_t>(y) * static_cast<size_t>(w);
            const size_t rm = static_cast<size_t>(ym) * static_cast<size_t>(w);
            const size_t rp = static_cast<size_t>(yp) * static_cast<size_t>(w);
            for (int x = 0; x < w; ++x) {
                const int xm = std::max(0, x - 1);
                const int xp = std::min(w - 1, x + 1);
                const size_t idx = r + static_cast<size_t>(x);
                const float avg_a = 0.25f * (field_tmp_a[r + static_cast<size_t>(xm)] +
                                             field_tmp_a[r + static_cast<size_t>(xp)] +
                                             field_tmp_a[rm + static_cast<size_t>(x)] +
                                             field_tmp_a[rp + static_cast<size_t>(x)]);
                const float avg_b = 0.25f * (field_tmp_b[r + static_cast<size_t>(xm)] +
                                             field_tmp_b[r + static_cast<size_t>(xp)] +
                                             field_tmp_b[rm + static_cast<size_t>(x)] +
                                             field_tmp_b[rp + static_cast<size_t>(x)]);
                a[idx] = (field_tmp_a[idx] * keep + avg_a * diff) * decay_a;
                const float nb = field_tmp_b[idx] * keep + avg_b * diff;
                b[idx] = age_shift_b > 0.0f ? std::min(1.0f, nb + age_shift_b) : nb * decay_b;
            }
        }
    }

    void step_trails(float dt) {
        if (dt > 0.0f) {
            const float diff = std::min(0.28f, dt * 8.5f);
            const float decay = std::exp(-dt / 1.15f);
            advect_diffuse(field_a, field_b, 0.0f, 0.14f * static_cast<float>(h) * dt,
                           0.025f * static_cast<float>(w) * dt, diff, decay, 1.0f, dt * 1.25f);
        }
        const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
        for (size_t i = 0; i < n; ++i) {
            const float move_dep = leave[i] * 1.05f + enter[i] * 0.55f;
            const float rim_dep = rim[i] * (0.14f + 0.28f * activity);
            const float dep = dt > 0.0f ? (move_dep + rim_dep * std::min(1.0f, dt * 10.0f)) : rim_dep * 0.5f;
            if (dep > 0.005f) {
                field_a[i] = std::min(1.25f, field_a[i] + dep);
                // Fresh movement resets the trail colour age toward bright white-cyan.
                const float reset_w = saturate(move_dep * 1.45f + rim_dep * 0.25f);
                field_b[i] *= (1.0f - reset_w);
            }
        }
    }

    void step_echo(float dt, bool first_frame) {
        if (first_frame) {
            for (auto& slot : echo_ring) {
                slot = cur_mask;
            }
            echo_head = 0;
            echo_accum = 0.0f;
        } else {
            echo_accum += dt;
            int pushes = 0;
            while (echo_accum >= kEchoInterval && pushes < kEchoSlots) {
                echo_head = (echo_head + 1) % kEchoSlots;
                echo_ring[static_cast<size_t>(echo_head)] = cur_mask;
                echo_accum -= kEchoInterval;
                ++pushes;
            }
            if (echo_accum >= kEchoInterval) {
                echo_accum = 0.0f;
            }
        }
        // Pre-blend the 5 interpolated echo layers once per frame on the coarse grid.
        constexpr V3 kEchoCols[kEchoLayers] = {
            {1.00f, 0.78f, 0.24f}, // newest (~75 ms): gold
            {1.00f, 0.28f, 0.62f}, // ~150 ms: hot magenta
            {0.12f, 0.90f, 0.92f}, // ~225 ms: electric cyan
            {0.20f, 0.52f, 1.00f}, // ~300 ms: cobalt blue
            {0.48f, 0.18f, 0.96f}, // oldest (~375 ms): deep violet
        };
        constexpr float kEchoAlphas[kEchoLayers] = {0.84f, 0.72f, 0.60f, 0.48f, 0.36f};
        const float frac = saturate(echo_accum / kEchoInterval);
        const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
        echo_rgba.resize(n * 4);
        int idx_old[kEchoLayers];
        int idx_new[kEchoLayers];
        for (int k = 0; k < kEchoLayers; ++k) {
            idx_old[k] = (echo_head - k - 1 + kEchoSlots * 2) % kEchoSlots;
            idx_new[k] = (echo_head - k + kEchoSlots * 2) % kEchoSlots;
        }
        for (size_t i = 0; i < n; ++i) {
            float cr = 0.0f;
            float cg = 0.0f;
            float cb = 0.0f;
            float ca = 0.0f;
            for (int k = kEchoLayers - 1; k >= 0; --k) {
                const float a0 = echo_ring[static_cast<size_t>(idx_old[k])][i];
                const float a1 = echo_ring[static_cast<size_t>(idx_new[k])][i];
                const float em = a0 + (a1 - a0) * frac;
                if (em > 0.08f) {
                    const float fill = smoothstep(0.18f, 0.55f, em) * kEchoAlphas[k];
                    const float edge = smoothstep(0.12f, 0.42f, em) * (1.0f - smoothstep(0.50f, 0.85f, em));
                    const float er = kEchoCols[k].r + 0.22f * edge;
                    const float eg = kEchoCols[k].g + 0.22f * edge;
                    const float eb = kEchoCols[k].b + 0.22f * edge;
                    const float inv = 1.0f - fill;
                    cr = er * fill + cr * inv;
                    cg = eg * fill + cg * inv;
                    cb = eb * fill + cb * inv;
                    ca = fill + ca * inv;
                }
            }
            float* out = &echo_rgba[i * 4];
            out[0] = cr;
            out[1] = cg;
            out[2] = cb;
            out[3] = ca;
        }
    }

    void step_ripples(float dt, uint32_t seed) {
        const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
        if (dt > 0.0f) {
            for (size_t i = 0; i < n; ++i) {
                const float impulse = (enter[i] - leave[i] * 1.15f) * 0.42f;
                if (impulse != 0.0f) {
                    wave_cur[i] = std::clamp(wave_cur[i] + impulse, -1.1f, 1.1f);
                }
            }
            // Occasional gentle ambient raindrops keep the water alive when still.
            drop_timer += dt;
            if (drop_timer >= 0.55f) {
                drop_timer = std::fmod(drop_timer, 0.55f);
                ++seq;
                const int cx = std::clamp(static_cast<int>(rnd(seed, 0x9100U, seq) * static_cast<float>(w)), 0, w - 1);
                const int cy = std::clamp(static_cast<int>(rnd(seed, 0x9101U, seq) * static_cast<float>(h)), 0, h - 1);
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int xx = std::clamp(cx + dx, 0, w - 1);
                        const int yy = std::clamp(cy + dy, 0, h - 1);
                        const float k = (dx == 0 && dy == 0) ? -0.38f : -0.14f;
                        const size_t idx = static_cast<size_t>(yy) * static_cast<size_t>(w) + static_cast<size_t>(xx);
                        wave_cur[idx] = std::clamp(wave_cur[idx] + k, -1.1f, 1.1f);
                    }
                }
            }
            const int substeps = std::clamp(static_cast<int>(std::lround(dt * 60.0f)), 1, 3);
            for (int step = 0; step < substeps; ++step) {
                for (int y = 0; y < h; ++y) {
                    const int ym = std::max(0, y - 1);
                    const int yp = std::min(h - 1, y + 1);
                    const size_t r = static_cast<size_t>(y) * static_cast<size_t>(w);
                    const size_t rm = static_cast<size_t>(ym) * static_cast<size_t>(w);
                    const size_t rp = static_cast<size_t>(yp) * static_cast<size_t>(w);
                    for (int x = 0; x < w; ++x) {
                        const int xm = std::max(0, x - 1);
                        const int xp = std::min(w - 1, x + 1);
                        const size_t idx = r + static_cast<size_t>(x);
                        const float sum = wave_cur[r + static_cast<size_t>(xm)] +
                                          wave_cur[r + static_cast<size_t>(xp)] +
                                          wave_cur[rm + static_cast<size_t>(x)] +
                                          wave_cur[rp + static_cast<size_t>(x)];
                        const bool border = x == 0 || x == w - 1 || y == 0 || y == h - 1;
                        const float damp = border ? 0.90f : 0.974f;
                        wave_next[idx] = std::clamp((sum * 0.5f - wave_prev[idx]) * damp, -1.1f, 1.1f);
                    }
                }
                wave_prev.swap(wave_cur);
                wave_cur.swap(wave_next);
            }
        }
    }

    void step_ink(float dt) {
        if (dt > 0.0f) {
            const float diff = std::min(0.34f, dt * 10.0f);
            const float decay_a = std::exp(-dt / 2.4f);
            const float decay_b = std::exp(-dt / 1.1f);
            // Slight negative adv_y reads above, so wet ink seeps faintly downward.
            advect_diffuse(field_a, field_b, 0.0f, -0.045f * static_cast<float>(h) * dt, 0.0f, diff,
                           decay_a, decay_b, 0.0f);
        }
        const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
        for (size_t i = 0; i < n; ++i) {
            const float sumi = leave[i] * 1.25f + enter[i] * 0.55f;
            // Subtle vermilion accent only on fast entering edges, keeping sumi ink dominant.
            const float red = enter[i] * smoothstep(0.20f, 0.60f, activity) * 0.45f;
            const float rim_wash = rim[i] * 0.07f * std::min(1.0f, dt * 10.0f);
            if (dt > 0.0f) {
                field_a[i] = std::min(1.4f, field_a[i] + sumi + rim_wash);
                field_b[i] = std::min(0.8f, field_b[i] + red);
            }
        }
    }

    void step_fireflies(float dt, uint32_t seed) {
        if (dt > 0.0f) {
            const float diff = std::min(0.24f, dt * 7.0f);
            const float decay = std::exp(-dt / 0.85f);
            advect_diffuse(field_a, field_b, 0.0f, 0.08f * static_cast<float>(h) * dt, 0.0f, diff, decay,
                           decay, 0.0f);
            const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
            for (size_t i = 0; i < n; ++i) {
                const float dep = leave[i] * 0.95f + enter[i] * 0.45f;
                if (dep > 0.01f) {
                    field_a[i] = std::min(1.2f, field_a[i] + dep);
                }
            }
            // Update and scatter existing interactive fireflies.
            const float drag = std::exp(-dt * 1.4f);
            for (size_t i = 0; i < particles.size();) {
                MotionParticle& p = particles[i];
                p.age += dt;
                if (p.age >= p.life) {
                    particles[i] = particles.back();
                    particles.pop_back();
                    continue;
                }
                const int gx = std::clamp(static_cast<int>(p.x * static_cast<float>(w)), 0, w - 1);
                const int gy = std::clamp(static_cast<int>(p.y * static_cast<float>(h)), 0, h - 1);
                const size_t idx = static_cast<size_t>(gy) * static_cast<size_t>(w) + static_cast<size_t>(gx);
                if (motion[idx] > 0.15f) {
                    const int xm = std::max(0, gx - 1);
                    const int xp = std::min(w - 1, gx + 1);
                    const int ym = std::max(0, gy - 1);
                    const int yp = std::min(h - 1, gy + 1);
                    const float dmx = cur_mask[static_cast<size_t>(gy) * static_cast<size_t>(w) + static_cast<size_t>(xp)] -
                                      cur_mask[static_cast<size_t>(gy) * static_cast<size_t>(w) + static_cast<size_t>(xm)];
                    const float dmy = cur_mask[static_cast<size_t>(yp) * static_cast<size_t>(w) + static_cast<size_t>(gx)] -
                                      cur_mask[static_cast<size_t>(ym) * static_cast<size_t>(w) + static_cast<size_t>(gx)];
                    const float push = motion[idx] * 0.75f * dt;
                    p.vx += (-dmx * 0.9f + (p.variant % 2 == 0 ? 0.18f : -0.18f)) * push;
                    p.vy += (-dmy * 0.9f - 0.25f) * push;
                }
                p.vx = p.vx * drag + std::sin(time_acc * 3.1f + p.phase) * 0.06f * dt;
                p.vy = p.vy * drag + (-0.045f + std::cos(time_acc * 2.4f + p.phase) * 0.04f) * dt;
                p.x += p.vx * dt;
                p.y += p.vy * dt;
                if (p.x < -0.15f || p.x > 1.15f || p.y < -0.15f || p.y > 1.15f) {
                    particles[i] = particles.back();
                    particles.pop_back();
                    continue;
                }
                ++i;
            }
            // Spawn fresh fireflies along moving silhouette edges.
            const int stride = std::max(1, static_cast<int>(n / 320));
            const size_t offset = static_cast<size_t>(seq * 73U) % static_cast<size_t>(stride);
            int spawned = 0;
            for (size_t i = offset; i < n && spawned < 10 && particles.size() < kMaxParticles;
                 i += static_cast<size_t>(stride)) {
                if (motion[i] < 0.26f) {
                    continue;
                }
                ++seq;
                const int gx = static_cast<int>(i % static_cast<size_t>(w));
                const int gy = static_cast<int>(i / static_cast<size_t>(w));
                const int xm = std::max(0, gx - 1);
                const int xp = std::min(w - 1, gx + 1);
                const int ym = std::max(0, gy - 1);
                const int yp = std::min(h - 1, gy + 1);
                const float dmx = cur_mask[static_cast<size_t>(gy) * static_cast<size_t>(w) + static_cast<size_t>(xp)] -
                                  cur_mask[static_cast<size_t>(gy) * static_cast<size_t>(w) + static_cast<size_t>(xm)];
                const float dmy = cur_mask[static_cast<size_t>(yp) * static_cast<size_t>(w) + static_cast<size_t>(gx)] -
                                  cur_mask[static_cast<size_t>(ym) * static_cast<size_t>(w) + static_cast<size_t>(gx)];
                MotionParticle p;
                p.x = (static_cast<float>(gx) + rnd(seed, 0x9200U, seq)) / static_cast<float>(w);
                p.y = (static_cast<float>(gy) + rnd(seed, 0x9201U, seq)) / static_cast<float>(h);
                p.vx = -dmx * 0.22f + (rnd(seed, 0x9202U, seq) - 0.5f) * 0.20f;
                p.vy = -dmy * 0.22f - 0.06f - rnd(seed, 0x9203U, seq) * 0.14f;
                p.age = 0.0f;
                p.life = 1.3f + rnd(seed, 0x9204U, seq) * 1.4f;
                p.size = 0.014f + rnd(seed, 0x9205U, seq) * 0.024f;
                p.phase = rnd(seed, 0x9206U, seq) * kTau;
                p.variant = static_cast<uint8_t>(seq % 3U);
                particles.push_back(p);
                ++spawned;
            }
        }
    }

    void step_aura(float dt, uint32_t seed) {
        if (dt > 0.0f) {
            // Substep upward flame advection so fast rising flames stay smooth.
            const float total_rise = (0.42f + 0.55f * activity) * static_cast<float>(h) * dt;
            const int sub = total_rise > 0.85f ? 2 : 1;
            const float sdt = dt / static_cast<float>(sub);
            const float diff = std::min(0.28f, sdt * 9.5f);
            const float decay_a = std::exp(-sdt / (0.42f + 0.25f * activity));
            const float decay_b = std::exp(-sdt / 0.48f);
            const float rise = total_rise / static_cast<float>(sub);
            const float sway = 0.032f * static_cast<float>(w) * sdt;
            for (int s = 0; s < sub; ++s) {
                advect_diffuse(field_a, field_b, 0.0f, rise, sway, diff, decay_a, decay_b, 0.0f);
            }
        }
        const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
        const float rim_rate = dt > 0.0f ? std::min(1.0f, dt * 14.0f) : 0.65f;
        for (size_t i = 0; i < n; ++i) {
            const float move_e = leave[i] * 0.90f + enter[i] * 0.55f;
            const float rim_e = rim[i] * (0.42f + 0.65f * activity) * rim_rate;
            field_a[i] = std::min(1.25f, field_a[i] + rim_e + (dt > 0.0f ? move_e : 0.0f));
            const float heat = (dt > 0.0f ? leave[i] * 0.65f + enter[i] * 0.45f : 0.0f) +
                               rim[i] * activity * 0.55f * rim_rate;
            field_b[i] = std::min(1.0f, field_b[i] + heat);
        }
        if (dt > 0.0f) {
            for (size_t i = 0; i < particles.size();) {
                MotionParticle& p = particles[i];
                p.age += dt;
                if (p.age >= p.life || p.y < -0.15f) {
                    particles[i] = particles.back();
                    particles.pop_back();
                    continue;
                }
                p.x += (p.vx + std::sin(time_acc * 9.0f + p.phase) * 0.05f) * dt;
                p.y += p.vy * dt;
                p.vy -= 0.25f * dt;
                ++i;
            }
            const int stride = std::max(1, static_cast<int>(n / 260));
            const size_t offset = static_cast<size_t>(seq * 59U) % static_cast<size_t>(stride);
            const int max_spawn = 2 + static_cast<int>(activity * 10.0f);
            int spawned = 0;
            for (size_t i = offset; i < n && spawned < max_spawn && particles.size() < 96;
                 i += static_cast<size_t>(stride)) {
                const float trigger = std::max(motion[i], rim[i] * (0.35f + activity));
                if (trigger < 0.34f) {
                    continue;
                }
                ++seq;
                const int gx = static_cast<int>(i % static_cast<size_t>(w));
                const int gy = static_cast<int>(i / static_cast<size_t>(w));
                MotionParticle p;
                p.x = (static_cast<float>(gx) + rnd(seed, 0x9300U, seq)) / static_cast<float>(w);
                p.y = (static_cast<float>(gy) + rnd(seed, 0x9301U, seq)) / static_cast<float>(h);
                p.vx = (rnd(seed, 0x9302U, seq) - 0.5f) * 0.14f;
                p.vy = -0.35f - rnd(seed, 0x9303U, seq) * (0.45f + 0.55f * activity);
                p.age = 0.0f;
                p.life = 0.35f + rnd(seed, 0x9304U, seq) * 0.45f;
                p.size = 0.020f + rnd(seed, 0x9305U, seq) * 0.030f;
                p.phase = rnd(seed, 0x9306U, seq) * kTau;
                p.variant = (motion[i] > 0.35f || activity > 0.25f) ? 1 : 0;
                particles.push_back(p);
                ++spawned;
            }
        }
    }

    void step(BackdropPreset preset, const MaskView& mask, int low_w, int low_h, double t_seconds, uint32_t seed) {
        ensure_grid(low_w, low_h);
        const bool time_valid = std::isfinite(t_seconds);
        bool reset_now = !initialized;
        float dt = 0.0f;
        if (!time_valid) {
            reset_now = true;
        } else if (has_time) {
            const double raw_dt = t_seconds - last_t;
            if (raw_dt < 0.0 || raw_dt > 1.5) {
                reset_now = true;
            } else {
                dt = std::clamp(static_cast<float>(raw_dt), 0.0f, 0.1f);
            }
        }
        if (reset_now) {
            reset();
        }

        downsample_mask(mask);
        const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
        if (!initialized) {
            prev_mask = cur_mask;
            std::fill(enter.begin(), enter.end(), 0.0f);
            std::fill(leave.begin(), leave.end(), 0.0f);
            std::fill(motion.begin(), motion.end(), 0.0f);
        } else {
            double move_sum = 0.0;
            double person_sum = 0.0;
            for (size_t i = 0; i < n; ++i) {
                const float diff = cur_mask[i] - prev_mask[i];
                const float e = smoothstep(0.06f, 0.24f, diff);
                const float l = smoothstep(0.06f, 0.24f, -diff);
                enter[i] = e;
                leave[i] = l;
                motion[i] = std::max(e, l);
                move_sum += static_cast<double>(motion[i]);
                person_sum += cur_mask[i] > 0.25f ? 1.0 : 0.0;
            }
            const float denom = static_cast<float>(std::max(person_sum, static_cast<double>(n) * 0.08));
            const float raw_act = saturate(static_cast<float>(move_sum) / (denom * 0.28f));
            if (dt > 0.0f) {
                const float tau = raw_act > activity ? 0.08f : 0.45f;
                const float alpha = 1.0f - std::exp(-dt / tau);
                activity += (raw_act - activity) * alpha;
            }
        }
        compute_rim();
        const bool first_frame = !initialized;
        initialized = true;
        has_time = time_valid;
        last_t = time_valid ? t_seconds : 0.0;
        time_acc += dt;

        switch (preset) {
        case BackdropPreset::Trails:
            step_trails(dt);
            break;
        case BackdropPreset::Echo:
            step_echo(dt, first_frame);
            break;
        case BackdropPreset::Ripples:
            step_ripples(dt, seed);
            break;
        case BackdropPreset::Ink:
            step_ink(dt);
            break;
        case BackdropPreset::Fireflies:
            step_fireflies(dt, seed);
            break;
        case BackdropPreset::Aura:
            step_aura(dt, seed);
            break;
        default:
            break;
        }
        prev_mask = cur_mask;
    }
};

struct Scene {
    BackdropPreset preset = BackdropPreset::Aurora;
    int w = 0;
    int h = 0;
    float aspect = 1.0f;
    uint32_t seed = 0;
    Clock clk;
    const NoiseTable* noise = nullptr;
    const MotionState* motion = nullptr;
    std::vector<float> cols; // per-column tables, layout depends on the preset
    std::vector<Sprite> sprites;
    std::array<Wedge, kWedgesA> wedges_a{};
    std::array<Wedge, kWedgesB> wedges_b{};
    float s0 = 0.0f; // preset scalars
    float s1 = 0.0f;
    float s2 = 0.0f;
};

// Centre of row y as a fraction of the canvas height, 0..1.
inline float row_v(const Scene& sc, int y) {
    return (static_cast<float>(y) + 0.5f) / static_cast<float>(sc.h);
}

// Centre of column x in aspect-corrected units (0..aspect), so that the
// per-column tables keep their shape whatever the canvas width.
inline float column_ax(const Scene& sc, int x) {
    return (static_cast<float>(x) + 0.5f) / static_cast<float>(sc.w) * sc.aspect;
}

// Stores one pixel of a float RGB row.
inline void put(float* row, int x, V3 c) {
    row[x * 3] = c.r;
    row[x * 3 + 1] = c.g;
    row[x * 3 + 2] = c.b;
}

// x of a point that drifts sideways `cycles` times per loop, wrapping outside
// the canvas (`margin` pixels beyond each edge).
float wrap_x(const Scene& sc, float x0, int cycles, float margin) {
    const float f = sc.clk.cyc(cycles, x0);
    return -margin + f * (static_cast<float>(sc.w) + 2.0f * margin);
}

// ---- aurora ----------------------------------------------------------------

constexpr int kAuroraBands = 3;
constexpr uint32_t kStreamAurora = 0x100;

void prepare_aurora(Scene& sc) {
    const size_t w = static_cast<size_t>(sc.w);
    sc.cols.assign(w * (kAuroraBands * 2 + 2), 0.0f);
    constexpr float kBase[kAuroraBands] = {0.26f, 0.40f, 0.55f};
    for (int b = 0; b < kAuroraBands; ++b) {
        const auto ub = static_cast<uint32_t>(b);
        const float base = kBase[b] + (rnd(sc.seed, kStreamAurora, ub) - 0.5f) * 0.06f;
        const float p1 = sc.clk.cyc(2 + b, rnd(sc.seed, kStreamAurora + 1, ub));
        const float p2 = sc.clk.cyc(-3 - b, rnd(sc.seed, kStreamAurora + 2, ub));
        const float p3 = sc.clk.cyc(b % 2 == 0 ? 3 : -2, rnd(sc.seed, kStreamAurora + 3, ub));
        const float p4 = sc.clk.cyc(b % 2 == 0 ? -4 : 5, rnd(sc.seed, kStreamAurora + 4, ub));
        float* centre = &sc.cols[w * static_cast<size_t>(b * 2)];
        float* gain = &sc.cols[w * static_cast<size_t>(b * 2 + 1)];
        for (int x = 0; x < sc.w; ++x) {
            const float ax = column_ax(sc, x);
            centre[x] = base + 0.080f * std::sin(kTau * (0.42f * ax + p1)) +
                        0.030f * std::sin(kTau * (1.15f * ax + p2));
            const float swell = 0.58f + 0.42f * std::sin(kTau * (0.62f * ax + p3));
            const float rays = 0.80f + 0.20f * std::sin(kTau * (3.4f * ax + p4));
            gain[x] = swell * rays;
        }
    }
    float* far_ridge = &sc.cols[w * static_cast<size_t>(kAuroraBands * 2)];
    float* near_ridge = far_ridge + w;
    const float q1 = rnd(sc.seed, kStreamAurora + 5, 0);
    const float q2 = rnd(sc.seed, kStreamAurora + 5, 1);
    for (int x = 0; x < sc.w; ++x) {
        const float ax = column_ax(sc, x);
        far_ridge[x] = 0.80f + 0.050f * std::sin(kTau * (0.55f * ax + q1)) +
                       0.022f * std::sin(kTau * (1.9f * ax + q2)) +
                       0.008f * std::sin(kTau * (4.3f * ax + q1 * 3.0f));
        near_ridge[x] = 0.90f + 0.035f * std::sin(kTau * (0.38f * ax + q2 + 0.3f)) +
                        0.012f * std::sin(kTau * (2.6f * ax + q1));
    }
    // A few steady stars in the upper sky.
    const float hf = static_cast<float>(sc.h);
    for (uint32_t i = 0; i < 46; ++i) {
        Sprite s;
        s.type = Sprite::Type::Star;
        s.cx = rnd(sc.seed, kStreamAurora + 6, i) * static_cast<float>(sc.w);
        s.cy = rnd(sc.seed, kStreamAurora + 7, i) * hf * 0.72f;
        s.ext = std::max(1.3f, hf * mixf(0.0045f, 0.0085f, rnd(sc.seed, kStreamAurora + 8, i)));
        s.col = {0.85f, 0.92f, 1.0f};
        const int k = 14 + static_cast<int>(rnd(sc.seed, kStreamAurora + 9, i) * 22.0f);
        s.alpha = 0.42f + 0.16f * sc.clk.wave(k, rnd(sc.seed, kStreamAurora + 10, i));
        sc.sprites.push_back(s);
    }
}

void row_aurora(const Scene& sc, int y, float* row) {
    const size_t w = static_cast<size_t>(sc.w);
    const float v = row_v(sc, y);
    const V3 sky = mix(V3{0.020f, 0.035f, 0.115f}, V3{0.045f, 0.170f, 0.250f}, v * v);
    constexpr V3 kGreen{0.22f, 0.98f, 0.55f};
    constexpr V3 kTeal{0.10f, 0.62f, 0.78f};
    constexpr V3 kViolet{0.50f, 0.26f, 0.88f};
    constexpr float kStrength[kAuroraBands] = {0.62f, 0.95f, 0.70f};
    const float* far_ridge = &sc.cols[w * static_cast<size_t>(kAuroraBands * 2)];
    const float* near_ridge = far_ridge + w;
    const float hf = static_cast<float>(sc.h);
    // Branch-free and in planar blocks so the compiler can vectorise it.
    constexpr int kBlock = 64;
    float r[kBlock];
    float g[kBlock];
    float bl[kBlock];
    for (int x0 = 0; x0 < sc.w; x0 += kBlock) {
        const int n = std::min(kBlock, sc.w - x0);
        for (int i = 0; i < n; ++i) {
            r[i] = sky.r;
            g[i] = sky.g;
            bl[i] = sky.b;
        }
        for (int b = 0; b < kAuroraBands; ++b) {
            const float* centre = &sc.cols[w * static_cast<size_t>(b * 2) + static_cast<size_t>(x0)];
            const float* gain = centre + w;
            const float strength = kStrength[b];
            for (int i = 0; i < n; ++i) {
                const float d = v - centre[i];
                // Sharp lower hem, long curtain fading upwards.
                const float q = d * (d > 0.0f ? 1.0f / 0.030f : 1.0f / 0.17f);
                const float inv = 1.0f / (1.0f + q * q);
                const float f = inv * inv * gain[i] * strength;
                const float up = -d * (2.0f / 0.30f);
                const float t1 = std::min(std::max(up, 0.0f), 1.0f);
                const float t2 = std::min(std::max(up - 1.0f, 0.0f), 1.0f);
                const float hr = kGreen.r + (kTeal.r - kGreen.r) * t1 + (kViolet.r - kTeal.r) * t2;
                const float hg = kGreen.g + (kTeal.g - kGreen.g) * t1 + (kViolet.g - kTeal.g) * t2;
                const float hb = kGreen.b + (kTeal.b - kGreen.b) * t1 + (kViolet.b - kTeal.b) * t2;
                r[i] += hr * f;
                g[i] += hg * f;
                bl[i] += hb * f;
            }
        }
        for (int i = 0; i < n; ++i) {
            // Soft shoulder instead of a hard clip where curtains overlap.
            float cr = r[i] / (1.0f + 0.30f * r[i]);
            float cg = g[i] / (1.0f + 0.30f * g[i]);
            float cb = bl[i] / (1.0f + 0.30f * bl[i]);
            const float far_cov = std::min(std::max((v - far_ridge[x0 + i]) * hf + 0.5f, 0.0f), 1.0f);
            cr += (0.030f - cr) * far_cov;
            cg += (0.085f - cg) * far_cov;
            cb += (0.130f - cb) * far_cov;
            const float near_cov = std::min(std::max((v - near_ridge[x0 + i]) * hf + 0.5f, 0.0f), 1.0f);
            cr += (0.012f - cr) * near_cov;
            cg += (0.035f - cg) * near_cov;
            cb += (0.060f - cb) * near_cov;
            r[i] = cr;
            g[i] = cg;
            bl[i] = cb;
        }
        float* out = row + static_cast<size_t>(x0) * 3;
        for (int i = 0; i < n; ++i) {
            out[i * 3] = r[i];
            out[i * 3 + 1] = g[i];
            out[i * 3 + 2] = bl[i];
        }
    }
}

// ---- sunset ----------------------------------------------------------------

constexpr uint32_t kStreamSunset = 0x200;
constexpr float kSunsetHorizon = 0.72f;
constexpr float kSunX = 0.74f;
constexpr float kSunY = 0.60f;
constexpr float kSunR = 0.105f;

constexpr std::array<Stop, 5> kSunsetSky = {{
    {0.00f, {0.130f, 0.090f, 0.330f}},
    {0.28f, {0.420f, 0.160f, 0.460f}},
    {0.50f, {0.900f, 0.330f, 0.400f}},
    {0.64f, {1.000f, 0.560f, 0.300f}},
    {0.72f, {1.000f, 0.800f, 0.420f}},
}};

void prepare_sunset(Scene& sc) {
    sc.s0 = rnd(sc.seed, kStreamSunset, 0) * 8.0f; // cloud field offset
    sc.s1 = rnd(sc.seed, kStreamSunset, 1) * 40.0f;
    sc.s2 = kTau * sc.clk.cyc(-18);
    // Sideways wobble of the glitter on the water.
    sc.cols.resize(static_cast<size_t>(sc.w));
    const float phase = sc.clk.cyc(7);
    for (int x = 0; x < sc.w; ++x) {
        const float ax = column_ax(sc, x);
        sc.cols[static_cast<size_t>(x)] = 0.5f * std::sin(kTau * (1.7f * ax + phase));
    }
}

void row_sunset(const Scene& sc, int y, float* row) {
    const float v = row_v(sc, y);
    const float hf = static_cast<float>(sc.h);
    const float inv_w = 1.0f / static_cast<float>(sc.w);
    const bool sea = v > kSunsetHorizon;
    const float depth = sea ? v - kSunsetHorizon : 0.0f;
    // The sea mirrors the sky just above the horizon.
    const float sky_v = sea ? kSunsetHorizon - depth * 1.5f : v;
    const V3 sky = ramp(kSunsetSky, sky_v);
    const float sun_dy = sky_v - kSunY;
    const float band = smoothstep(0.02f, 0.20f, v) * (1.0f - smoothstep(0.50f, 0.66f, v));
    const float shift = 8.0f * sc.clk.cyc(1) + sc.s0;
    // Glitter rows on the water: wide stripes that get denser towards the horizon.
    const float ripple_phase = sea ? 5.5f / (depth + 0.045f) : 0.0f;
    constexpr V3 kPlum{0.300f, 0.130f, 0.360f};
    constexpr V3 kCloudLit{1.000f, 0.560f, 0.430f};
    for (int x = 0; x < sc.w; ++x) {
        const float px = (static_cast<float>(x) + 0.5f) * inv_w;
        const float ax = px * sc.aspect;
        const float sun_dx = (px - kSunX) * sc.aspect;
        const float d2 = sun_dx * sun_dx + sun_dy * sun_dy;
        V3 c = sky + V3{1.00f, 0.50f, 0.20f} * (0.42f / (1.0f + d2 * 26.0f));
        if (!sea) {
            const float sd = std::sqrt(d2);
            const float disc = saturate((kSunR - sd) * hf + 0.5f);
            if (disc > 0.0f) {
                const float tv = saturate((sun_dy + kSunR) / (2.0f * kSunR));
                c = mix(c, mix(V3{1.00f, 0.97f, 0.78f}, V3{1.00f, 0.80f, 0.52f}, tv), disc);
            }
            if (band > 0.0f) {
                const float cy = v * 9.0f + sc.s1;
                const float cx = ax * 1.05f + shift;
                const float d = sc.noise->fbm2(cx, cy, 8);
                const float cover = smoothstep(0.56f, 0.64f, d - (1.0f - band) * 0.35f);
                if (cover > 0.0f) {
                    const float below = sc.noise->fbm2(cx, cy + 0.26f, 8);
                    const float lit = smoothstep(0.02f, 0.11f, d - below) *
                                      (0.35f + 0.65f / (1.0f + d2 * 3.0f));
                    c = mix(c, mix(kPlum, kCloudLit, lit), cover * 0.94f);
                }
            }
        } else {
            c = c * 0.62f + V3{0.030f, 0.045f, 0.120f};
            const float spread = 0.035f + depth * 0.55f;
            const float path = bell(sun_dx / spread);
            if (path > 0.004f) {
                const float stripes = smoothstep(
                    -0.15f, 0.35f, std::sin(ripple_phase + sc.cols[static_cast<size_t>(x)] + sc.s2));
                const float fade = 1.0f - smoothstep(0.16f, 0.30f, depth);
                c = c + V3{1.00f, 0.74f, 0.42f} * (path * stripes * 0.70f * fade);
            }
        }
        put(row, x, c);
    }
}

// ---- sky -------------------------------------------------------------------

constexpr uint32_t kStreamSky = 0x300;

constexpr std::array<Stop, 3> kSkyBlue = {{
    {0.00f, {0.160f, 0.440f, 0.900f}},
    {0.55f, {0.380f, 0.680f, 0.970f}},
    {0.88f, {0.720f, 0.890f, 0.990f}},
}};

// A cartoon cumulus: a row of overlapping puffs on a flat base, first in the
// shade colour, then again smaller and shifted towards the light in white, which
// leaves a scalloped shadow on the lower right of every puff.
void add_cloud(Scene& sc, uint32_t stream, uint32_t index, float cx, float base_y, float width,
               float height, V3 lit, V3 shade, float alpha) {
    const uint32_t key = stream + index * 0x10;
    const int n = 6 + static_cast<int>(rnd(sc.seed, key, 0) * 3.999f);
    std::array<Sprite, 10> puffs{};
    for (int j = 0; j < n; ++j) {
        const auto uj = static_cast<uint32_t>(j);
        const float f = (static_cast<float>(j) + 0.5f) / static_cast<float>(n);
        const float dome = std::sin(kPi * f);
        Sprite& s = puffs[static_cast<size_t>(j)];
        s.type = Sprite::Type::Puff;
        s.ext = std::max(1.5f, height * (0.34f + 0.50f * dome) * (0.80f + 0.40f * rnd(sc.seed, key + 1, uj)));
        s.cx = cx + (f - 0.5f) * width + (rnd(sc.seed, key + 2, uj) - 0.5f) * width * 0.06f;
        s.cy = base_y - s.ext * (0.35f + 0.55f * dome * rnd(sc.seed, key + 3, uj));
        s.p0 = base_y;
        s.alpha = alpha;
    }
    for (int j = 0; j < n; ++j) {
        Sprite s = puffs[static_cast<size_t>(j)];
        s.col = shade;
        sc.sprites.push_back(s);
    }
    for (int j = 0; j < n; ++j) {
        Sprite s = puffs[static_cast<size_t>(j)];
        const float d = s.ext * 0.13f;
        s.cx -= d;
        s.cy -= d;
        s.ext = std::max(1.0f, s.ext - 1.9f * d);
        s.p0 = base_y - height * 0.10f;
        s.col = lit;
        sc.sprites.push_back(s);
    }
}

void prepare_sky(Scene& sc) {
    const size_t w = static_cast<size_t>(sc.w);
    const float hf = static_cast<float>(sc.h);
    sc.cols.assign(w * 2, 0.0f);
    const float q1 = rnd(sc.seed, kStreamSky, 2);
    const float q2 = rnd(sc.seed, kStreamSky, 3);
    for (int x = 0; x < sc.w; ++x) {
        const float ax = column_ax(sc, x);
        sc.cols[static_cast<size_t>(x)] = 0.865f + 0.030f * std::sin(kTau * (0.40f * ax + q1)) +
                                          0.012f * std::sin(kTau * (1.30f * ax + q2));
        sc.cols[w + static_cast<size_t>(x)] = 0.925f + 0.035f * std::sin(kTau * (0.31f * ax + q2 + 0.4f)) +
                                              0.010f * std::sin(kTau * (1.70f * ax + q1));
    }
    struct Layer {
        uint32_t count;
        int drift;    // crossings per loop
        float base;   // row of the cloud bases, fraction of the height
        float spread; // random offset of the base
        float height; // puff scale, fraction of the height
        V3 lit;
        V3 shade;
    };
    constexpr Layer kLayers[3] = {
        {5, 1, 0.800f, 0.030f, 0.050f, {0.900f, 0.960f, 1.000f}, {0.740f, 0.860f, 0.980f}},
        {4, 2, 0.620f, 0.070f, 0.105f, {0.980f, 0.990f, 1.000f}, {0.700f, 0.800f, 0.950f}},
        {3, 3, 0.360f, 0.090f, 0.180f, {1.000f, 1.000f, 0.990f}, {0.640f, 0.740f, 0.920f}},
    };
    for (uint32_t l = 0; l < 3; ++l) {
        const Layer& layer = kLayers[l];
        const uint32_t stream = kStreamSky + 0x1000 * (l + 1);
        for (uint32_t i = 0; i < layer.count; ++i) {
            const float height = hf * layer.height * (0.80f + 0.45f * rnd(sc.seed, stream, i));
            const float width = height * (3.0f + 2.2f * rnd(sc.seed, stream + 1, i));
            // Evenly spaced along the loop, then jittered: never an empty sky.
            const float x0 = (static_cast<float>(i) + 0.15f + 0.70f * rnd(sc.seed, stream + 2, i)) /
                             static_cast<float>(layer.count);
            const float cx = wrap_x(sc, x0, layer.drift, width * 0.5f + height);
            const float base = hf * (layer.base + (rnd(sc.seed, stream + 3, i) - 0.5f) * 2.0f * layer.spread);
            add_cloud(sc, stream + 0x100, i, cx, base, width, height, layer.lit, layer.shade, 1.0f);
        }
    }
}

void row_sky(const Scene& sc, int y, float* row) {
    const float v = row_v(sc, y);
    const V3 sky = ramp(kSkyBlue, v);
    for (int x = 0; x < sc.w; ++x) {
        put(row, x, sky);
    }
}

// The hills are drawn over the clouds.
void post_sky(const Scene& sc, int y, float* row) {
    const size_t w = static_cast<size_t>(sc.w);
    const float v = row_v(sc, y);
    const float hf = static_cast<float>(sc.h);
    if (v < 0.78f) {
        return;
    }
    constexpr V3 kHillFar{0.420f, 0.720f, 0.500f};
    constexpr V3 kHillNear{0.270f, 0.600f, 0.330f};
    for (int x = 0; x < sc.w; ++x) {
        V3 c{row[x * 3], row[x * 3 + 1], row[x * 3 + 2]};
        const float far_cov = saturate((v - sc.cols[static_cast<size_t>(x)]) * hf + 0.5f);
        c = mix(c, kHillFar, far_cov);
        const float near_cov = saturate((v - sc.cols[w + static_cast<size_t>(x)]) * hf + 0.5f);
        c = mix(c, kHillNear, near_cov);
        put(row, x, c);
    }
}

// ---- sakura ----------------------------------------------------------------

constexpr uint32_t kStreamSakura = 0x400;

void prepare_sakura(Scene& sc) {
    const float wf = static_cast<float>(sc.w);
    const float hf = static_cast<float>(sc.h);
    sc.s0 = rnd(sc.seed, kStreamSakura, 0) * 16.0f;
    sc.s1 = 0.035f * sc.clk.wave(9); // the branches sway a little
    // Large pale discs of light behind the petals.
    for (uint32_t i = 0; i < 7; ++i) {
        Sprite s;
        s.type = Sprite::Type::Disc;
        s.ext = hf * mixf(0.09f, 0.20f, rnd(sc.seed, kStreamSakura + 1, i));
        s.cx = wrap_x(sc, rnd(sc.seed, kStreamSakura + 2, i), i % 2 == 0 ? 1 : -1, s.ext);
        s.cy = hf * (0.15f + 0.75f * rnd(sc.seed, kStreamSakura + 3, i)) +
               hf * 0.03f * sc.clk.wave(3 + static_cast<int>(i % 3), rnd(sc.seed, kStreamSakura + 4, i));
        s.col = {1.0f, 0.985f, 0.97f};
        s.alpha = 0.30f + 0.08f * sc.clk.wave(5 + static_cast<int>(i), rnd(sc.seed, kStreamSakura + 5, i));
        s.p0 = 0.55f;
        s.p1 = 0.0f;
        sc.sprites.push_back(s);
    }
    constexpr V3 kPale{1.00f, 0.86f, 0.91f};
    constexpr V3 kDeep{0.96f, 0.50f, 0.68f};
    for (uint32_t i = 0; i < 46; ++i) {
        const float z = rnd(sc.seed, kStreamSakura + 6, i); // 0 far .. 1 near
        const float fall = sc.clk.cyc(7 + static_cast<int>(z * 9.0f), rnd(sc.seed, kStreamSakura + 7, i));
        Sprite s;
        s.type = Sprite::Type::Petal;
        s.ext = std::max(2.0f, hf * mixf(0.016f, 0.046f, z * z));
        const float x0 = -0.25f + 1.25f * rnd(sc.seed, kStreamSakura + 8, i);
        const int sway_k = 9 + static_cast<int>(rnd(sc.seed, kStreamSakura + 9, i) * 10.0f);
        const float sway = 0.030f * sc.clk.wave(sway_k, rnd(sc.seed, kStreamSakura + 10, i));
        s.cx = (x0 + 0.26f * fall) * wf + sway * hf;
        s.cy = (-0.08f + 1.16f * fall) * hf;
        const int spin = 5 + static_cast<int>(rnd(sc.seed, kStreamSakura + 11, i) * 9.0f);
        const float ang = kTau * sc.clk.cyc(i % 2 == 0 ? spin : -spin, rnd(sc.seed, kStreamSakura + 12, i));
        s.p0 = std::cos(ang);
        s.p1 = std::sin(ang);
        // Tumbling: the petal turns edge-on and back.
        const int flip_k = 12 + static_cast<int>(rnd(sc.seed, kStreamSakura + 13, i) * 14.0f);
        const float flip = std::fabs(sc.clk.wave(flip_k, rnd(sc.seed, kStreamSakura + 14, i)));
        s.p2 = std::max(0.9f, s.ext * 0.62f * (0.38f + 0.62f * flip));
        s.col = mix(kPale, kDeep, rnd(sc.seed, kStreamSakura + 15, i) * (0.35f + 0.65f * z));
        s.alpha = mixf(0.90f, 0.96f, z);
        sc.sprites.push_back(s);
    }
}

void row_sakura(const Scene& sc, int y, float* row) {
    const float v = row_v(sc, y);
    const float inv_w = 1.0f / static_cast<float>(sc.w);
    constexpr std::array<Stop, 3> kSky = {{
        {0.00f, {0.985f, 0.740f, 0.830f}},
        {0.50f, {1.000f, 0.860f, 0.880f}},
        {1.00f, {1.000f, 0.950f, 0.900f}},
    }};
    const V3 sky = ramp(kSky, v);
    constexpr V3 kBlossom{0.975f, 0.600f, 0.745f};
    constexpr V3 kBlossomDeep{0.880f, 0.420f, 0.610f};
    const float top = 1.0f - smoothstep(0.10f, 0.52f, v);
    for (int x = 0; x < sc.w; ++x) {
        const float px = (static_cast<float>(x) + 0.5f) * inv_w;
        V3 c = sky;
        if (top > 0.0f) {
            // Blossom hangs in from both upper corners, leaving the middle open.
            const float side = std::fabs(px - 0.5f) * 2.0f;
            const float reach = top * (0.25f + 0.75f * side * side);
            const float nx = (px + sc.s1 * (1.0f - v)) * sc.aspect * 3.1f + sc.s0;
            const float ny = v * 3.9f;
            // No blossom at all where `top` has faded out.
            const float d = sc.noise->fbm2(nx, ny, 32) + reach * 0.62f - (1.0f - top) * 0.45f;
            const float cover = smoothstep(0.60f, 0.64f, d);
            if (cover > 0.0f) {
                c = mix(c, mix(kBlossom, kBlossomDeep, smoothstep(0.84f, 0.90f, d) * 0.80f), cover);
            }
        }
        put(row, x, c);
    }
}

// ---- starfield -------------------------------------------------------------

constexpr uint32_t kStreamStars = 0x500;

void prepare_starfield(Scene& sc) {
    const float hf = static_cast<float>(sc.h);
    sc.s0 = rnd(sc.seed, kStreamStars, 0) * 8.0f;
    constexpr V3 kTints[4] = {
        {1.00f, 1.00f, 1.00f}, {0.72f, 0.86f, 1.00f}, {1.00f, 0.93f, 0.70f}, {1.00f, 0.78f, 0.90f}};
    struct Layer {
        uint32_t count;
        int drift; // screen widths per loop
        float r_lo;
        float r_hi;
        float alpha;
        float cross;
    };
    constexpr Layer kLayers[3] = {
        {120, 1, 0.0042f, 0.0070f, 0.62f, 0.0f},
        {44, 2, 0.0080f, 0.0125f, 0.85f, 0.0f},
        {13, 3, 0.0240f, 0.0400f, 1.00f, 1.0f},
    };
    for (uint32_t l = 0; l < 3; ++l) {
        const Layer& layer = kLayers[l];
        const uint32_t stream = kStreamStars + 0x10 * (l + 1);
        for (uint32_t i = 0; i < layer.count; ++i) {
            Sprite s;
            s.type = Sprite::Type::Star;
            s.ext = std::max(1.3f, hf * mixf(layer.r_lo, layer.r_hi, rnd(sc.seed, stream, i)));
            s.cx = wrap_x(sc, rnd(sc.seed, stream + 1, i), layer.drift, s.ext);
            s.cy = rnd(sc.seed, stream + 2, i) * hf;
            s.col = kTints[static_cast<size_t>(rnd(sc.seed, stream + 3, i) * 3.999f)];
            const int k = 16 + static_cast<int>(rnd(sc.seed, stream + 4, i) * 30.0f);
            const float twinkle = 0.70f + 0.30f * sc.clk.wave(k, rnd(sc.seed, stream + 5, i));
            s.alpha = layer.alpha * twinkle;
            s.p0 = layer.cross;
            sc.sprites.push_back(s);
        }
    }
}

void row_starfield(const Scene& sc, int y, float* row) {
    const float v = row_v(sc, y);
    const float inv_w = 1.0f / static_cast<float>(sc.w);
    constexpr std::array<Stop, 3> kSky = {{
        {0.00f, {0.015f, 0.020f, 0.085f}},
        {0.65f, {0.070f, 0.055f, 0.230f}},
        {1.00f, {0.270f, 0.120f, 0.380f}},
    }};
    const V3 sky = ramp(kSky, v);
    const float shift = 8.0f * sc.clk.cyc(1) + sc.s0;
    constexpr V3 kViolet{0.420f, 0.240f, 0.780f};
    constexpr V3 kTeal{0.080f, 0.420f, 0.560f};
    // The dust is so smooth that its noise is sampled every 8th column.
    constexpr int kStep = 8;
    float n0 = 0.0f;
    float n1 = sc.noise->fbm2(0.5f * inv_w * sc.aspect * 1.3f + shift, v * 2.4f + 9.0f, 8);
    for (int x = 0; x < sc.w; ++x) {
        const float px = (static_cast<float>(x) + 0.5f) * inv_w;
        // A broad diagonal river of glowing dust.
        const float s = (v - 0.46f) + (px - 0.5f) * 0.42f;
        const float river = bell(s * (1.0f / 0.20f));
        const int phase = x % kStep;
        if (phase == 0) {
            n0 = n1;
            const float nx = (static_cast<float>(x + kStep) + 0.5f) * inv_w;
            n1 = sc.noise->fbm2(nx * sc.aspect * 1.3f + shift, v * 2.4f + 9.0f, 8);
        }
        const float n = n0 + (n1 - n0) * (static_cast<float>(phase) * (1.0f / kStep));
        const float cloud = smoothstep(0.30f, 0.75f, n);
        V3 c = sky + kViolet * (river * cloud * 0.62f) + kTeal * (river * (1.0f - cloud) * 0.30f);
        put(row, x, c);
    }
}

// ---- speedlines ------------------------------------------------------------

constexpr uint32_t kStreamSpeed = 0x600;
constexpr float kBurstX = 0.5f;
constexpr float kBurstY = 0.44f;

template <size_t N>
void prepare_wedges(const Scene& sc, std::array<Wedge, N>& wedges, uint32_t stream, float fill,
                    float hw_lo, float hw_hi, float r_lo, float r_hi) {
    for (size_t i = 0; i < N; ++i) {
        const auto ui = static_cast<uint32_t>(i);
        Wedge& wd = wedges[i];
        if (rnd(sc.seed, stream, ui) > fill) {
            wd = Wedge{};
            continue;
        }
        wd.off = (rnd(sc.seed, stream + 1, ui) - 0.5f) * 0.30f;
        wd.hw = mixf(hw_lo, hw_hi, rnd(sc.seed, stream + 2, ui));
        // The tips breathe in and out, each at its own pace.
        const int k = 34 + static_cast<int>(rnd(sc.seed, stream + 3, ui) * 46.0f);
        const float base = mixf(r_lo, r_hi, rnd(sc.seed, stream + 4, ui));
        wd.r0 = base + 0.085f * sc.clk.wave(k, rnd(sc.seed, stream + 5, ui));
        wd.len = mixf(0.35f, 0.75f, rnd(sc.seed, stream + 6, ui));
        wd.alpha = mixf(0.80f, 1.0f, rnd(sc.seed, stream + 7, ui));
    }
}

void prepare_speedlines(Scene& sc) {
    prepare_wedges(sc, sc.wedges_a, kStreamSpeed + 0x10, 0.78f, 0.12f, 0.46f, 0.30f, 0.60f);
    prepare_wedges(sc, sc.wedges_b, kStreamSpeed + 0x20, 0.55f, 0.06f, 0.20f, 0.24f, 0.50f);
    sc.s0 = sc.clk.cyc(1);  // slow turn of the dark lines
    sc.s1 = sc.clk.cyc(-2); // the white streaks turn the other way
}

// atan2(y, x) / tau + 0.5 (0..1), polynomial, error below 2e-5 turns: far
// under a pixel anywhere on the canvas.
inline float fast_turn(float y, float x) {
    const float ax = std::fabs(x);
    const float ay = std::fabs(y);
    const float hi = std::max(ax, ay);
    const float a = hi > 0.0f ? std::min(ax, ay) / hi : 0.0f;
    const float q = a * a;
    float r = ((-0.0464964749f * q + 0.15931422f) * q - 0.327622764f) * q * a + a;
    if (ay > ax) {
        r = kHalfPi - r;
    }
    if (x < 0.0f) {
        r = kPi - r;
    }
    if (y < 0.0f) {
        r = -r;
    }
    return r * (1.0f / kTau) + 0.5f;
}

template <size_t N>
float wedge_cover(const std::array<Wedge, N>& wedges, float turn, float r, float hf) {
    float a = turn - std::floor(turn);
    a *= static_cast<float>(N);
    size_t i = static_cast<size_t>(a);
    if (i >= N) {
        i = N - 1;
    }
    const Wedge& wd = wedges[i];
    if (wd.alpha <= 0.0f) {
        return 0.0f;
    }
    const float f = a - static_cast<float>(i) - 0.5f;
    const float taper = saturate((r - wd.r0) / wd.len);
    const float px_per_wedge = (kTau / static_cast<float>(N)) * r * hf;
    return saturate((wd.hw * taper - std::fabs(f - wd.off)) * px_per_wedge + 0.5f) * wd.alpha *
           saturate(taper * 12.0f);
}

void row_speedlines(const Scene& sc, int y, float* row) {
    const float v = row_v(sc, y);
    const float hf = static_cast<float>(sc.h);
    const float inv_w = 1.0f / static_cast<float>(sc.w);
    constexpr std::array<Stop, 4> kGlow = {{
        {0.00f, {1.000f, 0.990f, 0.900f}},
        {0.26f, {0.800f, 0.950f, 1.000f}},
        {0.62f, {0.300f, 0.680f, 1.000f}},
        {1.05f, {0.090f, 0.340f, 0.900f}},
    }};
    constexpr V3 kLine{0.045f, 0.110f, 0.470f};
    constexpr V3 kStreak{1.000f, 1.000f, 1.000f};
    const float dy = v - kBurstY;
    for (int x = 0; x < sc.w; ++x) {
        const float px = (static_cast<float>(x) + 0.5f) * inv_w;
        const float dx = (px - kBurstX) * sc.aspect;
        const float r = std::sqrt(dx * dx + dy * dy);
        V3 c = ramp(kGlow, r);
        const float turn = fast_turn(dy, dx);
        const float dark = wedge_cover(sc.wedges_a, turn + sc.s0, r, hf);
        c = mix(c, kLine, dark);
        const float white = wedge_cover(sc.wedges_b, turn + sc.s1, r, hf);
        c = mix(c, kStreak, white * 0.92f);
        put(row, x, c);
    }
}

// ---- bokeh -----------------------------------------------------------------

constexpr uint32_t kStreamBokeh = 0x700;

void prepare_bokeh(Scene& sc) {
    const float hf = static_cast<float>(sc.h);
    constexpr V3 kPalette[4] = {
        {1.00f, 0.72f, 0.30f}, {1.00f, 0.42f, 0.58f}, {0.32f, 0.86f, 0.86f}, {0.72f, 0.58f, 1.00f}};
    for (uint32_t i = 0; i < 30; ++i) {
        const float z = rnd(sc.seed, kStreamBokeh, i); // 0 far (small, sharp) .. 1 near (big, soft)
        Sprite s;
        s.type = Sprite::Type::Disc;
        s.ext = hf * mixf(0.045f, 0.175f, z * z);
        const int kx = (i % 2 == 0 ? 1 : -1) * (1 + static_cast<int>(z * 1.999f));
        s.cx = wrap_x(sc, (static_cast<float>(i) + rnd(sc.seed, kStreamBokeh + 1, i)) / 30.0f, kx, s.ext);
        const int ky = 2 + static_cast<int>(rnd(sc.seed, kStreamBokeh + 2, i) * 4.0f);
        s.cy = hf * (0.04f + 0.92f * (static_cast<float>((i * 7) % 30) + rnd(sc.seed, kStreamBokeh + 3, i)) / 30.0f) +
               hf * 0.045f * sc.clk.wave(ky, rnd(sc.seed, kStreamBokeh + 4, i));
        s.col = kPalette[static_cast<size_t>(rnd(sc.seed, kStreamBokeh + 5, i) * 3.999f)];
        const int kp = 6 + static_cast<int>(rnd(sc.seed, kStreamBokeh + 6, i) * 12.0f);
        const float pulse = 0.80f + 0.20f * sc.clk.wave(kp, rnd(sc.seed, kStreamBokeh + 7, i));
        s.alpha = mixf(0.80f, 0.42f, z) * pulse;
        s.p0 = mixf(0.10f, 0.36f, z);
        s.p1 = mixf(0.70f, 0.30f, z);
        sc.sprites.push_back(s);
    }
}

void row_bokeh(const Scene& sc, int y, float* row) {
    const float v = row_v(sc, y);
    const float inv_w = 1.0f / static_cast<float>(sc.w);
    constexpr V3 kPlum{0.150f, 0.050f, 0.210f};
    constexpr V3 kNight{0.030f, 0.085f, 0.170f};
    constexpr V3 kEmber{0.420f, 0.150f, 0.200f};
    const float breathe = 0.5f + 0.5f * sc.clk.wave(2);
    for (int x = 0; x < sc.w; ++x) {
        const float px = (static_cast<float>(x) + 0.5f) * inv_w;
        V3 c = mix(kPlum, kNight, saturate(0.55f * px + 0.65f * v - 0.10f));
        // A warm glow low on the left, as if from lights out of frame.
        const float gx = (px - 0.18f) * sc.aspect;
        const float gy = v - 0.92f;
        c = c + kEmber * ((0.55f + 0.25f * breathe) / (1.0f + (gx * gx + gy * gy) * 3.2f));
        put(row, x, c);
    }
}

// ---- sprites ---------------------------------------------------------------

// One row of one sprite, columns x_lo..x_hi (inclusive). `dy` is the distance of
// the row centre below the sprite centre and `inv` = 1 / s.ext.

void draw_disc_row(const Sprite& s, float dy, float inv, int x_lo, int x_hi, float* row) {
    const float soft = std::max(s.p0, 1.5f * inv);
    for (int x = x_lo; x <= x_hi; ++x) {
        const float dx = static_cast<float>(x) + 0.5f - s.cx;
        const float d = std::sqrt(dx * dx + dy * dy) * inv;
        if (d >= 1.0f) {
            continue;
        }
        const float edge = 1.0f - smoothstep(1.0f - soft, 1.0f, d);
        const float d2 = d * d;
        const float a = s.alpha * edge * (1.0f + s.p1 * d2 * d2) * (1.0f / (1.0f + s.p1));
        float* p = row + x * 3;
        // Screen: lights add up without clipping.
        p[0] += s.col.r * a * (1.0f - p[0]);
        p[1] += s.col.g * a * (1.0f - p[1]);
        p[2] += s.col.b * a * (1.0f - p[2]);
    }
}

void draw_star_row(const Sprite& s, float dy, float inv, int x_lo, int x_hi, float* row) {
    const float ady = std::fabs(dy) * inv;
    for (int x = x_lo; x <= x_hi; ++x) {
        const float dx = static_cast<float>(x) + 0.5f - s.cx;
        const float adx = std::fabs(dx) * inv;
        const float d2 = adx * adx + ady * ady;
        float glow = 0.0f;
        if (s.p0 > 0.0f) {
            // Small bright core plus a four-point sparkle.
            const float core = saturate(1.0f - d2 * 9.0f);
            const float sx = saturate(1.0f - adx) * saturate(1.0f - ady * 9.0f);
            const float sy = saturate(1.0f - ady) * saturate(1.0f - adx * 9.0f);
            const float spike = std::max(sx, sy);
            glow = core * core + s.p0 * spike * spike * 0.85f;
            if (d2 < 1.0f) {
                glow += 0.22f * (1.0f - d2) * (1.0f - d2);
            }
        } else if (d2 < 1.0f) {
            const float k = 1.0f - d2;
            glow = k * k * k;
        }
        if (glow <= 0.0f) {
            continue;
        }
        const float a = glow * s.alpha;
        float* p = row + x * 3;
        p[0] += s.col.r * a;
        p[1] += s.col.g * a;
        p[2] += s.col.b * a;
    }
}

// `fy` is the row centre in pixels (the flat base is an absolute row).
void draw_puff_row(const Sprite& s, float dy, float fy, int x_lo, int x_hi, float* row) {
    const float base = saturate(s.p0 - fy + 0.5f);
    if (base <= 0.0f) {
        return;
    }
    for (int x = x_lo; x <= x_hi; ++x) {
        const float dx = static_cast<float>(x) + 0.5f - s.cx;
        const float cov = saturate((s.ext - std::sqrt(dx * dx + dy * dy)) * 0.7f + 0.5f) * base;
        if (cov <= 0.0f) {
            continue;
        }
        const float a = cov * s.alpha;
        float* p = row + x * 3;
        p[0] += (s.col.r - p[0]) * a;
        p[1] += (s.col.g - p[1]) * a;
        p[2] += (s.col.b - p[2]) * a;
    }
}

void draw_petal_row(const Sprite& s, float dy, float inv, int x_lo, int x_hi, float* row) {
    for (int x = x_lo; x <= x_hi; ++x) {
        const float dx = static_cast<float>(x) + 0.5f - s.cx;
        const float lx = (dx * s.p0 + dy * s.p1) * inv; // along the petal, -1..1
        if (lx <= -1.0f || lx >= 1.0f) {
            continue;
        }
        const float ly = -dx * s.p1 + dy * s.p0; // across, pixels
        // Round at one end, pointed at the other.
        const float half = std::sqrt(1.0f - lx * lx) * (0.58f + 0.42f * lx) * s.p2;
        const float cov = saturate(half - std::fabs(ly) + 0.5f) *
                          saturate((1.0f - std::fabs(lx)) * s.ext + 0.5f);
        if (cov <= 0.0f) {
            continue;
        }
        const float a = cov * s.alpha;
        // A lighter heart keeps the petal readable after a cel pass.
        const float heart = 0.10f * saturate(1.0f - std::fabs(ly) / std::max(half, 0.5f));
        float* p = row + x * 3;
        p[0] += (s.col.r + heart - p[0]) * a;
        p[1] += (s.col.g + heart - p[1]) * a;
        p[2] += (s.col.b + heart - p[2]) * a;
    }
}

void draw_streak_row(const Sprite& s, float dy, float inv, int x_lo, int x_hi, float* row) {
    const float half_w = std::max(0.6f, s.p2);
    for (int x = x_lo; x <= x_hi; ++x) {
        const float dx = static_cast<float>(x) + 0.5f - s.cx;
        const float lx = (dx * s.p0 + dy * s.p1) * inv; // along the streak, -1..1
        if (lx <= -1.0f || lx >= 1.0f) {
            continue;
        }
        const float ly = std::fabs(-dx * s.p1 + dy * s.p0); // across, pixels
        if (ly >= half_w + 1.0f) {
            continue;
        }
        const float across = 1.0f - smoothstep(0.0f, half_w + 0.5f, ly);
        const float along = 1.0f - lx * lx;
        const float a = across * along * s.alpha;
        if (a <= 0.0f) {
            continue;
        }
        float* p = row + x * 3;
        p[0] += s.col.r * a;
        p[1] += s.col.g * a;
        p[2] += s.col.b * a;
    }
}

// ---- neon (synthwave) ------------------------------------------------------

constexpr uint32_t kStreamNeon = 0x800;
constexpr float kNeonHorizon = 0.60f;

constexpr std::array<Stop, 4> kNeonSky = {{
    {0.00f, {0.045f, 0.025f, 0.145f}},
    {0.34f, {0.165f, 0.045f, 0.300f}},
    {0.52f, {0.560f, 0.115f, 0.420f}},
    {0.60f, {0.980f, 0.320f, 0.480f}},
}};

void prepare_neon(Scene& sc) {
    const size_t w = static_cast<size_t>(sc.w);
    const float hf = static_cast<float>(sc.h);
    sc.cols.assign(w, kNeonHorizon);
    const float q1 = rnd(sc.seed, kStreamNeon, 0);
    const float q2 = rnd(sc.seed, kStreamNeon, 1);
    const float drift = sc.clk.cyc(1);
    for (int x = 0; x < sc.w; ++x) {
        const float ax = column_ax(sc, x);
        // Jagged synthwave ridge with a valley in the centre for the sun.
        const float px = (static_cast<float>(x) + 0.5f) / static_cast<float>(sc.w);
        const float valley = 0.25f + 0.75f * smoothstep(0.10f, 0.45f, std::fabs(px - 0.5f));
        const float h1 = std::fabs(std::sin(kTau * (0.72f * ax + q1 + drift)));
        const float h2 = std::fabs(std::sin(kTau * (1.85f * ax + q2)));
        sc.cols[static_cast<size_t>(x)] = kNeonHorizon - valley * (0.095f * h1 + 0.038f * h2);
    }
    sc.s0 = sc.clk.cyc(16); // perspective grid scroll phase
    sc.s1 = 0.5f + 0.5f * sc.clk.wave(6);
    for (uint32_t i = 0; i < 42; ++i) {
        Sprite s;
        s.type = Sprite::Type::Star;
        s.cx = rnd(sc.seed, kStreamNeon + 2, i) * static_cast<float>(sc.w);
        s.cy = rnd(sc.seed, kStreamNeon + 3, i) * hf * 0.42f;
        s.ext = std::max(1.3f, hf * mixf(0.0045f, 0.0095f, rnd(sc.seed, kStreamNeon + 4, i)));
        s.col = (i % 3 == 0) ? V3{0.65f, 0.95f, 1.0f} : V3{1.0f, 0.85f, 0.98f};
        const int k = 12 + static_cast<int>(rnd(sc.seed, kStreamNeon + 5, i) * 20.0f);
        s.alpha = 0.45f + 0.25f * sc.clk.wave(k, rnd(sc.seed, kStreamNeon + 6, i));
        sc.sprites.push_back(s);
    }
}

void row_neon(const Scene& sc, int y, float* row) {
    const float v = row_v(sc, y);
    const float hf = static_cast<float>(sc.h);
    const float inv_w = 1.0f / static_cast<float>(sc.w);
    constexpr float kSunCx = 0.50f;
    constexpr float kSunCy = 0.45f;
    constexpr float kSunRad = 0.165f;
    constexpr V3 kCyan{0.10f, 0.94f, 1.00f};
    constexpr V3 kMagenta{1.00f, 0.18f, 0.68f};
    constexpr V3 kMountain{0.055f, 0.025f, 0.145f};
    const bool floor = v >= kNeonHorizon;
    const float depth = floor ? (v - kNeonHorizon) : 0.0f;
    const float z = floor ? 0.52f / (depth + 0.045f) : 0.0f;
    const float z_line = floor ? (z - sc.s0) : 0.0f;
    const float z_frac = floor ? std::fabs(z_line - std::floor(z_line + 0.5f)) : 1.0f;
    const float h_line_w = floor ? (0.030f + 0.045f * saturate(depth * 3.0f)) : 0.0f;
    const float h_grid = floor ? (1.0f - smoothstep(h_line_w * 0.4f, h_line_w * 1.4f, z_frac)) : 0.0f;
    const float floor_fade = floor ? smoothstep(0.015f, 0.13f, depth) : 0.0f;
    const V3 sky_base = ramp(kNeonSky, v);
    const float horizon_glow = bell((v - kNeonHorizon) * (1.0f / 0.055f)) * (0.45f + 0.15f * sc.s1);

    for (int x = 0; x < sc.w; ++x) {
        const float px = (static_cast<float>(x) + 0.5f) * inv_w;
        if (!floor) {
            V3 c = sky_base;
            const float dx = (px - kSunCx) * sc.aspect;
            const float dy = v - kSunCy;
            const float r = std::sqrt(dx * dx + dy * dy);
            c = c + V3{1.00f, 0.28f, 0.52f} * (0.34f / (1.0f + r * r * 14.0f));
            const float disc = saturate((kSunRad - r) * hf + 0.5f);
            if (disc > 0.0f) {
                const float tv = saturate((dy + kSunRad) / (2.0f * kSunRad));
                // Classic horizontal synthwave sun slices on the lower half.
                float slice = 1.0f;
                if (tv > 0.48f) {
                    const float band = (tv - 0.48f) * 14.0f;
                    const float f = band - std::floor(band);
                    const float cut = mixf(0.10f, 0.42f, (tv - 0.48f) * (1.0f / 0.52f));
                    slice = smoothstep(cut - 0.06f, cut + 0.06f, f);
                }
                const V3 sun_c = mix(V3{1.00f, 0.94f, 0.42f}, V3{1.00f, 0.18f, 0.56f}, tv);
                c = mix(c, sun_c, disc * slice);
            }
            const float ridge = sc.cols[static_cast<size_t>(x)];
            const float m_cov = saturate((v - ridge) * hf + 0.5f);
            if (m_cov > 0.0f) {
                const float rim = 1.0f - saturate((v - ridge) * hf * 0.45f);
                c = mix(c, kMountain + kMagenta * (rim * 0.45f), m_cov);
            }
            c = c + kMagenta * (horizon_glow * 0.40f);
            put(row, x, c);
        } else {
            V3 c = mix(V3{0.100f, 0.030f, 0.220f}, V3{0.025f, 0.015f, 0.085f}, saturate(depth * 2.4f));
            const float gx = (px - 0.5f) * sc.aspect * z * 1.45f;
            const float x_frac = std::fabs(gx - std::floor(gx + 0.5f));
            const float v_line_w = 0.025f + 0.030f * saturate(depth * 2.5f);
            const float v_grid = 1.0f - smoothstep(v_line_w * 0.4f, v_line_w * 1.5f, x_frac);
            const float grid = std::max(h_grid, v_grid) * floor_fade;
            const V3 grid_col = mix(kMagenta, kCyan, saturate(depth * 2.2f));
            c = c + grid_col * (grid * 0.95f) + kMagenta * (horizon_glow * 0.55f);
            put(row, x, c);
        }
    }
}

// ---- rain ------------------------------------------------------------------

constexpr uint32_t kStreamRain = 0x850;

void prepare_rain(Scene& sc) {
    const float wf = static_cast<float>(sc.w);
    const float hf = static_cast<float>(sc.h);
    const size_t w = static_cast<size_t>(sc.w);
    sc.cols.assign(w, 0.72f);
    // Distant rainy skyline blocks (chunky, cel-friendly silhouettes).
    const int blocks = 14;
    for (int x = 0; x < sc.w; ++x) {
        const float px = (static_cast<float>(x) + 0.5f) / wf;
        const int b = std::clamp(static_cast<int>(px * static_cast<float>(blocks)), 0, blocks - 1);
        const float h_val = 0.54f + 0.24f * rnd(sc.seed, kStreamRain, static_cast<uint32_t>(b));
        sc.cols[static_cast<size_t>(x)] = h_val;
    }
    // Soft glowing city lights / bokeh along the lower half.
    constexpr V3 kCityLights[4] = {
        {1.00f, 0.72f, 0.32f}, {0.32f, 0.84f, 0.96f}, {1.00f, 0.44f, 0.56f}, {0.98f, 0.90f, 0.65f}};
    for (uint32_t i = 0; i < 20; ++i) {
        Sprite s;
        s.type = Sprite::Type::Disc;
        s.ext = hf * mixf(0.032f, 0.088f, rnd(sc.seed, kStreamRain + 1, i));
        s.cx = rnd(sc.seed, kStreamRain + 2, i) * wf;
        s.cy = hf * mixf(0.56f, 0.96f, rnd(sc.seed, kStreamRain + 3, i));
        s.col = kCityLights[static_cast<size_t>(rnd(sc.seed, kStreamRain + 4, i) * 3.999f)];
        const int kp = 8 + static_cast<int>(rnd(sc.seed, kStreamRain + 5, i) * 16.0f);
        s.alpha = mixf(0.28f, 0.58f, rnd(sc.seed, kStreamRain + 6, i)) *
                  (0.82f + 0.18f * sc.clk.wave(kp, rnd(sc.seed, kStreamRain + 7, i)));
        s.p0 = 0.45f;
        s.p1 = 0.35f;
        sc.sprites.push_back(s);
    }
    // Diagonal anime rain streaks in two parallax layers.
    constexpr float kAngle = 1.38f; // steep fall slanted slightly left
    const float cs = std::cos(kAngle);
    const float sn = std::sin(kAngle);
    for (uint32_t i = 0; i < 84; ++i) {
        const float z = rnd(sc.seed, kStreamRain + 8, i); // 0 far .. 1 near
        const int cycles = 36 + static_cast<int>(z * 28.0f);
        const float fall = sc.clk.cyc(cycles, rnd(sc.seed, kStreamRain + 9, i));
        Sprite s;
        s.type = Sprite::Type::Streak;
        s.ext = std::max(4.5f, hf * mixf(0.040f, 0.092f, z));
        const float x0 = -0.10f + 1.35f * rnd(sc.seed, kStreamRain + 10, i);
        s.cx = (x0 - 0.22f * fall) * wf;
        s.cy = (-0.12f + 1.24f * fall) * hf;
        s.p0 = cs;
        s.p1 = sn;
        s.p2 = std::max(0.85f, hf * mixf(0.0026f, 0.0048f, z));
        s.col = mix(V3{0.62f, 0.82f, 0.98f}, V3{0.88f, 0.96f, 1.00f}, z);
        s.alpha = mixf(0.28f, 0.62f, z);
        sc.sprites.push_back(s);
    }
}

void row_rain(const Scene& sc, int y, float* row) {
    const float v = row_v(sc, y);
    const float hf = static_cast<float>(sc.h);
    constexpr std::array<Stop, 4> kSky = {{
        {0.00f, {0.035f, 0.060f, 0.130f}},
        {0.45f, {0.075f, 0.125f, 0.225f}},
        {0.78f, {0.110f, 0.175f, 0.280f}},
        {1.00f, {0.070f, 0.115f, 0.195f}},
    }};
    const V3 sky = ramp(kSky, v);
    constexpr V3 kBldg{0.030f, 0.050f, 0.105f};
    for (int x = 0; x < sc.w; ++x) {
        V3 c = sky;
        const float top = sc.cols[static_cast<size_t>(x)];
        const float cov = saturate((v - top) * hf * 0.6f + 0.5f);
        if (cov > 0.0f) {
            c = mix(c, kBldg, cov * 0.85f);
        }
        put(row, x, c);
    }
}

// ---- trails (interactive neon ribbons) -------------------------------------

constexpr uint32_t kStreamTrails = 0x900;

void prepare_trails(Scene& sc) {
    const size_t w = static_cast<size_t>(sc.w);
    sc.cols.assign(w * 2, 0.0f);
    const float p1 = sc.clk.cyc(2, rnd(sc.seed, kStreamTrails, 0));
    const float p2 = sc.clk.cyc(-3, rnd(sc.seed, kStreamTrails + 1, 0));
    for (int x = 0; x < sc.w; ++x) {
        const float ax = column_ax(sc, x);
        sc.cols[static_cast<size_t>(x)] = 0.34f + 0.10f * std::sin(kTau * (0.45f * ax + p1));
        sc.cols[w + static_cast<size_t>(x)] = 0.66f + 0.09f * std::sin(kTau * (0.62f * ax + p2));
    }
}

void row_trails(const Scene& sc, int y, float* row) {
    const float v = row_v(sc, y);
    const size_t w = static_cast<size_t>(sc.w);
    const float inv_w = 1.0f / static_cast<float>(sc.w);
    constexpr std::array<Stop, 3> kBase = {{
        {0.00f, {0.028f, 0.035f, 0.115f}},
        {0.55f, {0.068f, 0.042f, 0.185f}},
        {1.00f, {0.032f, 0.095f, 0.185f}},
    }};
    constexpr std::array<Stop, 4> kTrailRamp = {{
        {0.00f, {0.88f, 1.00f, 1.00f}}, // fresh: white-cyan
        {0.32f, {0.10f, 0.86f, 1.00f}}, // electric cyan
        {0.68f, {1.00f, 0.22f, 0.72f}}, // hot magenta
        {1.00f, {0.38f, 0.14f, 0.90f}}, // deep violet
    }};
    const V3 bg_row = ramp(kBase, v);
    const MotionState* m = sc.motion != nullptr && sc.motion->ready() ? sc.motion : nullptr;
    for (int x = 0; x < sc.w; ++x) {
        const float px = (static_cast<float>(x) + 0.5f) * inv_w;
        // Subtle ambient neon ribbons keep the scene alive even when still.
        const float d1 = v - sc.cols[static_cast<size_t>(x)];
        const float d2 = v - sc.cols[w + static_cast<size_t>(x)];
        V3 c = bg_row + V3{0.08f, 0.42f, 0.60f} * (bell(d1 * (1.0f / 0.11f)) * 0.28f) +
               V3{0.58f, 0.14f, 0.48f} * (bell(d2 * (1.0f / 0.12f)) * 0.24f);
        if (m != nullptr) {
            const float inten = m->sample(m->field_a, px, v);
            if (inten > 0.005f) {
                const float age = saturate(m->sample(m->field_b, px, v));
                const V3 tc = ramp(kTrailRamp, age);
                const float glow = inten / (0.85f + 0.65f * inten);
                // Soft shoulder keeps bright trails saturated rather than clipping to white.
                c.r = (c.r + tc.r * glow) / (1.0f + 0.28f * glow);
                c.g = (c.g + tc.g * glow) / (1.0f + 0.28f * glow);
                c.b = (c.b + tc.b * glow) / (1.0f + 0.28f * glow);
            }
        }
        put(row, x, c);
    }
}

// ---- echo (interactive anime silhouette afterimages) -----------------------

constexpr uint32_t kStreamEcho = 0x950;

void prepare_echo(Scene& sc) {
    sc.s0 = sc.clk.cyc(2, rnd(sc.seed, kStreamEcho, 0));
    sc.s1 = 0.5f + 0.5f * sc.clk.wave(4);
}

void row_echo(const Scene& sc, int y, float* row) {
    const float v = row_v(sc, y);
    const float inv_w = 1.0f / static_cast<float>(sc.w);
    constexpr std::array<Stop, 3> kStudio = {{
        {0.00f, {0.055f, 0.042f, 0.135f}},
        {0.55f, {0.110f, 0.062f, 0.220f}},
        {1.00f, {0.165f, 0.070f, 0.205f}},
    }};
    const V3 base_v = ramp(kStudio, v);
    const MotionState* m = sc.motion != nullptr && sc.motion->ready() ? sc.motion : nullptr;
    for (int x = 0; x < sc.w; ++x) {
        const float px = (static_cast<float>(x) + 0.5f) * inv_w;
        const float dx = (px - 0.5f) * sc.aspect;
        const float dy = v - 0.48f;
        // Soft graphic studio spotlight + slowly drifting diagonal bands.
        const float spot = 1.0f / (1.0f + (dx * dx + dy * dy) * 3.2f);
        const float band = 0.5f + 0.5f * std::sin(kTau * (px * 1.4f + v * 0.75f + sc.s0));
        V3 c = base_v + V3{0.24f, 0.12f, 0.34f} * (spot * (0.45f + 0.18f * sc.s1)) +
               V3{0.07f, 0.04f, 0.12f} * (band * 0.35f);
        if (m != nullptr) {
            V3 ec;
            float ea = 0.0f;
            m->sample_echo_rgba(px, v, ec, ea);
            if (ea > 0.004f) {
                const float inv = 1.0f - saturate(ea);
                c = {ec.r + c.r * inv, ec.g + c.g * inv, ec.b + c.b * inv};
            }
        }
        put(row, x, c);
    }
}

// ---- ripples (interactive 2D water wave tank) ------------------------------

constexpr uint32_t kStreamRipples = 0x9a0;

void prepare_ripples(Scene& sc) {
    sc.s0 = rnd(sc.seed, kStreamRipples, 0) * 8.0f;
    sc.s1 = sc.clk.cyc(8); // ambient ripple wave phase for static / render()
    sc.s2 = sc.clk.cyc(1);
}

void row_ripples(const Scene& sc, int y, float* row) {
    const float v = row_v(sc, y);
    const float inv_w = 1.0f / static_cast<float>(sc.w);
    constexpr std::array<Stop, 3> kWater = {{
        {0.00f, {0.025f, 0.095f, 0.185f}},
        {0.55f, {0.045f, 0.205f, 0.310f}},
        {1.00f, {0.075f, 0.295f, 0.380f}},
    }};
    const V3 water = ramp(kWater, v);
    const MotionState* m = sc.motion != nullptr && sc.motion->ready() ? sc.motion : nullptr;
    const float step_x = m != nullptr ? (1.0f / static_cast<float>(std::max(1, m->w))) : 0.01f;
    const float step_y = m != nullptr ? (1.0f / static_cast<float>(std::max(1, m->h))) : 0.01f;
    const float shift = 8.0f * sc.s2 + sc.s0;

    for (int x = 0; x < sc.w; ++x) {
        const float px = (static_cast<float>(x) + 0.5f) * inv_w;
        const float ax = px * sc.aspect;
        const float caust = sc.noise->fbm2(ax * 1.6f + shift, v * 2.2f + 3.0f, 8);
        V3 c = water + V3{0.05f, 0.14f, 0.17f} * smoothstep(0.42f, 0.78f, caust);
        // Moonlit glow pool in the upper-right water.
        const float mx = (px - 0.72f) * sc.aspect;
        const float my = v - 0.24f;
        c = c + V3{0.24f, 0.44f, 0.56f} * (0.45f / (1.0f + (mx * mx + my * my) * 6.0f));

        float gx = 0.0f;
        float gy = 0.0f;
        float h_val = 0.0f;
        if (m != nullptr) {
            h_val = m->sample(m->wave_cur, px, v);
            gx = (m->sample(m->wave_cur, px + step_x, v) - m->sample(m->wave_cur, px - step_x, v)) * 1.8f;
            gy = (m->sample(m->wave_cur, px, v + step_y) - m->sample(m->wave_cur, px, v - step_y)) * 1.8f;
        } else {
            // Deterministic gentle rings when rendered statically (--image / tests).
            const float r1 = std::hypot((px - 0.30f) * sc.aspect, v - 0.55f);
            const float r2 = std::hypot((px - 0.74f) * sc.aspect, v - 0.42f);
            const float w1 = std::sin(r1 * 26.0f - kTau * sc.s1) * std::exp(-r1 * 2.6f);
            const float w2 = std::sin(r2 * 22.0f - kTau * sc.s1 * 1.0f) * std::exp(-r2 * 2.4f);
            h_val = (w1 + w2) * 0.45f;
            gx = (std::cos(r1 * 26.0f - kTau * sc.s1) * std::exp(-r1 * 2.6f) +
                  std::cos(r2 * 22.0f - kTau * sc.s1) * std::exp(-r2 * 2.4f)) * 0.55f;
            gy = -gx * 0.5f;
        }
        const float lit = gx * 0.72f - gy * 0.72f;
        const float spec = saturate(lit);
        const float ring_glow = spec * spec;
        const float trough = saturate(-lit);
        c = c * (1.0f - trough * 0.28f) + V3{0.18f, 0.58f, 0.72f} * saturate(h_val * 0.65f) +
            V3{0.78f, 0.96f, 1.00f} * (ring_glow * 0.92f);
        put(row, x, c);
    }
}

// ---- ink (interactive sumi-e calligraphy wash on warm paper) ---------------

constexpr uint32_t kStreamInk = 0x9f0;

void prepare_ink(Scene& sc) {
    const size_t w = static_cast<size_t>(sc.w);
    sc.cols.assign(w, 0.80f);
    const float q1 = rnd(sc.seed, kStreamInk, 0);
    const float q2 = rnd(sc.seed, kStreamInk, 1);
    const float drift = sc.clk.cyc(1);
    for (int x = 0; x < sc.w; ++x) {
        const float ax = column_ax(sc, x);
        sc.cols[static_cast<size_t>(x)] = 0.79f + 0.055f * std::sin(kTau * (0.42f * ax + q1 + drift)) +
                                          0.022f * std::sin(kTau * (1.35f * ax + q2));
    }
    sc.s0 = rnd(sc.seed, kStreamInk + 2, 0) * 16.0f;
}

void row_ink(const Scene& sc, int y, float* row) {
    const float v = row_v(sc, y);
    const float hf = static_cast<float>(sc.h);
    const float inv_w = 1.0f / static_cast<float>(sc.w);
    // Warm handmade washi parchment paper.
    const V3 paper = mix(V3{0.945f, 0.918f, 0.862f}, V3{0.900f, 0.858f, 0.785f}, v);
    constexpr V3 kSumi{0.105f, 0.120f, 0.175f};
    constexpr V3 kMist{0.620f, 0.640f, 0.675f};
    constexpr V3 kVermilion{0.835f, 0.220f, 0.175f};
    const MotionState* m = sc.motion != nullptr && sc.motion->ready() ? sc.motion : nullptr;

    for (int x = 0; x < sc.w; ++x) {
        const float px = (static_cast<float>(x) + 0.5f) * inv_w;
        const float grain = sc.noise->fbm2(px * sc.aspect * 2.4f + sc.s0, v * 3.0f, 16);
        V3 c = paper * (0.965f + 0.055f * grain);
        // Soft pale vermilion sun seal in the upper right.
        const float sx = (px - 0.78f) * sc.aspect;
        const float sy = v - 0.22f;
        const float sun = saturate((0.088f - std::hypot(sx, sy)) * hf + 0.5f);
        if (sun > 0.0f) {
            c = mix(c, kVermilion, sun * 0.52f);
        }
        // Subtle distant ink-wash hills along the bottom.
        const float ridge = sc.cols[static_cast<size_t>(x)];
        const float hill = saturate((v - ridge) * hf * 0.45f + 0.5f);
        if (hill > 0.0f) {
            const float fade = smoothstep(0.0f, 0.14f, v - ridge);
            c = mix(c, mix(kMist, paper, fade * 0.45f), hill * 0.55f);
        }
        if (m != nullptr) {
            const float ink = m->sample(m->field_a, px, v);
            const float red = m->sample(m->field_b, px, v);
            if (ink > 0.01f) {
                const float wash = saturate(ink / (0.60f + ink));
                const float wet_rim = smoothstep(0.06f, 0.30f, ink) * (1.0f - smoothstep(0.40f, 0.80f, ink));
                const V3 ink_col = mix(V3{0.34f, 0.39f, 0.45f}, kSumi, smoothstep(0.16f, 0.65f, ink));
                c = mix(c, ink_col, wash * 0.92f) - V3{0.05f, 0.05f, 0.05f} * (wet_rim * 0.35f);
            }
            if (red > 0.03f) {
                // Keep vermilion as a delicate calligraphic accent, never covering deep sumi.
                const float r_wash = saturate(red / (0.85f + red)) * (1.0f - smoothstep(0.25f, 0.85f, ink) * 0.70f);
                c = mix(c, kVermilion, r_wash * 0.55f);
            }
        }
        put(row, x, c);
    }
}

// ---- fireflies (interactive glowing swarm) ---------------------------------

constexpr uint32_t kStreamFireflies = 0xa40;

void prepare_fireflies(Scene& sc) {
    const float wf = static_cast<float>(sc.w);
    const float hf = static_cast<float>(sc.h);
    const size_t w = static_cast<size_t>(sc.w);
    sc.cols.assign(w, 0.85f);
    const float q1 = rnd(sc.seed, kStreamFireflies, 0);
    const float q2 = rnd(sc.seed, kStreamFireflies, 1);
    for (int x = 0; x < sc.w; ++x) {
        const float ax = column_ax(sc, x);
        sc.cols[static_cast<size_t>(x)] = 0.82f + 0.050f * std::sin(kTau * (0.58f * ax + q1)) +
                                          0.024f * std::sin(kTau * (1.95f * ax + q2));
    }
    constexpr V3 kFlyCols[3] = {
        {1.00f, 0.94f, 0.42f}, {0.68f, 1.00f, 0.48f}, {0.42f, 0.96f, 0.88f}};
    // Ambient fireflies drifting gently across the forest night.
    for (uint32_t i = 0; i < 36; ++i) {
        const float z = rnd(sc.seed, kStreamFireflies + 2, i);
        Sprite s;
        s.type = Sprite::Type::Disc;
        s.ext = std::max(2.2f, hf * mixf(0.012f, 0.032f, z * z));
        const int kx = (i % 2 == 0 ? 1 : -1) * (1 + static_cast<int>(z * 1.99f));
        s.cx = wrap_x(sc, rnd(sc.seed, kStreamFireflies + 3, i), kx, s.ext);
        const int ky = 3 + static_cast<int>(rnd(sc.seed, kStreamFireflies + 4, i) * 5.0f);
        s.cy = hf * mixf(0.10f, 0.86f, rnd(sc.seed, kStreamFireflies + 5, i)) +
               hf * 0.055f * sc.clk.wave(ky, rnd(sc.seed, kStreamFireflies + 6, i));
        s.col = kFlyCols[static_cast<size_t>(i % 3U)];
        const int kp = 10 + static_cast<int>(rnd(sc.seed, kStreamFireflies + 7, i) * 18.0f);
        const float pulse = 0.45f + 0.55f * (0.5f + 0.5f * sc.clk.wave(kp, rnd(sc.seed, kStreamFireflies + 8, i)));
        s.alpha = mixf(0.48f, 0.92f, z) * pulse;
        s.p0 = 0.72f;
        s.p1 = 0.0f;
        sc.sprites.push_back(s);
    }
    // Live interactive particles spawned and swirled by movement.
    if (sc.motion != nullptr && sc.motion->ready()) {
        for (const MotionParticle& p : sc.motion->particles) {
            const float t = saturate(p.age / std::max(p.life, 0.05f));
            const float fade = smoothstep(0.0f, 0.12f, t) * (1.0f - smoothstep(0.55f, 1.0f, t));
            if (fade <= 0.01f) {
                continue;
            }
            const V3 col = kFlyCols[static_cast<size_t>(p.variant % 3U)];
            Sprite halo;
            halo.type = Sprite::Type::Disc;
            halo.cx = p.x * wf;
            halo.cy = p.y * hf;
            halo.ext = std::max(2.5f, hf * p.size * (0.85f + 0.35f * (1.0f - t)));
            halo.col = col;
            halo.alpha = 0.85f * fade;
            halo.p0 = 0.78f;
            halo.p1 = 0.0f;
            sc.sprites.push_back(halo);

            Sprite core;
            core.type = Sprite::Type::Star;
            core.cx = halo.cx;
            core.cy = halo.cy;
            core.ext = std::max(1.5f, halo.ext * 0.42f);
            core.col = {1.0f, 1.0f, 0.92f};
            core.alpha = 0.90f * fade;
            core.p0 = 0.35f;
            sc.sprites.push_back(core);
        }
    }
}

void row_fireflies(const Scene& sc, int y, float* row) {
    const float v = row_v(sc, y);
    const float hf = static_cast<float>(sc.h);
    const float inv_w = 1.0f / static_cast<float>(sc.w);
    constexpr std::array<Stop, 3> kForest = {{
        {0.00f, {0.020f, 0.045f, 0.110f}},
        {0.58f, {0.045f, 0.135f, 0.175f}},
        {1.00f, {0.065f, 0.205f, 0.165f}},
    }};
    const V3 bg = ramp(kForest, v);
    const MotionState* m = sc.motion != nullptr && sc.motion->ready() ? sc.motion : nullptr;
    for (int x = 0; x < sc.w; ++x) {
        const float px = (static_cast<float>(x) + 0.5f) * inv_w;
        V3 c = bg;
        if (m != nullptr) {
            const float wake = m->sample(m->field_a, px, v);
            if (wake > 0.01f) {
                const float g = wake / (1.0f + 0.6f * wake);
                c = c + V3{0.42f, 0.64f, 0.28f} * (g * 0.55f);
            }
        }
        const float ridge = sc.cols[static_cast<size_t>(x)];
        const float cov = saturate((v - ridge) * hf * 0.8f + 0.5f);
        if (cov > 0.0f) {
            c = mix(c, V3{0.015f, 0.045f, 0.055f}, cov * 0.88f);
        }
        put(row, x, c);
    }
}

// ---- aura (interactive anime spirit flame / ki) ----------------------------

constexpr uint32_t kStreamAura = 0xa90;

void prepare_aura(Scene& sc) {
    const float wf = static_cast<float>(sc.w);
    const float hf = static_cast<float>(sc.h);
    sc.s0 = rnd(sc.seed, kStreamAura, 0) * 8.0f;
    sc.s1 = sc.clk.cyc(1);
    sc.s2 = sc.motion != nullptr && sc.motion->ready() ? sc.motion->activity : 0.0f;
    if (sc.motion != nullptr && sc.motion->ready()) {
        for (const MotionParticle& p : sc.motion->particles) {
            const float t = saturate(p.age / std::max(p.life, 0.05f));
            const float fade = smoothstep(0.0f, 0.10f, t) * (1.0f - smoothstep(0.45f, 1.0f, t));
            if (fade <= 0.01f) {
                continue;
            }
            Sprite s;
            s.type = Sprite::Type::Streak;
            s.cx = p.x * wf;
            s.cy = p.y * hf;
            s.ext = std::max(3.5f, hf * p.size * (1.0f + 0.6f * sc.s2));
            s.p0 = 0.0f;
            s.p1 = 1.0f; // rising vertically
            s.p2 = std::max(1.0f, hf * 0.0055f);
            s.col = p.variant != 0 ? V3{1.00f, 0.88f, 0.36f} : V3{0.38f, 0.92f, 1.00f};
            s.alpha = 0.85f * fade;
            sc.sprites.push_back(s);
        }
    }
}

void row_aura(const Scene& sc, int y, float* row) {
    const float v = row_v(sc, y);
    const float inv_w = 1.0f / static_cast<float>(sc.w);
    constexpr std::array<Stop, 3> kCosmos = {{
        {0.00f, {0.025f, 0.028f, 0.105f}},
        {0.58f, {0.060f, 0.045f, 0.185f}},
        {1.00f, {0.105f, 0.065f, 0.245f}},
    }};
    const V3 base = ramp(kCosmos, v);
    const MotionState* m = sc.motion != nullptr && sc.motion->ready() ? sc.motion : nullptr;
    // NoiseTable is periodic in y with period kNoiseN (64).
    const float shift = static_cast<float>(kNoiseN) * sc.s1 + sc.s0;
    for (int x = 0; x < sc.w; ++x) {
        const float px = (static_cast<float>(x) + 0.5f) * inv_w;
        const float shimmer = sc.noise->fbm2(px * sc.aspect * 2.2f + sc.s0, v * 2.5f + shift, 8);
        V3 c = base + V3{0.06f, 0.14f, 0.28f} * (shimmer * (0.28f + 0.25f * sc.s2));
        if (m != nullptr) {
            const float e = m->sample(m->field_a, px, v);
            const float heat = saturate(m->sample(m->field_b, px, v));
            if (e > 0.008f) {
                // Modulate rising energy with smooth noise so flames lick upward cleanly.
                const float tongue = 0.68f + 0.52f * shimmer;
                const float fl = (e * tongue) / (0.95f + 0.75f * e * tongue);
                // Calm aura: royal blue -> electric cyan; fast movement ignites vibrant gold ki.
                const V3 cool = mix(V3{0.10f, 0.34f, 0.96f}, V3{0.18f, 0.90f, 1.00f}, saturate(fl * 1.15f));
                const V3 hot = mix(V3{1.00f, 0.58f, 0.12f}, V3{1.00f, 0.94f, 0.45f}, saturate(fl * 1.15f));
                const V3 flame = mix(cool, hot, smoothstep(0.22f, 0.82f, heat));
                c.r = (c.r + flame.r * fl) / (1.0f + 0.35f * fl);
                c.g = (c.g + flame.g * fl) / (1.0f + 0.35f * fl);
                c.b = (c.b + flame.b * fl) / (1.0f + 0.35f * fl);
            }
        } else {
            // Static / --image fallback: subtle vertical spirit flame glow around centre.
            const float dx = (px - 0.5f) * sc.aspect;
            const float glow = bell(dx * (1.0f / 0.28f)) * smoothstep(0.05f, 0.85f, v);
            c = c + V3{0.18f, 0.65f, 0.98f} * (glow * (0.35f + 0.35f * shimmer));
        }
        put(row, x, c);
    }
}

// Draws the part of every sprite that falls on row y, in list order.
void sprites_row(const Scene& sc, int y, float* row) {
    const float fy = static_cast<float>(y) + 0.5f;
    for (const Sprite& s : sc.sprites) {
        const float dy = fy - s.cy;
        if (dy < -s.ext || dy > s.ext) {
            continue;
        }
        const int x_lo = std::max(0, static_cast<int>(std::floor(s.cx - s.ext)));
        const int x_hi = std::min(sc.w - 1, static_cast<int>(std::ceil(s.cx + s.ext)));
        const float inv = 1.0f / s.ext;
        switch (s.type) {
        case Sprite::Type::Disc:
            draw_disc_row(s, dy, inv, x_lo, x_hi, row);
            break;
        case Sprite::Type::Star:
            draw_star_row(s, dy, inv, x_lo, x_hi, row);
            break;
        case Sprite::Type::Puff:
            draw_puff_row(s, dy, fy, x_lo, x_hi, row);
            break;
        case Sprite::Type::Petal:
            draw_petal_row(s, dy, inv, x_lo, x_hi, row);
            break;
        case Sprite::Type::Streak:
            draw_streak_row(s, dy, inv, x_lo, x_hi, row);
            break;
        }
    }
}

// ---- preset dispatch -------------------------------------------------------

// What one preset consists of. Keeping the three hooks in one table means a new
// preset cannot be prepared by one function and shaded by another.
struct PresetOps {
    void (*prepare)(Scene& sc) = nullptr;                       // once per frame
    void (*row)(const Scene& sc, int y, float* row) = nullptr;  // background of one row
    void (*post)(const Scene& sc, int y, float* row) = nullptr; // optional, drawn over the sprites
};

// An unknown preset value has no hooks: nothing is prepared or shaded.
PresetOps preset_ops(BackdropPreset preset) {
    switch (preset) {
    case BackdropPreset::Aurora:
        return {prepare_aurora, row_aurora, nullptr};
    case BackdropPreset::Sunset:
        return {prepare_sunset, row_sunset, nullptr};
    case BackdropPreset::Sakura:
        return {prepare_sakura, row_sakura, nullptr};
    case BackdropPreset::Starfield:
        return {prepare_starfield, row_starfield, nullptr};
    case BackdropPreset::Speedlines:
        return {prepare_speedlines, row_speedlines, nullptr};
    case BackdropPreset::Bokeh:
        return {prepare_bokeh, row_bokeh, nullptr};
    case BackdropPreset::Sky:
        return {prepare_sky, row_sky, post_sky}; // the hills go over the clouds
    case BackdropPreset::Neon:
        return {prepare_neon, row_neon, nullptr};
    case BackdropPreset::Rain:
        return {prepare_rain, row_rain, nullptr};
    case BackdropPreset::Trails:
        return {prepare_trails, row_trails, nullptr};
    case BackdropPreset::Echo:
        return {prepare_echo, row_echo, nullptr};
    case BackdropPreset::Ripples:
        return {prepare_ripples, row_ripples, nullptr};
    case BackdropPreset::Ink:
        return {prepare_ink, row_ink, nullptr};
    case BackdropPreset::Fireflies:
        return {prepare_fireflies, row_fireflies, nullptr};
    case BackdropPreset::Aura:
        return {prepare_aura, row_aura, nullptr};
    }
    return {};
}

void prepare_scene(Scene& sc) {
    sc.cols.clear();
    sc.sprites.clear();
    sc.s0 = sc.s1 = sc.s2 = 0.0f;
    if (const PresetOps ops = preset_ops(sc.preset); ops.prepare != nullptr) {
        ops.prepare(sc);
    }
}

// Renders the prepared scene into an sc.w x sc.h RGB8 buffer (stride = w * 3).
void render_scene(const Scene& sc, uint8_t* out, int threads) {
    const PresetOps ops = preset_ops(sc.preset);
    const size_t row_floats = static_cast<size_t>(sc.w) * 3;
    parallel_for(0, sc.h, threads, kHeavyRowGrain, [&](int y_lo, int y_hi) {
        std::vector<float> row(row_floats);
        for (int y = y_lo; y < y_hi; ++y) {
            if (ops.row != nullptr) {
                ops.row(sc, y, row.data());
            }
            if (!sc.sprites.empty()) {
                sprites_row(sc, y, row.data());
            }
            if (ops.post != nullptr) {
                ops.post(sc, y, row.data());
            }
            uint8_t* d = out + static_cast<size_t>(y) * row_floats;
            for (size_t i = 0; i < row_floats; ++i) {
                d[i] = static_cast<uint8_t>(saturate(row[i]) * 255.0f + 0.5f);
            }
        }
    });
}

// -------------------------------------------------------- compositing ------

// Bilinear taps along one axis, half-pixel centres (as resize_bilinear_*).
struct Axis {
    std::vector<int32_t> a;  // first tap; the second is min(a + 1, src - 1)
    std::vector<int32_t> b;
    std::vector<uint16_t> f; // weight of the second tap, 0..256
    bool identity = false;

    void build(int src, int dst) {
        identity = src == dst;
        a.resize(static_cast<size_t>(dst));
        b.resize(static_cast<size_t>(dst));
        f.resize(static_cast<size_t>(dst));
        const double scale = static_cast<double>(src) / static_cast<double>(dst);
        for (int i = 0; i < dst; ++i) {
            double s = (static_cast<double>(i) + 0.5) * scale - 0.5;
            s = std::clamp(s, 0.0, static_cast<double>(src - 1));
            const int i0 = std::min(static_cast<int>(s), src - 1);
            const int frac = static_cast<int>((s - static_cast<double>(i0)) * 256.0 + 0.5);
            a[static_cast<size_t>(i)] = i0;
            b[static_cast<size_t>(i)] = std::min(i0 + 1, src - 1);
            f[static_cast<size_t>(i)] = static_cast<uint16_t>(std::clamp(frac, 0, 256));
        }
    }
};

// Where the backdrop pixels of one frame come from.
struct BgSource {
    enum class Mode { Solid, Image } mode = Mode::Solid;
    Rgb8 color;
    const uint8_t* data = nullptr; // Image: any size, upsampled when smaller than the frame
    int w = 0;
    int h = 0;
    int stride = 0;
};

BgSource image_source(const uint8_t* data, int w, int h, int stride) {
    BgSource bg;
    bg.mode = BgSource::Mode::Image;
    bg.data = data;
    bg.w = w;
    bg.h = h;
    bg.stride = stride;
    return bg;
}

// Copies h rows of w RGB pixels between buffers that do not overlap.
void copy_rows(uint8_t* dst, int dst_stride, const uint8_t* src, int src_stride, int w, int h) {
    const size_t row_bytes = static_cast<size_t>(w) * 3;
    for (int y = 0; y < h; ++y) {
        std::memcpy(dst + static_cast<ptrdiff_t>(y) * dst_stride,
                    src + static_cast<ptrdiff_t>(y) * src_stride, row_bytes);
    }
}

// One upsampled row of a C-channel image. `tmp` holds src_w * C values.
template <int C>
void upsample_row(const uint8_t* src, int src_stride, const Axis& xa, const Axis& ya, int y,
                  int dst_w, int src_w, uint16_t* tmp, uint8_t* out) {
    const uint8_t* top = src + static_cast<ptrdiff_t>(ya.a[static_cast<size_t>(y)]) * src_stride;
    const uint8_t* bot = src + static_cast<ptrdiff_t>(ya.b[static_cast<size_t>(y)]) * src_stride;
    const uint32_t fy = ya.f[static_cast<size_t>(y)];
    const uint32_t gy = 256U - fy;
    const int n = src_w * C;
    for (int i = 0; i < n; ++i) {
        tmp[i] = static_cast<uint16_t>(top[i] * gy + bot[i] * fy); // 8.8 fixed point
    }
    for (int x = 0; x < dst_w; ++x) {
        const uint16_t* p = tmp + static_cast<ptrdiff_t>(xa.a[static_cast<size_t>(x)]) * C;
        const uint16_t* q = tmp + static_cast<ptrdiff_t>(xa.b[static_cast<size_t>(x)]) * C;
        const uint32_t fx = xa.f[static_cast<size_t>(x)];
        const uint32_t gx = 256U - fx;
        for (int c = 0; c < C; ++c) {
            out[x * C + c] = static_cast<uint8_t>((p[c] * gx + q[c] * fx + 32768U) >> 16);
        }
    }
}

// d = (p * a + b * (255 - a)) / 255, rounded; exact at a = 0 and a = 255.
// Most of a frame is pure person or pure backdrop, so the row is handled in
// short blocks and the uniform ones are copied (or left alone when in place).
void blend_row(uint8_t* d, const uint8_t* p, const uint8_t* b, const uint8_t* alpha, int w) {
    constexpr int kBlock = 32;
    for (int x0 = 0; x0 < w; x0 += kBlock) {
        const int n = std::min(kBlock, w - x0);
        uint8_t lo = 255;
        uint8_t hi = 0;
        for (int i = 0; i < n; ++i) {
            lo = std::min(lo, alpha[x0 + i]);
            hi = std::max(hi, alpha[x0 + i]);
        }
        uint8_t* dd = d + x0 * 3;
        const uint8_t* pp = p + x0 * 3;
        const uint8_t* bb = b + x0 * 3;
        if (lo == 255) {
            if (dd != pp) {
                std::memcpy(dd, pp, static_cast<size_t>(n) * 3);
            }
            continue;
        }
        if (hi == 0) {
            if (dd != bb) {
                std::memcpy(dd, bb, static_cast<size_t>(n) * 3);
            }
            continue;
        }
        for (int i = 0; i < n; ++i) {
            const uint32_t a = alpha[x0 + i];
            const uint32_t ia = 255U - a;
            for (int c = 0; c < 3; ++c) {
                const uint32_t v = pp[i * 3 + c] * a + bb[i * 3 + c] * ia + 128U;
                dd[i * 3 + c] = static_cast<uint8_t>((v + (v >> 8)) >> 8);
            }
        }
    }
}

// The shared output loop. `mask` null = alpha 0 everywhere (backdrop only; then
// `person` is not read and may be null).
void paint_rows(uint8_t* dst, int dst_stride, const uint8_t* person, int person_stride, int w, int h,
                const BgSource& bg, const MaskView* mask, int threads) {
    // "direct" = already at frame size, rows are used in place; "scaled" = rows
    // are upsampled into a per-task buffer.
    Axis bx;
    Axis by;
    const bool bg_image = bg.mode == BgSource::Mode::Image;
    const bool bg_direct = bg_image && bg.w == w && bg.h == h;
    const bool bg_scaled = bg_image && !bg_direct;
    if (bg_scaled) {
        bx.build(bg.w, w);
        by.build(bg.h, h);
    }
    Axis mx;
    Axis my;
    const bool mask_direct = mask != nullptr && mask->width == w && mask->height == h;
    const bool mask_scaled = mask != nullptr && !mask_direct;
    if (mask_scaled) {
        mx.build(mask->width, w);
        my.build(mask->height, h);
    }
    const size_t row_bytes = static_cast<size_t>(w) * 3;

    parallel_for(0, h, threads, kRowGrain, [&](int y_lo, int y_hi) {
        std::vector<uint8_t> bg_row;
        std::vector<uint8_t> alpha_row;
        std::vector<uint16_t> tmp;
        if (!bg_direct) {
            bg_row.resize(row_bytes);
            if (!bg_image) {
                for (int x = 0; x < w; ++x) {
                    bg_row[static_cast<size_t>(x) * 3] = bg.color.c0;
                    bg_row[static_cast<size_t>(x) * 3 + 1] = bg.color.c1;
                    bg_row[static_cast<size_t>(x) * 3 + 2] = bg.color.c2;
                }
            }
        }
        if (mask_scaled) {
            alpha_row.resize(static_cast<size_t>(w));
        }
        // One scratch row serves both upsamplers.
        size_t tmp_n = 0;
        if (bg_scaled) {
            tmp_n = static_cast<size_t>(bg.w) * 3;
        }
        if (mask_scaled) {
            tmp_n = std::max(tmp_n, static_cast<size_t>(mask->width));
        }
        tmp.resize(tmp_n);

        for (int y = y_lo; y < y_hi; ++y) {
            uint8_t* d = dst + static_cast<ptrdiff_t>(y) * dst_stride;
            const uint8_t* alpha = nullptr;
            if (mask != nullptr) {
                if (mask_direct) {
                    alpha = mask->data + static_cast<ptrdiff_t>(y) * mask->stride;
                } else {
                    upsample_row<1>(mask->data, mask->stride, mx, my, y, w, mask->width, tmp.data(),
                                    alpha_row.data());
                    alpha = alpha_row.data();
                }
                // Rows that are all person need no backdrop at all.
                const uint8_t* end = alpha + w;
                if (std::find_if(alpha, end, [](uint8_t a) { return a != 255; }) == end) {
                    const uint8_t* p = person + static_cast<ptrdiff_t>(y) * person_stride;
                    if (p != d) {
                        std::memcpy(d, p, row_bytes);
                    }
                    continue;
                }
            }
            const uint8_t* b = bg_row.data();
            if (bg_direct) {
                b = bg.data + static_cast<ptrdiff_t>(y) * bg.stride;
            } else if (bg_scaled) {
                upsample_row<3>(bg.data, bg.stride, bx, by, y, w, bg.w, tmp.data(), bg_row.data());
            }
            if (alpha == nullptr) {
                if (b != d) {
                    std::memcpy(d, b, row_bytes);
                }
                continue;
            }
            blend_row(d, person + static_cast<ptrdiff_t>(y) * person_stride, b, alpha, w);
        }
    });
}

// Edge-replicated box blur of a tightly packed w x h 8-bit image, rows then
// columns, by running sums. `horiz` (the intermediate) and `out` each hold
// w * h bytes and must not overlap each other or `src`.
void box_blur_gray(const uint8_t* src, uint8_t* horiz, uint8_t* out, int w, int h, int r) {
    const size_t row = static_cast<size_t>(w);
    const uint32_t win = static_cast<uint32_t>(2 * r + 1);
    for (int y = 0; y < h; ++y) {
        const uint8_t* s = src + static_cast<size_t>(y) * row;
        uint8_t* d = horiz + static_cast<size_t>(y) * row;
        uint32_t sum = 0;
        for (int k = -r; k <= r; ++k) {
            sum += s[std::clamp(k, 0, w - 1)];
        }
        for (int x = 0; x < w; ++x) {
            d[x] = static_cast<uint8_t>((sum + win / 2) / win);
            sum += s[std::min(x + r + 1, w - 1)];
            sum -= s[std::max(x - r, 0)];
        }
    }
    std::vector<uint32_t> sums(row, 0U);
    for (int k = -r; k <= r; ++k) {
        const uint8_t* s = horiz + static_cast<size_t>(std::clamp(k, 0, h - 1)) * row;
        for (int x = 0; x < w; ++x) {
            sums[static_cast<size_t>(x)] += s[x];
        }
    }
    for (int y = 0; y < h; ++y) {
        uint8_t* d = out + static_cast<size_t>(y) * row;
        const uint8_t* add = horiz + static_cast<size_t>(std::min(y + r + 1, h - 1)) * row;
        const uint8_t* sub = horiz + static_cast<size_t>(std::max(y - r, 0)) * row;
        for (int x = 0; x < w; ++x) {
            d[x] = static_cast<uint8_t>((sums[static_cast<size_t>(x)] + win / 2) / win);
            sums[static_cast<size_t>(x)] += add[x];
            sums[static_cast<size_t>(x)] -= sub[x];
        }
    }
}

// Light wrap on a tightly packed w x h alpha image, in place: alpha is lowered
// by `wrap` (0..1] times the distance of its blurred neighbourhood from 255.
void apply_light_wrap(std::vector<uint8_t>& alpha, int w, int h, float wrap, float wrap_radius,
                      std::vector<uint8_t>& scratch) {
    constexpr float kMaxWrapRadius = 0.25f;
    constexpr float kDefaultWrapRadius = 0.02f; // as CompositeOptions::wrap_radius
    const float rad =
        std::isfinite(wrap_radius) ? std::clamp(wrap_radius, 0.0f, kMaxWrapRadius) : kDefaultWrapRadius;
    const int r = std::max(1, static_cast<int>(std::lround(rad * static_cast<float>(h))));
    const size_t n = alpha.size();
    scratch.resize(n * 2);
    uint8_t* horiz = scratch.data();
    uint8_t* blurred = scratch.data() + n;
    box_blur_gray(alpha.data(), horiz, blurred, w, h, r);
    // Deep inside the person the blurred mask is 255 and alpha is unchanged;
    // close to the edge it drops and lets the backdrop through.
    const auto k = static_cast<uint32_t>(wrap * 256.0f + 0.5f);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t keep = 255U * 256U - k * (255U - blurred[i]); // 0..65280
        alpha[i] = static_cast<uint8_t>((alpha[i] * keep + 32640U) / 65280U);
    }
}

// Applies CompositeOptions to the mask at its own resolution. Returns the view
// to composite with: the input itself when the options are the identity,
// otherwise `storage`.
MaskView prepare_mask(const MaskView& mask, const CompositeOptions& opt, std::vector<uint8_t>& storage,
                      std::vector<uint8_t>& scratch) {
    // The levels keep at least this much distance, so the remap never divides by 0.
    constexpr float kMinEdgeGap = 0.02f;
    float lo = std::isfinite(opt.edge_lo) ? std::clamp(opt.edge_lo, 0.0f, 1.0f - kMinEdgeGap) : 0.0f;
    float hi = std::isfinite(opt.edge_hi) ? std::clamp(opt.edge_hi, kMinEdgeGap, 1.0f) : 1.0f;
    if (hi <= lo) {
        hi = std::min(1.0f, lo + kMinEdgeGap);
        lo = std::min(lo, hi - kMinEdgeGap);
    }
    const float wrap = std::isfinite(opt.light_wrap) ? std::clamp(opt.light_wrap, 0.0f, 1.0f) : 0.0f;
    const bool remap = lo > 0.0f || hi < 1.0f;
    if (!remap && wrap <= 0.0f) {
        return mask;
    }
    const int mw = mask.width;
    const int mh = mask.height;
    storage.resize(static_cast<size_t>(mw) * static_cast<size_t>(mh));
    std::array<uint8_t, 256> lut{};
    for (int i = 0; i < 256; ++i) {
        const float a = (static_cast<float>(i) / 255.0f - lo) / (hi - lo);
        lut[static_cast<size_t>(i)] = static_cast<uint8_t>(saturate(a) * 255.0f + 0.5f);
    }
    for (int y = 0; y < mh; ++y) {
        const uint8_t* s = mask.data + static_cast<ptrdiff_t>(y) * mask.stride;
        uint8_t* d = storage.data() + static_cast<size_t>(y) * static_cast<size_t>(mw);
        for (int x = 0; x < mw; ++x) {
            d[x] = lut[s[x]];
        }
    }
    if (wrap > 0.0f) {
        apply_light_wrap(storage, mw, mh, wrap, opt.wrap_radius, scratch);
    }
    return MaskView{storage.data(), mw, mh, mw};
}

// Exact aliasing (in place) is allowed, partial overlap is not.
bool overlap_ok(const uint8_t* dst, int dst_stride, const uint8_t* src, int src_stride, int w, int h) {
    if (src == nullptr || src == dst) {
        return src == nullptr || dst_stride == src_stride;
    }
    const auto extent = [w, h](const uint8_t* p, int stride) {
        return std::pair<const uint8_t*, const uint8_t*>{
            p, p + static_cast<ptrdiff_t>(h - 1) * stride + static_cast<ptrdiff_t>(w) * 3};
    };
    const auto a = extent(dst, dst_stride);
    const auto b = extent(src, src_stride);
    return std::less_equal<>{}(a.second, b.first) || std::less_equal<>{}(b.second, a.first);
}

// ------------------------------------------------------------ cover fit ----

// Tent-filtered resampling weights along one axis for the source interval
// [origin, origin + extent) mapped onto `dst` pixels; the filter widens when
// shrinking, so large photos do not alias.
struct Contrib {
    int first = 0;
    int count = 0;
    size_t offset = 0;
};

void build_contribs(int src, double origin, double extent, int dst, std::vector<Contrib>& spans,
                    std::vector<float>& weights) {
    spans.resize(static_cast<size_t>(dst));
    weights.clear();
    const double scale = extent / static_cast<double>(dst);
    const double support = std::max(1.0, scale);
    for (int i = 0; i < dst; ++i) {
        const double centre = origin + (static_cast<double>(i) + 0.5) * scale;
        const int lo = static_cast<int>(std::floor(centre - support));
        const int hi = static_cast<int>(std::ceil(centre + support));
        Contrib c;
        c.offset = weights.size();
        c.first = -1;
        double total = 0.0;
        for (int s = lo; s <= hi; ++s) {
            const double wgt = 1.0 - std::fabs((static_cast<double>(s) + 0.5 - centre) / support);
            if (wgt <= 0.0) {
                continue;
            }
            const int idx = std::clamp(s, 0, src - 1);
            if (c.first < 0) {
                c.first = idx;
            }
            // Clamped taps collapse onto the edge pixel.
            const int slot = idx - c.first;
            if (slot >= c.count) {
                weights.resize(c.offset + static_cast<size_t>(slot) + 1, 0.0f);
                c.count = slot + 1;
            }
            weights[c.offset + static_cast<size_t>(slot)] += static_cast<float>(wgt);
            total += wgt;
        }
        if (c.first < 0 || total <= 0.0) {
            c.first = std::clamp(static_cast<int>(centre), 0, src - 1);
            c.count = 1;
            weights.resize(c.offset + 1);
            weights[c.offset] = 1.0f;
            total = 1.0;
        }
        for (int k = 0; k < c.count; ++k) {
            weights[c.offset + static_cast<size_t>(k)] /= static_cast<float>(total);
        }
        spans[static_cast<size_t>(i)] = c;
    }
}

void cover_fit(const std::vector<uint8_t>& img, int iw, int ih, std::vector<uint8_t>& out, int w, int h,
               int threads) {
    out.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3);
    // The largest centred region of the image with the frame's aspect ratio.
    const double scale = std::min(static_cast<double>(iw) / w, static_cast<double>(ih) / h);
    const double cw = w * scale;
    const double ch = h * scale;
    std::vector<Contrib> xs;
    std::vector<Contrib> ys;
    std::vector<float> xw;
    std::vector<float> yw;
    build_contribs(iw, (iw - cw) * 0.5, cw, w, xs, xw);
    build_contribs(ih, (ih - ch) * 0.5, ch, h, ys, yw);
    const int row_lo = ys.front().first;
    const int row_hi = ys.back().first + ys.back().count; // exclusive
    const int rows = row_hi - row_lo;
    std::vector<float> mid(static_cast<size_t>(rows) * static_cast<size_t>(w) * 3);
    parallel_for(0, rows, threads, kHeavyRowGrain, [&](int lo, int hi) {
        for (int r = lo; r < hi; ++r) {
            const uint8_t* s = img.data() + static_cast<size_t>(row_lo + r) * static_cast<size_t>(iw) * 3;
            float* d = mid.data() + static_cast<size_t>(r) * static_cast<size_t>(w) * 3;
            for (int x = 0; x < w; ++x) {
                const Contrib& c = xs[static_cast<size_t>(x)];
                float acc[3] = {0.0f, 0.0f, 0.0f};
                for (int k = 0; k < c.count; ++k) {
                    const float wgt = xw[c.offset + static_cast<size_t>(k)];
                    const uint8_t* p = s + static_cast<size_t>(c.first + k) * 3;
                    acc[0] += wgt * p[0];
                    acc[1] += wgt * p[1];
                    acc[2] += wgt * p[2];
                }
                d[x * 3] = acc[0];
                d[x * 3 + 1] = acc[1];
                d[x * 3 + 2] = acc[2];
            }
        }
    });
    parallel_for(0, h, threads, kHeavyRowGrain, [&](int lo, int hi) {
        std::vector<float> acc(static_cast<size_t>(w) * 3);
        for (int y = lo; y < hi; ++y) {
            const Contrib& c = ys[static_cast<size_t>(y)];
            std::fill(acc.begin(), acc.end(), 0.0f);
            for (int k = 0; k < c.count; ++k) {
                const float wgt = yw[c.offset + static_cast<size_t>(k)];
                const float* s = mid.data() + static_cast<size_t>(c.first + k - row_lo) * static_cast<size_t>(w) * 3;
                for (size_t i = 0; i < acc.size(); ++i) {
                    acc[i] += wgt * s[i];
                }
            }
            uint8_t* d = out.data() + static_cast<size_t>(y) * static_cast<size_t>(w) * 3;
            for (size_t i = 0; i < acc.size(); ++i) {
                d[i] = static_cast<uint8_t>(std::clamp(acc[i] + 0.5f, 0.0f, 255.0f));
            }
        }
    });
}

// ------------------------------------------------------------- the blur ----

// Running-sum box blur of `count` lines of `len` 4-float cells; `step` is the
// distance between cells of a line and `line_step` between lines.
void box_blur_lines(const float* src, float* dst, int count, int len, size_t step, size_t line_step,
                    int radius) {
    const float inv = 1.0f / static_cast<float>(2 * radius + 1);
    for (int l = 0; l < count; ++l) {
        const float* s = src + static_cast<size_t>(l) * line_step;
        float* d = dst + static_cast<size_t>(l) * line_step;
        float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = -radius; k <= radius; ++k) {
            const float* p = s + static_cast<size_t>(std::clamp(k, 0, len - 1)) * step;
            for (int c = 0; c < 4; ++c) {
                sum[c] += p[c];
            }
        }
        for (int i = 0; i < len; ++i) {
            float* o = d + static_cast<size_t>(i) * step;
            for (int c = 0; c < 4; ++c) {
                o[c] = sum[c] * inv;
            }
            const float* add = s + static_cast<size_t>(std::min(i + radius + 1, len - 1)) * step;
            const float* sub = s + static_cast<size_t>(std::max(i - radius, 0)) * step;
            for (int c = 0; c < 4; ++c) {
                sum[c] += add[c] - sub[c];
            }
        }
    }
}

// How much the camera cell [x0, x1) x [y0, y1) of a w x h frame counts as
// background: (1 - alpha) at the cell centre, never quite 0 so that a cell deep
// inside the person still has a colour.
float background_weight(const MaskView& mask, int x0, int x1, int y0, int y1, int w, int h) {
    const int mx = std::min(
        static_cast<int>((static_cast<int64_t>(x0 + x1) * mask.width) / (2 * static_cast<int64_t>(w))),
        mask.width - 1);
    const int my = std::min(
        static_cast<int>((static_cast<int64_t>(y0 + y1) * mask.height) / (2 * static_cast<int64_t>(h))),
        mask.height - 1);
    const uint8_t a = mask.data[static_cast<ptrdiff_t>(my) * mask.stride + mx];
    return static_cast<float>(255 - a) * (1.0f / 255.0f) + 1e-3f;
}

} // namespace

// ----------------------------------------------------------- public API ----

std::span<const BackdropInfo> backdrop_registry() {
    return kRegistry;
}

const BackdropInfo* find_backdrop(std::string_view name) {
    for (const BackdropInfo& info : kRegistry) {
        if (info.name == name) {
            return &info;
        }
    }
    return nullptr;
}

std::string backdrop_names() {
    std::string out;
    for (const BackdropInfo& info : kRegistry) {
        if (!out.empty()) {
            out += ", ";
        }
        out += info.name;
    }
    return out;
}

bool parse_hex_color(std::string_view text, Rgb8& out) {
    if (text.empty() || text.front() != '#') {
        return false;
    }
    text.remove_prefix(1);
    if (text.size() != 3 && text.size() != 6) {
        return false;
    }
    int v[6] = {};
    for (size_t i = 0; i < text.size(); ++i) {
        v[i] = hex_digit(text[i]);
        if (v[i] < 0) {
            return false;
        }
    }
    if (text.size() == 3) {
        out = Rgb8{static_cast<uint8_t>(v[0] * 17), static_cast<uint8_t>(v[1] * 17),
                   static_cast<uint8_t>(v[2] * 17)};
    } else {
        out = Rgb8{static_cast<uint8_t>(v[0] * 16 + v[1]), static_cast<uint8_t>(v[2] * 16 + v[3]),
                   static_cast<uint8_t>(v[4] * 16 + v[5])};
    }
    return true;
}

bool parse_backdrop(std::string_view text, BackdropSpec& out, std::string& err) {
    const std::string_view raw = trim(text);
    const std::string lower = to_lower(raw);
    BackdropSpec spec;
    if (lower.empty() || lower == "none" || lower == "off") {
        out = spec;
        return true;
    }
    if (lower.front() == '#') {
        if (!parse_hex_color(lower, spec.color)) {
            err = "invalid backdrop colour '" + std::string(raw) + "' (expected #rrggbb or #rgb)";
            return false;
        }
        spec.kind = BackdropKind::Color;
        out = spec;
        return true;
    }
    if (lower.starts_with(kBlurPrefix)) {
        const char* first = lower.data() + kBlurPrefix.size();
        const char* last = lower.data() + lower.size();
        float strength = 0.0f;
        const auto res = std::from_chars(first, last, strength);
        if (res.ec != std::errc{} || res.ptr != last || !std::isfinite(strength) || strength < kBlurMin ||
            strength > kBlurMax) {
            err = "invalid backdrop blur strength '" + std::string(raw.substr(kBlurPrefix.size())) +
                  "' (expected 0.1..4)";
            return false;
        }
        spec.kind = BackdropKind::Blur;
        spec.blur = strength;
        out = spec;
        return true;
    }
    if (const BackdropInfo* info = find_backdrop(lower)) {
        spec.kind = info->kind;
        spec.preset = info->preset;
        out = spec;
        return true;
    }
    for (const NamedColor& named : kNamedColors) {
        if (named.name == lower) {
            spec.kind = BackdropKind::Color;
            spec.color = named.color;
            out = spec;
            return true;
        }
    }
    if (raw.find('/') != std::string_view::npos || raw.find('.') != std::string_view::npos) {
        spec.kind = BackdropKind::Image;
        spec.path = std::string(raw);
        out = spec;
        return true;
    }
    err = "unknown backdrop '" + std::string(raw) + "' (expected off, " + backdrop_names() +
          ", blur:<n>, #rrggbb or the path of an image)";
    return false;
}

std::string backdrop_to_string(const BackdropSpec& spec) {
    switch (spec.kind) {
    case BackdropKind::None:
        return "none";
    case BackdropKind::Blur: {
        if (spec.blur == 1.0f) {
            return "blur";
        }
        char buf[32];
        std::snprintf(buf, sizeof(buf), "blur:%.3g", static_cast<double>(spec.blur));
        return buf;
    }
    case BackdropKind::Color: {
        char buf[16];
        std::snprintf(buf, sizeof(buf), "#%02x%02x%02x", static_cast<unsigned>(spec.color.c0),
                      static_cast<unsigned>(spec.color.c1), static_cast<unsigned>(spec.color.c2));
        return buf;
    }
    case BackdropKind::Image:
        return spec.path;
    case BackdropKind::Animated:
        for (const BackdropInfo& info : kRegistry) {
            if (info.kind == BackdropKind::Animated && info.preset == spec.preset) {
                return std::string(info.name);
            }
        }
        break;
    }
    return "none";
}

bool composite_over_backdrop(uint8_t* dst, int dst_stride, const uint8_t* person, int person_stride,
                             const uint8_t* backdrop, int backdrop_stride, int w, int h,
                             const MaskView& mask, const CompositeOptions& options, int threads) {
    if (!valid_image(dst, w, h, dst_stride, 3) || !valid_image(person, w, h, person_stride, 3) ||
        !valid_image(backdrop, w, h, backdrop_stride, 3) || !valid_mask(mask) ||
        !overlap_ok(dst, dst_stride, person, person_stride, w, h) ||
        !overlap_ok(dst, dst_stride, backdrop, backdrop_stride, w, h)) {
        return false;
    }
    std::vector<uint8_t> storage;
    std::vector<uint8_t> scratch;
    const MaskView m = prepare_mask(mask, options, storage, scratch);
    const BgSource bg = image_source(backdrop, w, h, backdrop_stride);
    paint_rows(dst, dst_stride, person, person_stride, w, h, bg, &m, threads);
    return true;
}

struct BackdropPainter::Impl {
    BackdropSpec spec;
    uint32_t seed = 0;
    int max_render_height = kDefaultRenderHeight;

    NoiseTable noise;
    bool noise_ready = false;
    MotionState motion;
    Scene scene;
    std::vector<uint8_t> low; // animated / blurred backdrop at reduced size
    int low_w = 0;
    int low_h = 0;

    std::vector<uint8_t> image; // RGB24, tightly packed
    int image_w = 0;
    int image_h = 0;
    std::vector<uint8_t> cover; // the image fitted to the last frame size
    int cover_w = 0;
    int cover_h = 0;

    std::vector<float> cells; // blur: premultiplied RGB + weight per cell
    std::vector<float> cells_tmp;
    std::vector<uint8_t> mask_storage;
    std::vector<uint8_t> mask_scratch;

    void render_animated(int w, int h, double t_seconds, int threads, const MaskView* mask, bool interactive) {
        if (!noise_ready) {
            noise.build(seed);
            noise_ready = true;
        }
        low_h = std::min(h, max_render_height);
        low_w = static_cast<int>(std::lround(static_cast<double>(w) * low_h / h));
        low_w = std::clamp(low_w, 1, w);
        low.resize(static_cast<size_t>(low_w) * static_cast<size_t>(low_h) * 3);
        scene.preset = spec.preset;
        scene.w = low_w;
        scene.h = low_h;
        // The aspect ratio of the frame, not of the rounded canvas, so shapes
        // do not change with the render height.
        scene.aspect = static_cast<float>(w) / static_cast<float>(h);
        scene.seed = seed;
        scene.clk = make_clock(t_seconds);
        scene.noise = &noise;
        if (interactive && mask != nullptr && is_interactive_preset(spec.preset)) {
            motion.step(spec.preset, *mask, low_w, low_h, t_seconds, seed);
            scene.motion = &motion;
        } else {
            scene.motion = nullptr;
        }
        prepare_scene(scene);
        render_scene(scene, low.data(), threads);
    }

    // First step of the blur: the camera averaged over cell x cell blocks into
    // `cells` (low_w x low_h), each weighted by how much of it is background.
    void average_cells(const uint8_t* camera, int camera_stride, int w, int h, int cell,
                       const MaskView* mask, int threads) {
        const size_t line = static_cast<size_t>(low_w) * 4;
        // Sample every other pixel of big cells: the result is blurred anyway.
        const int step = cell >= 4 ? 2 : 1;
        parallel_for(0, low_h, threads, kHeavyRowGrain, [&](int lo, int hi) {
            for (int cy = lo; cy < hi; ++cy) {
                const int y0 = cy * cell;
                const int y1 = std::min(y0 + cell, h);
                for (int cx = 0; cx < low_w; ++cx) {
                    const int x0 = cx * cell;
                    const int x1 = std::min(x0 + cell, w);
                    uint32_t sum[3] = {0, 0, 0};
                    uint32_t n = 0;
                    for (int y = y0; y < y1; y += step) {
                        const uint8_t* p = camera + static_cast<ptrdiff_t>(y) * camera_stride +
                                           static_cast<ptrdiff_t>(x0) * 3;
                        for (int x = x0; x < x1; x += step, p += 3 * step) {
                            sum[0] += p[0];
                            sum[1] += p[1];
                            sum[2] += p[2];
                            ++n;
                        }
                    }
                    // Leave the person out of the average so they do not smear
                    // into the room as a halo.
                    const float weight =
                        mask != nullptr ? background_weight(*mask, x0, x1, y0, y1, w, h) : 1.0f;
                    const float k = weight / static_cast<float>(n);
                    float* c = &cells[static_cast<size_t>(cy) * line + static_cast<size_t>(cx) * 4];
                    c[0] = static_cast<float>(sum[0]) * k;
                    c[1] = static_cast<float>(sum[1]) * k;
                    c[2] = static_cast<float>(sum[2]) * k;
                    c[3] = weight;
                }
            }
        });
    }

    // Last step of the blur: `cells` divided by their blurred weight into the
    // RGB8 `low`.
    void resolve_cells() {
        const size_t count = static_cast<size_t>(low_w) * static_cast<size_t>(low_h);
        low.resize(count * 3);
        for (size_t i = 0; i < count; ++i) {
            const float* c = &cells[i * 4];
            const float inv = 1.0f / std::max(c[3], 1e-6f);
            for (size_t ch = 0; ch < 3; ++ch) {
                low[i * 3 + ch] = static_cast<uint8_t>(std::clamp(c[ch] * inv + 0.5f, 0.0f, 255.0f));
            }
        }
    }

    void render_blur(const uint8_t* camera, int camera_stride, int w, int h, const MaskView* mask,
                     int threads) {
        constexpr int kCellsPerHeight = 90; // the blur works on about this many rows
        constexpr int kMaxCell = 16;
        constexpr float kRadiusPerStrength = 0.05f; // box radius, fraction of the height
        const int cell = std::clamp(h / kCellsPerHeight, 1, kMaxCell);
        low_w = (w + cell - 1) / cell;
        low_h = (h + cell - 1) / cell;
        const size_t line = static_cast<size_t>(low_w) * 4;
        cells.resize(line * static_cast<size_t>(low_h));
        cells_tmp.resize(cells.size());
        average_cells(camera, camera_stride, w, h, cell, mask, threads);
        const float strength = std::isfinite(spec.blur) ? std::clamp(spec.blur, kBlurMin, kBlurMax) : 1.0f;
        const int radius = std::clamp(
            static_cast<int>(std::lround(strength * static_cast<float>(low_h) * kRadiusPerStrength)), 1,
            std::max(1, std::max(low_w, low_h)));
        for (int pass = 0; pass < 3; ++pass) { // three boxes approximate a Gaussian
            box_blur_lines(cells.data(), cells_tmp.data(), low_h, low_w, 4, line, radius);
            box_blur_lines(cells_tmp.data(), cells.data(), low_w, low_h, line, 4, radius);
        }
        resolve_cells();
    }

    // Prepares the backdrop of this frame; nullopt when it cannot be made. The
    // returned source points into this object and is valid until the next call.
    std::optional<BgSource> make_source(int w, int h, double t_seconds, int threads, const uint8_t* camera,
                                        int camera_stride, const MaskView* mask, bool interactive) {
        BgSource solid;
        solid.color = spec.color;
        switch (spec.kind) {
        case BackdropKind::None:
            return std::nullopt;
        case BackdropKind::Color:
            return solid;
        case BackdropKind::Image:
            if (image.empty()) {
                return solid; // falls back to the colour
            }
            if (cover_w != w || cover_h != h) {
                cover_fit(image, image_w, image_h, cover, w, h, threads);
                cover_w = w;
                cover_h = h;
            }
            return image_source(cover.data(), w, h, w * 3);
        case BackdropKind::Blur:
            if (!valid_image(camera, w, h, camera_stride, 3)) {
                return std::nullopt;
            }
            render_blur(camera, camera_stride, w, h, mask, threads);
            return image_source(low.data(), low_w, low_h, low_w * 3);
        case BackdropKind::Animated:
            render_animated(w, h, t_seconds, threads, mask, interactive);
            return image_source(low.data(), low_w, low_h, low_w * 3);
        }
        return std::nullopt;
    }
};

BackdropPainter::BackdropPainter() : impl_(std::make_unique<Impl>()) {}

BackdropPainter::BackdropPainter(BackdropSpec spec, uint32_t seed) : impl_(std::make_unique<Impl>()) {
    impl_->spec = std::move(spec);
    impl_->seed = seed;
}

BackdropPainter::~BackdropPainter() = default;
BackdropPainter::BackdropPainter(BackdropPainter&&) noexcept = default;
BackdropPainter& BackdropPainter::operator=(BackdropPainter&&) noexcept = default;

void BackdropPainter::set_spec(BackdropSpec spec) {
    if (impl_->spec.kind != spec.kind || impl_->spec.preset != spec.preset) {
        impl_->motion.reset();
    }
    impl_->spec = std::move(spec);
}

void BackdropPainter::reset_interaction() {
    impl_->motion.reset();
}

const BackdropSpec& BackdropPainter::spec() const {
    return impl_->spec;
}

void BackdropPainter::set_seed(uint32_t seed) {
    if (seed != impl_->seed) {
        impl_->seed = seed;
        impl_->noise_ready = false;
    }
}

uint32_t BackdropPainter::seed() const {
    return impl_->seed;
}

void BackdropPainter::set_max_render_height(int pixels) {
    impl_->max_render_height = std::clamp(pixels, kMinRenderHeight, kMaxRenderHeight);
}

int BackdropPainter::max_render_height() const {
    return impl_->max_render_height;
}

bool BackdropPainter::set_image(const uint8_t* rgb, int w, int h, int stride) {
    if (!valid_image(rgb, w, h, stride, 3)) {
        return false;
    }
    impl_->image.resize(static_cast<size_t>(w) * 3 * static_cast<size_t>(h));
    copy_rows(impl_->image.data(), w * 3, rgb, stride, w, h);
    impl_->image_w = w;
    impl_->image_h = h;
    impl_->cover_w = 0;
    impl_->cover_h = 0;
    return true;
}

void BackdropPainter::clear_image() {
    impl_->image.clear();
    impl_->image.shrink_to_fit();
    impl_->cover.clear();
    impl_->cover.shrink_to_fit();
    impl_->image_w = impl_->image_h = 0;
    impl_->cover_w = impl_->cover_h = 0;
}

bool BackdropPainter::has_image() const {
    return !impl_->image.empty();
}

bool BackdropPainter::active() const {
    return impl_->spec.kind != BackdropKind::None;
}

bool BackdropPainter::needs_camera() const {
    return impl_->spec.kind == BackdropKind::Blur;
}

bool BackdropPainter::render(uint8_t* dst, int w, int h, int stride, double t_seconds, int threads,
                             const uint8_t* camera, int camera_stride, const MaskView* mask) {
    if (!valid_image(dst, w, h, stride, 3)) {
        return false;
    }
    if (mask != nullptr && !valid_mask(*mask)) {
        mask = nullptr;
    }
    if (camera != nullptr && !overlap_ok(dst, stride, camera, camera_stride, w, h)) {
        return false;
    }
    const std::optional<BgSource> bg =
        impl_->make_source(w, h, t_seconds, threads, camera, camera_stride, mask, false);
    if (!bg) {
        return false;
    }
    paint_rows(dst, stride, nullptr, 0, w, h, *bg, nullptr, threads);
    return true;
}

bool BackdropPainter::composite(uint8_t* dst, int dst_stride, const uint8_t* person, int person_stride,
                                int w, int h, const MaskView& mask, double t_seconds,
                                const CompositeOptions& options, int threads) {
    if (!valid_image(dst, w, h, dst_stride, 3) || !valid_image(person, w, h, person_stride, 3) ||
        !overlap_ok(dst, dst_stride, person, person_stride, w, h)) {
        return false;
    }
    if (impl_->spec.kind == BackdropKind::None) {
        if (dst != person) {
            copy_rows(dst, dst_stride, person, person_stride, w, h);
        }
        return true;
    }
    if (!valid_mask(mask)) {
        return false;
    }
    const MaskView m = prepare_mask(mask, options, impl_->mask_storage, impl_->mask_scratch);
    // The blur keeps the person out with the mask as given: the edge options
    // only shape the final blend.
    const std::optional<BgSource> bg =
        impl_->make_source(w, h, t_seconds, threads, person, person_stride, &mask, true);
    if (!bg) {
        return false;
    }
    paint_rows(dst, dst_stride, person, person_stride, w, h, *bg, &m, threads);
    return true;
}

} // namespace acam
