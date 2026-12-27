#include "vision/person_segmenter.hpp"

#include "features/image_ops.hpp"
#include "features/parallel_for.hpp"
#include "vision/ncnn_loader.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>

#include "net.h"

namespace acam {

namespace {

using Clock = std::chrono::steady_clock;

constexpr int kSize = PersonSegmenter::kModelSize;

// Temporal smoothing: weight of the new frame = kFollowBase + kFollowGain * |change|, at most 1.
constexpr float kFollowBase = 0.3f;
constexpr float kFollowGain = 1.4f;
// Outline tightening: probabilities kEdgeLow..kEdgeHigh are stretched to 0..1 (smoothstep).
constexpr float kEdgeLow = 0.2f;
constexpr float kEdgeHigh = 0.8f;
// The network is unsure about its lowest rows, which would show as a line across the body:
// they repeat the row above them.
constexpr int kUnsureBottomRows = 3;

// Network input normalisation. Matting: pixel / 255 (0..1). PP-HumanSeg: (pixel - 127.5) / 127.5 (-1..1).
constexpr float kMattingScales[3] = {1.0f / 255.0f, 1.0f / 255.0f, 1.0f / 255.0f};
constexpr float kHumanSegMeans[3] = {127.5f, 127.5f, 127.5f};
constexpr float kHumanSegScales[3] = {1.0f / 127.5f, 1.0f / 127.5f, 1.0f / 127.5f};

// 0..1 -> 0..255 with saturation. NaN maps to 0 (the first comparison is false).
uint8_t to_byte(float v) {
    return v > 0.0f ? (v < 1.0f ? static_cast<uint8_t>(v * 255.0f + 0.5f) : static_cast<uint8_t>(255))
                    : static_cast<uint8_t>(0);
}

// Box average of an RGB24 image down to dst_w x dst_h (needs width >= dst_w and
// height >= dst_h). Every source pixel counts once, so sensor noise and fine texture are
// averaged out instead of aliasing into the network input, which is what makes the mask
// of a still scene flicker when a 720p frame is point-sampled down to 192x192.
void area_downscale_rgb(const uint8_t* rgb, int width, int height,
                        uint8_t* dst, int dst_w, int dst_h, int threads) {
    std::vector<int> xs(static_cast<size_t>(dst_w) + 1);
    for (int x = 0; x <= dst_w; ++x) {
        xs[static_cast<size_t>(x)] = static_cast<int>(static_cast<int64_t>(x) * width / dst_w);
    }
    parallel_for(0, dst_h, threads, 16, [&](int lo, int hi) {
        std::vector<uint32_t> acc(static_cast<size_t>(dst_w) * 3);
        for (int y = lo; y < hi; ++y) {
            const int y0 = static_cast<int>(static_cast<int64_t>(y) * height / dst_h);
            const int y1 = static_cast<int>(static_cast<int64_t>(y + 1) * height / dst_h);
            std::fill(acc.begin(), acc.end(), 0u);
            for (int sy = y0; sy < y1; ++sy) {
                const uint8_t* row = rgb + static_cast<size_t>(sy) * static_cast<size_t>(width) * 3;
                for (int x = 0; x < dst_w; ++x) {
                    uint32_t r = 0, g = 0, b = 0;
                    const uint8_t* p = row + static_cast<size_t>(xs[static_cast<size_t>(x)]) * 3;
                    const uint8_t* end = row + static_cast<size_t>(xs[static_cast<size_t>(x) + 1]) * 3;
                    for (; p < end; p += 3) {
                        r += p[0];
                        g += p[1];
                        b += p[2];
                    }
                    uint32_t* cell = &acc[static_cast<size_t>(x) * 3];
                    cell[0] += r;
                    cell[1] += g;
                    cell[2] += b;
                }
            }
            uint8_t* out = dst + static_cast<size_t>(y) * static_cast<size_t>(dst_w) * 3;
            for (int x = 0; x < dst_w; ++x) {
                const auto n = static_cast<uint32_t>((y1 - y0) * (xs[static_cast<size_t>(x) + 1] - xs[static_cast<size_t>(x)]));
                for (size_t c = 0; c < 3; ++c) {
                    out[static_cast<size_t>(x) * 3 + c] =
                        static_cast<uint8_t>((acc[static_cast<size_t>(x) * 3 + c] + n / 2) / n);
                }
            }
        }
    });
}

// Temporal smoothing of one probability `p`: `s` is the remembered value and becomes the
// new one, which is returned. Follows real movement at once, but not small changes.
// `first` = there is no history, so `p` is taken as it is.
inline float follow(bool first, float p, float& s) {
    if (first) {
        s = p;
    } else {
        const float change = std::abs(p - s);
        s += (p - s) * std::min(1.0f, kFollowBase + kFollowGain * change);
    }
    return s;
}

// Matting network output (one alpha plane of w x h) -> smoothed mask. The alpha is already
// a soft matte (the sigmoid is part of the graph): no outline tightening.
// Returns false when the network produced a value that is not finite.
bool write_matting_mask(const ncnn::Mat& raw, int w, int h, bool first, float* smooth, uint8_t* mask) {
    bool finite = true;
    for (int y = 0; y < h; ++y) {
        const float* alpha = raw.dims == 3 ? raw.channel(0).row(y) : raw.row(y);
        const size_t base = static_cast<size_t>(y) * static_cast<size_t>(w);
        for (int x = 0; x < w; ++x) {
            const float a = alpha[x];
            finite &= std::isfinite(a);
            const float p = a > 0.0f ? (a < 1.0f ? a : 1.0f) : 0.0f; // NaN -> 0
            mask[base + static_cast<size_t>(x)] = to_byte(follow(first, p, smooth[base + static_cast<size_t>(x)]));
        }
    }
    return finite;
}

// PP-HumanSeg output (two class planes of kSize x kSize) -> smoothed mask with a tightened
// outline. Returns false when the network produced a value that is not finite.
bool write_humanseg_mask(const ncnn::Mat& raw, bool first, float* smooth, uint8_t* mask) {
    const float* other = raw.channel(0);
    const float* person = raw.channel(1);
    const float edge_scale = 1.0f / (kEdgeHigh - kEdgeLow);
    const size_t cells = static_cast<size_t>(kSize) * kSize;
    bool finite = true;
    for (size_t i = 0; i < cells; ++i) {
        const float p = 1.0f / (1.0f + std::exp(other[i] - person[i])); // softmax of two classes
        finite &= std::isfinite(p);
        const float s = follow(first, p, smooth[i]);
        const float edge = std::clamp((s - kEdgeLow) * edge_scale, 0.0f, 1.0f);
        mask[i] = to_byte(edge * edge * (3.0f - 2.0f * edge));
    }
    if (!finite) return false;
    const uint8_t* sure = mask + static_cast<size_t>(kSize - kUnsureBottomRows - 1) * kSize;
    for (int y = kSize - kUnsureBottomRows; y < kSize; ++y) {
        std::copy_n(sure, kSize, mask + static_cast<size_t>(y) * kSize);
    }
    return true;
}

bool to_float(ncnn::Mat& m) {
    if (!m.empty() && m.elembits() == 16) {
        ncnn::Mat wide;
        ncnn::cast_float16_to_float32(m, wide);
        m = wide;
    }
    return is_unpacked_fp32_mat(m);
}

} // namespace

struct PersonSegmenter::Impl {
    ncnn::Net net;

    // Where the network came from, kept for the move to the CPU.
    bool from_memory = false;
    std::string param_path;
    std::string bin_path;
    EmbeddedModelData embedded;
    InferenceOptions options;

    PersonSegKind kind = PersonSegKind::PPHumanSeg;
    int in_w = kSize; // network input size = mask size
    int in_h = kSize;

    std::vector<uint8_t> small;  // the frame at in_w x in_h
    std::vector<float> smooth;   // smoothed probability, empty = no history
    Clock::time_point last_run{}; // when the last good frame ended, so that slow inference is no pause
    int last_w = 0;
    int last_h = 0;

    size_t cells() const { return static_cast<size_t>(in_w) * static_cast<size_t>(in_h); }

    bool infer(const uint8_t* rgb, int width, int height, ncnn::Mat& out) {
        ncnn::Mat in;
        if (width >= in_w && height >= in_h && (width > in_w || height > in_h)) {
            small.resize(cells() * 3);
            area_downscale_rgb(rgb, width, height, small.data(), in_w, in_h, options.cpu_threads);
            in = ncnn::Mat::from_pixels(small.data(), ncnn::Mat::PIXEL_RGB, in_w, in_h);
        } else {
            in = ncnn_from_pixels_resize_c3(rgb, ncnn::Mat::PIXEL_RGB, width, height, in_w, in_h);
        }
        if (in.empty()) return false;
        if (kind == PersonSegKind::Matting) {
            in.substract_mean_normalize(nullptr, kMattingScales);
        } else {
            in.substract_mean_normalize(kHumanSegMeans, kHumanSegScales);
        }
        const NcnnOutputSlot slot{"out0", &out, true};
        if (!extract_ncnn_outputs(net, "in0", in, {&slot, 1}) || !to_float(out)) return false;
        if (kind == PersonSegKind::Matting) {
            // One alpha plane, with or without a channel axis of 1.
            return out.w == in_w && out.h == in_h && ((out.dims == 3 && out.c == 1) || out.dims == 2);
        }
        return out.dims == 3 && out.w == in_w && out.h == in_h && out.c == 2;
    }
};

PersonSegmenter::PersonSegmenter() : impl_(std::make_unique<Impl>()) {}

PersonSegmenter::~PersonSegmenter() = default;

void PersonSegmenter::unload() {
    loaded_ = false;
    uses_vulkan_ = false;
    uses_fp16_ = false;
    backend_label_.clear();
    impl_->net.clear();
    impl_->smooth.clear();
}

void PersonSegmenter::reset_history() {
    impl_->smooth.clear();
}

void PersonSegmenter::set_temporal_smoothing(bool enabled) {
    temporal_ = enabled;
    if (!enabled) impl_->smooth.clear();
}

bool PersonSegmenter::load_with(const InferenceOptions& options, std::string& err) {
    unload();
    model_name_ = person_seg_model_name(kind_);
    impl_->kind = kind_;
    impl_->in_w = mask_width();
    impl_->in_h = mask_height();
    const bool ok = load_ncnn_net_with_probe(
        impl_->net,
        make_ncnn_load_config("Person segmenter", model_name_, options),
        [&](std::string& attempt_err) {
            if (impl_->from_memory) {
                return load_ncnn_net_memory(impl_->net, impl_->embedded, "person segmenter", attempt_err);
            }
            return load_ncnn_net_files(impl_->net, impl_->param_path, impl_->bin_path,
                                       "person segmenter", attempt_err);
        },
        [&]() {
            // A mid-grey frame at the size the network always runs at: probe and warmup in one.
            const std::vector<uint8_t> grey(impl_->cells() * 3, 127);
            ncnn::Mat out;
            return impl_->infer(grey.data(), impl_->in_w, impl_->in_h, out) && is_fp32_mat_finite(out);
        },
        err);
    impl_->smooth.clear();
    if (!ok) {
        impl_->net.clear();
        return false;
    }
    loaded_ = true;
    uses_vulkan_ = impl_->net.opt.use_vulkan_compute;
    uses_fp16_ = ncnn_net_uses_fp16(impl_->net);
    backend_label_ = format_ncnn_backend_label_with_precision(model_name_, impl_->net);
    return true;
}

bool PersonSegmenter::load(const std::string& param_path, const std::string& bin_path,
                           const InferenceOptions& options, std::string& err, PersonSegKind kind) {
    err.clear();
    kind_ = kind;
    impl_->from_memory = false;
    impl_->param_path = param_path;
    impl_->bin_path = bin_path;
    impl_->embedded = {};
    impl_->options = options;
    impl_->options.cpu_threads = clamp_ncnn_threads(options.cpu_threads);
    moved_to_cpu_ = false;
    failures_ = 0;
    return load_with(impl_->options, err);
}

bool PersonSegmenter::load_from_memory(const EmbeddedModelData& model,
                                       const InferenceOptions& options, std::string& err,
                                       PersonSegKind kind) {
    err.clear();
    kind_ = kind;
    moved_to_cpu_ = false;
    failures_ = 0;
    if (!validate_ncnn_embedded_model(model, "person segmenter", err)) {
        unload();
        return false;
    }
    impl_->from_memory = true;
    impl_->param_path.clear();
    impl_->bin_path.clear();
    impl_->embedded = model;
    impl_->options = options;
    impl_->options.cpu_threads = clamp_ncnn_threads(options.cpu_threads);
    return load_with(impl_->options, err);
}

bool PersonSegmenter::run_once(const uint8_t* rgb, int width, int height, PersonMask& out) {
    if (fail_runs_ > 0) {
        --fail_runs_;
        return false;
    }
    Impl& m = *impl_;
    if (!temporal_ || width != m.last_w || height != m.last_h ||
        Clock::now() - m.last_run > kPauseReset) {
        m.smooth.clear(); // what is remembered may be another scene
    }
    ncnn::Mat raw;
    if (!m.infer(rgb, width, height, raw)) return false;

    const size_t cells = m.cells();
    const bool first = m.smooth.size() != cells;
    m.smooth.resize(cells);
    out.width = m.in_w;
    out.height = m.in_h;
    out.data.resize(cells);
    const bool finite = m.kind == PersonSegKind::Matting
        ? write_matting_mask(raw, m.in_w, m.in_h, first, m.smooth.data(), out.data.data())
        : write_humanseg_mask(raw, first, m.smooth.data(), out.data.data());
    if (!finite) return false;
    if (!temporal_) m.smooth.clear();
    m.last_w = width;
    m.last_h = height;
    m.last_run = Clock::now();
    return true;
}

bool PersonSegmenter::segment(const uint8_t* rgb, int width, int height, PersonMask& out, std::string& err) {
    if (!loaded_) {
        err = "Person segmenter is not loaded";
        return false;
    }
    if (!rgb) {
        err = "Person segmenter: null input image";
        return false;
    }
    if (!is_valid_rgb24_dims(width, height)) {
        err = "Person segmenter: unsupported size " + std::to_string(width) + "x" + std::to_string(height);
        return false;
    }
    if (run_once(rgb, width, height, out)) {
        failures_ = 0;
        err.clear();
        return true;
    }
    impl_->smooth.clear();
    err = "Person segmenter: inference failed at " + std::to_string(width) + "x" + std::to_string(height);
    if (++failures_ < kMaxFailures || !uses_vulkan_ || moved_to_cpu_) return false;

    // The GPU keeps failing: continue on the CPU. Tried once.
    moved_to_cpu_ = true;
    failures_ = 0;
    InferenceOptions cpu = impl_->options;
    cpu.use_vulkan = false;
    std::string load_err;
    if (!load_with(cpu, load_err)) {
        err = "Person segmenter: failed on the GPU and could not move to the CPU: " + load_err;
        return false;
    }
    if (!run_once(rgb, width, height, out)) {
        impl_->smooth.clear();
        failures_ = 1;
        return false;
    }
    err.clear();
    return true;
}

namespace {

constexpr int kMaxMaskSide = 16384; // largest mask width/height the refiner accepts
// Guided-filter parameter limits (see MaskRefineOptions).
constexpr int kMinGuidedRadius = 1;
constexpr int kMaxGuidedRadius = 16;
constexpr float kMinGuidedEps = 1e-4f;
constexpr float kMaxGuidedEps = 1e-1f;
constexpr float kMaxTighten = 0.45f;

constexpr float kLumaScale = 1.0f / (256.0f * 255.0f);

// Integer luma of an RGB pixel, 0..255 * 256 (weights sum to 256).
inline int luma_x256(const uint8_t* p) {
    return 77 * p[0] + 150 * p[1] + 29 * p[2];
}

inline float luma_of(const uint8_t* p) {
    return static_cast<float>(luma_x256(p)) * kLumaScale;
}

// Mean over a (2r+1)^2 window with replicated edges, as two running-sum passes.
void box_mean(const std::vector<float>& in, std::vector<float>& out, std::vector<float>& tmp,
              int w, int h, int r) {
    const auto sw = static_cast<size_t>(w);
    const float norm = 1.0f / static_cast<float>(2 * r + 1);
    tmp.resize(in.size());
    out.resize(in.size());
    for (int y = 0; y < h; ++y) {
        const float* row = &in[static_cast<size_t>(y) * sw];
        float* dst = &tmp[static_cast<size_t>(y) * sw];
        const auto at = [&](int x) { return row[std::clamp(x, 0, w - 1)]; };
        float sum = 0.0f;
        for (int x = -r; x <= r; ++x) sum += at(x);
        for (int x = 0; x < w; ++x) {
            dst[x] = sum * norm;
            sum += at(x + r + 1) - at(x - r);
        }
    }
    std::vector<float> sum(sw, 0.0f);
    const auto row_at = [&](int y) { return &tmp[static_cast<size_t>(std::clamp(y, 0, h - 1)) * sw]; };
    for (int y = -r; y <= r; ++y) {
        const float* row = row_at(y);
        for (size_t x = 0; x < sw; ++x) sum[x] += row[x];
    }
    for (int y = 0; y < h; ++y) {
        float* dst = &out[static_cast<size_t>(y) * sw];
        const float* add = row_at(y + r + 1);
        const float* sub = row_at(y - r);
        for (size_t x = 0; x < sw; ++x) {
            dst[x] = sum[x] * norm;
            sum[x] += add[x] - sub[x];
        }
    }
}

struct LerpTap {
    int a = 0;
    int b = 0;
    float f = 0.0f; // weight of b
};

// The two samples around position `at` (already within 0..size-1) of an axis of `size` samples.
LerpTap tap_at(float at, int size) {
    const int a = static_cast<int>(at);
    return {a, std::min(a + 1, size - 1), at - static_cast<float>(a)};
}

// Sample position of output index `i` (of out_size) in an axis of in_size samples, half-pixel centres.
LerpTap lerp_tap(int i, int out_size, int in_size) {
    const float at = std::clamp((static_cast<float>(i) + 0.5f) * static_cast<float>(in_size) /
                                    static_cast<float>(out_size) - 0.5f,
                                0.0f, static_cast<float>(in_size - 1));
    return tap_at(at, in_size);
}

// Sample position of full-size pixel index `i` in a grid of `grid_size` cells that are
// `step` pixels wide (the last cell may be narrower; close enough).
LerpTap grid_tap(int i, int step, int grid_size) {
    const float at = std::clamp((static_cast<float>(i) + 0.5f) / static_cast<float>(step) - 0.5f,
                                0.0f, static_cast<float>(grid_size - 1));
    return tap_at(at, grid_size);
}

// MaskUpsample::Bilinear: plain resize (or copy when the mask already has frame size).
// `out` is untouched on failure.
bool upsample_bilinear(const PersonMask& mask, int width, int height, int threads, PersonMask& out) {
    const size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
    if (mask.width == width && mask.height == height) {
        out.data.assign(mask.data.begin(), mask.data.begin() + static_cast<std::ptrdiff_t>(pixels));
    } else {
        std::vector<uint8_t> full(pixels);
        if (!resize_bilinear_gray(mask.data.data(), mask.width, mask.height, mask.width,
                                  full.data(), width, height, width, threads)) {
            return false;
        }
        out.data = std::move(full);
    }
    out.width = width;
    out.height = height;
    return true;
}

} // namespace

// The guided filter's coarse working grid over a frame_w x frame_h frame: w x h cells of
// step x step pixels (the last column and row may be smaller).
struct PersonMaskRefiner::Grid {
    int frame_w;
    int frame_h;
    int step;
    int w;
    int h;

    Grid(int width, int height)
        : frame_w(width),
          frame_h(height),
          step(std::max(1, (std::min(width, height) + kGridRows / 2) / kGridRows)),
          w((width + step - 1) / step),
          h((height + step - 1) / step) {}

    size_t cells() const { return static_cast<size_t>(w) * static_cast<size_t>(h); }
};

// Guided filter, stage 1: per grid cell, the frame's mean luma (luma_), the mask
// probability sampled bilinearly (prob_) and their products luma * luma (corr_ii_) and
// luma * probability (corr_ip_).
void PersonMaskRefiner::sample_grid(const PersonMask& mask, const uint8_t* rgb, const Grid& grid, int threads) {
    const int width = grid.frame_w, height = grid.frame_h, step = grid.step;
    const int gw = grid.w, gh = grid.h;
    const size_t cells = grid.cells();
    const auto sgw = static_cast<size_t>(gw);

    luma_.resize(cells);
    prob_.resize(cells);
    corr_ii_.resize(cells);
    corr_ip_.resize(cells);
    std::vector<LerpTap> mask_x(sgw);
    for (int x = 0; x < gw; ++x) mask_x[static_cast<size_t>(x)] = lerp_tap(x, gw, mask.width);
    const auto mw = static_cast<size_t>(mask.width);

    parallel_for(0, gh, threads, 8, [&](int lo, int hi) {
        for (int gy = lo; gy < hi; ++gy) {
            const int y0 = gy * step, y1 = std::min(y0 + step, height);
            const LerpTap v = lerp_tap(gy, gh, mask.height);
            const uint8_t* top = &mask.data[static_cast<size_t>(v.a) * mw];
            const uint8_t* bottom = &mask.data[static_cast<size_t>(v.b) * mw];
            const size_t base = static_cast<size_t>(gy) * sgw;
            for (int gx = 0; gx < gw; ++gx) {
                const int x0 = gx * step, x1 = std::min(x0 + step, width);
                uint32_t sum = 0;
                for (int y = y0; y < y1; ++y) {
                    const uint8_t* p = rgb + (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x0)) * 3;
                    for (int x = x0; x < x1; ++x, p += 3) sum += static_cast<uint32_t>(luma_x256(p));
                }
                const float l = static_cast<float>(sum) * kLumaScale / static_cast<float>((y1 - y0) * (x1 - x0));
                const LerpTap& h = mask_x[static_cast<size_t>(gx)];
                const float upper = static_cast<float>(top[h.a]) + static_cast<float>(top[h.b] - top[h.a]) * h.f;
                const float lower = static_cast<float>(bottom[h.a]) + static_cast<float>(bottom[h.b] - bottom[h.a]) * h.f;
                const float p = (upper + (lower - upper) * v.f) * (1.0f / 255.0f);
                luma_[base + static_cast<size_t>(gx)] = l;
                prob_[base + static_cast<size_t>(gx)] = p;
                corr_ii_[base + static_cast<size_t>(gx)] = l * l;
                corr_ip_[base + static_cast<size_t>(gx)] = l * p;
            }
        }
    });
}

// Guided filter, stage 2: from the stage 1 planes, the window-averaged coefficients a_ and
// b_ of the line mask = a * luma + b. The stage 1 planes are used up as scratch.
void PersonMaskRefiner::fit_coefficients(const Grid& grid, int radius, float eps) {
    const int gw = grid.w, gh = grid.h;
    const size_t cells = grid.cells();

    box_mean(luma_, mean_i_, tmp_, gw, gh, radius);
    box_mean(prob_, mean_p_, tmp_, gw, gh, radius);
    box_mean(corr_ii_, luma_, tmp_, gw, gh, radius);  // luma_ is now mean(I * I)
    box_mean(corr_ip_, prob_, tmp_, gw, gh, radius);  // prob_ is now mean(I * p)
    for (size_t i = 0; i < cells; ++i) {
        const float var = luma_[i] - mean_i_[i] * mean_i_[i];
        const float cov = prob_[i] - mean_i_[i] * mean_p_[i];
        const float a = cov / (std::max(var, 0.0f) + eps);
        corr_ii_[i] = a;
        corr_ip_[i] = mean_p_[i] - a * mean_i_[i];
    }
    box_mean(corr_ii_, a_, tmp_, gw, gh, radius);
    box_mean(corr_ip_, b_, tmp_, gw, gh, radius);
}

// Guided filter, stage 3: a_ and b_ upsampled bilinearly and applied to the full-size luma
// into `full` (frame_w * frame_h bytes). Results <= t_lo become 0 and >= 1 - t_lo become 255.
void PersonMaskRefiner::apply_coefficients(const uint8_t* rgb, const Grid& grid, float t_lo,
                                           int threads, uint8_t* full) const {
    const int width = grid.frame_w, height = grid.frame_h, step = grid.step;
    const int gw = grid.w, gh = grid.h;
    const auto sgw = static_cast<size_t>(gw);

    std::vector<LerpTap> grid_x(static_cast<size_t>(width));
    for (int x = 0; x < width; ++x) grid_x[static_cast<size_t>(x)] = grid_tap(x, step, gw);
    const float t_scale = 1.0f / (1.0f - 2.0f * t_lo);
    parallel_for(0, height, threads, 32, [&](int lo, int hi) {
        std::vector<float> a_row(sgw), b_row(sgw);
        for (int y = lo; y < hi; ++y) {
            const LerpTap v = grid_tap(y, step, gh);
            const float* a0 = &a_[static_cast<size_t>(v.a) * sgw];
            const float* a1 = &a_[static_cast<size_t>(v.b) * sgw];
            const float* b0 = &b_[static_cast<size_t>(v.a) * sgw];
            const float* b1 = &b_[static_cast<size_t>(v.b) * sgw];
            const float fy = v.f;
            for (size_t x = 0; x < sgw; ++x) {
                a_row[x] = a0[x] + (a1[x] - a0[x]) * fy;
                b_row[x] = b0[x] + (b1[x] - b0[x]) * fy;
            }
            const uint8_t* p = rgb + static_cast<size_t>(y) * static_cast<size_t>(width) * 3;
            uint8_t* dst = full + static_cast<size_t>(y) * static_cast<size_t>(width);
            for (int x = 0; x < width; ++x, p += 3) {
                const LerpTap& t = grid_x[static_cast<size_t>(x)];
                const float a = a_row[static_cast<size_t>(t.a)] + (a_row[static_cast<size_t>(t.b)] - a_row[static_cast<size_t>(t.a)]) * t.f;
                const float b = b_row[static_cast<size_t>(t.a)] + (b_row[static_cast<size_t>(t.b)] - b_row[static_cast<size_t>(t.a)]) * t.f;
                dst[x] = to_byte((a * luma_of(p) + b - t_lo) * t_scale);
            }
        }
    });
}

bool PersonMaskRefiner::refine(const PersonMask& mask, const uint8_t* rgb, int width, int height,
                               const MaskRefineOptions& options, PersonMask& out, std::string& err) {
    if (!rgb) {
        err = "Person mask refiner: null input image";
        return false;
    }
    if (!is_valid_rgb24_dims(width, height)) {
        err = "Person mask refiner: unsupported size " + std::to_string(width) + "x" + std::to_string(height);
        return false;
    }
    if (!mask.valid() || mask.width > kMaxMaskSide || mask.height > kMaxMaskSide) {
        err = "Person mask refiner: invalid mask";
        return false;
    }
    if (&mask == &out) {
        err = "Person mask refiner: mask and output must be different objects";
        return false;
    }
    const int threads = std::max(1, options.threads);
    const size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);

    if (options.mode == MaskUpsample::Bilinear) {
        if (!upsample_bilinear(mask, width, height, threads, out)) {
            err = "Person mask refiner: resize failed";
            return false;
        }
        err.clear();
        return true;
    }

    // Fast guided filter (He & Sun 2015) with the frame's luma as the guide. On a coarse
    // grid, every window gets the line mask = a * luma + b that fits best; a and b are then
    // averaged, upsampled and applied to the full-size luma. Where the mask changes and the
    // picture has an edge, the outline lands on that edge; where the picture is flat the
    // result is just the blurred mask, and where the mask is flat (a = 0) the picture's
    // texture cannot leak into it.
    const int radius = std::clamp(options.radius, kMinGuidedRadius, kMaxGuidedRadius);
    const float eps = std::clamp(options.eps, kMinGuidedEps, kMaxGuidedEps);
    // The two box means widen the outline where the picture has no edge to hold on to.
    const float t_lo = std::clamp(options.tighten, 0.0f, kMaxTighten);
    const Grid grid(width, height);

    sample_grid(mask, rgb, grid, threads);
    fit_coefficients(grid, radius, eps);
    out.data.resize(pixels);
    apply_coefficients(rgb, grid, t_lo, threads, out.data.data());
    out.width = width;
    out.height = height;
    err.clear();
    return true;
}

} // namespace acam
