#include "pipeline/frame_processor.hpp"

#include "core/format_utils.hpp"
#include "features/parallel_for.hpp"
#include "pipeline/signal_mask.hpp"
#include "vision/gpu_info.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <mutex>
#include <span>
#include <utility>

namespace acam {

namespace {

constexpr int kDctNetAlphaSize = 288;
constexpr const char* kDctNetAlphaAsset = "dctnet_alpha_288.gray";
// A pause this long (idle because nobody was watching, camera reconnect, ...)
// restarts tracking and shows the face at once instead of fading it in. It is
// measured from the end of the previous process() call, so a backend that needs
// longer than this per frame is not mistaken for a pause.
constexpr int64_t kResumeGapMs = 500;
// This many consecutive frames with a failed network start a reload of the
// active style (and, if that does not help on Vulkan, a reload on the CPU).
constexpr int kMaxInferenceFailures = 3;

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

StylizerSpec spec_for(const StyleInfo& style) {
    StylizerSpec spec;
    if (style.full_frame()) {
        spec.size_multiple = style.bg_size_multiple;
    }
    spec.color = style.color == StyleColor::Rgb ? StylizerSpec::Color::RGB : StylizerSpec::Color::BGR;
    spec.range = style.range == StyleRange::SignedUnit ? StylizerSpec::Range::SignedUnit
                                                       : StylizerSpec::Range::Raw255;
    return spec;
}

double box_iou(const TrackedFace& t, const FaceObservation& f) {
    const double x1 = std::max<double>(t.box_x, f.x);
    const double y1 = std::max<double>(t.box_y, f.y);
    const double x2 = std::min<double>(t.box_x + t.box_w, f.x + f.w);
    const double y2 = std::min<double>(t.box_y + t.box_h, f.y + f.h);
    const double inter = std::max(0.0, x2 - x1) * std::max(0.0, y2 - y1);
    const double uni = static_cast<double>(t.box_w) * t.box_h + static_cast<double>(f.w) * f.h - inter;
    return uni > 0.0 ? inter / uni : 0.0;
}

} // namespace

// One persistent helper thread that runs a single job at a time.
class FrameProcessor::Worker {
public:
    Worker() {
        thread_ = std::thread([this] {
            block_stop_signals_in_this_thread();
            run();
        });
    }

    ~Worker() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }

    void post(std::function<void()> job) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            job_ = std::move(job);
            pending_ = true;
            done_ = false;
        }
        cv_.notify_all();
    }

    void wait() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this] { return done_; });
    }

private:
    void run() {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            cv_.wait(lk, [this] { return pending_ || quit_; });
            if (quit_) {
                return;
            }
            pending_ = false;
            std::function<void()> job = std::move(job_);
            lk.unlock();
            job();
            lk.lock();
            done_ = true;
            cv_.notify_all();
        }
    }

    std::thread thread_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::function<void()> job_;
    bool pending_ = false;
    bool done_ = true;
    bool quit_ = false;
};

FrameProcessor::FrameProcessor(const ModelStore& store, const ProcessorOptions& options)
    : store_(store), opt_(options) {
    opt_.max_faces = std::clamp(opt_.max_faces, 1, 4);
    opt_.detect_every = std::max(1, opt_.detect_every);
    opt_.bg_every = std::max(1, opt_.bg_every);
    opt_.threads = std::clamp(opt_.threads, 1, 64);
    tracks_.reserve(static_cast<size_t>(opt_.max_faces));
    for (int i = 0; i < opt_.max_faces; ++i) {
        Track t;
        t.tracker.set_config(tracker_config(false));
        tracks_.push_back(std::move(t));
    }
}

FrameProcessor::~FrameProcessor() {
    if (loader_.joinable()) {
        loader_.join();
    }
    worker_.reset();
}

FaceTrackerConfig FrameProcessor::tracker_config(bool instant) const {
    FaceTrackerConfig cfg;
    cfg.smoothing = opt_.smoothing;
    if (instant || opt_.one_shot) {
        cfg.fade_in_ms = 0;
    }
    // process() detects pauses itself (kResumeGapMs after the previous frame was
    // finished). The tracker's own gap reset would restart, and fade in, the
    // face on every frame of a backend that needs more than a second per frame.
    cfg.reset_gap_ms = 600'000;
    return cfg;
}

void FrameProcessor::background_dims(const StyleInfo& style, int frame_w, int frame_h, int& bg_w,
                                     int& bg_h) const {
    const int width = (!opt_.bg_width_explicit && style.default_bg_width > 0) ? style.default_bg_width
                                                                              : opt_.bg_width;
    if (!model_input_size(frame_w, frame_h, width, style.bg_size_multiple, bg_w, bg_h)) {
        bg_w = 0;
        bg_h = 0;
    }
}

void FrameProcessor::reset_eyes(Track& t) {
    t.eye_matcher.reset();
    t.eye_fader.reset();
    t.eye_weights = EyeWeights{};
    t.has_eye_points = false;
}

std::unique_ptr<FrameProcessor::StyleNets> FrameProcessor::build_style(
    const StyleInfo& style, bool want_background, int bg_w, int bg_h, std::string& err) const {
    auto nets = std::make_unique<StyleNets>();
    nets->info = &style;
    if (!store_.style_available(style)) {
        // Before anything is loaded, so an optional style that was never
        // installed is reported with the way to get it.
        err = store_.style_missing_error(style);
        return nullptr;
    }
    if (style.full_frame()) {
        nets->bg = std::make_unique<Stylizer>();
        if (!store_.load_stylizer(style.bg_model, spec_for(style), opt_.stylizer, *nets->bg, err)) {
            err = "style '" + std::string(style.name) + "': " + err;
            return nullptr;
        }
        std::string warm_err;
        if (bg_w > 0 && bg_h > 0 && !nets->bg->warmup(bg_w, bg_h, warm_err)) {
            err = "style '" + std::string(style.name) + "': warm-up failed: " + warm_err;
            return nullptr;
        }
        return nets;
    }
    nets->crop = crop_spec_for(style);
    if (opt_.style_size > 0) {
        nets->crop.size = Stylizer::align_size(opt_.style_size, 4);
    }
    nets->border = style.crop == StyleInfo::Crop::DctNet288 ? BorderMode::Constant : BorderMode::Replicate;
    const int size = nets->crop.size;
    const StylizerSpec spec = spec_for(style);

    if (!store_.load_stylizer(style.head_model, spec, opt_.stylizer, nets->head, err)) {
        err = "style '" + std::string(style.name) + "': " + err;
        return nullptr;
    }
    std::string warm_err;
    if (!nets->head.warmup(size, size, warm_err)) {
        err = "style '" + std::string(style.name) + "': head warm-up failed: " + warm_err;
        return nullptr;
    }

    if (want_background && style.has_background_model()) {
        // A separate instance even when the background model is the head model
        // itself, so both can run at the same time.
        nets->bg = std::make_unique<Stylizer>();
        if (!store_.load_stylizer(style.bg_model, spec, opt_.stylizer, *nets->bg, err)) {
            err = "style '" + std::string(style.name) + "' (background): " + err;
            return nullptr;
        }
        if (bg_w > 0 && bg_h > 0 && !nets->bg->warmup(bg_w, bg_h, warm_err)) {
            err = "style '" + std::string(style.name) + "': background warm-up failed: " + warm_err;
            return nullptr;
        }
    }

    if (style.mask == StyleInfo::Mask::DctNetAlpha) {
        std::vector<uint8_t> alpha;
        if (!store_.load_asset(kDctNetAlphaAsset, static_cast<size_t>(kDctNetAlphaSize) * kDctNetAlphaSize,
                               alpha, err)) {
            return nullptr;
        }
        if (size == kDctNetAlphaSize) {
            nets->mask = std::move(alpha);
        } else {
            nets->mask.resize(static_cast<size_t>(size) * size);
            if (!resize_bilinear_gray(alpha.data(), kDctNetAlphaSize, kDctNetAlphaSize, kDctNetAlphaSize,
                                      nets->mask.data(), size, size, size)) {
                err = "could not scale the face blend mask";
                return nullptr;
            }
        }
    } else {
        // seamless: the reference ellipse is cut off by the crop border, which
        // shows as a faint seam at forehead and chin.
        nets->mask = make_ellipse_mask(size, size, 0.42f, 0.46f, 0.5f, 0.5f, 0.10f, true);
    }
    if (nets->mask.size() != static_cast<size_t>(size) * size) {
        err = "could not build the face blend mask";
        return nullptr;
    }
    return nets;
}

bool FrameProcessor::load(const StyleInfo& style, bool want_background, int frame_w, int frame_h,
                          std::string& err) {
    ScopedStopSignalMask sig_mask;
    want_background_ = want_background;
    if (!store_.load_detector(opt_.face_model, opt_.detector, opt_.face_size, detector_, err)) {
        err = "face detector: " + err;
        return false;
    }
    int bg_w = 0;
    int bg_h = 0;
    if (frame_w > 0 && frame_h > 0) {
        background_dims(style, frame_w, frame_h, bg_w, bg_h);
    }
    auto nets = build_style(style, want_background, bg_w, bg_h, err);
    if (!nets) {
        return false;
    }
    nets_ = std::move(nets);
    for (Track& t : tracks_) {
        if (!nets_->info->full_frame()) {
            t.tracker.set_crop(nets_->crop);
        }
        t.tracker.reset();
        reset_eyes(t);
    }
    if (!opt_.one_shot && !worker_) {
        worker_ = std::make_unique<Worker>();
    }
    force_detect_ = true;
    bg_cache_valid_ = false;
    return true;
}

void FrameProcessor::request_style(const StyleInfo& style, bool recovery) {
    if (loader_.joinable()) {
        return; // one load at a time; the newest request is picked up afterwards
    }
    loading_style_ = &style;
    recovering_ = recovery;
    loader_done_.store(false, std::memory_order_release);
    loaded_.reset();
    loaded_err_.clear();
    int bg_w = 0;
    int bg_h = 0;
    if (last_w_ > 0 && last_h_ > 0) {
        background_dims(style, last_w_, last_h_, bg_w, bg_h);
    }
    const StyleInfo* info = &style;
    ScopedStopSignalMask sig_mask;
    loader_ = std::thread([this, info, bg_w, bg_h] {
        block_stop_signals_in_this_thread();
        std::string err;
        loaded_ = build_style(*info, want_background_, bg_w, bg_h, err);
        loaded_err_ = std::move(err);
        loader_done_.store(true, std::memory_order_release);
    });
}

void FrameProcessor::poll_loader(const StyleInfo* requested) {
    if (!loader_.joinable() || !loader_done_.load(std::memory_order_acquire)) {
        return;
    }
    loader_.join();
    const StyleInfo* loading = std::exchange(loading_style_, nullptr);
    const bool recovery = std::exchange(recovering_, false);
    if (requested != nullptr && requested != loading) {
        // Superseded while it was loading (the user switched back or picked yet
        // another style): never show it. process() starts the wanted load next.
        loaded_.reset();
        return;
    }
    if (loaded_) {
        nets_ = std::move(loaded_);
        for (Track& t : tracks_) {
            if (!nets_->info->full_frame()) {
                t.tracker.set_crop(nets_->crop);
            }
            t.ready = false;
            reset_eyes(t);
        }
        force_detect_ = true;
        bg_cache_valid_ = false;
        fail_streak_ = 0; // degraded_ stays until a frame actually succeeds
        ++backend_epoch_;
    } else if (recovery) {
        notice_ = "could not reload style '" + std::string(loading ? loading->name : std::string_view()) +
                  "' after inference failures: " + loaded_err_;
    } else {
        has_style_error_ = true;
        style_error_name_ = loading ? std::string(loading->name) : std::string();
        style_error_ = loaded_err_;
        failed_style_ = loading; // not retried until the request changes
    }
}

bool FrameProcessor::run_net(const Stylizer& net, const uint8_t* rgb, int width, int height,
                             std::vector<uint8_t>& out, std::string& err) const {
    if (opt_.inference_fault && opt_.inference_fault()) {
        err = "injected inference fault";
        return false;
    }
    return net.stylize(rgb, width, height, out, err);
}

// Called once per stylized frame. A network that keeps failing (Vulkan device
// lost, GPU out of memory, driver reset) would otherwise fail on every later
// frame and leave the camera picture unstylized for good.
void FrameProcessor::note_inference_result(bool failed) {
    if (!failed) {
        fail_streak_ = 0;
        recover_stage_ = 0;
        if (degraded_) {
            degraded_ = false;
            ++backend_epoch_;
        }
        return;
    }
    if (++fail_streak_ < kMaxInferenceFailures) {
        return;
    }
    if (!degraded_) {
        degraded_ = true;
        ++backend_epoch_;
    }
    if (opt_.one_shot || loader_.joinable() || !nets_) {
        return;
    }
    const bool on_vulkan = nets_->primary().uses_vulkan() || (nets_->bg && nets_->bg->uses_vulkan());
    if (recover_stage_ == 0) {
        recover_stage_ = 1;
        notice_ = "inference keeps failing; reloading style '" + std::string(nets_->info->name) + "'";
    } else if (recover_stage_ == 1 && on_vulkan) {
        recover_stage_ = 2;
        opt_.stylizer.use_vulkan = false; // no loader is running: nothing else reads opt_ now
        notice_ = "inference keeps failing on Vulkan; reloading style '" + std::string(nets_->info->name) +
                  "' on the CPU";
    } else {
        return; // nothing left to try until the style changes
    }
    fail_streak_ = 0;
    request_style(*nets_->info, true);
}

bool FrameProcessor::take_style_error(std::string& style, std::string& err) {
    if (!has_style_error_) {
        return false;
    }
    has_style_error_ = false;
    style = std::move(style_error_name_);
    err = std::move(style_error_);
    return true;
}

void FrameProcessor::set_warning(const std::string& text) {
    if (warning_.empty()) {
        warning_ = text;
    }
}

std::string FrameProcessor::take_runtime_warning() {
    std::string out;
    out.swap(warning_);
    return out;
}

std::string FrameProcessor::take_recovery_notice() {
    std::string out;
    out.swap(notice_);
    return out;
}

bool FrameProcessor::uses_vulkan() const {
    return nets_ && nets_->primary().uses_vulkan();
}

std::string FrameProcessor::backend_name() const {
    if (!nets_->primary().uses_vulkan()) {
        return "CPU " + std::to_string(std::clamp(opt_.stylizer.cpu_threads, 1, 64)) + "T";
    }
    const int index = (opt_.stylizer.gpu_index >= 0 && vulkan_device_usable(opt_.stylizer.gpu_index))
                          ? opt_.stylizer.gpu_index
                          : vulkan_default_device();
    std::string label = nets_->primary().uses_fp16() ? "Vulkan fp16" : "Vulkan fp32";
    const std::string name = vulkan_device_name(index);
    if (!name.empty()) {
        label += " (" + name + ")";
    }
    return label;
}

std::string FrameProcessor::backend_label() const {
    if (!nets_) {
        return "none";
    }
    std::string label = backend_name();
    if (degraded_) {
        label += " - inference failing";
    }
    return label;
}

std::string FrameProcessor::detector_label() const {
    return detector_.backend_label();
}

std::string FrameProcessor::stylizer_label() const {
    if (!nets_) {
        return {};
    }
    if (nets_->info->full_frame()) {
        return nets_->primary().backend_label();
    }
    std::string label = nets_->head.backend_label();
    if (nets_->bg) {
        label += " + " + nets_->bg->backend_label();
    }
    return label;
}

// Background job: (re)stylize a downscaled copy of the frame when asked to, then
// upscale the stylized background into the output frame.
void FrameProcessor::run_background() {
    const auto t0 = Clock::now();
    bg_ok_ = false;
    const int w = bg_frame_w_;
    const int h = bg_frame_h_;
    const size_t small_bytes = static_cast<size_t>(bg_w_) * bg_h_ * 3;
    if (bg_infer_) {
        bg_in_.resize(small_bytes);
        const bool same_size = bg_w_ == w && bg_h_ == h;
        const uint8_t* net_in = bg_src_;
        if (!same_size) {
            if (!resize_bilinear_rgb(bg_src_, w, h, w * 3, bg_in_.data(), bg_w_, bg_h_, bg_w_ * 3,
                                     opt_.threads)) {
                bg_err_ = "background downscale failed";
                return;
            }
            net_in = bg_in_.data();
        }
        std::string err;
        if (!run_net(*nets_->bg, net_in, bg_w_, bg_h_, bg_out_, err)) {
            bg_err_ = "background stylizer: " + err;
            bg_cache_valid_ = false;
            return;
        }
        bg_cache_valid_ = true;
        bg_cache_w_ = bg_w_;
        bg_cache_h_ = bg_h_;
    }
    if (bg_out_.size() != small_bytes) {
        bg_err_ = "background cache has the wrong size";
        bg_cache_valid_ = false;
        return;
    }
    if (bg_w_ == w && bg_h_ == h) {
        std::memcpy(bg_dst_, bg_out_.data(), small_bytes);
    } else if (!resize_bilinear_rgb(bg_out_.data(), bg_w_, bg_h_, bg_w_ * 3, bg_dst_, w, h, w * 3,
                                    opt_.threads)) {
        bg_err_ = "background upscale failed";
        return;
    }
    bg_ok_ = true;
    bg_job_ms_ = ms_since(t0);
}

void FrameProcessor::track_faces(const FrameRGB& in, int64_t now_ms, bool detect_now, bool instant) {
    const int w = in.width;
    const int h = in.height;
    if (instant) {
        for (Track& t : tracks_) {
            t.tracker.reset();
            t.tracker.set_config(tracker_config(true));
            t.last = TrackedFace{};
            reset_eyes(t);
        }
    }
    if (!detect_now) {
        for (Track& t : tracks_) {
            t.last = t.tracker.advance(w, h, now_ms);
        }
        return;
    }

    observations_.clear();
    const std::vector<FaceBox> boxes = detector_.detect_rgb(in.data.data(), w, h, opt_.face_conf);
    for (const FaceBox& b : boxes) {
        if (!b.has_landmarks) {
            continue;
        }
        FaceObservation o;
        o.x = b.x1;
        o.y = b.y1;
        o.w = b.width();
        o.h = b.height();
        o.score = b.score;
        for (size_t i = 0; i < 5; ++i) {
            o.landmarks[i] = Vec2{b.landmarks[i].x, b.landmarks[i].y};
        }
        observations_.push_back(o);
    }

    if (tracks_.size() == 1) {
        // The tracker itself picks and follows the main face.
        tracks_[0].last = tracks_[0].tracker.update(observations_, w, h, now_ms);
    } else {
        // One observation per tracker: continuing tracks first claim the face
        // they overlap, free trackers then take the remaining faces by size
        // (the detector returns them largest first).
        constexpr size_t kNone = static_cast<size_t>(-1);
        std::vector<size_t> assigned(tracks_.size(), kNone);
        std::vector<bool> used(observations_.size(), false);
        for (size_t ti = 0; ti < tracks_.size(); ++ti) {
            const TrackedFace& last = tracks_[ti].last;
            if (!(last.detected || last.holding)) {
                continue;
            }
            double best = 0.0;
            for (size_t oi = 0; oi < observations_.size(); ++oi) {
                if (used[oi]) {
                    continue;
                }
                const FaceObservation& f = observations_[oi];
                double score = box_iou(last, f);
                const double size = std::max(last.box_w, last.box_h);
                const double dist = std::hypot(f.x + f.w * 0.5 - (last.box_x + last.box_w * 0.5),
                                               f.y + f.h * 0.5 - (last.box_y + last.box_h * 0.5));
                if (score < 0.1 && size > 0.0 && dist < 0.5 * size) {
                    score = 0.1;
                }
                if (score >= 0.1 && score > best) {
                    best = score;
                    assigned[ti] = oi;
                }
            }
            if (assigned[ti] != kNone) {
                used[assigned[ti]] = true;
            }
        }
        for (size_t ti = 0; ti < tracks_.size(); ++ti) {
            const TrackedFace& last = tracks_[ti].last;
            if (assigned[ti] != kNone || last.detected || last.holding) {
                continue;
            }
            for (size_t oi = 0; oi < observations_.size(); ++oi) {
                if (!used[oi]) {
                    used[oi] = true;
                    assigned[ti] = oi;
                    break;
                }
            }
        }
        for (size_t ti = 0; ti < tracks_.size(); ++ti) {
            std::span<const FaceObservation> one;
            if (assigned[ti] != kNone) {
                one = std::span<const FaceObservation>(&observations_[assigned[ti]], 1);
            }
            tracks_[ti].last = tracks_[ti].tracker.update(one, w, h, now_ms);
        }
    }

    if (instant) {
        for (Track& t : tracks_) {
            t.tracker.set_config(tracker_config(false));
        }
    }
}

void FrameProcessor::process(FrameRGB& in, int64_t now_ms, const RenderSettings& settings, FrameRGB& out,
                             FrameStats& stats) {
    const auto t_start = Clock::now();
    stats = FrameStats{};

    poll_loader(settings.style);
    if (settings.style != failed_style_) {
        failed_style_ = nullptr; // the request changed: that style may be tried again later
    }
    if (!opt_.one_shot && settings.style != nullptr && nets_ && settings.style != nets_->info &&
        settings.style != failed_style_) {
        request_style(*settings.style, false);
    }

    const int w = in.width;
    const int h = in.height;
    const size_t bytes = static_cast<size_t>(w) * static_cast<size_t>(h) * 3;
    if (w <= 0 || h <= 0 || in.data.size() != bytes) {
        std::swap(in, out);
        return;
    }
    last_w_ = w;
    last_h_ = h;

    if (settings.mirror) {
        mirror_horizontal_rgb(in.data.data(), w, h, w * 3, opt_.threads);
    }

    const float strength = std::isfinite(settings.strength) ? std::clamp(settings.strength, 0.0f, 1.0f) : 1.0f;
    if (!settings.stylize || strength <= 0.0f || !nets_) {
        std::swap(in, out);
        has_last_ = false; // tracking restarts when stylization comes back
        stats.total_ms = ms_since(t_start);
        return;
    }

    const bool resumed = !has_last_ || now_ms < last_ms_ ||
                         saturating_sub_i64(now_ms, last_done_ms_) > kResumeGapMs;
    const bool mirror_changed = has_last_ && settings.mirror != last_mirror_;
    has_last_ = true;
    last_ms_ = now_ms;
    last_mirror_ = settings.mirror;

    out.width = w;
    out.height = h;
    out.data.resize(bytes);

    if (nets_->info->full_frame()) {
        bool failed = false;
        process_full_frame(in, settings, strength, resumed, mirror_changed, out, stats, failed);
        ++frame_index_;
        stats.stylized = !failed;
        stats.total_ms = ms_since(t_start);
        last_done_ms_ = saturating_add_i64(now_ms, static_cast<int64_t>(stats.total_ms));
        note_inference_result(failed);
        return;
    }

    // Eyes-only region: the camera frame stays as it is, so no background model.
    const bool eyes = settings.eyes_only;
    const bool eyes_changed = eyes != std::exchange(last_eyes_, eyes);

    // Background: start it first so it overlaps with detection and the face path.
    const bool want_bg = !eyes && settings.background_stylized && nets_->bg != nullptr;
    bool bg_posted = false;
    if (!want_bg) {
        // Whatever is cached shows the scene as it was before the background was
        // switched off: never reuse it when the background comes back.
        bg_cache_valid_ = false;
    }
    if (want_bg) {
        background_dims(*nets_->info, w, h, bg_w_, bg_h_);
        const bool cache_usable = bg_cache_valid_ && bg_cache_w_ == bg_w_ && bg_cache_h_ == bg_h_ &&
                                  !resumed && !mirror_changed;
        bg_infer_ = !cache_usable || (frame_index_ % static_cast<uint64_t>(opt_.bg_every)) == 0;
        bg_src_ = in.data.data();
        bg_dst_ = out.data.data();
        bg_frame_w_ = w;
        bg_frame_h_ = h;
        bg_err_.clear();
        bg_job_ms_ = 0.0;
        if (worker_) {
            worker_->post([this] { run_background(); });
            bg_posted = true;
        } else {
            run_background();
        }
    }

    // Faces: detect / track, then crop and stylize every visible face.
    auto t0 = Clock::now();
    // Frames rendered by a full-frame style never reached the trackers: what
    // they still hold is as stale as after a pause.
    const bool restart = std::exchange(restart_tracking_, false);
    const bool detect_now = resumed || mirror_changed || restart || force_detect_ ||
                            (frame_index_ % static_cast<uint64_t>(opt_.detect_every)) == 0;
    force_detect_ = false;
    // A mirror flip moves every face: restart tracking like after a pause, or
    // the trackers would hold the old placement until their hold time runs out.
    track_faces(in, now_ms, detect_now, resumed || mirror_changed || restart);
    if (detect_now) {
        stats.detect_ms = ms_since(t0);
    }

    const int size = nets_->crop.size;
    const size_t crop_bytes = static_cast<size_t>(size) * size * 3;
    bool failed = false;
    for (Track& t : tracks_) {
        t.ready = false;
        if (!t.last.visible || eyes_changed) {
            reset_eyes(t); // face lost, or the region was just switched
        }
        if (!t.last.visible) {
            continue;
        }
        t0 = Clock::now();
        t.crop.resize(crop_bytes);
        const bool warped = warp_affine_rgb(in.data.data(), w, h, w * 3, t.crop.data(), size, size, size * 3,
                                            t.last.crop_to_frame, nets_->border, kWhite, 0, opt_.threads);
        stats.composite_ms += ms_since(t0);
        if (!warped) {
            continue;
        }
        t0 = Clock::now();
        std::string err;
        if (run_net(nets_->head, t.crop.data(), size, size, t.stylized, err)) {
            t.ready = t.stylized.size() == crop_bytes;
        } else {
            failed = true;
            set_warning("head stylizer: " + err);
        }
        stats.head_ms += ms_since(t0);
        if (t.ready && eyes) {
            t0 = Clock::now();
            prepare_eye_patches(t, detect_now, now_ms);
            stats.composite_ms += ms_since(t0);
        }
    }

    bool bg_done = false;
    if (want_bg) {
        if (bg_posted) {
            worker_->wait();
        }
        bg_done = bg_ok_;
        stats.bg_ms = bg_job_ms_;
        if (!bg_done) {
            failed = true;
            set_warning(bg_err_.empty() ? std::string("background stylizer failed") : bg_err_);
        }
    }
    t0 = Clock::now();
    if (!bg_done) {
        std::memcpy(out.data.data(), in.data.data(), bytes);
    }
    stats.background_stylized = bg_done;

    // With a stylized background the whole frame is blended with the original
    // afterwards; otherwise the strength goes straight into the face paste.
    const float face_strength = bg_done ? 1.0f : strength;
    for (Track& t : tracks_) {
        if (!t.ready) {
            continue;
        }
        if (composite_face(out.data.data(), w, h, w * 3, t.stylized.data(), size, size, size * 3,
                           eyes ? t.eye_alpha.data() : nets_->mask.data(), size, t.last.crop_to_frame,
                           face_strength, t.last.fade,
                           opt_.threads)) {
            ++stats.faces;
        }
    }
    if (bg_done && strength < 1.0f) {
        blend_frames(out.data.data(), w * 3, in.data.data(), w * 3, out.data.data(), w * 3, w, h, strength, 3,
                     opt_.threads);
    }
    stats.composite_ms += ms_since(t0);

    stats.eyes_only = eyes;
    ++frame_index_;
    stats.stylized = !failed;
    stats.total_ms = ms_since(t_start);
    last_done_ms_ = saturating_add_i64(now_ms, static_cast<int64_t>(stats.total_ms));
    note_inference_result(failed);
}

// A full-frame style: its one network redraws a downscaled copy of the frame.
void FrameProcessor::process_full_frame(FrameRGB& in, const RenderSettings& settings, float strength,
                                        bool resumed, bool mirror_changed, FrameRGB& out, FrameStats& stats,
                                        bool& failed) {
    (void)settings; // background and region do not apply
    const int w = in.width;
    const int h = in.height;
    const size_t bytes = static_cast<size_t>(w) * static_cast<size_t>(h) * 3;
    stats.full_frame = true;
    restart_tracking_ = true;
    last_eyes_ = false;
    for (Track& t : tracks_) {
        t.ready = false;
    }

    background_dims(*nets_->info, w, h, bg_w_, bg_h_);
    const bool cache_usable = bg_cache_valid_ && bg_cache_w_ == bg_w_ && bg_cache_h_ == bg_h_ && !resumed &&
                              !mirror_changed;
    bg_infer_ = !cache_usable || (frame_index_ % static_cast<uint64_t>(opt_.bg_every)) == 0;
    bg_src_ = in.data.data();
    bg_dst_ = out.data.data();
    bg_frame_w_ = w;
    bg_frame_h_ = h;
    bg_err_.clear();
    bg_job_ms_ = 0.0;
    bg_ok_ = false;
    if (bg_w_ > 0 && bg_h_ > 0) {
        run_background();
    } else {
        bg_err_ = "frame size not usable by the style";
    }
    stats.bg_ms = bg_job_ms_;
    stats.background_stylized = bg_ok_;

    const auto t0 = Clock::now();
    if (!bg_ok_) {
        failed = true;
        set_warning(bg_err_.empty() ? std::string("stylizer failed") : bg_err_);
        std::memcpy(out.data.data(), in.data.data(), bytes);
    } else if (strength < 1.0f) {
        blend_frames(out.data.data(), w * 3, in.data.data(), w * 3, out.data.data(), w * 3, w, h, strength, 3,
                     opt_.threads);
    }
    stats.composite_ms = ms_since(t0);
}

// The detector result the tracker matched on this frame's detection pass.
const FaceObservation* FrameProcessor::observation_of(const TrackedFace& face) const {
    if (!face.detected) {
        return nullptr;
    }
    for (const FaceObservation& o : observations_) {
        if (std::fabs(o.x - face.box_x) < 0.01f && std::fabs(o.y - face.box_y) < 0.01f &&
            std::fabs(o.w - face.box_w) < 0.01f && std::fabs(o.h - face.box_h) < 0.01f) {
            return &o;
        }
    }
    return nullptr;
}

// Eyes-only region, once per freshly stylized crop: place the two eye patches,
// match their colour to the original crop and build the paste mask.
void FrameProcessor::prepare_eye_patches(Track& t, bool detected_now, int64_t now_ms) {
    const int size = nets_->crop.size;
    if (t.eye_track_id != t.last.track_id) {
        reset_eyes(t); // another face took the track over
        t.eye_track_id = t.last.track_id;
    }
    const FaceObservation* obs = detected_now ? observation_of(t.last) : nullptr;
    EyePoints points = t.has_eye_points ? t.eye_points : template_eye_points(nets_->crop);
    if (obs != nullptr) {
        // The similarity fit only puts the eyes on the template on average: follow
        // the real ones, with hysteresis so a still head keeps identical masks.
        const EyePoints tracked = tracked_eye_points(nets_->crop, t.last.frame_to_crop, obs->landmarks);
        points = t.has_eye_points ? snap_eye_points(t.eye_points, tracked) : tracked;
        t.eye_weights = t.eye_fader.update(eye_visibility(obs->landmarks), now_ms);
    }
    const bool moved = !t.has_eye_points || points.left.x != t.eye_points.left.x ||
                       points.left.y != t.eye_points.left.y || points.right.x != t.eye_points.right.x ||
                       points.right.y != t.eye_points.right.y;
    if (moved || t.eye_masks.size != size) {
        t.eye_points = points;
        t.has_eye_points = true;
        t.eye_masks = make_eye_masks(size, points);
    }
    t.ready = false;
    if (!t.eye_masks.valid()) {
        return;
    }
    t.eye_matcher.apply(t.stylized.data(), size * 3, t.crop.data(), size * 3, t.eye_masks, now_ms);
    t.ready = combine_eye_masks(t.eye_masks, t.eye_weights.left, t.eye_weights.right, t.eye_alpha) &&
              t.eye_alpha.size() == static_cast<size_t>(size) * size;
}

} // namespace acam
