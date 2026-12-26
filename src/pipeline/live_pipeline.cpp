#include "pipeline/live_pipeline.hpp"

#include "core/format_utils.hpp"
#include "pipeline/signal_mask.hpp"

#include <algorithm>
#include <chrono>

namespace acam {

namespace {

using Clock = std::chrono::steady_clock;

int64_t steady_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now().time_since_epoch()).count();
}

void ema(double& acc, double sample, bool first) {
    constexpr double kAlpha = 0.15;
    acc = first ? sample : acc + kAlpha * (sample - acc);
}

} // namespace

LivePipeline::LivePipeline(FrameProcessor& processor, StreamServer* server, V4L2Output* loopback,
                           const LiveOptions& options, const RenderSettings& initial)
    : processor_(processor), server_(server), loopback_(loopback), opt_(options), settings_(initial) {
    if (settings_.style == nullptr) {
        settings_.style = processor_.active_style();
    }
    status_.backend = processor_.backend_label();
    status_.style = settings_.style ? std::string(settings_.style->name) : std::string();
    status_.active_style = status_.style;
    status_.stylize = settings_.stylize;
    status_.strength = settings_.strength;
    status_.mirror = settings_.mirror;
    status_.background_stylized = settings_.background_stylized;
    status_.eyes_only = settings_.eyes_only;
}

LivePipeline::~LivePipeline() {
    stop();
}

void LivePipeline::start() {
    if (started_) {
        return;
    }
    started_ = true;
    stop_.store(false, std::memory_order_release);
    in_slot_.reopen();
    out_slot_.reopen();
    ScopedStopSignalMask sig_mask;
    vision_thread_ = std::thread([this] {
        block_stop_signals_in_this_thread();
        vision_loop();
    });
    sink_thread_ = std::thread([this] {
        block_stop_signals_in_this_thread();
        sink_loop();
    });
}

void LivePipeline::stop() {
    if (!started_) {
        return;
    }
    stop_.store(true, std::memory_order_release);
    in_slot_.close();
    out_slot_.close();
    if (vision_thread_.joinable()) {
        vision_thread_.join();
    }
    if (sink_thread_.joinable()) {
        sink_thread_.join();
    }
    started_ = false;
}

void LivePipeline::submit(PipelineFrame& frame) {
    in_slot_.publish(frame);
}

bool LivePipeline::has_consumer() const {
    if (opt_.always_process) {
        return true;
    }
    if (loopback_ != nullptr && loopback_->is_open()) {
        return true;
    }
    return server_ != nullptr && server_->wants_video_frame();
}

void LivePipeline::push_message(std::string text) {
    std::lock_guard<std::mutex> lk(messages_mu_);
    if (messages_.size() < 32) {
        messages_.push_back(std::move(text));
    }
}

std::vector<std::string> LivePipeline::take_messages() {
    std::lock_guard<std::mutex> lk(messages_mu_);
    std::vector<std::string> out;
    out.swap(messages_);
    return out;
}

void LivePipeline::apply_control(const ControlRequest& request) {
    std::string note;
    {
        std::lock_guard<std::mutex> lk(settings_mu_);
        if (request.style) {
            if (const StyleInfo* style = find_style(*request.style)) {
                if (style == settings_.style || processor_.store().style_available(*style)) {
                    settings_.style = style;
                } else {
                    note = "ignored style request: " + processor_.store().style_missing_error(*style);
                }
            } else {
                note = "ignored unknown style '" + *request.style + "' (available: " + style_names_csv() + ")";
            }
        }
        if (request.stylize) {
            settings_.stylize = *request.stylize;
        }
        if (request.strength) {
            settings_.strength = clamp_finite(*request.strength, 0.0f, 1.0f, settings_.strength);
        }
        if (request.mirror) {
            settings_.mirror = *request.mirror;
        }
        if (request.background) {
            if (is_valid_background(*request.background)) {
                settings_.background_stylized = (*request.background == kBackgroundStylized);
            } else {
                note = "ignored unknown background '" + *request.background + "' (stylized or original)";
            }
        }
        if (request.region) {
            if (is_valid_region(*request.region)) {
                settings_.eyes_only = (*request.region == kRegionEyes);
            } else {
                note = "ignored unknown region '" + *request.region + "' (face or eyes)";
            }
        }
    }
    if (!note.empty()) {
        push_message(std::move(note));
    }
}

LiveStatus LivePipeline::status() const {
    RenderSettings settings;
    {
        std::lock_guard<std::mutex> lk(settings_mu_);
        settings = settings_;
    }
    LiveStatus st;
    {
        std::lock_guard<std::mutex> lk(status_mu_);
        st = status_;
        if (st.stylized_frames > 0) {
            const double n = static_cast<double>(st.stylized_frames);
            st.avg_total_ms = sum_total_ms_ / n;
            st.avg_detect_ms = sum_detect_ms_ / n;
            st.avg_bg_ms = sum_bg_ms_ / n;
            st.avg_head_ms = sum_head_ms_ / n;
            st.avg_composite_ms = sum_composite_ms_ / n;
        }
    }
    st.style = settings.style ? std::string(settings.style->name) : st.active_style;
    st.stylize = settings.stylize;
    st.strength = settings.strength;
    st.mirror = settings.mirror;
    st.background_stylized = settings.background_stylized;
    st.eyes_only = settings.eyes_only;
    st.loading = st.style != st.active_style;
    st.dropped = in_slot_.dropped_count();
    return st;
}

std::string LivePipeline::telemetry_json(double capture_fps) const {
    const LiveStatus st = status();
    auto os = make_json_stream(2);
    os << "{\"fps\":" << sanitize_finite(static_cast<float>(st.fps))
       << ",\"stylize_ms\":" << sanitize_finite(static_cast<float>(st.stylize_ms))
       << ",\"face\":" << (st.faces > 0 ? "true" : "false")
       << ",\"faces\":" << st.faces
       << ",\"style\":";
    write_json_string(os, st.style);
    os << ",\"active_style\":";
    write_json_string(os, st.active_style);
    os << ",\"loading\":" << (st.loading ? "true" : "false") << ",\"backend\":";
    write_json_string(os, st.backend);
    os << ",\"stylize\":" << (st.stylize ? "true" : "false")
       << ",\"strength\":" << sanitize_finite(st.strength)
       << ",\"mirror\":" << (st.mirror ? "true" : "false")
       << ",\"background\":";
    write_json_string(os, st.background_stylized ? kBackgroundStylized : kBackgroundOriginal);
    os << ",\"region\":";
    write_json_string(os, st.eyes_only ? kRegionEyes : kRegionFace);
    os << ",\"detect_ms\":" << sanitize_finite(static_cast<float>(st.detect_ms))
       << ",\"bg_ms\":" << sanitize_finite(static_cast<float>(st.bg_ms))
       << ",\"head_ms\":" << sanitize_finite(static_cast<float>(st.head_ms))
       << ",\"composite_ms\":" << sanitize_finite(static_cast<float>(st.composite_ms))
       << ",\"encode_ms\":" << sanitize_finite(static_cast<float>(st.encode_ms))
       << ",\"capture_fps\":" << sanitize_finite(static_cast<float>(capture_fps))
       << ",\"idle\":" << (st.idle ? "true" : "false")
       << ",\"frames\":" << st.frames
       << ",\"dropped\":" << st.dropped << "}";
    return os.str();
}

void LivePipeline::vision_loop() {
    PipelineFrame frame;
    FrameRGB out;
    FrameStats fs;
    uint64_t processed = 0;
    uint64_t window_frames = 0;
    auto window_start = Clock::now();
    bool first_sample = true;
    int64_t last_warning_ms = 0;
    bool has_warned = false;

    uint64_t backend_epoch = processor_.backend_epoch();

    while (!stop_.load(std::memory_order_acquire)) {
        const bool got = in_slot_.wait_take(frame, 100);
        const bool active = has_consumer() && !finished_.load(std::memory_order_acquire);

        if (got && active) {
            // A frame that was started for an HTTP consumer is encoded even when
            // that consumer is gone by the time it is ready (a /snapshot.jpg
            // waiter that timed out): the next request then finds it cached.
            const bool for_http = server_ != nullptr && server_->wants_video_frame();
            RenderSettings settings;
            {
                std::lock_guard<std::mutex> lk(settings_mu_);
                settings = settings_;
            }
            processor_.process(frame.rgb, frame.t_ms, settings, out, fs);
            if (stop_.load(std::memory_order_acquire)) {
                break;
            }
            if (for_http) {
                encode_owed_.store(true, std::memory_order_release);
            }
            out_slot_.publish(out);
            ++processed;
            ++window_frames;

            std::string failed_style;
            std::string style_err;
            if (processor_.take_style_error(failed_style, style_err)) {
                // Fall back to the style that is still loaded.
                std::lock_guard<std::mutex> lk(settings_mu_);
                if (settings_.style != nullptr && settings_.style->name == failed_style) {
                    settings_.style = processor_.active_style();
                }
                push_message("could not switch style: " + style_err);
            }
            std::string warning = processor_.take_runtime_warning();
            if (!warning.empty()) {
                const int64_t now = steady_ms();
                if (!has_warned || now - last_warning_ms >= 5000) {
                    has_warned = true;
                    last_warning_ms = now;
                    push_message(std::move(warning));
                }
            }
            std::string notice = processor_.take_recovery_notice();
            if (!notice.empty()) {
                push_message(std::move(notice));
            }

            const StyleInfo* active_style = processor_.active_style();
            {
                std::lock_guard<std::mutex> lk(status_mu_);
                status_.frames = processed;
                status_.faces = fs.faces;
                status_.idle = false;
                if (active_style != nullptr && status_.active_style != active_style->name) {
                    status_.active_style = std::string(active_style->name);
                }
                if (backend_epoch != processor_.backend_epoch()) {
                    backend_epoch = processor_.backend_epoch();
                    status_.backend = processor_.backend_label();
                }
                if (fs.stylized) {
                    ema(status_.stylize_ms, fs.total_ms, first_sample);
                    ema(status_.detect_ms, fs.detect_ms, first_sample);
                    ema(status_.bg_ms, fs.bg_ms, first_sample);
                    ema(status_.head_ms, fs.head_ms, first_sample);
                    ema(status_.composite_ms, fs.composite_ms, first_sample);
                    first_sample = false;
                    ++status_.stylized_frames;
                    sum_total_ms_ += fs.total_ms;
                    sum_detect_ms_ += fs.detect_ms;
                    sum_bg_ms_ += fs.bg_ms;
                    sum_head_ms_ += fs.head_ms;
                    sum_composite_ms_ += fs.composite_ms;
                } else {
                    status_.stylize_ms = 0.0;
                    status_.detect_ms = status_.bg_ms = status_.head_ms = status_.composite_ms = 0.0;
                    first_sample = true;
                }
            }
            if (opt_.max_frames > 0 && processed >= opt_.max_frames) {
                finished_.store(true, std::memory_order_release);
            }
        }

        const auto now = Clock::now();
        const double dt = std::chrono::duration<double>(now - window_start).count();
        std::lock_guard<std::mutex> lk(status_mu_);
        // Idle means "no consumer", not "no frame lately": a slow source or
        // backend delivers frames more than a window apart while being watched.
        status_.idle = !active;
        if (!active) {
            status_.faces = 0;
        }
        // Close the window on two frames at the earliest (or after 2 s), so a
        // source slower than the window does not read as 0 FPS in between.
        if (dt >= 0.5 && (window_frames >= 2 || !active || dt >= 2.0)) {
            status_.fps = static_cast<double>(window_frames) / dt;
            window_frames = 0;
            window_start = now;
        }
    }
}

void LivePipeline::sink_loop() {
    JpegEncoder encoder;
    FrameRGB frame;
    std::vector<uint8_t> jpeg;
    bool first_encode = true;
    int64_t last_error_ms = 0;
    bool has_error = false;
    const auto report = [&](std::string text) {
        const int64_t now = steady_ms();
        if (!has_error || now - last_error_ms >= 5000) {
            has_error = true;
            last_error_ms = now;
            push_message(std::move(text));
        }
    };

    while (!stop_.load(std::memory_order_acquire)) {
        if (!out_slot_.wait_take(frame, 100)) {
            continue;
        }
        if (frame.width <= 0 || frame.height <= 0) {
            continue;
        }
        const bool owed = encode_owed_.exchange(false, std::memory_order_acq_rel);
        if (server_ != nullptr && (owed || server_->wants_video_frame())) {
            const auto t0 = Clock::now();
            std::string err;
            if (encoder.encode_rgb(frame.data.data(), frame.width, frame.height, opt_.jpeg_quality, jpeg,
                                   err, JpegSubsampling::S444)) {
                server_->publish_video(std::move(jpeg));
                jpeg = std::vector<uint8_t>();
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                std::lock_guard<std::mutex> lk(status_mu_);
                ema(status_.encode_ms, ms, first_encode);
                first_encode = false;
            } else {
                report("JPEG encode failed: " + err);
            }
        }
        if (loopback_ != nullptr && loopback_->is_open()) {
            if (frame.width != loopback_->width() || frame.height != loopback_->height()) {
                report("loopback " + loopback_->path() + " was opened for " +
                       std::to_string(loopback_->width()) + "x" + std::to_string(loopback_->height()) +
                       " but frames are now " + std::to_string(frame.width) + "x" +
                       std::to_string(frame.height) + "; not writing");
            } else {
                std::string err;
                if (!loopback_->write_rgb(frame.data.data(), frame.width, frame.height, err)) {
                    report("loopback write failed: " + err);
                }
            }
        }
    }
}

} // namespace acam
