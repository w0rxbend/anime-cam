#include "features/face_tracker.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace acam {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kNominalDtSec = 1.0 / 30.0;
constexpr double kMaxDtSec = 0.25; // filter step is clamped to this
constexpr int kMaxFrameDim = 16384;

float finite_or(float v, float fallback, float lo, float hi) {
    if (!std::isfinite(v)) {
        return fallback;
    }
    return std::clamp(v, lo, hi);
}

int64_t clamp_ms(int64_t v, int64_t lo, int64_t hi) {
    return std::clamp(v, lo, hi);
}

FaceTrackerConfig sanitize(const FaceTrackerConfig& in) {
    const FaceTrackerConfig def{};
    FaceTrackerConfig c = in;
    c.smoothing = finite_or(in.smoothing, def.smoothing, 0.0f, 4.0f);
    c.hold_ms = clamp_ms(in.hold_ms, 0, 60'000);
    c.fade_out_ms = clamp_ms(in.fade_out_ms, 0, 10'000);
    c.fade_in_ms = clamp_ms(in.fade_in_ms, 0, 10'000);
    c.position_min_cutoff_hz = finite_or(in.position_min_cutoff_hz, def.position_min_cutoff_hz, 0.01f, 120.0f);
    c.position_beta = finite_or(in.position_beta, def.position_beta, 0.0f, 1000.0f);
    c.shape_min_cutoff_hz = finite_or(in.shape_min_cutoff_hz, def.shape_min_cutoff_hz, 0.01f, 120.0f);
    c.shape_beta = finite_or(in.shape_beta, def.shape_beta, 0.0f, 1000.0f);
    c.derivative_cutoff_hz = finite_or(in.derivative_cutoff_hz, def.derivative_cutoff_hz, 0.01f, 120.0f);
    c.deadzone = finite_or(in.deadzone, def.deadzone, 0.0f, 0.05f);
    c.match_iou = finite_or(in.match_iou, def.match_iou, 0.0f, 1.0f);
    c.match_center = finite_or(in.match_center, def.match_center, 0.0f, 4.0f);
    c.switch_area_ratio = finite_or(in.switch_area_ratio, def.switch_area_ratio, 1.0f, 100.0f);
    c.switch_after_ms = clamp_ms(in.switch_after_ms, 0, 600'000);
    c.reset_gap_ms = clamp_ms(in.reset_gap_ms, 50, 600'000);
    return c;
}

bool usable(const FaceObservation& f) {
    if (!std::isfinite(f.x) || !std::isfinite(f.y) || !std::isfinite(f.w) || !std::isfinite(f.h)) {
        return false;
    }
    constexpr float kLimit = 1.0e6f;
    if (!(f.w >= 1.0f) || !(f.h >= 1.0f) || f.w > kLimit || f.h > kLimit ||
        std::fabs(f.x) > kLimit || std::fabs(f.y) > kLimit) {
        return false;
    }
    for (const Vec2& p : f.landmarks) {
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || std::fabs(p.x) > kLimit || std::fabs(p.y) > kLimit) {
            return false;
        }
    }
    return true;
}

double iou(double ax, double ay, double aw, double ah, double bx, double by, double bw, double bh) {
    const double x0 = std::max(ax, bx);
    const double y0 = std::max(ay, by);
    const double x1 = std::min(ax + aw, bx + bw);
    const double y1 = std::min(ay + ah, by + bh);
    const double inter = std::max(0.0, x1 - x0) * std::max(0.0, y1 - y0);
    const double uni = aw * ah + bw * bh - inter;
    return uni > 0.0 ? inter / uni : 0.0;
}

// Backlash: move `out` towards `target` only by the amount the distance exceeds
// `radius`, so jitter smaller than the radius leaves `out` bit-identical.
void backlash(double& out, double target, double radius) {
    const double d = target - out;
    const double ad = std::fabs(d);
    if (ad > radius) {
        out += d * ((ad - radius) / ad);
    }
}

void backlash2(double& ox, double& oy, double tx, double ty, double radius) {
    const double dx = tx - ox;
    const double dy = ty - oy;
    const double dist = std::hypot(dx, dy);
    if (dist > radius) {
        const double k = (dist - radius) / dist;
        ox += dx * k;
        oy += dy * k;
    }
}

} // namespace

FaceTracker::FaceTracker(const FaceTrackerConfig& cfg, const CropSpec& crop)
    : cfg_(sanitize(cfg)), crop_(crop) {}

void FaceTracker::set_config(const FaceTrackerConfig& cfg) {
    cfg_ = sanitize(cfg);
}

void FaceTracker::set_crop(const CropSpec& crop) {
    if (crop == crop_) {
        return;
    }
    crop_ = crop;
    // The old transform belongs to another template: it must not be used for
    // the new model. Keep the track (box continuity, fade) and snap on the next
    // detection.
    has_transform_ = false;
    snap_ = true;
}

void FaceTracker::reset() {
    has_time_ = false;
    last_ms_ = 0;
    has_track_ = false;
    missed_ = false;
    snap_ = false;
    lost_since_ms_ = 0;
    last_pose_ms_ = 0;
    fade_ = 0.0;
    box_x_ = box_y_ = box_w_ = box_h_ = 0.0;
    has_challenger_ = false;
    challenger_since_ms_ = 0;
    fx_.reset();
    fy_.reset();
    fscale_.reset();
    frot_.reset();
    out_ = CropPose{};
    crop_to_frame_ = Affine{};
    frame_to_crop_ = Affine{};
    has_transform_ = false;
    // track_id_ keeps counting so ids stay unique for the tracker's lifetime.
}

double FaceTracker::begin_frame(int frame_w, int frame_h, int64_t now_ms) {
    frame_w = std::clamp(frame_w, 0, kMaxFrameDim);
    frame_h = std::clamp(frame_h, 0, kMaxFrameDim);
    if (frame_w != frame_w_ || frame_h != frame_h_) {
        reset();
        frame_w_ = frame_w;
        frame_h_ = frame_h;
    }
    if (!has_time_) {
        has_time_ = true;
        last_ms_ = now_ms;
        return 0.0;
    }
    if (now_ms < last_ms_) {
        // Clock went backwards (source restart, wrap): rebase, restart the hold
        // timer so nothing is stuck waiting for a time that already passed.
        last_ms_ = now_ms;
        lost_since_ms_ = std::min(lost_since_ms_, now_ms);
        last_pose_ms_ = std::min(last_pose_ms_, now_ms);
        challenger_since_ms_ = std::min(challenger_since_ms_, now_ms);
        return 0.0;
    }
    // Unsigned subtraction: no overflow even for extreme timestamps.
    const uint64_t gap = static_cast<uint64_t>(now_ms) - static_cast<uint64_t>(last_ms_);
    if (gap > static_cast<uint64_t>(cfg_.reset_gap_ms)) {
        reset();
        has_time_ = true;
        last_ms_ = now_ms;
        return 0.0;
    }
    last_ms_ = now_ms;
    return static_cast<double>(gap) / 1000.0;
}

void FaceTracker::remember_box(const FaceObservation& obs) {
    box_x_ = obs.x;
    box_y_ = obs.y;
    box_w_ = obs.w;
    box_h_ = obs.h;
}

void FaceTracker::adopt(const FaceObservation& obs, const CropPose& pose, int64_t now_ms) {
    last_pose_ms_ = now_ms;
    fx_.reset(pose.cx);
    fy_.reset(pose.cy);
    fscale_.reset(pose.log_scale);
    frot_.reset(pose.rotation);
    out_ = pose;
    remember_box(obs);
    has_challenger_ = false;
    snap_ = false;
    if (!has_track_) {
        ++track_id_;
    }
    has_track_ = true;
}

void FaceTracker::follow(const FaceObservation& obs, const CropPose& pose, int64_t now_ms) {
    remember_box(obs);
    // Time since the previous detection pass (not the previous frame: with
    // --detect-every N the filter only steps every Nth frame).
    const double dt_sec = now_ms > last_pose_ms_
        ? static_cast<double>(static_cast<uint64_t>(now_ms) - static_cast<uint64_t>(last_pose_ms_)) / 1000.0
        : 0.0;
    last_pose_ms_ = now_ms;
    const double s = static_cast<double>(cfg_.smoothing);
    if (s <= 0.0) {
        fx_.reset(pose.cx);
        fy_.reset(pose.cy);
        fscale_.reset(pose.log_scale);
        frot_.reset(pose.rotation);
        out_ = pose;
        return;
    }
    const double dt = std::clamp(dt_sec > 0.0 ? dt_sec : kNominalDtSec, 1.0e-3, kMaxDtSec);

    // Crop extent in frame pixels: normalises position speed.
    const double extent = std::max(1.0, static_cast<double>(crop_.size) * std::exp(fscale_.value()));
    const double d_cut = static_cast<double>(cfg_.derivative_cutoff_hz);
    const double pos_cut = static_cast<double>(cfg_.position_min_cutoff_hz) / s;
    const double pos_beta = static_cast<double>(cfg_.position_beta) / (s * extent);
    const double shape_cut = static_cast<double>(cfg_.shape_min_cutoff_hz) / s;
    const double shape_beta = static_cast<double>(cfg_.shape_beta) / s;
    fx_.set_params(pos_cut, pos_beta, d_cut);
    fy_.set_params(pos_cut, pos_beta, d_cut);
    fscale_.set_params(shape_cut, shape_beta, d_cut);
    frot_.set_params(shape_cut, shape_beta, d_cut);

    // Unwrap the measured angle onto the branch nearest to the filter state.
    double rot = pose.rotation;
    rot += 2.0 * kPi * std::round((frot_.value() - rot) / (2.0 * kPi));

    const double cx = fx_.filter(pose.cx, dt);
    const double cy = fy_.filter(pose.cy, dt);
    const double ls = fscale_.filter(pose.log_scale, dt);
    const double fr = frot_.filter(rot, dt);

    const double dz = static_cast<double>(cfg_.deadzone) * s;
    backlash2(out_.cx, out_.cy, cx, cy, dz * extent);
    // A rotation / scale change of e moves the crop border by e * extent / 2.
    backlash(out_.log_scale, ls, 2.0 * dz);
    backlash(out_.rotation, fr, 2.0 * dz);

    // Keep the stored angle bounded without changing the transform.
    if (std::fabs(out_.rotation) > 4.0 * kPi) {
        const double turns = 2.0 * kPi * std::round(out_.rotation / (2.0 * kPi));
        out_.rotation -= turns;
        frot_.offset(-turns);
    }
}

void FaceTracker::step_fade(double dt_sec, int64_t now_ms) {
    if (has_track_ && !missed_ && !has_transform_) {
        // Crop template just changed: wait for the next detection without
        // touching the opacity (make_result() reports "not visible" meanwhile).
        return;
    }
    bool want_visible = has_track_ && has_transform_;
    bool holding = false;
    if (has_track_ && missed_) {
        const uint64_t lost_for = now_ms >= lost_since_ms_
            ? static_cast<uint64_t>(now_ms) - static_cast<uint64_t>(lost_since_ms_)
            : 0;
        holding = true;
        if (lost_for > static_cast<uint64_t>(cfg_.hold_ms)) {
            want_visible = false;
        }
    }
    if (want_visible) {
        if (cfg_.fade_in_ms <= 0) {
            fade_ = 1.0;
        } else {
            fade_ = std::min(1.0, fade_ + dt_sec * 1000.0 / static_cast<double>(cfg_.fade_in_ms));
        }
    } else {
        if (cfg_.fade_out_ms <= 0 || !has_track_) {
            fade_ = 0.0;
        } else {
            fade_ = std::max(0.0, fade_ - dt_sec * 1000.0 / static_cast<double>(cfg_.fade_out_ms));
        }
        if (fade_ <= 0.0 && holding) {
            // Fully faded: the track is over; the next face starts a new one.
            has_track_ = false;
            missed_ = false;
            has_challenger_ = false;
        }
    }
    if (!std::isfinite(fade_)) {
        fade_ = 0.0;
    }
}

TrackedFace FaceTracker::make_result() const {
    TrackedFace r;
    r.track_id = track_id_;
    if (!has_track_ || !has_transform_) {
        return r;
    }
    r.detected = !missed_;
    r.holding = missed_;
    r.fade = static_cast<float>(std::clamp(fade_, 0.0, 1.0));
    r.visible = r.fade > 0.0f;
    r.frame_to_crop = frame_to_crop_;
    r.crop_to_frame = crop_to_frame_;
    r.center = Vec2{static_cast<float>(out_.cx), static_cast<float>(out_.cy)};
    r.scale = static_cast<float>(std::exp(out_.log_scale));
    r.rotation = static_cast<float>(out_.rotation);
    r.box_x = static_cast<float>(box_x_);
    r.box_y = static_cast<float>(box_y_);
    r.box_w = static_cast<float>(box_w_);
    r.box_h = static_cast<float>(box_h_);
    return r;
}

TrackedFace FaceTracker::advance(int frame_w, int frame_h, int64_t now_ms) {
    const double dt = begin_frame(frame_w, frame_h, now_ms);
    step_fade(dt, now_ms);
    return make_result();
}

TrackedFace FaceTracker::update(std::span<const FaceObservation> faces, int frame_w, int frame_h, int64_t now_ms) {
    const double dt = begin_frame(frame_w, frame_h, now_ms);

    // Largest usable face overall, the best continuation of the current track,
    // and the largest usable face that is not that continuation.
    const FaceObservation* largest = nullptr;
    double largest_area = 0.0;
    const FaceObservation* match = nullptr;
    double match_score = -1.0;
    CropPose match_pose{};
    CropPose largest_pose{};

    const double tcx = box_x_ + box_w_ * 0.5;
    const double tcy = box_y_ + box_h_ * 0.5;
    const double tsize = std::max(box_w_, box_h_);

    for (const FaceObservation& f : faces) {
        if (!usable(f)) {
            continue;
        }
        CropPose pose;
        if (!crop_pose(crop_, f.landmarks, pose)) {
            continue;
        }
        const double area = static_cast<double>(f.w) * static_cast<double>(f.h);
        if (largest == nullptr || area > largest_area) {
            largest = &f;
            largest_area = area;
            largest_pose = pose;
        }
        if (has_track_) {
            const double overlap = iou(box_x_, box_y_, box_w_, box_h_, f.x, f.y, f.w, f.h);
            const double dist = std::hypot(f.x + f.w * 0.5 - tcx, f.y + f.h * 0.5 - tcy);
            const double reach = static_cast<double>(cfg_.match_center) * tsize;
            const bool near = tsize > 0.0 && dist <= reach;
            if (overlap >= static_cast<double>(cfg_.match_iou) || near) {
                const double score = overlap + (reach > 0.0 ? std::max(0.0, 1.0 - dist / reach) : 0.0);
                if (score > match_score) {
                    match = &f;
                    match_score = score;
                    match_pose = pose;
                }
            }
        }
    }

    if (has_track_ && match != nullptr) {
        // Does a clearly bigger face deserve to take over?
        const FaceObservation* challenger = nullptr;
        CropPose challenger_pose{};
        const double match_area = static_cast<double>(match->w) * static_cast<double>(match->h);
        if (largest != match && largest != nullptr &&
            largest_area > match_area * static_cast<double>(cfg_.switch_area_ratio)) {
            challenger = largest;
            challenger_pose = largest_pose;
        }
        bool switched = false;
        if (challenger != nullptr) {
            const bool same = has_challenger_ &&
                iou(chal_x_, chal_y_, chal_w_, chal_h_, challenger->x, challenger->y, challenger->w, challenger->h) > 0.1;
            if (!same) {
                has_challenger_ = true;
                challenger_since_ms_ = now_ms;
            }
            chal_x_ = challenger->x;
            chal_y_ = challenger->y;
            chal_w_ = challenger->w;
            chal_h_ = challenger->h;
            const uint64_t since = now_ms >= challenger_since_ms_
                ? static_cast<uint64_t>(now_ms) - static_cast<uint64_t>(challenger_since_ms_)
                : 0;
            if (since >= static_cast<uint64_t>(cfg_.switch_after_ms)) {
                has_track_ = false; // new id
                adopt(*challenger, challenger_pose, now_ms);
                switched = true;
            }
        } else {
            has_challenger_ = false;
        }
        if (!switched) {
            if (snap_ || !fx_.initialized()) {
                adopt(*match, match_pose, now_ms);
            } else {
                follow(*match, match_pose, now_ms);
            }
        }
        missed_ = false;
    } else if (has_track_) {
        // Tracked face not seen. Hold; other faces are ignored until the hold
        // time is over so a short dropout does not hand the track to a bystander.
        if (!missed_) {
            missed_ = true;
            lost_since_ms_ = now_ms;
        }
        const uint64_t lost_for = now_ms >= lost_since_ms_
            ? static_cast<uint64_t>(now_ms) - static_cast<uint64_t>(lost_since_ms_)
            : 0;
        if (largest != nullptr && lost_for > static_cast<uint64_t>(cfg_.hold_ms)) {
            has_track_ = false; // new id
            adopt(*largest, largest_pose, now_ms);
            missed_ = false;
        }
    } else if (largest != nullptr) {
        adopt(*largest, largest_pose, now_ms);
        missed_ = false;
    }

    if (has_track_ && !missed_) {
        has_transform_ = pose_to_transforms(out_, crop_.size, crop_to_frame_, frame_to_crop_);
        if (!has_transform_) {
            // Should be unreachable (poses are validated); never emit garbage.
            reset();
            has_time_ = true;
            last_ms_ = now_ms;
        }
    }

    step_fade(dt, now_ms);
    return make_result();
}

} // namespace acam
