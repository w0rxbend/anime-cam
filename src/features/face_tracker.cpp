#include "features/face_tracker.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace acam {

namespace {

constexpr double kPi = std::numbers::pi;
constexpr double kNominalDtSec = 1.0 / 30.0;
constexpr double kMaxDtSec = 0.25; // filter step is clamped to this
constexpr int kMaxFrameDim = 16384;
// Two successive challenger boxes overlapping by more than this are the same face.
constexpr double kChallengerIou = 0.1;

float finite_or(float v, float fallback, float lo, float hi) {
    if (!std::isfinite(v)) {
        return fallback;
    }
    return std::clamp(v, lo, hi);
}

int64_t clamp_ms(int64_t v, int64_t lo, int64_t hi) {
    return std::clamp(v, lo, hi);
}

// Milliseconds from `since` to `now`, 0 when the clock went backwards. Unsigned
// subtraction: no overflow even for extreme timestamps.
uint64_t elapsed_ms(int64_t now, int64_t since) {
    return now >= since ? static_cast<uint64_t>(now) - static_cast<uint64_t>(since) : 0;
}

double box_area(const FaceObservation& f) {
    return static_cast<double>(f.w) * static_cast<double>(f.h);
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

FaceTracker::Box FaceTracker::box_of(const FaceObservation& obs) {
    return Box{obs.x, obs.y, obs.w, obs.h};
}

double FaceTracker::iou(const Box& a, const Box& b) {
    const double x0 = std::max(a.x, b.x);
    const double y0 = std::max(a.y, b.y);
    const double x1 = std::min(a.x + a.w, b.x + b.w);
    const double y1 = std::min(a.y + a.h, b.y + b.h);
    const double inter = std::max(0.0, x1 - x0) * std::max(0.0, y1 - y0);
    const double uni = a.w * a.h + b.w * b.h - inter;
    return uni > 0.0 ? inter / uni : 0.0;
}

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
    box_ = Box{};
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

void FaceTracker::restart_at(int64_t now_ms) {
    reset();
    has_time_ = true;
    last_ms_ = now_ms;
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
    const uint64_t gap = elapsed_ms(now_ms, last_ms_);
    if (gap > static_cast<uint64_t>(cfg_.reset_gap_ms)) {
        restart_at(now_ms);
        return 0.0;
    }
    last_ms_ = now_ms;
    return static_cast<double>(gap) / 1000.0;
}

void FaceTracker::remember_box(const FaceObservation& obs) {
    box_ = box_of(obs);
}

void FaceTracker::snap_to(const CropPose& pose) {
    fx_.reset(pose.cx);
    fy_.reset(pose.cy);
    fscale_.reset(pose.log_scale);
    frot_.reset(pose.rotation);
    out_ = pose;
}

void FaceTracker::adopt(const FaceObservation& obs, const CropPose& pose, int64_t now_ms) {
    last_pose_ms_ = now_ms;
    snap_to(pose);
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
    const double dt_sec = static_cast<double>(elapsed_ms(now_ms, last_pose_ms_)) / 1000.0;
    last_pose_ms_ = now_ms;
    const double s = static_cast<double>(cfg_.smoothing);
    if (s <= 0.0) {
        snap_to(pose);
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
        holding = true;
        if (elapsed_ms(now_ms, lost_since_ms_) > static_cast<uint64_t>(cfg_.hold_ms)) {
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
    r.box_x = static_cast<float>(box_.x);
    r.box_y = static_cast<float>(box_.y);
    r.box_w = static_cast<float>(box_.w);
    r.box_h = static_cast<float>(box_.h);
    return r;
}

TrackedFace FaceTracker::advance(int frame_w, int frame_h, int64_t now_ms) {
    const double dt = begin_frame(frame_w, frame_h, now_ms);
    step_fade(dt, now_ms);
    return make_result();
}

// What one detection pass offers the tracker: the largest usable face overall
// and the best continuation of the current track (null when there is none).
struct FaceTracker::Candidates {
    const FaceObservation* largest = nullptr;
    double largest_area = 0.0;
    CropPose largest_pose{};
    const FaceObservation* match = nullptr;
    CropPose match_pose{};
};

FaceTracker::Candidates FaceTracker::select_candidates(std::span<const FaceObservation> faces) const {
    Candidates found;
    double match_score = -1.0;

    const double tcx = box_.x + box_.w * 0.5;
    const double tcy = box_.y + box_.h * 0.5;
    const double tsize = std::max(box_.w, box_.h);

    for (const FaceObservation& f : faces) {
        if (!usable(f)) {
            continue;
        }
        CropPose pose;
        if (!crop_pose(crop_, f.landmarks, pose)) {
            continue;
        }
        const double area = box_area(f);
        if (found.largest == nullptr || area > found.largest_area) {
            found.largest = &f;
            found.largest_area = area;
            found.largest_pose = pose;
        }
        if (has_track_) {
            const double overlap = iou(box_, box_of(f));
            const double dist = std::hypot(f.x + f.w * 0.5 - tcx, f.y + f.h * 0.5 - tcy);
            const double reach = static_cast<double>(cfg_.match_center) * tsize;
            const bool near = tsize > 0.0 && dist <= reach;
            if (overlap >= static_cast<double>(cfg_.match_iou) || near) {
                const double score = overlap + (reach > 0.0 ? std::max(0.0, 1.0 - dist / reach) : 0.0);
                if (score > match_score) {
                    found.match = &f;
                    match_score = score;
                    found.match_pose = pose;
                }
            }
        }
    }
    return found;
}

bool FaceTracker::challenge(const FaceObservation& challenger, const CropPose& pose, int64_t now_ms) {
    const Box box = box_of(challenger);
    const bool same = has_challenger_ && iou(challenger_box_, box) > kChallengerIou;
    if (!same) {
        has_challenger_ = true;
        challenger_since_ms_ = now_ms;
    }
    challenger_box_ = box;
    if (elapsed_ms(now_ms, challenger_since_ms_) < static_cast<uint64_t>(cfg_.switch_after_ms)) {
        return false;
    }
    has_track_ = false; // new id
    adopt(challenger, pose, now_ms);
    return true;
}

TrackedFace FaceTracker::update(std::span<const FaceObservation> faces, int frame_w, int frame_h, int64_t now_ms) {
    const double dt = begin_frame(frame_w, frame_h, now_ms);

    const Candidates found = select_candidates(faces);
    const FaceObservation* const largest = found.largest;
    const FaceObservation* const match = found.match;

    if (has_track_ && match != nullptr) {
        // Does a clearly bigger face deserve to take over?
        const bool challenged = largest != match && largest != nullptr &&
            found.largest_area > box_area(*match) * static_cast<double>(cfg_.switch_area_ratio);
        bool switched = false;
        if (challenged) {
            switched = challenge(*largest, found.largest_pose, now_ms);
        } else {
            has_challenger_ = false;
        }
        if (!switched) {
            if (snap_ || !fx_.initialized()) {
                adopt(*match, found.match_pose, now_ms);
            } else {
                follow(*match, found.match_pose, now_ms);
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
        if (largest != nullptr && elapsed_ms(now_ms, lost_since_ms_) > static_cast<uint64_t>(cfg_.hold_ms)) {
            has_track_ = false; // new id
            adopt(*largest, found.largest_pose, now_ms);
            missed_ = false;
        }
    } else if (largest != nullptr) {
        adopt(*largest, found.largest_pose, now_ms);
        missed_ = false;
    }

    if (has_track_ && !missed_) {
        has_transform_ = pose_to_transforms(out_, crop_.size, crop_to_frame_, frame_to_crop_);
        if (!has_transform_) {
            // Should be unreachable (poses are validated); never emit garbage.
            restart_at(now_ms);
        }
    }

    step_fade(dt, now_ms);
    return make_result();
}

} // namespace acam
