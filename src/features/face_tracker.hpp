#pragma once

// Temporal stabilisation of the face crop.
//
// The stylizer networks are very sensitive to sub-pixel changes of their input
// crop: raw detector landmarks jitter by a fraction of a pixel per frame, which
// shows up as a shimmering cartoon face. FaceTracker picks one primary face,
// follows it across frames, filters the crop placement (centre, log-scale,
// rotation) with 1-Euro filters driven by real timestamps, and adds a small
// backlash dead-zone so that a still head yields a bit-identical transform.
// When the detector loses the face the last transform is held for a while and
// the stylized face is then faded out instead of popping.

#include "features/face_align.hpp"
#include "features/one_euro.hpp"

#include <cstdint>
#include <span>

namespace acam {

// One detector result in frame pixel coordinates.
struct FaceObservation {
    float x = 0.0f; // top-left corner of the box
    float y = 0.0f;
    float w = 0.0f;
    float h = 0.0f;
    float score = 0.0f;
    Landmarks5 landmarks{};
};

struct FaceTrackerConfig {
    // Master multiplier (AppConfig::smoothing): 0 = raw detector transform (no
    // filter, no dead-zone), 1 = default, up to 4 = very steady but laggier.
    float smoothing = 1.0f;

    // Keep the last transform this long after a detection pass first fails to
    // find the tracked face (measured from that pass, so it also works when
    // detection only runs every Nth frame).
    int64_t hold_ms = 350;
    int64_t fade_out_ms = 150; // then fade the stylized face out over this long
    int64_t fade_in_ms = 120;  // fade in when a face (re)appears; 0 = instantly (one-shot mode)

    // 1-Euro parameters at smoothing = 1. Position speed is measured in crop
    // extents per second, so the behaviour is independent of resolution and of
    // the distance to the camera. "shape" covers log-scale and rotation (rad).
    float position_min_cutoff_hz = 1.0f;
    float position_beta = 15.0f;
    float shape_min_cutoff_hz = 0.8f;
    float shape_beta = 8.0f;
    float derivative_cutoff_hz = 1.0f;

    // Backlash dead-zone as a fraction of the crop extent in the frame (0.002 of
    // a 400 px face crop = 0.8 px). Scaled by smoothing.
    float deadzone = 0.002f;

    // Continuity: a detection continues the track when its box overlaps the
    // tracked box by at least match_iou, or its centre lies within match_center
    // tracked-box sizes of the tracked centre.
    float match_iou = 0.15f;
    float match_center = 0.6f;

    // Another face takes over only after its box area has exceeded the tracked
    // face's by this factor continuously for switch_after_ms.
    float switch_area_ratio = 1.6f;
    int64_t switch_after_ms = 1000;

    // A gap between updates longer than this restarts tracking from scratch.
    int64_t reset_gap_ms = 1000;
};

struct TrackedFace {
    bool visible = false;  // transforms valid and fade > 0: composite the stylized face
    bool detected = false; // the tracked face was seen by the most recent detection pass
    bool holding = false;  // lost; the last transform is being held / faded out
    float fade = 0.0f;     // 0..1 opacity multiplier for the stylized face
    Affine frame_to_crop{}; // frame pixel -> crop pixel
    Affine crop_to_frame{}; // crop pixel -> frame pixel (use as dst_to_src when cutting the crop)
    Vec2 center{};          // frame position of the crop centre
    float scale = 1.0f;     // frame pixels per crop pixel
    float rotation = 0.0f;  // radians
    float box_x = 0.0f;     // last matched detector box (frame pixels)
    float box_y = 0.0f;
    float box_w = 0.0f;
    float box_h = 0.0f;
    uint64_t track_id = 0;  // increments whenever a new face is adopted (0 = none yet)
};

class FaceTracker {
public:
    explicit FaceTracker(const FaceTrackerConfig& cfg = FaceTrackerConfig{},
                         const CropSpec& crop = CropSpec{});

    // Replace the tuning. Out-of-range / non-finite values are clamped or
    // replaced by defaults. Does not disturb the current track.
    void set_config(const FaceTrackerConfig& cfg);
    const FaceTrackerConfig& config() const { return cfg_; }

    // Change the crop template (style switch). The current track continues; the
    // placement snaps to the new template on the next detection.
    void set_crop(const CropSpec& crop);
    const CropSpec& crop() const { return crop_; }

    // Forget everything (next face fades in again).
    void reset();

    // A detection pass ran on this frame: feed ALL faces it found (possibly
    // none). now_ms is the capture timestamp of the frame (any monotonic clock).
    TrackedFace update(std::span<const FaceObservation> faces, int frame_w, int frame_h, int64_t now_ms);

    // No detection pass on this frame (--detect-every N): keeps the transform,
    // only advances the hold / fade clock.
    TrackedFace advance(int frame_w, int frame_h, int64_t now_ms);

private:
    // Returns elapsed seconds since the previous call (0 on the first call or
    // when the clock went backwards); resets on resolution change / long gaps.
    double begin_frame(int frame_w, int frame_h, int64_t now_ms);
    // reset(), but with the frame clock already running at now_ms.
    void restart_at(int64_t now_ms);
    // Put the filters and the emitted pose on `pose` (zero speed, no dead-zone).
    void snap_to(const CropPose& pose);
    struct Candidates; // face_tracker.cpp
    Candidates select_candidates(std::span<const FaceObservation> faces) const;
    void adopt(const FaceObservation& obs, const CropPose& pose, int64_t now_ms);
    void follow(const FaceObservation& obs, const CropPose& pose, int64_t now_ms);
    // A clearly bigger face showed up next to the tracked one: time how long it
    // stays, and adopt it after switch_after_ms. True when the track switched.
    bool challenge(const FaceObservation& challenger, const CropPose& pose, int64_t now_ms);
    void remember_box(const FaceObservation& obs);
    // Detector box in frame pixels (top-left corner and size).
    struct Box {
        double x = 0.0;
        double y = 0.0;
        double w = 0.0;
        double h = 0.0;
    };
    static Box box_of(const FaceObservation& obs);
    // Intersection over union (0 when both boxes are empty).
    static double iou(const Box& a, const Box& b);
    void step_fade(double dt_sec, int64_t now_ms);
    TrackedFace make_result() const;

    FaceTrackerConfig cfg_{};
    CropSpec crop_{};

    int frame_w_ = 0;
    int frame_h_ = 0;
    bool has_time_ = false;
    int64_t last_ms_ = 0;

    bool has_track_ = false;   // out_ / box_ describe a face
    bool missed_ = false;      // the most recent detection pass did not see it
    bool snap_ = false;        // re-initialise the filters on the next detection
    int64_t lost_since_ms_ = 0; // time of the first detection pass that missed it
    int64_t last_pose_ms_ = 0; // time of the last filter step (detection passes only)
    uint64_t track_id_ = 0;
    double fade_ = 0.0;

    Box box_{}; // last matched detector box of the tracked face

    bool has_challenger_ = false;
    int64_t challenger_since_ms_ = 0;
    Box challenger_box_{}; // where the challenger was on the previous pass

    OneEuroFilter fx_, fy_, fscale_, frot_;
    CropPose out_{}; // emitted (dead-zoned) pose
    Affine crop_to_frame_{};
    Affine frame_to_crop_{};
    bool has_transform_ = false;
};

} // namespace acam
