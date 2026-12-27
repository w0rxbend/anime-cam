#pragma once

// Building blocks of the EYES-ONLY mode: the head network still stylizes the
// whole aligned crop, but only two feathered patches around the eyes are pasted
// into the otherwise untouched camera frame.
//
// Per frame the pipeline does (the background network is not run at all):
//
//   EyePoints  pts   = template_eye_points(spec);            // or tracked_eye_points()
//   EyeMasks   masks = make_eye_masks(spec.size, pts);       // cache while pts are unchanged
//   ... cut `original` crop, run the head network -> `stylized` crop ...
//   matcher.apply(stylized, stride, original, stride, masks, now_ms);
//   EyeWeights w = fader.update(eye_visibility(landmarks), now_ms);
//   combine_eye_masks(masks, w.left, w.right, alpha);
//   composite_face(frame /* ORIGINAL pixels */, ..., stylized, ..., alpha.data(), size,
//                  tracked.crop_to_frame, strength, tracked.fade);
//
// Everything here is plain CPU code on interleaved 8-bit, 3-channel images (the
// channel order is irrelevant). "left" / "right" are the left / right side of
// the IMAGE, like Landmarks5.

#include "features/face_align.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace acam {

// Eye centres in crop pixel coordinates (integer values at pixel centres).
struct EyePoints {
    Vec2 left{};
    Vec2 right{};

    // Euclidean distance between the two eyes (0 when not finite).
    float distance() const;
};

// Where the alignment template puts the eyes: the first two points of
// dctnet_reference_points(size, scale) / ffhq_reference_points(size, scale).
// For the DCT-Net 288 crop that is (111.78, 137.63) and (179.74, 137.25).
EyePoints template_eye_points(const CropSpec& spec);

// Where the eyes of THIS face really are inside the crop: the detector's eye
// landmarks mapped through frame_to_crop. The 5-point similarity fit only puts
// the eyes on the template on average, so for a turned head they sit a few crop
// pixels away from it. Each eye is kept within max_shift inter-eye distances of
// its template position (0 = always the template); non-finite input falls back
// to the template. The result follows the raw landmarks, so quantise or filter
// it (snap_eye_points) before rebuilding masks from it every frame.
EyePoints tracked_eye_points(const CropSpec& spec, const Affine& frame_to_crop, const Landmarks5& landmarks,
                             float max_shift = 0.2f);

// Hysteresis for tracked_eye_points(): returns `previous` unless one of the eyes
// moved by more than `deadzone` crop pixels, so a still head keeps bit-identical
// masks. A non-finite `previous` is replaced by `current`.
EyePoints snap_eye_points(const EyePoints& previous, const EyePoints& current, float deadzone = 1.5f);

// Shape of one eye patch. Radii are in units of the inter-eye distance so the
// same numbers work for every crop convention (the DCT-Net 288 template has the
// eyes 67.96 px apart: rx = 0.50 is 34 px, ry = 0.34 is 23 px).
//   d     = sqrt(((x - ex) / rx)^2 + ((y - ey + dy) / ry)^2)
//   alpha = smoothstep(clamp((1 - d) / feather, 0, 1))
// i.e. alpha is 0 on the ellipse, 1 inside the inner (1 - feather) part of it.
struct EyeMaskParams {
    float rx = 0.50f;      // horizontal half-axis
    float ry = 0.34f;      // vertical half-axis
    float feather = 0.60f; // 0 < feather <= 1: fraction of the radius used by the soft edge
    float raise = 0.02f;   // patch centre is moved up by this much (covers the upper lash line)

    friend bool operator==(const EyeMaskParams&, const EyeMaskParams&) = default;
};

// Inclusive-exclusive pixel rectangle.
struct PixelRect {
    int x0 = 0;
    int y0 = 0;
    int x1 = 0;
    int y1 = 0;

    bool empty() const { return x1 <= x0 || y1 <= y0; }
};

// One alpha plane per eye (size * size bytes each, stride = size) plus the
// bounding box of its non-zero pixels.
struct EyeMasks {
    int size = 0;
    std::vector<uint8_t> left;
    std::vector<uint8_t> right;
    PixelRect left_box{};
    PixelRect right_box{};

    bool valid() const;
};

// Both per-eye masks. Returns an invalid (size 0) object for crop_size <= 0 or
// > 8192; non-finite points / parameters give all-zero masks.
EyeMasks make_eye_masks(int crop_size, const EyePoints& eyes, const EyeMaskParams& params = EyeMaskParams{});

// out = max(left * weight_left, right * weight_right), resized to size * size.
// Weights are clamped to 0..1 (NaN = 0). False (out untouched) for invalid masks.
[[nodiscard]] bool combine_eye_masks(const EyeMasks& masks, float weight_left, float weight_right, std::vector<uint8_t>& out);

// Convenience: the combined mask in one call (empty vector on invalid size).
std::vector<uint8_t> make_eye_mask(int crop_size, const EyePoints& eyes,
                                   const EyeMaskParams& params = EyeMaskParams{},
                                   float weight_left = 1.0f, float weight_right = 1.0f);

// ---------------------------------------------------------- colour matching ----

struct EyeColorMatchConfig {
    // The statistics ring of an eye: pixels whose mask alpha lies in
    // (ring_lo, ring_hi) as a fraction of full alpha - the skin just around the
    // patch, where the stylized crop has to meet the camera frame.
    float ring_lo = 0.02f;
    float ring_hi = 0.50f;
    int min_ring_pixels = 8; // fewer usable pixels: that eye has no measurement

    // How the ring means are brought together, per channel:
    //   Offset: pixel + (original_mean - stylized_mean). Simple, but when the
    //           network paints much paler skin than the camera sees (a pale style on a
    //           dim face: 100 levels) the subtraction crushes iris and lashes
    //           into one black blob.
    //   Gain:   pixel * g + o with g = original_mean / stylized_mean limited to
    //           min_gain..max_gain and o the remainder, so the ring means still
    //           meet exactly. Behaves like relighting: dark stays dark, the
    //           iris keeps its contrast.
    enum class Mode { Offset, Gain } mode = Mode::Gain;
    float min_gain = 0.30f;
    float max_gain = 1.50f;

    // Exponential smoothing of the ring means: after dt the state has moved
    // 1 - exp(-dt / time_constant) of the way to the new measurement. <= 0 = off.
    int64_t time_constant_ms = 150;
    // A gap longer than this (or a clock going backwards) restarts the filter.
    int64_t reset_gap_ms = 500;
    // When (original_mean - stylized_mean) of a measurement is further than this
    // (8-bit levels, any channel) from the state it is taken at once: a lamp was
    // switched, that is not noise. <= 0 = never.
    float jump = 40.0f;

    float max_offset = 160.0f; // the additive part is clamped to +-max_offset levels
    float strength = 1.0f;     // 0..1: 0 leaves the stylized crop untouched
};

// Per-channel ring means of one eye (0..255).
struct EyeRingStats {
    std::array<float, 3> original{};
    std::array<float, 3> stylized{};
    bool valid = false; // false = no measurement (means are zero)
};

struct EyeStats {
    EyeRingStats left{};
    EyeRingStats right{};
};

// pixel' = pixel * gain + offset.
struct EyeCorrection {
    std::array<float, 3> gain{1.0f, 1.0f, 1.0f};
    std::array<float, 3> offset{0.0f, 0.0f, 0.0f};
};

// Removes the brightness / colour step between the stylized eye patches and the
// camera frame. For each eye separately (lighting differs left / right) and for
// each channel it measures the mean of the original and of the stylized crop
// over that eye's ring, smooths the means over time and remaps the stylized
// pixels inside the eye masks so that both means agree.
class EyeColorMatcher {
public:
    explicit EyeColorMatcher(const EyeColorMatchConfig& cfg = EyeColorMatchConfig{});

    // Non-finite / out-of-range values are replaced by the defaults or clamped.
    void set_config(const EyeColorMatchConfig& cfg);
    const EyeColorMatchConfig& config() const { return cfg_; }

    // Forget the smoothed state: call on face lost, track switch, style change.
    void reset();

    // Raw (unsmoothed) ring means. An eye whose ring has too few pixels gets
    // valid = false. False (out untouched) for null pointers, invalid masks or
    // strides shorter than masks.size * 3.
    [[nodiscard]] static bool measure(const uint8_t* stylized, int stylized_stride, const uint8_t* original,
                        int original_stride, const EyeMasks& masks, const EyeColorMatchConfig& cfg,
                        EyeStats& out);

    // The remapping that makes stats.stylized meet stats.original (identity for
    // invalid stats), including cfg.strength.
    static EyeCorrection correction_for(const EyeRingStats& stats, const EyeColorMatchConfig& cfg);

    // Measure, advance the filter to now_ms (any monotonic millisecond clock, the
    // same one FaceTracker gets) and remap `stylized` in place. Only pixels
    // inside the eye masks are modified; where both masks overlap the two
    // corrections are mixed by mask alpha. Call exactly once per freshly
    // stylized crop (the correction is not idempotent). An eye without a
    // measurement keeps its previous state, or borrows the other eye's
    // correction when it never had one. Returns false, changing nothing, for
    // invalid arguments.
    [[nodiscard]] bool apply(uint8_t* stylized, int stylized_stride, const uint8_t* original, int original_stride,
               const EyeMasks& masks, int64_t now_ms);

    // Smoothed ring means used by the most recent apply().
    const EyeStats& stats() const { return state_; }

private:
    EyeColorMatchConfig cfg_{};
    EyeStats state_{};
    bool has_time_ = false;
    int64_t last_ms_ = 0;
};

// --------------------------------------------------------------- visibility ----

struct EyeWeights {
    float left = 1.0f;
    float right = 1.0f;
};

// How far the nose tip may travel towards an eye before that eye's patch is
// faded out. t is the position of the nose projected on the eye-to-eye line
// (0 = at the left eye, 0.5 = frontal, 1 = at the right eye). The eye the nose
// moves towards is the far one of a turned head: it is foreshortened or hidden
// behind the nose bridge and the head network draws it badly.
struct EyeVisibilityParams {
    float fade_start = 0.26f; // nose closer than this to an eye: start fading that eye
    float fade_end = 0.12f;   // ... and closer than this: patch fully off
    // Eyes closer together than this fraction of the eye-to-mouth distance mean a
    // near-profile view; both patches fade out between the two values.
    float min_eye_ratio_start = 0.55f;
    float min_eye_ratio_end = 0.35f;
};

// Per-eye opacity (0..1) from the 5 detector landmarks, to be multiplied into
// the masks (combine_eye_masks). Degenerate / non-finite landmarks give 0, 0.
EyeWeights eye_visibility(const Landmarks5& landmarks, const EyeVisibilityParams& params = EyeVisibilityParams{});

// Timestamp-driven low-pass for the visibility weights so a patch fades instead
// of flickering when the head hovers around the limit.
class EyeWeightSmoother {
public:
    explicit EyeWeightSmoother(int64_t time_constant_ms = 120, int64_t reset_gap_ms = 500);

    void reset();
    // First call after construction / reset / a long gap returns target as is.
    EyeWeights update(const EyeWeights& target, int64_t now_ms);
    const EyeWeights& value() const { return value_; }

private:
    int64_t time_constant_ms_ = 120;
    int64_t reset_gap_ms_ = 500;
    EyeWeights value_{};
    bool has_time_ = false;
    int64_t last_ms_ = 0;
};

} // namespace acam
