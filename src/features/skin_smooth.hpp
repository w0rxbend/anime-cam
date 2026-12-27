#pragma once

// Face beautify: edge-preserving skin smoothing limited to the face (pure CPU).
//
// Runs on the camera frame BEFORE the style networks:
//
//   camera -> person mask -> new background -> SkinSmoother::apply() -> style
//
// What it does, per face:
//   1. A soft face mask is built from the 5 landmarks: an oval covering forehead,
//      cheeks, nose and chin, with the eye + eyebrow areas and the mouth cut out.
//   2. The mask is refined by a skin-colour likelihood (YCbCr, colour sampled
//      under the eyes and on the nose bridge), so hair, glasses, a dense beard
//      and the background behind the head are left alone.
//   3. Frequency separation: the low band is a guided-filter style edge-preserving
//      blur whose statistics come from a reduced copy of the face rectangle.
//      Where the fine texture energy is high (stubble, beard, lashes, hair) or a
//      real edge runs through (jaw line, nostrils, glasses) the filter keeps the
//      pixels, so a beard is not smeared.
//   4. out = in - strength * mask * (mid band + (1 - detail) * fine band).
//
// Nothing here is random and nothing depends on wall-clock time: the same frame
// and the same landmarks always give the same bytes. The reduced grid is anchored
// to frame coordinates, so a still head (the tracker's dead-zone yields identical
// landmarks) gives a still mask.

#include "features/face_align.hpp"
#include "features/face_tracker.hpp"

#include <cstdint>
#include <vector>

namespace acam {

struct SkinSmoothParams {
    // 0..1: how much of the uneven mid band (blotches, wrinkles, shadows under the
    // eyes, pores) is removed. 0 = off: apply() leaves the frame untouched.
    float strength = 0.5f;
    // 0..1: fraction of the finest skin texture that is kept. 1 keeps all of it
    // (only the tone is evened), 0 removes it as strongly as the mid band (waxy).
    float detail = 0.35f;
    // 0..1, optional: pull the skin tone towards its wider neighbourhood average
    // (evens redness and dark patches). 0 = off.
    float even_tone = 0.0f;
    // 0..1, optional: mild mid-tone lift of the skin (1 is about +12 levels at
    // mid grey; highlights and shadows move less). 0 = off.
    float brighten = 0.0f;

    friend bool operator==(const SkinSmoothParams&, const SkinSmoothParams&) = default;
};

// One face in frame pixel coordinates.
struct SkinFace {
    // left_eye, right_eye, nose, mouth_left, mouth_right ("left" = image left).
    Landmarks5 landmarks{};
    // Detector box (optional): when box_w and box_h are > 0 the mask is also
    // limited to a generous oval around the box.
    float box_x = 0.0f;
    float box_y = 0.0f;
    float box_w = 0.0f;
    float box_h = 0.0f;
    // 0..1 multiplier on the whole effect (TrackedFace::fade).
    float opacity = 1.0f;
};

// The face a FaceTracker reports, as input for SkinSmoother: the landmarks are
// the alignment template of `crop` mapped through the tracker's FILTERED
// crop_to_frame transform (so they are as steady as the stylized face), the box
// is the last matched detector box and opacity is face.fade. Returns false (out
// untouched) when the face is not visible or the transform is not finite.
[[nodiscard]] bool skin_face_from_tracked(const TrackedFace& face, const CropSpec& crop, SkinFace& out);

// Straight from one detector result (one-shot image mode, or when no tracker
// runs): raw landmarks and box, opacity 1.
SkinFace skin_face_from_observation(const FaceObservation& obs);

// What the most recent successful apply() did (for tests, tuning and overlays).
struct SkinSmoothInfo {
    // Frame rectangle that may have been modified (inclusive-exclusive). Pixels
    // outside it are never written.
    int x0 = 0;
    int y0 = 0;
    int x1 = 0;
    int y1 = 0;
    // Reduction factor of the statistics grid (frame pixels per grid cell).
    int scale = 0;
    // The soft skin mask on that grid, 0..255, mask_w * mask_h bytes, row-major;
    // cell (i, j) covers frame pixels [x0 + i * scale, x0 + (i + 1) * scale) x
    // [y0 + j * scale, ...). It is the landmark oval times the skin-colour
    // likelihood; the texture / edge protection is not part of it.
    int mask_w = 0;
    int mask_h = 0;
    std::vector<uint8_t> mask;
    // Skin colour model used for this frame (8-bit YCbCr, BT.601 full range).
    float skin_y = 0.0f;
    float skin_cb = 0.0f;
    float skin_cr = 0.0f;
};

// Holds the scratch buffers and the (slowly adapting) skin colour of ONE face.
// Use one instance per tracked face; not thread-safe.
class SkinSmoother {
public:
    SkinSmoother() = default;

    // Forget the skin colour model: call when the face is lost or the track
    // switches to another person. (A face that jumps by more than its own size
    // between two calls resets the model by itself.)
    void reset();

    // Smooth the skin of `face` in place in a tightly or loosely packed RGB24
    // frame (`stride` >= width * 3 bytes per row; padding bytes are not touched).
    //
    // Returns true when the face was processed. Returns false, leaving the frame
    // untouched, for invalid arguments (null pointer, non-positive size, short
    // stride), strength * opacity == 0, non-finite or collapsed landmarks, a face
    // whose scale (the larger of eye distance and eye-to-mouth distance) is under
    // 12 px, or a face entirely outside the frame.
    // Non-finite parameters are replaced by their defaults, the rest is clamped.
    [[nodiscard]] bool apply(uint8_t* rgb, int width, int height, int stride, const SkinFace& face,
               const SkinSmoothParams& params = SkinSmoothParams{});

    // Valid after apply() returned true.
    const SkinSmoothInfo& info() const { return info_; }

private:
    struct ColorModel {
        bool valid = false;
        float y = 0.0f;
        float cb = 0.0f;
        float cr = 0.0f;
        float sigma_cb = 0.0f;
        float sigma_cr = 0.0f;
        float texture = 0.0f; // typical luma variance inside one grid cell of plain skin
        float cx = 0.0f; // face position / size the model was last updated at
        float cy = 0.0f;
        float size = 0.0f;
    };

    ColorModel color_{};
    int last_scale_ = 0; // reduction factor of the previous apply() (grid hysteresis); 0 = none
    SkinSmoothInfo info_{};

    // Scratch (grid resolution unless noted).
    std::vector<uint32_t> acc_;    // per-row cell accumulators (5 per cell)
    std::vector<float> planes_;    // working planes, see skin_smooth.cpp
    std::vector<float> tmp_;       // box filter scratch
    std::vector<float> samples_;   // skin colour samples
    std::vector<int16_t> coef_;    // interleaved G, Br, Bg, Bb per cell
    std::vector<int16_t> row_;     // vertically interpolated coefficient row
    std::vector<uint16_t> xmap_;   // per frame column: left cell index, weight
};

} // namespace acam
