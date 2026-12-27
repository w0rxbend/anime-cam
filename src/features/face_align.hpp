#pragma once

// 2D similarity alignment of a detected face (5 SCRFD landmarks) onto the crop
// templates the stylizer networks were trained with.
//
// Landmark order everywhere: left_eye, right_eye, nose, mouth_left, mouth_right,
// where "left" is the left side of the IMAGE. Coordinates are pixel positions
// with integer values at pixel centres (the OpenCV warpAffine convention).

#include "features/style_registry.hpp"

#include <array>
#include <span>

namespace acam {

struct Vec2 {
    float x = 0.0f;
    float y = 0.0f;
};

using Landmarks5 = std::array<Vec2, 5>;

// Row-major 2x3 affine:  x' = a*x + b*y + tx ;  y' = c*x + d*y + ty.
struct Affine {
    float a = 1.0f;
    float b = 0.0f;
    float tx = 0.0f;
    float c = 0.0f;
    float d = 1.0f;
    float ty = 0.0f;

    Vec2 apply(Vec2 p) const { return Vec2{a * p.x + b * p.y + tx, c * p.x + d * p.y + ty}; }

    // All six coefficients finite.
    bool finite() const;

    // Inverse computed in double precision. Returns false (out untouched) when
    // the matrix is singular or not finite.
    [[nodiscard]] bool invert(Affine& out) const;

    // outer(inner(p)).
    static Affine compose(const Affine& outer, const Affine& inner);

    // sqrt(|det|): the uniform scale of a similarity.
    float scale() const;

    friend bool operator==(const Affine&, const Affine&) = default;
};

// Which template a face is aligned to, and how big the crop is.
struct CropSpec {
    StyleInfo::Crop kind = StyleInfo::Crop::DctNet288;
    int size = 288;      // square crop side in pixels
    float scale = 0.75f; // DctNet288: ratio; Ffhq: template scale around the crop centre

    friend bool operator==(const CropSpec&, const CropSpec&) = default;
};

inline CropSpec crop_spec_for(const StyleInfo& style) {
    return CropSpec{style.crop, style.crop_size, style.crop_scale};
}

// Least-squares 4-DoF similarity (rotation, uniform scale, translation, no
// reflection) mapping src[i] -> dst[i]; identical to Umeyama's estimate with
// scaling. Needs >= 2 point pairs (the common prefix of both spans is used).
// Returns false, leaving out untouched, for non-finite input, coincident source
// points, or a collapsed (zero-scale) solution.
[[nodiscard]] bool estimate_similarity(std::span<const Vec2> src, std::span<const Vec2> dst, Affine& out);

// Double-precision core of the above. Points are interleaved x,y; out is
// {a, b, tx, c, d, ty}.
[[nodiscard]] bool estimate_similarity_d(const double* src_xy, const double* dst_xy, int n, double out[6]);

// Reference landmark positions inside the crop.
Landmarks5 dctnet_reference_points(int size = 288, float ratio = 0.75f);
Landmarks5 ffhq_reference_points(int size, float scale = 1.0f);
// Dispatch on spec.kind.
Landmarks5 crop_reference_points(const CropSpec& spec);

// FRAME -> CROP transform of the official DCT-Net head crop: the inverse of the
// least-squares fit reference -> landmarks (matlab cp2tform semantics, which is
// not the forward fit landmarks -> reference).
[[nodiscard]] bool dctnet_crop_transform(const Landmarks5& landmarks, Affine& frame_to_crop,
                           int size = 288, float ratio = 0.75f);

// FRAME -> CROP transform of the facexlib FFHQ crop: forward least-squares fit
// landmarks -> template(size, scale).
[[nodiscard]] bool ffhq_crop_transform(const Landmarks5& landmarks, int size, float scale, Affine& frame_to_crop);

// Dispatch on spec.kind.
[[nodiscard]] bool crop_transform(const CropSpec& spec, const Landmarks5& landmarks, Affine& frame_to_crop);

// A crop placement expressed as the similarity CROP -> FRAME:
//   frame = exp(log_scale) * R(rotation) * (crop - (size/2, size/2)) + (cx, cy)
// This is the parameterisation the face tracker filters.
struct CropPose {
    double cx = 0.0;        // frame position of the crop centre
    double cy = 0.0;
    double log_scale = 0.0; // ln(frame pixels per crop pixel)
    double rotation = 0.0;  // radians, positive = clockwise on screen (y down)
};

// Double-precision pose of the crop for a landmark set. False on degenerate input.
[[nodiscard]] bool crop_pose(const CropSpec& spec, const Landmarks5& landmarks, CropPose& pose);

// Build both directions of the transform from a pose (computed in double, each
// direction rounded to float independently). False when the pose is not finite.
[[nodiscard]] bool pose_to_transforms(const CropPose& pose, int crop_size, Affine& crop_to_frame, Affine& frame_to_crop);

} // namespace acam
