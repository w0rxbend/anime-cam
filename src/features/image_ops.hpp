#pragma once

// Per-frame pixel operations on interleaved 8-bit images (3 channels unless
// stated otherwise; the channel order is irrelevant, so RGB and BGR both work).
// `stride` is the distance in bytes between rows (>= width * channels).
// Coordinates follow OpenCV: integer positions are pixel centres for the affine
// warps, and resize uses half-pixel centres like cv::resize(INTER_LINEAR).
//
// Every function validates its arguments and returns false (doing nothing) on
// null pointers, non-positive sizes, short strides or non-finite transforms.
// `threads` > 1 splits rows over the shared parallel_for pool.

#include "features/face_align.hpp"

#include <cstdint>
#include <vector>

namespace acam {

// Largest width/height the pixel functions here and in backdrop.hpp accept.
inline constexpr int kMaxImageSide = 16384;

struct Rgb8 {
    uint8_t c0 = 0;
    uint8_t c1 = 0;
    uint8_t c2 = 0;

    friend constexpr bool operator==(const Rgb8&, const Rgb8&) = default;
};

inline constexpr Rgb8 kWhite{255, 255, 255};
inline constexpr Rgb8 kBlack{0, 0, 0};

enum class BorderMode {
    Constant,  // samples outside the source take the border colour (cv::BORDER_CONSTANT)
    Replicate, // samples outside the source take the nearest edge pixel
};

// Bilinear resize. src and dst must not overlap. Downscaling by more than ~2x
// aliases (no area filter); an exact 2x reduction is a 2x2 box average.
[[nodiscard]] bool resize_bilinear_rgb(const uint8_t* src, int src_w, int src_h, int src_stride,
                         uint8_t* dst, int dst_w, int dst_h, int dst_stride, int threads = 1);

// Same for single-channel images (masks).
[[nodiscard]] bool resize_bilinear_gray(const uint8_t* src, int src_w, int src_h, int src_stride,
                          uint8_t* dst, int dst_w, int dst_h, int dst_stride, int threads = 1);

// Horizontal flip in place.
[[nodiscard]] bool mirror_horizontal_rgb(uint8_t* img, int w, int h, int stride, int threads = 1);

// dst(x, y) = bilinear sample of src at dst_to_src.apply({x, y}).
// To cut a face crop pass TrackedFace::crop_to_frame (equivalent to
// cv::warpAffine(frame, frame_to_crop, ...)). DCT-Net wants BorderMode::Constant
// with kWhite; the FFHQ crop uses Replicate.
// supersample: 1 = plain bilinear (matches OpenCV), 2..4 = average of n x n
// bilinear taps per output pixel (anti-aliasing when the face is larger than the
// crop), 0 = pick automatically from the transform's scale.
[[nodiscard]] bool warp_affine_rgb(const uint8_t* src, int src_w, int src_h, int src_stride,
                     uint8_t* dst, int dst_w, int dst_h, int dst_stride,
                     const Affine& dst_to_src, BorderMode border = BorderMode::Constant,
                     Rgb8 border_color = kBlack, int supersample = 1, int threads = 1);

// Paste a stylized crop back into the frame:
//   frame = frame + alpha * (crop_warped - frame),
//   alpha = mask_warped / 255 * strength * fade
// The crop and its mask are warped with crop_to_frame (bilinear; the mask is
// zero outside the crop, the crop colour is edge-replicated so no dark fringe
// appears). Only the crop's bounding box inside the frame is touched; a crop
// partly or completely outside the frame is handled. mask may be null (= 255
// everywhere inside the crop). strength / fade are clamped to 0..1; a zero
// product leaves the frame untouched. Returns false only for invalid arguments.
[[nodiscard]] bool composite_face(uint8_t* frame, int frame_w, int frame_h, int frame_stride,
                    const uint8_t* crop, int crop_w, int crop_h, int crop_stride,
                    const uint8_t* mask, int mask_stride,
                    const Affine& crop_to_frame, float strength = 1.0f, float fade = 1.0f,
                    int threads = 1);

// dst = a + (b - a) * t for every byte (t clamped to 0..1; t = 0 gives exactly a,
// t = 1 exactly b). All three images share w, h and the channel count; dst may
// alias a or b.
[[nodiscard]] bool blend_frames(uint8_t* dst, int dst_stride, const uint8_t* a, int a_stride,
                  const uint8_t* b, int b_stride, int w, int h, float t,
                  int channels = 3, int threads = 1);

// Analytic feathered ellipse alpha (w * h bytes, 0..255), the same mask as the
// Python reference's ellipse_mask(): rx / ry are the half-axes of the alpha = 0.5
// contour and feather the half-width of the soft edge, all as fractions of the
// crop size; smoothstep falloff.
// With the reference defaults the soft edge is cut off by the crop border (alpha
// up to 63 at the top / bottom centre, 8 at the left / right centre), which can
// show as a faint seam. seamless = true additionally fades alpha to exactly 0
// over the outermost `feather` fraction of the crop, for any rx / ry.
std::vector<uint8_t> make_ellipse_mask(int w, int h, float rx = 0.42f, float ry = 0.46f,
                                       float cx = 0.5f, float cy = 0.5f, float feather = 0.10f,
                                       bool seamless = false);

} // namespace acam
