#pragma once

// Static table of the stylizer models the binary ships with. This is the single
// source of truth for the public style names (--style, /api/control, camera
// page) and for the per-model crop / tensor conventions. It deliberately does
// not include any vision header: the stylizer maps StyleColor / StyleRange onto
// its own tensor spec.

#include <span>
#include <string>
#include <string_view>

namespace acam {

// Channel order the head (and background) network consumes and produces.
enum class StyleColor {
    Bgr, // planar B, G, R
    Rgb, // planar R, G, B
};

// Value range the network consumes and produces.
enum class StyleRange {
    Byte,       // raw 0..255 float in, 0..255 out (truncate to uint8)
    SignedUnit, // x / 127.5 - 1 in, (y + 1) * 127.5 out
};

struct StyleInfo {
    std::string_view name;        // public id: lower-case, [a-z0-9]
    std::string_view label;       // short human-readable name for UIs
    std::string_view description; // one line for --list-styles and the camera page
    std::string_view head_model;  // model stem of the face/head network (empty for Kind::FullFrame)
    std::string_view bg_model;    // model stem of the full-frame network, or empty

    enum class Kind {
        Face,      // head_model redraws each aligned face crop; bg_model (optional) the rest
        FullFrame, // bg_model output is the whole picture: no face detection, no head model
    } kind = Kind::Face;

    enum class Crop {
        DctNet288, // official DCT-Net warp_and_crop_face(ratio, default_square), white border
        Ffhq,      // facexlib FFHQ 5-point template, edge-replicated border
    } crop = Crop::DctNet288;
    int crop_size = 288;      // side of the square crop fed to head_model (multiple of 4)
    float crop_scale = 0.75f; // DctNet288: the "ratio"; Ffhq: template scale around the centre

    StyleColor color = StyleColor::Bgr;
    StyleRange range = StyleRange::Byte;

    enum class Mask {
        DctNetAlpha, // official alpha.jpg resized to the crop
        Ellipse,     // analytic feathered ellipse (make_ellipse_mask)
    } mask = Mask::DctNetAlpha;

    std::string_view licence;

    // The full-frame network only accepts widths and heights that are multiples
    // of this (see model_input_size()).
    int bg_size_multiple = 4;
    // Processing width of the full-frame network when --bg-width was not given
    // (0 = the global default).
    int default_bg_width = 0;
    // External styles are never built into the binary: their weights must be
    // installed by the user with `install_script` (licence reasons).
    bool external = false;
    std::string_view install_script;

    bool has_background_model() const { return !bg_model.empty(); }
    bool full_frame() const { return kind == Kind::FullFrame; }
};

// Background treatments. "stylized" silently behaves like "original" for styles
// without a background model.
inline constexpr std::string_view kBackgroundStylized = "stylized";
inline constexpr std::string_view kBackgroundOriginal = "original";
inline constexpr std::string_view kDefaultBackground = kBackgroundStylized;

// Which part of a face the head model's output replaces. "eyes" pastes only two
// feathered eye patches into the untouched camera frame (no background model);
// it has no meaning for full-frame styles, which ignore it.
inline constexpr std::string_view kRegionFace = "face";
inline constexpr std::string_view kRegionEyes = "eyes";
inline constexpr std::string_view kDefaultRegion = kRegionFace;

std::span<const StyleInfo> all_styles();

// Exact (case-sensitive) lookup by public name. nullptr when unknown.
const StyleInfo* find_style(std::string_view name);

// The style used when --style is not given ("artstyle").
const StyleInfo& default_style();

bool is_valid_background(std::string_view mode);
bool is_valid_region(std::string_view region);

// Input size of a full-frame network for a frame_w x frame_h picture processed
// at `target_width`: the width is min(target_width, frame_w) rounded to the
// nearest multiple of `multiple`, the height follows the frame's aspect ratio
// and is rounded to the nearest multiple too (480x270 at multiple 8 -> 480x272;
// the output is resized back to the frame). Both sides stay within 32..2048.
// Networks with skip connections silently return garbage for other sizes.
// False (outputs untouched) for non-positive arguments.
bool model_input_size(int frame_w, int frame_h, int target_width, int multiple, int& out_w, int& out_h);

// Comma-separated public names, e.g. for error messages: "anime, 3d, ...".
std::string style_names_csv();

// JSON array for /api/state and the camera page:
// [{"name":"anime","label":"Anime","description":"...","background":true,
//   "crop_size":288,"licence":"Apache-2.0","kind":"face","external":false}, ...]
// ("kind" is "face" or "frame"; crop_size is 0 for full-frame styles)
std::string styles_json_array();

} // namespace acam
