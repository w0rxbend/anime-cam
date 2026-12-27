#pragma once

// Replacement backgrounds for the pre-style stage (camera -> person mask ->
// backdrop -> face smoothing -> style). Pure CPU, no ncnn.
//
// A BackdropPainter produces the picture that goes behind the person and
// composites the camera frame over it:
//   out = alpha * person + (1 - alpha) * backdrop
// The alpha mask may have any resolution (it is upsampled bilinearly, half-pixel
// centres like resize_bilinear_gray). All images are interleaved 8-bit RGB;
// `stride` is the distance in bytes between rows.
//
// Backdrop kinds:
//   blur      the real room, strongly blurred (computed at low resolution, with
//             the person left out of the average so no halo bleeds into it)
//   #rrggbb   one solid colour
//   <path>    an image supplied by the caller as an RGB buffer, cover-fitted
//   presets   animated procedural pictures made of large soft shapes and a
//             small palette, so that they survive an anime / cel style pass
//             without flicker:
//               ambient:     aurora, sunset, sakura, starfield, speedlines,
//                            bokeh, sky, neon, rain
//               interactive: trails, echo, ripples, ink, fireflies, aura
//
// Animated presets are a pure function of (preset, time, size, seed) when drawn
// with render(): the same arguments always give the same bytes, independent of
// the thread count. Every preset loops seamlessly with period kBackdropLoopSeconds,
// so any timestamp (large, negative, non-finite) is valid and precision never
// degrades. Interactive presets additionally feed the person's alpha mask across
// successive composite() frames into a lightweight motion simulation (trails,
// ripples, silhouette echoes, diffusing ink, particles, rising aura) that leaves
// traces behind movement. Call reset_interaction() after a pause or mirror flip.
// They are rendered at a reduced resolution and upsampled while compositing.
//
// The pixel functions validate their arguments and return false (doing nothing)
// on null pointers, non-positive sizes or short strides. `threads` > 1 splits
// rows over the shared parallel_for pool.

#include "features/image_ops.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>

namespace acam {

// Length of the animation loop of every preset, in seconds.
inline constexpr double kBackdropLoopSeconds = 120.0;

enum class BackdropKind {
    None,     // keep the camera background
    Blur,     // blurred camera background
    Color,    // BackdropSpec::color
    Image,    // BackdropSpec::path, pixels given with BackdropPainter::set_image()
    Animated, // BackdropSpec::preset
};

enum class BackdropPreset {
    Aurora,
    Sunset,
    Sakura,
    Starfield,
    Speedlines,
    Bokeh,
    Sky,
    Neon,
    Rain,
    Trails,
    Echo,
    Ripples,
    Ink,
    Fireflies,
    Aura,
};

struct BackdropSpec {
    BackdropKind kind = BackdropKind::None;
    BackdropPreset preset = BackdropPreset::Aurora; // Animated
    Rgb8 color{0, 177, 64};                         // Color (R, G, B); also the Image fallback
    std::string path;                               // Image: file the caller should decode
    float blur = 1.0f;                              // Blur: strength, 0.1 (light) .. 4 (very strong)

    // Field-wise, so a new field can never be left out of the comparison.
    friend bool operator==(const BackdropSpec&, const BackdropSpec&) = default;
};

// One named backdrop of the registry (everything except colours and paths).
struct BackdropInfo {
    std::string_view name;        // public id: lower-case, [a-z]
    std::string_view label;       // short human-readable name for UIs
    std::string_view description; // one line for --help / the camera page
    BackdropKind kind = BackdropKind::None;
    BackdropPreset preset = BackdropPreset::Aurora;
    bool animated = false;
    bool interactive = false; // reacts to person movement across composite() frames
};

// "none", "blur" and the animated presets, in display order.
std::span<const BackdropInfo> backdrop_registry();

// Registry entry with exactly this (lower-case) name, or nullptr.
[[nodiscard]] const BackdropInfo* find_backdrop(std::string_view name);

// "none, blur, aurora, ..." for help and error texts.
std::string backdrop_names();

// "#rrggbb" or "#rgb" (case-insensitive; the '#' is required). False otherwise.
[[nodiscard]] bool parse_hex_color(std::string_view text, Rgb8& out);

// Parses a --backdrop style argument (surrounding blanks ignored):
//   ""/"none"/"off"            -> None
//   "blur" or "blur:<0.1..4>"  -> Blur with an optional strength
//   a preset name              -> Animated (case-insensitive)
//   "#rrggbb" / "#rgb"         -> Color; also the names green, blue, black, white, gray
//   anything with a '/' or '.' -> Image, `path` = the text (the file is not touched)
// On failure returns false, sets `err` and leaves `out` untouched.
[[nodiscard]] bool parse_backdrop(std::string_view text, BackdropSpec& out, std::string& err);

// Canonical text of a spec; parse_backdrop(backdrop_to_string(s)) gives s back.
std::string backdrop_to_string(const BackdropSpec& spec);

// Alpha mask of the person: 0 = background, 255 = person. Any resolution.
struct MaskView {
    const uint8_t* data = nullptr;
    int width = 0;
    int height = 0;
    int stride = 0;
};

// Cheap edge treatment, applied to the mask at its own (low) resolution.
// The defaults are the identity: alpha is used exactly as given.
struct CompositeOptions {
    // Alpha levels remap: alpha <= edge_lo becomes 0, alpha >= edge_hi becomes
    // 1, linear in between (both 0..1, lo < hi). Raising edge_lo erodes the
    // soft fringe that still carries the old background colour (despill).
    float edge_lo = 0.0f;
    float edge_hi = 1.0f;
    // Light wrap, 0 = off .. 1: lets the backdrop bleed over the outermost
    // `wrap_radius` of the person so the edge takes up the new light.
    float light_wrap = 0.0f;
    float wrap_radius = 0.02f; // fraction of the mask height
};

// dst = alpha * person + (1 - alpha) * backdrop with a full-size backdrop.
// person, backdrop and dst share w and h; dst may alias person or backdrop
// exactly (same pointer and stride) but must not partially overlap them.
// alpha 0 gives exactly the backdrop byte, alpha 255 exactly the person byte.
[[nodiscard]] bool composite_over_backdrop(uint8_t* dst, int dst_stride,
                             const uint8_t* person, int person_stride,
                             const uint8_t* backdrop, int backdrop_stride,
                             int w, int h, const MaskView& mask,
                             const CompositeOptions& options = {}, int threads = 1);

// Renders one backdrop. Not thread-safe: use one painter from one thread at a
// time (it keeps scratch buffers and caches between frames).
class BackdropPainter {
public:
    BackdropPainter();
    explicit BackdropPainter(BackdropSpec spec, uint32_t seed = 0);
    ~BackdropPainter();
    BackdropPainter(BackdropPainter&&) noexcept;
    BackdropPainter& operator=(BackdropPainter&&) noexcept;

    // Switch backdrop. Keeps the image given with set_image(). Changing the
    // preset clears any motion-interactive state.
    void set_spec(BackdropSpec spec);
    const BackdropSpec& spec() const;

    // Clear motion trails, ripples, echoes and particles kept by interactive
    // presets (call after a pause, mirror flip or scene cut).
    void reset_interaction();

    // Layout seed of the animated presets (star / petal / disc positions ...).
    void set_seed(uint32_t seed);
    uint32_t seed() const;

    // Animated presets are rendered at most this high (width follows the aspect
    // ratio) and upsampled. Clamped to 16..2160; default 360.
    void set_max_render_height(int pixels);
    int max_render_height() const;

    // Pixels for BackdropKind::Image (copied). It is scaled to cover the frame
    // (centre crop, area-filtered) once per frame size. False on bad arguments.
    [[nodiscard]] bool set_image(const uint8_t* rgb, int w, int h, int stride);
    void clear_image();
    bool has_image() const;

    // True when render() / composite() would change the picture (kind != None).
    bool active() const;
    // True for Blur: render() needs the camera frame.
    bool needs_camera() const;

    // The backdrop alone, w x h, at time `t_seconds`.
    // Blur needs `camera` (w x h RGB) and uses `mask` (optional) to keep the
    // person out of the blur; the other kinds ignore both. Image without pixels
    // falls back to spec().color. Returns false for kind None, for Blur without
    // a camera frame and for invalid arguments.
    [[nodiscard]] bool render(uint8_t* dst, int w, int h, int stride, double t_seconds, int threads = 1,
                const uint8_t* camera = nullptr, int camera_stride = 0,
                const MaskView* mask = nullptr);

    // dst = alpha * person + (1 - alpha) * backdrop(t_seconds) in one pass (the
    // backdrop is upsampled row by row, never materialised at full size).
    // dst may alias person exactly (in place). Kind None copies person to dst.
    [[nodiscard]] bool composite(uint8_t* dst, int dst_stride, const uint8_t* person, int person_stride,
                   int w, int h, const MaskView& mask, double t_seconds,
                   const CompositeOptions& options = {}, int threads = 1);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace acam
