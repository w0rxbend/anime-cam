#include "features/style_registry.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace acam {

namespace {

constexpr std::string_view kDctNetLicence = "Apache-2.0 (DAMO DCT-Net, ModelScope)";
constexpr std::string_view kFacePaintLicence = "MIT (bryandlee/animegan2-pytorch)";
constexpr std::string_view kAnimeGanV3Licence =
    "AnimeGANv3 licence (non-commercial use only) - https://github.com/TachibanaYoshino/AnimeGANv3#scroll-license";

constexpr StyleInfo dctnet(std::string_view name, std::string_view label, std::string_view description,
                           std::string_view head, std::string_view bg) {
    StyleInfo s;
    s.name = name;
    s.label = label;
    s.description = description;
    s.head_model = head;
    s.bg_model = bg;
    s.crop = StyleInfo::Crop::DctNet288;
    s.crop_size = 288;
    s.crop_scale = 0.75f;
    s.color = StyleColor::Bgr;
    s.range = StyleRange::Byte;
    s.mask = StyleInfo::Mask::DctNetAlpha;
    s.licence = kDctNetLicence;
    return s;
}

constexpr StyleInfo face_paint() {
    StyleInfo s;
    s.name = "paint";
    s.label = "Paint";
    s.description = "Painterly portrait (AnimeGANv2 face paint), face only";
    s.head_model = "face_paint_512_v2";
    s.bg_model = "";
    s.crop = StyleInfo::Crop::Ffhq;
    s.crop_size = 384;
    s.crop_scale = 1.0f;
    s.color = StyleColor::Rgb;
    s.range = StyleRange::SignedUnit;
    s.mask = StyleInfo::Mask::Ellipse;
    s.licence = kFacePaintLicence;
    return s;
}

// AnimeGANv3 large Ghibli_c1: one network for the whole frame. The weights are
// non-commercial, so they are never embedded; tools/convert/fetch_ghibli.sh
// installs them.
constexpr StyleInfo ghibli() {
    StyleInfo s;
    s.name = "ghibli";
    s.label = "Ghibli";
    s.description = "Ghibli-style full-frame cel look (AnimeGANv3 Ghibli_c1; optional download, non-commercial)";
    s.head_model = "";
    s.bg_model = "agv3_ghibli_c1";
    s.kind = StyleInfo::Kind::FullFrame;
    s.crop_size = 0;
    s.color = StyleColor::Rgb;
    s.range = StyleRange::SignedUnit;
    s.licence = kAnimeGanV3Licence;
    s.bg_size_multiple = 8;
    s.default_bg_width = 512;
    s.external = true;
    s.install_script = "tools/convert/fetch_ghibli.sh";
    return s;
}

constexpr std::string_view kDefaultStyleName = "artstyle";

constexpr std::array<StyleInfo, 9> kStyles = {{
    dctnet("anime", "Anime", "Japanese anime look with large eyes and flat shading",
           "dctnet_anime_h", "dctnet_anime_bg"),
    dctnet("3d", "3D", "Smooth 3D animation-film character",
           "dctnet_3d_h", "dctnet_3d_h"),
    dctnet("handdrawn", "Hand-drawn", "Hand-drawn cartoon with soft outlines",
           "dctnet_handdrawn_h", "dctnet_handdrawn_bg"),
    dctnet("sketch", "Sketch", "Monochrome pencil sketch",
           "dctnet_sketch_h", "dctnet_sketch_h"),
    dctnet("artstyle", "Art style", "Bold painted art-poster look",
           "dctnet_artstyle_h", "dctnet_artstyle_h"),
    dctnet("design", "Design", "Clean vector-like character design",
           "dctnet_design_h", "dctnet_design_bg"),
    dctnet("illustration", "Illustration", "Detailed storybook illustration",
           "dctnet_illustration_h", "dctnet_illustration_h"),
    face_paint(),
    ghibli(),
}};

void append_json_string(std::string& out, std::string_view sv) {
    static constexpr char kHex[] = "0123456789abcdef";
    out.push_back('"');
    for (const char ch : sv) {
        const auto c = static_cast<unsigned char>(ch);
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(ch);
        } else if (c < 0x20) {
            out += "\\u00";
            out.push_back(kHex[c >> 4]);
            out.push_back(kHex[c & 0x0f]);
        } else {
            out.push_back(ch);
        }
    }
    out.push_back('"');
}

} // namespace

std::span<const StyleInfo> all_styles() {
    return std::span<const StyleInfo>(kStyles.data(), kStyles.size());
}

const StyleInfo* find_style(std::string_view name) {
    for (const StyleInfo& s : kStyles) {
        if (s.name == name) {
            return &s;
        }
    }
    return nullptr;
}

const StyleInfo& default_style() {
    const StyleInfo* style = find_style(kDefaultStyleName);
    return style != nullptr ? *style : kStyles.front();
}

bool is_valid_background(std::string_view mode) {
    return mode == kBackgroundStylized || mode == kBackgroundOriginal;
}

bool is_valid_region(std::string_view region) {
    return region == kRegionFace || region == kRegionEyes;
}

bool model_input_size(int frame_w, int frame_h, int target_width, int multiple, int& out_w, int& out_h) {
    constexpr int kMinSide = 32;   // Stylizer::kMinSide
    constexpr int kMaxSide = 2048; // Stylizer::kMaxSide
    if (frame_w <= 0 || frame_h <= 0 || target_width <= 0 || multiple <= 0 || multiple > kMinSide) {
        return false;
    }
    const int lo = (kMinSide + multiple - 1) / multiple * multiple;
    const int hi = kMaxSide / multiple * multiple;
    const auto snap = [&](double value) {
        const double rounded = std::floor(value / multiple + 0.5) * multiple;
        return static_cast<int>(std::clamp(rounded, static_cast<double>(lo), static_cast<double>(hi)));
    };
    const int w = snap(static_cast<double>(std::min(target_width, frame_w)));
    const int h = snap(static_cast<double>(frame_h) * w / frame_w);
    out_w = w;
    out_h = h;
    return true;
}

std::string style_names_csv() {
    std::string out;
    for (const StyleInfo& s : kStyles) {
        if (!out.empty()) {
            out += ", ";
        }
        out += s.name;
    }
    return out;
}

std::string styles_json_array() {
    std::string out;
    out.reserve(kStyles.size() * 200);
    out.push_back('[');
    bool first = true;
    for (const StyleInfo& s : kStyles) {
        if (!first) {
            out.push_back(',');
        }
        first = false;
        out += "{\"name\":";
        append_json_string(out, s.name);
        out += ",\"label\":";
        append_json_string(out, s.label);
        out += ",\"description\":";
        append_json_string(out, s.description);
        out += ",\"background\":";
        out += s.has_background_model() ? "true" : "false";
        out += ",\"crop_size\":";
        out += std::to_string(s.crop_size);
        out += ",\"licence\":";
        append_json_string(out, s.licence);
        out += s.full_frame() ? ",\"kind\":\"frame\"" : ",\"kind\":\"face\"";
        out += s.external ? ",\"external\":true" : ",\"external\":false";
        out.push_back('}');
    }
    out.push_back(']');
    return out;
}

} // namespace acam
