#pragma once

#include <array>
#include <string_view>

namespace acam {

struct FaceLandmark {
    float x = 0.0f;
    float y = 0.0f;
};

struct FaceBox {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float score = 0.0f;
    bool has_landmarks = false;
    // Standard 5-point landmarks in source pixels:
    // 0=left_eye, 1=right_eye, 2=nose, 3=left_mouth, 4=right_mouth (image left/right).
    std::array<FaceLandmark, 5> landmarks{};

    float width() const { return x2 - x1; }
    float height() const { return y2 - y1; }
    float area() const { return (x2 > x1 && y2 > y1) ? (x2 - x1) * (y2 - y1) : 0.0f; }
};

enum class FaceModelKind {
    Scrfd2_5gKps, // Fast high-accuracy default (dynamic size, 1.6 MB)
    Scrfd10gKps,  // Best accuracy & landmark stability (dynamic size, 8.1 MB)
};

// Model stem as used for models/<stem>.ncnn.{param,bin} and the embedded model table.
constexpr const char* face_model_name(FaceModelKind kind) {
    return kind == FaceModelKind::Scrfd10gKps ? "scrfd_10g_kps" : "scrfd_2.5g_kps";
}

[[nodiscard]] constexpr bool parse_face_model_kind(std::string_view name, FaceModelKind& out) {
    if (name == "scrfd_2.5g_kps") {
        out = FaceModelKind::Scrfd2_5gKps;
        return true;
    }
    if (name == "scrfd_10g_kps") {
        out = FaceModelKind::Scrfd10gKps;
        return true;
    }
    return false;
}

// Backend request shared by every ncnn wrapper in src/vision (maps 1:1 onto the CLI:
// --cpu, --gpu <index>, --fp32, --threads).
struct InferenceOptions {
    bool use_vulkan = true; // request Vulkan; silently falls back to CPU when unavailable or failing
    int gpu_index = -1;     // ncnn Vulkan device index; -1 (or an unusable index) = ncnn default device
    bool fp16 = true;       // fp16 packed/storage on the GPU (fp16 arithmetic is always off)
    int cpu_threads = 4;    // CPU worker threads (clamped to 1..64); also used by CPU fallback layers
};

} // namespace acam
