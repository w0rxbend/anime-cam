#include "vision/face_detector.hpp"
#include "vision/ncnn_loader.hpp"

#include <algorithm>
#include <cmath>
#include "net.h"

namespace acam {

namespace {

constexpr float kScrfdMeanRGB[3] = {127.5f, 127.5f, 127.5f};
constexpr float kScrfdNormRGB[3] = {1.0f / 128.0f, 1.0f / 128.0f, 1.0f / 128.0f};
constexpr size_t kMaxNmsCandidates = 512;
constexpr int kMinTargetSize = 160;
constexpr int kMaxTargetSize = 960;

bool is_finite_face_box(const FaceBox& box) {
    if (!std::isfinite(box.score) ||
        !std::isfinite(box.x1) || !std::isfinite(box.y1) ||
        !std::isfinite(box.x2) || !std::isfinite(box.y2)) {
        return false;
    }
    if (box.has_landmarks) {
        for (const auto& lm : box.landmarks) {
            if (!std::isfinite(lm.x) || !std::isfinite(lm.y)) {
                return false;
            }
        }
    }
    return true;
}

void decode_scrfd_stride(int feat_stride,
                         const ncnn::Mat& score_blob, const ncnn::Mat& bbox_blob,
                         const ncnn::Mat& kps_blob, float prob_thres,
                         std::vector<FaceBox>& proposals) {
    if (!std::isfinite(prob_thres) || prob_thres > 1.0f) return;
    if (!is_unpacked_fp32_mat(score_blob) || !is_unpacked_fp32_mat(bbox_blob)) return;
    if (score_blob.d != 1 || bbox_blob.d != 1) return;
    const int w = score_blob.w;
    const int h = score_blob.h;
    if (w <= 0 || h <= 0 || bbox_blob.w != w || bbox_blob.h != h) return;

    const bool has_kps = is_unpacked_fp32_mat(kps_blob) &&
                         kps_blob.d == 1 &&
                         kps_blob.c >= 20 &&
                         kps_blob.w == w &&
                         kps_blob.h == h;

    const size_t uw = static_cast<size_t>(w);
    const float fstride = static_cast<float>(feat_stride);

    for (int q = 0; q < 2; ++q) {
        if (q >= score_blob.c || (q * 4 + 3) >= bbox_blob.c) break;
        const float* score_ptr = score_blob.channel(q);
        const float* bbox_ptr[4] = {
            bbox_blob.channel(q * 4 + 0),
            bbox_blob.channel(q * 4 + 1),
            bbox_blob.channel(q * 4 + 2),
            bbox_blob.channel(q * 4 + 3),
        };
        const float* kps_ptr[10] = {};
        if (has_kps) {
            for (int c = 0; c < 10; ++c) {
                kps_ptr[c] = kps_blob.channel(q * 10 + c);
            }
        }

        for (int i = 0; i < h; ++i) {
            const size_t row_off = static_cast<size_t>(i) * uw;
            const float cy = static_cast<float>(i) * fstride;
            for (int j = 0; j < w; ++j) {
                const size_t idx = row_off + static_cast<size_t>(j);
                const float prob = score_ptr[idx];
                if (std::isfinite(prob) && (prob >= prob_thres)) {
                    const float dx = bbox_ptr[0][idx] * fstride;
                    const float dy = bbox_ptr[1][idx] * fstride;
                    const float dw = bbox_ptr[2][idx] * fstride;
                    const float dh = bbox_ptr[3][idx] * fstride;

                    const float cx = static_cast<float>(j) * fstride;

                    FaceBox box{};
                    box.x1 = cx - dx;
                    box.y1 = cy - dy;
                    box.x2 = cx + dw + 1.0f;
                    box.y2 = cy + dh + 1.0f;
                    box.score = prob;
                    if (has_kps) {
                        box.has_landmarks = true;
                        for (int k = 0; k < 5; ++k) {
                            box.landmarks[k].x = cx + kps_ptr[k * 2][idx] * fstride;
                            box.landmarks[k].y = cy + kps_ptr[k * 2 + 1][idx] * fstride;
                        }
                    }
                    if (is_finite_face_box(box) && box.x2 > box.x1 && box.y2 > box.y1) {
                        proposals.push_back(box);
                    }
                }
            }
        }
    }
}

float iou(const FaceBox& a, const FaceBox& b) {
    const double xx1 = std::max(static_cast<double>(a.x1), static_cast<double>(b.x1));
    const double yy1 = std::max(static_cast<double>(a.y1), static_cast<double>(b.y1));
    const double xx2 = std::min(static_cast<double>(a.x2), static_cast<double>(b.x2));
    const double yy2 = std::min(static_cast<double>(a.y2), static_cast<double>(b.y2));
    const double w = xx2 - xx1 + 1.0;
    const double h = yy2 - yy1 + 1.0;
    if (!(w > 0.0) || !(h > 0.0)) {
        return 0.0f;
    }
    const double inter = w * h;
    const double aw = std::max(0.0, static_cast<double>(a.x2) - static_cast<double>(a.x1) + 1.0);
    const double ah = std::max(0.0, static_cast<double>(a.y2) - static_cast<double>(a.y1) + 1.0);
    const double bw = std::max(0.0, static_cast<double>(b.x2) - static_cast<double>(b.x1) + 1.0);
    const double bh = std::max(0.0, static_cast<double>(b.y2) - static_cast<double>(b.y1) + 1.0);
    const double area_a = aw * ah;
    const double area_b = bw * bh;
    const double denom = area_a + area_b - inter;
    if (!std::isfinite(inter) || !std::isfinite(denom) || !(denom > 0.0)) {
        return 0.0f;
    }
    return static_cast<float>(inter / denom);
}

std::vector<FaceBox> nms(std::vector<FaceBox>& candidates, float nms_thres) {
    if (!std::isfinite(nms_thres)) return {};
    std::erase_if(candidates, [](const FaceBox& box) { return !is_finite_face_box(box); });
    auto score_desc = [](const FaceBox& a, const FaceBox& b) { return a.score > b.score; };
    if (candidates.size() > kMaxNmsCandidates) {
        std::partial_sort(candidates.begin(),
                          candidates.begin() + static_cast<std::ptrdiff_t>(kMaxNmsCandidates),
                          candidates.end(), score_desc);
        candidates.resize(kMaxNmsCandidates);
    } else {
        std::sort(candidates.begin(), candidates.end(), score_desc);
    }

    std::vector<FaceBox> kept;
    kept.reserve(std::min<size_t>(candidates.size(), 32));
    for (const auto& c : candidates) {
        bool suppressed = false;
        for (const auto& k : kept) {
            if (iou(c, k) > nms_thres) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) {
            kept.push_back(c);
        }
    }
    return kept;
}

} // namespace

struct FaceDetector::Impl {
    ncnn::Net net;
};

FaceDetector::FaceDetector() : impl_(std::make_unique<Impl>()) {}

FaceDetector::~FaceDetector() = default;

void FaceDetector::prepare_metadata(FaceModelKind kind, int target_size) {
    kind_ = kind;
    const int clamped_target = std::clamp(target_size, kMinTargetSize, kMaxTargetSize);
    scrfd_target_size_ = std::clamp(((clamped_target + 16) / 32) * 32, kMinTargetSize, kMaxTargetSize);
    model_name_ = face_model_name(kind_);
}

bool FaceDetector::probe_inference() const {
    const int probe_w = scrfd_target_size_;
    const int probe_h = ((scrfd_target_size_ * 9 / 16 + 31) / 32) * 32;
    ncnn::Mat in(probe_w, probe_h, 3);
    if (in.empty()) return false;
    in.fill(0.0f);

    ncnn::Mat s8, b8, k8;
    ncnn::Mat s16, b16, k16;
    ncnn::Mat s32, b32, k32;
    const NcnnOutputSlot slots[9] = {
        {"score_8", &s8, true},
        {"bbox_8", &b8, true},
        {"kps_8", &k8, false},
        {"score_16", &s16, true},
        {"bbox_16", &b16, true},
        {"kps_16", &k16, false},
        {"score_32", &s32, true},
        {"bbox_32", &b32, true},
        {"kps_32", &k32, false},
    };
    if (!extract_ncnn_outputs(impl_->net, "input.1", in, slots, 9)) {
        return false;
    }
    auto valid_pair = [](const ncnn::Mat& s, const ncnn::Mat& b, const ncnn::Mat& k) {
        if (!is_unpacked_fp32_mat(s) || !is_unpacked_fp32_mat(b) ||
            s.d != 1 || b.d != 1 ||
            s.w <= 0 || s.h <= 0 ||
            s.c < 2 || b.c < 8 ||
            b.w != s.w || b.h != s.h) {
            return false;
        }
        if (!is_fp32_mat_finite(s) || !is_fp32_mat_finite(b)) {
            return false;
        }
        if (!k.empty() && !is_fp32_mat_finite(k)) {
            return false;
        }
        return true;
    };
    return valid_pair(s8, b8, k8) && valid_pair(s16, b16, k16) && valid_pair(s32, b32, k32);
}

bool FaceDetector::load(FaceModelKind kind, const std::string& param_path, const std::string& bin_path,
                        const InferenceOptions& options, std::string& err, int target_size) {
    err.clear();
    loaded_ = false;
    uses_vulkan_ = false;
    model_name_.clear();
    backend_label_.clear();
    prepare_metadata(kind, target_size);

    const bool ok = load_ncnn_net_with_probe(
        impl_->net,
        {"Face detector", model_name_, options.use_vulkan, options.cpu_threads,
         options.gpu_index, options.fp16},
        [&](std::string& attempt_err) {
            return load_ncnn_net_files(impl_->net, param_path, bin_path, "face detector", attempt_err);
        },
        [&]() { return probe_inference(); },
        err);
    if (!ok) {
        model_name_.clear();
        return false;
    }

    loaded_ = true;
    uses_vulkan_ = impl_->net.opt.use_vulkan_compute;
    backend_label_ = format_ncnn_backend_label(model_name_, impl_->net);
    return true;
}

bool FaceDetector::load_from_memory(FaceModelKind kind, const EmbeddedModelData& model,
                                    const InferenceOptions& options, std::string& err, int target_size) {
    err.clear();
    loaded_ = false;
    uses_vulkan_ = false;
    model_name_.clear();
    backend_label_.clear();
    prepare_metadata(kind, target_size);

    if (!validate_ncnn_embedded_model(model, "face detector", err)) {
        impl_->net.clear();
        model_name_.clear();
        return false;
    }

    const bool ok = load_ncnn_net_with_probe(
        impl_->net,
        {"Face detector", model_name_, options.use_vulkan, options.cpu_threads,
         options.gpu_index, options.fp16},
        [&](std::string& attempt_err) {
            return load_ncnn_net_memory(impl_->net,
                                        reinterpret_cast<const char*>(model.param_data), model.param_size,
                                        model.bin_data, model.bin_size, model_name_.c_str(), attempt_err);
        },
        [&]() { return probe_inference(); },
        err);
    if (!ok) {
        model_name_.clear();
        return false;
    }

    loaded_ = true;
    uses_vulkan_ = impl_->net.opt.use_vulkan_compute;
    backend_label_ = format_ncnn_backend_label(model_name_, impl_->net);
    return true;
}

bool FaceDetector::load_from_memory(FaceModelKind kind, const char* param_mem,
                                    const unsigned char* bin_mem, size_t bin_size,
                                    const InferenceOptions& options, std::string& err, int target_size) {
    err.clear();
    loaded_ = false;
    uses_vulkan_ = false;
    model_name_.clear();
    backend_label_.clear();

    size_t param_len = 0;
    if (!validate_ncnn_memory_buffers(param_mem, bin_mem, bin_size, param_len, "face detector", err)) {
        impl_->net.clear();
        return false;
    }

    const EmbeddedModelData model{
        nullptr,
        reinterpret_cast<const unsigned char*>(param_mem),
        param_len,
        bin_mem,
        bin_size,
    };
    return load_from_memory(kind, model, options, err, target_size);
}

bool FaceDetector::load(FaceModelKind kind, const std::string& param_path, const std::string& bin_path,
                        bool use_vulkan, int cpu_threads, std::string& err, int target_size) {
    InferenceOptions options;
    options.use_vulkan = use_vulkan;
    options.cpu_threads = cpu_threads;
    return load(kind, param_path, bin_path, options, err, target_size);
}

bool FaceDetector::load_from_memory(FaceModelKind kind, const EmbeddedModelData& model,
                                    bool use_vulkan, int cpu_threads, std::string& err, int target_size) {
    InferenceOptions options;
    options.use_vulkan = use_vulkan;
    options.cpu_threads = cpu_threads;
    return load_from_memory(kind, model, options, err, target_size);
}

bool FaceDetector::load_from_memory(FaceModelKind kind, const char* param_mem,
                                    const unsigned char* bin_mem, size_t bin_size,
                                    bool use_vulkan, int cpu_threads, std::string& err, int target_size) {
    InferenceOptions options;
    options.use_vulkan = use_vulkan;
    options.cpu_threads = cpu_threads;
    return load_from_memory(kind, param_mem, bin_mem, bin_size, options, err, target_size);
}

std::vector<FaceBox> FaceDetector::detect_rgb(const uint8_t* rgb, int width, int height,
                                              float conf_thres, float nms_thres) const {
    if (!loaded_ || !rgb || !is_valid_rgb24_dims(width, height) ||
        width < 9 || height < 9 ||
        !std::isfinite(conf_thres) || conf_thres > 1.0f ||
        !std::isfinite(nms_thres)) {
        return {};
    }
    return detect_scrfd(rgb, width, height, conf_thres, nms_thres);
}

std::vector<FaceBox> FaceDetector::detect_scrfd(const uint8_t* rgb, int width, int height,
                                                float conf_thres, float nms_thres) const {
    int w = width;
    int h = height;
    float scale = 1.0f;
    if (w > h) {
        scale = static_cast<float>(scrfd_target_size_) / static_cast<float>(w);
        w = scrfd_target_size_;
        h = std::max(1, static_cast<int>(h * scale));
    } else {
        scale = static_cast<float>(scrfd_target_size_) / static_cast<float>(h);
        h = scrfd_target_size_;
        w = std::max(1, static_cast<int>(w * scale));
    }

    ncnn::Mat in = ncnn_from_pixels_resize_c3(rgb, ncnn::Mat::PIXEL_RGB, width, height, w, h);
    if (in.empty()) return {};

    const int wpad = (w + 31) / 32 * 32 - w;
    const int hpad = (h + 31) / 32 * 32 - h;
    ncnn::Mat in_pad = ncnn_pad_constant(
        in, hpad / 2, hpad - hpad / 2, wpad / 2, wpad - wpad / 2, 0.0f, impl_->net);
    if (in_pad.empty()) return {};
    in_pad.substract_mean_normalize(kScrfdMeanRGB, kScrfdNormRGB);

    ncnn::Mat s8, b8, k8;
    ncnn::Mat s16, b16, k16;
    ncnn::Mat s32, b32, k32;
    const NcnnOutputSlot slots[9] = {
        {"score_8", &s8, true},
        {"bbox_8", &b8, true},
        {"kps_8", &k8, false},
        {"score_16", &s16, true},
        {"bbox_16", &b16, true},
        {"kps_16", &k16, false},
        {"score_32", &s32, true},
        {"bbox_32", &b32, true},
        {"kps_32", &k32, false},
    };
    if (!extract_ncnn_outputs(impl_->net, "input.1", in_pad, slots, 9)) {
        return {};
    }

    std::vector<FaceBox> proposals;
    proposals.reserve(64);
    decode_scrfd_stride(8, s8, b8, k8, conf_thres, proposals);
    decode_scrfd_stride(16, s16, b16, k16, conf_thres, proposals);
    decode_scrfd_stride(32, s32, b32, k32, conf_thres, proposals);

    std::vector<FaceBox> kept = nms(proposals, nms_thres);
    const float pad_x = static_cast<float>(wpad / 2);
    const float pad_y = static_cast<float>(hpad / 2);
    const float max_x = static_cast<float>(width - 1);
    const float max_y = static_cast<float>(height - 1);

    std::vector<FaceBox> result;
    result.reserve(kept.size());
    for (auto& f : kept) {
        f.x1 = std::clamp((f.x1 - pad_x) / scale, 0.0f, max_x);
        f.y1 = std::clamp((f.y1 - pad_y) / scale, 0.0f, max_y);
        f.x2 = std::clamp((f.x2 - pad_x) / scale, 0.0f, max_x);
        f.y2 = std::clamp((f.y2 - pad_y) / scale, 0.0f, max_y);
        if (f.has_landmarks) {
            for (auto& lm : f.landmarks) {
                lm.x = std::clamp((lm.x - pad_x) / scale, 0.0f, max_x);
                lm.y = std::clamp((lm.y - pad_y) / scale, 0.0f, max_y);
            }
        }
        if (f.x2 - f.x1 >= 8.0f && f.y2 - f.y1 >= 8.0f) {
            result.push_back(f);
        }
    }
    // Largest face first (NMS left them in score order, which stays the tie-breaker).
    std::stable_sort(result.begin(), result.end(),
                     [](const FaceBox& a, const FaceBox& b) { return a.area() > b.area(); });
    return result;
}

} // namespace acam
