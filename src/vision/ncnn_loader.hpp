#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "datareader.h"
#include "net.h"
#include "vision/embedded_models.hpp"
#if NCNN_VULKAN
#include "command.h"
#include "gpu.h"
#endif

namespace acam {

constexpr size_t kMaxNcnnParamMemBytes = 4 * 1024 * 1024; // 4 MiB safety ceiling for in-memory .param text
constexpr int kVulkanWarmupPasses = 3;

struct NcnnBackendConfig {
    bool use_vulkan = false;
    int gpu_index = -1;
    int cpu_threads = 1;
    bool use_fp16 = true; // fp16 packed/storage (fp16 arithmetic is never enabled)
};

inline int clamp_ncnn_threads(int cpu_threads) {
    return std::clamp(cpu_threads, 1, 64);
}

// Validate RGB24 dimensions so row strides (width * 3) and total byte count
// (width * height * 3) stay within signed 32-bit int limits assumed by ncnn pixel loaders.
inline bool is_valid_rgb24_dims(int width, int height) {
    constexpr int kMaxRgbDim = std::numeric_limits<int>::max() / 3;
    if (width <= 0 || height <= 0 || width > kMaxRgbDim || height > kMaxRgbDim) {
        return false;
    }
    return static_cast<int64_t>(width) * static_cast<int64_t>(height) * 3 <=
           static_cast<int64_t>(std::numeric_limits<int>::max());
}

// Resolve Vulkan vs CPU configuration.
// `requested_gpu_index` >= 0 selects that ncnn Vulkan device when it exists and is a real GPU;
// otherwise (-1, out of range, or a software device) ncnn's default GPU index is used.
// Software/CPU Vulkan devices (type() == 3, e.g. llvmpipe) are always rejected -> CPU backend.
inline NcnnBackendConfig resolve_ncnn_backend(bool request_vulkan, int cpu_threads,
                                              int requested_gpu_index = -1, bool use_fp16 = true) {
    NcnnBackendConfig cfg;
    cfg.cpu_threads = clamp_ncnn_threads(cpu_threads);
    cfg.use_fp16 = use_fp16;
#if NCNN_VULKAN
    if (request_vulkan) {
        const int gpu_count = ncnn::get_gpu_count();
        if (gpu_count > 0) {
            int gpu_idx = ncnn::get_default_gpu_index();
            if (requested_gpu_index >= 0 && requested_gpu_index < gpu_count &&
                ncnn::get_gpu_info(requested_gpu_index).type() != 3) {
                gpu_idx = requested_gpu_index;
            }
            if (gpu_idx >= 0 && gpu_idx < gpu_count &&
                ncnn::get_gpu_info(gpu_idx).type() != 3) {
                cfg.use_vulkan = true;
                cfg.gpu_index = gpu_idx;
            }
        }
    }
#else
    (void)request_vulkan;
    (void)requested_gpu_index;
#endif
    return cfg;
}

inline void apply_ncnn_options(ncnn::Net& net, const NcnnBackendConfig& cfg) {
    net.clear();
    net.opt = ncnn::Option();
    net.opt.use_vulkan_compute = cfg.use_vulkan;
#if NCNN_VULKAN
    if (cfg.use_vulkan && cfg.gpu_index >= 0) {
        net.opt.vulkan_device_index = cfg.gpu_index;
    }
#endif
    net.opt.use_fp16_packed = cfg.use_fp16;
    net.opt.use_fp16_storage = cfg.use_fp16;
    net.opt.use_fp16_arithmetic = false;
    net.opt.use_winograd_convolution = true;
    net.opt.use_sgemm_convolution = true;
    net.opt.num_threads = cfg.cpu_threads;
}

// Derive a human-readable backend label from the actually loaded ncnn::Net options.
inline std::string format_ncnn_backend_label(const std::string& prefix, const ncnn::Net& net) {
#if NCNN_VULKAN
    if (net.opt.use_vulkan_compute) {
        std::string dev_name;
        const int gpu_count = ncnn::get_gpu_count();
        const int idx = net.opt.vulkan_device_index;
        if (idx >= 0 && idx < gpu_count) {
            const char* raw = ncnn::get_gpu_info(idx).device_name();
            if (raw && raw[0] != '\0') {
                dev_name = raw;
            }
        }
        if (!dev_name.empty()) {
            return prefix + " (Vulkan GPU: " + dev_name + ")";
        }
        return prefix + " (Vulkan GPU)";
    }
#endif
    return prefix + " (ncnn CPU " + std::to_string(net.opt.num_threads) + "T)";
}

// True when the loaded net stores GPU blobs as fp16 (Vulkan backend with fp16 storage/packed on).
inline bool ncnn_net_uses_fp16(const ncnn::Net& net) {
    return net.opt.use_vulkan_compute && (net.opt.use_fp16_storage || net.opt.use_fp16_packed);
}

// Validate a bounded EmbeddedModelData descriptor using explicit param_size (no strnlen):
// - param_data must be non-null and 0 < param_size < kMaxNcnnParamMemBytes
// - bin_data must be non-null, bin_size > 0, and 4-byte aligned (ncnn zero-copy weight reference)
inline bool validate_ncnn_embedded_model(const EmbeddedModelData& model,
                                         const char* label,
                                         std::string& err) {
    if (!model.param_data || !model.bin_data || model.bin_size == 0) {
        err = std::string("Invalid embedded ") + label + " memory buffer";
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(model.bin_data) % 4) != 0) {
        err = std::string("Embedded ") + label + " weight buffer must be 4-byte aligned";
        return false;
    }
    if (model.param_size == 0 || model.param_size >= kMaxNcnnParamMemBytes) {
        err = std::string("Embedded ") + label + " param buffer is empty or exceeds size limit";
        return false;
    }
    return true;
}

// Validate memory buffer preconditions before passing to ncnn::DataReaderFromMemory:
// - param_mem must be non-null, non-empty, and NUL-terminated within kMaxNcnnParamMemBytes
// - bin_mem must be non-null, non-empty, and 4-byte aligned (ncnn zero-copy weight reference)
inline bool validate_ncnn_memory_buffers(const char* param_mem,
                                         const unsigned char* bin_mem,
                                         size_t bin_size,
                                         size_t& out_param_len,
                                         const char* label,
                                         std::string& err) {
    if (!param_mem || !bin_mem || bin_size == 0) {
        err = std::string("Invalid embedded ") + label + " memory buffer";
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(bin_mem) % 4) != 0) {
        err = std::string("Embedded ") + label + " weight buffer must be 4-byte aligned";
        return false;
    }
    const size_t param_len = ::strnlen(param_mem, kMaxNcnnParamMemBytes);
    if (param_len == 0 || param_len >= kMaxNcnnParamMemBytes) {
        err = std::string("Embedded ") + label + " param buffer is empty or exceeds size limit";
        return false;
    }
    out_param_len = param_len;
    return true;
}

// Validate that an ncnn::Mat contains unpacked float32 elements (elemsize == 4, elempack == 1).
inline bool is_unpacked_fp32_mat(const ncnn::Mat& m) {
    return !m.empty() && m.elemsize == 4 && m.elempack == 1;
}

// True when every logical element of an unpacked float32 w*h*c tensor is finite.
inline bool is_fp32_mat_finite(const ncnn::Mat& m) {
    if (!is_unpacked_fp32_mat(m) || m.d != 1 || m.w <= 0 || m.h <= 0 || m.c <= 0) {
        return false;
    }
    const size_t plane_elems = static_cast<size_t>(m.w) * static_cast<size_t>(m.h);
    for (int q = 0; q < m.c; ++q) {
        const float* p = m.channel(q);
        for (size_t i = 0; i < plane_elems; ++i) {
            if (!std::isfinite(p[i])) {
                return false;
            }
        }
    }
    return true;
}

// Compute the exact logical element count (w * h) of a single-channel, depth-1, unpacked
// float32 ncnn::Mat without alignment padding from Mat::total().
// Returns 0 if the tensor is invalid or does not match c == 1, d == 1, w > 0, h > 0.
inline size_t ncnn_flat_fp32_elements(const ncnn::Mat& m) {
    if (!is_unpacked_fp32_mat(m) || m.c != 1 || m.d != 1 || m.w <= 0 || m.h <= 0) {
        return 0;
    }
    const size_t uw = static_cast<size_t>(m.w);
    const size_t uh = static_cast<size_t>(m.h);
    if (uw > std::numeric_limits<size_t>::max() / uh) {
        return 0;
    }
    return uw * uh;
}

// Pad an ncnn::Mat with a constant border value using a CPU ncnn::Option matching
// net.opt.num_threads. Skips ncnn::copy_make_border when all borders are 0.
inline ncnn::Mat ncnn_pad_constant(const ncnn::Mat& src,
                                   int top, int bottom, int left, int right,
                                   float value,
                                   const ncnn::Net& net) {
    if (src.empty()) {
        return {};
    }
    if (top == 0 && bottom == 0 && left == 0 && right == 0) {
        return src;
    }
    ncnn::Option cpu_opt;
    cpu_opt.use_vulkan_compute = false;
    cpu_opt.num_threads = clamp_ncnn_threads(net.opt.num_threads);
    ncnn::Mat dst;
    ncnn::copy_make_border(src, dst, top, bottom, left, right,
                           ncnn::BORDER_CONSTANT, value, cpu_opt);
    return dst;
}

inline bool load_ncnn_net_files(ncnn::Net& net,
                                const std::string& param_path,
                                const std::string& bin_path,
                                const char* label,
                                std::string& err) {
    if (net.load_param(param_path.c_str()) != 0) {
        err = std::string("Failed to load ") + label + " param: " + param_path;
        net.clear();
        return false;
    }
    if (net.load_model(bin_path.c_str()) != 0) {
        err = std::string("Failed to load ") + label + " bin: " + bin_path;
        net.clear();
        return false;
    }
    return true;
}

inline bool load_ncnn_net_memory(ncnn::Net& net,
                                 const char* param_mem,
                                 size_t param_len,
                                 const unsigned char* bin_mem,
                                 size_t bin_size,
                                 const char* label,
                                 std::string& err) {
    const unsigned char* param_cursor = reinterpret_cast<const unsigned char*>(param_mem);
    ncnn::DataReaderFromMemory param_dr(param_cursor, param_len);
    if (net.load_param(param_dr) != 0) {
        err = std::string("Failed to load embedded ") + label + " param";
        net.clear();
        return false;
    }
    const unsigned char* bin_cursor = bin_mem;
    ncnn::DataReaderFromMemory bin_dr(bin_cursor, bin_size);
    if (net.load_model(bin_dr) != 0 || bin_cursor == bin_mem) {
        err = std::string("Failed to load embedded ") + label + " weights";
        net.clear();
        return false;
    }
    return true;
}

struct NcnnNetLoadConfig {
    const char* component_label = "ncnn model";
    std::string_view model_name;
    bool use_vulkan = false;
    int cpu_threads = 1;
    int gpu_index = -1;   // explicit ncnn Vulkan device index (--gpu); -1 = ncnn default device
    bool use_fp16 = true; // fp16 packed/storage for this net (--fp32 turns it off)
};

// Attempt loading using resolved backend; if Vulkan loading fails, clear all nets and retry once on CPU.
// On final failure, clear all nets before returning false.
template <typename AttemptFn, typename ClearAllFn>
inline bool load_ncnn_with_fallback(const NcnnNetLoadConfig& load_cfg,
                                    AttemptFn&& attempt_load,
                                    ClearAllFn&& clear_all,
                                    std::string& err) {
    const NcnnBackendConfig cfg = resolve_ncnn_backend(
        load_cfg.use_vulkan, load_cfg.cpu_threads, load_cfg.gpu_index, load_cfg.use_fp16);
    if (attempt_load(cfg, err)) {
        return true;
    }
    if (cfg.use_vulkan) {
        clear_all();
        NcnnBackendConfig cpu_cfg;
        cpu_cfg.use_vulkan = false;
        cpu_cfg.gpu_index = -1;
        cpu_cfg.cpu_threads = cfg.cpu_threads;
        cpu_cfg.use_fp16 = cfg.use_fp16;
        std::string cpu_err;
        if (attempt_load(cpu_cfg, cpu_err)) {
            err.clear();
            return true;
        }
        err = cpu_err;
    }
    clear_all();
    return false;
}

// Load one or more ncnn::Nets with resolved backend, enforce `use_vulkan_compute` parity
// across all nets, run inference/Vulkan warmup probes, and fall back once to CPU on failure.
template <typename LoadNetsFn, typename ProbeFn>
inline bool load_ncnn_net_with_probe(std::initializer_list<ncnn::Net*> nets,
                                     const NcnnNetLoadConfig& load_cfg,
                                     LoadNetsFn&& load_nets,
                                     ProbeFn&& probe,
                                     std::string& err) {
    const char* label = load_cfg.component_label ? load_cfg.component_label : "ncnn model";
    const std::string suffix =
        load_cfg.model_name.empty() ? std::string() : (" for " + std::string(load_cfg.model_name));
    if (nets.size() == 0) {
        err = std::string(label) + " received no ncnn nets" + suffix;
        return false;
    }
    for (ncnn::Net* net : nets) {
        if (!net) {
            err = std::string(label) + " received null ncnn net" + suffix;
            return false;
        }
    }
    auto clear_all = [&]() {
        for (ncnn::Net* net : nets) {
            net->clear();
        }
    };
    return load_ncnn_with_fallback(
        load_cfg,
        [&](const NcnnBackendConfig& cfg, std::string& attempt_err) {
            for (ncnn::Net* net : nets) {
                apply_ncnn_options(*net, cfg);
            }
            if (!load_nets(attempt_err)) {
                return false;
            }
            const bool expected_vk = (*nets.begin())->opt.use_vulkan_compute;
            for (ncnn::Net* net : nets) {
                if (net->opt.use_vulkan_compute != expected_vk) {
                    attempt_err = std::string(label) +
                                  " Vulkan backend mismatch across nets" + suffix;
                    return false;
                }
            }
            const int probe_passes = expected_vk ? kVulkanWarmupPasses : 1;
            for (int pass = 0; pass < probe_passes; ++pass) {
                if (!probe()) {
                    attempt_err = std::string(label) +
                                  (pass == 0 ? " inference probe failed"
                                             : " Vulkan warmup probe failed") +
                                  suffix;
                    return false;
                }
            }
            return true;
        },
        clear_all,
        err);
}

// Single-net convenience overload delegating to the multi-net loader.
template <typename LoadNetFn, typename ProbeFn>
inline bool load_ncnn_net_with_probe(ncnn::Net& net,
                                     const NcnnNetLoadConfig& load_cfg,
                                     LoadNetFn&& load_net,
                                     ProbeFn&& probe,
                                     std::string& err) {
    return load_ncnn_net_with_probe(
        {&net}, load_cfg,
        std::forward<LoadNetFn>(load_net),
        std::forward<ProbeFn>(probe),
        err);
}

struct NcnnOutputSlot {
    const char* name = nullptr;
    ncnn::Mat* dst = nullptr;
    bool required = true;
};

#if NCNN_VULKAN
struct VkAllocatorsGuard {
    const ncnn::VulkanDevice* vkdev = nullptr;
    ncnn::VkAllocator* blob = nullptr;
    ncnn::VkAllocator* staging = nullptr;

    explicit VkAllocatorsGuard(const ncnn::VulkanDevice* dev) : vkdev(dev) {
        if (vkdev) {
            blob = vkdev->acquire_blob_allocator();
            staging = vkdev->acquire_staging_allocator();
        }
    }
    ~VkAllocatorsGuard() {
        if (vkdev) {
            if (blob) vkdev->reclaim_blob_allocator(blob);
            if (staging) vkdev->reclaim_staging_allocator(staging);
        }
    }

    VkAllocatorsGuard(const VkAllocatorsGuard&) = delete;
    VkAllocatorsGuard& operator=(const VkAllocatorsGuard&) = delete;
};
#endif

// Extract one or more output blobs from an ncnn::Net.
// When Vulkan compute is active, batches all extractions and downloads into a single
// ncnn::VkCompute submission (one submit_and_wait() instead of N round-trips).
inline bool extract_ncnn_outputs(const ncnn::Net& net,
                                 const char* input_name,
                                 const ncnn::Mat& in,
                                 const NcnnOutputSlot* slots,
                                 size_t count) {
    if (!input_name || in.empty() || !slots || count == 0) {
        return false;
    }

#if NCNN_VULKAN
    if (net.opt.use_vulkan_compute && net.vulkan_device() != nullptr) {
        const ncnn::VulkanDevice* vkdev = net.vulkan_device();
        // Declare allocators first so GPU Mats, VkCompute, and Extractor are destroyed before reclaim.
        VkAllocatorsGuard allocs(vkdev);
        if (!allocs.blob || !allocs.staging) {
            return false;
        }

        ncnn::Extractor ex = net.create_extractor();
        ex.set_blob_vkallocator(allocs.blob);
        ex.set_workspace_vkallocator(allocs.blob);
        ex.set_staging_vkallocator(allocs.staging);

        if (ex.input(input_name, in) != 0) {
            return false;
        }

        ncnn::VkCompute cmd(vkdev);
        ncnn::Option opt_dl = net.opt;
        opt_dl.blob_vkallocator = allocs.blob;
        opt_dl.workspace_vkallocator = allocs.blob;
        opt_dl.staging_vkallocator = allocs.staging;
        opt_dl.use_packing_layout = false;

        constexpr size_t kInlineSlots = 16;
        ncnn::VkMat gpu_outs_inline[kInlineSlots];
        uint8_t extract_ok_inline[kInlineSlots] = {};
        uint8_t downloaded_inline[kInlineSlots] = {};

        std::vector<ncnn::VkMat> gpu_outs_heap;
        std::vector<uint8_t> extract_ok_heap;
        std::vector<uint8_t> downloaded_heap;

        ncnn::VkMat* gpu_outs = gpu_outs_inline;
        uint8_t* extract_ok = extract_ok_inline;
        uint8_t* downloaded_from_gpu = downloaded_inline;
        if (count > kInlineSlots) {
            gpu_outs_heap.resize(count);
            extract_ok_heap.assign(count, 0);
            downloaded_heap.assign(count, 0);
            gpu_outs = gpu_outs_heap.data();
            extract_ok = extract_ok_heap.data();
            downloaded_from_gpu = downloaded_heap.data();
        }
        bool has_gpu_download = false;

        for (size_t i = 0; i < count; ++i) {
            if (!slots[i].name || !slots[i].dst) {
                if (slots[i].required) return false;
                continue;
            }
            const int ret = ex.extract(slots[i].name, gpu_outs[i], cmd);
            if (ret != 0) {
                if (slots[i].required) return false;
                continue;
            }
            extract_ok[i] = 1;
            if (!gpu_outs[i].empty()) {
                cmd.record_download(gpu_outs[i], *slots[i].dst, opt_dl);
                downloaded_from_gpu[i] = 1;
                has_gpu_download = true;
            }
        }

        if (has_gpu_download || cmd.pending_dispatch_total() > 0) {
            if (cmd.submit_and_wait() != 0) {
                return false;
            }
        }

        for (size_t i = 0; i < count; ++i) {
            if (!extract_ok[i]) continue;
            if (!downloaded_from_gpu[i]) {
                // Producer layer ran on CPU and already populated host blob_mats.
                if (ex.extract(slots[i].name, *slots[i].dst) != 0 && slots[i].required) {
                    return false;
                }
            } else if (!slots[i].dst->empty() && slots[i].dst->elempack != 1) {
                ncnn::Mat unpacked;
                ncnn::convert_packing(*slots[i].dst, unpacked, 1, opt_dl);
                *slots[i].dst = unpacked;
            }
            if (slots[i].required && slots[i].dst->empty()) {
                return false;
            }
        }
        return true;
    }
#endif

    ncnn::Extractor ex = net.create_extractor();
    if (ex.input(input_name, in) != 0) {
        return false;
    }
    for (size_t i = 0; i < count; ++i) {
        if (!slots[i].name || !slots[i].dst) {
            if (slots[i].required) return false;
            continue;
        }
        if ((ex.extract(slots[i].name, *slots[i].dst) != 0 || slots[i].dst->empty()) &&
            slots[i].required) {
            return false;
        }
    }
    return true;
}

// Safe wrapper around ncnn::Mat::from_pixels_roi_resize for 3-channel RGB/BGR inputs.
// ncnn::resize_bilinear_c3 indexes (srcw - 2) and (srch - 2) whenever srcw != dst_w or
// srch != dst_h, which reads before `src` when roiw < 2 or roih < 2.
// For 1px-wide or 1px-tall ROIs, replicate edge pixels into a >=2x2 buffer first.
inline ncnn::Mat ncnn_from_pixels_roi_resize_c3(const uint8_t* rgb,
                                                int pixel_type,
                                                int frame_w,
                                                int frame_h,
                                                int roix,
                                                int roiy,
                                                int roiw,
                                                int roih,
                                                int dst_w,
                                                int dst_h) {
    if (!rgb || !is_valid_rgb24_dims(frame_w, frame_h) ||
        roix < 0 || roiy < 0 || roiw <= 0 || roih <= 0 ||
        roix > frame_w - roiw || roiy > frame_h - roih ||
        dst_w <= 0 || dst_h <= 0) {
        return {};
    }

    const int stride = frame_w * 3;
    if (roiw >= 2 && roih >= 2) {
        if (roix == 0 && roiy == 0 && roiw == frame_w && roih == frame_h) {
            return ncnn::Mat::from_pixels_resize(rgb, pixel_type, frame_w, frame_h, dst_w, dst_h);
        }
        if (static_cast<int64_t>(roiy) * stride + static_cast<int64_t>(roix) * 3 <=
            std::numeric_limits<int>::max()) {
            return ncnn::Mat::from_pixels_roi_resize(
                rgb, pixel_type, frame_w, frame_h, stride,
                roix, roiy, roiw, roih, dst_w, dst_h);
        }
    }

    if (roiw == dst_w && roih == dst_h) {
        const size_t offset = static_cast<size_t>(roiy) * static_cast<size_t>(stride) +
                              static_cast<size_t>(roix) * 3;
        return ncnn::Mat::from_pixels(rgb + offset, pixel_type, roiw, roih, stride);
    }

    const int pad_w = std::max(roiw, 2);
    const int pad_h = std::max(roih, 2);
    if (!is_valid_rgb24_dims(pad_w, pad_h)) {
        return {};
    }
    std::vector<uint8_t> padded(static_cast<size_t>(pad_w) * static_cast<size_t>(pad_h) * 3);
    for (int y = 0; y < pad_h; ++y) {
        const int sy = roiy + std::min(y, roih - 1);
        const uint8_t* src_row = rgb + static_cast<size_t>(sy) * static_cast<size_t>(stride);
        uint8_t* dst_row = padded.data() + static_cast<size_t>(y) * static_cast<size_t>(pad_w) * 3;
        for (int x = 0; x < pad_w; ++x) {
            const int sx = roix + std::min(x, roiw - 1);
            const uint8_t* sp = src_row + static_cast<size_t>(sx) * 3;
            uint8_t* dp = dst_row + static_cast<size_t>(x) * 3;
            dp[0] = sp[0];
            dp[1] = sp[1];
            dp[2] = sp[2];
        }
    }
    return ncnn::Mat::from_pixels_resize(padded.data(), pixel_type, pad_w, pad_h, dst_w, dst_h);
}

inline ncnn::Mat ncnn_from_pixels_resize_c3(const uint8_t* rgb,
                                            int pixel_type,
                                            int width,
                                            int height,
                                            int dst_w,
                                            int dst_h) {
    return ncnn_from_pixels_roi_resize_c3(rgb, pixel_type, width, height, 0, 0, width, height, dst_w, dst_h);
}

} // namespace acam
