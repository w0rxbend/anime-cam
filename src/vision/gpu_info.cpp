#include "vision/gpu_info.hpp"

#include "vision/ncnn_loader.hpp"

#include "platform.h"
#if NCNN_VULKAN
#include "gpu.h"
#endif

namespace acam {

#if NCNN_VULKAN

int vulkan_device_count() {
    const int n = ncnn::get_gpu_count();
    return n > 0 ? n : 0;
}

int vulkan_default_device() {
    const int n = vulkan_device_count();
    if (n <= 0) return -1;
    const int idx = ncnn::get_default_gpu_index();
    return (idx >= 0 && idx < n) ? idx : -1;
}

bool vulkan_device_usable(int index) {
    if (index < 0) return false; // before touching the Vulkan loader
    // Same rule as the loader's backend choice, so "usable" here means "will be used" there.
    return is_hardware_vulkan_device(index, vulkan_device_count());
}

std::string vulkan_device_name(int index) {
    if (index < 0) return {};
    if (index >= vulkan_device_count()) return {};
    const char* raw = ncnn::get_gpu_info(index).device_name();
    return raw ? std::string(raw) : std::string();
}

void shutdown_vulkan() {
    ncnn::destroy_gpu_instance();
}

#else

int vulkan_device_count() { return 0; }
int vulkan_default_device() { return -1; }
bool vulkan_device_usable(int) { return false; }
std::string vulkan_device_name(int) { return {}; }
void shutdown_vulkan() {}

#endif

} // namespace acam
