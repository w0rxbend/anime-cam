#pragma once

#include <string>

namespace acam {

// Thin ncnn-free view of the Vulkan devices ncnn can see (creates the ncnn GPU
// instance on first use). All functions are safe without any Vulkan driver.

// Number of Vulkan devices (0 when ncnn was built without Vulkan or none exist).
int vulkan_device_count();

// ncnn's default device index, or -1 when there is none.
int vulkan_default_device();

// True when `index` names a real (non-software) Vulkan device usable for inference.
bool vulkan_device_usable(int index);

// Device name for `index`, or an empty string when out of range.
std::string vulkan_device_name(int index);

// Release ncnn's global Vulkan instance. Call once at process exit, after every
// FaceDetector / Stylizer / PersonSegmenter has been destroyed. Safe to call when never
// created.
void shutdown_vulkan();

} // namespace acam
