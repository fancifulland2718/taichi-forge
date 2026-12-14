#pragma once

#include <algorithm>
#include "taichi/rhi/vulkan/vulkan_device.h"

namespace taichi::lang::vulkan {

// These SPIR-V 1.3 shaders have 256 invocations and a fixed subgroup size.
// The pipeline must also request full subgroups for the logical lane indices.
struct PrimitiveSubgroups {
  uint32_t width;
  bool full;
  bool basic;
  bool ballot;
  bool arithmetic;
  uint32_t shared_bytes;
  uint32_t max_threads;

  constexpr bool supports_workgroup() const {
    return max_threads >= 256;
  }

  constexpr const char *layout_error() const {
    if (!supports_workgroup())
      return "requires_256_workgroup_invocations";
    if (!basic)
      return "compute_subgroup_basic_unavailable";
    if (!width || width > 128 || 256 % width != 0)
      return "unknown_or_incompatible_subgroup_size";
    if (!full)
      return "full_compute_subgroups_not_enabled";
    return nullptr;
  }

  constexpr const char *rank_error() const {
    if (auto error = layout_error())
      return error;
    if (!ballot)
      return "compute_ballot_unavailable";
    return 256 / width > 64 ? "rank_histogram_exceeds_64_groups" : nullptr;
  }

  constexpr const char *scan_error() const {
    if (auto error = layout_error())
      return error;
    if (!arithmetic)
      return "compute_arithmetic_unavailable";
    return 256 / width > width ? "second_scan_exceeds_one_subgroup" : nullptr;
  }

  constexpr const char *radix8_error() const {
    if (auto error = rank_error())
      return error;
    // One column per subgroup for each of 256 digits in local_hist[2048].
    if (256 / width > 8)
      return "radix8_histogram_exceeds_8_groups";
    if (auto error = scan_error())
      return error;
    // A sort cache also serves raw64 pairs (2048 uints + 2048 uvec2 + 256
    // uints).
    return shared_bytes < 25600 ? "radix8_raw64_shared_memory_limit" : nullptr;
  }
};

inline PrimitiveSubgroups primitive_subgroups(const VulkanDevice &device) {
  const auto &caps = device.get_caps();
  const auto &limits = device.get_vk_physical_device_props().limits;
  return {device.vk_caps().subgroup_size,
          device.vk_caps().compute_full_subgroups,
          caps.get(DeviceCapability::spirv_has_subgroup_basic) != 0,
          caps.get(DeviceCapability::spirv_has_subgroup_ballot) != 0,
          caps.get(DeviceCapability::spirv_has_subgroup_arithmetic) != 0,
          limits.maxComputeSharedMemorySize,
          std::min(limits.maxComputeWorkGroupInvocations,
                   limits.maxComputeWorkGroupSize[0])};
}

}  // namespace taichi::lang::vulkan
