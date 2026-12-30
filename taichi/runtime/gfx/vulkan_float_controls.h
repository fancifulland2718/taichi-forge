#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include "spirv/unified1/spirv.hpp"
#include "taichi/rhi/vulkan/vulkan_device.h"

namespace taichi::lang::gfx {

// A Vulkan driver can assume that floating arithmetic produces neither NaN
// nor infinity, even when the result is subsequently inspected as integer
// bits. Request preservation at pipeline creation: JIT and portable AOT
// share this path, including kernels compiled before the device was known.
// An empty return keeps the original module and its capability requirements.
inline std::vector<uint32_t> preserve_inspected_floats(
    const vulkan::VulkanDevice &device,
    const std::vector<uint32_t> &code) {
  if (device.vk_caps().vk_api_version < VK_API_VERSION_1_2 ||
      device.get_vk_physical_device_props().apiVersion < VK_API_VERSION_1_2 ||
      code.size() < 5 || code[0] != spv::MagicNumber || code[3] > 0x3fffff ||
      std::find(code.begin() + 5, code.end(), (4u << 16) | spv::OpBitcast) ==
          code.end()) {
    return {};
  }

  // Track scalar widths by result ID. A storage bitcast followed by OpStore
  // alone does not inspect the bits and must not change the arithmetic mode.
  struct Widths {
    uint8_t type = 0;
    uint8_t value = 0;
    uint8_t bitcast = 0;
  };
  std::vector<Widths> ids(code[3]);
  unsigned inspected = 0;
  uint32_t entry = 0;
  size_t capabilities_end = 5, entry_end = 0;
  for (size_t i = 5; i < code.size();) {
    const auto *p = code.data() + i;
    const auto n = p[0] >> 16;
    if (!n || n > code.size() - i)
      return {};
    const auto op = static_cast<spv::Op>(p[0] & 0xffff);
    if (op == spv::OpCapability && n == 2) {
      if (p[1] == spv::CapabilitySignedZeroInfNanPreserve)
        return {};
      capabilities_end = i + n;
    } else if (op == spv::OpEntryPoint && n >= 4) {
      if (entry || p[1] != spv::ExecutionModelGLCompute)
        return {};
      entry = p[2];
      entry_end = i + n;
    } else if (op == spv::OpTypeFloat && n == 3 && p[1] < ids.size()) {
      if (p[2] == 16 || p[2] == 32 || p[2] == 64)
        ids[p[1]].type = p[2] / 16;
    } else if (op == spv::OpTypeVector && n == 4 && p[1] < ids.size() &&
               p[2] < ids.size()) {
      ids[p[1]].type = ids[p[2]].type;
    } else if (n >= 3 && p[1] < ids.size() && p[2] < ids.size()) {
      if (ids[p[1]].type) {
        ids[p[2]].value = ids[p[1]].type;
      } else if (op == spv::OpBitcast && n == 4 && p[3] < ids.size()) {
        // Keep the original precision through signed/unsigned reinterpretation.
        ids[p[2]].bitcast = ids[p[3]].value | ids[p[3]].bitcast;
      } else if (n == 5 && p[3] < ids.size() && p[4] < ids.size() &&
                 ((op >= spv::OpIEqual && op <= spv::OpSLessThanEqual) ||
                  (op >= spv::OpShiftRightLogical &&
                   op <= spv::OpBitwiseAnd))) {
        // Integer comparisons, shifts and masks inspect the bit pattern.
        inspected |= ids[p[3]].bitcast | ids[p[4]].bitcast;
      } else if (n == 6 && p[3] < ids.size() &&
                 (op == spv::OpBitFieldSExtract ||
                  op == spv::OpBitFieldUExtract)) {
        inspected |= ids[p[3]].bitcast;
      }
    }
    i += n;
  }
  if (!inspected || !entry || capabilities_end >= entry_end)
    return {};

  const auto query =
      device.vk_device().instance_functions().vkGetPhysicalDeviceProperties2;
  if (!query)
    return {};
  VkPhysicalDeviceFloatControlsProperties controls{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES};
  VkPhysicalDeviceProperties2 properties{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
  properties.pNext = &controls;
  query(device.vk_physical_device(), &properties);
  inspected &= (controls.shaderSignedZeroInfNanPreserveFloat16 ? 1 : 0) |
               (controls.shaderSignedZeroInfNanPreserveFloat32 ? 2 : 0) |
               (controls.shaderSignedZeroInfNanPreserveFloat64 ? 4 : 0);
  if (!inspected)
    return {};

  std::vector<uint32_t> result;
  result.reserve(code.size() + 24);
  result.insert(result.end(), code.begin(), code.begin() + capabilities_end);
  result.insert(result.end(), {(2u << 16) | spv::OpCapability,
                               spv::CapabilitySignedZeroInfNanPreserve});
  if (code[1] < 0x10400) {
    constexpr char name[] = "SPV_KHR_float_controls";
    constexpr auto words = (sizeof(name) + 3) / 4;
    result.push_back(((words + 1) << 16) | spv::OpExtension);
    const auto offset = result.size();
    result.resize(offset + words);
    std::memcpy(result.data() + offset, name, sizeof(name));
  }
  result.insert(result.end(), code.begin() + capabilities_end,
                code.begin() + entry_end);
  for (uint32_t width : {16u, 32u, 64u}) {
    if (inspected & (width / 16))
      result.insert(result.end(),
                    {(4u << 16) | spv::OpExecutionMode, entry,
                     spv::ExecutionModeSignedZeroInfNanPreserve, width});
  }
  result.insert(result.end(), code.begin() + entry_end, code.end());
  return result;
}

}  // namespace taichi::lang::gfx
