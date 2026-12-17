#pragma once

#include <stdexcept>
#include <unordered_set>

#include "external/SPIRV-Headers/include/spirv/unified1/spirv.hpp"
#include "spirv-tools/libspirv.hpp"
#include "taichi/rhi/common/spirv_capability.h"

namespace taichi::lang::vulkan {

// Inspect the actual instructions, including cached and precompiled shaders.
// A module may use both global 64-bit atomics and plain shared 64-bit data.
// Neither the capability nor an allocation alone identifies a shared atomic.
inline const char *shared_atomic64_opcode(const uint32_t *words, size_t count) {
  if (!spirv_declares_capability(words, count, spv::CapabilityInt64Atomics) &&
      !spirv_declares_capability(words, count, spv::CapabilityAtomicFloat64AddEXT) &&
      !spirv_declares_capability(words, count, spv::CapabilityAtomicFloat64MinMaxEXT))
    return nullptr;

  struct Types {
    std::unordered_set<uint32_t> wide, shared_ptr, address;
    const char *op{nullptr};
  } types;
  const auto visit = [](void *data, const spv_parsed_instruction_t *inst) {
    auto &seen = *static_cast<Types *>(data);
    const auto op = inst->opcode;
    const auto *w = inst->words;
    if ((op == spv::OpTypeInt || op == spv::OpTypeFloat) && w[2] == 64) {
      seen.wide.insert(inst->result_id);
    } else if (op == spv::OpTypePointer && w[2] == spv::StorageClassWorkgroup &&
               seen.wide.count(w[3])) {
      seen.shared_ptr.insert(inst->result_id);
    } else if (op == spv::OpFunction && seen.shared_ptr.empty()) {
      // All types precede functions. Some producers declare a device's
      // capabilities even for shaders with no such Workgroup pointer.
      return SPV_REQUESTED_TERMINATION;
    } else if (inst->type_id && seen.shared_ptr.count(inst->type_id)) {
      seen.address.insert(inst->result_id);
    } else if ((op >= spv::OpAtomicLoad && op <= spv::OpAtomicXor) ||
               op == spv::OpAtomicFAddEXT || op == spv::OpAtomicFMinEXT ||
               op == spv::OpAtomicFMaxEXT) {
      if (seen.address.count(w[op == spv::OpAtomicStore ? 1 : 3])) {
        seen.op = spvOpcodeString(op);
        return SPV_REQUESTED_TERMINATION;
      }
    }
    return SPV_SUCCESS;
  };
  spvtools::Context context(SPV_ENV_VULKAN_1_3);
  const auto status = spvBinaryParse(context.CContext(), &types, words, count,
                                     nullptr, visit, nullptr);
  if (status != SPV_SUCCESS && status != SPV_REQUESTED_TERMINATION)
    throw std::runtime_error("Cannot inspect Vulkan Workgroup 64-bit atomics");
  return types.op;
}

}  // namespace taichi::lang::vulkan
