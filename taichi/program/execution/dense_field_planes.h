#pragma once

#include <optional>
#include "taichi/ir/snode.h"
#include "taichi/program/program.h"

namespace taichi::lang::program_detail {

// A sequence of separately placed scalar fields is a single host transfer
// only if the compiled layout proves adjacency in the requested lane order.
// The caller holds the submission guard until the transfer is complete.
inline std::optional<DevicePtr> dense_field_plane_span(
    Program &program,
    const std::vector<SNode *> &planes,
    std::size_t bytes,
    std::size_t n) {
  if (planes.empty() || n == 0 || bytes % planes.size() != 0) {
    return std::nullopt;
  }
  const auto plane_bytes = bytes / planes.size();
  DevicePtr first{};
  for (std::size_t i = 0; i < planes.size(); ++i) {
    SNode *leaf = planes[i];
    if (!leaf || leaf->type != SNodeType::place || !leaf->parent ||
        leaf->parent->type != SNodeType::dense || !leaf->parent->parent ||
        leaf->parent->parent->type != SNodeType::root ||
        leaf->num_active_indices != 1 || !leaf->dt->is<PrimitiveType>() ||
        leaf->is_bit_level || leaf->dt != planes[0]->dt ||
        leaf->get_total_num_elements_towards_root() != n) {
      return std::nullopt;
    }
    const std::size_t item_bytes = data_type_size(leaf->dt);
    if (item_bytes < 4 || plane_bytes % item_bytes ||
        plane_bytes / item_bytes != n ||
        program.get_dense_field_stride(leaf, item_bytes) != item_bytes) {
      return std::nullopt;
    }
    const DevicePtr ptr = program.get_dense_field_device_ptr(leaf);
    if (i == 0) {
      first = ptr;
    } else if (ptr.device != first.device || ptr.alloc_id != first.alloc_id ||
               ptr.offset < first.offset ||
               ptr.offset - first.offset != i * plane_bytes) {
      return std::nullopt;
    }
  }
  return first;
}

}  // namespace taichi::lang::program_detail
