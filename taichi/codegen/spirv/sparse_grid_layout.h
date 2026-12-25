#pragma once

#include <cstdint>

namespace taichi::lang::spirv {

// Distances in u32 words from the end of the bound root buffer. Pointer
// axis zero does not enter any stride. Block axis zero does, since it
// separates the grid coordinate from the in-block coordinate.
struct SparseGridLayout {
  uint32_t pointer_axes;
  uint32_t block_axes;

  static uint32_t count(uint32_t mask) {
    uint32_t n = 0;
    for (; mask; mask &= mask - 1)
      ++n;
    return n;
  }

  uint32_t pointer_axis(int axis) const {
    return count(pointer_axes >> axis);
  }
  uint32_t block_stride() const {
    return count(pointer_axes >> 1) + 1;
  }
  uint32_t block_cells() const {
    return block_stride() + 1;
  }
  uint32_t block_axis(int axis) const {
    return block_cells() + count(block_axes >> axis);
  }
  uint32_t words() const {
    return block_axes ? block_axis(0) : count(pointer_axes >> 1);
  }
};

}  // namespace taichi::lang::spirv
