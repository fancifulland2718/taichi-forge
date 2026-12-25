#pragma once

#include <cstdint>
#include <vector>

namespace taichi::lang::spirv {

// Distances in u32 words from the end of the root buffer. The grid's
// leading dimension is implicit in the slot count. Block dimensions all
// participate in splitting field coordinates, including the first axis.
struct SparseGridLayout {
  static uint32_t count(uint32_t mask) {
    uint32_t n = 0;
    for (; mask; mask &= mask - 1)
      ++n;
    return n;
  }

  struct Block {
    uint32_t axes;
    uint32_t stride;

    uint32_t cells() const {
      return stride + 1;
    }
    uint32_t axis(int i) const {
      return cells() + count(axes >> i);
    }
  };

  explicit SparseGridLayout(uint32_t axes)
      : pointer_axes(axes), words(count(axes >> 1)) {
  }

  uint32_t pointer_axis(int axis) const {
    return count(pointer_axes >> axis);
  }
  void append(uint32_t axes) {
    blocks.push_back({axes, words + 1});
    words = blocks.back().axis(0);
  }

  uint32_t pointer_axes;
  uint32_t words;
  std::vector<Block> blocks;
};

}  // namespace taichi::lang::spirv
