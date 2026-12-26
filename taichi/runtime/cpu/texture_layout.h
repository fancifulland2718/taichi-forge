#pragma once

#include <cstddef>
#include <cstdint>

namespace taichi::lang::cpu {

// Only a 2D chain has this extra state between the header and packed f32
// pixels. Keep the single-level header and its data offset unchanged.
struct MipState {
  uint32_t uploaded;
  int32_t linear;
};

struct TextureLayout {
  int32_t width;
  int32_t height;
  int32_t depth_or_levels;
  int32_t dimensions;
  int32_t channels;
  int32_t linear;
  int32_t clamp_mask;

  int levels() const {
    return dimensions == 2 ? depth_or_levels : 1;
  }
  MipState *mips() {
    return reinterpret_cast<MipState *>(this + 1);
  }
  int extent(int axis, int level) const {
    const int depth = dimensions == 3 ? depth_or_levels : 1;
    const int n = (axis == 0 ? width : axis == 1 ? height : depth) >> level;
    return n ? n : 1;
  }
  std::size_t bytes(int level) const {
    return std::size_t(extent(0, level)) * extent(1, level) *
           extent(2, level) * channels * sizeof(float);
  }
  // Creation checks the whole sum before publishing this immutable layout.
  std::size_t offset(int level) const {
    auto start = sizeof(TextureLayout) + (levels() > 1 ? sizeof(MipState) : 0);
    for (int i = 0; i < level; ++i)
      start += bytes(i);
    return start;
  }
};

}  // namespace taichi::lang::cpu
