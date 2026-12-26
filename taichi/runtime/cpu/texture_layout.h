#pragma once

#include <cstdint>

namespace taichi::lang::cpu {

// Private to a host allocation and its CPU bitcode. The packed f32 pixels
// follow this header. Neither the header nor a pointer is part of an archive.
struct TextureLayout {
  int32_t extent[3];
  int32_t dimensions;
  int32_t channels;
  int32_t linear;
  int32_t clamp_mask;
};

}  // namespace taichi::lang::cpu
