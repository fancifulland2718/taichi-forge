#pragma once

#include <cstdint>

namespace taichi::zip {
inline constexpr uint64_t kMaxInput = uint64_t{2} << 30;
inline constexpr uint64_t kMaxExpanded = uint64_t{4} << 30;

// Reserve against the declared total and bound individual allocations. The
// ratio is secondary so highly compressible valid DEFLATE streams still fit.
inline bool admit_member(uint64_t compressed, uint64_t expanded,
                         uint64_t input, uint64_t &remaining) {
  if (compressed > input || expanded > (512u << 20) || expanded > remaining ||
      expanded > (1u << 20) + 2048ull * compressed)
    return false;
  remaining -= expanded;
  return true;
}
}  // namespace taichi::zip
