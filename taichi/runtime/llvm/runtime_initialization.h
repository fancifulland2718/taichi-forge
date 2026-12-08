#pragma once

#include <cstddef>
#include <cstdint>

namespace taichi::lang {

// Allocation fact shared with, and statically checked against, device code.
// Keep LLVMRuntime and its initialization response ABI unchanged: old compiled
// kernels still access the same random-state pointer and use the same PRNG.
inline constexpr std::size_t kLlvmRuntimeRandStateBytes =
    4 * sizeof(std::uint32_t) + sizeof(std::int32_t);

// Returned once in the existing runtime result buffer. These are borrowed
// addresses owned by this runtime, never persisted in a compiled artifact.
// Publishing both in one response avoids a later device query or extra sync
// when an ordinary recording needs the same temporaries as its payload.
struct LlvmRuntimeInitialization {
  std::uint64_t runtime;
  std::uint64_t temporaries;
};
static_assert(sizeof(LlvmRuntimeInitialization) == 2 * sizeof(std::uint64_t));

}  // namespace taichi::lang
