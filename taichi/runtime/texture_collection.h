#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>
#include "taichi/rhi/device.h"

namespace taichi::lang {

// Device-only snapshot, built from live image owners at preparation time.
// Neither the table address nor these object handles belong in an archive.
struct CudaTextureEntry {
  std::uint64_t sampled, fetch;
  std::uint32_t width, height, levels, reserved;
};
static_assert(sizeof(CudaTextureEntry) == 32);

class CudaTextureTable {
 public:
  explicit CudaTextureTable(const std::vector<CudaTextureEntry> &entries);
  ~CudaTextureTable();
  CudaTextureTable(const CudaTextureTable &) = delete;
  CudaTextureTable &operator=(const CudaTextureTable &) = delete;

  std::uint64_t address() const {
    return reinterpret_cast<std::uint64_t>(data_);
  }
  void abandon() noexcept {
    data_ = nullptr;
  }

 private:
  void *data_{nullptr};
};

// Shared cold facts for immutable sampled-image tables. Callers retain the
// image owners and validate device identity; no Program or submission is owned.
void validate_texture_collection_capacity(Arch arch,
                                          const DeviceCapabilityConfig &caps,
                                          std::size_t capacity);
void validate_texture_collection_member(int dimensions,
                                        ImageDimension dimension,
                                        BufferFormat format);

// One process-monotonic identity space for both JIT and native resource tables.
// Object addresses may be reused after retirement and are not cache identities.
std::uint64_t allocate_texture_collection_snapshot_id();

}  // namespace taichi::lang
