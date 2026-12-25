#include "taichi/runtime/texture_collection.h"

#include <atomic>
#include <limits>
#include "taichi/program/texture.h"
#ifdef TI_WITH_CUDA
#include "taichi/rhi/cuda/cuda_context.h"
#include "taichi/rhi/cuda/cuda_driver.h"
#endif

namespace taichi::lang {
namespace {
std::atomic<std::uint64_t> next_snapshot_id{1};
}

void validate_texture_collection_capacity(Arch arch,
                                          const DeviceCapabilityConfig &caps,
                                          std::size_t capacity) {
  TI_ERROR_IF(!capacity, "TextureCollection requires live Texture members");
  if (arch == Arch::cuda) {
    TI_ERROR_IF(capacity > (std::numeric_limits<int>::max)() ||
                    capacity > SIZE_MAX / sizeof(CudaTextureEntry),
                "CUDA TextureCollection exceeds native capacity");
    return;
  }
  TI_ERROR_IF(arch != Arch::vulkan,
              "TextureCollection requires managed Vulkan or CUDA textures");
  TI_ERROR_IF(
      !caps.get(
          DeviceCapability::spirv_has_sampled_image_array_non_uniform_indexing),
      "TextureCollection requires sampled-image non-uniform indexing");
  TI_ERROR_IF(
      capacity >
              caps.get(DeviceCapability::max_sampled_texture_collection_size) ||
          capacity > (std::numeric_limits<int>::max)(),
      "TextureCollection exceeds the device sampled-image descriptor "
      "limit or native capacity representation");
}

CudaTextureTable::CudaTextureTable(
    const std::vector<CudaTextureEntry> &entries) {
#ifdef TI_WITH_CUDA
  TI_ERROR_IF(entries.empty() || entries.size() > INT32_MAX,
              "Invalid CUDA TextureCollection capacity");
  for (const auto &entry : entries) {
    TI_ERROR_IF(!entry.sampled || !entry.fetch || !entry.width ||
                    !entry.height || !entry.levels,
                "CUDA TextureCollection requires live 2D sampled images");
  }
  auto guard = CUDAContext::get_instance().get_guard();
  auto &driver = CUDADriver::get_instance();
  const auto bytes = entries.size() * sizeof(CudaTextureEntry);
  driver.malloc(&data_, bytes);
  try {
    driver.memcpy_host_to_device(
        data_, const_cast<CudaTextureEntry *>(entries.data()), bytes);
  } catch (...) {
    driver.mem_free.call_with_warning(data_);
    throw;
  }
#else
  TI_ERROR("CUDA TextureCollection requires a CUDA runtime");
#endif
}

CudaTextureTable::~CudaTextureTable() {
#ifdef TI_WITH_CUDA
  if (!data_)
    return;
  // Captures hold their own reference. Ordinary launches may outlive their
  // Python arguments, so pair cuMemAlloc with its synchronous release.
  auto guard = CUDAContext::get_instance().get_guard();
  CUDADriver::get_instance().mem_free.call_with_warning(data_);
#endif
}

void validate_texture_collection_member(int dimensions,
                                        ImageDimension dimension,
                                        BufferFormat format) {
  const int actual = dimension == ImageDimension::d1D   ? 1
                     : dimension == ImageDimension::d2D ? 2
                     : dimension == ImageDimension::d3D ? 3
                                                        : 0;
  TI_ERROR_IF(!actual || dimensions != actual,
              "TextureCollection members must have the same dimensionality");
  TI_ERROR_IF(!is_float_sampled_texture_format(format),
              "TextureCollection requires floating-point or normalized "
              "sampled formats");
}

std::uint64_t allocate_texture_collection_snapshot_id() {
  auto next = next_snapshot_id.load(std::memory_order_relaxed);
  for (;;) {
    TI_ERROR_IF(
        next == 0 || next == (std::numeric_limits<std::uint64_t>::max)(),
        "TextureCollection snapshot identity space was exhausted");
    if (next_snapshot_id.compare_exchange_weak(next, next + 1,
                                               std::memory_order_relaxed,
                                               std::memory_order_relaxed))
      return next;
  }
}
}  // namespace taichi::lang
