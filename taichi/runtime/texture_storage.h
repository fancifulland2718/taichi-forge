#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "taichi/rhi/device.h"

namespace taichi::lang {

class LaunchContextBuilder;

// CUDA texture parameters use the existing three-dimensional image shape.
// Unlike ndarrays, they have no byte strides. Use these three reserved words
// for an unfiltered, unclamped fetch view (lo, hi) and the allocated count.
enum class CudaTextureWord : int { fetch_lo, fetch_hi, levels };
void bind_cuda_texture_metadata(LaunchContextBuilder &context,
                                const std::vector<int> &argument,
                                std::uint64_t fetch_object,
                                uint32_t levels);

// Checked logical mip layout, shared by owned and borrowed image resources.
// These sizes describe packed texels, not driver allocation/residency.
ImageParams image_mip_parameters(const ImageParams &params, uint32_t level);
std::size_t image_logical_bytes(const ImageParams &params);
bool cuda_rw_texture_supported(const ImageParams &params);

#ifdef TI_WITH_LLVM
namespace cpu {
struct MipState;
bool has_uploaded_prefix(DeviceAllocation image, int count);
DeviceAllocation allocate_texture(Device &device, const ImageParams &params);

// The enclosing launch or prepared plan retains both allocations.
class TextureUpload {
 public:
  TextureUpload(DeviceAllocation image,
                DevicePtr pixels,
                std::size_t bytes,
                uint32_t level = 0);
  void run() const;

 private:
  std::size_t bytes_;
  MipState *mips_{nullptr};
  uint32_t level_;
  void *dst_{nullptr};
  void *src_{nullptr};
};
}  // namespace cpu
#endif

// Backend storage shared by managed JIT textures and native AOT resources.
// The enclosing owner retains its CUDA context, serializes device updates and
// retires all sampling work before destruction. This object does not create a
// Program, own a submission queue, or change generation/admission policy.
class CudaTextureStorage {
 public:
  explicit CudaTextureStorage(const ImageParams &params);
  ~CudaTextureStorage();
  CudaTextureStorage(const CudaTextureStorage &) = delete;
  CudaTextureStorage &operator=(const CudaTextureStorage &) = delete;

  std::uint64_t sampled_object() const {
    return sampled_object_;
  }
  const std::uint64_t *sampled_object_address() const {
    return &sampled_object_;
  }
  std::uint64_t fetch_object() const {
    return fetch_object_ ? fetch_object_ : sampled_object_;
  }
  std::uint64_t surface_object() const {
    return surface_object_;
  }
  const std::uint64_t *surface_object_address() const {
    return &surface_object_;
  }
  // Logical texel bytes, not driver allocation/residency accounting.
  std::size_t texel_bytes() const {
    return texel_bytes_;
  }
  std::size_t logical_bytes() const {
    return logical_bytes_;
  }

  // Complete packed upload, preserving Forge's logical ndarray axis order.
  // Caller validates source ownership/shape/size and orders prior producers.
  void upload_device(std::uint64_t source, uint32_t level = 0);
  // Enqueue the same packed transfer on the enclosing execution's stream.
  // Source and image remain leased through its completion.
  void upload_device_async(std::uint64_t source, void *stream, uint32_t level);
  // A packed rectangle uses logical (x,y) coordinates. This never grants
  // initialization of the target level, even when it covers that level.
  void upload_region_async(std::uint64_t source,
                           void *stream,
                           uint32_t level,
                           uint32_t x,
                           uint32_t y,
                           uint32_t width,
                           uint32_t height);
  bool has_complete_managed_uploads() const;
  bool has_managed_prefix(uint32_t count) const;
  void upload_managed_async(std::uint64_t source, uint32_t level);

 private:
  void upload(std::uint64_t source, void *stream, bool asynchronous,
              uint32_t level, const std::array<uint32_t, 4> *region = nullptr);
  void release() noexcept;
  void *array_{nullptr};
  void *mipmapped_array_{nullptr};
  std::vector<void *> levels_;
  // Full uploads issued by the managed Texture. Native execution plans
  // independently prove initialization in their recording state.
  std::atomic<std::uint32_t> uploaded_levels_{0};
  std::uint64_t sampled_object_{0};
  std::uint64_t fetch_object_{0};
  std::uint64_t surface_object_{0};
  std::array<std::size_t, 3> physical_extent_{};
  std::size_t texel_bytes_{0};
  std::size_t logical_bytes_{0};
};

}  // namespace taichi::lang
