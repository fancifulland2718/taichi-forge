#pragma once

#include "taichi/runtime/native_image.h"
#include "taichi/runtime/texture_collection.h"

namespace taichi::lang {
class RuntimeFaultDomain;

// Immutable descriptor order with one retained owner per distinct image.
// Vulkan records the image views. CUDA owns only the device descriptor table.
class NativeTextureCollection final : public NativeResource {
 public:
  NativeTextureCollection(
      Device &device,
      int dimensions,
      const std::vector<std::shared_ptr<NativeSampledImage>> &members,
      Arch arch = Arch::vulkan,
      const std::shared_ptr<RuntimeFaultDomain> &fault = {});
  Arch arch() const override {
    return arch_;
  }
  Device &device() const override {
    return device_;
  }
  size_t workspace_bytes() const override {
    return 0;
  }
  size_t device_payload_bytes() const override {
    // Count each descriptor slot, including aliases. The images themselves
    // are accounted by their retained owners.
    return cuda_table_ ? capacity_ * sizeof(CudaTextureEntry) : 0;
  }
  size_t capacity() const {
    return capacity_;
  }
  uint64_t cuda_address() const {
    return cuda_table_ ? cuda_table_->address() : 0;
  }
  int dimensions() const {
    return dimensions_;
  }
  uint64_t snapshot_id() const {
    return snapshot_id_;
  }
  const std::vector<DeviceAllocation> &allocations() const {
    return allocations_;
  }
  const auto &owners() const {
    return owners_;
  }
  void validate_sampling(const NativeRecordingState &state) const;

 private:
  Device &device_;
  const Arch arch_;
  const int dimensions_;
  const size_t capacity_;
  const uint64_t snapshot_id_;
  std::vector<DeviceAllocation> allocations_;
  std::vector<std::shared_ptr<NativeSampledImage>> owners_;
  std::shared_ptr<CudaTextureTable> cuda_table_;
};

class NativeTextureCollectionKernelBinding final
    : public NativeKernelResourceBinding {
 public:
  NativeTextureCollectionKernelBinding(
      std::shared_ptr<NativeTextureCollection> collection,
      std::vector<int> argument,
      Arch arch,
      Device &device,
      const CallableBase &kernel,
      LaunchContextBuilder &context);
  const std::vector<int> &argument() const override {
    return argument_;
  }
  const auto &owners() const {
    return collection_->owners();
  }
  void validate(Arch arch,
                Device &device,
                const CallableBase &kernel,
                const LaunchContextBuilder &context,
                const NativeRecordingState &state) const override;

 private:
  void validate_parameter(Arch arch,
                          Device &device,
                          const CallableBase &kernel) const;
  const std::shared_ptr<NativeTextureCollection> collection_;
  const std::vector<int> argument_;
  const CallableBase *kernel_;
  LaunchContextBuilder *const context_;
};
}  // namespace taichi::lang
