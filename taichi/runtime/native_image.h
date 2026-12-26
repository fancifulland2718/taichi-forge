#pragma once

#include <unordered_map>

#include "taichi/runtime/native_operation.h"
#include "taichi/runtime/native_kernel_resource.h"
#include "taichi/program/runtime_resource_registry.h"

namespace taichi::lang {
class CallableBase;
class LaunchContextBuilder;

// Provider-neutral managed sampled image. Backend handles are private to
// same-device prepared consumers; serialized plans contain only descriptions.
// A prepared execution retains this owner until all sampling and updates
// retire.
class NativeSampledImage : public NativeResource {
 public:
  NativeSampledImage(ImageParams parameters, bool initialized)
      : parameters_(parameters), initialized_(initialized) {
  }
  const ImageParams &parameters() const {
    return parameters_;
  }
  bool retains_input(const std::string &port) const override {
    // Both qualified factories finish the initial upload before returning.
    return port != "pixels";
  }
  void validate_sampling(const NativeRecordingState &state) const {
    if (!initialized_ && !state.initialized.count(this))
      throw std::invalid_argument(
          "Sampled image requires initial pixels or an unconditional upload");
  }
  virtual void validate_complete_sampling(
      const NativeRecordingState &state) const {
    validate_sampling(state);
  }
  virtual std::uint64_t cuda_sampled_object() const {
    throw std::invalid_argument("Sampled image has no CUDA texture object");
  }
  virtual std::uint64_t cuda_fetch_object() const {
    throw std::invalid_argument("Sampled image has no CUDA fetch view");
  }
  // Borrowing a sampled object does not grant write access to its array.
  virtual std::uint64_t cuda_surface_object() const {
    return 0;
  }
  virtual void upload_cuda(std::uint64_t, void *, uint32_t) {
    throw std::invalid_argument("Sampled image has no CUDA upload");
  }
  virtual DeviceAllocation gfx_sampled_allocation() const {
    throw std::invalid_argument("Sampled image has no GFX allocation");
  }
  // Only a BorrowedSampledImage backed by Program's existing Texture lease
  // may return an identity. Raw imported/native factory images return null.
  virtual RuntimeResourceHandle gfx_managed_owner() const { return {}; }
  // Packed texel bytes; CUDA array allocation/residency is driver-private.
  virtual std::size_t logical_bytes() const = 0;

 private:
  const ImageParams parameters_;
  const bool initialized_;
};

// Cold kernel binding, never a public raw image handle. The backend copies the
// sampled or surface object into its launch packet; the execution retains this
// owner until the packet's last submission retires.
class NativeImageKernelBinding final : public NativeKernelResourceBinding {
 public:
  NativeImageKernelBinding(std::shared_ptr<NativeSampledImage> image,
                           std::vector<int> argument,
                           Arch arch,
                           Device &device,
                           const CallableBase &kernel,
                           LaunchContextBuilder &context);
  NativeImageKernelBinding(const NativeImageKernelBinding &) = delete;
  NativeImageKernelBinding &operator=(const NativeImageKernelBinding &) =
      delete;
  const std::vector<int> &argument() const override {
    return argument_;
  }
  const std::shared_ptr<NativeSampledImage> &image() const { return image_; }
  bool sampled_only() const;

  void validate(Arch arch,
                Device &device,
                const CallableBase &kernel,
                const LaunchContextBuilder &context,
                const NativeRecordingState &state) const override;

 private:
  void validate_parameter(Arch arch,
                          Device &device,
                          const CallableBase &kernel) const;
  const std::shared_ptr<NativeSampledImage> image_;
  const std::vector<int> argument_;
  const CallableBase *kernel_;
  const LaunchContextBuilder *context_;
  std::uint64_t cuda_object_{0};
  DeviceAllocation gfx_image_{kDeviceNullAllocation};
};

// Collect the image owners of one ordered sequence. Different arguments of
// a dispatch and different branches of a fork have no ordering guarantee.
class CudaImageAccess {
 public:
  void record(const NativeKernelResourceBinding *binding);
  void merge_concurrent(const CudaImageAccess &other);

 private:
  std::unordered_map<const NativeSampledImage *, bool> writes_;
};

void validate_cuda_image_aliases(
    const std::vector<std::shared_ptr<NativeKernelResourceBinding>> &bindings);

}  // namespace taichi::lang
