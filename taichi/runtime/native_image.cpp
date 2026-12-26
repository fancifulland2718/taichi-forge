#include "taichi/runtime/native_image.h"
#include "taichi/runtime/image_transfer.h"

#include <algorithm>
#include <limits>
#include "taichi/common/operation_json.h"
#include "taichi/program/texture.h"
#include "taichi/program/launch_context_builder.h"
#include "taichi/runtime/native_array_contract.h"
#include "taichi/runtime/native_texture_collection.h"
#include "taichi/runtime/native_operation_registry.h"
#include "taichi/runtime/cpu/texture_layout.h"
#include "taichi/runtime/texture_storage.h"
#include "taichi/program/runtime_fault.h"
#ifdef TI_WITH_VULKAN
#include "taichi/runtime/gfx/runtime.h"
#include "taichi/rhi/vulkan/vulkan_device.h"
#endif
#ifdef TI_WITH_CUDA
#include "taichi/rhi/cuda/cuda_device.h"
#endif

namespace taichi::lang {
#ifdef TI_WITH_LLVM
namespace {
DeviceAllocation cpu_image_allocation(const NativeSampledImage &image);
}
#endif
void NativeImageKernelBinding::validate_parameter(
    Arch arch,
    Device &device,
    const CallableBase &kernel) const {
  if (!image_ || (arch != Arch::cuda && arch != Arch::vulkan && arch != host_arch()) ||
      image_->arch() != arch || &image_->device() != &device)
    throw std::invalid_argument(
        "Kernel sampled image requires a qualified same-device CPU/CUDA/Vulkan owner");
  const auto found = kernel.nested_parameters.find(argument_);
  if (found == kernel.nested_parameters.end() ||
      (found->second.ptype != ParameterType::kTexture &&
       found->second.ptype != ParameterType::kRWTexture) ||
      found->second.needs_grad)
    throw std::invalid_argument(
        "Managed image requires a Texture or RWTexture kernel parameter");
  const auto &parameter = found->second;
  const bool storage = parameter.ptype == ParameterType::kRWTexture;
  const auto &p = image_->parameters();
  const auto dimensions = p.dimension == ImageDimension::d1D   ? 1u
                          : p.dimension == ImageDimension::d2D ? 2u
                          : p.dimension == ImageDimension::d3D ? 3u
                                                               : 0u;
  if (!dimensions || found->second.total_dim != dimensions ||
      (p.mip_levels != 1 && p.dimension != ImageDimension::d2D))
    throw std::invalid_argument(
        "Managed image does not match the kernel dimension contract");
  if (storage) {
    if (arch_is_cpu(arch) && p.mip_levels != 1)
      throw std::invalid_argument("CPU RWTexture requires a single-level image");
    if (!bool(p.usage & ImageAllocUsage::Storage) || parameter.format != p.format)
      throw std::invalid_argument(
          "RWTexture requires a storage image with matching format");
    if (parameter.texture_lod < 0 ||
        uint32_t(parameter.texture_lod) >= p.mip_levels)
      throw std::invalid_argument(
          "RWTexture mip level is outside the allocated chain");
  } else if (!bool(p.usage & ImageAllocUsage::Sampled) ||
             !is_float_sampled_texture_format(p.format)) {
    throw std::invalid_argument("Texture requires a floating sampled image");
  }
  for (auto extent : {p.x, p.y, p.z})
    if (!extent || extent > std::numeric_limits<std::int32_t>::max())
      throw std::invalid_argument(
          "Kernel sampled-image shape must fit its positive i32 ABI");
}

NativeImageKernelBinding::NativeImageKernelBinding(
    std::shared_ptr<NativeSampledImage> image,
    std::vector<int> argument,
    Arch arch,
    Device &device,
    const CallableBase &kernel,
    LaunchContextBuilder &context)
    : image_(std::move(image)),
      argument_(std::move(argument)),
      kernel_(&kernel),
      context_(&context) {
  validate_parameter(arch, device, kernel);
  if (arch == Arch::cuda) {
    if (!sampled_only()) {
      cuda_object_ = image_->cuda_surface_object();
      if (!cuda_object_)
        throw std::invalid_argument(
            "CUDA RWTexture requires a managed surface object");
      const auto &p = image_->parameters();
      context.set_arg_rw_texture_impl(argument_,
                                      reinterpret_cast<intptr_t>(&cuda_object_),
                                      {int(p.x), int(p.y), int(p.z)});
      return;
    }
    cuda_object_ = image_->cuda_sampled_object();
    if (!cuda_object_)
      throw std::invalid_argument("Managed CUDA sampled object is null");
    context.set_arg_texture_impl(argument_,
                                 reinterpret_cast<intptr_t>(&cuda_object_));
    bind_cuda_texture_metadata(context, argument_, image_->cuda_fetch_object(),
                               image_->parameters().mip_levels);
  } else {
#ifdef TI_WITH_LLVM
    if (arch_is_cpu(arch))
      allocation_ = cpu_image_allocation(*image_);
    else
#endif
      allocation_ = image_->gfx_sampled_allocation();
    if (allocation_.device != &device)
      throw std::invalid_argument(
          "Managed sampled image is foreign or null");
    const auto &parameter = kernel.nested_parameters.at(argument_);
    if (parameter.ptype == ParameterType::kRWTexture) {
      const auto p = image_mip_parameters(image_->parameters(),
                                          uint32_t(parameter.texture_lod));
      context.set_arg_rw_texture_impl(argument_,
                                      reinterpret_cast<intptr_t>(&allocation_),
                                      {int(p.x), int(p.y), int(p.z)});
      return;
    }
    context.set_arg_texture_impl(argument_,
                                 reinterpret_cast<intptr_t>(&allocation_));
  }
  const auto &p = image_->parameters();
  const std::uint32_t shape[] = {p.x, p.y, p.z};
  auto shape_index = argument_;
  shape_index.push_back(TypeFactory::SHAPE_POS_IN_NDARRAY);
  shape_index.push_back(0);
  for (int i = 0; i < 3; ++i) {
    shape_index.back() = i;
    context.set_struct_arg(shape_index, static_cast<std::int32_t>(shape[i]));
  }
}

bool NativeImageKernelBinding::sampled_only() const {
  return kernel_->nested_parameters.at(argument_).ptype == ParameterType::kTexture;
}

void NativeImageKernelBinding::validate(
    Arch arch,
    Device &device,
    const CallableBase &kernel,
    const LaunchContextBuilder &context,
    const NativeRecordingState &state) const {
  validate_parameter(arch, device, kernel);
  const auto pointer = context.array_ptrs.find(argument_);
  const auto kind = context.device_allocation_type.find(argument_);
  const void *descriptor = arch == Arch::cuda
                               ? static_cast<const void *>(&cuda_object_)
                               : static_cast<const void *>(&allocation_);
  if (kernel_ != &kernel || context_ != &context ||
      pointer == context.array_ptrs.end() || pointer->second != descriptor ||
      kind == context.device_allocation_type.end() ||
      kind->second != (kernel.nested_parameters.at(argument_).ptype ==
                               ParameterType::kRWTexture
                           ? LaunchContextBuilder::DevAllocType::kRWTexture
                           : LaunchContextBuilder::DevAllocType::kTexture))
    throw std::invalid_argument(
        "Kernel sampled-image binding changed after qualification");
  image_->validate_sampling(state);
}

void ImageAccessSet::record(const NativeKernelResourceBinding *binding) {
  if (const auto *image =
          dynamic_cast<const NativeImageKernelBinding *>(binding)) {
    writes_[image->image().get()] |= !image->sampled_only();
  } else if (const auto *table =
                 dynamic_cast<const NativeTextureCollectionKernelBinding *>(
                     binding)) {
    for (const auto &member : table->owners())
      writes_.try_emplace(member.get(), false);
  }
}

void ImageAccessSet::merge_concurrent(const ImageAccessSet &other) {
  for (const auto &[owner, write] : other.writes_) {
    auto [it, inserted] = writes_.try_emplace(owner, write);
    if (!inserted && (write || it->second) && owner->parameters().mip_levels == 1)
      throw std::invalid_argument(
          "RWTexture cannot alias another argument or parallel branch "
          "without an ordered kernel boundary");
  }
}

void validate_image_aliases(
    const std::vector<std::shared_ptr<NativeKernelResourceBinding>> &bindings) {
  if (bindings.size() < 2 ||
      std::none_of(bindings.begin(), bindings.end(), [](const auto &binding) {
        const auto *image =
            dynamic_cast<const NativeImageKernelBinding *>(binding.get());
        return image && !image->sampled_only();
      }))
    return;
  ImageAccessSet dispatch;
  for (const auto &binding : bindings) {
    ImageAccessSet argument;
    argument.record(binding.get());
    dispatch.merge_concurrent(argument);
  }
}

namespace {
struct SampledImageDescription {
  static constexpr const char *kind = "sampled_image";
  static constexpr uint32_t version = 1;
  ImageParams parameters;
  std::optional<NativeArrayBinding> pixels;
  bool application_initialization{false};
  bool anisotropy_rounded{false};
  bool lod_underflow{false};
};
// Both descriptions use the same image owner, upload operations and retirement.
// Storage-only images are distinct from sampled images with storage usage.
struct StorageImageDescription : SampledImageDescription {
  static constexpr const char *kind = "storage_image";
};
// Normal Host Texture allocation has undefined initial contents, as in JIT.
// Its caller initializes the image through kernels/Graphs. This is distinct
// from the strict native sampled/storage factories whose plans prove upload.
struct TextureImageDescription : SampledImageDescription {
  static constexpr const char *kind = "texture_image";
};
struct ImageUploadOperation {
  static constexpr const char *kind = "image_upload";
  static constexpr uint32_t version = 1;
  std::shared_ptr<NativeSampledImage> image;
  NativeArrayBinding pixels;
};
struct ImageMipUploadOperation {
  static constexpr const char *kind = "image_mip_upload";
  static constexpr uint32_t version = 1;
  std::shared_ptr<NativeSampledImage> image;
  std::vector<NativeArrayBinding> pixels;
};

BufferFormat image_format(const std::string &name) {
#define PER_BUFFER_FORMAT(format) \
  if (name == #format)            \
    return BufferFormat::format;
#include "taichi/inc/rhi_constants.inc.h"
#undef PER_BUFFER_FORMAT
  throw std::invalid_argument("Unknown sampled image format: " + name);
}

ImageParams parameters(const liong::json::JsonValue &p,
                       bool storage_only = false) {
  using namespace operation_json;
  if (storage_only)
    fields(p, {"shape", "format", "mip_levels", "attachment"});
  else
    fields(p, {"shape", "format", "filter", "address_modes", "storage",
               "sampler", "mip_levels", "attachment"});
  const auto &shape = p["shape"];
  if (!shape.is_arr() || shape.arr.inner.empty() || shape.arr.inner.size() > 3)
    throw std::invalid_argument(
        "Sampled image requires one to three dimensions");
  ImageParams result{};
  result.dimension = shape.arr.inner.size() == 1   ? ImageDimension::d1D
                     : shape.arr.inner.size() == 2 ? ImageDimension::d2D
                                                   : ImageDimension::d3D;
  uint32_t *extents[] = {&result.x, &result.y, &result.z};
  for (size_t i = 0; i < shape.arr.inner.size(); ++i) {
    const auto extent = integer(shape.arr.inner[i]);
    if (!extent || extent > std::numeric_limits<uint32_t>::max())
      throw std::invalid_argument(
          "Image extent must fit the positive uint32 RHI ABI");
    *extents[i] = uint32_t(extent);
  }
  result.usage =
      storage_only ? ImageAllocUsage::Storage : ImageAllocUsage::Sampled;
  if (optional_bool(p, "storage"))
    result.usage = result.usage | ImageAllocUsage::Storage;
  if (optional_bool(p, "attachment"))
    result.usage = result.usage | ImageAllocUsage::Attachment;
  result.format = image_format(name(p["format"]));
  if (!storage_only && !is_float_sampled_texture_format(result.format))
    throw std::invalid_argument(
        "Image format does not support floating sampling");
  if (storage_only && (result.format == BufferFormat::unknown ||
                       result.format == BufferFormat::depth16 ||
                       result.format == BufferFormat::depth24stencil8 ||
                       result.format == BufferFormat::depth32f))
    throw std::invalid_argument("Storage image requires a color format");
  if (bool(result.usage & ImageAllocUsage::Storage))
    buffer_format2storage_image_sampled_type(result.format);
  const auto mip_levels = optional_integer(p, "mip_levels").value_or(1);
  if (!mip_levels || mip_levels > UINT32_MAX)
    throw std::invalid_argument("Image mip count must fit positive uint32");
  result.mip_levels = uint32_t(mip_levels);
  if (mip_levels != 1 && result.dimension != ImageDimension::d2D)
    throw std::invalid_argument("Managed mip chains require 2D Vulkan or CUDA images");
  image_mip_parameters(result, 0);  // Check the full chain before allocation.
  if (storage_only)
    return result;
  const auto filter = [](const liong::json::JsonValue &value) {
    const auto label = name(value);
    if (label == "nearest")
      return ImageFilter::nearest;
    if (label == "linear")
      return ImageFilter::linear;
    throw std::invalid_argument("Image filter must be nearest or linear");
  };
  const auto address = [](const liong::json::JsonValue &value) {
    const auto label = name(value);
    if (label == "repeat")
      return ImageAddressMode::repeat;
    if (label == "mirrored_repeat")
      return ImageAddressMode::mirrored_repeat;
    if (label == "clamp_to_edge")
      return ImageAddressMode::clamp_to_edge;
    throw std::invalid_argument("Unsupported image address mode");
  };
  if (p.obj.inner.count("sampler")) {
    if (p.obj.inner.count("filter") || p.obj.inner.count("address_modes"))
      throw std::invalid_argument(
          "Image sampler cannot be mixed with legacy filter/address_modes");
    const auto &s = p["sampler"];
    fields(s, {"min_filter", "mag_filter", "mip_filter", "address_mode_u",
               "address_mode_v", "address_mode_w", "lod_bias", "min_lod",
               "max_lod", "max_anisotropy", "compare_op", "reduction_mode"});
    auto &target = result.sampler_config;
    for (auto entry : {std::make_pair("min_filter", &target.min_filter),
                       std::make_pair("mag_filter", &target.mag_filter),
                       std::make_pair("mip_filter", &target.mip_filter)})
      if (s.obj.inner.count(entry.first))
        *entry.second = filter(s[entry.first]);
    for (auto entry :
         {std::make_pair("address_mode_u", &target.address_mode_u),
          std::make_pair("address_mode_v", &target.address_mode_v),
          std::make_pair("address_mode_w", &target.address_mode_w)})
      if (s.obj.inner.count(entry.first))
        *entry.second = address(s[entry.first]);
    target.lod_bias = optional_f32(s, "lod_bias", target.lod_bias);
    target.min_lod = optional_f32(s, "min_lod", target.min_lod);
    if (s.obj.inner.count("max_lod") && !s["max_lod"].is_null()) {
      target.max_lod = optional_f32(s, "max_lod", target.max_lod);
      if (target.max_lod < 0)
        throw std::invalid_argument(
            "Sampler max_lod must be nonnegative or null");
    }
    target.max_anisotropy =
        optional_f32(s, "max_anisotropy", target.max_anisotropy);
    if (s.obj.inner.count("reduction_mode")) {
      const auto mode = name(s["reduction_mode"]);
      if (mode == "min") {
        target.reduction_mode = 1;
      } else if (mode == "max") {
        target.reduction_mode = 2;
      } else if (mode != "weighted_average") {
        throw std::invalid_argument("Unsupported sampler reduction_mode");
      }
    }
    if (s.obj.inner.count("compare_op") && !s["compare_op"].is_null()) {
      const auto op = name(s["compare_op"]);
      const std::vector<std::string> ops{
          "never",   "less",      "equal",         "less_equal",
          "greater", "not_equal", "greater_equal", "always"};
      const auto found = std::find(ops.begin(), ops.end(), op);
      if (found == ops.end())
        throw std::invalid_argument("Unsupported sampler compare_op");
      target.compare_op = int(found - ops.begin());
    }
  }
  if (p.obj.inner.count("filter")) {
    result.sampler_config.min_filter = result.sampler_config.mag_filter =
        filter(p["filter"]);
  }
  if (p.obj.inner.count("address_modes")) {
    const auto &modes = p["address_modes"];
    if (!modes.is_arr() || modes.arr.inner.size() != shape.arr.inner.size())
      throw std::invalid_argument(
          "Image address modes must match dimensionality");
    ImageAddressMode *targets[] = {&result.sampler_config.address_mode_u,
                                   &result.sampler_config.address_mode_v,
                                   &result.sampler_config.address_mode_w};
    for (size_t i = 0; i < modes.arr.inner.size(); ++i) {
      *targets[i] = address(modes.arr.inner[i]);
    }
  }
  return result;
}

void validate_pixels(Device &device,
                     const ImageParams &p,
                     const NativeArrayBinding &pixels) {
  const auto [dtype, channels] = buffer_format2type_channels(p.format);
  if (pixels.pointer.device != &device || pixels.scalar_type != dtype)
    throw std::invalid_argument(
        "Image pixels require same-device matching channel type");
  std::vector<uint64_t> shape{p.x};
  if (p.dimension != ImageDimension::d1D)
    shape.push_back(p.y);
  if (p.dimension == ImageDimension::d3D)
    shape.push_back(p.z);
  const size_t scalar_bytes = data_type_size(dtype);
  size_t bytes = scalar_bytes * channels;
  for (auto extent : shape) {
    if (extent > std::numeric_limits<size_t>::max() / bytes)
      throw std::overflow_error("Image pixel storage size overflows");
    bytes *= size_t(extent);
  }
  NativeArrayLayoutRequirement required{
      shape, {}, scalar_bytes, scalar_bytes, true};
  if (!pixels.element_shape.empty()) {
    required.element_shape = {uint64_t(channels)};
    required.record_bytes *= channels;
  } else if (channels > 1) {
    required.minimum_shape.push_back(channels);
  }
  validate_native_array_layout(pixels, required);
#ifdef TI_WITH_VULKAN
  if (dynamic_cast<vulkan::VulkanDevice *>(&device))
    validate_buffer_image_alignment(
        pixels.pointer.offset, scalar_bytes * channels,
        p.format == BufferFormat::depth16 || p.format == BufferFormat::depth32f);
#endif
  if (pixels.bytes != bytes)
    throw std::invalid_argument("Image pixels require exact packed storage");
}

#ifdef TI_WITH_LLVM
class CpuSampledImage final : public NativeSampledImage {
 public:
  CpuSampledImage(Device &device, const SampledImageDescription &d)
      : NativeSampledImage(d.parameters, bool(d.pixels)),
        bytes_(image_logical_bytes(d.parameters)),
        allocation_(cpu::allocate_texture(device, d.parameters)) {
  }
  ~CpuSampledImage() override {
    allocation_.device->dealloc_memory(allocation_);
  }
  Arch arch() const override {
    return host_arch();
  }
  Device &device() const override {
    return *allocation_.device;
  }
  size_t workspace_bytes() const override {
    return 0;
  }
  size_t logical_bytes() const override {
    return bytes_;
  }
  size_t device_payload_bytes() const override {
    return bytes_ + sizeof(cpu::TextureLayout) +
           (parameters().mip_levels > 1 ? sizeof(cpu::MipState) : 0);
  }
  std::optional<NativePreparationDependencies> preparation_dependencies()
      const override {
    return NativePreparationDependencies{};
  }
  DeviceAllocation allocation() const {
    return allocation_;
  }

 private:
  const size_t bytes_;
  const DeviceAllocation allocation_;
};

DeviceAllocation cpu_image_allocation(const NativeSampledImage &image) {
  const auto *owner = dynamic_cast<const CpuSampledImage *>(&image);
  if (!owner)
    throw std::invalid_argument("CPU image requires a managed CPU allocation");
  return owner->allocation();
}

// Refreshing a coarse level consumes an already initialized image. It
// cannot establish initialization, even if it happens to be the last level.
struct CpuMipRefresh {
  static constexpr const char *kind = "cpu_mip_refresh";
  static constexpr uint32_t version = 1;
  std::shared_ptr<NativeSampledImage> image;
  NativeArrayBinding pixels;
  uint32_t level;
};

class CpuImageUpload final : public NativeOperation {
 public:
  explicit CpuImageUpload(const ImageUploadOperation &op)
      : CpuImageUpload(ImageMipUploadOperation{op.image, {op.pixels}}) {
  }
  explicit CpuImageUpload(const ImageMipUploadOperation &op)
      : image_(op.image) {
    const auto allocation = cpu_image_allocation(*image_);
    for (const auto &p : op.pixels)
      uploads_.emplace_back(allocation, p.pointer, p.bytes, uploads_.size());
  }
  explicit CpuImageUpload(const CpuMipRefresh &op)
      : image_(op.image), refresh_(true) {
    uploads_.emplace_back(cpu_image_allocation(*image_), op.pixels.pointer,
                          op.pixels.bytes, op.level);
  }
  Arch arch() const override {
    return host_arch();
  }
  Device &device() const override {
    return image_->device();
  }
  size_t workspace_bytes() const override {
    return 0;
  }
  std::optional<NativePreparationDependencies> preparation_dependencies()
      const override {
    return NativePreparationDependencies{{}, {image_.get()}};
  }
  void validate_recording(NativeRecordingState &state) const override {
    if (refresh_)
      image_->validate_sampling(state);
    else
      state.initialized.insert(image_.get());
  }
  void run_cpu() override {
    for (const auto &upload : uploads_)
      upload.run();
  }

 private:
  std::shared_ptr<NativeSampledImage> image_;
  std::vector<cpu::TextureUpload> uploads_;
  bool refresh_{false};
};
#endif

#ifdef TI_WITH_CUDA
struct ImageUpdateRegion {
  uint32_t level, x, y, width, height;
};

class CudaSampledImage final : public NativeSampledImage {
 public:
  CudaSampledImage(NativePreparationContext &context,
                   const SampledImageDescription &d)
      : NativeSampledImage(d.parameters, bool(d.pixels)),
        device_(context.device),
        fault_(context.fault_domain) {
  }
  void allocate(const SampledImageDescription &d) {
    storage_ = std::make_unique<CudaTextureStorage>(d.parameters);
  }
  void initialize_pixels(const SampledImageDescription &d) {
    if (d.pixels) {
      ordinary_upload_ = true;
      CUDADriver::get_instance().context_synchronize();
      storage_->upload_device(resolve_native_storage_range(Arch::cuda,
                                                           d.pixels->pointer,
                                                           d.pixels->bytes)
                                  .memory_offset);
    }
  }
  ~CudaSampledImage() override {
    if (!storage_)
      return;
    if (!fault_->backend_calls_safe() ||
        fault_->state() == RuntimeLifecycleState::kFinalized) {
      storage_.release();
      return;
    }
    try {
      auto lock = CUDAContext::get_instance().get_submission_lock_guard();
      storage_.reset();
    } catch (...) {
      storage_.release();
    }
  }
  Arch arch() const override {
    return Arch::cuda;
  }
  Device &device() const override {
    return device_;
  }
  size_t workspace_bytes() const override {
    return 0;
  }
  size_t logical_bytes() const override {
    return storage_->logical_bytes();
  }
  size_t device_payload_bytes() const override {
    return logical_bytes();
  }
  uint64_t cuda_sampled_object() const override {
    return storage_->sampled_object();
  }
  std::optional<NativePreparationDependencies> preparation_dependencies()
      const override {
    // Synchronous device-to-device memcpy need not be host-complete. Only the
    // selected construction transport certifies completion without a prefix.
    if (ordinary_upload_)
      return std::nullopt;
    return NativePreparationDependencies{};
  }
  uint64_t cuda_fetch_object() const override {
    return storage_->fetch_object();
  }
  uint64_t cuda_surface_object() const override {
    return storage_->surface_object();
  }
  void upload_cuda(uint64_t source, void *stream, uint32_t level) override {
    storage_->upload_device_async(source, stream, level);
  }
  void update_region(uint64_t source, void *stream, const ImageUpdateRegion &r) {
    storage_->upload_region_async(source, stream, r.level, r.x, r.y, r.width,
                                  r.height);
  }

 private:
  Device &device_;
  std::shared_ptr<RuntimeFaultDomain> fault_;
  std::unique_ptr<CudaTextureStorage> storage_;
  bool ordinary_upload_{false};
};

class CudaImageUpload final : public NativeOperation {
 public:
  explicit CudaImageUpload(const ImageUploadOperation &op)
      : CudaImageUpload(ImageMipUploadOperation{op.image, {op.pixels}}) {
  }
  explicit CudaImageUpload(const ImageMipUploadOperation &op)
      : image_(op.image) {
    for (const auto &pixels : op.pixels) {
      sources_.push_back(resolve_native_storage_range(
          Arch::cuda, pixels.pointer, pixels.bytes).memory_offset);
    }
  }
  Arch arch() const override {
    return Arch::cuda;
  }
  Device &device() const override {
    return image_->device();
  }
  size_t workspace_bytes() const override {
    return 0;
  }
  std::vector<std::uint64_t> cuda_binding_frame_invariants() const override {
    // CUDA array/multidimensional copies cannot change operands in an
    // instantiated graph. In-place source contents remain fully dynamic.
    std::vector<uint64_t> keys{image_->cuda_sampled_object()};
    keys.insert(keys.end(), sources_.begin(), sources_.end());
    return keys;
  }
  std::optional<NativePreparationDependencies> preparation_dependencies()
      const override {
    return NativePreparationDependencies{{}, {image_.get()}};
  }
  void validate_recording(NativeRecordingState &state) const override {
    state.initialized.insert(image_.get());
  }
  void record_cuda(void *stream) override {
    for (uint32_t level = 0; level < sources_.size(); ++level)
      image_->upload_cuda(sources_[level], stream, level);
  }

 private:
  std::shared_ptr<NativeSampledImage> image_;
  std::vector<uint64_t> sources_;
};

struct ImageUpdateRegionOperation {
  static constexpr const char *kind = "image_update_region";
  static constexpr uint32_t version = 1;
  std::shared_ptr<CudaSampledImage> image;
  NativeArrayBinding pixels;
  ImageUpdateRegion region;
};

auto decode_image_update_region(const liong::json::JsonValue &p) {
  using namespace operation_json;
  fields(p, {"mip_level", "offset", "extent"});
  if (p.obj.inner.size() != 3 || !p["offset"].is_arr() ||
      p["offset"].arr.inner.size() != 2 || !p["extent"].is_arr() ||
      p["extent"].arr.inner.size() != 2)
    throw std::invalid_argument(
        "Image update requires mip_level, offset [x,y] and extent [width,height]");
  const auto u32 = [](const liong::json::JsonValue &value) {
    const auto n = operation_json::integer(value);
    if (n > UINT32_MAX)
      throw std::invalid_argument("Image update coordinates must fit uint32");
    return uint32_t(n);
  };
  const auto &offset = p["offset"].arr.inner;
  const auto &extent = p["extent"].arr.inner;
  const ImageUpdateRegion region{u32(p["mip_level"]), u32(offset[0]),
                                 u32(offset[1]), u32(extent[0]), u32(extent[1])};
  if (!region.width || !region.height)
    throw std::invalid_argument("Image update extent must be positive");
  return [region](const NativeOperationBindings &b) {
    return ImageUpdateRegionOperation{
        b.at("image").resource<CudaSampledImage>(), b.at("pixels").array(),
        region};
  };
}

void validate_image_update_region(Device &device,
                                  const ImageUpdateRegionOperation &op) {
  if (!op.image || &op.image->device() != &device ||
      op.image->parameters().dimension != ImageDimension::d2D)
    throw std::invalid_argument("Image update requires a local 2D CUDA image");
  const auto &r = op.region;
  auto mip = image_mip_parameters(op.image->parameters(), r.level);
  if (uint64_t(r.x) + r.width > mip.x || uint64_t(r.y) + r.height > mip.y)
    throw std::invalid_argument("Image update region exceeds its mip extent");
  if (op.pixels.shape.size() != 2)
    throw std::invalid_argument("Image update pixels require a 2D ndarray");
  mip.x = r.width;
  mip.y = r.height;
  validate_pixels(device, mip, op.pixels);
}

class CudaImageUpdateRegion final : public NativeOperation {
 public:
  explicit CudaImageUpdateRegion(const ImageUpdateRegionOperation &op)
      : image_(op.image),
        region_(op.region),
        source_(resolve_native_storage_range(Arch::cuda, op.pixels.pointer,
                                             op.pixels.bytes).memory_offset) {
  }
  Arch arch() const override {
    return Arch::cuda;
  }
  Device &device() const override {
    return image_->device();
  }
  size_t workspace_bytes() const override {
    return 0;
  }
  std::vector<uint64_t> cuda_binding_frame_invariants() const override {
    // The immutable image owner fixes the CUDA array backing each level.
    return {reinterpret_cast<std::uintptr_t>(image_.get()),
            image_->cuda_sampled_object(), image_->cuda_fetch_object(),
            source_, region_.level, region_.x, region_.y, region_.width,
            region_.height};
  }
  std::optional<NativePreparationDependencies> preparation_dependencies()
      const override {
    return NativePreparationDependencies{{}, {image_.get()}};
  }
  void validate_recording(NativeRecordingState &state) const override {
    // Untouched pixels and other levels depend on the preceding contents.
    image_->validate_sampling(state);
  }
  void record_cuda(void *stream) override {
    image_->update_region(source_, stream, region_);
  }

 private:
  const std::shared_ptr<CudaSampledImage> image_;
  const ImageUpdateRegion region_;
  const uint64_t source_;
};

NativeOperationAvailability available() {
  auto &d = CUDADriver::get_instance();
  return {d.get_provider() == CUDADriverProvider::nvidia_cuda &&
              d.array_3d_create.available() && d.array_destroy.available() &&
              d.tex_object_create.available() &&
              d.tex_object_destroy.available() && d.memcpy_3d.available() &&
              d.memcpy_3d_async.available(),
          0};
}
#endif

#ifdef TI_WITH_VULKAN
// Vulkan keeps native X-contiguous image order. Pixel arrays describe packed
// storage, as with managed JIT uploads; no transpose kernel or host copy is
// added.
BufferImageCopyParams packed_image_copy(const ImageParams &p) {
  BufferImageCopyParams copy{};
  copy.buffer_row_length = p.x;
  copy.buffer_image_height = p.y;
  copy.image_extent = {p.x, p.y, p.z};
  if (p.format == BufferFormat::depth16 || p.format == BufferFormat::depth32f)
    copy.image_aspect_flag = VK_IMAGE_ASPECT_DEPTH_BIT;
  return copy;
}

class VulkanSampledImage final : public NativeSampledImage {
 public:
  VulkanSampledImage(NativePreparationContext &context,
                     const SampledImageDescription &d)
      : NativeSampledImage(d.parameters, bool(d.pixels) || d.application_initialization),
        device_(context.device),
        runtime_(*context.gfx_runtime),
        fault_(context.fault_domain) {
    bytes_ = image_logical_bytes(d.parameters);
  }
  void allocate(const SampledImageDescription &d) {
    auto params = d.parameters;
    if (bool(params.usage & ImageAllocUsage::Storage)) {
      auto &device = static_cast<vulkan::VulkanDevice &>(device_);
      const auto [result, format] =
          vulkan::buffer_format_ti_to_vk(params.format);
      if (result != RhiResult::success)
        throw std::invalid_argument("Unsupported Vulkan storage image format");
      VkFormatProperties properties{};
      device.vk_device()
          .instance_functions()
          .vkGetPhysicalDeviceFormatProperties(device.vk_physical_device(),
                                               format, &properties);
      if (!(properties.optimalTilingFeatures &
            VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT))
        throw std::invalid_argument(
            "Vulkan device does not support this storage image format");
    }
    image_ = runtime_.create_image(params);
  }
  void initialize_pixels(const SampledImageDescription &d) {
    if (d.pixels) {
      const auto &params = d.parameters;
      const auto image = image_;
      const auto source = d.pixels->pointer;
      const auto copy = packed_image_copy(params);
      initialization_pending_ = true;
      auto upload = [image, source, copy](Device *, CommandList *commands) {
        commands->buffer_barrier(source);
        commands->buffer_to_image(image, source, ImageLayout::transfer_dst,
                                  copy);
      };
      const std::vector<ComputeOpImageRef> refs{
          {image, ImageLayout::transfer_dst,
           bool(params.usage & ImageAllocUsage::Sampled)
               ? ImageLayout::shader_read
               : ImageLayout::shader_read_write}};
      if (copy.image_aspect_flag == VK_IMAGE_ASPECT_DEPTH_BIT) {
        runtime_.enqueue_graphics_op_lambda(upload, refs);
      } else {
        runtime_.enqueue_compute_op_lambda(upload, refs);
      }
      runtime_.synchronize();
      initialization_pending_ = false;
    }
  }
  ~VulkanSampledImage() override {
    if (image_.device == nullptr || !fault_->backend_calls_safe() ||
        fault_->state() == RuntimeLifecycleState::kFinalized)
      return;
    // Fixed execution has retired its command buffers before this owner.
    // Failed cold preparation is covered by the enclosing runtime fault domain.
    try {
      if (initialization_pending_)
        runtime_.synchronize();
      runtime_.untrack_image(image_);
      static_cast<GraphicsDevice &>(device_).destroy_image(image_);
    } catch (...) {
    }
  }
  Arch arch() const override {
    return Arch::vulkan;
  }
  Device &device() const override {
    return device_;
  }
  size_t workspace_bytes() const override {
    return 0;
  }
  size_t logical_bytes() const override {
    return bytes_;
  }
  size_t device_payload_bytes() const override {
    return logical_bytes();
  }
  DeviceAllocation gfx_sampled_allocation() const override {
    return image_;
  }
  std::optional<NativePreparationDependencies> preparation_dependencies()
      const override {
    if (initialization_pending_)
      return std::nullopt;
    return NativePreparationDependencies{};
  }

 private:
  Device &device_;
  gfx::GfxRuntime &runtime_;
  std::shared_ptr<RuntimeFaultDomain> fault_;
  DeviceAllocation image_{kDeviceNullAllocation};
  size_t bytes_{0};
  bool initialization_pending_{false};
};

class VulkanImageUpload final : public NativeOperation {
 public:
  std::optional<NativePreparationDependencies> preparation_dependencies()
      const override {
    return NativePreparationDependencies{{}, {image_.get()}};
  }
  explicit VulkanImageUpload(const ImageUploadOperation &op)
      : image_(op.image),
        transfers_{
            {op.pixels.pointer, packed_image_copy(op.image->parameters())}} {
  }
  explicit VulkanImageUpload(const ImageMipUploadOperation &op)
      : image_(op.image) {
    transfers_.reserve(op.pixels.size());
    for (uint32_t level = 0; level < op.pixels.size(); ++level) {
      auto copy =
          packed_image_copy(image_mip_parameters(image_->parameters(), level));
      copy.image_mip_level = level;
      transfers_.push_back({op.pixels[level].pointer, copy});
    }
  }
  Arch arch() const override {
    return Arch::vulkan;
  }
  Device &device() const override {
    return image_->device();
  }
  size_t workspace_bytes() const override {
    return 0;
  }
  void validate_recording(NativeRecordingState &state) const override {
    state.initialized.insert(image_.get());
  }
  NativeVulkanRecordingRequirements vulkan_recording_requirements()
      const override {
    // Depth transfers are not universally supported by compute-only queues.
    // Use the existing graphics-capable recording for portable correctness.
    std::vector<DeviceAllocation> buffers;
    buffers.reserve(transfers_.size());
    for (const auto &transfer : transfers_)
      buffers.push_back({transfer.source.device, transfer.source.alloc_id});
    return {
        {{image_->gfx_sampled_allocation(), ImageLayout::transfer_dst}},
        transfers_.front().copy.image_aspect_flag == VK_IMAGE_ASPECT_DEPTH_BIT,
        std::move(buffers),
        {{{image_, false}}}};
  }
  void record_vulkan(Device *, CommandList *commands) override {
    for (const auto &transfer : transfers_) {
      commands->buffer_barrier(transfer.source);
      commands->buffer_to_image(image_->gfx_sampled_allocation(),
                                transfer.source, ImageLayout::transfer_dst,
                                transfer.copy);
    }
  }

 private:
  std::shared_ptr<NativeSampledImage> image_;
  struct Transfer {
    DevicePtr source;
    BufferImageCopyParams copy;
  };
  std::vector<Transfer> transfers_;
};
#endif
}  // namespace

void register_image_operations(NativeOperationRegistry &registry) {
  const auto validate_image = [](Device &device,
                                 const SampledImageDescription &d) {
    if (d.pixels) {
      if (d.parameters.mip_levels != 1)
        throw std::invalid_argument(
            "Mip-chain initialization requires image/upload_mips");
      validate_pixels(device, d.parameters, *d.pixels);
    }
  };
  registry.define<SampledImageDescription>(validate_image,
                                           NativeObjectKind::resource);
  registry.define<StorageImageDescription>(validate_image,
                                           NativeObjectKind::resource);
  registry.define<TextureImageDescription>(validate_image,
                                           NativeObjectKind::resource);
  registry.register_schema<TextureImageDescription>(
      "image", "texture", {},
      [](const liong::json::JsonValue &p) {
        const auto config = parameters(p);
        return [config](const NativeOperationBindings &) {
          TextureImageDescription d;
          d.parameters = config;
          d.application_initialization = true;
          return d;
        };
      }, {});
  registry.register_schema<SampledImageDescription>(
      "image", "sampled", {},
      [](const liong::json::JsonValue &p) {
        const auto config = parameters(p);
        // CUDA accepts an integral ratio. Preserve a fractional request
        // which would otherwise round to an integer in ImageSamplerConfig.
        bool rounded = false;
        if (p.obj.inner.count("sampler") &&
            p["sampler"].obj.inner.count("max_anisotropy")) {
          const auto &ratio = p["sampler"]["max_anisotropy"];
          rounded = ratio.ty == liong::json::L_JSON_FLOAT &&
                    ratio.num_float != config.sampler_config.max_anisotropy;
        }
        bool underflow = false;
        if (p.obj.inner.count("sampler")) {
          const auto &s = p["sampler"];
          for (const auto *key : {"lod_bias", "min_lod"}) {
            if (s.obj.inner.count(key) && s[key].ty == liong::json::L_JSON_FLOAT &&
                s[key].num_float != 0 && float(s[key].num_float) == 0)
              underflow = true;
          }
        }
        return [config, rounded, underflow](const NativeOperationBindings &b) {
          SampledImageDescription d{config};
          d.anisotropy_rounded = rounded;
          d.lod_underflow = underflow;
          if (b.count("pixels"))
            d.pixels = b.at("pixels").array();
          return d;
        };
      },
      {}, {"pixels"});
  registry.register_schema<StorageImageDescription>(
      "image", "storage", {},
      [](const liong::json::JsonValue &p) {
        const auto config = parameters(p, true);
        return [config](const NativeOperationBindings &b) {
          StorageImageDescription d;
          d.parameters = config;
          if (b.count("pixels"))
            d.pixels = b.at("pixels").array();
          return d;
        };
      },
      {}, {"pixels"});
  registry.define<ImageUploadOperation>([](Device &device,
                                           const ImageUploadOperation &op) {
    if (!op.image || &op.image->device() != &device)
      throw std::invalid_argument("Image upload requires a local image owner");
    if (op.image->parameters().mip_levels != 1)
      throw std::invalid_argument(
          "Mip-chain uploads require image/upload_mips");
    validate_pixels(device, op.image->parameters(), op.pixels);
  });
  registry.register_schema<ImageUploadOperation>(
      "image", "upload", {"image", "pixels"},
      [](const liong::json::JsonValue &p) {
        operation_json::fields(p, {});
        return [](const NativeOperationBindings &b) {
          return ImageUploadOperation{
              b.at("image").resource<NativeSampledImage>(),
              b.at("pixels").array()};
        };
      });
  registry.define<ImageMipUploadOperation>(
      [](Device &device, const ImageMipUploadOperation &op) {
        if (!op.image || &op.image->device() != &device)
          throw std::invalid_argument(
              "Mip upload requires a local image owner");
        const auto &params = op.image->parameters();
        if (op.pixels.size() != params.mip_levels)
          throw std::invalid_argument(
              "Mip upload must cover every allocated level");
        for (uint32_t level = 0; level < params.mip_levels; ++level)
          validate_pixels(device, image_mip_parameters(params, level),
                          op.pixels[level]);
      });
  registry.register_schema<ImageMipUploadOperation>(
      "image", "upload_mips", {"image"},
      [](const liong::json::JsonValue &p) {
        operation_json::fields(p, {"mip_levels"});
        const auto count = operation_json::integer(p["mip_levels"]);
        return [count](const NativeOperationBindings &b) {
          ImageMipUploadOperation op{
              b.at("image").resource<NativeSampledImage>()};
          if (count != op.image->parameters().mip_levels)
            throw std::invalid_argument(
                "Mip upload must cover every allocated level");
          for (uint32_t level = 0; level < count; ++level)
            op.pixels.push_back(
                b.at("pixels_" + std::to_string(level)).array());
          return op;
        };
      },
      {}, {}, {{"mip_levels", {"pixels"}}});
#ifdef TI_WITH_LLVM
  registry.register_context_factory<SampledImageDescription>(
      host_arch(), NativeOperationMode::cpu,
      [](NativePreparationContext &c, const SampledImageDescription &d) {
        if (d.anisotropy_rounded || d.lod_underflow)
          throw std::invalid_argument("CPU textures require basic sampler state");
        auto owner = std::make_shared<CpuSampledImage>(c.device, d);
        if (d.pixels)
          cpu::TextureUpload(owner->allocation(), d.pixels->pointer, d.pixels->bytes).run();
        return owner;
      });
  registry.register_factory<ImageUploadOperation>(
      host_arch(), NativeOperationMode::cpu,
      [](Arch, Device &, const ImageUploadOperation &op) {
        return std::make_shared<CpuImageUpload>(op);
      });
  registry.register_factory<ImageMipUploadOperation>(
      host_arch(), NativeOperationMode::cpu,
      [](Arch, Device &, const ImageMipUploadOperation &op) {
        return std::make_shared<CpuImageUpload>(op);
      });
  registry.define<CpuMipRefresh>([](Device &device, const CpuMipRefresh &op) {
    if (!op.image || &op.image->device() != &device ||
        !op.level || op.level >= op.image->parameters().mip_levels)
      throw std::invalid_argument("Refresh requires a local coarse mip level");
    validate_pixels(device, image_mip_parameters(op.image->parameters(), op.level),
                    op.pixels);
  });
  registry.register_schema<CpuMipRefresh>(
      "image", "refresh_mip", {"image", "pixels"},
      [](const liong::json::JsonValue &p) {
        operation_json::fields(p, {"level"});
        const auto level = operation_json::integer(p["level"]);
        if (!level || level > 30)
          throw std::invalid_argument("Invalid coarse mip level");
        return [level](const NativeOperationBindings &b) {
          return CpuMipRefresh{b.at("image").resource<NativeSampledImage>(),
                               b.at("pixels").array(), uint32_t(level)};
        };
      });
  registry.register_factory<CpuMipRefresh>(
      host_arch(), NativeOperationMode::cpu,
      [](Arch, Device &, const CpuMipRefresh &op) {
        return std::make_shared<CpuImageUpload>(op);
      });
#endif
#ifdef TI_WITH_CUDA
  registry.register_context_factory<SampledImageDescription>(
      Arch::cuda, NativeOperationMode::cuda_capture,
      [](NativePreparationContext &c, const SampledImageDescription &d) {
        if (d.anisotropy_rounded)
          throw std::invalid_argument(
              "CUDA max_anisotropy must be an integer in [1, 16]");
        if (bool(d.parameters.usage & ImageAllocUsage::Storage) &&
            !cuda_rw_texture_supported(d.parameters))
          throw std::invalid_argument(
              "Managed storage images require Vulkan or a supported "
              "single-level 2D/3D r32f or rgba32f CUDA image");
        if (bool(d.parameters.usage & ImageAllocUsage::Attachment))
          throw std::invalid_argument(
              "Managed attachment images require Vulkan");
        if (!c.fault_domain || !dynamic_cast<cuda::CudaDevice *>(&c.device))
          throw std::invalid_argument(
              "Sampled image requires a CUDA owner and fault domain");
        auto &cuda = CUDAContext::get_instance();
        auto lock = cuda.get_submission_lock_guard();
        auto guard = cuda.get_guard();
        auto owner = std::make_shared<CudaSampledImage>(c, d);
        try {
          owner->allocate(d);
          if (d.pixels &&
              (!c.complete_owned_initialization ||
               !c.complete_owned_initialization(
                   std::make_shared<CudaImageUpload>(
                       ImageUploadOperation{owner, *d.pixels}), {*d.pixels})))
            owner->initialize_pixels(d);
        } catch (const BackendRuntimeError &error) {
          c.fault_domain->report_backend_error(error, 0);
          throw;
        }
        return owner;
      },
      [](NativeProviderSession &) { return available(); });
  registry.register_factory<ImageUploadOperation>(
      Arch::cuda, NativeOperationMode::cuda_capture,
      [](Arch, Device &, const ImageUploadOperation &op) {
        return std::make_shared<CudaImageUpload>(op);
      },
      available);
  registry.define<ImageUpdateRegionOperation>(validate_image_update_region);
  registry.register_schema<ImageUpdateRegionOperation>(
      "image", "update_region", {"image", "pixels"}, decode_image_update_region);
  registry.register_factory<ImageUpdateRegionOperation>(
      Arch::cuda, NativeOperationMode::cuda_capture,
      [](Arch, Device &, const ImageUpdateRegionOperation &op) {
        return std::make_shared<CudaImageUpdateRegion>(op);
      },
      available);
  registry.register_factory<ImageMipUploadOperation>(
      Arch::cuda, NativeOperationMode::cuda_capture,
      [](Arch, Device &, const ImageMipUploadOperation &op) {
        return std::make_shared<CudaImageUpload>(op);
      },
      [] {
        auto &d = CUDADriver::get_instance();
        if (!d.mipmapped_array_create.available() ||
            !d.mipmapped_array_get_level.available() ||
            !d.mipmapped_array_destroy.available())
          return NativeOperationAvailability{false, 0};
        return available();
      });
#endif
#ifdef TI_WITH_VULKAN
  const auto create_vulkan_image = [](NativePreparationContext &c,
                                      const SampledImageDescription &d) {
    if (!c.gfx_runtime || c.gfx_runtime->get_ti_device() != &c.device ||
        !c.fault_domain || !dynamic_cast<vulkan::VulkanDevice *>(&c.device))
      throw std::invalid_argument(
          "Sampled image requires its owner's Vulkan GFX runtime");
    auto owner = std::make_shared<VulkanSampledImage>(c, d);
    try {
      owner->allocate(d);
      if (d.pixels &&
          (!c.complete_owned_initialization ||
           !c.complete_owned_initialization(
               std::make_shared<VulkanImageUpload>(
                   ImageUploadOperation{owner, *d.pixels}), {*d.pixels})))
        owner->initialize_pixels(d);
    } catch (const BackendRuntimeError &error) {
      c.fault_domain->report_backend_error(error, 0);
      throw;
    }
    return owner;
  };
  const auto vulkan_available = [](NativeProviderSession &) {
    return NativeOperationAvailability{true, 0};
  };
  registry.register_context_factory<SampledImageDescription>(
      Arch::vulkan, NativeOperationMode::vulkan_inline, create_vulkan_image,
      vulkan_available);
  registry.register_context_factory<StorageImageDescription>(
      Arch::vulkan, NativeOperationMode::vulkan_inline, create_vulkan_image,
      vulkan_available);
  registry.register_context_factory<TextureImageDescription>(
      Arch::vulkan, NativeOperationMode::vulkan_inline, create_vulkan_image,
      vulkan_available);
  registry.register_factory<ImageUploadOperation>(
      Arch::vulkan, NativeOperationMode::vulkan_inline,
      [](Arch, Device &, const ImageUploadOperation &op) {
        return std::make_shared<VulkanImageUpload>(op);
      },
      [] { return NativeOperationAvailability{true, 0}; });
  registry.register_factory<ImageMipUploadOperation>(
      Arch::vulkan, NativeOperationMode::vulkan_inline,
      [](Arch, Device &, const ImageMipUploadOperation &op) {
        return std::make_shared<VulkanImageUpload>(op);
      },
      [] { return NativeOperationAvailability{true, 0}; });
#endif
}
}  // namespace taichi::lang
