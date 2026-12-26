#include "taichi/program/texture.h"
#include "taichi/runtime/image_transfer.h"
#include "taichi/runtime/texture_storage.h"
#include "taichi/runtime/texture_collection.h"

#include <limits>
#include "taichi/rhi/arch.h"
#include "taichi/program/ndarray.h"
#include "taichi/program/program.h"
#include "taichi/rhi/device.h"
#include "taichi/ir/snode.h"

#include <algorithm>

#ifdef TI_WITH_CUDA
#include "taichi/rhi/cuda/cuda_context.h"
#include "taichi/rhi/cuda/cuda_device.h"
#endif
#ifdef TI_WITH_VULKAN
#include "taichi/rhi/vulkan/vulkan_common.h"
#include "taichi/rhi/vulkan/vulkan_device.h"
#include "taichi/runtime/gfx/runtime.h"
#endif

namespace taichi::lang {

bool is_float_sampled_texture_format(BufferFormat format) {
  switch (format) {
    case BufferFormat::r8:
    case BufferFormat::rg8:
    case BufferFormat::rgba8:
    case BufferFormat::rgba8srgb:
    case BufferFormat::bgra8:
    case BufferFormat::bgra8srgb:
    case BufferFormat::r16:
    case BufferFormat::rg16:
    case BufferFormat::rgb16:
    case BufferFormat::rgba16:
    case BufferFormat::r16f:
    case BufferFormat::rg16f:
    case BufferFormat::rgb16f:
    case BufferFormat::rgba16f:
    case BufferFormat::r32f:
    case BufferFormat::rg32f:
    case BufferFormat::rgb32f:
    case BufferFormat::rgba32f:
    case BufferFormat::depth16:
    case BufferFormat::depth32f:
      return true;
    default:
      return false;
  }
}

TextureCollection::TextureCollection(const std::vector<Texture *> &textures) {
  TI_ERROR_IF(textures.empty() || textures.front() == nullptr,
              "TextureCollection requires live Texture members");
  owner_ = textures.front()->owning_program();
  TI_ERROR_IF(!owner_, "TextureCollection requires managed textures");
  validate_texture_collection_capacity(owner_->compile_config().arch,
                                       owner_->get_device_caps(),
                                       textures.size());
  num_dimensions_ = static_cast<int>(textures.front()->get_dimension()) + 1;
  const bool cuda = owner_->compile_config().arch == Arch::cuda;
  TI_ERROR_IF(cuda && num_dimensions_ != 2,
              "CUDA TextureCollection requires 2D sampled images");
  std::vector<CudaTextureEntry> entries;
  if (cuda)
    entries.reserve(textures.size());
  members_.reserve(textures.size());
  for (const auto *texture : textures) {
    TI_ERROR_IF(
        texture == nullptr || texture->owning_program() != owner_ ||
            !texture->runtime_resource_handle(),
        "TextureCollection members must be live textures from one Program");
    validate_texture_collection_member(num_dimensions_,
                                       texture->get_dimension(),
                                       texture->get_buffer_format());
    if (cuda) {
      const auto shape = texture->get_size();
      entries.push_back({texture->get_cuda_texture_object(),
                         texture->get_cuda_fetch_object(), uint32_t(shape[0]),
                         uint32_t(shape[1]), uint32_t(texture->get_mip_levels()),
                         0});
    }
    members_.push_back({texture, texture->runtime_resource_handle(),
                        texture->get_device_allocation()});
  }
  if (cuda)
    cuda_table_ = std::make_shared<CudaTextureTable>(entries);
  snapshot_id_ = allocate_texture_collection_snapshot_id();
}

// FIXME: (penguinliong) We might have to differentiate buffer formats and
// texture formats at some point because formats like `rgb10a2` are not easily
// represented by primitive types.
std::pair<DataType, uint32_t> buffer_format2type_channels(BufferFormat format) {
  switch (format) {
    case BufferFormat::r8:
      return std::make_pair(PrimitiveType::u8, 1);
    case BufferFormat::rg8:
      return std::make_pair(PrimitiveType::u8, 2);
    case BufferFormat::rgba8:
      return std::make_pair(PrimitiveType::u8, 4);
    case BufferFormat::rgba8srgb:
      return std::make_pair(PrimitiveType::u8, 4);
    case BufferFormat::bgra8:
      return std::make_pair(PrimitiveType::u8, 4);
    case BufferFormat::bgra8srgb:
      return std::make_pair(PrimitiveType::u8, 4);
    case BufferFormat::r8u:
      return std::make_pair(PrimitiveType::u8, 1);
    case BufferFormat::rg8u:
      return std::make_pair(PrimitiveType::u8, 2);
    case BufferFormat::rgba8u:
      return std::make_pair(PrimitiveType::u8, 4);
    case BufferFormat::r8i:
      return std::make_pair(PrimitiveType::i8, 1);
    case BufferFormat::rg8i:
      return std::make_pair(PrimitiveType::i8, 2);
    case BufferFormat::rgba8i:
      return std::make_pair(PrimitiveType::i8, 4);
    case BufferFormat::depth16:
    case BufferFormat::r16:
      return std::make_pair(PrimitiveType::u16, 1);
    case BufferFormat::rg16:
      return std::make_pair(PrimitiveType::u16, 2);
    case BufferFormat::rgb16:
      return std::make_pair(PrimitiveType::u16, 3);
    case BufferFormat::rgba16:
      return std::make_pair(PrimitiveType::u16, 4);
    case BufferFormat::r16u:
      return std::make_pair(PrimitiveType::u16, 1);
    case BufferFormat::rg16u:
      return std::make_pair(PrimitiveType::u16, 2);
    case BufferFormat::rgb16u:
      return std::make_pair(PrimitiveType::u16, 3);
    case BufferFormat::rgba16u:
      return std::make_pair(PrimitiveType::u16, 4);
    case BufferFormat::r16i:
      return std::make_pair(PrimitiveType::i16, 1);
    case BufferFormat::rg16i:
      return std::make_pair(PrimitiveType::i16, 2);
    case BufferFormat::rgb16i:
      return std::make_pair(PrimitiveType::i16, 3);
    case BufferFormat::rgba16i:
      return std::make_pair(PrimitiveType::i16, 4);
    case BufferFormat::r16f:
      return std::make_pair(PrimitiveType::f16, 1);
    case BufferFormat::rg16f:
      return std::make_pair(PrimitiveType::f16, 2);
    case BufferFormat::rgb16f:
      return std::make_pair(PrimitiveType::f16, 3);
    case BufferFormat::rgba16f:
      return std::make_pair(PrimitiveType::f16, 4);
    case BufferFormat::r32u:
      return std::make_pair(PrimitiveType::u32, 1);
    case BufferFormat::rg32u:
      return std::make_pair(PrimitiveType::u32, 2);
    case BufferFormat::rgb32u:
      return std::make_pair(PrimitiveType::u32, 3);
    case BufferFormat::rgba32u:
      return std::make_pair(PrimitiveType::u32, 4);
    case BufferFormat::r32i:
      return std::make_pair(PrimitiveType::i32, 1);
    case BufferFormat::rg32i:
      return std::make_pair(PrimitiveType::i32, 2);
    case BufferFormat::rgb32i:
      return std::make_pair(PrimitiveType::i32, 3);
    case BufferFormat::rgba32i:
      return std::make_pair(PrimitiveType::i32, 4);
    case BufferFormat::r32f:
      return std::make_pair(PrimitiveType::f32, 1);
    case BufferFormat::rg32f:
      return std::make_pair(PrimitiveType::f32, 2);
    case BufferFormat::rgb32f:
      return std::make_pair(PrimitiveType::f32, 3);
    case BufferFormat::rgba32f:
      return std::make_pair(PrimitiveType::f32, 4);
    case BufferFormat::depth32f:
      return std::make_pair(PrimitiveType::f32, 1);
    default:
      TI_ERROR("Invalid buffer format");
      return {};
  }
}

DataType buffer_format2storage_image_sampled_type(BufferFormat format) {
  switch (format) {
    case BufferFormat::r8u:
    case BufferFormat::rg8u:
    case BufferFormat::rgba8u:
    case BufferFormat::r16u:
    case BufferFormat::rg16u:
    case BufferFormat::rgba16u:
    case BufferFormat::r32u:
    case BufferFormat::rg32u:
    case BufferFormat::rgba32u:
      return PrimitiveType::u32;
    case BufferFormat::r8i:
    case BufferFormat::rg8i:
    case BufferFormat::rgba8i:
    case BufferFormat::r16i:
    case BufferFormat::rg16i:
    case BufferFormat::rgba16i:
    case BufferFormat::r32i:
    case BufferFormat::rg32i:
    case BufferFormat::rgba32i:
      return PrimitiveType::i32;
    case BufferFormat::r8:
    case BufferFormat::rg8:
    case BufferFormat::rgba8:
    case BufferFormat::rgba8srgb:
    case BufferFormat::r16:
    case BufferFormat::rg16:
    case BufferFormat::rgba16:
    case BufferFormat::r16f:
    case BufferFormat::rg16f:
    case BufferFormat::rgba16f:
    case BufferFormat::r32f:
    case BufferFormat::rg32f:
    case BufferFormat::rgba32f:
    case BufferFormat::depth16:
    case BufferFormat::depth32f:
      return PrimitiveType::f32;
    default:
      TI_ERROR("Buffer format {} is not a supported storage image format",
               static_cast<int>(format));
  }
}

BufferFormat type_channels2buffer_format(const DataType &type,
                                         uint32_t num_channels) {
  BufferFormat format;
  if (type == PrimitiveType::f16) {
    if (num_channels == 1) {
      format = BufferFormat::r16f;
    } else if (num_channels == 2) {
      format = BufferFormat::rg16f;
    } else if (num_channels == 4) {
      format = BufferFormat::rgba16f;
    } else {
      TI_ERROR("Invalid texture channels");
    }
  } else if (type == PrimitiveType::u16) {
    if (num_channels == 1) {
      format = BufferFormat::r16;
    } else if (num_channels == 2) {
      format = BufferFormat::rg16;
    } else if (num_channels == 4) {
      format = BufferFormat::rgba16;
    } else {
      TI_ERROR("Invalid texture channels");
    }
  } else if (type == PrimitiveType::u8) {
    if (num_channels == 1) {
      format = BufferFormat::r8;
    } else if (num_channels == 2) {
      format = BufferFormat::rg8;
    } else if (num_channels == 4) {
      format = BufferFormat::rgba8;
    } else {
      TI_ERROR("Invalid texture channels");
    }
  } else if (type == PrimitiveType::f32) {
    if (num_channels == 1) {
      format = BufferFormat::r32f;
    } else if (num_channels == 2) {
      format = BufferFormat::rg32f;
    } else if (num_channels == 3) {
      format = BufferFormat::rgb32f;
    } else if (num_channels == 4) {
      format = BufferFormat::rgba32f;
    } else {
      TI_ERROR("Invalid texture channels");
    }
  } else {
    TI_ERROR("Invalid texture dtype");
  }
  return format;
}

Texture::Texture(Program *prog,
                 BufferFormat format,
                 int width,
                 int height,
                 int depth,
                 ImageSamplerConfig sampler_config,
                 ImageDimension dimension,
                 int mip_levels)
    : format_(format),
      width_(width),
      height_(height),
      depth_(depth),
      mip_levels_(mip_levels),
      dimension_(dimension),
      sampler_config_(sampler_config),
      prog_(prog) {
  TI_ERROR_IF(sampler_config.compare_op < -1 || sampler_config.compare_op > 7,
              "Invalid sampler compare_op");
  TI_ERROR_IF(sampler_config.compare_op >= 0 &&
                  (format != BufferFormat::depth32f || dimension != ImageDimension::d2D),
              "Comparison sampling requires a 2D depth32f Texture");
  TI_ERROR_IF(sampler_config.has_extended_sampling() &&
                  !arch_is_cpu(prog->compile_config().arch) &&
                  prog->compile_config().arch != Arch::cuda &&
                  prog->compile_config().arch != Arch::vulkan,
              "Extended sampler state requires a supported CPU, CUDA or Vulkan texture");
  TI_ERROR_IF(mip_levels < 1, "Texture mip_levels must be positive");
  TI_ERROR_IF(mip_levels > 1 &&
                  ((!arch_is_cpu(prog->compile_config().arch) &&
                    prog->compile_config().arch != Arch::vulkan &&
                    prog->compile_config().arch != Arch::cuda) ||
                   dimension != ImageDimension::d2D),
              "Managed mip chains require a 2D CPU, Vulkan or CUDA Texture");
  int max_levels = 0;
  for (int extent = std::max({width, height, depth}); extent > 0; extent >>= 1) {
    ++max_levels;
  }
  TI_ERROR_IF(mip_levels > max_levels,
              "Texture mip_levels exceeds the complete mip chain");
  auto [type, num_channels] = buffer_format2type_channels(format);
  dtype_ = type;
  num_channels_ = static_cast<int>(num_channels);
  TI_ASSERT(num_channels > 0 && num_channels <= 4);

#ifdef TI_WITH_LLVM
  if (arch_is_cpu(prog_->compile_config().arch)) {
    ImageParams params{};
    params.dimension = dimension;
    params.format = format;
    params.x = width;
    params.y = height;
    params.z = depth;
    params.mip_levels = mip_levels;
    params.sampler_config = sampler_config;
    params.usage = ImageAllocUsage::Sampled;
    if (mip_levels == 1)
      params.usage = params.usage | ImageAllocUsage::Storage;
    texture_alloc_ = cpu::allocate_texture(*prog_->get_compute_device(), params);
    return;
  }
#endif
#ifdef TI_WITH_CUDA
  if (prog_->compile_config().arch == Arch::cuda) {
    ImageParams params{};
    params.dimension = dimension;
    params.format = format;
    params.x = width;
    params.y = height;
    params.z = depth;
    params.mip_levels = mip_levels;
    params.sampler_config = sampler_config;
    params.usage = ImageAllocUsage::Sampled;
    // A managed texture may later be bound through either view. Establish
    // both on the same allocation before graph capture or first upload.
    if (cuda_rw_texture_supported(params))
      params.usage = params.usage | ImageAllocUsage::Storage;
    cuda_texture_ = std::make_unique<CudaTextureStorage>(params);
    TI_TRACE("CUDA texture created, format={}, w={}, h={}, d={}",
             type.to_string(), width, height, depth);
    return;
  }
#endif

  GraphicsDevice *device =
      static_cast<GraphicsDevice *>(prog_->get_graphics_device());
  TI_TRACE("Create image, gfx device {}, format={}, w={}, h={}, d={}",
           (void *)device, type.to_string(), num_channels, width, height,
           depth);

  ImageParams img_params{};
  img_params.dimension = dimension;
  img_params.format = format;
  img_params.x = width;
  img_params.y = height;
  img_params.z = depth;
  img_params.initial_layout = ImageLayout::undefined;
  img_params.sampler_config = sampler_config;
  img_params.mip_levels = mip_levels;
  if (format == BufferFormat::depth16 ||
      format == BufferFormat::depth24stencil8 ||
      format == BufferFormat::depth32f) {
    // Depth attachments are sampled/read after rendering but are not storage
    // images. Advertising VK_IMAGE_USAGE_STORAGE_BIT for depth formats is not
    // portable and can make image creation fail before the graphics API runs.
    img_params.usage =
        ImageAllocUsage::Sampled | ImageAllocUsage::Attachment;
  }
  texture_alloc_ = prog_->allocate_texture(img_params);

  format_ = img_params.format;

  TI_TRACE("image created, gfx device {}", (void *)device);
}

Texture::Texture(DeviceAllocation &devalloc,
                 BufferFormat format,
                 int width,
                 int height,
                 int depth)
    : texture_alloc_(devalloc),
      format_(format),
      width_(width),
      height_(height),
      depth_(depth) {
  format_ = format;
}

intptr_t Texture::get_device_allocation_ptr_as_int() const {
  if (cuda_texture_) {
    return reinterpret_cast<intptr_t>(cuda_texture_->sampled_object_address());
  }
  return reinterpret_cast<intptr_t>(&texture_alloc_);
}

bool Texture::is_cuda_texture() const noexcept {
  return cuda_texture_ != nullptr;
}

std::array<int, 3> Texture::get_mip_size(int level) const {
  TI_ERROR_IF(level < 0 || level >= mip_levels_,
              "Texture mip level is outside the allocated chain");
  return {std::max(1, width_ >> level), std::max(1, height_ >> level),
          std::max(1, depth_ >> level)};
}

std::uint64_t Texture::get_cuda_texture_object() const {
  TI_ERROR_IF(!cuda_texture_, "Texture is not backed by a CUDA texture object");
  return cuda_texture_->sampled_object();
}

std::uint64_t Texture::get_cuda_fetch_object() const {
  TI_ERROR_IF(!cuda_texture_, "Texture has no CUDA fetch view");
  return cuda_texture_->fetch_object();
}

const std::uint64_t *Texture::cuda_surface_object_address() const {
  TI_ERROR_IF(!cuda_texture_ || !cuda_texture_->surface_object(),
              "CUDA RWTexture requires a supported single-level 2D/3D r32f or rgba32f texture");
  return cuda_texture_->surface_object_address();
}

bool Texture::has_complete_cuda_uploads() const {
  return cuda_texture_ && cuda_texture_->has_complete_managed_uploads();
}

bool Texture::has_uploaded_prefix(int count) const {
  if (!prog_ || count < 0 || count > mip_levels_ || count > 32)
    return false;
  auto gate = prog_->acquire_runtime_resource_submission_guard();
  auto lease = prog_->acquire_texture_external_lease(this);
#ifdef TI_WITH_LLVM
  if (arch_is_cpu(prog_->compile_config().arch))
    return cpu::has_uploaded_prefix(texture_alloc_, count);
#endif
  if (cuda_texture_)
    return cuda_texture_->has_managed_prefix(count);
#ifdef TI_WITH_VULKAN
  if (prog_->compile_config().arch == Arch::vulkan) {
    auto *device = static_cast<vulkan::VulkanDevice *>(texture_alloc_.device);
    const auto image = std::get<0>(device->get_vk_image(texture_alloc_));
    const auto mask = (uint64_t{1} << count) - 1;
    return (image->uploaded_mips.load() & mask) == mask;
  }
#endif
  return false;
}

void Texture::upload_generated_mips(const std::vector<Ndarray *> &levels,
                                    int first_level) {
  TI_ERROR_IF(!prog_ || dimension_ != ImageDimension::d2D ||
                  format_ != BufferFormat::r32f || mip_levels_ < 2 ||
                  first_level < 0 || first_level >= mip_levels_ ||
                  levels.size() != size_t(mip_levels_ - first_level),
              "Generated mip upload must cover an entire 2D r32f suffix");
  auto gate = prog_->acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(!has_uploaded_prefix(first_level),
              "Mip generation requires initialization through the source level");
  const std::vector<const Ndarray *> sources(levels.begin(), levels.end());
  prog_->validate_ndarrays_for_external_submission(sources);
  for (size_t i = 0; i < levels.size(); ++i) {
    const auto *src = levels[i];
    const auto size = get_mip_size(first_level + int(i));
    TI_ERROR_IF(!src || src->owning_program() != prog_ ||
                    src->get_element_data_type() != PrimitiveType::f32 ||
                    !src->get_element_shape().empty() ||
                    src->shape != std::vector<int>({size[0], size[1]}),
                "Generated mip requires matching scalar f32 pixels");
  }
#ifdef TI_WITH_LLVM
  if (arch_is_cpu(prog_->compile_config().arch)) {
    // Resolve the whole suffix before changing even one level.
    std::vector<cpu::TextureUpload> uploads;
    for (const auto *src : sources)
      uploads.emplace_back(texture_alloc_, src->get_device_allocation().get_ptr(),
                           std::size_t(src->get_nelement()) * sizeof(float),
                           first_level + uploads.size());
    prog_->synchronize();
    for (const auto &upload : uploads)
      upload.run();
    return;
  }
#endif
#ifdef TI_WITH_CUDA
  if (cuda_texture_) {
    auto *device = static_cast<cuda::CudaDevice *>(prog_->get_compute_device());
    std::vector<uint64_t> pointers;
    for (const auto *src : sources) {
      const auto alloc = src->get_device_allocation();
      TI_ERROR_IF(alloc.device != device, "Mip source belongs to another device");
      const auto info = device->get_alloc_info(alloc);
      TI_ERROR_IF(!info.ptr || src->get_nelement() > info.size / sizeof(float),
                  "Mip source exceeds its allocation");
      pointers.push_back(reinterpret_cast<uint64_t>(info.ptr));
    }
    prog_->retain_ndarrays_for_external_submission(sources);
    prog_->retain_textures_for_external_submission({this});
    auto lock = CUDAContext::get_instance().get_submission_lock_guard();
    prog_->mark_runtime_submission_pending();
    for (size_t i = 0; i < pointers.size(); ++i)
      cuda_texture_->upload_managed_async(pointers[i], first_level + int(i));
    return;
  }
#endif
#ifdef TI_WITH_VULKAN
  if (prog_->compile_config().arch == Arch::vulkan) {
    // Use the normal transfer path for leases, layout transitions and the
    // full-level upload mask, without the convenience API's per-level wait.
    for (size_t i = 0; i < levels.size(); ++i) {
      const int level = first_level + int(i);
      const auto size = get_mip_size(level);
      prog_->vulkan_copy_ndarray_to_texture(
          this, levels[i], 0, size[0], size[1], {0, 0, 0},
          {size[0], size[1], 1}, level, 0, 1);
    }
    return;
  }
#endif
  TI_ERROR("Generated mip upload requires CPU, CUDA or Vulkan");
}

void Texture::from_ndarray(Ndarray *ndarray) {
  from_ndarray_level(ndarray, 0);
}

void Texture::from_ndarray_level(Ndarray *ndarray, int level) {
  const auto extent = get_mip_size(level);
  TI_ERROR_IF(!ndarray, "Texture upload received a null Ndarray");
  TI_ERROR_IF(!prog_,
              "Texture upload from Ndarray requires a Program-owned Texture");
  TI_ERROR_IF(ndarray->owning_program() != prog_,
              "Texture upload source Ndarray belongs to another Program");
  auto resource_guard = prog_->acquire_runtime_resource_submission_guard();
  auto texture_lease = prog_->acquire_texture_external_lease(this);
  prog_->validate_ndarrays_for_external_submission({ndarray});
#ifdef TI_WITH_LLVM
  if (arch_is_cpu(prog_->compile_config().arch)) {
    const std::size_t dim = dimension_ == ImageDimension::d3D ? 3 : 2;
    TI_ERROR_IF(ndarray->shape.size() != dim ||
                    !std::equal(ndarray->shape.begin(), ndarray->shape.end(), extent.begin()) ||
                    ndarray->get_element_data_type() != dtype_ ||
                    ndarray->get_element_size() != sizeof(float) * num_channels_ ||
                    (num_channels_ > 1 && ndarray->layout == ExternalArrayLayout::kSOA),
                "CPU texture upload requires matching shape and packed f32 channels");
    // The complete product was checked before allocating the destination.
    const auto bytes = std::size_t(extent[0]) * extent[1] * extent[2] * num_channels_ * sizeof(float);
    prog_->synchronize();
    cpu::TextureUpload(texture_alloc_, ndarray->ndarray_alloc_.get_ptr(), bytes, level).run();
    return;
  }
#endif

#ifdef TI_WITH_VULKAN
  if (prog_->compile_config().arch == Arch::vulkan) {
    // Use the runtime's ordered transfer and layout tracking even for a
    // single mip. Direct RHI uploads leave cached Graphs expecting the old
    // layout and used to read shape[1] for one-dimensional arrays.
    const auto dimensions = dimension_ == ImageDimension::d1D   ? 1u
                            : dimension_ == ImageDimension::d2D ? 2u
                                                                 : 3u;
    TI_ERROR_IF(ndarray->shape.size() != dimensions ||
                    ndarray->shape[0] != extent[0] ||
                    (dimensions > 1 && ndarray->shape[1] != extent[1]) ||
                    (dimensions > 2 && ndarray->shape[2] != extent[2]) ||
                    ndarray->get_element_size() !=
                        data_type_size(dtype_) * num_channels_,
                "Texture upload requires matching shape and texel size");
    prog_->vulkan_copy_ndarray_to_texture(
        this, ndarray, 0, ndarray->shape[0],
        ndarray->shape.size() > 1 ? ndarray->shape[1] : 1,
        {0, 0, 0}, {extent[0], extent[1], extent[2]}, level, 0, 1);
    // Preserve this convenience upload's completion contract.
    prog_->synchronize();
    return;
  }
#endif

  auto semaphore = prog_->flush();

#ifdef TI_WITH_CUDA
  if (cuda_texture_) {
    (void)semaphore;
    TI_ERROR_IF(ndarray->shape.size() !=
                    static_cast<std::size_t>(dimension_ == ImageDimension::d1D
                                                 ? 1
                                                 : dimension_ ==
                                                           ImageDimension::d2D
                                                       ? 2
                                                       : 3),
                "CUDA texture upload dimensionality does not match the source "
                "Ndarray");
    TI_ERROR_IF(ndarray->shape[0] != extent[0] ||
                    (ndarray->shape.size() > 1 &&
                     ndarray->shape[1] != extent[1]) ||
                    (ndarray->shape.size() > 2 &&
                     ndarray->shape[2] != extent[2]),
                "CUDA texture upload shape does not match the Texture");
    const std::size_t texel_bytes =
        static_cast<std::size_t>(data_type_size(dtype_)) * num_channels_;
    TI_ERROR_IF(ndarray->get_element_size() != texel_bytes,
                "CUDA texture upload requires a source element size of {} "
                "bytes, got {}",
                texel_bytes, ndarray->get_element_size());
    if (mip_levels_ > 1) {
      TI_ERROR_IF(ndarray->get_element_data_type() != dtype_ ||
                      (num_channels_ > 1 &&
                       ndarray->layout == ExternalArrayLayout::kSOA),
                  "CUDA mip texture upload requires matching packed channels");
    }

    auto *device =
        static_cast<cuda::CudaDevice *>(prog_->get_compute_device());
    const auto source = device->get_alloc_info(ndarray->ndarray_alloc_);
    TI_ERROR_IF(std::size_t(extent[0]) * extent[1] * extent[2] >
                    source.size / texel_bytes,
                "CUDA texture upload exceeds the source allocation");
    cuda_texture_->upload_device(reinterpret_cast<std::uint64_t>(source.ptr),
                                 level);
    return;
  }
#endif

  GraphicsDevice *device =
      static_cast<GraphicsDevice *>(prog_->get_graphics_device());

  device->image_transition(texture_alloc_, ImageLayout::undefined,
                           ImageLayout::transfer_dst);

  Stream *stream = device->get_compute_stream();
  auto [cmdlist, res] = stream->new_command_list_unique();
  TI_ASSERT(res == RhiResult::success);

  BufferImageCopyParams params;
  params.buffer_row_length = ndarray->shape[0];
  params.buffer_image_height = ndarray->shape[1];
  params.image_mip_level = 0;
  params.image_extent.x = width_;
  params.image_extent.y = height_;
  params.image_extent.z = depth_;

  cmdlist->buffer_barrier(ndarray->ndarray_alloc_);
  cmdlist->buffer_to_image(texture_alloc_, ndarray->ndarray_alloc_.get_ptr(0),
                           ImageLayout::transfer_dst, params);

  stream->submit_synced(cmdlist.get(), {semaphore});
}

DevicePtr get_device_ptr(taichi::lang::Program *program, SNode *snode) {
  SNode *dense_parent = snode->parent;
  SNode *root = dense_parent->parent;

  int tree_id = root->get_snode_tree_id();
  DevicePtr root_ptr = program->get_snode_tree_device_ptr(tree_id);

  return root_ptr.get_ptr(program->get_field_in_tree_offset(tree_id, snode));
}

void Texture::from_snode(SNode *snode) {
  TI_ERROR_IF(!snode, "Texture upload received a null SNode");
  TI_ERROR_IF(!prog_,
              "Texture upload from SNode requires a Program-owned Texture");
  TI_ERROR_IF(arch_is_cpu(prog_->compile_config().arch),
              "CPU texture upload requires from_ndarray or a kernel store");
  auto tree_guard = prog_->acquire_snode_tree_lifecycle_read_guard();
  auto resource_guard = prog_->acquire_runtime_resource_submission_guard();
  auto texture_lease = prog_->acquire_texture_external_lease(this);
#ifdef TI_WITH_VULKAN
  if (prog_->compile_config().arch == Arch::vulkan) {
    const int dimensions = dimension_ == ImageDimension::d1D   ? 1
                           : dimension_ == ImageDimension::d2D ? 2
                                                               : 3;
    TI_ERROR_IF(!snode->is_path_all_dense || !snode->parent ||
                    !snode->parent->parent ||
                    snode->parent->parent->type != SNodeType::root ||
                    snode->num_active_indices != dimensions ||
                    snode->shape_along_axis(0) != width_ ||
                    (dimensions > 1 && snode->shape_along_axis(1) != height_) ||
                    (dimensions > 2 && snode->shape_along_axis(2) != depth_) ||
                    snode->dt != dtype_ ||
                    snode->parent->cell_size_bytes !=
                        data_type_size(dtype_) * num_channels_,
                "Vulkan Texture upload requires matching shape/type and a "
                "tightly packed "
                "root-dense Field");
    TI_ERROR_IF(
        format_ == BufferFormat::depth24stencil8,
        "Packed depth/stencil transfers require separate aspect inputs");
    const auto source = get_device_ptr(prog_, snode);
    BufferImageCopyParams params;
    params.buffer_row_length = width_;
    params.buffer_image_height = height_;
    params.image_extent = {static_cast<uint32_t>(width_),
                           static_cast<uint32_t>(height_),
                           static_cast<uint32_t>(depth_)};
    const bool depth =
        format_ == BufferFormat::depth16 || format_ == BufferFormat::depth32f;
    validate_buffer_image_alignment(source.offset,
                                     data_type_size(dtype_) * num_channels_,
                                     depth);
    if (depth)
      params.image_aspect_flag = VK_IMAGE_ASPECT_DEPTH_BIT;
    const auto image = texture_alloc_;
    const auto copy = [source, image, params](Device *, CommandList *commands) {
      commands->buffer_barrier(source);
      commands->buffer_to_image(image, source, ImageLayout::transfer_dst,
                                params);
    };
    const std::vector<ComputeOpImageRef> refs{
        {image, ImageLayout::transfer_dst, ImageLayout::shader_read}};
    if (depth)
      prog_->enqueue_graphics_op_lambda(copy, refs);
    else
      prog_->enqueue_compute_op_lambda(copy, refs);
    prog_->synchronize();
    return;
  }
#endif
  auto semaphore = prog_->flush();

#ifdef TI_WITH_CUDA
  if (cuda_texture_) {
    (void)semaphore;
    TI_ERROR_IF(!snode->is_path_all_dense,
                "CUDA texture upload requires a dense Field");
    const std::size_t texel_bytes =
        static_cast<std::size_t>(data_type_size(dtype_)) * num_channels_;
    const std::size_t source_cell_bytes =
        static_cast<std::size_t>(snode->parent->cell_size_bytes);
    TI_ERROR_IF(source_cell_bytes != texel_bytes,
                "CUDA texture upload requires a tightly packed dense Field "
                "cell size of {} bytes, got {}",
                texel_bytes, source_cell_bytes);
    TI_ERROR_IF(snode->shape_along_axis(0) != width_ ||
                    (dimension_ != ImageDimension::d1D &&
                     snode->shape_along_axis(1) != height_) ||
                    (dimension_ == ImageDimension::d3D &&
                     snode->shape_along_axis(2) != depth_),
                "CUDA texture upload shape does not match the Field");

    DevicePtr source_ptr = get_device_ptr(prog_, snode);
    DeviceAllocation source_alloc{source_ptr.device, source_ptr.alloc_id};
    auto *device =
        static_cast<cuda::CudaDevice *>(prog_->get_compute_device());
    auto *source = static_cast<std::uint8_t *>(
                       device->get_alloc_info(source_alloc).ptr) +
                   source_ptr.offset;
    cuda_texture_->upload_device(reinterpret_cast<std::uint64_t>(source));
    return;
  }
#endif

  TI_ASSERT(snode->is_path_all_dense);

  GraphicsDevice *device =
      static_cast<GraphicsDevice *>(prog_->get_graphics_device());

  device->image_transition(texture_alloc_, ImageLayout::undefined,
                           ImageLayout::transfer_dst);

  DevicePtr devptr = get_device_ptr(prog_, snode);

  Stream *stream = device->get_compute_stream();
  auto [cmdlist, res] = stream->new_command_list_unique();
  TI_ASSERT(res == RhiResult::success);

  BufferImageCopyParams params;
  params.buffer_row_length = snode->shape_along_axis(0);
  params.buffer_image_height = snode->shape_along_axis(1);
  params.image_mip_level = 0;
  params.image_extent.x = width_;
  params.image_extent.y = height_;
  params.image_extent.z = depth_;

  cmdlist->buffer_barrier(devptr);
  cmdlist->buffer_to_image(texture_alloc_, devptr, ImageLayout::transfer_dst,
                           params);

  stream->submit_synced(cmdlist.get(), {semaphore});
}

Texture::~Texture() {
  if (prog_ && arch_is_cpu(prog_->compile_config().arch)) {
    texture_alloc_.device->dealloc_memory(texture_alloc_);
    return;
  }
#ifdef TI_WITH_CUDA
  if (cuda_texture_) {
    cuda_texture_.reset();
    return;
  }
#endif
  if (prog_) {
    GraphicsDevice *device =
        static_cast<GraphicsDevice *>(prog_->get_graphics_device());
#ifdef TI_WITH_VULKAN
    if (prog_->compile_config().arch == Arch::vulkan)
      if (auto *runtime = prog_->get_gfx_runtime_for_borrowing())
        runtime->untrack_image(texture_alloc_);
#endif
    device->destroy_image(texture_alloc_);
  }
}

}  // namespace taichi::lang
