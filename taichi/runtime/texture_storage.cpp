#include "taichi/runtime/texture_storage.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include "taichi/program/texture.h"
#ifdef TI_WITH_LLVM
#include "taichi/rhi/cpu/cpu_device.h"
#include "taichi/runtime/cpu/texture_layout.h"
#endif

#ifdef TI_WITH_CUDA
#include "taichi/rhi/cuda/cuda_context.h"
#include "taichi/rhi/cuda/cuda_driver.h"
#endif

namespace taichi::lang {
namespace {
void validate_mip_chain(const ImageParams &params) {
  uint32_t levels = 0;
  for (auto extent = std::max({params.x, params.y, params.z}); extent;
       extent >>= 1)
    ++levels;
  if (!params.x || !params.y || !params.z || !params.mip_levels ||
      params.mip_levels > levels)
    throw std::invalid_argument(
        "Image mip count is outside the complete chain");
}
}  // namespace

ImageParams image_mip_parameters(const ImageParams &params, uint32_t level) {
  validate_mip_chain(params);
  if (level >= params.mip_levels)
    throw std::invalid_argument(
        "Image mip level is outside the allocated chain");
  auto result = params;
  result.x = std::max(1u, params.x >> level);
  result.y = std::max(1u, params.y >> level);
  result.z = std::max(1u, params.z >> level);
  result.mip_levels = 1;
  return result;
}

std::size_t image_logical_bytes(const ImageParams &params) {
  validate_mip_chain(params);
  const auto [type, channels] = buffer_format2type_channels(params.format);
  std::size_t total = 0;
  for (uint32_t level = 0; level < params.mip_levels; ++level) {
    const auto mip = image_mip_parameters(params, level);
    std::size_t bytes = data_type_size(type) * channels;
    for (auto extent : {mip.x, mip.y, mip.z}) {
      if (extent > std::numeric_limits<std::size_t>::max() / bytes)
        throw std::overflow_error("Image logical size overflows");
      bytes *= extent;
    }
    if (bytes > std::numeric_limits<std::size_t>::max() - total)
      throw std::overflow_error("Image mip-chain logical size overflows");
    total += bytes;
  }
  return total;
}

#ifdef TI_WITH_LLVM
namespace cpu {

DeviceAllocation allocate_texture(Device &device, const ImageParams &p) {
  const bool volume = p.dimension == ImageDimension::d3D;
  if ((!volume && p.dimension != ImageDimension::d2D) ||
      (!volume && p.z != 1) ||
      (p.mip_levels > 1 && (volume || p.format != BufferFormat::r32f ||
                            bool(p.usage & ImageAllocUsage::Storage))) ||
      (p.format != BufferFormat::r32f && p.format != BufferFormat::rgba32f) ||
      p.export_sharing || bool(p.usage & ImageAllocUsage::Attachment))
    throw std::invalid_argument(
        "CPU textures require single-level 2D/3D r32f or rgba32f, or 2D r32f mip chains");
  for (auto extent : {p.x, p.y, p.z})
    if (!extent || extent > std::numeric_limits<int32_t>::max())
      throw std::invalid_argument("CPU texture extent must fit positive i32");
  const auto &s = p.sampler_config;
  auto basic = s;
  if (p.mip_levels > 1 && s.mip_filter == ImageFilter::linear)
    basic.mip_filter = ImageFilter::nearest;
  if (basic.has_extended_sampling() || s.min_filter != s.mag_filter ||
      (s.min_filter != ImageFilter::linear && s.min_filter != ImageFilter::nearest))
    throw std::invalid_argument("CPU textures require matching basic min/mag filters");
  int mask = 0;
  int axis = 0;
  for (auto mode : {s.address_mode_u, s.address_mode_v, s.address_mode_w}) {
    if (mode == ImageAddressMode::clamp_to_edge)
      mask |= 1 << axis;
    else if (mode != ImageAddressMode::repeat)
      throw std::invalid_argument("CPU textures require repeat or clamp_to_edge");
    ++axis;
  }

  const auto bytes = image_logical_bytes(p);
  const TextureLayout layout{
      int(p.x), int(p.y), int(volume ? p.z : p.mip_levels), volume ? 3 : 2,
      p.format == BufferFormat::r32f ? 1 : 4, s.min_filter == ImageFilter::linear, mask};
  const auto overhead = layout.offset(0);
  if (bytes > std::numeric_limits<std::ptrdiff_t>::max() - overhead)
    throw std::overflow_error("CPU texture allocation size overflows");
  auto *cpu = dynamic_cast<CpuDevice *>(&device);
  DeviceAllocation result{};
  if (!cpu || cpu->allocate_memory({bytes + overhead}, &result) !=
                  RhiResult::success)
    throw std::runtime_error("Cannot allocate CPU texture storage");
  void *base = nullptr;
  if (cpu->map_range_for_cpu_native(result.get_ptr(), bytes + overhead,
                                    &base) != RhiResult::success) {
    cpu->dealloc_memory(result);
    throw std::runtime_error("Cannot map CPU texture storage");
  }
  auto *header = new (base) TextureLayout(layout);
  if (layout.levels() > 1)
    new (header->mips()) MipState{0, s.mip_filter == ImageFilter::linear};
  std::memset(static_cast<char *>(base) + overhead, 0, bytes);
  return result;
}

static TextureLayout *texture_layout(DeviceAllocation image) {
  auto *cpu = dynamic_cast<CpuDevice *>(image.device);
  void *base = nullptr;
  if (!cpu || cpu->map_range_for_cpu_native(image.get_ptr(), sizeof(TextureLayout),
                                           &base) != RhiResult::success)
    throw std::invalid_argument("Invalid CPU texture allocation");
  return static_cast<TextureLayout *>(base);
}

bool has_uploaded_prefix(DeviceAllocation image, int count) {
  auto *layout = texture_layout(image);
  if (count == 0)
    return true;
  if (count < 0 || count > layout->levels() || layout->levels() == 1)
    return false;
  const auto mask = (uint32_t{1} << count) - 1;
  return (layout->mips()->uploaded & mask) == mask;
}

TextureUpload::TextureUpload(DeviceAllocation image,
                             DevicePtr pixels,
                             std::size_t bytes,
                             uint32_t level)
    : bytes_(bytes), level_(level) {
  auto *layout = texture_layout(image);
  auto *cpu = static_cast<CpuDevice *>(image.device);
  if (level >= uint32_t(layout->levels()) || bytes != layout->bytes(level) ||
      pixels.device != cpu || image.alloc_id == pixels.alloc_id ||
      cpu->map_range_for_cpu_native(image.get_ptr(layout->offset(level)), bytes,
                                    &dst_) != RhiResult::success ||
      cpu->map_range_for_cpu_native(pixels, bytes, &src_) != RhiResult::success)
    throw std::invalid_argument("CPU texture upload requires matching disjoint level storage");
  if (layout->levels() > 1)
    mips_ = layout->mips();
}

void TextureUpload::run() const {
  std::memcpy(dst_, src_, bytes_);
  if (mips_)
    mips_->uploaded |= uint32_t{1} << level_;
}

}  // namespace cpu
#endif

#ifdef TI_WITH_CUDA
namespace {

CUaddress_mode cuda_address_mode(ImageAddressMode mode) {
  switch (mode) {
    case ImageAddressMode::repeat:
      return CU_TR_ADDRESS_MODE_WRAP;
    case ImageAddressMode::mirrored_repeat:
      return CU_TR_ADDRESS_MODE_MIRROR;
    case ImageAddressMode::clamp_to_edge:
      return CU_TR_ADDRESS_MODE_CLAMP;
  }
  TI_ERROR("Unsupported CUDA texture address mode");
}

CUfilter_mode cuda_filter_mode(ImageFilter filter) {
  switch (filter) {
    case ImageFilter::nearest:
      return CU_TR_FILTER_MODE_POINT;
    case ImageFilter::linear:
      return CU_TR_FILTER_MODE_LINEAR;
  }
  TI_ERROR("Unsupported CUDA texture filter mode");
}

bool cuda_sampled_format_supported(BufferFormat format) {
  switch (format) {
    case BufferFormat::r8:
    case BufferFormat::rg8:
    case BufferFormat::rgba8:
    case BufferFormat::r16:
    case BufferFormat::rg16:
    case BufferFormat::rgba16:
    case BufferFormat::r16f:
    case BufferFormat::rg16f:
    case BufferFormat::rgba16f:
    case BufferFormat::r32f:
    case BufferFormat::rg32f:
    case BufferFormat::rgba32f:
      return true;
    default:
      return false;
  }
}

CUarray_format cuda_array_format(DataType type) {
  if (type == PrimitiveType::u8)
    return CU_AD_FORMAT_UNSIGNED_INT8;
  if (type == PrimitiveType::u16)
    return CU_AD_FORMAT_UNSIGNED_INT16;
  if (type == PrimitiveType::f16)
    return CU_AD_FORMAT_HALF;
  if (type == PrimitiveType::f32)
    return CU_AD_FORMAT_FLOAT;
  TI_ERROR("Unsupported CUDA sampled texture channel type {}",
           type.to_string());
}

}  // namespace
#endif

bool cuda_rw_texture_supported(const ImageParams &params) {
#ifdef TI_WITH_CUDA
  const bool volume = params.dimension == ImageDimension::d3D;
  if ((!volume && params.dimension != ImageDimension::d2D) ||
      params.mip_levels != 1 || (params.format != BufferFormat::r32f &&
                                 params.format != BufferFormat::rgba32f))
    return false;
  auto &driver = CUDADriver::get_instance();
  if (driver.get_provider() != CUDADriverProvider::nvidia_cuda ||
      !driver.surf_object_create.available() ||
      !driver.surf_object_destroy.available())
    return false;
  // CU_DEVICE_ATTRIBUTE_MAXIMUM_SURFACE{2D,3D}_{WIDTH,HEIGHT,DEPTH}.
  // These limits can be smaller than the sampled array limits. The
  // contiguous logical axis is physical X, addressed in signed bytes.
  constexpr uint32_t kWidth2D = 56, kHeight2D = 57;
  constexpr uint32_t kWidth3D = 58, kHeight3D = 59, kDepth3D = 60;
  const auto device = CUDAContext::get_instance().get_device();
  const auto fits = [&](uint32_t extent, uint32_t attribute) {
    int limit = 0;
    driver.device_get_attribute(&limit, attribute, device);
    return extent && limit > 0 && extent <= uint32_t(limit);
  };
  const auto width = volume ? params.z : params.y;
  const uint32_t bytes = params.format == BufferFormat::r32f ? 4 : 16;
  if (!width || width - 1 > std::numeric_limits<int32_t>::max() / bytes)
    return false;
  return volume ? fits(width, kWidth3D) && fits(params.y, kHeight3D) &&
                      fits(params.x, kDepth3D)
                : fits(width, kWidth2D) && fits(params.x, kHeight2D);
#else
  return false;
#endif
}

CudaTextureStorage::CudaTextureStorage(const ImageParams &params) {
#ifdef TI_WITH_CUDA
  const auto &sampler = params.sampler_config;
  TI_ERROR_IF(params.dimension != ImageDimension::d1D &&
                  params.dimension != ImageDimension::d2D &&
                  params.dimension != ImageDimension::d3D,
              "CUDA texture dimensionality is invalid");
  TI_ERROR_IF(!params.x || !params.y || !params.z ||
                  (params.dimension == ImageDimension::d1D && params.y != 1) ||
                  (params.dimension != ImageDimension::d3D && params.z != 1),
              "CUDA texture extents must be positive with unit inactive axes");
  validate_mip_chain(params);
  const bool multi = params.mip_levels > 1;
  TI_ERROR_IF(multi && params.dimension != ImageDimension::d2D,
              "CUDA mip chains require a 2D sampled image");
  TI_ERROR_IF(!multi && sampler.has_extended_sampling(),
              "Single-level CUDA textures require basic sampler state");
  TI_ERROR_IF(sampler.lod_bias != 0 ||
                  sampler.reduction_mode != 0 || sampler.compare_op != -1,
              "CUDA mip chains do not support LOD bias, "
              "reduction or comparison samplers");
  const float ratio = sampler.max_anisotropy;
  TI_ERROR_IF(!std::isfinite(ratio) || ratio < 1 || ratio > 16 ||
                  std::trunc(ratio) != ratio,
              "CUDA max_anisotropy must be an integer in [1, 16]");
  TI_ERROR_IF(ratio > 1 && (sampler.min_filter != ImageFilter::linear ||
                           sampler.mag_filter != ImageFilter::linear),
              "CUDA anisotropy requires linear min and mag filters");
  TI_ERROR_IF(!std::isfinite(sampler.min_lod) ||
                  !std::isfinite(sampler.max_lod) || sampler.min_lod < 0 ||
                  (sampler.max_lod != -1 && sampler.max_lod < sampler.min_lod),
              "CUDA LOD clamps require finite 0 <= min_lod <= max_lod");
  TI_ERROR_IF(params.export_sharing,
              "CUDA sampled texture storage does not export shared images");
  TI_ERROR_IF(!cuda_sampled_format_supported(params.format),
              "CUDA sampled textures do not support BufferFormat {} under "
              "the vec4-f32 sampling contract",
              static_cast<int>(params.format));
  TI_ERROR_IF(sampler.min_filter != sampler.mag_filter,
              "CUDA sampled textures require matching min and mag filters");
  const auto [type, channels] = buffer_format2type_channels(params.format);
  texel_bytes_ = std::size_t(data_type_size(type)) * channels;
  logical_bytes_ = image_logical_bytes(params);
  physical_extent_ =
      params.dimension == ImageDimension::d1D
          ? std::array<std::size_t, 3>{params.x, 1, 1}
      : params.dimension == ImageDimension::d2D
          ? std::array<std::size_t, 3>{params.y, params.x, 1}
          : std::array<std::size_t, 3>{params.z, params.y, params.x};
  auto &driver = CUDADriver::get_instance();
  TI_ERROR_IF(driver.get_provider() != CUDADriverProvider::nvidia_cuda,
              "CUDA texture resources require the NVIDIA CUDA Driver provider");
  TI_ERROR_IF(ratio > 1 && !driver.tex_object_get_texture_desc.available(),
              "CUDA anisotropy requires cuTexObjectGetTextureDesc");
  TI_ERROR_IF(!driver.array_3d_create.available() ||
                  !driver.array_destroy.available() ||
                  !driver.tex_object_create.available() ||
                  !driver.tex_object_destroy.available() ||
                  !driver.memcpy_3d.available(),
              "CUDA texture resources require array, texture-object, and "
              "3D-copy Driver API symbols");
  TI_ERROR_IF(multi && (!driver.mipmapped_array_create.available() ||
                        !driver.mipmapped_array_get_level.available() ||
                        !driver.mipmapped_array_destroy.available()),
              "CUDA mip chains require mipmapped array Driver API symbols");
  if (multi) {
    // CU_DEVICE_ATTRIBUTE_MAXIMUM_TEXTURE2D_MIPMAPPED_{WIDTH,HEIGHT}.
    // Query the physical axes before allocation, also on driver-only builds.
    constexpr uint32_t kMipWidth = 73, kMipHeight = 74;
    const auto device = CUDAContext::get_instance().get_device();
    int width = 0, height = 0;
    driver.device_get_attribute(&width, kMipWidth, device);
    driver.device_get_attribute(&height, kMipHeight, device);
    TI_ERROR_IF(width <= 0 || height <= 0 ||
                    physical_extent_[0] > std::size_t(width) ||
                    physical_extent_[1] > std::size_t(height),
                "CUDA mip chain exceeds the device limit for logical "
                "dimensions ({}, {})", height, width);
  }
  CUDA_ARRAY3D_DESCRIPTOR array_desc{};
  array_desc.Width = physical_extent_[0];
  array_desc.Height =
      params.dimension == ImageDimension::d1D ? 0 : physical_extent_[1];
  array_desc.Depth =
      params.dimension == ImageDimension::d3D ? physical_extent_[2] : 0;
  array_desc.Format = cuda_array_format(type);
  array_desc.NumChannels = channels;
  const bool writable = bool(params.usage & ImageAllocUsage::Storage);
  if (writable) {
    TI_ERROR_IF(!cuda_rw_texture_supported(params),
                "CUDA RWTexture requires a supported single-level 2D/3D r32f or rgba32f array");
    array_desc.Flags |= CUDA_ARRAY3D_SURFACE_LDST;
  }
  CUDA_TEXTURE_DESC texture_desc{};
  texture_desc.addressMode[0] = cuda_address_mode(sampler.address_mode_u);
  texture_desc.addressMode[1] = cuda_address_mode(sampler.address_mode_v);
  texture_desc.addressMode[2] = cuda_address_mode(sampler.address_mode_w);
  texture_desc.filterMode = cuda_filter_mode(sampler.min_filter);
  texture_desc.flags = CU_TRSF_NORMALIZED_COORDINATES;
  texture_desc.maxAnisotropy = static_cast<unsigned int>(ratio);
  texture_desc.mipmapFilterMode = cuda_filter_mode(sampler.mip_filter);
  const float last = float(params.mip_levels - 1);
  texture_desc.minMipmapLevelClamp = std::min(last, sampler.min_lod);
  texture_desc.maxMipmapLevelClamp =
      sampler.max_lod < 0 ? last : std::min(last, sampler.max_lod);
  levels_.resize(params.mip_levels);
  auto guard = CUDAContext::get_instance().get_guard();
  try {
    CUDA_RESOURCE_DESC resource_desc{};
    if (multi) {
      CUmipmappedArray chain = nullptr;
      driver.mipmapped_array_create(&chain, &array_desc, params.mip_levels);
      mipmapped_array_ = chain;
      resource_desc.resType = CU_RESOURCE_TYPE_MIPMAPPED_ARRAY;
      resource_desc.res.mipmap.hMipmappedArray = chain;
      // Resolve views before any stream capture. Only the parent owns them.
      for (uint32_t i = 0; i < params.mip_levels; ++i) {
        CUarray level = nullptr;
        driver.mipmapped_array_get_level(&level, chain, i);
        levels_[i] = level;
      }
    } else {
      CUarray array = nullptr;
      driver.array_3d_create(&array, &array_desc);
      levels_[0] = array_ = array;
      resource_desc.resType = CU_RESOURCE_TYPE_ARRAY;
      resource_desc.res.array.hArray = array;
      if (writable)
        driver.surf_object_create(&surface_object_, &resource_desc);
    }
    driver.tex_object_create(&sampled_object_, &resource_desc, &texture_desc,
                             nullptr);
    if (ratio > 1) {
      CUDA_TEXTURE_DESC actual{};
      driver.tex_object_get_texture_desc(&actual, sampled_object_);
      TI_ERROR_IF(actual.maxAnisotropy != texture_desc.maxAnisotropy ||
                      actual.filterMode != texture_desc.filterMode ||
                      actual.mipmapFilterMode != texture_desc.mipmapFilterMode,
                  "CUDA driver did not retain the requested anisotropic sampler");
    }
    if (multi || sampler.min_filter != ImageFilter::nearest) {
      // fetch must also bypass interpolation with adjacent nonfinite texels.
      texture_desc.filterMode = CU_TR_FILTER_MODE_POINT;
      texture_desc.maxAnisotropy = 1;
      texture_desc.mipmapFilterMode = CU_TR_FILTER_MODE_POINT;
      texture_desc.minMipmapLevelClamp = 0;
      texture_desc.maxMipmapLevelClamp = last;
      driver.tex_object_create(&fetch_object_, &resource_desc, &texture_desc,
                               nullptr);
    }
  } catch (...) {
    release();
    throw;
  }
#else
  TI_ERROR("CUDA texture storage requires a CUDA-enabled runtime");
#endif
}

void CudaTextureStorage::upload_device(std::uint64_t source, uint32_t level) {
  upload(source, nullptr, false, level);
  uploaded_levels_ |= uint32_t{1} << level;
}

bool CudaTextureStorage::has_complete_managed_uploads() const {
  return has_managed_prefix(uint32_t(levels_.size()));
}

bool CudaTextureStorage::has_managed_prefix(uint32_t count) const {
  if (count > levels_.size() || count > 32)
    return false;
  const auto mask = (uint64_t{1} << count) - 1;
  return (uploaded_levels_.load() & mask) == mask;
}

void CudaTextureStorage::upload_managed_async(std::uint64_t source,
                                              uint32_t level) {
  // Only live, ordered Program submissions publish managed uploads. Capturing
  // a copy into a graph or preparing a native plan cannot initialize an image.
  upload_device_async(source, nullptr, level);
  uploaded_levels_ |= uint32_t{1} << level;
}

void CudaTextureStorage::upload_region_async(std::uint64_t source,
                                             void *stream,
                                             uint32_t level,
                                             uint32_t x,
                                             uint32_t y,
                                             uint32_t width,
                                             uint32_t height) {
  const std::array<uint32_t, 4> region{x, y, width, height};
  upload(source, stream, true, level, &region);
}

void CudaTextureStorage::upload_device_async(std::uint64_t source,
                                             void *stream,
                                             uint32_t level) {
  upload(source, stream, true, level);
}

void CudaTextureStorage::upload(std::uint64_t source,
                                void *stream,
                                bool asynchronous,
                                uint32_t level,
                                const std::array<uint32_t, 4> *region) {
#ifdef TI_WITH_CUDA
  TI_ERROR_IF(!source, "CUDA texture upload source is null");
  TI_ERROR_IF(level >= levels_.size(), "CUDA mip level outside allocated chain");
  auto extent = [&](int axis) {
    return std::max<std::size_t>(1, physical_extent_[axis] >> level);
  };
  CUDA_MEMCPY3D copy{};
  copy.srcMemoryType = ::CU_MEMORYTYPE_DEVICE;
  copy.srcDevice = reinterpret_cast<CUdeviceptr>(source);
  copy.srcPitch = extent(0) * texel_bytes_;
  copy.srcHeight = extent(1);
  copy.dstMemoryType = ::CU_MEMORYTYPE_ARRAY;
  copy.dstArray = static_cast<CUarray>(levels_[level]);
  copy.WidthInBytes = copy.srcPitch;
  copy.Height = extent(1);
  copy.Depth = extent(2);
  if (region) {
    // The contiguous axis of a CUDA ndarray of shape (width, height)
    // is logical y. The physical array was allocated with reversed axes.
    const auto [x, y, width, height] = *region;
    TI_ERROR_IF(!width || !height || x >= extent(1) || y >= extent(0) ||
                    width > extent(1) - x || height > extent(0) - y ||
                    extent(2) != 1,
                "CUDA image update exceeds the target mip");
    copy.dstXInBytes = y * texel_bytes_;
    copy.dstY = x;
    copy.WidthInBytes = copy.srcPitch = height * texel_bytes_;
    copy.Height = copy.srcHeight = width;
  }
  auto guard = CUDAContext::get_instance().get_guard();
  auto &driver = CUDADriver::get_instance();
  TI_ERROR_IF(asynchronous && !driver.memcpy_3d_async.available(),
              "CUDA asynchronous texture upload requires cuMemcpy3DAsync");
  if (asynchronous)
    driver.memcpy_3d_async(&copy, stream);
  else
    driver.memcpy_3d(&copy);
#else
  TI_ERROR("CUDA texture upload requires a CUDA-enabled runtime");
#endif
}

CudaTextureStorage::~CudaTextureStorage() {
#ifdef TI_WITH_CUDA
  auto guard = CUDAContext::get_instance().get_guard();
  release();
#endif
}

void CudaTextureStorage::release() noexcept {
#ifdef TI_WITH_CUDA
  auto &driver = CUDADriver::get_instance();
  if (surface_object_)
    driver.surf_object_destroy.call_with_warning(surface_object_);
  if (fetch_object_)
    driver.tex_object_destroy.call_with_warning(fetch_object_);
  if (sampled_object_ && driver.tex_object_destroy.available())
    driver.tex_object_destroy.call_with_warning(sampled_object_);
  if (mipmapped_array_)
    driver.mipmapped_array_destroy.call_with_warning(
        static_cast<CUmipmappedArray>(mipmapped_array_));
  if (array_ && driver.array_destroy.available())
    driver.array_destroy.call_with_warning(static_cast<CUarray>(array_));
#endif
}

}  // namespace taichi::lang
