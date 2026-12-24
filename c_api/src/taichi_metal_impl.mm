#ifdef TI_WITH_METAL
#include "taichi_metal_impl.h"
#include "taichi/rhi/metal/metal_device.h"
#include "taichi/runtime/gfx/runtime.h"

namespace capi {

MetalRuntime::MetalRuntime()
    : MetalRuntime(std::unique_ptr<taichi::lang::metal::MetalDevice>(
          taichi::lang::metal::MetalDevice::create())) {}

MetalRuntime::MetalRuntime(
    std::unique_ptr<taichi::lang::metal::MetalDevice> &&mtl_device)
    : GfxRuntime(taichi::Arch::metal), mtl_device_(std::move(mtl_device)),
      gfx_runtime_(taichi::lang::gfx::GfxRuntime::Params{mtl_device_.get()}) {}

taichi::lang::Device &MetalRuntime::get() {
  return static_cast<taichi::lang::Device &>(*mtl_device_);
}
taichi::lang::gfx::GfxRuntime &MetalRuntime::get_gfx_runtime() {
  return gfx_runtime_;
}

taichi::lang::metal::MetalDevice &MetalRuntime::get_mtl() {
  return *mtl_device_;
}

TiImage MetalRuntime::allocate_image(const taichi::lang::ImageParams &params) {
  taichi::lang::DeviceAllocation devalloc =
      get_gfx_runtime().create_image(params);
  const auto storage = (uint64_t)get_mtl().get_image(devalloc.alloc_id).mtl_texture();
  return register_image({devalloc, ImageOwner::runtime,
                         {params.x, params.y, params.z, 1}, params.mip_levels,
                         static_cast<TiFormat>(params.format), storage});
}

} // namespace capi

// -----------------------------------------------------------------------------

inline capi::MetalRuntime &ti_runtime2mtl_runtime(TiRuntime runtime) {
  Runtime *runtime2 = (Runtime *)runtime;
  if (runtime2->arch != taichi::Arch::metal)
    throw CApiCallError(TI_ERROR_INVALID_INTEROP, "Expected Metal runtime");
  return *runtime2->as_mtl();
}

TiRuntime
ti_import_metal_runtime(const TiMetalRuntimeInteropInfo *interop_info) {
  TiRuntime out = TI_NULL_HANDLE;
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL_RV(interop_info);
  auto mtl_device = std::make_unique<taichi::lang::metal::MetalDevice>(
      (MTLDevice_id)interop_info->device);
  out = (TiRuntime) new capi::MetalRuntime(std::move(mtl_device));
  TI_CAPI_TRY_CATCH_END();
  return out;
}

void ti_export_metal_runtime(TiRuntime runtime,
                             TiMetalRuntimeInteropInfo *interop_info) {
  TI_CAPI_TRY_CATCH_BEGIN()
  TI_CAPI_ARGUMENT_NULL(runtime);
  TI_CAPI_ARGUMENT_NULL(interop_info);
  capi::MetalRuntime &runtime2 = ti_runtime2mtl_runtime(runtime);
  interop_info->bundle = TI_NULL_HANDLE;
  interop_info->device = (TiMtlDevice)runtime2.get_mtl().mtl_device();
  TI_CAPI_TRY_CATCH_END()
}

TiMemory ti_import_metal_memory(TiRuntime runtime,
                                const TiMetalMemoryInteropInfo *interop_info) {
  TiMemory out = TI_NULL_HANDLE;
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL_RV(runtime);
  TI_CAPI_ARGUMENT_NULL_RV(interop_info);
  capi::MetalRuntime &runtime2 = ti_runtime2mtl_runtime(runtime);
  taichi::lang::DeviceAllocation devalloc =
      runtime2.get_mtl().import_mtl_buffer((MTLBuffer_id)interop_info->buffer);
  out = devalloc2devmem(runtime2, devalloc);
  TI_CAPI_TRY_CATCH_END();
  return out;
}

void ti_export_metal_memory(TiRuntime runtime, TiMemory memory,
                            TiMetalMemoryInteropInfo *interop_info) {
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL(runtime);
  TI_CAPI_ARGUMENT_NULL(memory);
  TI_CAPI_ARGUMENT_NULL(interop_info);
  capi::MetalRuntime &runtime2 = ti_runtime2mtl_runtime(runtime);
  taichi::lang::DeviceAllocation devalloc = devmem2devalloc(runtime2, memory);
  taichi::lang::metal::MetalMemory &memory =
      runtime2.get_mtl().get_memory(devalloc.alloc_id);
  interop_info->buffer = (TiMtlBuffer)memory.mtl_buffer();
  TI_CAPI_TRY_CATCH_END();
}

TiImage ti_import_metal_image(TiRuntime runtime,
                              const TiMetalImageInteropInfo *interop_info) {
  TiImage out = TI_NULL_HANDLE;
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL_RV(runtime);
  TI_CAPI_ARGUMENT_NULL_RV(interop_info);
  capi::MetalRuntime &runtime2 = ti_runtime2mtl_runtime(runtime);
  TI_CAPI_ARGUMENT_NULL_RV(interop_info->texture);
  std::lock_guard<std::recursive_mutex> lock(runtime2.submission_mutex());
  auto texture = (MTLTexture_id)interop_info->texture;
  TI_CAPI_INVALID_ARGUMENT_RV(texture.device != runtime2.get_mtl().mtl_device());
  TI_CAPI_NOT_SUPPORTED_IF_RV(texture.sampleCount != 1 || texture.parentTexture ||
      texture.textureType == MTLTextureTypeCube || texture.textureType == MTLTextureTypeCubeArray);
  auto format = taichi::lang::metal::mtl2format(texture.pixelFormat);
  TI_CAPI_NOT_SUPPORTED_IF_RV(format == taichi::lang::BufferFormat::unknown);
  auto allocation = runtime2.get_mtl().import_mtl_texture(texture);
  try {
    runtime2.track_image(allocation, taichi::lang::ImageLayout::undefined);
  } catch (...) {
    runtime2.get_mtl().destroy_image(allocation);
    throw;
  }
  out = runtime2.register_image({
      allocation, Runtime::ImageOwner::imported,
      {uint32_t(texture.width), uint32_t(texture.height), uint32_t(texture.depth),
       uint32_t(texture.arrayLength)}, uint32_t(texture.mipmapLevelCount),
      static_cast<TiFormat>(format), (uint64_t)texture});
  TI_CAPI_TRY_CATCH_END();
  return out;
}

TI_DLL_EXPORT void TI_API_CALL ti_export_metal_image(
    TiRuntime runtime, TiImage image, TiMetalImageInteropInfo *interop_info) {
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL(runtime);
  TI_CAPI_ARGUMENT_NULL(image);
  TI_CAPI_ARGUMENT_NULL(interop_info);
  capi::MetalRuntime &runtime2 = ti_runtime2mtl_runtime(runtime);
  std::lock_guard<std::recursive_mutex> lock(runtime2.submission_mutex());
  taichi::lang::DeviceAllocation devalloc = devimg2devalloc(runtime2, image);
  taichi::lang::metal::MetalImage &metal_image =
      runtime2.get_mtl().get_image(devalloc.alloc_id);
  interop_info->texture = (TiMtlTexture)metal_image.mtl_texture();
  TI_CAPI_TRY_CATCH_END();
}

#endif // TI_WITH_METAL
