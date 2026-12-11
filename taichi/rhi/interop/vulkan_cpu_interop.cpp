#include "taichi/rhi/interop/vulkan_cpu_interop.h"
#include "taichi/rhi/device.h"
#include "taichi/rhi/host_transfer.h"

#if TI_WITH_VULKAN
#include "taichi/rhi/vulkan/vulkan_device.h"
#endif  // TI_WITH_VULKAN

namespace taichi::lang {

#if TI_WITH_VULKAN && defined(TI_WITH_LLVM)

using namespace taichi::lang::vulkan;
namespace {
void copy_into_host_visible_vulkan(DevicePtr dst, DevicePtr src, size_t size) {
  auto &device = static_cast<VulkanDevice &>(*dst.device);
  void *mapped = nullptr;
  HostTransferResult mapping;
  mapping.status = device.map_range(dst, size, &mapped, &mapping.cause);
  mapping.check("Mapping Vulkan destination for a CPU copy");
  const auto transfer = readback_data(*src.device, &src, &mapped, &size);
  device.unmap(dst);
  transfer.check("Reading CPU source into Vulkan memory");
}
}  // namespace

void memcpy_cpu_to_vulkan(DevicePtr dst, DevicePtr src, uint64_t size) {
  copy_into_host_visible_vulkan(dst, src, size);
}

void memcpy_cpu_to_vulkan_via_staging(DevicePtr dst,
                                      DevicePtr staging,
                                      DevicePtr src,
                                      uint64_t size) {
  copy_into_host_visible_vulkan(staging, src, size);
  auto stream = dst.device->get_compute_stream();
  auto cmd_list = create_command_list_checked(
      *stream, "recording CPU to Vulkan staging copy");
  cmd_list->buffer_copy(dst, staging, size);
  stream->submit_synced(cmd_list.get());
}

#else
void memcpy_cpu_to_vulkan(DevicePtr dst, DevicePtr src, uint64_t size) {
  TI_NOT_IMPLEMENTED;
}
void memcpy_cpu_to_vulkan_via_staging(DevicePtr dst,
                                      DevicePtr stagin,
                                      DevicePtr src,
                                      uint64_t size) {
  TI_NOT_IMPLEMENTED;
}
#endif  // TI_WITH_VULKAN

}  // namespace taichi::lang
