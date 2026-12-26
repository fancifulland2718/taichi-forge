#include "taichi/program/program.h"
#include "taichi/program/storage_view.h"
#include "taichi/runtime/image_transfer.h"

#include <array>

#if defined(TI_WITH_VULKAN)
#include "taichi/rhi/vulkan/vulkan_device.h"

namespace taichi::lang {
namespace {

bool is_depth_format(BufferFormat format) {
  return format == BufferFormat::depth16 ||
         format == BufferFormat::depth24stencil8 ||
         format == BufferFormat::depth32f;
}

std::array<std::uint32_t, 3> checked_image_coordinates(
    const std::vector<int> &values,
    const char *name,
    bool require_positive) {
  TI_ERROR_IF(values.size() != 3,
              "Vulkan image {} must have exactly three components.", name);
  std::array<std::uint32_t, 3> result{};
  for (std::size_t axis = 0; axis < values.size(); ++axis) {
    TI_ERROR_IF(values[axis] < 0 || (require_positive && values[axis] == 0),
                "Vulkan image {} components must be {}.", name,
                require_positive ? "positive" : "nonnegative");
    result[axis] = static_cast<std::uint32_t>(values[axis]);
  }
  return result;
}

void validate_color_texture(Program *program,
                            Texture *texture,
                            const char *name) {
  TI_ERROR_IF(texture == nullptr, "Vulkan image {} is null.", name);
  TI_ERROR_IF(texture->owning_program() != program,
              "Vulkan image {} must belong to the active runtime.", name);
  TI_ERROR_IF(is_depth_format(texture->get_buffer_format()),
              "Vulkan image transfers currently support color formats only.");
}

void validate_texture_region(Texture *texture,
                             const std::array<std::uint32_t, 3> &offset,
                             const std::array<std::uint32_t, 3> &extent,
                             std::uint32_t mip_level,
                             std::uint32_t base_layer,
                             std::uint32_t layer_count,
                             const char *name) {
  const auto size = texture->get_size();
  validate_image_transfer_region(
      {uint32_t(size[0]), uint32_t(size[1]), uint32_t(size[2])},
      uint32_t(texture->get_mip_levels()), offset, extent, mip_level,
      base_layer, layer_count, name);
}

std::size_t texture_texel_bytes(Texture *texture) {
  const auto [type, channels] =
      buffer_format2type_channels(texture->get_buffer_format());
  return static_cast<std::size_t>(data_type_size(type)) * channels;
}

// Destination first, source last. The transfer regions select distinct mip
// subresources. For one allocation use a single GENERAL layout (including
// transfer reads and writes) instead of transitioning the whole image twice
// to conflicting layouts. The normal shader-read boundary remains unchanged.
std::vector<ComputeOpImageRef> transfer_images(DeviceAllocation destination,
                                              DeviceAllocation source,
                                              std::uint32_t destination_mip,
                                              std::uint32_t source_mip) {
  if (destination == source) {
    TI_ERROR_IF(destination_mip == source_mip,
                "Vulkan image transfer source and destination must not alias "
                "the same mip level.");
    return {{destination, ImageLayout::shader_read_write,
             ImageLayout::shader_read}};
  }
  return {{destination, ImageLayout::transfer_dst, ImageLayout::shader_read},
          {source, ImageLayout::transfer_src, ImageLayout::shader_read}};
}

BufferImageCopyParams make_buffer_image_params(
    std::uint32_t buffer_row_length,
    std::uint32_t buffer_image_height,
    const std::array<std::uint32_t, 3> &offset,
    const std::array<std::uint32_t, 3> &extent,
    std::uint32_t mip_level,
    std::uint32_t base_layer,
    std::uint32_t layer_count) {
  BufferImageCopyParams params{};
  params.buffer_row_length = buffer_row_length;
  params.buffer_image_height = buffer_image_height;
  params.image_mip_level = mip_level;
  params.image_offset = {offset[0], offset[1], offset[2]};
  params.image_extent = {extent[0], extent[1], extent[2]};
  params.image_base_layer = base_layer;
  params.image_layer_count = layer_count;
  return params;
}

}  // namespace

void Program::vulkan_copy_texture(Texture *destination, Texture *source) {
  TI_ERROR_IF(source == nullptr || destination == nullptr,
              "Vulkan texture copy received a null Texture.");
  const auto extent = source->get_size();
  TI_ERROR_IF(destination->get_size() != extent,
              "Vulkan texture copy requires identical source and destination "
              "extents.");
  vulkan_copy_texture_region(destination, source, {0, 0, 0}, {0, 0, 0},
                             {extent[0], extent[1], extent[2]}, 0, 0, 0, 0,
                             1);
}

void Program::vulkan_copy_texture_region(
    Texture *destination,
    Texture *source,
    std::vector<int> source_offset_values,
    std::vector<int> destination_offset_values,
    std::vector<int> extent_values,
    std::uint32_t source_mip_level,
    std::uint32_t destination_mip_level,
    std::uint32_t source_base_layer,
    std::uint32_t destination_base_layer,
    std::uint32_t layer_count) {
  auto submission_guard = acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::vulkan || !program_impl_,
              "Vulkan texture copy requires the Vulkan backend.");
  validate_color_texture(this, source, "copy source");
  validate_color_texture(this, destination, "copy destination");
  TI_ERROR_IF(destination->get_buffer_format() != source->get_buffer_format(),
              "Vulkan texture copy requires identical source and destination "
              "formats.");
  const auto source_offset = checked_image_coordinates(
      source_offset_values, "source offset", false);
  const auto destination_offset = checked_image_coordinates(
      destination_offset_values, "destination offset", false);
  const auto extent =
      checked_image_coordinates(extent_values, "copy extent", true);
  validate_texture_region(source, source_offset, extent, source_mip_level,
                          source_base_layer, layer_count, "copy source");
  validate_texture_region(destination, destination_offset, extent,
                          destination_mip_level, destination_base_layer,
                          layer_count, "copy destination");

  auto leases = acquire_texture_leases({destination, source});
  const DeviceAllocation destination_allocation =
      destination->get_device_allocation();
  const DeviceAllocation source_allocation = source->get_device_allocation();
  ImageCopyParams params{};
  params.width = extent[0];
  params.height = extent[1];
  params.depth = extent[2];
  params.source_offset = {static_cast<std::int32_t>(source_offset[0]),
                          static_cast<std::int32_t>(source_offset[1]),
                          static_cast<std::int32_t>(source_offset[2])};
  params.destination_offset = {
      static_cast<std::int32_t>(destination_offset[0]),
      static_cast<std::int32_t>(destination_offset[1]),
      static_cast<std::int32_t>(destination_offset[2])};
  params.source_mip_level = source_mip_level;
  params.destination_mip_level = destination_mip_level;
  params.source_base_layer = source_base_layer;
  params.destination_base_layer = destination_base_layer;
  params.layer_count = layer_count;
  const auto images = transfer_images(destination_allocation, source_allocation,
                                      destination_mip_level, source_mip_level);
  enqueue_compute_op_lambda(
      [destination_allocation, source_allocation,
       dst = images.front().initial_layout, src = images.back().initial_layout,
       params](Device *, CommandList *commands) {
        commands->copy_image(destination_allocation, source_allocation,
                             dst, src, params);
      },
      images);
  mark_runtime_submission_pending();
  pin_texture_launch_leases(leases);
}

void Program::vulkan_copy_ndarray_to_texture(
    Texture *destination,
    Ndarray *source,
    std::size_t buffer_offset,
    std::uint32_t buffer_row_length,
    std::uint32_t buffer_image_height,
    std::vector<int> image_offset_values,
    std::vector<int> image_extent_values,
    std::uint32_t image_mip_level,
    std::uint32_t image_base_layer,
    std::uint32_t image_layer_count) {
  TI_ERROR_IF(source == nullptr || source->owning_program() != this,
              "Vulkan buffer-copy source must be an active-runtime ndarray.");
  const auto description = storage::describe_ndarray_storage(*source);
  TI_ERROR_IF(!description, "Vulkan image source requires dense storage.");
  execute_vulkan_buffer_image_copy(prepare_vulkan_buffer_image_copy(
      destination, *description.descriptor, true, buffer_offset, buffer_row_length,
      buffer_image_height, std::move(image_offset_values),
      std::move(image_extent_values), image_mip_level, image_base_layer,
      image_layer_count));
}

void Program::vulkan_copy_texture_to_ndarray(
    Ndarray *destination,
    Texture *source,
    std::size_t buffer_offset,
    std::uint32_t buffer_row_length,
    std::uint32_t buffer_image_height,
    std::vector<int> image_offset_values,
    std::vector<int> image_extent_values,
    std::uint32_t image_mip_level,
    std::uint32_t image_base_layer,
    std::uint32_t image_layer_count) {
  TI_ERROR_IF(destination == nullptr || destination->owning_program() != this,
              "Vulkan buffer-copy destination must be an active-runtime "
              "ndarray.");
  const auto description = storage::describe_ndarray_storage(*destination);
  TI_ERROR_IF(!description, "Vulkan image destination requires dense storage.");
  execute_vulkan_buffer_image_copy(prepare_vulkan_buffer_image_copy(
      source, *description.descriptor, false, buffer_offset, buffer_row_length,
      buffer_image_height, std::move(image_offset_values),
      std::move(image_extent_values), image_mip_level, image_base_layer,
      image_layer_count));
}

PreparedVulkanBufferImageCopy Program::prepare_vulkan_buffer_image_copy(
    Texture *texture,
    const storage::DenseStorageDescriptor &buffer,
    bool to_image,
    std::size_t buffer_offset,
    std::uint32_t buffer_row_length,
    std::uint32_t buffer_image_height,
    std::vector<int> image_offset_values,
    std::vector<int> image_extent_values,
    std::uint32_t image_mip_level,
    std::uint32_t image_base_layer,
    std::uint32_t image_layer_count) {
  // Resolve storage before taking the texture submission gate, keeping the
  // existing lifecycle -> submission lock order for dense SNode owners.
  auto storage = prepare_native_storage({&buffer}, {!to_image});
  auto submission_guard = acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::vulkan || !program_impl_,
              "Vulkan buffer-image copy requires the Vulkan backend.");
  TI_ERROR_IF(!texture || texture->owning_program() != this,
              "Vulkan buffer-copy image must belong to the active runtime.");
  TI_ERROR_IF(texture->get_buffer_format() == BufferFormat::depth24stencil8,
              "Packed depth/stencil transfers require separate aspect inputs.");
  const auto image_offset = checked_image_coordinates(
      image_offset_values, "buffer-copy image offset", false);
  const auto image_extent = checked_image_coordinates(
      image_extent_values, "buffer-copy image extent", true);
  validate_texture_region(texture, image_offset, image_extent, image_mip_level,
                          image_base_layer, image_layer_count,
                          "buffer-copy image");
  const auto texel_bytes = texture_texel_bytes(texture);
  const std::size_t required_bytes = required_buffer_image_bytes(
      buffer_offset, buffer_row_length, buffer_image_height, image_extent,
      texel_bytes);
  const auto binding = storage->binding(0);
  TI_ERROR_IF(required_bytes > binding.bytes,
              "Vulkan buffer-image dense storage is too small for "
              "the declared layout and region.");
  validate_buffer_image_alignment(binding.pointer.offset + buffer_offset,
                                   texel_bytes,
                                   is_depth_format(texture->get_buffer_format()));
  PreparedVulkanBufferImageCopy packet;
  packet.storage = std::move(storage);
  packet.texture_handle = texture->runtime_resource_handle();
  packet.image = texture->get_device_allocation();
  packet.buffer = binding.pointer;
  packet.buffer.offset += buffer_offset;
  packet.to_image = to_image;
  packet.parameters = make_buffer_image_params(
      buffer_row_length, buffer_image_height, image_offset, image_extent,
      image_mip_level, image_base_layer, image_layer_count);
  if (is_depth_format(texture->get_buffer_format()))
    packet.parameters.image_aspect_flag = VK_IMAGE_ASPECT_DEPTH_BIT;
  return packet;
}

void Program::execute_vulkan_buffer_image_copy(
    const PreparedVulkanBufferImageCopy &packet) {
  with_prepared_native_storage(*packet.storage, [&] {
    const auto handle = packet.texture_handle;
    TI_ERROR_IF(handle.index >= texture_view_slots_.size(),
                "Prepared image transfer references a retired Texture.");
    const auto &slot = texture_view_slots_[handle.index];
    TI_ERROR_IF(slot.handle != handle || !slot.view,
                "Prepared image transfer references a retired Texture.");
    auto leases = acquire_texture_leases({slot.view});
    pin_texture_launch_leases(leases);
    const auto image = packet.image;
    const auto buffer = packet.buffer;
    const auto params = packet.parameters;
    const auto to_image = packet.to_image;
    const auto layout =
        to_image ? ImageLayout::transfer_dst : ImageLayout::transfer_src;
    auto copy = [image, buffer, params, to_image, layout](
                    Device *, CommandList *commands) {
      if (to_image) {
        commands->buffer_barrier(buffer);
        commands->buffer_to_image(image, buffer, layout, params);
      } else {
        commands->image_to_buffer(buffer, image, layout, params);
        commands->buffer_barrier(buffer);
      }
    };
    const std::vector<ComputeOpImageRef> refs{
        {image, layout, ImageLayout::shader_read}};
    if (params.image_aspect_flag == VK_IMAGE_ASPECT_DEPTH_BIT)
      enqueue_graphics_op_lambda(copy, refs);
    else
      enqueue_compute_op_lambda(copy, refs);
    mark_runtime_submission_pending();
    // The submission gate orders this upload before any later prepared pass.
    // A validated copy covering the full extent necessarily starts at zero.
    if (to_image && slot.view->get_mip_levels() > 1) {
      const auto level = params.image_mip_level;
      const auto full = slot.view->get_mip_size(level);
      const auto &extent = params.image_extent;
      if (level < 32 && extent.x == full[0] && extent.y == full[1] &&
          extent.z == full[2]) {
        auto *device = static_cast<vulkan::VulkanDevice *>(image.device);
        std::get<0>(device->get_vk_image(image))->uploaded_mips |= uint32_t{1} << level;
      }
    }
  });
}

void Program::vulkan_blit_texture(
    Texture *destination,
    Texture *source,
    std::vector<int> source_offset_values,
    std::vector<int> source_extent_values,
    std::vector<int> destination_offset_values,
    std::vector<int> destination_extent_values,
    std::uint32_t source_mip_level,
    std::uint32_t destination_mip_level,
    std::uint32_t source_base_layer,
    std::uint32_t destination_base_layer,
    std::uint32_t layer_count,
    bool linear_filter) {
  auto submission_guard = acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::vulkan || !program_impl_,
              "Vulkan image blit requires the Vulkan backend.");
  validate_color_texture(this, source, "blit source");
  validate_color_texture(this, destination, "blit destination");
  TI_ERROR_IF(source->get_buffer_format() != destination->get_buffer_format(),
              "Vulkan image blit currently requires identical formats.");
  const auto source_offset = checked_image_coordinates(
      source_offset_values, "blit source offset", false);
  const auto source_extent = checked_image_coordinates(
      source_extent_values, "blit source extent", true);
  const auto destination_offset = checked_image_coordinates(
      destination_offset_values, "blit destination offset", false);
  const auto destination_extent = checked_image_coordinates(
      destination_extent_values, "blit destination extent", true);
  validate_texture_region(source, source_offset, source_extent,
                          source_mip_level, source_base_layer, layer_count,
                          "blit source");
  validate_texture_region(destination, destination_offset, destination_extent,
                          destination_mip_level, destination_base_layer,
                          layer_count, "blit destination");
  auto *device = static_cast<vulkan::VulkanDevice *>(get_compute_device());
  TI_ERROR_IF(device == nullptr ||
                  !device->image_blit_supported(source->get_buffer_format(),
                                                destination->get_buffer_format(),
                                                linear_filter),
              "Vulkan image blit is unsupported for the selected format and "
              "filter.");

  auto leases = acquire_texture_leases({destination, source});
  const auto destination_allocation = destination->get_device_allocation();
  const auto source_allocation = source->get_device_allocation();
  ImageBlitParams params{};
  params.source.offset = {static_cast<std::int32_t>(source_offset[0]),
                          static_cast<std::int32_t>(source_offset[1]),
                          static_cast<std::int32_t>(source_offset[2])};
  params.source.extent = {source_extent[0], source_extent[1],
                          source_extent[2]};
  params.source.mip_level = source_mip_level;
  params.source.base_layer = source_base_layer;
  params.destination.offset = {
      static_cast<std::int32_t>(destination_offset[0]),
      static_cast<std::int32_t>(destination_offset[1]),
      static_cast<std::int32_t>(destination_offset[2])};
  params.destination.extent = {destination_extent[0], destination_extent[1],
                               destination_extent[2]};
  params.destination.mip_level = destination_mip_level;
  params.destination.base_layer = destination_base_layer;
  params.layer_count = layer_count;
  params.linear_filter = linear_filter;
  const auto images = transfer_images(destination_allocation, source_allocation,
                                      destination_mip_level, source_mip_level);
  enqueue_graphics_op_lambda(
      [destination_allocation, source_allocation,
       dst = images.front().initial_layout, src = images.back().initial_layout,
       params](GraphicsDevice *, CommandList *commands) {
        commands->blit_image(destination_allocation, source_allocation,
                             dst, src, params);
      },
      images);
  mark_runtime_submission_pending();
  pin_texture_launch_leases(leases);
}

std::size_t Program::debug_vulkan_image_sampler_cache_size() {
  TI_ERROR_IF(compile_config().arch != Arch::vulkan || !program_impl_,
              "Vulkan image sampler statistics require the Vulkan backend.");
  auto *device = static_cast<vulkan::VulkanDevice *>(get_compute_device());
  TI_ERROR_IF(device == nullptr, "Vulkan image sampler device is unavailable.");
  return device->image_sampler_cache_size();
}

}  // namespace taichi::lang

#else

namespace taichi::lang {

PreparedVulkanBufferImageCopy Program::prepare_vulkan_buffer_image_copy(
    Texture *, const storage::DenseStorageDescriptor &, bool, std::size_t,
    std::uint32_t, std::uint32_t, std::vector<int>, std::vector<int>,
    std::uint32_t, std::uint32_t, std::uint32_t) {
  TI_ERROR("Vulkan buffer-image copy is unavailable in this build.");
}

void Program::execute_vulkan_buffer_image_copy(
    const PreparedVulkanBufferImageCopy &) {
  TI_ERROR("Vulkan buffer-image copy is unavailable in this build.");
}

void Program::vulkan_copy_texture(Texture *, Texture *) {
  TI_ERROR("Vulkan texture copy is unavailable in this build.");
}

void Program::vulkan_copy_texture_region(Texture *,
                                         Texture *,
                                         std::vector<int>,
                                         std::vector<int>,
                                         std::vector<int>,
                                         std::uint32_t,
                                         std::uint32_t,
                                         std::uint32_t,
                                         std::uint32_t,
                                         std::uint32_t) {
  TI_ERROR("Vulkan texture-region copy is unavailable in this build.");
}

void Program::vulkan_copy_ndarray_to_texture(Texture *,
                                             Ndarray *,
                                             std::size_t,
                                             std::uint32_t,
                                             std::uint32_t,
                                             std::vector<int>,
                                             std::vector<int>,
                                             std::uint32_t,
                                             std::uint32_t,
                                             std::uint32_t) {
  TI_ERROR("Vulkan buffer-to-image copy is unavailable in this build.");
}

void Program::vulkan_copy_texture_to_ndarray(Ndarray *,
                                             Texture *,
                                             std::size_t,
                                             std::uint32_t,
                                             std::uint32_t,
                                             std::vector<int>,
                                             std::vector<int>,
                                             std::uint32_t,
                                             std::uint32_t,
                                             std::uint32_t) {
  TI_ERROR("Vulkan image-to-buffer copy is unavailable in this build.");
}

void Program::vulkan_blit_texture(Texture *,
                                  Texture *,
                                  std::vector<int>,
                                  std::vector<int>,
                                  std::vector<int>,
                                  std::vector<int>,
                                  std::uint32_t,
                                  std::uint32_t,
                                  std::uint32_t,
                                  std::uint32_t,
                                  std::uint32_t,
                                  bool) {
  TI_ERROR("Vulkan image blit is unavailable in this build.");
}

std::size_t Program::debug_vulkan_image_sampler_cache_size() {
  TI_ERROR("Vulkan image sampler statistics are unavailable in this build.");
}

}  // namespace taichi::lang

#endif
