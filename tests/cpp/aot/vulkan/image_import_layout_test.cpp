#if defined(TI_WITH_VULKAN) && defined(TI_TEST_RUNTIME_C_API)
#undef TI_WITH_VULKAN
#define TI_WITH_VULKAN 1

#include <array>
#include "gtest/gtest.h"
#include "c_api/src/taichi_core_impl.h"
#include "c_api/src/vulkan_image_layout.h"
#include "taichi/cpp/taichi.hpp"
#include "c_api/tests/gtest_fixture.h"
#include "taichi/rhi/vulkan/vulkan_device.h"

namespace {
using taichi::lang::ImageLayout;

TEST(VulkanImageImportLayout, DecodesExplicitVulkanValues) {
  const std::pair<VkImageLayout, ImageLayout> cases[] = {
      {VK_IMAGE_LAYOUT_UNDEFINED, ImageLayout::undefined},
      {VK_IMAGE_LAYOUT_GENERAL, ImageLayout::shader_read_write},
      {VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, ImageLayout::color_attachment},
      {VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
       ImageLayout::depth_attachment},
      {VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
       ImageLayout::depth_attachment_read},
      {VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, ImageLayout::shader_read},
      {VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, ImageLayout::transfer_src},
      {VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, ImageLayout::transfer_dst},
      {VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, ImageLayout::present_src},
  };
  for (const auto &[input, expected] : cases) {
    SCOPED_TRACE(static_cast<int>(input));
    const auto actual = capi::decode_vulkan_image_import_layout(input);
    ASSERT_TRUE(actual.has_value());
    EXPECT_EQ(*actual, expected);
  }
}

TEST(VulkanImageImportLayout, RejectsLayoutsWithoutExactInternalRepresentation) {
  for (const auto layout : {
           VK_IMAGE_LAYOUT_PREINITIALIZED,
           VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
           VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
           VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL,
           VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL,
           static_cast<VkImageLayout>(123456789),
           VK_IMAGE_LAYOUT_MAX_ENUM,
       }) {
    SCOPED_TRACE(static_cast<int>(layout));
    EXPECT_FALSE(capi::decode_vulkan_image_import_layout(layout));
  }
}

// Observe this test's private device table, never Volk's global entry points.
// Restored before device teardown. The callbacks allocate nothing and forward
// to the real driver, so the pixel test exercises the actual submitted work.
class ImportCalls {
 public:
  explicit ImportCalls(taichi::lang::vulkan::VulkanDevice &device)
      : table_(const_cast<VolkDeviceTable &>(device.vk_device().functions())),
        barrier_(table_.vkCmdPipelineBarrier),
        copy_(table_.vkCmdCopyImage),
        create_view_(table_.vkCreateImageView) {
    EXPECT_EQ(active_, nullptr);
    active_ = this;
    table_.vkCmdCopyImage = copy_image;
    table_.vkCmdPipelineBarrier = barrier;
    table_.vkCreateImageView = create_view;
  }
  ~ImportCalls() {
    table_.vkCmdCopyImage = copy_;
    table_.vkCmdPipelineBarrier = barrier_;
    table_.vkCreateImageView = create_view_;
    active_ = nullptr;
  }
  VkImage observed_image{VK_NULL_HANDLE};
  VkImageLayout first_old{VK_IMAGE_LAYOUT_UNDEFINED};
  VkImageLayout first_new{VK_IMAGE_LAYOUT_UNDEFINED};
  uint32_t image_barriers{0};
  uint32_t view_creations{0};
  uint32_t copies{0};

 private:
  static VKAPI_ATTR void VKAPI_CALL copy_image(
      VkCommandBuffer cmd, VkImage src, VkImageLayout src_layout,
      VkImage dst, VkImageLayout dst_layout, uint32_t n, const VkImageCopy *regions) {
    ++active_->copies;
    active_->copy_(cmd, src, src_layout, dst, dst_layout, n, regions);
  }
  static VKAPI_ATTR void VKAPI_CALL barrier(
      VkCommandBuffer commands,
      VkPipelineStageFlags source,
      VkPipelineStageFlags destination,
      VkDependencyFlags flags,
      uint32_t memory_count,
      const VkMemoryBarrier *memory,
      uint32_t buffer_count,
      const VkBufferMemoryBarrier *buffers,
      uint32_t image_count,
      const VkImageMemoryBarrier *images) {
    auto &self = *active_;
    for (uint32_t i = 0; i < image_count; ++i) {
      if (images[i].image == self.observed_image) {
        if (self.image_barriers++ == 0) {
          self.first_old = images[i].oldLayout;
          self.first_new = images[i].newLayout;
        }
      }
    }
    self.barrier_(commands, source, destination, flags, memory_count, memory,
                  buffer_count, buffers, image_count, images);
  }
  static VKAPI_ATTR VkResult VKAPI_CALL create_view(
      VkDevice device,
      const VkImageViewCreateInfo *info,
      const VkAllocationCallbacks *allocator,
      VkImageView *view) {
    auto &self = *active_;
    ++self.view_creations;
    return self.create_view_(device, info, allocator, view);
  }
  VolkDeviceTable &table_;
  PFN_vkCmdPipelineBarrier barrier_;
  PFN_vkCmdCopyImage copy_;
  PFN_vkCreateImageView create_view_;
  inline static thread_local ImportCalls *active_{nullptr};
};

TEST_F(CapiTest, VulkanImageImportRejectsLayoutBeforeCreatingView) {
  if (!ti::is_arch_available(TI_ARCH_VULKAN)) GTEST_SKIP();
  ti::Runtime runtime(TI_ARCH_VULKAN);
  auto texture = runtime.allocate_texture2d(2, 2, TI_FORMAT_RGBA8, TI_NULL_HANDLE);
  ASSERT_TAICHI_SUCCESS();
  ASSERT_TRUE(texture.is_valid());
  TiVulkanImageInteropInfo info{};
  ti_export_vulkan_image(runtime, texture.image(), &info);
  ASSERT_TAICHI_SUCCESS();
  auto &device = static_cast<taichi::lang::vulkan::VulkanDevice &>(
      reinterpret_cast<Runtime *>(runtime.runtime())->get());
  ImportCalls calls(device);
  for (auto layout : {VK_IMAGE_LAYOUT_PREINITIALIZED,
                      VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL,
                      static_cast<VkImageLayout>(123456789),
                      VK_IMAGE_LAYOUT_MAX_ENUM}) {
    EXPECT_EQ(ti_import_vulkan_image(runtime, &info, VK_IMAGE_VIEW_TYPE_2D,
                                     layout),
              nullptr);
    EXPECT_TAICHI_ERROR(TI_ERROR_ARGUMENT_OUT_OF_RANGE, "layout");
    EXPECT_EQ(calls.view_creations, 0u);
  }
  // A rejected import must leave the runtime available for a valid import.
  auto handle = ti_import_vulkan_image(runtime, &info, VK_IMAGE_VIEW_TYPE_2D,
                                       VK_IMAGE_LAYOUT_UNDEFINED);
  ASSERT_NE(handle, nullptr);
  ti::Image imported(runtime, handle, TI_IMAGE_DIMENSION_2D, {2, 2, 1, 1}, 1,
                     TI_FORMAT_RGBA8, true);
  ASSERT_TAICHI_SUCCESS();
  EXPECT_EQ(calls.view_creations, 1u);
}

TEST_F(CapiTest, VulkanImageSliceBoundsAndPixels) {
  using namespace taichi::lang;
  if (!ti::is_arch_available(TI_ARCH_VULKAN)) GTEST_SKIP();
  ti::Runtime runtime(TI_ARCH_VULKAN);
  auto &rt = *reinterpret_cast<Runtime *>(runtime.runtime());
  auto &device = static_cast<vulkan::VulkanDevice &>(rt.get());
  auto *stream = device.get_compute_stream();
  auto owner = runtime.allocate_texture2d(8, 8, TI_FORMAT_RGBA8, TI_NULL_HANDLE);
  auto native = std::get<0>(device.get_vk_image(devimg2devalloc(rt, owner.image())));
  VkImageCreateInfo create{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  create.imageType = VK_IMAGE_TYPE_2D;
  create.extent = {8, 8, 1};
  create.format = VK_FORMAT_R8G8B8A8_UNORM;
  create.mipLevels = 2;
  create.arrayLayers = 3;
  create.samples = VK_SAMPLE_COUNT_1_BIT;
  create.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                 VK_IMAGE_USAGE_SAMPLED_BIT;
  VmaAllocationCreateInfo alloc{};
  alloc.usage = VMA_MEMORY_USAGE_GPU_ONLY;
  auto make = [&] {
    return vkapi::create_image(device.vk_device(), native->allocator, &create, &alloc);
  };
  auto a = make(), b = make();
  auto wrap = [&](VkImage image) {
    TiVulkanImageInteropInfo info{};
    info.image = image;
    info.image_type = create.imageType;
    info.format = create.format;
    info.extent = create.extent;
    info.mip_level_count = create.mipLevels;
    info.array_layer_count = create.arrayLayers;
    info.sample_count = create.samples;
    info.usage = create.usage;
    return ti_import_vulkan_image(runtime, &info, VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                                  VK_IMAGE_LAYOUT_UNDEFINED);
  };
  auto src = wrap(a->image), dst = wrap(b->image);
  ASSERT_NE(src, nullptr);
  ASSERT_NE(dst, nullptr);
  auto source = devimg2devalloc(rt, src);
  auto target = devimg2devalloc(rt, dst);
  std::array<uint32_t, 48> pixels{}, actual{};
  for (size_t i = 0; i < pixels.size(); ++i)
    pixels[i] = uint32_t(i + 1);
  size_t bytes = sizeof(pixels);
  auto [buffer, result] = device.allocate_memory_unique(
      {bytes, false, false, false, AllocUsage::Storage});
  ASSERT_EQ(result, RhiResult::success);
  auto ptr = buffer->get_ptr();
  BufferImageCopyParams copy;
  copy.buffer_row_length = copy.buffer_image_height = 4;
  copy.image_mip_level = 1;
  copy.image_extent = {4, 4, 1};
  copy.image_layer_count = 3;
  auto seed = [&](DeviceAllocation image, const void *data) {
    ASSERT_EQ(device.upload_data(&ptr, &data, &bytes, 1), RhiResult::success);
    auto [cmd, ok] = stream->new_command_list_unique();
    ASSERT_EQ(ok, RhiResult::success);
    cmd->buffer_barrier(ptr);
    cmd->image_transition(image, ImageLayout::undefined, ImageLayout::transfer_dst);
    cmd->buffer_to_image(image, ptr, ImageLayout::transfer_dst, copy);
    stream->submit_synced(cmd.get());
  };
  seed(source, pixels.data());
  seed(target, actual.data());
  ti_track_image_ext(runtime, src, TI_IMAGE_LAYOUT_TRANSFER_DST);
  ti_track_image_ext(runtime, dst, TI_IMAGE_LAYOUT_TRANSFER_DST);
  TiImageSlice from{src, {1, 1, 0, 0}, {2, 2, 1, 2}, 1};
  TiImageSlice to{dst, {2, 2, 0, 1}, {2, 2, 1, 2}, 1};
  ImportCalls calls(device);
  calls.observed_image = b->image;
  for (int i = 0; i < 8; ++i) {
    auto x = from, y = to;
    switch (i) {
      case 0: x.offset.x = UINT32_MAX; break;
      case 1: y.offset.y = 3; break;
      case 2: x.offset.z = 1; break;
      case 3: y.mip_level = 32; break;
      case 4: x.extent.width = y.extent.width = 0; break;
      case 5: y.offset.array_layer_offset = UINT32_MAX; break;
      case 6: x.extent.array_layer_count = y.extent.array_layer_count = 0; break;
      case 7: y.extent.depth = 2; break;
    }
    ti_copy_image_device_to_device(runtime, &y, &x);
    EXPECT_TAICHI_ERROR(TI_ERROR_INVALID_ARGUMENT);
  }
  ti_copy_image_device_to_device(runtime, &to, &to);
  EXPECT_TAICHI_ERROR(TI_ERROR_NOT_SUPPORTED);
  auto other = runtime.allocate_texture2d(8, 8, TI_FORMAT_R32F, TI_NULL_HANDLE);
  TiImageSlice different{other.image(), {0, 0, 0, 0}, {2, 2, 1, 1}, 0};
  auto single = to;
  single.extent.array_layer_count = 1;
  ti_copy_image_device_to_device(runtime, &single, &different);
  EXPECT_TAICHI_ERROR(TI_ERROR_INVALID_ARGUMENT);
  EXPECT_EQ(calls.copies, 0u);
  EXPECT_EQ(calls.image_barriers, 0u);
  EXPECT_FALSE(rt.resolve_image(dst).pending);
  ti_copy_image_device_to_device(runtime, &to, &from);
  ti_free_image(runtime, src);
  runtime.wait();
  ASSERT_TAICHI_SUCCESS();
  EXPECT_EQ(calls.copies, 1u);
  EXPECT_EQ(calls.first_old, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
  auto [cmd, ok] = stream->new_command_list_unique();
  ASSERT_EQ(ok, RhiResult::success);
  cmd->image_to_buffer(ptr, target, ImageLayout::transfer_src, copy);
  cmd->buffer_barrier(ptr);
  stream->submit_synced(cmd.get());
  void *output = actual.data();
  ASSERT_EQ(device.readback_data(&ptr, &output, &bytes), RhiResult::success);
  for (int i = 0; i < 48; ++i) {
    const bool touched = i >= 16 && (i % 16) >= 8 && i % 4 >= 2;
    EXPECT_EQ(actual[i], touched ? pixels[i - 21] : 0u) << i;
  }
  ti_free_image(runtime, dst);
  ASSERT_TAICHI_SUCCESS();
}

TEST_F(CapiTest, VulkanImageLifetime) {
  if (!ti::is_arch_available(TI_ARCH_VULKAN)) GTEST_SKIP();
  ti::Runtime runtime(TI_ARCH_VULKAN), other(TI_ARCH_VULKAN);
  auto &rt = *reinterpret_cast<Runtime *>(runtime.runtime());
  TiImageAllocateInfo info{};
  info.dimension = TI_IMAGE_DIMENSION_2D;
  info.extent = {8, 8, 1, 1};
  info.mip_level_count = 1;
  info.format = TI_FORMAT_RGBA8;
  info.usage = TI_IMAGE_USAGE_SAMPLED_BIT;
  auto image = ti_allocate_image(runtime, &info);
  ASSERT_NE(image, nullptr);
  auto slot = devimg2devalloc(rt, image).alloc_id;
  ti_free_image(other, image);
  EXPECT_TAICHI_ERROR(TI_ERROR_INVALID_ARGUMENT);
  ti_transition_image(runtime, image, TI_IMAGE_LAYOUT_TRANSFER_DST);
  ti_free_image(runtime, image);
  ASSERT_TAICHI_SUCCESS();
  ti_free_image(runtime, image);
  EXPECT_TAICHI_ERROR(TI_ERROR_INVALID_ARGUMENT);
  auto concurrent = ti_allocate_image(runtime, &info);
  EXPECT_NE(devimg2devalloc(rt, concurrent).alloc_id, slot);
  runtime.wait();
  auto replacement = ti_allocate_image(runtime, &info);
  EXPECT_EQ(devimg2devalloc(rt, replacement).alloc_id, slot);
  EXPECT_NE(replacement, image);
  TiVulkanImageInteropInfo out{};
  ti_export_vulkan_image(runtime, image, &out);
  EXPECT_TAICHI_ERROR(TI_ERROR_INVALID_ARGUMENT);
  ti_track_image_ext(runtime, image, TI_IMAGE_LAYOUT_TRANSFER_SRC);
  EXPECT_TAICHI_ERROR(TI_ERROR_INVALID_ARGUMENT);
  ti_transition_image(runtime, image, TI_IMAGE_LAYOUT_TRANSFER_DST);
  EXPECT_TAICHI_ERROR(TI_ERROR_INVALID_ARGUMENT);
  ti_free_image(runtime, concurrent);
  ti_free_image(runtime, replacement);
  ASSERT_TAICHI_SUCCESS();
}

TEST_F(CapiTest, VulkanImageImportPreservesLayoutAndPixels) {
  using namespace taichi::lang;
  if (!ti::is_arch_available(TI_ARCH_VULKAN)) GTEST_SKIP();
  ti::Runtime runtime(TI_ARCH_VULKAN);
  auto &native_runtime = *reinterpret_cast<Runtime *>(runtime.runtime());
  Device &device = native_runtime.get();
  auto *stream = device.get_compute_stream();
  const std::array<uint32_t, 4> expected{
      0xff132537u, 0xffabcdefu, 0xff649321u, 0xff102040u};
  auto [upload, upload_result] = device.allocate_memory_unique(
      {sizeof(expected), false, false, false, AllocUsage::Storage});
  auto [readback, readback_result] = device.allocate_memory_unique(
      {sizeof(expected), false, false, false, AllocUsage::Storage});
  ASSERT_EQ(upload_result, RhiResult::success);
  ASSERT_EQ(readback_result, RhiResult::success);
  auto source = upload->get_ptr();
  const void *pixels = expected.data();
  size_t bytes = sizeof(expected);
  ASSERT_EQ(device.upload_data(&source, &pixels, &bytes, 1), RhiResult::success);
  BufferImageCopyParams copy;
  copy.buffer_row_length = copy.buffer_image_height = 2;
  copy.image_extent = {2, 2, 1};
  const std::pair<VkImageLayout, ImageLayout> cases[] = {
      {VK_IMAGE_LAYOUT_GENERAL, ImageLayout::shader_read_write},
      {VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, ImageLayout::shader_read},
      {VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, ImageLayout::transfer_src},
      {VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, ImageLayout::transfer_dst},
  };
  for (const auto &[external_layout, initial] : cases) {
    SCOPED_TRACE(static_cast<int>(external_layout));
    auto owner = runtime.allocate_texture2d(2, 2, TI_FORMAT_RGBA8, TI_NULL_HANDLE);
    ASSERT_TRUE(owner.is_valid());
    runtime.wait();
    ASSERT_TAICHI_SUCCESS();
    const auto image = devimg2devalloc(native_runtime, owner.image());
    auto [seed, seed_result] = stream->new_command_list_unique();
    ASSERT_EQ(seed_result, RhiResult::success);
    seed->buffer_barrier(source);
    seed->image_transition(image, ImageLayout::undefined, ImageLayout::transfer_dst);
    seed->buffer_to_image(image, source, ImageLayout::transfer_dst, copy);
    seed->image_transition(image, ImageLayout::transfer_dst, initial);
    stream->submit_synced(seed.get());
    // The external producer has set the real layout. Do not repair either
    // tracker with ti_track_image_ext; only the imported handle is used below.
    TiVulkanImageInteropInfo info{};
    ti_export_vulkan_image(runtime, owner.image(), &info);
    ASSERT_TAICHI_SUCCESS();
    ImportCalls calls(static_cast<vulkan::VulkanDevice &>(device));
    calls.observed_image = info.image;
    auto handle = ti_import_vulkan_image(runtime, &info, VK_IMAGE_VIEW_TYPE_2D,
                                         external_layout);
    ASSERT_NE(handle, nullptr);
    ti::Image imported(runtime, handle, TI_IMAGE_DIMENSION_2D, {2, 2, 1, 1}, 1,
                       TI_FORMAT_RGBA8, true);
    ASSERT_TAICHI_SUCCESS();
    ti_transition_image(runtime, imported, TI_IMAGE_LAYOUT_TRANSFER_SRC);
    runtime.wait();
    ASSERT_TAICHI_SUCCESS();
    ASSERT_GT(calls.image_barriers, 0u);
    EXPECT_EQ(calls.first_old, external_layout);
    EXPECT_EQ(calls.first_new, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    auto [download, download_result] = stream->new_command_list_unique();
    ASSERT_EQ(download_result, RhiResult::success);
    download->image_to_buffer(readback->get_ptr(),
                              devimg2devalloc(native_runtime, imported),
                              ImageLayout::transfer_src, copy);
    download->buffer_barrier(readback->get_ptr());
    stream->submit_synced(download.get());
    std::array<uint32_t, 4> actual{};
    auto readback_source = readback->get_ptr();
    void *destination = actual.data();
    ASSERT_EQ(device.readback_data(&readback_source, &destination, &bytes),
              RhiResult::success);
    EXPECT_EQ(actual, expected);
    // imported is destroyed before owner; all commands have completed.
  }
}
}  // namespace
#endif
