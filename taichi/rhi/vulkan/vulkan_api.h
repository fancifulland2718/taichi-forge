#pragma once

#include <atomic>

#include "taichi/rhi/vulkan/vulkan_common.h"
#include "taichi/rhi/backend_error.h"

#include <vk_mem_alloc.h>

#include <cstddef>
#include <memory>
#include <mutex>
#include <vector>
#include <stack>
#include <unordered_map>

namespace vkapi {

taichi::lang::BackendRuntimeError result_error(VkResult result,
                                               const char *operation,
                                               const std::string &context);

// Device entry points belong to the device that resolved them. Copying this
// handle shares the immutable tables, not ownership of the Vulkan device.
// As with raw VkDevice, resources must be retired before device destruction.
class DeviceHandle {
 public:
  DeviceHandle() = default;
  DeviceHandle(VkInstance instance, VkDevice device);
  operator VkDevice() const {
    return device_;
  }
  const VolkDeviceTable &functions() const {
    return tables_->device;
  }
  const VolkInstanceTable &instance_functions() const {
    return tables_->instance;
  }

 private:
  struct Tables {
    VolkDeviceTable device{};
    VolkInstanceTable instance{};
  };
  VkDevice device_{VK_NULL_HANDLE};
  std::shared_ptr<const Tables> tables_;
};

struct DeviceObj {
  DeviceHandle device;
  virtual ~DeviceObj() = default;
};
using IDeviceObj = std::shared_ptr<DeviceObj>;
IDeviceObj create_device_obj(const DeviceHandle &device);

// VkSemaphore
struct DeviceObjVkSemaphore : public DeviceObj {
  VkSemaphore semaphore{VK_NULL_HANDLE};
  ~DeviceObjVkSemaphore() override;
};
using IVkSemaphore = std::shared_ptr<DeviceObjVkSemaphore>;
IVkSemaphore create_semaphore(const DeviceHandle &device,
                              VkSemaphoreCreateFlags flags,
                              void *pnext = nullptr);

// VkFence
struct DeviceObjVkFence : public DeviceObj {
  VkFence fence{VK_NULL_HANDLE};
  // Vulkan requires external synchronization for host access to a fence.
  mutable std::mutex mutex;
  ~DeviceObjVkFence() override;
};
using IVkFence = std::shared_ptr<DeviceObjVkFence>;
IVkFence create_fence(const DeviceHandle &device,
                      VkFenceCreateFlags flags,
                      void *pnext = nullptr);

// VkDescriptorSetLayout
struct DeviceObjVkDescriptorSetLayout : public DeviceObj {
  VkDescriptorSetLayout layout{VK_NULL_HANDLE};
  ~DeviceObjVkDescriptorSetLayout() override;
};
using IVkDescriptorSetLayout = std::shared_ptr<DeviceObjVkDescriptorSetLayout>;
IVkDescriptorSetLayout create_descriptor_set_layout(
    const DeviceHandle &device,
    VkDescriptorSetLayoutCreateInfo *create_info);

// VkDescriptorPool
struct DeviceObjVkDescriptorPool : public DeviceObj {
  VkDescriptorPool pool{VK_NULL_HANDLE};
  // Protected by the device's descriptor pool lock. Sets are retired with
  // their entire pool, never freed individually.
  uint32_t remaining_sets{0};
  ~DeviceObjVkDescriptorPool() override;
};
using IVkDescriptorPool = std::shared_ptr<DeviceObjVkDescriptorPool>;
IVkDescriptorPool create_descriptor_pool(
    const DeviceHandle &device,
    VkDescriptorPoolCreateInfo *create_info);

// VkDescriptorSet
struct DeviceObjVkDescriptorSet : public DeviceObj {
  VkDescriptorSet set{VK_NULL_HANDLE};
  IVkDescriptorSetLayout ref_layout{nullptr};
  IVkDescriptorPool ref_pool{nullptr};
  // Vulkan requires external synchronization for host access to a descriptor
  // set. The recording count keeps the set immutable while a command buffer
  // that bound it still owns a reference.
  mutable std::mutex mutex;
  size_t recording_use_count{0};
  std::vector<IDeviceObj> ref_binding_objs;
  ~DeviceObjVkDescriptorSet() override;
};
using IVkDescriptorSet = std::shared_ptr<DeviceObjVkDescriptorSet>;
// Returns nullptr is pool is full
IVkDescriptorSet allocate_descriptor_sets(IVkDescriptorPool pool,
                                          IVkDescriptorSetLayout layout,
                                          void *pnext = nullptr);

// VkCommandPool
struct DeviceObjVkCommandPool : public DeviceObj {
  VkCommandPool pool{VK_NULL_HANDLE};
  uint32_t queue_family_index{0};
  std::stack<VkCommandBuffer> free_primary;
  std::stack<VkCommandBuffer> free_secondary;
  std::mutex mutex;
  ~DeviceObjVkCommandPool() override;
};
using IVkCommandPool = std::shared_ptr<DeviceObjVkCommandPool>;
IVkCommandPool create_command_pool(const DeviceHandle &device,
                                   VkCommandPoolCreateFlags flags,
                                   uint32_t queue_family_index);

// VkCommandBuffer
// Should keep track of used objects in the ref_pool
struct DeviceObjVkCommandBuffer : public DeviceObj {
  VkCommandBuffer buffer{VK_NULL_HANDLE};
  bool reusable{true};
  VkCommandBufferLevel level{VK_COMMAND_BUFFER_LEVEL_PRIMARY};
  IVkCommandPool ref_pool{nullptr};
  std::vector<IDeviceObj> refs;
  // One entry per vkCmdBindDescriptorSets call. Destruction releases the
  // matching recording-use pin on the descriptor set.
  std::vector<IVkDescriptorSet> descriptor_sets_in_use;
  ~DeviceObjVkCommandBuffer() override;
};
using IVkCommandBuffer = std::shared_ptr<DeviceObjVkCommandBuffer>;
IVkCommandBuffer allocate_command_buffer(
    IVkCommandPool pool,
    VkCommandBufferLevel level = VK_COMMAND_BUFFER_LEVEL_PRIMARY);

// VkRenderPass
struct DeviceObjVkRenderPass : public DeviceObj {
  VkRenderPass renderpass{VK_NULL_HANDLE};
  ~DeviceObjVkRenderPass() override;
};
using IVkRenderPass = std::shared_ptr<DeviceObjVkRenderPass>;
IVkRenderPass create_render_pass(const DeviceHandle &device,
                                 VkRenderPassCreateInfo *create_info);

// VkPipelineLayout
struct DeviceObjVkPipelineLayout : public DeviceObj {
  VkPipelineLayout layout{VK_NULL_HANDLE};
  std::vector<IVkDescriptorSetLayout> ref_desc_layouts;
  ~DeviceObjVkPipelineLayout() override;
};
using IVkPipelineLayout = std::shared_ptr<DeviceObjVkPipelineLayout>;
IVkPipelineLayout create_pipeline_layout(
    const DeviceHandle &device,
    std::vector<IVkDescriptorSetLayout> &set_layouts,
    uint32_t push_constant_range_count = 0,
    VkPushConstantRange *push_constant_ranges = nullptr);

// VkPipelineCache
struct DeviceObjVkPipelineCache : public DeviceObj {
  VkPipelineCache cache{VK_NULL_HANDLE};
  std::mutex mutex;
  ~DeviceObjVkPipelineCache() override;
};
using IVkPipelineCache = std::shared_ptr<DeviceObjVkPipelineCache>;
IVkPipelineCache create_pipeline_cache(const DeviceHandle &device,
                                       VkPipelineCacheCreateFlags flags,
                                       size_t initial_size = 0,
                                       const void *initial_data = nullptr);

// VkPipeline
struct DeviceObjVkPipeline : public DeviceObj {
  VkPipeline pipeline{VK_NULL_HANDLE};
  IVkPipelineLayout ref_layout{nullptr};
  IVkRenderPass ref_renderpass{nullptr};
  IVkPipelineCache ref_cache{nullptr};
  std::vector<std::shared_ptr<DeviceObjVkPipeline>> ref_pipeline_libraries;
  ~DeviceObjVkPipeline() override;
};
using IVkPipeline = std::shared_ptr<DeviceObjVkPipeline>;
IVkPipeline create_compute_pipeline(const DeviceHandle &device,
                                    VkPipelineCreateFlags flags,
                                    VkPipelineShaderStageCreateInfo &stage,
                                    IVkPipelineLayout layout,
                                    IVkPipelineCache cache = nullptr,
                                    IVkPipeline base_pipeline = nullptr);
IVkPipeline create_graphics_pipeline(const DeviceHandle &device,
                                     VkGraphicsPipelineCreateInfo *create_info,
                                     IVkRenderPass renderpass,
                                     IVkPipelineLayout layout,
                                     IVkPipelineCache cache = nullptr,
                                     IVkPipeline base_pipeline = nullptr);
IVkPipeline create_graphics_pipeline_dynamic(
    const DeviceHandle &device,
    VkGraphicsPipelineCreateInfo *create_info,
    VkPipelineRenderingCreateInfoKHR *rendering_info,
    IVkPipelineLayout layout,
    IVkPipelineCache cache = nullptr,
    IVkPipeline base_pipeline = nullptr);
IVkPipeline create_raytracing_pipeline(
    const DeviceHandle &device,
    VkRayTracingPipelineCreateInfoKHR *create_info,
    IVkPipelineLayout layout,
    std::vector<IVkPipeline> &pipeline_libraries,
    VkDeferredOperationKHR deferredOperation = VK_NULL_HANDLE,
    IVkPipelineCache cache = nullptr,
    IVkPipeline base_pipeline = nullptr);

// VkSampler
struct DeviceObjVkSampler : public DeviceObj {
  VkSampler sampler{VK_NULL_HANDLE};
  ~DeviceObjVkSampler() override;
};
using IVkSampler = std::shared_ptr<DeviceObjVkSampler>;
IVkSampler create_sampler(const DeviceHandle &device,
                          const VkSamplerCreateInfo &info);

// VkImage
struct DeviceObjVkImage : public DeviceObj {
  VkImage image{VK_NULL_HANDLE};
  VkFormat format{VK_FORMAT_UNDEFINED};
  VkImageType type{VK_IMAGE_TYPE_2D};
  uint32_t width{1};
  uint32_t height{1};
  uint32_t depth{1};
  uint32_t mip_levels{1};
  uint32_t array_layers{1};
  VkImageUsageFlags usage{0};
  VmaAllocator allocator{nullptr};
  VmaAllocation allocation{nullptr};
  // Only complete, ordered buffer uploads count. Clearing a render view never
  // proves that the other levels of a managed image have been populated.
  std::atomic<uint32_t> uploaded_mips{0};
  bool has_complete_uploads() const {
    return mip_levels <= 32 &&
           uploaded_mips.load() == ((uint64_t{1} << mip_levels) - 1);
  }
  ~DeviceObjVkImage() override;
};
using IVkImage = std::shared_ptr<DeviceObjVkImage>;
// Allocate image
IVkImage create_image(const DeviceHandle &device,
                      VmaAllocator allocator,
                      VkImageCreateInfo *image_info,
                      VmaAllocationCreateInfo *alloc_info);
// Importing external image
IVkImage create_image(const DeviceHandle &device,
                      VkImage image,
                      VkFormat format,
                      VkImageType type,
                      VkExtent3D extent,
                      uint32_t mip_levels,
                      uint32_t array_layers,
                      VkImageUsageFlags usage);

// VkImageView
struct DeviceObjVkImageView : public DeviceObj {
  VkImageView view{VK_NULL_HANDLE};
  VkImageViewType type{VK_IMAGE_VIEW_TYPE_2D};
  VkImageSubresourceRange subresource_range{
      VK_IMAGE_ASPECT_COLOR_BIT | VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
  IVkImage ref_image{nullptr};
  ~DeviceObjVkImageView() override;
};
using IVkImageView = std::shared_ptr<DeviceObjVkImageView>;
IVkImageView create_image_view(const DeviceHandle &device,
                               IVkImage image,
                               VkImageViewCreateInfo *create_info);

// VkFramebuffer
struct DeviceObjVkFramebuffer : public DeviceObj {
  VkFramebuffer framebuffer{VK_NULL_HANDLE};
  uint32_t width{0};
  uint32_t height{0};
  uint32_t layers{1};
  std::vector<IVkImageView> ref_attachments;
  IVkRenderPass ref_renderpass{nullptr};
  ~DeviceObjVkFramebuffer() override;
};
using IVkFramebuffer = std::shared_ptr<DeviceObjVkFramebuffer>;
IVkFramebuffer create_framebuffer(VkFramebufferCreateFlags flags,
                                  IVkRenderPass renderpass,
                                  const std::vector<IVkImageView> &attachments,
                                  uint32_t width,
                                  uint32_t height,
                                  uint32_t layers = 1,
                                  void *pnext = nullptr);

// VkBuffer
struct DeviceObjVkBuffer : public DeviceObj {
  VkBuffer buffer{VK_NULL_HANDLE};
  VkBufferUsageFlags usage{0};
  VmaAllocator allocator{nullptr};
  VmaAllocation allocation{nullptr};
  ~DeviceObjVkBuffer() override;
};
using IVkBuffer = std::shared_ptr<DeviceObjVkBuffer>;
// Allocate buffer
IVkBuffer create_buffer(const DeviceHandle &device,
                        VmaAllocator allocator,
                        VkBufferCreateInfo *buffer_info,
                        VmaAllocationCreateInfo *alloc_info);
// Importing external buffer
IVkBuffer create_buffer(const DeviceHandle &device,
                        VkBuffer buffer,
                        VkBufferUsageFlags usage);

// VkBufferView
struct DeviceObjVkBufferView : public DeviceObj {
  VkBufferView view{VK_NULL_HANDLE};
  VkFormat format{VK_FORMAT_UNDEFINED};
  VkDeviceSize offset{0};
  VkDeviceSize range{0};
  IVkBuffer ref_buffer{nullptr};
  ~DeviceObjVkBufferView() override;
};
using IVkBufferView = std::shared_ptr<DeviceObjVkBufferView>;
IVkBufferView create_buffer_view(IVkBuffer buffer,
                                 VkBufferViewCreateFlags flags,
                                 VkFormat format,
                                 VkDeviceSize offset,
                                 VkDeviceSize range);

// VkAccelerationStructureKHR
struct DeviceObjVkAccelerationStructureKHR : public DeviceObj {
  VkAccelerationStructureKHR accel{VK_NULL_HANDLE};
  VkAccelerationStructureTypeKHR type{
      VK_ACCELERATION_STRUCTURE_TYPE_GENERIC_KHR};
  VkDeviceSize offset{0};
  VkDeviceSize size{0};
  IVkBuffer ref_buffer{nullptr};
  ~DeviceObjVkAccelerationStructureKHR() override;
};
using IVkAccelerationStructureKHR =
    std::shared_ptr<DeviceObjVkAccelerationStructureKHR>;
IVkAccelerationStructureKHR create_acceleration_structure(
    VkAccelerationStructureCreateFlagsKHR flags,
    IVkBuffer buffer,
    VkDeviceSize offset,
    VkDeviceSize size,
    VkAccelerationStructureTypeKHR type);

// VkQueryPool
struct DeviceObjVkQueryPool : public DeviceObj {
  VkQueryPool query_pool{VK_NULL_HANDLE};
  ~DeviceObjVkQueryPool() override;
};
using IVkQueryPool = std::shared_ptr<DeviceObjVkQueryPool>;
IVkQueryPool create_query_pool(const DeviceHandle &device, uint32_t count = 2);

}  // namespace vkapi
