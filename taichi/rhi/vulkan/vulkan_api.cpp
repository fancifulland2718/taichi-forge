#define VOLK_IMPLEMENTATION

#include "taichi/rhi/impl_support.h"

#include "taichi/rhi/vulkan/vulkan_api.h"
#include "taichi/rhi/vulkan/vulkan_loader.h"
#include "taichi/rhi/backend_error.h"

namespace vkapi {
taichi::lang::BackendRuntimeError result_error(VkResult result,
                                               const char *operation,
                                               const std::string &context) {
  return taichi::lang::BackendRuntimeError(
      taichi::Arch::vulkan, result, operation,
      fmt::format("{} returned VkResult {} ({})", operation, int(result),
                  context));
}

namespace {
[[noreturn]] void creation_failed(VkResult result,
                                  const char *operation,
                                  const std::string &context) {
  throw result_error(result, operation, context);
}
}  // namespace

DeviceHandle::DeviceHandle(VkInstance instance, VkDevice device)
    : device_(device) {
  auto tables = std::make_shared<Tables>();
  volkLoadInstanceTable(&tables->instance, instance);
  volkLoadDeviceTable(&tables->device, device);
  tables_ = std::move(tables);
}

DeviceObjVkDescriptorSetLayout::~DeviceObjVkDescriptorSetLayout() {
  device.functions().vkDestroyDescriptorSetLayout(device, layout, nullptr);
}

DeviceObjVkDescriptorPool::~DeviceObjVkDescriptorPool() {
  device.functions().vkDestroyDescriptorPool(device, pool, nullptr);
}

DeviceObjVkDescriptorSet::~DeviceObjVkDescriptorSet() {
}

DeviceObjVkCommandPool::~DeviceObjVkCommandPool() {
  device.functions().vkDestroyCommandPool(device, pool, nullptr);
}

DeviceObjVkCommandBuffer::~DeviceObjVkCommandBuffer() {
  for (auto &descriptor_set : descriptor_sets_in_use) {
    std::lock_guard<std::mutex> lock(descriptor_set->mutex);
    TI_ASSERT(descriptor_set->recording_use_count > 0);
    --descriptor_set->recording_use_count;
  }
  std::lock_guard<std::mutex> lock(ref_pool->mutex);
  if (!reusable) {
    device.functions().vkFreeCommandBuffers(device, ref_pool->pool, 1, &buffer);
  } else if (this->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
    ref_pool->free_primary.push(buffer);
  } else {
    ref_pool->free_secondary.push(buffer);
  }
}

DeviceObjVkRenderPass::~DeviceObjVkRenderPass() {
  device.functions().vkDestroyRenderPass(device, renderpass, nullptr);
}

DeviceObjVkPipelineLayout::~DeviceObjVkPipelineLayout() {
  device.functions().vkDestroyPipelineLayout(device, layout, nullptr);
}

DeviceObjVkPipeline::~DeviceObjVkPipeline() {
  device.functions().vkDestroyPipeline(device, pipeline, nullptr);
}

DeviceObjVkSampler::~DeviceObjVkSampler() {
  device.functions().vkDestroySampler(device, sampler, nullptr);
}

DeviceObjVkImage::~DeviceObjVkImage() {
  if (allocation) {
    vmaDestroyImage(allocator, image, allocation);
  }
}

DeviceObjVkImageView::~DeviceObjVkImageView() {
  device.functions().vkDestroyImageView(device, view, nullptr);
}

DeviceObjVkFramebuffer::~DeviceObjVkFramebuffer() {
  device.functions().vkDestroyFramebuffer(device, framebuffer, nullptr);
}

DeviceObjVkSemaphore::~DeviceObjVkSemaphore() {
  device.functions().vkDestroySemaphore(device, semaphore, nullptr);
}

DeviceObjVkFence::~DeviceObjVkFence() {
  device.functions().vkDestroyFence(device, fence, nullptr);
}

DeviceObjVkPipelineCache::~DeviceObjVkPipelineCache() {
  device.functions().vkDestroyPipelineCache(device, cache, nullptr);
}

DeviceObjVkBuffer::~DeviceObjVkBuffer() {
  if (allocation) {
    vmaDestroyBuffer(allocator, buffer, allocation);
  }
}

DeviceObjVkBufferView::~DeviceObjVkBufferView() {
  device.functions().vkDestroyBufferView(device, view, nullptr);
}

DeviceObjVkAccelerationStructureKHR::~DeviceObjVkAccelerationStructureKHR() {
  auto destroy_raytracing_pipeline_khr =
      device.functions().vkDestroyAccelerationStructureKHR;

  if (destroy_raytracing_pipeline_khr != nullptr && accel != VK_NULL_HANDLE) {
    destroy_raytracing_pipeline_khr(device, accel, nullptr);
  }
}
DeviceObjVkQueryPool::~DeviceObjVkQueryPool() {
  device.functions().vkDestroyQueryPool(device, query_pool, nullptr);
}

IDeviceObj create_device_obj(const DeviceHandle &device) {
  IDeviceObj obj = std::make_shared<DeviceObj>();
  obj->device = device;
  return obj;
}

IVkSemaphore create_semaphore(const DeviceHandle &device,
                              VkSemaphoreCreateFlags flags,
                              void *pnext) {
  IVkSemaphore obj = std::make_shared<DeviceObjVkSemaphore>();
  obj->device = device;

  VkSemaphoreCreateInfo info{};
  info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
  info.pNext = pnext;
  info.flags = flags;

  VkResult res = device.functions().vkCreateSemaphore(device, &info, nullptr,
                                                      &obj->semaphore);
  if (res != VK_SUCCESS)
    creation_failed(res, "vkCreateSemaphore", fmt::format("flags={}", flags));
  return obj;
}

IVkFence create_fence(const DeviceHandle &device,
                      VkFenceCreateFlags flags,
                      void *pnext) {
  IVkFence obj = std::make_shared<DeviceObjVkFence>();
  obj->device = device;

  VkFenceCreateInfo info{};
  info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  info.pNext = pnext;
  info.flags = flags;

  VkResult res =
      device.functions().vkCreateFence(device, &info, nullptr, &obj->fence);
  if (res != VK_SUCCESS)
    creation_failed(res, "vkCreateFence", fmt::format("flags={}", flags));
  return obj;
}

IVkDescriptorSetLayout create_descriptor_set_layout(
    const DeviceHandle &device,
    VkDescriptorSetLayoutCreateInfo *create_info) {
  IVkDescriptorSetLayout obj =
      std::make_shared<DeviceObjVkDescriptorSetLayout>();
  obj->device = device;
  VkResult res = device.functions().vkCreateDescriptorSetLayout(
      device, create_info, nullptr, &obj->layout);
  if (res != VK_SUCCESS) {
    std::string bindings =
        fmt::format("flags={}, bindings=[", create_info->flags);
    for (uint32_t i = 0; i < create_info->bindingCount; ++i) {
      const auto &b = create_info->pBindings[i];
      bindings += fmt::format("{}binding={}, type={}, count={}, stages={}",
                              i ? ", " : "", b.binding, int(b.descriptorType),
                              b.descriptorCount, b.stageFlags);
    }
    creation_failed(res, "vkCreateDescriptorSetLayout", bindings + "]");
  }
  return obj;
}

IVkDescriptorPool create_descriptor_pool(
    const DeviceHandle &device,
    VkDescriptorPoolCreateInfo *create_info) {
  IVkDescriptorPool obj = std::make_shared<DeviceObjVkDescriptorPool>();
  obj->device = device;
  obj->remaining_sets = create_info->maxSets;
  VkResult res = device.functions().vkCreateDescriptorPool(device, create_info,
                                                           nullptr, &obj->pool);
  if (res != VK_SUCCESS)
    creation_failed(
        res, "vkCreateDescriptorPool",
        fmt::format("maxSets={}, poolSizes={}, flags={}", create_info->maxSets,
                    create_info->poolSizeCount, create_info->flags));
  return obj;
}

IVkDescriptorSet allocate_descriptor_sets(IVkDescriptorPool pool,
                                          IVkDescriptorSetLayout layout,
                                          void *pnext) {
  IVkDescriptorSet obj = std::make_shared<DeviceObjVkDescriptorSet>();
  obj->device = pool->device;
  obj->ref_layout = layout;
  obj->ref_pool = pool;

  VkDescriptorSetAllocateInfo info{};
  info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  info.pNext = pnext;
  info.descriptorPool = pool->pool;
  info.descriptorSetCount = 1;
  info.pSetLayouts = &layout->layout;

  VkResult res = pool->device.functions().vkAllocateDescriptorSets(
      pool->device, &info, &obj->set);
  if (res != VK_SUCCESS)
    creation_failed(res, "vkAllocateDescriptorSets", "descriptorSetCount=1");

  --pool->remaining_sets;
  return obj;
}

IVkCommandPool create_command_pool(const DeviceHandle &device,
                                   VkCommandPoolCreateFlags flags,
                                   uint32_t queue_family_index) {
  IVkCommandPool obj = std::make_shared<DeviceObjVkCommandPool>();
  obj->device = device;
  obj->queue_family_index = queue_family_index;

  VkCommandPoolCreateInfo info{};
  info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  info.pNext = nullptr;
  info.flags = flags;
  info.queueFamilyIndex = queue_family_index;

  VkResult res = device.functions().vkCreateCommandPool(device, &info, nullptr,
                                                        &obj->pool);
  if (res != VK_SUCCESS)
    creation_failed(
        res, "vkCreateCommandPool",
        fmt::format("queue family={}, flags={}", queue_family_index, flags));

  return obj;
}

IVkCommandBuffer allocate_command_buffer(IVkCommandPool pool,
                                         VkCommandBufferLevel level) {
  VkCommandBuffer cmdbuf{VK_NULL_HANDLE};
  std::lock_guard<std::mutex> lock(pool->mutex);

  if (level == VK_COMMAND_BUFFER_LEVEL_PRIMARY && pool->free_primary.size()) {
    cmdbuf = pool->free_primary.top();
    pool->free_primary.pop();
  } else if (level == VK_COMMAND_BUFFER_LEVEL_SECONDARY &&
             pool->free_secondary.size()) {
    cmdbuf = pool->free_secondary.top();
    pool->free_secondary.pop();
  } else {
    VkCommandBufferAllocateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    info.pNext = nullptr;
    info.commandPool = pool->pool;
    info.level = level;
    info.commandBufferCount = 1;

    VkResult res = pool->device.functions().vkAllocateCommandBuffers(
        pool->device, &info, &cmdbuf);
    if (res != VK_SUCCESS)
      creation_failed(res, "vkAllocateCommandBuffers",
                      fmt::format("queue family={}, level={}",
                                  pool->queue_family_index, int(level)));
  }

  IVkCommandBuffer obj = std::make_shared<DeviceObjVkCommandBuffer>();
  obj->device = pool->device;
  obj->level = level;
  obj->ref_pool = pool;
  obj->buffer = cmdbuf;

  return obj;
}

IVkRenderPass create_render_pass(const DeviceHandle &device,
                                 VkRenderPassCreateInfo *create_info) {
  IVkRenderPass obj = std::make_shared<DeviceObjVkRenderPass>();
  obj->device = device;
  VkResult res = device.functions().vkCreateRenderPass(
      device, create_info, nullptr, &obj->renderpass);
  if (res != VK_SUCCESS)
    creation_failed(
        res, "vkCreateRenderPass",
        fmt::format("attachments={}, subpasses={}",
                    create_info->attachmentCount, create_info->subpassCount));
  return obj;
}

IVkPipelineLayout create_pipeline_layout(
    const DeviceHandle &device,
    std::vector<IVkDescriptorSetLayout> &set_layouts,
    uint32_t push_constant_range_count,
    VkPushConstantRange *push_constant_ranges) {
  IVkPipelineLayout obj = std::make_shared<DeviceObjVkPipelineLayout>();
  obj->device = device;
  obj->ref_desc_layouts = set_layouts;

  std::vector<VkDescriptorSetLayout> layouts;
  layouts.reserve(set_layouts.size());
  for (auto &l : set_layouts) {
    layouts.push_back(l->layout);
  }

  VkPipelineLayoutCreateInfo info{};
  info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  info.pNext = nullptr;
  info.setLayoutCount = uint32_t(layouts.size());
  info.pSetLayouts = layouts.data();
  info.pushConstantRangeCount = push_constant_range_count;
  info.pPushConstantRanges = push_constant_ranges;

  VkResult res = device.functions().vkCreatePipelineLayout(
      device, &info, nullptr, &obj->layout);
  RHI_THROW_UNLESS(
      res == VK_SUCCESS,
      taichi::lang::BackendRuntimeError(
          taichi::Arch::vulkan, res, "vkCreatePipelineLayout",
          "vkCreatePipelineLayout returned VkResult " + std::to_string(res)));

  return obj;
}

IVkPipelineCache create_pipeline_cache(const DeviceHandle &device,
                                       VkPipelineCacheCreateFlags flags,
                                       size_t initial_size,
                                       const void *initial_data) {
  IVkPipelineCache obj = std::make_shared<DeviceObjVkPipelineCache>();
  obj->device = device;

  VkPipelineCacheCreateInfo info{};
  info.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
  info.pNext = nullptr;
  info.flags = flags;
  info.initialDataSize = initial_size;
  info.pInitialData = initial_data;

  VkResult res = device.functions().vkCreatePipelineCache(device, &info,
                                                          nullptr, &obj->cache);
  if (res != VK_SUCCESS)
    creation_failed(
        res, "vkCreatePipelineCache",
        fmt::format("initial bytes={}, flags={}", initial_size, flags));

  return obj;
}

IVkPipeline create_compute_pipeline(const DeviceHandle &device,
                                    VkPipelineCreateFlags flags,
                                    VkPipelineShaderStageCreateInfo &stage,
                                    IVkPipelineLayout layout,
                                    IVkPipelineCache cache,
                                    IVkPipeline base_pipeline) {
  IVkPipeline obj = std::make_shared<DeviceObjVkPipeline>();
  obj->device = device;
  obj->ref_layout = layout;
  obj->ref_cache = cache;

  VkComputePipelineCreateInfo info{};
  info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  info.pNext = nullptr;
  info.flags = flags;
  info.stage = stage;
  info.layout = layout->layout;
  if (base_pipeline) {
    info.basePipelineHandle = base_pipeline->pipeline;
    info.basePipelineIndex = -1;
  } else {
    info.basePipelineHandle = VK_NULL_HANDLE;
    info.basePipelineIndex = 0;
  }

  std::unique_lock<std::mutex> cache_lock;
  if (cache) {
    cache_lock = std::unique_lock<std::mutex>(cache->mutex);
  }
  VkResult res = device.functions().vkCreateComputePipelines(
      device, cache ? cache->cache : VK_NULL_HANDLE, 1, &info, nullptr,
      &obj->pipeline);
  RHI_THROW_UNLESS(res == VK_SUCCESS,
                   taichi::lang::BackendRuntimeError(
                       taichi::Arch::vulkan, res,
                       "vkCreateComputePipelines",
                       "vkCreateComputePipelines returned VkResult " + std::to_string(res)));

  return obj;
}

IVkPipeline create_graphics_pipeline(const DeviceHandle &device,
                                     VkGraphicsPipelineCreateInfo *create_info,
                                     IVkRenderPass renderpass,
                                     IVkPipelineLayout layout,
                                     IVkPipelineCache cache,
                                     IVkPipeline base_pipeline) {
  IVkPipeline obj = std::make_shared<DeviceObjVkPipeline>();
  obj->device = device;
  obj->ref_layout = layout;
  obj->ref_cache = cache;
  obj->ref_renderpass = renderpass;

  create_info->renderPass = renderpass->renderpass;
  create_info->layout = layout->layout;

  if (base_pipeline) {
    create_info->basePipelineHandle = base_pipeline->pipeline;
    create_info->basePipelineIndex = -1;
  } else {
    create_info->basePipelineHandle = VK_NULL_HANDLE;
    create_info->basePipelineIndex = 0;
  }

  std::unique_lock<std::mutex> cache_lock;
  if (cache) {
    cache_lock = std::unique_lock<std::mutex>(cache->mutex);
  }
  VkResult res = device.functions().vkCreateGraphicsPipelines(
      device, cache ? cache->cache : VK_NULL_HANDLE, 1, create_info, nullptr,
      &obj->pipeline);
  RHI_THROW_UNLESS(
      res == VK_SUCCESS,
      taichi::lang::BackendRuntimeError(
          taichi::Arch::vulkan, res, "vkCreateGraphicsPipelines",
          "vkCreateGraphicsPipelines returned VkResult " + std::to_string(res)));

  return obj;
}

IVkPipeline create_graphics_pipeline_dynamic(
    const DeviceHandle &device,
    VkGraphicsPipelineCreateInfo *create_info,
    VkPipelineRenderingCreateInfoKHR *rendering_info,
    IVkPipelineLayout layout,
    IVkPipelineCache cache,
    IVkPipeline base_pipeline) {
  IVkPipeline obj = std::make_shared<DeviceObjVkPipeline>();
  obj->device = device;
  obj->ref_layout = layout;
  obj->ref_cache = cache;
  obj->ref_renderpass = nullptr;

  create_info->pNext = rendering_info;
  create_info->layout = layout->layout;

  if (base_pipeline) {
    create_info->basePipelineHandle = base_pipeline->pipeline;
    create_info->basePipelineIndex = -1;
  } else {
    create_info->basePipelineHandle = VK_NULL_HANDLE;
    create_info->basePipelineIndex = 0;
  }

  std::unique_lock<std::mutex> cache_lock;
  if (cache) {
    cache_lock = std::unique_lock<std::mutex>(cache->mutex);
  }
  VkResult res = device.functions().vkCreateGraphicsPipelines(
      device, cache ? cache->cache : VK_NULL_HANDLE, 1, create_info, nullptr,
      &obj->pipeline);
  RHI_THROW_UNLESS(
      res == VK_SUCCESS,
      taichi::lang::BackendRuntimeError(
          taichi::Arch::vulkan, res, "vkCreateGraphicsPipelines",
          "vkCreateGraphicsPipelines returned VkResult " + std::to_string(res)));

  return obj;
}

IVkPipeline create_raytracing_pipeline(
    const DeviceHandle &device,
    VkRayTracingPipelineCreateInfoKHR *create_info,
    IVkPipelineLayout layout,
    std::vector<IVkPipeline> &pipeline_libraries,
    VkDeferredOperationKHR deferredOperation,
    IVkPipelineCache cache,
    IVkPipeline base_pipeline) {
  IVkPipeline obj = std::make_shared<DeviceObjVkPipeline>();
  obj->device = device;
  obj->ref_layout = layout;
  obj->ref_cache = cache;
  obj->ref_pipeline_libraries = pipeline_libraries;

  create_info->layout = layout->layout;

  if (base_pipeline) {
    create_info->basePipelineHandle = base_pipeline->pipeline;
    create_info->basePipelineIndex = -1;
  } else {
    create_info->basePipelineHandle = VK_NULL_HANDLE;
    create_info->basePipelineIndex = 0;
  }

  if (!device.functions().vkCreateRayTracingPipelinesKHR) {
    RHI_LOG_ERROR("Ray-tracing pipeline entry point is unavailable");
    return nullptr;
  }

  std::unique_lock<std::mutex> cache_lock;
  if (cache) {
    cache_lock = std::unique_lock<std::mutex>(cache->mutex);
  }
  VkResult res = device.functions().vkCreateRayTracingPipelinesKHR(
      device, deferredOperation, cache ? cache->cache : VK_NULL_HANDLE, 1,
      create_info, nullptr, &obj->pipeline);
  if (res != VK_SUCCESS)
    creation_failed(
        res, "vkCreateRayTracingPipelinesKHR",
        fmt::format("stages={}, groups={}, recursionDepth={}",
                    create_info->stageCount, create_info->groupCount,
                    create_info->maxPipelineRayRecursionDepth));

  return obj;
}

IVkSampler create_sampler(const DeviceHandle &device,
                          const VkSamplerCreateInfo &info) {
  IVkSampler sampler = std::make_shared<DeviceObjVkSampler>();
  sampler->device = device;

  VkResult res = device.functions().vkCreateSampler(device, &info, nullptr,
                                                    &sampler->sampler);
  if (res != VK_SUCCESS)
    creation_failed(res, "vkCreateSampler",
                    fmt::format("minFilter={}, magFilter={}",
                                int(info.minFilter), int(info.magFilter)));

  return sampler;
}

IVkImage create_image(const DeviceHandle &device,
                      VmaAllocator allocator,
                      VkImageCreateInfo *image_info,
                      VmaAllocationCreateInfo *alloc_info) {
  IVkImage image = std::make_shared<DeviceObjVkImage>();
  image->device = device;
  image->allocator = allocator;
  image->format = image_info->format;
  image->type = image_info->imageType;
  image->width = image_info->extent.width;
  image->height = image_info->extent.height;
  image->depth = image_info->extent.depth;
  image->mip_levels = image_info->mipLevels;
  image->array_layers = image_info->arrayLayers;
  image->usage = image_info->usage;

  VkResult res = vmaCreateImage(allocator, image_info, alloc_info,
                                &image->image, &image->allocation, nullptr);
  if (res != VK_SUCCESS)
    creation_failed(
        res, "vmaCreateImage",
        fmt::format("extent={}x{}x{}, format={}, mips={}, usage={}",
                    image->width, image->height, image->depth,
                    int(image->format), image->mip_levels, image->usage));

  return image;
}

IVkImage create_image(const DeviceHandle &device,
                      VkImage image,
                      VkFormat format,
                      VkImageType type,
                      VkExtent3D extent,
                      uint32_t mip_levels,
                      uint32_t array_layers,
                      VkImageUsageFlags usage) {
  IVkImage obj = std::make_shared<DeviceObjVkImage>();
  obj->device = device;
  obj->image = image;
  obj->format = format;
  obj->type = type;
  obj->width = extent.width;
  obj->height = extent.height;
  obj->depth = extent.depth;
  obj->mip_levels = mip_levels;
  obj->array_layers = array_layers;
  obj->usage = usage;

  return obj;
}

IVkImageView create_image_view(const DeviceHandle &device,
                               IVkImage image,
                               VkImageViewCreateInfo *create_info) {
  IVkImageView view = std::make_shared<DeviceObjVkImageView>();
  view->device = device;
  view->ref_image = image;
  view->subresource_range = create_info->subresourceRange;
  view->type = create_info->viewType;

  create_info->image = image->image;

  VkResult res = device.functions().vkCreateImageView(device, create_info,
                                                      nullptr, &view->view);
  if (res != VK_SUCCESS)
    creation_failed(
        res, "vkCreateImageView",
        fmt::format("format={}, baseMip={}, levels={}, baseLayer={}, layers={}",
                    int(create_info->format),
                    view->subresource_range.baseMipLevel,
                    view->subresource_range.levelCount,
                    view->subresource_range.baseArrayLayer,
                    view->subresource_range.layerCount));

  return view;
}

IVkFramebuffer create_framebuffer(VkFramebufferCreateFlags flags,
                                  IVkRenderPass renderpass,
                                  const std::vector<IVkImageView> &attachments,
                                  uint32_t width,
                                  uint32_t height,
                                  uint32_t layers,
                                  void *pnext) {
  IVkFramebuffer obj = std::make_shared<DeviceObjVkFramebuffer>();
  obj->device = renderpass->device;
  obj->ref_attachments = attachments;
  obj->ref_renderpass = renderpass;

  std::vector<VkImageView> views(attachments.size());
  for (int i = 0; i < attachments.size(); i++) {
    views[i] = attachments[i]->view;
  }

  VkFramebufferCreateInfo info{};
  info.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
  info.pNext = pnext;
  info.flags = flags;
  info.renderPass = renderpass->renderpass;
  info.attachmentCount = uint32_t(attachments.size());
  info.pAttachments = views.data();
  info.width = width;
  info.height = height;
  info.layers = layers;

  VkResult res = renderpass->device.functions().vkCreateFramebuffer(
      renderpass->device, &info, nullptr, &obj->framebuffer);
  if (res != VK_SUCCESS)
    creation_failed(res, "vkCreateFramebuffer",
                    fmt::format("extent={}x{}, layers={}, attachments={}",
                                width, height, layers, views.size()));

  return obj;
}

IVkBuffer create_buffer(const DeviceHandle &device,
                        VmaAllocator allocator,
                        VkBufferCreateInfo *buffer_info,
                        VmaAllocationCreateInfo *alloc_info) {
  IVkBuffer buffer = std::make_shared<DeviceObjVkBuffer>();
  buffer->device = device;
  buffer->allocator = allocator;
  buffer->usage = buffer_info->usage;

  // Some Vulkan devices report only 4-byte binding alignment for storage
  // buffers, but 64-bit atomics can silently fail at offsets 4 mod 8.
  const VkDeviceSize alignment =
      (buffer_info->usage & VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) ? 8 : 1;
  VkResult res = vmaCreateBufferWithAlignment(
      allocator, buffer_info, alloc_info, alignment, &buffer->buffer,
      &buffer->allocation, nullptr);
  if (res != VK_SUCCESS)
    creation_failed(res, "vmaCreateBuffer",
                    fmt::format("bytes={}, usage={}", buffer_info->size,
                                buffer_info->usage));

  return buffer;
}

IVkBuffer create_buffer(const DeviceHandle &device,
                        VkBuffer buffer,
                        VkBufferUsageFlags usage) {
  IVkBuffer obj = std::make_shared<DeviceObjVkBuffer>();
  obj->device = device;
  obj->buffer = buffer;
  obj->usage = usage;

  return obj;
}

IVkBufferView create_buffer_view(IVkBuffer buffer,
                                 VkBufferViewCreateFlags flags,
                                 VkFormat format,
                                 VkDeviceSize offset,
                                 VkDeviceSize range) {
  IVkBufferView view = std::make_shared<DeviceObjVkBufferView>();
  view->device = buffer->device;
  view->ref_buffer = buffer;
  view->format = format;
  view->offset = offset;
  view->range = range;

  VkBufferViewCreateInfo info{};
  info.sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO;
  info.pNext = nullptr;
  info.flags = flags;
  info.buffer = buffer->buffer;
  info.format = format;
  info.offset = offset;
  info.range = range;

  VkResult res = buffer->device.functions().vkCreateBufferView(
      buffer->device, &info, nullptr, &view->view);
  if (res != VK_SUCCESS)
    creation_failed(res, "vkCreateBufferView",
                    fmt::format("format={}, offset={}, range={}", int(format),
                                offset, range));

  return view;
}

IVkAccelerationStructureKHR create_acceleration_structure(
    VkAccelerationStructureCreateFlagsKHR flags,
    IVkBuffer buffer,
    VkDeviceSize offset,
    VkDeviceSize size,
    VkAccelerationStructureTypeKHR type) {
  IVkAccelerationStructureKHR obj =
      std::make_shared<DeviceObjVkAccelerationStructureKHR>();
  obj->device = buffer->device;
  obj->ref_buffer = buffer;
  obj->offset = offset;
  obj->size = size;
  obj->type = type;

  VkAccelerationStructureCreateInfoKHR info{};
  info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
  info.pNext = nullptr;
  info.createFlags = flags;
  info.buffer = buffer->buffer;
  info.offset = offset;
  info.size = size;
  info.type = type;
  info.deviceAddress = 0;

  auto create_acceleration_structure_khr =
      buffer->device.functions().vkCreateAccelerationStructureKHR;

  if (create_acceleration_structure_khr == nullptr) {
    return nullptr;
  }
  VkResult res = create_acceleration_structure_khr(buffer->device, &info,
                                                   nullptr, &obj->accel);
  if (res != VK_SUCCESS)
    creation_failed(
        res, "vkCreateAccelerationStructureKHR",
        fmt::format("type={}, offset={}, bytes={}", int(type), offset, size));

  return obj;
}

IVkQueryPool create_query_pool(const DeviceHandle &device, uint32_t count) {
  VkQueryPoolCreateInfo info{};
  info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
  info.pNext = nullptr;
  info.queryCount = count;
  info.queryType = VK_QUERY_TYPE_TIMESTAMP;

  VkQueryPool query_pool;
  VkResult res =
      device.functions().vkCreateQueryPool(device, &info, nullptr, &query_pool);
  if (res != VK_SUCCESS)
    creation_failed(res, "vkCreateQueryPool",
                    fmt::format("queryType={}, count={}", int(info.queryType),
                                info.queryCount));

  IVkQueryPool obj = std::make_shared<DeviceObjVkQueryPool>();
  obj->device = device;
  obj->query_pool = query_pool;

  return obj;
}

}  // namespace vkapi
