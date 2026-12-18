#include "gtest/gtest.h"

#ifdef TI_WITH_VULKAN
#include <cstdlib>
#include "taichi/rhi/device.h"
#include "taichi/rhi/host_transfer.h"
#include "taichi/rhi/vulkan/vulkan_device.h"
#include "taichi/rhi/vulkan/vulkan_device_creator.h"
#include "taichi/rhi/vulkan/vulkan_loader.h"
#include "taichi/rhi/vulkan/vulkan_primitive_policy.h"

namespace taichi::lang::vulkan {
namespace {
// Empty Vulkan 1.0 compute shader with LocalSize 1 1 1, assembled by spirv-as.
const uint32_t kShader[] = {
    0x07230203, 0x00010000, 0x00070000, 0x00000005, 0x00000000, 0x00020011,
    0x00000001, 0x0003000e, 0x00000000, 0x00000001, 0x0005000f, 0x00000005,
    0x00000001, 0x6e69616d, 0x00000000, 0x00060010, 0x00000001, 0x00000011,
    0x00000001, 0x00000001, 0x00000001, 0x00020013, 0x00000002, 0x00030021,
    0x00000003, 0x00000002, 0x00050036, 0x00000002, 0x00000001, 0x00000000,
    0x00000003, 0x000200f8, 0x00000004, 0x000100fd, 0x00010038};

TEST(VulkanPipelineDiagnostics, PrimitiveSubgroupAdmission) {
  PrimitiveSubgroups caps{32, true, true, true, true, 32768, 128};
  EXPECT_FALSE(caps.supports_workgroup());
  EXPECT_NE(caps.radix8_error(), nullptr);
  caps.max_threads = 256;
  for (auto width : {32u, 64u, 128u}) {
    caps.width = width;
    EXPECT_EQ(caps.radix8_error(), nullptr);
    EXPECT_EQ(caps.scan_error(), nullptr);
  }
  caps.width = 16;
  EXPECT_STREQ(caps.radix8_error(), "radix8_histogram_exceeds_8_groups");
  EXPECT_EQ(caps.rank_error(), nullptr);
  EXPECT_EQ(caps.scan_error(), nullptr);
  caps.width = 8;
  EXPECT_NE(caps.scan_error(), nullptr);
  EXPECT_NE(caps.radix8_error(), nullptr);
  EXPECT_EQ(caps.rank_error(), nullptr);
  for (auto width : {0u, 2u, 48u}) {
    caps.width = width;
    EXPECT_NE(caps.radix8_error(), nullptr);
    EXPECT_NE(caps.rank_error(), nullptr);
    EXPECT_NE(caps.scan_error(), nullptr);
  }
  caps.width = 32;
  caps.full = false;
  EXPECT_NE(caps.radix8_error(), nullptr);
  EXPECT_NE(caps.rank_error(), nullptr);
  EXPECT_NE(caps.scan_error(), nullptr);
  caps.full = true;
  caps.shared_bytes = 16384;
  EXPECT_NE(caps.radix8_error(), nullptr);
  caps.shared_bytes = 32768;
  caps.arithmetic = false;
  EXPECT_NE(caps.radix8_error(), nullptr);
  EXPECT_EQ(caps.rank_error(), nullptr);
  caps.arithmetic = true;
  caps.ballot = false;
  EXPECT_NE(caps.radix8_error(), nullptr);
  EXPECT_NE(caps.rank_error(), nullptr);
  EXPECT_EQ(caps.scan_error(), nullptr);
}

TEST(VulkanProfiler, TimestampDeltaUsesOnlyValidBits) {
  EXPECT_EQ(timestamp_delta(0xfeedfffe, 0xdead0003, 16), 5u);
  EXPECT_EQ(timestamp_delta((1ull << 36) - 7, 9, 36), 16u);
  EXPECT_EQ(timestamp_delta(UINT64_MAX, 0, 64), 1u);
  EXPECT_EQ(timestamp_delta(13, 13, 64), 0u);
}

TEST(VulkanProfiler, QueryBatchesRetireOnTheOwningFence) {
  if (!VulkanLoader::instance().init() ||
      !VulkanLoader::instance().check_vulkan_device())
    GTEST_SKIP() << "Vulkan device unavailable";
  VulkanDeviceCreator creator(VulkanDeviceCreator::Params{});
  auto *device = creator.device();
  auto *stream = device->get_compute_stream();
  if (!device->queue_timestamp_valid_bits(device->compute_queue_family_index()))
    GTEST_SKIP() << "No compute timestamps";

  auto commands = create_command_list_checked(*stream, "discard");
  commands->begin_profiler_scope("unsubmitted");
  commands->end_profiler_scope();
  EXPECT_EQ(device->profiler_get_sampler_count(), 1u);
  commands.reset();
  EXPECT_EQ(device->profiler_get_sampler_count(), 0u);

  commands = create_command_list_checked(*stream, "profile");
  for (int i = 0; i < 131; ++i) {
    commands->begin_profiler_scope(std::to_string(i));
    commands->end_profiler_scope();
  }
  EXPECT_EQ(device->profiler_get_sampler_count(), 131u);
  stream->submit_synced(commands.get());
  device->profiler_sync();
  const auto records = device->profiler_flush_sampled_time();
  ASSERT_EQ(records.size(), 131u);
  for (int i = 0; i < 131; ++i) {
    EXPECT_EQ(records[i].first, std::to_string(i));
    EXPECT_GE(records[i].second, 0.0);
  }
  EXPECT_EQ(device->profiler_get_sampler_count(), 0u);
  EXPECT_TRUE(device->profiler_flush_sampled_time().empty());
}

int pipeline_calls = 0;
VKAPI_ATTR VkResult VKAPI_CALL
fail_pipeline(VkDevice,
              VkPipelineCache,
              uint32_t,
              const VkComputePipelineCreateInfo *,
              const VkAllocationCallbacks *,
              VkPipeline *) {
  ++pipeline_calls;
  return VK_ERROR_INITIALIZATION_FAILED;
}

VKAPI_ATTR VkResult VKAPI_CALL
fail_layout(VkDevice,
            const VkDescriptorSetLayoutCreateInfo *,
            const VkAllocationCallbacks *,
            VkDescriptorSetLayout *layout) {
  *layout = VK_NULL_HANDLE;
  return VK_ERROR_OUT_OF_HOST_MEMORY;
}

int descriptor_allocation_calls = 0;
VKAPI_ATTR VkResult VKAPI_CALL
fail_descriptor_allocation(VkDevice,
                           const VkDescriptorSetAllocateInfo *,
                           VkDescriptorSet *set) {
  ++descriptor_allocation_calls;
  *set = VK_NULL_HANDLE;
  return VK_ERROR_DEVICE_LOST;
}

int end_calls = 0;

VKAPI_ATTR VkResult VKAPI_CALL fail_begin(VkCommandBuffer,
                                          const VkCommandBufferBeginInfo *) {
  return VK_ERROR_OUT_OF_HOST_MEMORY;
}

VKAPI_ATTR VkResult VKAPI_CALL fail_end(VkCommandBuffer) {
  ++end_calls;
  return VK_ERROR_OUT_OF_HOST_MEMORY;
}

VKAPI_ATTR VkResult VKAPI_CALL fail_reset(VkCommandBuffer,
                                          VkCommandBufferResetFlags) {
  return VK_ERROR_OUT_OF_HOST_MEMORY;
}

VKAPI_ATTR VkResult VKAPI_CALL
fail_wait(VkDevice, uint32_t, const VkFence *, VkBool32, uint64_t) {
  return VK_ERROR_OUT_OF_HOST_MEMORY;
}

class ScopedValidation {
 public:
  ScopedValidation() {
    const char *previous = std::getenv("TI_VULKAN_VALIDATE_SPIRV");
    existed_ = previous != nullptr;
    previous_ = previous ? previous : "";
    set("1");
  }
  ~ScopedValidation() {
#ifdef _WIN32
    set(previous_.c_str());
#else
    if (existed_)
      set(previous_.c_str());
    else
      unsetenv("TI_VULKAN_VALIDATE_SPIRV");
#endif
  }

 private:
  static void set(const char *value) {
#ifdef _WIN32
    _putenv_s("TI_VULKAN_VALIDATE_SPIRV", value);
#else
    setenv("TI_VULKAN_VALIDATE_SPIRV", value, 1);
#endif
  }
  bool existed_;
  std::string previous_;
};

class FailureRecorder : public BackendFaultReporter {
 public:
  int reports{0};
  int64_t code{0};
  std::string operation;
  void report_backend_error(const BackendRuntimeError &error,
                            uint64_t) noexcept override {
    ++reports;
    code = error.backend_code();
    operation = error.operation();
  }
  bool backend_calls_safe() const noexcept override {
    return true;
  }
  void throw_if_submission_disallowed(const char *) const override {
  }
};

TEST(VulkanPipelineDiagnostics,
     ValidationAndDriverFailureStayInsideRhiBoundary) {
  if (!VulkanLoader::instance().init() ||
      !VulkanLoader::instance().check_vulkan_device()) {
    GTEST_SKIP() << "Vulkan device unavailable";
  }
  ScopedValidation validation;
  VulkanDeviceCreator creator(VulkanDeviceCreator::Params{});
  auto *device = creator.device();
  auto reporter = std::make_shared<FailureRecorder>();
  device->set_backend_fault_reporter(reporter);
  auto &table = const_cast<VolkDeviceTable &>(device->vk_device().functions());
  struct Restore {
    VolkDeviceTable &table;
    PFN_vkCreateComputePipelines original;
    std::shared_ptr<BackendFaultReporter> reporter;
    Device *device;
    ~Restore() {
      table.vkCreateComputePipelines = original;
      device->clear_backend_fault_reporter(reporter);
    }
  } restore{table, table.vkCreateComputePipelines, reporter, device};
  table.vkCreateComputePipelines = fail_pipeline;
  pipeline_calls = 0;

  PipelineSourceDesc source{};
  source.type = PipelineSourceType::spirv_binary;
  source.stage = PipelineStageType::compute;
  source.data = kShader;
  source.size = sizeof(kShader);
  Pipeline *pipeline = nullptr;
  EXPECT_EQ(
      device->create_pipeline(&pipeline, source, "injected_failure", nullptr),
      RhiResult::error);
  EXPECT_EQ(pipeline, nullptr);
  EXPECT_EQ(pipeline_calls, 1);
  EXPECT_EQ(reporter->reports, 1);
  EXPECT_EQ(reporter->code, VK_ERROR_INITIALIZATION_FAILED);
  EXPECT_EQ(reporter->operation, "vkCreateComputePipelines");

  try {
    create_compute_pipeline_checked(*device, source, "checked_failure");
    FAIL() << "Expected the driver's pipeline error";
  } catch (const BackendRuntimeError &error) {
    EXPECT_EQ(error.operation(), "vkCreateComputePipelines");
    EXPECT_EQ(error.backend_code(), VK_ERROR_INITIALIZATION_FAILED);
    EXPECT_NE(std::string(error.what()).find("checked_failure"),
              std::string::npos);
  }
  EXPECT_EQ(pipeline_calls, 2);
  EXPECT_EQ(reporter->reports, 2);

  // Truncated module must be rejected before reaching the injected driver.
  source.size = 5 * sizeof(uint32_t);
  EXPECT_EQ(
      device->create_pipeline(&pipeline, source, "invalid_spirv", nullptr),
      RhiResult::invalid_usage);
  EXPECT_EQ(pipeline, nullptr);
  EXPECT_EQ(pipeline_calls, 2);
  EXPECT_EQ(reporter->reports, 2);
}
TEST(VulkanPipelineDiagnostics,
     DescriptorFailurePreservesLocationAndAllowsRetry) {
  if (!VulkanLoader::instance().init() ||
      !VulkanLoader::instance().check_vulkan_device())
    GTEST_SKIP() << "Vulkan device unavailable";
  VulkanDeviceCreator creator(VulkanDeviceCreator::Params{});
  auto *device = creator.device();
  auto &table = const_cast<VolkDeviceTable &>(device->vk_device().functions());
  struct Restore {
    VolkDeviceTable &table;
    PFN_vkCreateDescriptorSetLayout layout;
    PFN_vkAllocateDescriptorSets allocate;
    ~Restore() {
      table.vkCreateDescriptorSetLayout = layout;
      table.vkAllocateDescriptorSets = allocate;
    }
  } restore{table, table.vkCreateDescriptorSetLayout,
            table.vkAllocateDescriptorSets};
  VulkanResourceSet bindings(device);
  bindings.rw_buffer(9, kDeviceNullPtr, 0);
  table.vkCreateDescriptorSetLayout = fail_layout;
  try {
    device->get_desc_set_layout(bindings);
    FAIL() << "Expected descriptor set layout failure";
  } catch (const BackendRuntimeError &error) {
    EXPECT_EQ(error.operation(), "vkCreateDescriptorSetLayout");
    EXPECT_EQ(error.backend_code(), VK_ERROR_OUT_OF_HOST_MEMORY);
    EXPECT_NE(std::string(error.what()).find("binding=9"), std::string::npos);
  }
  table.vkCreateDescriptorSetLayout = restore.layout;
  auto layout = device->get_desc_set_layout(bindings);
  ASSERT_TRUE(layout && layout->layout);
  EXPECT_EQ(layout, device->get_desc_set_layout(bindings));

  descriptor_allocation_calls = 0;
  table.vkAllocateDescriptorSets = fail_descriptor_allocation;
  try {
    device->alloc_desc_set(layout, bindings);
    FAIL() << "Expected descriptor allocation failure";
  } catch (const BackendRuntimeError &error) {
    EXPECT_EQ(error.operation(), "vkAllocateDescriptorSets");
    EXPECT_EQ(error.backend_code(), VK_ERROR_DEVICE_LOST);
  }
  EXPECT_EQ(descriptor_allocation_calls, 1);
  table.vkAllocateDescriptorSets = restore.allocate;
  EXPECT_EQ(device->alloc_desc_set(layout, bindings).result,
            RhiResult::success);
}

TEST(VulkanPipelineDiagnostics, RotateDescriptorPoolAndRetainRecordedSets) {
  if (!VulkanLoader::instance().init() ||
      !VulkanLoader::instance().check_vulkan_device())
    GTEST_SKIP() << "Vulkan device unavailable";
  VulkanDeviceCreator creator(VulkanDeviceCreator::Params{});
  auto *device = creator.device();
  VulkanResourceSet bindings(device);
  bindings.rw_buffer(0, kDeviceNullPtr, 0);
  auto layout = device->get_desc_set_layout(bindings);
  auto retained = device->alloc_desc_set(layout, bindings).object;
  ASSERT_TRUE(retained);
  std::weak_ptr<vkapi::DeviceObjVkDescriptorPool> old = retained->ref_pool;
  const auto available = retained->ref_pool->remaining_sets;
  ASSERT_GT(available, 0u);
  for (uint32_t i = 0; i < available; ++i) {
    auto set = device->alloc_desc_set(layout, bindings).object;
    ASSERT_TRUE(set);
    ASSERT_EQ(set->ref_pool, retained->ref_pool);
  }
  ASSERT_EQ(retained->ref_pool->remaining_sets, 0u);
  auto next = device->alloc_desc_set(layout, bindings).object;
  ASSERT_TRUE(next);
  EXPECT_NE(next->ref_pool, retained->ref_pool);
  EXPECT_FALSE(old.expired());
  retained.reset();
  EXPECT_TRUE(old.expired());
}

TEST(VulkanPipelineDiagnostics, MappingFailuresReleaseTheMappingBeforeRetry) {
  if (!VulkanLoader::instance().init())
    GTEST_SKIP() << "Vulkan device unavailable";
  VulkanDeviceCreator creator(VulkanDeviceCreator::Params{});
  auto *device = creator.device();
  auto [alloc, status] = device->allocate_memory_unique(
      {256, true, true, false, AllocUsage::Storage});
  ASSERT_EQ(status, RhiResult::success);
  auto buffer = device->get_vkbuffer(*alloc);
  auto &vk = const_cast<VolkDeviceTable &>(device->vk_device().functions());
  struct Restore {
    VolkDeviceTable &vk;
    VolkDeviceTable original;
    vkapi::IVkBuffer buffer;
    VmaAllocator allocator;
    ~Restore() {
      vk = original;
      buffer->allocator = allocator;
    }
  } restore{vk, vk, buffer, buffer->allocator};
  // Exercise explicit cache maintenance even on a host-coherent GPU. Only
  // the test's mapped range callbacks touch this host array.
  buffer->allocator = nullptr;
  static std::vector<uint8_t> storage;
  storage.resize(
      256 + device->get_vk_physical_device_props().limits.nonCoherentAtomSize);
  static int unmaps;
  unmaps = 0;
  vk.vkMapMemory = [](VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize,
                      VkMemoryMapFlags, void **out) -> VkResult {
    *out = storage.data();
    return VK_SUCCESS;
  };
  vk.vkUnmapMemory = [](VkDevice, VkDeviceMemory) { ++unmaps; };
  auto fail = +[](VkDevice, uint32_t, const VkMappedMemoryRange *) -> VkResult {
    return VK_ERROR_OUT_OF_HOST_MEMORY;
  };
  auto succeed =
      +[](VkDevice, uint32_t, const VkMappedMemoryRange *) -> VkResult {
    return VK_SUCCESS;
  };
  void *mapped = storage.data();
  vk.vkInvalidateMappedMemoryRanges = fail;
  auto result = map_memory(*device, *alloc, &mapped);
  ASSERT_EQ(result.status, RhiResult::out_of_memory);
  ASSERT_TRUE(result.cause);
  try {
    std::rethrow_exception(result.cause);
  } catch (const BackendRuntimeError &failure) {
    EXPECT_EQ(failure.operation(), "vkInvalidateMappedMemoryRanges");
  }
  EXPECT_EQ(mapped, nullptr);
  EXPECT_EQ(unmaps, 1);
  vk.vkInvalidateMappedMemoryRanges = succeed;
  ASSERT_EQ(device->map_range(alloc->get_ptr(4), 4, &mapped),
            RhiResult::success);
  vk.vkFlushMappedMemoryRanges = fail;
  try {
    device->unmap(*alloc);
    FAIL() << "Expected flush failure";
  } catch (const BackendRuntimeError &failure) {
    EXPECT_EQ(failure.operation(), "vkFlushMappedMemoryRanges");
    EXPECT_EQ(failure.backend_code(), VK_ERROR_OUT_OF_HOST_MEMORY);
  }
  EXPECT_EQ(unmaps, 2);
  vk.vkFlushMappedMemoryRanges = succeed;
  ASSERT_EQ(device->map(*alloc, &mapped), RhiResult::success);
  device->unmap(*alloc);
  EXPECT_EQ(unmaps, 3);
}

TEST(VulkanPipelineDiagnostics, PackedReadbackPreservesRecordingFailure) {
  if (!VulkanLoader::instance().init())
    GTEST_SKIP() << "Vulkan device unavailable";
  VulkanDeviceCreator creator(VulkanDeviceCreator::Params{});
  auto *device = creator.device();
  auto [source, src_status] = device->allocate_memory_unique(
      {16, true, true, false, AllocUsage::Storage});
  auto [staging, dst_status] = device->allocate_memory_unique(
      {16, false, true, false, AllocUsage::None});
  ASSERT_EQ(src_status, RhiResult::success);
  ASSERT_EQ(dst_status, RhiResult::success);
  auto src = source->get_ptr(0), dst = staging->get_ptr(0);
  int value = 37, observed = 0;
  void *out = &observed;
  const void *input = &value;
  size_t size = sizeof(value);
  ASSERT_EQ(device->upload_data(&src, &input, &size), RhiResult::success);
  auto &vk = const_cast<VolkDeviceTable &>(device->vk_device().functions());
  {
    struct Restore {
      VolkDeviceTable &vk;
      PFN_vkBeginCommandBuffer begin;
      ~Restore() { vk.vkBeginCommandBuffer = begin; }
    } restore{vk, vk.vkBeginCommandBuffer};
    vk.vkBeginCommandBuffer = fail_begin;
    for (auto transfer : {readback_data(*device, &src, &out, &size),
                          upload_data(*device, &src, &input, &size)}) {
      EXPECT_EQ(transfer.status, RhiResult::out_of_memory);
      try {
        transfer.check("Vulkan transfer");
        FAIL() << "Expected the original recording failure";
      } catch (const BackendRuntimeError &error) {
        EXPECT_EQ(error.operation(), "vkBeginCommandBuffer");
        EXPECT_EQ(error.backend_code(), VK_ERROR_OUT_OF_HOST_MEMORY);
      }
    }
    EXPECT_EQ(device->readback_data_packed(&src, &out, &size, 1, dst, 16),
              RhiResult::out_of_memory);
    try {
      readback_packed(*device, &src, &out, &size, 1, dst, 16);
      FAIL() << "Expected a recording failure";
    } catch (const BackendRuntimeError &error) {
      EXPECT_EQ(error.operation(), "vkBeginCommandBuffer");
      EXPECT_EQ(error.backend_code(), VK_ERROR_OUT_OF_HOST_MEMORY);
    }
  }
  ASSERT_EQ(readback_packed(*device, &src, &out, &size, 1, dst, 16),
            RhiResult::success);
  EXPECT_EQ(observed, value);
  // Inject a submit failure without submitting work or losing the device.
  auto submit = vk.vkQueueSubmit;
  vk.vkQueueSubmit = [](VkQueue, uint32_t, const VkSubmitInfo *, VkFence) {
    return VK_ERROR_DEVICE_LOST;
  };
  auto result = readback_data(*device, &src, &out, &size);
  vk.vkQueueSubmit = submit;
  try {
    result.check("Reading GFX sparse diagnostics at synchronization");
    FAIL() << "Expected the original Vulkan submit error";
  } catch (const BackendRuntimeError &error) {
    EXPECT_EQ(error.operation(), "vkQueueSubmit");
    EXPECT_EQ(error.backend_code(), VK_ERROR_DEVICE_LOST);
    EXPECT_NE(std::string(error.what()).find("Reading GFX sparse diagnostics"),
              std::string::npos);
  }
}

TEST(VulkanPipelineDiagnostics, DeviceSelectionFailureCanBeRetried) {
  if (!VulkanLoader::instance().init() ||
      !VulkanLoader::instance().check_vulkan_device())
    GTEST_SKIP() << "Vulkan device unavailable";
  VulkanDeviceCreator::Params params{};
  params.device_index = UINT32_MAX;
  try {
    VulkanDeviceCreator invalid(params);
    FAIL() << "Expected an unavailable device index";
  } catch (const std::invalid_argument &error) {
    EXPECT_NE(std::string(error.what()).find("index 4294967295, enumerated"),
              std::string::npos);
  }
  params.device_index.reset();
  EXPECT_NO_THROW({ VulkanDeviceCreator valid(params); });
}

TEST(VulkanPipelineDiagnostics,
     RecordingFailureCannotPublishOrRecycleCommands) {
  if (!VulkanLoader::instance().init() ||
      !VulkanLoader::instance().check_vulkan_device())
    GTEST_SKIP() << "Vulkan device unavailable";

  VulkanDeviceCreator creator(VulkanDeviceCreator::Params{});
  auto *device = creator.device();
  auto *stream = device->get_compute_stream();
  auto reporter = std::make_shared<FailureRecorder>();
  device->set_backend_fault_reporter(reporter);
  auto &table = const_cast<VolkDeviceTable &>(device->vk_device().functions());
  struct Restore {
    VolkDeviceTable &table;
    VolkDeviceTable original;
    ~Restore() {
      table = original;
    }
  } restore{table, table};

  table.vkBeginCommandBuffer = fail_begin;
  auto [failed, result] = stream->new_command_list_unique();
  EXPECT_EQ(result, RhiResult::out_of_memory);
  EXPECT_FALSE(failed);
  EXPECT_EQ(reporter->operation, "vkBeginCommandBuffer");
  try {
    create_command_list_checked(*stream, "recording a graph");
    FAIL() << "A failed begin must not return a command list";
  } catch (const BackendRuntimeError &error) {
    EXPECT_EQ(error.backend_code(), VK_ERROR_OUT_OF_HOST_MEMORY);
    EXPECT_NE(
        std::string(error.what())
            .find(
                "recording a graph: vkBeginCommandBuffer returned VkResult -1"),
        std::string::npos);
  }
  EXPECT_EQ(reporter->reports, 2);

  table.vkBeginCommandBuffer = restore.original.vkBeginCommandBuffer;
  auto commands = create_command_list_checked(*stream, "test recording");
  auto *list = static_cast<VulkanCommandList *>(commands.get());
  auto buffer = list->vk_command_buffer();
  end_calls = 0;
  table.vkEndCommandBuffer = fail_end;
  EXPECT_THROW(stream->submit(list), BackendRuntimeError);
  EXPECT_EQ(reporter->operation, "vkEndCommandBuffer");
  EXPECT_FALSE(buffer->reusable);
  table.vkEndCommandBuffer = restore.original.vkEndCommandBuffer;
  EXPECT_THROW(list->finalize(), BackendRuntimeError);
  EXPECT_EQ(end_calls, 1);
  EXPECT_EQ(reporter->reports, 3);
  commands.reset();
  buffer.reset();

  commands = create_command_list_checked(*stream, "test abandonment");
  buffer =
      static_cast<VulkanCommandList *>(commands.get())->vk_command_buffer();
  table.vkResetCommandBuffer = fail_reset;
  commands.reset();
  EXPECT_FALSE(buffer->reusable);
  EXPECT_EQ(reporter->operation, "vkResetCommandBuffer");
  EXPECT_EQ(reporter->reports, 4);
  table.vkResetCommandBuffer = restore.original.vkResetCommandBuffer;
  buffer.reset();

  auto fence =
      vkapi::create_fence(device->vk_device(), VK_FENCE_CREATE_SIGNALED_BIT);
  VulkanStreamSemaphoreObject completion(reporter, nullptr, fence);
  table.vkWaitForFences = fail_wait;
  try {
    completion.wait();
    FAIL() << "Expected fence failure";
  } catch (const BackendRuntimeError &error) {
    EXPECT_EQ(error.operation(), "vkWaitForFences");
    EXPECT_EQ(error.backend_code(), VK_ERROR_OUT_OF_HOST_MEMORY);
    EXPECT_NE(
        std::string(error.what()).find("vkWaitForFences returned VkResult -1"),
        std::string::npos);
  }
  table.vkWaitForFences = restore.original.vkWaitForFences;
  EXPECT_TRUE(completion.wait());
  commands = create_command_list_checked(*stream, "retry");
  EXPECT_NO_THROW(stream->submit_synced(commands.get()));
}
}  // namespace
}  // namespace taichi::lang::vulkan
#endif
