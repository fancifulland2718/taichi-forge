#include "gtest/gtest.h"
#include "taichi/codegen/spirv/spirv_ir_builder.h"
#include "taichi/rhi/vulkan/vulkan_device.h"
#include "taichi/rhi/vulkan/vulkan_device_creator.h"
#include "taichi/rhi/vulkan/vulkan_loader.h"
#include "taichi/runtime/native_array_contract.h"
#include "taichi/runtime/vulkan_graphics_pass.h"
#include "taichi/runtime/vulkan_ray_query.h"
#include <limits>
#include "tests/cpp/aot/gfx_utils.h"

#if defined(TI_WITH_CUDA)
#include "taichi/program/program.h"
#include "taichi/rhi/cuda/cuda_context.h"
#include "taichi/rhi/cuda/cuda_device.h"
#include "taichi/rhi/cuda/cuda_driver.h"
#include "taichi/rhi/interop/vulkan_cuda_interop.h"
#endif

#include <array>
#include <atomic>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

using namespace taichi;
using namespace lang;

TEST(VulkanRayQueryPacket, QualifiesSubrangesWithoutAProgram) {
  if (!vulkan::is_vulkan_api_available())
    GTEST_SKIP();
  vulkan::VulkanDeviceCreator creator(vulkan::VulkanDeviceCreator::Params{});
  auto *device = creator.device();
  auto [allocation, result] = device->allocate_memory_unique(
      {128, false, false, false, AllocUsage::Storage});
  ASSERT_EQ(result, RhiResult::success);
  std::array<VulkanRayQueryPacket::Binding, 3> bindings{{
      {allocation->get_ptr(4), 32},
      {allocation->get_ptr(68), 16},
      {allocation->get_ptr(100), 16},
  }};
  const auto packet =
      prepare_vulkan_ray_query_packet(device, 1, true, bindings);
  EXPECT_EQ(packet.variant, 3u);
  for (unsigned i = 0; i < 3; ++i) {
    EXPECT_EQ(
        packet.shader_bindings[i].pointer.offset + packet.parameters[i + 1] * 4,
        bindings[i].pointer.offset);
    EXPECT_EQ(packet.shader_bindings[i].bytes - packet.parameters[i + 1] * 4,
              bindings[i].bytes);
  }
  auto invalid = bindings;
  invalid[1].pointer.offset = 20;  // Logical output overlaps the ray.
  EXPECT_ANY_THROW(prepare_vulkan_ray_query_packet(device, 1, true, invalid));
  invalid = bindings;
  invalid[0].pointer.device = nullptr;
  EXPECT_ANY_THROW(prepare_vulkan_ray_query_packet(device, 1, true, invalid));
  invalid = bindings;
  invalid[0].pointer.offset = (std::numeric_limits<std::uint64_t>::max)() - 3;
  EXPECT_ANY_THROW(prepare_vulkan_ray_query_packet(device, 1, true, invalid));
}

namespace {

std::unordered_set<uint32_t> spirv_capabilities(
    const std::vector<uint32_t> &module) {
  std::unordered_set<uint32_t> capabilities;
  for (std::size_t offset = 5; offset < module.size();) {
    const uint32_t instruction = module[offset];
    const uint32_t word_count = instruction >> 16;
    const uint32_t opcode = instruction & 0xffffu;
    if (word_count == 0 || offset + word_count > module.size()) {
      break;
    }
    if (opcode == spv::OpCapability && word_count == 2) {
      capabilities.insert(module[offset + 1]);
    }
    offset += word_count;
  }
  return capabilities;
}

bool spirv_contains_string(const std::vector<uint32_t> &module,
                           std::string_view expected) {
  const std::string_view bytes(
      reinterpret_cast<const char *>(module.data()),
      module.size() * sizeof(uint32_t));
  return bytes.find(expected) != std::string_view::npos;
}

std::size_t spirv_decoration_count(const std::vector<uint32_t> &module,
                                   spv::Decoration expected) {
  std::size_t count = 0;
  for (std::size_t offset = 5; offset < module.size();) {
    const uint32_t instruction = module[offset];
    const uint32_t word_count = instruction >> 16;
    const uint32_t opcode = instruction & 0xffffu;
    if (word_count == 0 || offset + word_count > module.size()) {
      break;
    }
    if (opcode == spv::OpDecorate && word_count >= 3 &&
        module[offset + 2] == static_cast<uint32_t>(expected)) {
      ++count;
    }
    offset += word_count;
  }
  return count;
}

std::vector<uint32_t> make_spirv_header(
    const DeviceCapabilityConfig &caps) {
  spirv::IRBuilder builder(Arch::vulkan, &caps);
  builder.init_header();
  return builder.finalize();
}

std::vector<uint32_t> make_indirect_packet_writer(
    const DeviceCapabilityConfig &caps) {
  spirv::IRBuilder builder(Arch::vulkan, &caps);
  builder.init_header();
  const auto u32 = builder.u32_type();
  const auto source = builder.buffer_argument(u32, 0, 0, "source");
  const auto control = builder.buffer_argument(u32, 0, 1, "control");
  const auto function = builder.new_function();
  builder.start_function(function);

  const auto zero = builder.uint_immediate_number(u32, 0);
  const auto one = builder.uint_immediate_number(u32, 1);
  const auto two = builder.uint_immediate_number(u32, 2);
  const auto group_count =
      builder.load_variable(builder.struct_array_access(u32, source, zero), u32);
  builder.store_variable(builder.struct_array_access(u32, control, zero),
                         group_count);
  builder.store_variable(builder.struct_array_access(u32, control, one), one);
  builder.store_variable(builder.struct_array_access(u32, control, two), one);
  builder.make_inst(spv::OpReturn);
  builder.make_inst(spv::OpFunctionEnd);

  std::vector<spirv::Value> interfaces;
  if (caps.get(DeviceCapability::spirv_version) > 0x10300) {
    interfaces = {source, control};
  }
  builder.commit_kernel_function(function, "main", std::move(interfaces),
                                 {1, 1, 1});
  return builder.finalize();
}

std::vector<uint32_t> make_indirect_target(const DeviceCapabilityConfig &caps,
                                           bool declare_unused_buffer = false) {
  spirv::IRBuilder builder(Arch::vulkan, &caps);
  builder.init_header();
  const auto u32 = builder.u32_type();
  const auto output = builder.buffer_argument(u32, 0, 0, "output");
  spirv::Value unused;
  if (declare_unused_buffer)
    unused = builder.buffer_argument(u32, 0, 5, "unused_legacy_binding");
  const auto function = builder.new_function();
  builder.start_function(function);

  const auto global_index = builder.get_global_invocation_id(0);
  const auto value =
      builder.add(global_index, builder.uint_immediate_number(u32, 1));
  builder.store_variable(
      builder.struct_array_access(u32, output, global_index), value);
  builder.make_inst(spv::OpReturn);
  builder.make_inst(spv::OpFunctionEnd);

  std::vector<spirv::Value> interfaces;
  if (caps.get(DeviceCapability::spirv_version) > 0x10300) {
    interfaces = {output};
    if (declare_unused_buffer)
      interfaces.push_back(unused);
  }
  builder.commit_kernel_function(function, "main", std::move(interfaces),
                                 {1, 1, 1});
  return builder.finalize();
}

#if defined(TI_WITH_CUDA)
class CudaInteropStream {
 public:
  CudaInteropStream() {
    auto context_guard = CUDAContext::get_instance().get_guard();
    CUDADriver::get_instance().stream_create(&stream_, CU_STREAM_NON_BLOCKING);
  }

  ~CudaInteropStream() {
    if (stream_ == nullptr) {
      return;
    }
    try {
      auto context_guard = CUDAContext::get_instance().get_guard();
      CUDADriver::get_instance().stream_synchronize(stream_);
      CUDADriver::get_instance().stream_destroy(stream_);
    } catch (...) {
    }
  }

  CUstream get() const noexcept {
    return stream_;
  }

 private:
  CUstream stream_{nullptr};
};

class CudaInteropAddKernel {
 public:
  CudaInteropAddKernel() {
    static constexpr char kPtx[] = R"ptx(
.version 6.4
.target sm_75
.address_size 64

.visible .entry add_constant(
    .param .u64 data,
    .param .u32 count,
    .param .u32 increment)
{
    .reg .pred %p<2>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<4>;

    ld.param.u64 %rd1, [data];
    ld.param.u32 %r1, [count];
    ld.param.u32 %r2, [increment];
    mov.u32 %r3, %tid.x;
    setp.ge.u32 %p1, %r3, %r1;
    @%p1 bra DONE;
    mul.wide.u32 %rd2, %r3, 4;
    add.s64 %rd3, %rd1, %rd2;
    ld.global.u32 %r4, [%rd3];
    add.u32 %r4, %r4, %r2;
    st.global.u32 [%rd3], %r4;
DONE:
    ret;
}
)ptx";
    auto context_guard = CUDAContext::get_instance().get_guard();
    auto &driver = CUDADriver::get_instance();
    driver.module_load_data_ex(&module_, kPtx, 0, nullptr, nullptr);
    driver.module_get_function(&function_, module_, "add_constant");
  }

  ~CudaInteropAddKernel() {
    if (module_ != nullptr) {
      auto context_guard = CUDAContext::get_instance().get_guard();
      CUDADriver::get_instance().module_unload(module_);
    }
  }

  void launch(void *data, uint32_t count, uint32_t increment, CUstream stream) {
    void *data_arg = data;
    void *args[] = {&data_arg, &count, &increment};
    CUDADriver::get_instance().launch_kernel(function_, 1, 1, 1, count, 1, 1, 0,
                                             stream, args, nullptr);
  }

 private:
  void *module_{nullptr};
  void *function_{nullptr};
};
#endif

}  // namespace

TEST(VulkanDeviceCapabilityTest, PromotedCoreFeaturesDoNotNeedExtensionNames) {
  EXPECT_EQ(vulkan::detail::select_instance_api_version(
                VK_API_VERSION_1_3, VK_API_VERSION_1_1),
            VK_API_VERSION_1_1);
  EXPECT_EQ(vulkan::detail::select_instance_api_version(
                VK_API_VERSION_1_1, VK_API_VERSION_1_3),
            VK_API_VERSION_1_1);
  EXPECT_FALSE(vulkan::detail::uses_core_physical_device_features2(
      VK_API_VERSION_1_0));
  EXPECT_TRUE(vulkan::detail::uses_core_physical_device_features2(
      VK_API_VERSION_1_1));

  EXPECT_FALSE(vulkan::detail::supports_physical_device_features2(
      VK_API_VERSION_1_0, false));
  EXPECT_TRUE(vulkan::detail::supports_physical_device_features2(
      VK_API_VERSION_1_0, true));
  EXPECT_TRUE(vulkan::detail::supports_physical_device_features2(
      VK_API_VERSION_1_1, false));

  EXPECT_FALSE(
      vulkan::detail::supports_8bit_storage(VK_API_VERSION_1_1, false));
  EXPECT_TRUE(
      vulkan::detail::supports_8bit_storage(VK_API_VERSION_1_1, true));
  EXPECT_TRUE(
      vulkan::detail::supports_8bit_storage(VK_API_VERSION_1_2, false));

  EXPECT_FALSE(vulkan::detail::supports_shader_atomic_int64(
      VK_API_VERSION_1_1, false));
  EXPECT_TRUE(vulkan::detail::supports_shader_atomic_int64(
      VK_API_VERSION_1_1, true));
  EXPECT_TRUE(vulkan::detail::supports_shader_atomic_int64(
      VK_API_VERSION_1_2, false));
}

TEST(VulkanDeviceCapabilityTest,
     Vulkan12ChainPreservesSelectedBitsAndOtherNodes) {
  VkPhysicalDevice8BitStorageFeatures storage{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES};
  VkPhysicalDevice16BitStorageFeatures keep{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
  VkPhysicalDeviceShaderAtomicInt64Features atomic{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES};
  VkPhysicalDeviceDescriptorIndexingFeatures indexing{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES};
  VkPhysicalDeviceShaderFloat16Int8Features narrow{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
  VkPhysicalDeviceShaderAtomicFloat2FeaturesEXT keep_tail{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_2_FEATURES_EXT};
  VkPhysicalDeviceBufferDeviceAddressFeatures address{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES};
  storage.pNext = &keep;
  keep.pNext = &atomic;
  atomic.pNext = &indexing;
  indexing.pNext = &narrow;
  narrow.pNext = &keep_tail;
  keep_tail.pNext = &address;
  storage.storageBuffer8BitAccess = VK_TRUE;
  keep.storageBuffer16BitAccess = VK_TRUE;
  atomic.shaderBufferInt64Atomics = VK_TRUE;
  indexing.shaderStorageBufferArrayNonUniformIndexing = VK_TRUE;
  indexing.descriptorBindingStorageBufferUpdateAfterBind = VK_TRUE;
  indexing.runtimeDescriptorArray = VK_TRUE;
  narrow.shaderFloat16 = VK_TRUE;
  keep_tail.shaderBufferFloat16AtomicAdd = VK_TRUE;
  address.bufferDeviceAddress = VK_TRUE;
  VkPhysicalDeviceVulkan12Features enabled{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  enabled.drawIndirectCount = VK_TRUE;
  enabled.descriptorIndexing = VK_TRUE;
  enabled.shaderInt8 =
      VK_TRUE;  // Exact selected false must replace this value.
  auto *chain = vulkan::detail::fold_vulkan12_feature_chain(&storage, enabled);
  EXPECT_EQ(chain, &enabled);
  EXPECT_EQ(enabled.pNext, &keep);
  EXPECT_EQ(keep.pNext, &keep_tail);
  EXPECT_EQ(keep_tail.pNext, nullptr);
  EXPECT_TRUE(keep.storageBuffer16BitAccess);
  EXPECT_TRUE(keep_tail.shaderBufferFloat16AtomicAdd);
  EXPECT_TRUE(enabled.drawIndirectCount);
  EXPECT_TRUE(enabled.descriptorIndexing);
  EXPECT_TRUE(enabled.storageBuffer8BitAccess);
  EXPECT_FALSE(enabled.uniformAndStorageBuffer8BitAccess);
  EXPECT_FALSE(enabled.storagePushConstant8);
  EXPECT_TRUE(enabled.shaderBufferInt64Atomics);
  EXPECT_FALSE(enabled.shaderSharedInt64Atomics);
  EXPECT_TRUE(enabled.shaderFloat16);
  EXPECT_FALSE(enabled.shaderInt8);
  EXPECT_TRUE(enabled.shaderStorageBufferArrayNonUniformIndexing);
  EXPECT_TRUE(enabled.descriptorBindingStorageBufferUpdateAfterBind);
  EXPECT_TRUE(enabled.runtimeDescriptorArray);
  EXPECT_FALSE(enabled.descriptorBindingUniformBufferUpdateAfterBind);
  EXPECT_FALSE(enabled.shaderSampledImageArrayNonUniformIndexing);
  EXPECT_TRUE(enabled.bufferDeviceAddress);
  EXPECT_FALSE(enabled.bufferDeviceAddressCaptureReplay);
  EXPECT_FALSE(enabled.bufferDeviceAddressMultiDevice);
  EXPECT_FALSE(enabled.timelineSemaphore);
}

TEST(VulkanDeviceCapabilityTest, EmptyVulkan12ChainKeepsExplicitCoreFeatures) {
  VkPhysicalDeviceVulkan12Features enabled{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  enabled.drawIndirectCount = VK_TRUE;
  EXPECT_EQ(vulkan::detail::fold_vulkan12_feature_chain(nullptr, enabled),
            &enabled);
  EXPECT_EQ(enabled.pNext, nullptr);
  EXPECT_TRUE(enabled.drawIndirectCount);
  EXPECT_FALSE(enabled.descriptorIndexing);
}

TEST(VulkanDeviceCapabilityTest, AtomicFloat2FeaturesMapIndependently) {
  VkPhysicalDeviceShaderAtomicFloat2FeaturesEXT features{};
  features.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_2_FEATURES_EXT;
  features.shaderBufferFloat16AtomicAdd = VK_TRUE;
  features.shaderBufferFloat64AtomicMinMax = VK_TRUE;
  features.shaderSharedFloat16AtomicMinMax = VK_TRUE;
  features.shaderSharedFloat32AtomicMinMax = VK_TRUE;

  DeviceCapabilityConfig caps;
  vulkan::detail::record_shader_atomic_float2_capabilities(caps, features);

  EXPECT_EQ(caps.get(DeviceCapability::spirv_has_atomic_float16_add), 1u);
  EXPECT_EQ(caps.get(DeviceCapability::spirv_has_atomic_float64_minmax), 1u);
  EXPECT_EQ(caps.get(DeviceCapability::spirv_has_atomic_float_add), 0u);
  EXPECT_EQ(caps.get(DeviceCapability::spirv_has_atomic_float16), 0u);
  EXPECT_EQ(caps.get(DeviceCapability::spirv_has_atomic_float16_minmax), 0u);
  EXPECT_EQ(caps.get(DeviceCapability::spirv_has_atomic_float_minmax), 0u);
  EXPECT_EQ(caps.get(DeviceCapability::spirv_has_shared_atomic_float16_add), 0u);
  EXPECT_EQ(caps.get(DeviceCapability::spirv_has_shared_atomic_float16_minmax), 1u);
  EXPECT_EQ(caps.get(DeviceCapability::spirv_has_shared_atomic_float_minmax), 1u);
  EXPECT_EQ(caps.get(DeviceCapability::spirv_has_shared_atomic_float64_minmax), 0u);
}

TEST(VulkanDeviceCapabilityTest, SharedAtomicFeaturesRemainIndependent) {
  VkPhysicalDeviceShaderAtomicInt64Features atomic{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES};
  atomic.shaderSharedInt64Atomics = VK_TRUE;
  VkPhysicalDeviceVulkan12Features enabled{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  vulkan::detail::fold_vulkan12_feature_chain(&atomic, enabled);
  EXPECT_TRUE(enabled.shaderSharedInt64Atomics);
  EXPECT_FALSE(enabled.shaderBufferInt64Atomics);

  DeviceCapabilityConfig caps;
  caps.set(DeviceCapability::spirv_version, 0x10300);
  caps.set(DeviceCapability::spirv_has_float16, true);
  caps.set(DeviceCapability::spirv_has_float64, true);
  caps.set(DeviceCapability::spirv_has_shared_atomic_float16_add, true);
  caps.set(DeviceCapability::spirv_has_shared_atomic_float_add, true);
  caps.set(DeviceCapability::spirv_has_shared_atomic_float64_minmax, true);
  const auto module = make_spirv_header(caps);
  const auto capabilities = spirv_capabilities(module);
  EXPECT_TRUE(capabilities.count(spv::CapabilityAtomicFloat16AddEXT));
  EXPECT_TRUE(capabilities.count(spv::CapabilityAtomicFloat32AddEXT));
  EXPECT_TRUE(capabilities.count(spv::CapabilityAtomicFloat64MinMaxEXT));
  EXPECT_TRUE(spirv_contains_string(module, "SPV_EXT_shader_atomic_float_add"));
  EXPECT_TRUE(spirv_contains_string(module, "SPV_EXT_shader_atomic_float16_add"));
  EXPECT_TRUE(spirv_contains_string(module, "SPV_EXT_shader_atomic_float_min_max"));
}

TEST(VulkanDeviceCapabilityTest, AtomicFloatHeaderMatchesScalarWidth) {
  DeviceCapabilityConfig caps;
  caps.set(DeviceCapability::spirv_version, 0x10300);
  caps.set(DeviceCapability::spirv_has_float16, true);
  caps.set(DeviceCapability::spirv_has_float64, true);
  caps.set(DeviceCapability::spirv_has_atomic_float16_add, true);
  caps.set(DeviceCapability::spirv_has_atomic_float64_minmax, true);

  const auto module = make_spirv_header(caps);
  const auto capabilities = spirv_capabilities(module);
  EXPECT_TRUE(capabilities.count(spv::CapabilityAtomicFloat16AddEXT));
  EXPECT_TRUE(capabilities.count(spv::CapabilityAtomicFloat64MinMaxEXT));
  EXPECT_FALSE(capabilities.count(spv::CapabilityAtomicFloat32AddEXT));
  EXPECT_TRUE(
      spirv_contains_string(module, "SPV_EXT_shader_atomic_float16_add"));
  EXPECT_TRUE(
      spirv_contains_string(module, "SPV_EXT_shader_atomic_float_min_max"));
  EXPECT_FALSE(
      spirv_contains_string(module, "SPV_EXT_shader_atomic_float_add"));

  DeviceCapabilityConfig float64_add_caps;
  float64_add_caps.set(DeviceCapability::spirv_version, 0x10300);
  float64_add_caps.set(DeviceCapability::spirv_has_float64, true);
  float64_add_caps.set(DeviceCapability::spirv_has_atomic_float64_add, true);
  const auto float64_add_module = make_spirv_header(float64_add_caps);
  EXPECT_TRUE(spirv_contains_string(float64_add_module,
                                   "SPV_EXT_shader_atomic_float_add"));
}

TEST(VulkanDeviceCapabilityTest, ImageTypesDeclareRequiredCapabilities) {
  DeviceCapabilityConfig caps;
  caps.set(DeviceCapability::spirv_version, 0x10300);
  caps.set(DeviceCapability::spirv_has_storage_image_extended_formats, true);

  spirv::IRBuilder builder(Arch::vulkan, &caps);
  builder.init_header();
  builder.texture_argument(/*num_channels=*/4, /*num_dimensions=*/1,
                           /*descriptor_set=*/0, /*binding=*/0);
  builder.storage_image_argument(
      /*num_channels=*/4, /*num_dimensions=*/1, /*descriptor_set=*/0,
      /*binding=*/1, BufferFormat::r16f);

  const auto capabilities = spirv_capabilities(builder.finalize());
  EXPECT_TRUE(capabilities.count(spv::CapabilitySampled1D));
  EXPECT_TRUE(capabilities.count(spv::CapabilityImage1D));
  EXPECT_TRUE(
      capabilities.count(spv::CapabilityStorageImageExtendedFormats));
}

TEST(VulkanDeviceCapabilityTest,
     SampledImageArrayMarksDynamicResourceNonUniform) {
  DeviceCapabilityConfig caps;
  caps.set(DeviceCapability::spirv_version, 0x10300);
  caps.set(DeviceCapability::
               spirv_has_sampled_image_array_non_uniform_indexing,
           true);

  spirv::IRBuilder builder(Arch::vulkan, &caps);
  builder.init_header();
  const auto textures = builder.texture_array_argument(
      /*num_channels=*/4, /*num_dimensions=*/2, /*descriptor_set=*/0,
      /*binding=*/0, /*array_count=*/3);
  const auto function = builder.new_function();
  builder.start_function(function);
  const auto lane = builder.get_global_invocation_id(0);
  const auto selected = builder.texture_array_access(
      textures, lane, /*num_dimensions=*/2);
  const auto float_zero =
      builder.float_immediate_number(builder.f32_type(), 0.0);
  const auto int_zero = builder.int_immediate_number(builder.i32_type(), 0);
  builder.sample_texture(selected, {float_zero, float_zero}, float_zero);
  builder.fetch_texel(selected, {int_zero, int_zero}, int_zero);
  builder.make_inst(spv::OpReturn);
  builder.make_inst(spv::OpFunctionEnd);
  builder.commit_kernel_function(function, "main", {}, {1, 1, 1});

  const auto module = builder.finalize();
  const auto capabilities = spirv_capabilities(module);
  EXPECT_TRUE(capabilities.count(spv::CapabilityShaderNonUniform));
  EXPECT_TRUE(
      capabilities.count(spv::CapabilitySampledImageArrayNonUniformIndexing));
  EXPECT_TRUE(spirv_contains_string(module, "SPV_EXT_descriptor_indexing"));
  // Index, selected pointer, and both loaded sampled-image operands.
  EXPECT_GE(spirv_decoration_count(module, spv::DecorationNonUniform), 4u);
}

TEST(VulkanDeviceTest, IndependentDevicesKeepDispatchAlive) {
  if (!vulkan::is_vulkan_api_available()) {
    GTEST_SKIP() << "No Vulkan compute device";
  }
  const auto fill_and_read = [](vulkan::VulkanDevice *device, uint32_t value) {
    Device::AllocParams params;
    params.size = 4 * sizeof(uint32_t);
    params.host_read = params.host_write = true;
    params.usage = AllocUsage::Storage;
    auto [allocation, allocated] = device->allocate_memory_unique(params);
    ASSERT_EQ(allocated, RhiResult::success);
    auto *stream = device->get_compute_stream();
    auto [commands, recorded] = stream->new_command_list_unique();
    ASSERT_EQ(recorded, RhiResult::success);
    commands->buffer_fill(allocation->get_ptr(), params.size, value);
    ASSERT_TRUE(stream->submit_synced(commands.get()));
    void *mapped = nullptr;
    ASSERT_EQ(device->map(*allocation, &mapped), RhiResult::success);
    for (size_t i = 0; i < 4; ++i) {
      EXPECT_EQ(static_cast<uint32_t *>(mapped)[i], value);
    }
    device->unmap(*allocation);
  };

  for (bool destroy_first : {false, true}) {
    auto first = std::make_unique<vulkan::VulkanDeviceCreator>(
        vulkan::VulkanDeviceCreator::Params{});
    fill_and_read(first->device(), 3);
    auto second = std::make_unique<vulkan::VulkanDeviceCreator>(
        vulkan::VulkanDeviceCreator::Params{});
    // Each runtime retains its own driver table, including resource deleters.
    EXPECT_NE(&first->device()->vk_device().functions(),
              &second->device()->vk_device().functions());
    std::thread first_work([&] { fill_and_read(first->device(), 7); });
    std::thread second_work([&] { fill_and_read(second->device(), 11); });
    first_work.join();
    second_work.join();
    if (destroy_first) {
      first.reset();
      fill_and_read(second->device(), 13);
    } else {
      second.reset();
      fill_and_read(first->device(), 17);
    }
  }
}

TEST(VulkanDeviceTest, NativeStorageRangesExcludeAllocationPadding) {
  if (!vulkan::is_vulkan_api_available())
    GTEST_SKIP() << "No Vulkan compute device";
  vulkan::VulkanDeviceCreator creator({});
  auto *device = creator.device();
  constexpr size_t bytes = 20;
  auto [buffer, status] = device->allocate_memory_unique(
      {bytes, false, false, false, AllocUsage::Storage});
  ASSERT_EQ(status, RhiResult::success);
  const auto [memory, offset, allocated] =
      device->get_vkmemory_offset_size(*buffer);
  EXPECT_GE(allocated, bytes);
  EXPECT_EQ(device->get_vkbuffer_size(*buffer), bytes);
  EXPECT_EQ(resolve_native_storage_range(Arch::vulkan, buffer->get_ptr(), bytes).bytes,
            bytes);
  EXPECT_THROW(resolve_native_storage_range(Arch::vulkan, buffer->get_ptr(), bytes + 1),
               std::invalid_argument);
  EXPECT_THROW(resolve_native_storage_range(Arch::vulkan, buffer->get_ptr(bytes), 1),
               std::invalid_argument);
}

TEST(VulkanDeviceTest, NativeStorageRangesTrackAliasedBufferMemory) {
  if (!vulkan::is_vulkan_api_available()) {
    GTEST_SKIP() << "No Vulkan compute device";
  }
  vulkan::VulkanDeviceCreator creator({});
  auto *device = creator.device();
  const auto &handle = device->vk_device();
  const auto &vk = handle.functions();
  // Retire RHI imports first, then the external buffers and their shared
  // memory.
  struct Storage {
    vulkan::VulkanDevice *device;
    std::array<VkBuffer, 3> buffers{};
    VkDeviceMemory memory{VK_NULL_HANDLE};
    std::vector<DeviceAllocation> imports;
    ~Storage() {
      for (auto allocation : imports)
        device->dealloc_memory(allocation);
      const auto &handle = device->vk_device();
      for (auto buffer : buffers)
        if (buffer)
          handle.functions().vkDestroyBuffer(handle, buffer, nullptr);
      if (memory)
        handle.functions().vkFreeMemory(handle, memory, nullptr);
    }
  } storage{device};
  VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  info.size = 64;
  info.usage =
      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
  info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  for (auto &buffer : storage.buffers)
    ASSERT_EQ(vk.vkCreateBuffer(handle, &info, nullptr, &buffer), VK_SUCCESS);
  VkMemoryRequirements requirements{};
  vk.vkGetBufferMemoryRequirements(handle, storage.buffers[0], &requirements);
  VkPhysicalDeviceMemoryProperties properties{};
  handle.instance_functions().vkGetPhysicalDeviceMemoryProperties(
      device->vk_physical_device(), &properties);
  uint32_t memory_type = 0;
  while (memory_type < properties.memoryTypeCount &&
         !(requirements.memoryTypeBits & (uint32_t(1) << memory_type)))
    ++memory_type;
  ASSERT_LT(memory_type, properties.memoryTypeCount);
  const auto stride = ((requirements.size + requirements.alignment - 1) /
                       requirements.alignment) *
                      requirements.alignment;
  VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  allocation.allocationSize = 2 * stride;
  allocation.memoryTypeIndex = memory_type;
  ASSERT_EQ(vk.vkAllocateMemory(handle, &allocation, nullptr, &storage.memory),
            VK_SUCCESS);
  for (std::size_t i = 0; i < storage.buffers.size(); ++i) {
    const VkDeviceSize offset = i == 2 ? stride : 0;
    ASSERT_EQ(vk.vkBindBufferMemory(handle, storage.buffers[i], storage.memory,
                                    offset),
              VK_SUCCESS);
    storage.imports.push_back(device->import_vkbuffer(
        vkapi::create_buffer(handle, storage.buffers[i], info.usage), info.size,
        storage.memory, offset, AllocUsage::Storage | AllocUsage::Indirect));
  }
  const auto range = [&](std::size_t i) {
    return resolve_native_storage_range(Arch::vulkan,
                                        storage.imports[i].get_ptr(), 64);
  };
  const auto first = range(0);
  EXPECT_NE(first.buffer, range(1).buffer);
  EXPECT_EQ(first.memory, range(1).memory);
  EXPECT_FALSE(first.proven_disjoint(range(1)));
  EXPECT_TRUE(first.proven_same_range(range(1)));
  EXPECT_TRUE(first.proven_disjoint(range(2)));
  EXPECT_FALSE(first.proven_same_range(range(2)));
  // Affine members must retain that physical identity too: wrappers and
  // VkBuffers can differ while the underlying record addresses are identical.
  auto member = [&](DeviceAllocation allocation, std::int64_t offset) {
    NativeArrayBinding array{allocation.get_ptr(), 64, PrimitiveType::f32, {3}};
    array.strides = std::make_shared<const NativeArrayStrides>(
        NativeArrayStrides{{20}, {}, offset});
    return resolve_native_dense_array(Arch::vulkan, array);
  };
  const auto member_a = member(storage.imports[0], 4);
  const auto member_alias = member(storage.imports[1], 4);
  const auto member_b = member(storage.imports[1], 8);
  EXPECT_TRUE(member_a.proven_same_mapping(member_alias));
  EXPECT_FALSE(member_a.proven_disjoint(member_alias));
  EXPECT_FALSE(member_a.range().proven_disjoint(member_b.range()));
  EXPECT_TRUE(member_a.proven_disjoint(member_b));
  EXPECT_TRUE(member_a.proven_disjoint(member(storage.imports[2], 4)));
  // Queue partition proofs must resolve physical memory, even for distinct
  // allocation wrappers and distinct VkBuffers. Repeated in-group uses are legal.
  EXPECT_THROW(validate_native_allocation_groups_disjoint(
                   Arch::vulkan, {storage.imports[0]}, {storage.imports[1]}),
               std::invalid_argument);
  EXPECT_NO_THROW(validate_native_allocation_groups_disjoint(
      Arch::vulkan, {storage.imports[0], storage.imports[0]},
      {storage.imports[2], storage.imports[2]}));
  auto shifted = storage.imports[1].get_ptr(4);
  const auto partial = resolve_native_storage_range(Arch::vulkan, shifted, 60);
  const auto prefix = resolve_native_storage_range(
      Arch::vulkan, storage.imports[0].get_ptr(), 60);
  EXPECT_FALSE(prefix.proven_disjoint(partial));
  EXPECT_FALSE(prefix.proven_same_range(partial));
  auto tail = storage.imports[1].get_ptr();
  tail.offset = 48;
  EXPECT_THROW(resolve_native_storage_range(Arch::vulkan, tail, 17),
               std::invalid_argument);

  // Distinct VkBuffers bound to the same memory must also participate in
  // indirect-command/shader-write exclusion; write/write repeats are legal
  // for this certificate, which does not qualify shader ordering.
  VulkanGraphicsIndirectAccesses accesses;
  accesses.reads = {{storage.imports[0].get_ptr(), 16}};
  accesses.writes = {{storage.imports[1].get_ptr(16), 16},
                     {storage.imports[1].get_ptr(16), 16}};
  EXPECT_NO_THROW(accesses.validate(*device));
  accesses.writes[1] = {storage.imports[1].get_ptr(15), 16};
  EXPECT_ANY_THROW(accesses.validate(*device));
  accesses.writes = {{storage.imports[2].get_ptr(), 64}};
  EXPECT_NO_THROW(accesses.validate(*device));
  auto unknown = device->import_vkbuffer(
      vkapi::create_buffer(handle, storage.buffers[1], info.usage), info.size,
      VK_NULL_HANDLE, 0, AllocUsage::Storage | AllocUsage::Indirect);
  storage.imports.push_back(unknown);
  EXPECT_THROW(validate_native_allocation_groups_disjoint(
                   Arch::vulkan, {storage.imports[2]}, {unknown}),
               std::invalid_argument);
  accesses.writes = {{unknown.get_ptr(16), 16}};
  EXPECT_ANY_THROW(accesses.validate(*device));
  accesses.reads = {{storage.imports[1].get_ptr(), 16}};
  EXPECT_NO_THROW(accesses.validate(*device));
  const auto unknown_member = member(unknown, 4);
  EXPECT_TRUE(unknown_member.proven_same_mapping(member_alias));
  EXPECT_TRUE(unknown_member.proven_disjoint(member_b));
  EXPECT_FALSE(unknown_member.proven_disjoint(member_a));
}

TEST(VulkanDeviceTest, ConcurrentQueueSubmissions) {
  if (!vulkan::is_vulkan_api_available()) {
    return;
  }

  vulkan::VulkanDeviceCreator::Params params;
  params.api_version = std::nullopt;
  auto creator = std::make_unique<vulkan::VulkanDeviceCreator>(params);
  auto *device = static_cast<vulkan::VulkanDevice *>(creator->device());

  // Exited callers must retire their per-thread streams instead of retaining
  // one command pool and submission tracker per historical host thread.
  constexpr int kThreadCount = 32;
  constexpr int kSubmitCount = 16;
  std::atomic<int> ready{0};
  std::atomic<bool> start{false};
  std::atomic<bool> succeeded{true};
  std::vector<std::thread> threads;
  threads.reserve(kThreadCount);

  for (int thread_index = 0; thread_index < kThreadCount; ++thread_index) {
    threads.emplace_back([&, thread_index] {
      ready.fetch_add(1, std::memory_order_release);
      while (!start.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }

      Stream *stream = thread_index % 2 == 0 ? device->get_compute_stream()
                                             : device->get_graphics_stream();
      for (int submit_index = 0; submit_index < kSubmitCount; ++submit_index) {
        auto [cmdlist, result] = stream->new_command_list_unique();
        if (result != RhiResult::success || !cmdlist) {
          succeeded.store(false, std::memory_order_relaxed);
          return;
        }
        if (!stream->submit(cmdlist.get())) {
          succeeded.store(false, std::memory_order_relaxed);
          return;
        }
      }
      stream->command_sync();
    });
  }

  while (ready.load(std::memory_order_acquire) != kThreadCount) {
    std::this_thread::yield();
  }
  start.store(true, std::memory_order_release);
  for (auto &thread : threads) {
    thread.join();
  }

  EXPECT_TRUE(succeeded.load(std::memory_order_relaxed));
  device->wait_idle();
  const auto [compute_streams, graphics_streams] =
      device->debug_stream_cache_counts();
  EXPECT_EQ(compute_streams, 0u);
  EXPECT_EQ(graphics_streams, 0u);
}

TEST(VulkanDeviceTest, BoundsInFlightCommandBuffers) {
  if (!vulkan::is_vulkan_api_available()) {
    return;
  }

  vulkan::VulkanDeviceCreator::Params params;
  params.api_version = std::nullopt;
  auto creator = std::make_unique<vulkan::VulkanDeviceCreator>(params);
  auto *device = static_cast<vulkan::VulkanDevice *>(creator->device());
  auto *stream =
      static_cast<vulkan::VulkanStream *>(device->get_compute_stream());

  constexpr int kSubmitCount = 256;
  for (int submit_index = 0; submit_index < kSubmitCount; ++submit_index) {
    auto [cmdlist, result] = stream->new_command_list_unique();
    ASSERT_EQ(result, RhiResult::success);
    ASSERT_NE(cmdlist, nullptr);
    ASSERT_TRUE(stream->submit(cmdlist.get()));
    EXPECT_LE(stream->debug_in_flight_command_buffer_count(), 64u);
  }

  stream->command_sync();
  EXPECT_EQ(stream->debug_in_flight_command_buffer_count(), 0u);
}

TEST(VulkanDeviceTest, SubmissionBatchPublishesOrderedCommandBuffersOnce) {
  if (!vulkan::is_vulkan_api_available()) {
    return;
  }

  vulkan::VulkanDeviceCreator::Params params;
  params.api_version = std::nullopt;
  auto creator = std::make_unique<vulkan::VulkanDeviceCreator>(params);
  auto *device = static_cast<vulkan::VulkanDevice *>(creator->device());
  auto *stream =
      static_cast<vulkan::VulkanStream *>(device->get_compute_stream());

  constexpr int kCommandCount = 96;
  std::vector<StreamSemaphore> completions;
  completions.reserve(kCommandCount);
  const auto before = device->queue_submission_snapshot();
  stream->begin_submission_batch();
  for (int command_index = 0; command_index < kCommandCount;
       ++command_index) {
    auto [cmdlist, result] = stream->new_command_list_unique();
    ASSERT_EQ(result, RhiResult::success);
    ASSERT_NE(cmdlist, nullptr);
    auto completion = stream->submit(cmdlist.get());
    ASSERT_TRUE(completion);
    EXPECT_FALSE(completion->is_ready());
    completions.push_back(std::move(completion));
  }
  auto batch_completion = stream->end_submission_batch();
  ASSERT_TRUE(batch_completion);
  ASSERT_TRUE(batch_completion->wait());
  for (const auto &completion : completions) {
    EXPECT_TRUE(completion->is_ready());
  }
  const auto after = device->queue_submission_snapshot();
  EXPECT_EQ(after.queue_submit_calls - before.queue_submit_calls, 1u);
  EXPECT_EQ(after.submitted_command_buffers -
                before.submitted_command_buffers,
            static_cast<std::uint64_t>(kCommandCount));
  EXPECT_EQ(after.batched_queue_submit_calls -
                before.batched_queue_submit_calls,
            1u);
  EXPECT_EQ(after.batched_command_buffers -
                before.batched_command_buffers,
            static_cast<std::uint64_t>(kCommandCount));
  EXPECT_EQ(stream->debug_in_flight_command_buffer_count(), 0u);
}

TEST(VulkanDeviceTest, IndirectDispatchRejectsInvalidAllocations) {
  if (!vulkan::is_vulkan_api_available()) {
    GTEST_SKIP();
  }

  vulkan::VulkanDeviceCreator::Params params;
  params.api_version = std::nullopt;
  auto creator = std::make_unique<vulkan::VulkanDeviceCreator>(params);
  auto *device = static_cast<vulkan::VulkanDevice *>(creator->device());
  auto *stream = device->get_compute_stream();
  auto [cmdlist, command_result] = stream->new_command_list_unique();
  ASSERT_EQ(command_result, RhiResult::success);
  ASSERT_NE(cmdlist, nullptr);

  Device::AllocParams storage_params;
  storage_params.size = 3 * sizeof(uint32_t);
  storage_params.usage = AllocUsage::Storage;
  auto [storage, storage_result] =
      device->allocate_memory_unique(storage_params);
  ASSERT_EQ(storage_result, RhiResult::success);
  ASSERT_NE(storage, nullptr);

  EXPECT_EQ(cmdlist->dispatch_indirect(storage->get_ptr()),
            RhiResult::invalid_usage);
  EXPECT_EQ(cmdlist->dispatch_indirect(kDeviceNullPtr),
            RhiResult::invalid_usage);

  Device::AllocParams indirect_params;
  indirect_params.size = 4 * sizeof(uint32_t);
  indirect_params.usage = AllocUsage::Storage | AllocUsage::Indirect;
  auto [indirect, indirect_result] =
      device->allocate_memory_unique(indirect_params);
  ASSERT_EQ(indirect_result, RhiResult::success);
  ASSERT_NE(indirect, nullptr);

  EXPECT_EQ(cmdlist->dispatch_indirect(indirect->get_ptr(2)),
            RhiResult::invalid_usage);
  EXPECT_EQ(cmdlist->dispatch_indirect(indirect->get_ptr(8)),
            RhiResult::invalid_usage);

  vulkan::VulkanDeviceCreator::Params other_params;
  other_params.api_version = std::nullopt;
  auto other_creator =
      std::make_unique<vulkan::VulkanDeviceCreator>(other_params);
  auto *other_device =
      static_cast<vulkan::VulkanDevice *>(other_creator->device());
  auto [foreign, foreign_result] =
      other_device->allocate_memory_unique(indirect_params);
  ASSERT_EQ(foreign_result, RhiResult::success);
  ASSERT_NE(foreign, nullptr);
  EXPECT_EQ(cmdlist->dispatch_indirect(foreign->get_ptr()),
            RhiResult::invalid_usage);
}

TEST(VulkanDeviceTest, ConditionalCommandsValidateUsageAndNesting) {
  if (!vulkan::is_vulkan_api_available()) {
    GTEST_SKIP();
  }

  vulkan::VulkanDeviceCreator::Params params;
  params.api_version = std::nullopt;
  auto creator = std::make_unique<vulkan::VulkanDeviceCreator>(params);
  auto *device = static_cast<vulkan::VulkanDevice *>(creator->device());
  if (!device->supports_conditional_commands()) {
    GTEST_SKIP();
  }
  auto *stream = device->get_compute_stream();
  auto [cmdlist, command_result] = stream->new_command_list_unique();
  ASSERT_EQ(command_result, RhiResult::success);
  ASSERT_NE(cmdlist, nullptr);

  Device::AllocParams storage_params;
  storage_params.size = sizeof(uint32_t);
  storage_params.usage = AllocUsage::Storage;
  auto [storage, storage_result] =
      device->allocate_memory_unique(storage_params);
  ASSERT_EQ(storage_result, RhiResult::success);
  ASSERT_NE(storage, nullptr);
  EXPECT_EQ(cmdlist->begin_conditional(storage->get_ptr()),
            RhiResult::invalid_usage);
  EXPECT_EQ(cmdlist->begin_conditional(kDeviceNullPtr),
            RhiResult::invalid_usage);

  Device::AllocParams predicate_params;
  predicate_params.size = 2 * sizeof(uint32_t);
  predicate_params.usage =
      AllocUsage::Storage | AllocUsage::Conditional;
  auto [predicate, predicate_result] =
      device->allocate_memory_unique(predicate_params);
  ASSERT_EQ(predicate_result, RhiResult::success);
  ASSERT_NE(predicate, nullptr);
  EXPECT_EQ(cmdlist->begin_conditional(predicate->get_ptr(2)),
            RhiResult::invalid_usage);
  EXPECT_EQ(cmdlist->begin_conditional(
                predicate->get_ptr(device->get_vkbuffer_size(*predicate))),
            RhiResult::invalid_usage);

  EXPECT_EQ(cmdlist->begin_conditional(predicate->get_ptr()),
            RhiResult::success);
  EXPECT_EQ(cmdlist->begin_conditional(predicate->get_ptr()),
            RhiResult::invalid_usage);
  EXPECT_EQ(cmdlist->end_conditional(), RhiResult::success);
  EXPECT_EQ(cmdlist->end_conditional(), RhiResult::invalid_usage);
}

TEST(VulkanDeviceTest, DeviceWrittenIndirectDispatchReplaysWithoutStalePacket) {
  if (!vulkan::is_vulkan_api_available()) {
    GTEST_SKIP();
  }

  vulkan::VulkanDeviceCreator::Params params;
  params.api_version = std::nullopt;
  auto creator = std::make_unique<vulkan::VulkanDeviceCreator>(params);
  auto *device = static_cast<vulkan::VulkanDevice *>(creator->device());
  auto *stream = device->get_compute_stream();

  const auto writer_spirv = make_indirect_packet_writer(device->get_caps());
  const auto target_spirv = make_indirect_target(device->get_caps());
  const PipelineSourceDesc writer_source{
      PipelineSourceType::spirv_binary, writer_spirv.data(),
      writer_spirv.size() * sizeof(uint32_t), PipelineStageType::compute};
  const PipelineSourceDesc target_source{
      PipelineSourceType::spirv_binary, target_spirv.data(),
      target_spirv.size() * sizeof(uint32_t), PipelineStageType::compute};
  auto [writer_pipeline, writer_result] =
      device->create_pipeline_unique(writer_source, "indirect_packet_writer");
  ASSERT_EQ(writer_result, RhiResult::success);
  ASSERT_NE(writer_pipeline, nullptr);
  auto [target_pipeline, target_result] =
      device->create_pipeline_unique(target_source, "indirect_target");
  ASSERT_EQ(target_result, RhiResult::success);
  ASSERT_NE(target_pipeline, nullptr);

  Device::AllocParams source_params;
  source_params.size = sizeof(uint32_t);
  source_params.usage = AllocUsage::Storage;
  auto [source, source_result] =
      device->allocate_memory_unique(source_params);
  ASSERT_EQ(source_result, RhiResult::success);
  ASSERT_NE(source, nullptr);

  Device::AllocParams control_params;
  control_params.size = 3 * sizeof(uint32_t);
  control_params.usage = AllocUsage::Storage | AllocUsage::Indirect;
  auto [control, control_result] =
      device->allocate_memory_unique(control_params);
  ASSERT_EQ(control_result, RhiResult::success);
  ASSERT_NE(control, nullptr);

  constexpr uint32_t kOutputCount = 4;
  Device::AllocParams output_params;
  output_params.size = kOutputCount * sizeof(uint32_t);
  output_params.usage = AllocUsage::Storage;
  auto [output, output_result] =
      device->allocate_memory_unique(output_params);
  ASSERT_EQ(output_result, RhiResult::success);
  ASSERT_NE(output, nullptr);

  auto writer_resources = device->create_resource_set_unique();
  writer_resources->rw_buffer(0, *source);
  writer_resources->rw_buffer(1, *control);
  auto target_resources = device->create_resource_set_unique();
  target_resources->rw_buffer(0, *output);

  auto [cmdlist, command_result] = stream->new_command_list_unique();
  ASSERT_EQ(command_result, RhiResult::success);
  ASSERT_NE(cmdlist, nullptr);

  cmdlist->buffer_fill(output->get_ptr(), output_params.size, 0);
  cmdlist->buffer_transition(
      output->get_ptr(), output_params.size,
      {BufferBarrierStage::Transfer, BufferBarrierAccess::TransferWrite,
       BufferBarrierStage::Compute, BufferBarrierAccess::ShaderWrite});
  cmdlist->buffer_transition(
      source->get_ptr(), source_params.size,
      {BufferBarrierStage::Transfer, BufferBarrierAccess::TransferWrite,
       BufferBarrierStage::Compute, BufferBarrierAccess::ShaderRead});
  cmdlist->bind_pipeline(writer_pipeline.get());
  ASSERT_EQ(cmdlist->bind_shader_resources(writer_resources.get()),
            RhiResult::success);
  ASSERT_EQ(cmdlist->dispatch(1), RhiResult::success);
  cmdlist->buffer_transition(
      control->get_ptr(), control_params.size,
      {BufferBarrierStage::Compute, BufferBarrierAccess::ShaderWrite,
       BufferBarrierStage::IndirectCommand,
       BufferBarrierAccess::IndirectCommandRead});
  cmdlist->bind_pipeline(target_pipeline.get());
  ASSERT_EQ(cmdlist->bind_shader_resources(target_resources.get()),
            RhiResult::success);
  ASSERT_EQ(cmdlist->dispatch_indirect(control->get_ptr()),
            RhiResult::success);
  cmdlist->buffer_transition(
      output->get_ptr(), output_params.size,
      {BufferBarrierStage::Compute, BufferBarrierAccess::ShaderWrite,
       BufferBarrierStage::Transfer, BufferBarrierAccess::TransferRead});

  const auto replay = [&](uint32_t group_count) {
    std::array<uint32_t, 4> values{};
    DevicePtr source_ptr = source->get_ptr();
    const void *source_data = &group_count;
    size_t source_size = sizeof(group_count);
    const auto upload_result =
        device->upload_data(&source_ptr, &source_data, &source_size);
    EXPECT_EQ(upload_result, RhiResult::success);
    if (upload_result != RhiResult::success) {
      return values;
    }
    auto completion = stream->submit_synced(cmdlist.get());
    EXPECT_NE(completion, nullptr);
    if (!completion) {
      return values;
    }

    DevicePtr output_ptr = output->get_ptr();
    void *output_data = values.data();
    size_t output_size = sizeof(values);
    EXPECT_EQ(device->readback_data(&output_ptr, &output_data, &output_size),
              RhiResult::success);
    return values;
  };

  EXPECT_EQ(replay(0), (std::array<uint32_t, kOutputCount>{0, 0, 0, 0}));
  EXPECT_EQ(replay(kOutputCount),
            (std::array<uint32_t, kOutputCount>{1, 2, 3, 4}));
}

TEST(VulkanDeviceTest, UnusedComputeDescriptorPreservesModuleBindingAbi) {
  if (!vulkan::is_vulkan_api_available())
    GTEST_SKIP();
  vulkan::VulkanDeviceCreator::Params params;
  params.api_version = std::nullopt;
  auto creator = std::make_unique<vulkan::VulkanDeviceCreator>(params);
  auto *device = creator->device();
  const auto code = make_indirect_target(device->get_caps(), true);
  PipelineSourceDesc source{PipelineSourceType::spirv_binary,
                            const_cast<uint32_t *>(code.data()),
                            code.size() * sizeof(uint32_t)};
  auto [pipeline, status] =
      device->create_pipeline_unique(source, "legacy_unused_descriptor");
  ASSERT_EQ(status, RhiResult::success);
  auto [output, allocated] = device->allocate_memory_unique(
      {sizeof(uint32_t), false, true, false, AllocUsage::Storage});
  ASSERT_EQ(allocated, RhiResult::success);
  auto resources = device->create_resource_set_unique();
  resources->rw_buffer(0, *output);
  resources->rw_buffer(5, *output);
  auto *stream = device->get_compute_stream();
  auto [commands, recorded] = stream->new_command_list_unique();
  ASSERT_EQ(recorded, RhiResult::success);
  commands->bind_pipeline(pipeline.get());
  ASSERT_EQ(commands->bind_shader_resources(resources.get()),
            RhiResult::success);
  ASSERT_EQ(commands->dispatch(1), RhiResult::success);
  commands->memory_barrier();
  ASSERT_NE(stream->submit_synced(commands.get()), nullptr);
  uint32_t value = 0;
  auto pointer = output->get_ptr();
  void *host = &value;
  size_t bytes = sizeof(value);
  ASSERT_EQ(device->readback_data(&pointer, &host, &bytes), RhiResult::success);
  EXPECT_EQ(value, 1u);
}

TEST(VulkanDeviceTest, ConcurrentDescriptorAndRenderPassCreation) {
  if (!vulkan::is_vulkan_api_available()) {
    return;
  }

  vulkan::VulkanDeviceCreator::Params params;
  params.api_version = std::nullopt;
  auto creator = std::make_unique<vulkan::VulkanDeviceCreator>(params);
  auto *device = static_cast<vulkan::VulkanDevice *>(creator->device());

  Device::AllocParams alloc_params;
  alloc_params.size = sizeof(uint32_t);
  alloc_params.usage = AllocUsage::Storage;
  DeviceAllocation allocation;
  ASSERT_EQ(device->allocate_memory(alloc_params, &allocation),
            RhiResult::success);
  DeviceAllocationGuard allocation_guard(allocation);

  constexpr int kThreadCount = 4;
  constexpr int kDescriptorSetsPerThread = 32;
  device->set_descriptor_set_cache_enabled(false);

  vulkan::VulkanRenderPassDesc renderpass_desc;
  renderpass_desc.color_attachments = {{VK_FORMAT_R8G8B8A8_UNORM, true}};
  std::array<vkapi::IVkSampler, kThreadCount> samplers;
  std::array<vkapi::IVkRenderPass, kThreadCount> renderpasses;
  std::atomic<int> ready{0};
  std::atomic<bool> start{false};
  std::atomic<bool> succeeded{true};
  std::vector<std::thread> threads;
  threads.reserve(kThreadCount);

  for (int thread_index = 0; thread_index < kThreadCount; ++thread_index) {
    threads.emplace_back([&, thread_index] {
      ready.fetch_add(1, std::memory_order_release);
      while (!start.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      for (int set_index = 0; set_index < kDescriptorSetsPerThread;
           ++set_index) {
        vulkan::VulkanResourceSet set(device);
        set.rw_buffer(0, allocation);
        auto [status, descriptor_set] = set.finalize();
        if (status != RhiResult::success || !descriptor_set) {
          succeeded.store(false, std::memory_order_relaxed);
          return;
        }
      }
      samplers[thread_index] = device->get_default_sampler();
      renderpasses[thread_index] = device->get_renderpass(renderpass_desc);
      if (!samplers[thread_index] || !renderpasses[thread_index]) {
        succeeded.store(false, std::memory_order_relaxed);
      }
    });
  }

  while (ready.load(std::memory_order_acquire) != kThreadCount) {
    std::this_thread::yield();
  }
  start.store(true, std::memory_order_release);
  for (auto &thread : threads) {
    thread.join();
  }

  EXPECT_TRUE(succeeded.load(std::memory_order_relaxed));
  for (int i = 1; i < kThreadCount; ++i) {
    EXPECT_EQ(samplers[i], samplers[0]);
    EXPECT_EQ(renderpasses[i], renderpasses[0]);
  }
  device->wait_idle();
}

TEST(VulkanDescriptorSetTest, LargeSampledImageArrayGetsAdequatePool) {
  if (!vulkan::is_vulkan_api_available()) {
    return;
  }

  vulkan::VulkanDeviceCreator::Params params;
  params.api_version = std::nullopt;
  auto creator = std::make_unique<vulkan::VulkanDeviceCreator>(params);
  auto *device = static_cast<vulkan::VulkanDevice *>(creator->device());
  constexpr std::uint32_t kArrayDescriptorCount = 257;
  constexpr std::uint32_t kTotalDescriptorCount = kArrayDescriptorCount + 1;
  if (device->vk_caps().max_per_stage_descriptor_sampled_images <
          kTotalDescriptorCount ||
      device->vk_caps().max_descriptor_set_sampled_images <
          kTotalDescriptorCount ||
      device->vk_caps().max_per_stage_descriptor_samplers <
          kTotalDescriptorCount ||
      device->vk_caps().max_descriptor_set_samplers < kTotalDescriptorCount ||
      device->vk_caps().max_per_stage_resources < kTotalDescriptorCount) {
    return;
  }

  vulkan::VulkanResourceSet resource_set(device);
  resource_set.image_array(
      0,
      std::vector<DeviceAllocation>(kArrayDescriptorCount,
                                    kDeviceNullAllocation),
      std::vector<ImageSamplerConfig>(kArrayDescriptorCount));
  resource_set.image(1, kDeviceNullAllocation, {});
  auto layout = device->get_desc_set_layout(resource_set);
  ASSERT_NE(layout, nullptr);
  auto [status, descriptor_set] =
      device->alloc_desc_set(layout, resource_set);
  EXPECT_EQ(status, RhiResult::success);
  ASSERT_NE(descriptor_set, nullptr);
  EXPECT_NE(descriptor_set->set, VK_NULL_HANDLE);
}

TEST(VulkanDescriptorSetTest, BufferArrayCacheIncludesOffsetsAndLengths) {
  if (!vulkan::is_vulkan_api_available())
    GTEST_SKIP() << "Vulkan unavailable";
  vulkan::VulkanDeviceCreator creator({});
  auto *device = creator.device();
  device->set_descriptor_set_cache_enabled(true);
  const size_t alignment =
      std::max<size_t>(32, device->get_vk_physical_device_props()
                               .limits.minStorageBufferOffsetAlignment);
  const size_t bytes = alignment * 3;
  auto [allocation, status] = device->allocate_memory_unique(
      {bytes, false, false, false, AllocUsage::Storage});
  ASSERT_EQ(status, RhiResult::success);
  const std::vector<DeviceBufferRange> ranges{
      {allocation->get_ptr(), 16}, {allocation->get_ptr(alignment), 16}};
  vulkan::VulkanResourceSet original(device), duplicate(device), moved(device),
      resized(device), legacy(device);
  original.rw_buffer_array_ranges(0, ranges);
  auto [first_status, first] = original.finalize();
  ASSERT_EQ(first_status, RhiResult::success);
  ASSERT_NE(first, nullptr);
  duplicate.rw_buffer_array_ranges(0, ranges);
  auto [duplicate_status, same] = duplicate.finalize();
  ASSERT_EQ(duplicate_status, RhiResult::success);
  EXPECT_EQ(same, first);
  auto changed = ranges;
  changed.back().pointer.offset = alignment * 2;
  moved.rw_buffer_array_ranges(0, changed);
  auto [moved_status, shifted] = moved.finalize();
  ASSERT_EQ(moved_status, RhiResult::success);
  EXPECT_NE(shifted, first);
  changed = ranges;
  changed.back().bytes = 32;
  resized.rw_buffer_array_ranges(0, changed);
  auto [resized_status, enlarged] = resized.finalize();
  ASSERT_EQ(resized_status, RhiResult::success);
  EXPECT_NE(enlarged, first);
  const auto &descriptors = std::get<vulkan::VulkanResourceSet::BufferArray>(
                                resized.get_bindings().at(0).res)
                                .buffers;
  EXPECT_EQ(descriptors.back().offset, alignment);
  EXPECT_EQ(descriptors.back().size, 32u);
  legacy.rw_buffer_array(0, {*allocation, *allocation});
  const auto &whole = std::get<vulkan::VulkanResourceSet::BufferArray>(
                          legacy.get_bindings().at(0).res)
                          .buffers;
  EXPECT_EQ(whole.front().offset, 0u);
  EXPECT_EQ(whole.front().size, VK_WHOLE_SIZE);
  auto [legacy_status, whole_set] = legacy.finalize();
  EXPECT_EQ(legacy_status, RhiResult::success);
  EXPECT_NE(whole_set, first);
  EXPECT_THROW(original.rw_buffer_array_ranges(0, {}), std::invalid_argument);
  EXPECT_THROW(original.rw_buffer_array_ranges(0, {{allocation->get_ptr(), 0}}),
               std::invalid_argument);
  EXPECT_THROW(
      original.rw_buffer_array_ranges(0, {{allocation->get_ptr(bytes - 1), 2}}),
      std::invalid_argument);
  auto [preserved_status, preserved] = original.finalize();
  EXPECT_EQ(preserved_status, RhiResult::success);
  EXPECT_EQ(preserved, first);
}

TEST(VulkanDescriptorSetTest, LayoutCacheDoesNotRetainBufferOwners) {
  if (!vulkan::is_vulkan_api_available())
    GTEST_SKIP() << "Vulkan unavailable";
  vulkan::VulkanDeviceCreator creator({});
  auto *device = creator.device();
  std::weak_ptr<vkapi::DeviceObjVkBuffer> owner;
  vkapi::IVkDescriptorSetLayout layout;
  {
    auto [allocation, status] = device->allocate_memory_unique(
        {32, false, false, false, AllocUsage::Storage});
    ASSERT_EQ(status, RhiResult::success);
    owner = device->get_vkbuffer(allocation->get_ptr());
    vulkan::VulkanResourceSet resources(device);
    resources.rw_buffer_array(0, {*allocation, *allocation});
    layout = device->get_desc_set_layout(resources);
    ASSERT_NE(layout, nullptr);
  }
  EXPECT_TRUE(owner.expired())
      << "A descriptor layout must not retain data buffers";
  vulkan::VulkanResourceSet shape_only(device);
  shape_only.rw_buffer_array(0, {kDeviceNullAllocation, kDeviceNullAllocation});
  EXPECT_EQ(device->get_desc_set_layout(shape_only), layout);
}

TEST(VulkanDescriptorSetTest, LayoutCacheDistinguishesBindingFlags) {
  if (!vulkan::is_vulkan_api_available())
    GTEST_SKIP() << "Vulkan unavailable";
  vulkan::VulkanDeviceCreator creator({});
  auto *device = creator.device();
  auto &caps = device->vk_caps();
  if (!caps.descriptor_storage_buffer_update_after_bind)
    GTEST_SKIP() << "Storage update-after-bind unavailable";
  caps.descriptor_update_after_bind = false;
  vulkan::VulkanResourceSet scalar(device), array(device), uniform(device);
  scalar.rw_buffer(0, kDeviceNullAllocation);
  array.rw_buffer_array(0, {kDeviceNullAllocation});
  uniform.buffer(0, kDeviceNullAllocation);
  const auto storage_layout = device->get_desc_set_layout(scalar);
  const auto uniform_layout = device->get_desc_set_layout(uniform);
  EXPECT_EQ(device->get_desc_set_layout(array), storage_layout);
  caps.descriptor_storage_buffer_update_after_bind = false;
  EXPECT_NE(device->get_desc_set_layout(scalar), storage_layout);
  EXPECT_EQ(device->get_desc_set_layout(uniform), uniform_layout);
}

class VulkanMixedStorageTest : public testing::TestWithParam<uint32_t> {};

TEST_P(VulkanMixedStorageTest, OrdinaryUniformWithIndependentStorageBuffers) {
  if (!vulkan::is_vulkan_api_available())
    GTEST_SKIP() << "Vulkan unavailable";
  vulkan::VulkanDeviceCreator creator({});
  auto *device = creator.device();
  auto &caps = device->vk_caps();
  const uint32_t count = GetParam();
  if (!caps.descriptor_storage_buffer_update_after_bind ||
      caps.max_per_stage_descriptor_update_after_bind_storage_buffers < count ||
      caps.max_descriptor_set_update_after_bind_storage_buffers < count)
    GTEST_SKIP() << "Requires " << count << " update-after-bind SSBOs";

  // Match the ray tracing task ABI. Binding 1 is vacant. Each SSBO is a
  // separate binding and writes one distinct range of the output allocation.
  constexpr uint32_t lanes = 128;
  DeviceCapabilityConfig features;
  features.set(DeviceCapability::spirv_version, 0x10300);
  spirv::IRBuilder ir(Arch::vulkan, &features);
  ir.init_header();
  const auto u32 = ir.u32_type();
  std::vector<std::tuple<spirv::SType, std::string, size_t>> fields{
      {u32, "seed", 0}};
  const auto args =
      ir.uniform_struct_argument(ir.create_struct_type(fields), 0, 0, "args");
  std::vector<spirv::Value> outputs;
  for (uint32_t i = 0; i < count; ++i)
    outputs.push_back(ir.buffer_argument(u32, 0, i + 2, "out"));
  const auto fn = ir.new_function();
  ir.start_function(fn);
  const auto seed = ir.make_access_chain(
      ir.get_pointer_type(u32, spv::StorageClassUniform), args, {0});
  const auto lane = ir.get_global_invocation_id(0);
  const auto base = ir.add(ir.load_variable(seed, u32), lane);
  for (uint32_t i = 0; i < count; ++i) {
    ir.store_variable(ir.struct_array_access(u32, outputs[i], lane),
                      ir.add(base, ir.uint_immediate_number(u32, i * lanes)));
  }
  ir.make_inst(spv::OpReturn);
  ir.make_inst(spv::OpFunctionEnd);
  ir.commit_kernel_function(fn, "main", {}, {lanes, 1, 1});
  auto code = ir.finalize();
  PipelineSourceDesc source{PipelineSourceType::spirv_binary, code.data(),
                            code.size() * sizeof(uint32_t)};
  const auto create = [&]() {
    return device->create_compute_pipeline_checked(source, "mixed", nullptr);
  };

  // Constrain only this private test device. An ordinary set stays subject
  // to its own limit, and storage UAB remains subject to the aggregate cap.
  caps.descriptor_update_after_bind = false;
  caps.max_descriptor_set_storage_buffers = 24;
  caps.descriptor_storage_buffer_update_after_bind = false;
  EXPECT_THROW(create(), std::invalid_argument);
  caps.descriptor_storage_buffer_update_after_bind = true;
  caps.max_descriptor_set_update_after_bind_storage_buffers = count - 1;
  EXPECT_THROW(create(), std::invalid_argument);
  caps.max_descriptor_set_update_after_bind_storage_buffers = count;
  auto pipeline = create();

  const uint32_t input = 73;
  size_t bytes = sizeof(input);
  auto [uniform, allocated] = device->allocate_memory_unique(
      {bytes, true, false, false, AllocUsage::Uniform});
  ASSERT_EQ(allocated, RhiResult::success);
  auto pointer = uniform->get_ptr();
  const void *host = &input;
  ASSERT_EQ(device->upload_data(&pointer, &host, &bytes), RhiResult::success);
  constexpr size_t stride = lanes * sizeof(uint32_t);
  auto [output, status] = device->allocate_memory_unique(
      {count * stride, false, true, false, AllocUsage::Storage});
  ASSERT_EQ(status, RhiResult::success);
  auto set = device->create_resource_set_unique();
  set->buffer(0, *uniform);
  for (uint32_t i = 0; i < count; ++i)
    set->rw_buffer(i + 2, output->get_ptr(i * stride), stride);
  EXPECT_EQ(set->prepare_for_replay(true), RhiResult::not_supported);
  auto *stream = device->get_compute_stream();
  auto [commands, recorded] = stream->new_command_list_unique();
  ASSERT_EQ(recorded, RhiResult::success);
  commands->bind_pipeline(pipeline.get());
  ASSERT_EQ(commands->bind_shader_resources(set.get()), RhiResult::success);
  ASSERT_EQ(commands->dispatch(1), RhiResult::success);
  commands->memory_barrier();
  ASSERT_NE(stream->submit_synced(commands.get()), nullptr);
  std::vector<uint32_t> result(count * lanes);
  pointer = output->get_ptr();
  void *dst = result.data();
  bytes = count * stride;
  ASSERT_EQ(device->readback_data(&pointer, &dst, &bytes), RhiResult::success);
  for (uint32_t i = 0; i < result.size(); ++i)
    ASSERT_EQ(result[i], input + i) << "word " << i;
}

INSTANTIATE_TEST_SUITE_P(RayTracingLayouts,
                         VulkanMixedStorageTest,
                         testing::Values(38u, 258u, 310u));

TEST(VulkanDescriptorSetTest, DirtyResourceSetDoesNotMutateRecordedSet) {
  if (!vulkan::is_vulkan_api_available()) {
    return;
  }

  vulkan::VulkanDeviceCreator::Params params;
  params.api_version = std::nullopt;
  auto creator = std::make_unique<vulkan::VulkanDeviceCreator>(params);
  auto *device = static_cast<vulkan::VulkanDevice *>(creator->device());

  Device::AllocParams alloc_params;
  alloc_params.size = sizeof(uint32_t);
  alloc_params.usage = AllocUsage::Storage;
  DeviceAllocation first_allocation;
  DeviceAllocation second_allocation;
  ASSERT_EQ(device->allocate_memory(alloc_params, &first_allocation),
            RhiResult::success);
  ASSERT_EQ(device->allocate_memory(alloc_params, &second_allocation),
            RhiResult::success);
  DeviceAllocationGuard first_guard(first_allocation);
  DeviceAllocationGuard second_guard(second_allocation);

  vulkan::VulkanResourceSet resource_set(device);
  resource_set.rw_buffer(0, first_allocation);
  auto [first_result, first_set] = resource_set.finalize();
  ASSERT_EQ(first_result, RhiResult::success);
  ASSERT_NE(first_set, nullptr);

  // This is the same owner pin added when a command buffer binds the set. It
  // models a recorded buffer whose reference has not yet been retired.
  {
    std::lock_guard<std::mutex> lock(first_set->mutex);
    ++first_set->recording_use_count;
  }
  resource_set.rw_buffer(0, second_allocation);
  auto [second_result, second_set] = resource_set.finalize();
  ASSERT_EQ(second_result, RhiResult::success);
  ASSERT_NE(second_set, nullptr);
  EXPECT_NE(second_set, first_set);
  {
    std::lock_guard<std::mutex> lock(first_set->mutex);
    ASSERT_EQ(first_set->recording_use_count, 1u);
    --first_set->recording_use_count;
  }

  // An unrecorded set can still be updated in place, avoiding an allocation on
  // every resource-set mutation after the command buffer has released its pin.
  resource_set.rw_buffer(0, first_allocation);
  auto [third_result, third_set] = resource_set.finalize();
  ASSERT_EQ(third_result, RhiResult::success);
  EXPECT_EQ(third_set, second_set);
}

TEST(VulkanDescriptorSetTest, CachedSetIsReplacedWhenAnotherRecordingUsesIt) {
  if (!vulkan::is_vulkan_api_available()) {
    return;
  }

  vulkan::VulkanDeviceCreator::Params params;
  params.api_version = std::nullopt;
  auto creator = std::make_unique<vulkan::VulkanDeviceCreator>(params);
  auto *device = static_cast<vulkan::VulkanDevice *>(creator->device());
  device->set_descriptor_set_cache_enabled(true);

  Device::AllocParams alloc_params;
  alloc_params.size = sizeof(uint32_t);
  alloc_params.usage = AllocUsage::Storage;
  DeviceAllocation first_allocation;
  DeviceAllocation second_allocation;
  ASSERT_EQ(device->allocate_memory(alloc_params, &first_allocation),
            RhiResult::success);
  ASSERT_EQ(device->allocate_memory(alloc_params, &second_allocation),
            RhiResult::success);
  DeviceAllocationGuard first_guard(first_allocation);
  DeviceAllocationGuard second_guard(second_allocation);

  vulkan::VulkanResourceSet first_resource_set(device);
  first_resource_set.rw_buffer(0, first_allocation);
  auto [first_result, first_set] = first_resource_set.finalize();
  ASSERT_EQ(first_result, RhiResult::success);
  ASSERT_NE(first_set, nullptr);

  vulkan::VulkanResourceSet cached_resource_set(device);
  cached_resource_set.rw_buffer(0, first_allocation);
  auto [cached_result, cached_set] = cached_resource_set.finalize();
  ASSERT_EQ(cached_result, RhiResult::success);
  ASSERT_EQ(cached_set, first_set);

  {
    std::lock_guard<std::mutex> lock(first_set->mutex);
    ++first_set->recording_use_count;
  }
  first_resource_set.rw_buffer(0, second_allocation);
  auto [replacement_result, replacement_set] =
      first_resource_set.finalize();
  ASSERT_EQ(replacement_result, RhiResult::success);
  ASSERT_NE(replacement_set, nullptr);
  EXPECT_NE(replacement_set, first_set);
  {
    std::lock_guard<std::mutex> lock(first_set->mutex);
    ASSERT_EQ(first_set->recording_use_count, 1u);
    --first_set->recording_use_count;
  }
}

TEST(VulkanSurfaceResultTest, ClassifiesRecoverableAndFatalResults) {
  using vulkan::VulkanSurfaceResult;
  using vulkan::classify_vulkan_surface_result;

  EXPECT_EQ(classify_vulkan_surface_result(VK_SUCCESS),
            VulkanSurfaceResult::kSuccess);
  EXPECT_EQ(classify_vulkan_surface_result(VK_SUBOPTIMAL_KHR),
            VulkanSurfaceResult::kSuboptimal);
  EXPECT_EQ(classify_vulkan_surface_result(VK_ERROR_OUT_OF_DATE_KHR),
            VulkanSurfaceResult::kOutOfDate);
  EXPECT_EQ(classify_vulkan_surface_result(VK_ERROR_DEVICE_LOST),
            VulkanSurfaceResult::kDeviceLost);
  EXPECT_EQ(classify_vulkan_surface_result(VK_ERROR_SURFACE_LOST_KHR),
            VulkanSurfaceResult::kError);
}

TEST(DeviceTest, ViewDevAllocAsNdarray) {
  // Otherwise will segfault on macOS VM,
  // where Vulkan is installed but no devices are present
  if (!vulkan::is_vulkan_api_available()) {
    return;
  }

  // Create Taichi Device for computation
  lang::vulkan::VulkanDeviceCreator::Params evd_params;
  evd_params.api_version = std::nullopt;
  auto embedded_device =
      std::make_unique<taichi::lang::vulkan::VulkanDeviceCreator>(evd_params);
  taichi::lang::vulkan::VulkanDevice *device_ =
      static_cast<taichi::lang::vulkan::VulkanDevice *>(
          embedded_device->device());

  aot_test_utils::view_devalloc_as_ndarray(device_);
}

TEST(VulkanPipelineCacheTest, SnapshotRoundTrip) {
  if (!vulkan::is_vulkan_api_available()) {
    return;
  }

  vulkan::VulkanDeviceCreator::Params params;
  params.api_version = std::nullopt;
  auto creator = std::make_unique<vulkan::VulkanDeviceCreator>(params);
  auto *device = static_cast<vulkan::VulkanDevice *>(creator->device());

  auto [cache, result] = device->create_pipeline_cache_unique();
  ASSERT_EQ(result, RhiResult::success);
  ASSERT_NE(cache, nullptr);

  auto *cache_data = static_cast<uint8_t *>(cache->data());
  const size_t cache_size = cache->size();
  ASSERT_NE(cache_data, nullptr);
  ASSERT_GT(cache_size, 0);
  std::vector<uint8_t> blob(cache_data, cache_data + cache_size);

  auto [restored, restored_result] =
      device->create_pipeline_cache_unique(blob.size(), blob.data());
  ASSERT_EQ(restored_result, RhiResult::success);
  ASSERT_NE(restored, nullptr);
  EXPECT_NE(restored->data(), nullptr);
  EXPECT_GT(restored->size(), 0);
}

TEST(VulkanPipelineCacheTest, ConcurrentSnapshots) {
  if (!vulkan::is_vulkan_api_available()) {
    return;
  }

  vulkan::VulkanDeviceCreator::Params params;
  params.api_version = std::nullopt;
  auto creator = std::make_unique<vulkan::VulkanDeviceCreator>(params);
  auto *device = static_cast<vulkan::VulkanDevice *>(creator->device());
  auto [cache, result] = device->create_pipeline_cache_unique();
  ASSERT_EQ(result, RhiResult::success);
  ASSERT_NE(cache, nullptr);

  constexpr int kThreadCount = 4;
  constexpr int kSnapshotsPerThread = 32;
  std::atomic<int> ready{0};
  std::atomic<bool> start{false};
  std::atomic<bool> succeeded{true};
  std::vector<std::thread> threads;
  threads.reserve(kThreadCount);
  for (int thread_index = 0; thread_index < kThreadCount; ++thread_index) {
    threads.emplace_back([&] {
      ready.fetch_add(1, std::memory_order_release);
      while (!start.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      for (int snapshot_index = 0; snapshot_index < kSnapshotsPerThread;
           ++snapshot_index) {
        auto *data = cache->data();
        if (data == nullptr || cache->size() == 0) {
          succeeded.store(false, std::memory_order_relaxed);
          return;
        }
      }
    });
  }

  while (ready.load(std::memory_order_acquire) != kThreadCount) {
    std::this_thread::yield();
  }
  start.store(true, std::memory_order_release);
  for (auto &thread : threads) {
    thread.join();
  }

  EXPECT_TRUE(succeeded.load(std::memory_order_relaxed));
}

TEST(VulkanStreamTest, AdditionalSignalSemaphoreChainsSubmission) {
  if (!vulkan::is_vulkan_api_available()) {
    GTEST_SKIP();
  }

  vulkan::VulkanDeviceCreator::Params params;
  params.api_version = std::nullopt;
  auto creator = std::make_unique<vulkan::VulkanDeviceCreator>(params);
  auto *device = static_cast<vulkan::VulkanDevice *>(creator->device());
  auto *stream = static_cast<vulkan::VulkanStream *>(
      device->get_compute_stream());
  auto [producer, producer_result] = stream->new_command_list_unique();
  auto [consumer, consumer_result] = stream->new_command_list_unique();
  ASSERT_EQ(producer_result, RhiResult::success);
  ASSERT_EQ(consumer_result, RhiResult::success);

  producer->memory_barrier();
  consumer->memory_barrier();
  auto additional_vk_semaphore =
      vkapi::create_semaphore(device->vk_device(), 0);
  auto additional_semaphore =
      std::make_shared<vulkan::VulkanStreamSemaphoreObject>(
          device->backend_fault_reporter(), additional_vk_semaphore);
  ASSERT_TRUE(stream->submit_with_semaphores(
      producer.get(), {}, {additional_semaphore}));
  auto completion = stream->submit(consumer.get(), {additional_semaphore});
  ASSERT_TRUE(completion);
  EXPECT_TRUE(completion->wait());
}

TEST(VulkanProfilerTest, CommandListScopesKeepTheirOwnQueryPools) {
  if (!vulkan::is_vulkan_api_available()) {
    return;
  }

  vulkan::VulkanDeviceCreator::Params params;
  params.api_version = std::nullopt;
  auto creator = std::make_unique<vulkan::VulkanDeviceCreator>(params);
  auto *device = static_cast<vulkan::VulkanDevice *>(creator->device());
  auto *stream = device->get_compute_stream();
  auto [first, first_result] = stream->new_command_list_unique();
  auto [second, second_result] = stream->new_command_list_unique();
  ASSERT_EQ(first_result, RhiResult::success);
  ASSERT_EQ(second_result, RhiResult::success);
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);

  first->begin_profiler_scope("first_scope");
  second->begin_profiler_scope("second_scope");
  first->end_profiler_scope();
  second->end_profiler_scope();
  auto first_completion = stream->submit(first.get());
  ASSERT_TRUE(first_completion);
  ASSERT_TRUE(first_completion->wait());
  // Keep the completed submission in the stream until the next submit. This
  // deterministically exercises retire_completed_cmdbuffers() instead of
  // relying on the first fence winning a scheduling race.
  ASSERT_TRUE(stream->submit(second.get()));
  stream->command_sync();

  // command_sync() drains completed profiler samplers as part of synchronizing
  // the stream, so the sampled records are ready to consume here.
  EXPECT_EQ(device->profiler_get_sampler_count(), 0u);
  auto records = device->profiler_flush_sampled_time();
  ASSERT_EQ(records.size(), 2u);
  for (const auto &[name, duration_ms] : records) {
    EXPECT_TRUE(name == "first_scope" || name == "second_scope");
    EXPECT_GE(duration_ms, 0.0);
    EXPECT_LT(duration_ms, 10000.0);
  }
}

TEST(VulkanProfilerTest, CommandSyncCollectsOnlyItsOwnSubmissionFences) {
  if (!vulkan::is_vulkan_api_available()) {
    return;
  }

  vulkan::VulkanDeviceCreator::Params params;
  params.api_version = std::nullopt;
  auto creator = std::make_unique<vulkan::VulkanDeviceCreator>(params);
  auto *device = static_cast<vulkan::VulkanDevice *>(creator->device());
  auto *compute_stream = device->get_compute_stream();
  auto *graphics_stream = device->get_graphics_stream();
  auto [compute_cmd, compute_result] =
      compute_stream->new_command_list_unique();
  auto [graphics_cmd, graphics_result] =
      graphics_stream->new_command_list_unique();
  ASSERT_EQ(compute_result, RhiResult::success);
  ASSERT_EQ(graphics_result, RhiResult::success);
  ASSERT_NE(compute_cmd, nullptr);
  ASSERT_NE(graphics_cmd, nullptr);

  compute_cmd->begin_profiler_scope("compute_scope");
  compute_cmd->end_profiler_scope();
  graphics_cmd->begin_profiler_scope("graphics_scope");
  graphics_cmd->end_profiler_scope();
  ASSERT_TRUE(compute_stream->submit(compute_cmd.get()));
  ASSERT_TRUE(graphics_stream->submit(graphics_cmd.get()));

  // The two streams can alias the same VkQueue. Synchronizing the first one
  // must not turn into a queue-wide idle or collect the second stream's
  // profiler scope just because it was queued behind the first submission.
  compute_stream->command_sync();
  auto compute_records = device->profiler_flush_sampled_time();
  ASSERT_EQ(compute_records.size(), 1u);
  EXPECT_EQ(compute_records[0].first, "compute_scope");
  EXPECT_GE(compute_records[0].second, 0.0);

  graphics_stream->command_sync();
  auto graphics_records = device->profiler_flush_sampled_time();
  ASSERT_EQ(graphics_records.size(), 1u);
  EXPECT_EQ(graphics_records[0].first, "graphics_scope");
  EXPECT_GE(graphics_records[0].second, 0.0);
}

#if defined(TI_WITH_CUDA)
TEST(VulkanCudaInteropTest, ExternalMemoryCacheReleasesWithAllocation) {
  if (!vulkan::is_vulkan_api_available() ||
      !CUDADriver::get_instance_without_context().detected()) {
    GTEST_SKIP();
  }

  cuda::CudaDevice cuda_device;
  vulkan::VulkanDeviceCreator::Params params;
  params.api_version = std::nullopt;
  auto creator = std::make_unique<vulkan::VulkanDeviceCreator>(params);
  auto *vulkan_device =
      static_cast<vulkan::VulkanDevice *>(creator->device());
  if (!vulkan_device->vk_caps().external_memory) {
    GTEST_SKIP();
  }

  constexpr size_t kBytes = sizeof(uint32_t) * 16;
  Device::AllocParams vulkan_params;
  vulkan_params.size = kBytes;
  vulkan_params.export_sharing = true;
  vulkan_params.usage = AllocUsage::Storage;
  DeviceAllocation vulkan_allocation;
  ASSERT_EQ(vulkan_device->allocate_memory(vulkan_params, &vulkan_allocation),
            RhiResult::success);

  Device::AllocParams cuda_params;
  cuda_params.size = kBytes;
  DeviceAllocation cuda_source;
  DeviceAllocation cuda_destination;
  ASSERT_EQ(cuda_device.allocate_memory(cuda_params, &cuda_source),
            RhiResult::success);
  ASSERT_EQ(cuda_device.allocate_memory(cuda_params, &cuda_destination),
            RhiResult::success);

  std::array<uint32_t, 16> input{};
  for (uint32_t i = 0; i < input.size(); ++i) {
    input[i] = i * 17 + 3;
  }
  const void *input_ptr = input.data();
  size_t copy_size = kBytes;
  DevicePtr source_ptr = cuda_source.get_ptr();
  ASSERT_EQ(cuda_device.upload_data(&source_ptr, &input_ptr, &copy_size),
            RhiResult::success);

  Device::memcpy_direct(vulkan_allocation.get_ptr(), cuda_source.get_ptr(),
                        kBytes);
  Device::memcpy_direct(cuda_destination.get_ptr(),
                        vulkan_allocation.get_ptr(),
                        kBytes);

  std::array<uint32_t, 16> output{};
  void *output_ptr = output.data();
  copy_size = kBytes;
  DevicePtr destination_ptr = cuda_destination.get_ptr();
  ASSERT_EQ(cuda_device.readback_data(&destination_ptr, &output_ptr,
                                      &copy_size),
            RhiResult::success);
  EXPECT_EQ(output, input);

  // This exercises the generation-keyed interop cache purge before Vulkan
  // returns the allocation slot to its pointer-stable object list.
  vulkan_device->dealloc_memory(vulkan_allocation);
  cuda_device.dealloc_memory(cuda_source);
  cuda_device.dealloc_memory(cuda_destination);
}

TEST(VulkanCudaInteropTest,
     ExternalAllocationSemaphoreRoundTripAndLiveOwnerReset) {
  if (!vulkan::is_vulkan_api_available() ||
      !CUDADriver::get_instance_without_context().detected()) {
    GTEST_SKIP();
  }

  vulkan::VulkanDeviceCreator::Params params;
  params.api_version = std::nullopt;
  auto creator = std::make_unique<vulkan::VulkanDeviceCreator>(params);
  auto *vulkan_device = static_cast<vulkan::VulkanDevice *>(creator->device());
  if (!vulkan_device->vk_caps().external_memory ||
      !vulkan_device->vk_caps().external_semaphore) {
    GTEST_SKIP();
  }

  Program program(Arch::cuda);
  auto *cuda_device =
      dynamic_cast<cuda::CudaDevice *>(program.get_compute_device());
  ASSERT_NE(cuda_device, nullptr);

  constexpr uint32_t kElementCount = 32;
  constexpr size_t kBytes = sizeof(uint32_t) * kElementCount;
  Device::AllocParams shared_params;
  shared_params.size = kBytes;
  shared_params.export_sharing = true;
  shared_params.usage = AllocUsage::Storage;
  DeviceAllocation shared_allocation;
  ASSERT_EQ(vulkan_device->allocate_memory(shared_params, &shared_allocation),
            RhiResult::success);

  Device::AllocParams destination_params;
  destination_params.size = kBytes;
  destination_params.usage = AllocUsage::Storage;
  DeviceAllocation destination;
  ASSERT_EQ(vulkan_device->allocate_memory(destination_params, &destination),
            RhiResult::success);

  auto adapter = VulkanCudaExternalAllocation::create(
      vulkan_device, cuda_device, shared_allocation);
  ASSERT_NE(adapter, nullptr);
  ASSERT_EQ(adapter->allocation_size(), kBytes);
  EXPECT_EQ(adapter->access_state(),
            VulkanCudaExternalAllocation::AccessState::kVulkanOwned);
  auto *vulkan_stream =
      static_cast<vulkan::VulkanStream *>(vulkan_device->get_compute_stream());

  auto [producer, producer_result] = vulkan_stream->new_command_list_unique();
  ASSERT_EQ(producer_result, RhiResult::success);
  producer->buffer_fill(shared_allocation.get_ptr(), kBytes, 7u);
  ASSERT_TRUE(adapter->release_vulkan_to_cuda(*vulkan_stream, producer.get()));

  CudaInteropStream cuda_stream;
  const auto stream_domain =
      ExternalStreamDomain::cuda(program.runtime_program_generation(),
                                 adapter->identity(), cuda_stream.get());
  adapter->acquire_for_consumer(stream_domain);
  EXPECT_EQ(adapter->access_state(),
            VulkanCudaExternalAllocation::AccessState::kCudaOwned);
  CudaInteropAddKernel add_kernel;
  void *shared_cuda_ptr =
      cuda_device->get_memory_addr(adapter->cuda_allocation());
  ASSERT_NE(shared_cuda_ptr, nullptr);
  add_kernel.launch(shared_cuda_ptr, kElementCount, 5u, cuda_stream.get());
  adapter->release_from_consumer(stream_domain);
  EXPECT_EQ(adapter->access_state(),
            VulkanCudaExternalAllocation::AccessState::kAwaitingVulkanAcquire);

  auto [consumer, consumer_result] = vulkan_stream->new_command_list_unique();
  ASSERT_EQ(consumer_result, RhiResult::success);
  consumer->buffer_copy(destination.get_ptr(), shared_allocation.get_ptr(),
                        kBytes);
  auto completion =
      adapter->cycle_vulkan_to_cuda(*vulkan_stream, consumer.get());
  ASSERT_TRUE(completion);
  EXPECT_EQ(adapter->access_state(),
            VulkanCudaExternalAllocation::AccessState::kAwaitingCudaAcquire);
  ASSERT_TRUE(completion->wait());

  std::array<uint32_t, kElementCount> output{};
  void *output_ptr = output.data();
  size_t copy_size = kBytes;
  DevicePtr destination_ptr = destination.get_ptr();
  ASSERT_EQ(
      vulkan_device->readback_data(&destination_ptr, &output_ptr, &copy_size),
      RhiResult::success);
  for (const uint32_t value : output) {
    EXPECT_EQ(value, 12u);
  }

  const auto owner = program.register_external_dense_storage(
      adapter->cuda_allocation(), adapter->allocation_size(),
      [adapter] { adapter->close(); });
  EXPECT_TRUE(program.validate_external_dense_storage_owner(owner));
  program.finalize();
  EXPECT_TRUE(adapter->closed());

  vulkan_device->dealloc_memory(destination);
  vulkan_device->dealloc_memory(shared_allocation);
}

TEST(VulkanCudaInteropTest, HostFallbackWithoutExternalMemory) {
  if (!vulkan::is_vulkan_api_available() ||
      !CUDADriver::get_instance_without_context().detected()) {
    GTEST_SKIP();
  }

  cuda::CudaDevice cuda_device;
  vulkan::VulkanDeviceCreator::Params params;
  params.api_version = std::nullopt;
  auto creator = std::make_unique<vulkan::VulkanDeviceCreator>(params);
  auto *vulkan_device =
      static_cast<vulkan::VulkanDevice *>(creator->device());
  // Exercise the capability-negotiated fallback even on a developer machine
  // whose Vulkan driver supports external-memory exports.
  vulkan_device->vk_caps().external_memory = false;

  constexpr size_t kBytes = sizeof(uint32_t) * 16;
  Device::AllocParams vulkan_params;
  vulkan_params.size = kBytes;
  vulkan_params.usage = AllocUsage::Storage;
  DeviceAllocation vulkan_allocation;
  ASSERT_EQ(vulkan_device->allocate_memory(vulkan_params, &vulkan_allocation),
            RhiResult::success);

  Device::AllocParams cuda_params;
  cuda_params.size = kBytes;
  DeviceAllocation cuda_source;
  DeviceAllocation cuda_destination;
  ASSERT_EQ(cuda_device.allocate_memory(cuda_params, &cuda_source),
            RhiResult::success);
  ASSERT_EQ(cuda_device.allocate_memory(cuda_params, &cuda_destination),
            RhiResult::success);

  std::array<uint32_t, 16> input{};
  for (uint32_t i = 0; i < input.size(); ++i) {
    input[i] = i * 19 + 5;
  }
  const void *input_ptr = input.data();
  size_t copy_size = kBytes;
  DevicePtr source_ptr = cuda_source.get_ptr();
  ASSERT_EQ(cuda_device.upload_data(&source_ptr, &input_ptr, &copy_size),
            RhiResult::success);

  Device::memcpy_direct(vulkan_allocation.get_ptr(), cuda_source.get_ptr(),
                        kBytes);
  Device::memcpy_direct(cuda_destination.get_ptr(), vulkan_allocation.get_ptr(),
                        kBytes);

  std::array<uint32_t, 16> output{};
  void *output_ptr = output.data();
  copy_size = kBytes;
  DevicePtr destination_ptr = cuda_destination.get_ptr();
  ASSERT_EQ(cuda_device.readback_data(&destination_ptr, &output_ptr,
                                      &copy_size),
            RhiResult::success);
  EXPECT_EQ(output, input);

  vulkan_device->dealloc_memory(vulkan_allocation);
  cuda_device.dealloc_memory(cuda_source);
  cuda_device.dealloc_memory(cuda_destination);
}
#endif
