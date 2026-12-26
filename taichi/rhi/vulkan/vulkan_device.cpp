#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <list>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "taichi/rhi/vulkan/vulkan_common.h"
#include "taichi/rhi/vulkan/vulkan_utils.h"
#include "taichi/util/environ_config.h"
#include "taichi/rhi/vulkan/vulkan_loader.h"
#include "taichi/rhi/vulkan/vulkan_device.h"
#include "taichi/rhi/vulkan/vulkan_timeline.h"
#include "taichi/rhi/vulkan/vulkan_pipeline_diagnostics.h"
#include "taichi/rhi/vulkan/vulkan_mesh_shader.h"
#include "taichi/rhi/vulkan/vulkan_present_policy.h"
#include "taichi/system/profiler.h"
#include "taichi/rhi/common/spirv_capability.h"
#include "taichi/rhi/vulkan/vulkan_atomic_policy.h"
#include "external/SPIRV-Headers/include/spirv/unified1/spirv.hpp"

#include "spirv_reflect.h"

namespace taichi::lang {
namespace vulkan {

using namespace rhi_impl;

namespace {
// Boundaries returning RhiResult cannot throw. Keep the original operation
// and VkResult available to the fault reporter and to the caller's log.
RhiResult log_rhi_failure(const BackendRuntimeError &error) {
  RHI_LOG_ERROR(error.what());
  return error.backend_code() == VK_ERROR_OUT_OF_DEVICE_MEMORY ||
                 error.backend_code() == VK_ERROR_OUT_OF_HOST_MEMORY
             ? RhiResult::out_of_memory
             : RhiResult::error;
}

RhiResult report_creation_failure(Device &device,
                                  const BackendRuntimeError &error) {
  device.report_backend_error(error);
  return log_rhi_failure(error);
}

VkDescriptorBindingFlags descriptor_binding_flags(
    const VulkanResourceSet::Binding &binding,
    const VulkanCapabilities &caps) {
  // A set can mix ordinary UBOs with update-after-bind SSBOs. Only graph
  // descriptor patching requires both features to be enabled together.
  const bool update_after_bind =
      (binding.type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER &&
       caps.descriptor_storage_buffer_update_after_bind) ||
      (binding.type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER &&
       caps.descriptor_update_after_bind);
  return update_after_bind
             ? VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
                   (caps.descriptor_binding_partially_bound
                        ? VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT
                        : VkDescriptorBindingFlags{0})
             : VkDescriptorBindingFlags{0};
}
}  // namespace

const BidirMap<BufferFormat, VkFormat> buffer_format_map = {
    {BufferFormat::r8, VK_FORMAT_R8_UNORM},
    {BufferFormat::rg8, VK_FORMAT_R8G8_UNORM},
    {BufferFormat::rgba8, VK_FORMAT_R8G8B8A8_UNORM},
    {BufferFormat::rgba8srgb, VK_FORMAT_R8G8B8A8_SRGB},
    {BufferFormat::bgra8, VK_FORMAT_B8G8R8A8_UNORM},
    {BufferFormat::bgra8srgb, VK_FORMAT_B8G8R8A8_SRGB},
    {BufferFormat::r8u, VK_FORMAT_R8_UINT},
    {BufferFormat::rg8u, VK_FORMAT_R8G8_UINT},
    {BufferFormat::rgba8u, VK_FORMAT_R8G8B8A8_UINT},
    {BufferFormat::r8i, VK_FORMAT_R8_SINT},
    {BufferFormat::rg8i, VK_FORMAT_R8G8_SINT},
    {BufferFormat::rgba8i, VK_FORMAT_R8G8B8A8_SINT},
    {BufferFormat::r16, VK_FORMAT_R16_UNORM},
    {BufferFormat::rg16, VK_FORMAT_R16G16_UNORM},
    {BufferFormat::rgb16, VK_FORMAT_R16G16B16_UNORM},
    {BufferFormat::rgba16, VK_FORMAT_R16G16B16A16_UNORM},
    {BufferFormat::r16u, VK_FORMAT_R16_UINT},
    {BufferFormat::rg16u, VK_FORMAT_R16G16_UINT},
    {BufferFormat::rgb16u, VK_FORMAT_R16G16B16_UINT},
    {BufferFormat::rgba16u, VK_FORMAT_R16G16B16A16_UINT},
    {BufferFormat::r16i, VK_FORMAT_R16_SINT},
    {BufferFormat::rg16i, VK_FORMAT_R16G16_SINT},
    {BufferFormat::rgb16i, VK_FORMAT_R16G16B16_SINT},
    {BufferFormat::rgba16i, VK_FORMAT_R16G16B16A16_SINT},
    {BufferFormat::r16f, VK_FORMAT_R16_SFLOAT},
    {BufferFormat::rg16f, VK_FORMAT_R16G16_SFLOAT},
    {BufferFormat::rgb16f, VK_FORMAT_R16G16B16_SFLOAT},
    {BufferFormat::rgba16f, VK_FORMAT_R16G16B16A16_SFLOAT},
    {BufferFormat::r32u, VK_FORMAT_R32_UINT},
    {BufferFormat::rg32u, VK_FORMAT_R32G32_UINT},
    {BufferFormat::rgb32u, VK_FORMAT_R32G32B32_UINT},
    {BufferFormat::rgba32u, VK_FORMAT_R32G32B32A32_UINT},
    {BufferFormat::r32i, VK_FORMAT_R32_SINT},
    {BufferFormat::rg32i, VK_FORMAT_R32G32_SINT},
    {BufferFormat::rgb32i, VK_FORMAT_R32G32B32_SINT},
    {BufferFormat::rgba32i, VK_FORMAT_R32G32B32A32_SINT},
    {BufferFormat::r32f, VK_FORMAT_R32_SFLOAT},
    {BufferFormat::rg32f, VK_FORMAT_R32G32_SFLOAT},
    {BufferFormat::rgb32f, VK_FORMAT_R32G32B32_SFLOAT},
    {BufferFormat::rgba32f, VK_FORMAT_R32G32B32A32_SFLOAT},
    {BufferFormat::depth16, VK_FORMAT_D16_UNORM},
    {BufferFormat::depth24stencil8, VK_FORMAT_D24_UNORM_S8_UINT},
    {BufferFormat::depth32f, VK_FORMAT_D32_SFLOAT}};

RhiReturn<VkFormat> buffer_format_ti_to_vk(BufferFormat f) {
  if (!buffer_format_map.exists(f)) {
    RHI_LOG_ERROR("BufferFormat cannot be mapped to vk");
    return {RhiResult::not_supported, VK_FORMAT_UNDEFINED};
  }
  return {RhiResult::success, buffer_format_map.at(f)};
}

RhiReturn<BufferFormat> buffer_format_vk_to_ti(VkFormat f) {
  if (!buffer_format_map.exists(f)) {
    RHI_LOG_ERROR("VkFormat cannot be mapped to ti");
    return {RhiResult::not_supported, BufferFormat::unknown};
  }
  return {RhiResult::success, buffer_format_map.backend2rhi.at(f)};
}

const BidirMap<ImageLayout, VkImageLayout> image_layout_map = {
    {ImageLayout::undefined, VK_IMAGE_LAYOUT_UNDEFINED},
    {ImageLayout::shader_read, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
    {ImageLayout::shader_write, VK_IMAGE_LAYOUT_GENERAL},
    {ImageLayout::shader_read_write, VK_IMAGE_LAYOUT_GENERAL},
    {ImageLayout::color_attachment, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
    {ImageLayout::color_attachment_read,
     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
    {ImageLayout::depth_attachment,
     VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL},
    {ImageLayout::depth_attachment_read,
     VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL},
    {ImageLayout::transfer_dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL},
    {ImageLayout::transfer_src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL},
    {ImageLayout::present_src, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR}};

VkImageLayout image_layout_ti_to_vk(ImageLayout layout) {
  if (!image_layout_map.exists(layout)) {
    RHI_LOG_ERROR("ImageLayout cannot be mapped to vk");
    return VK_IMAGE_LAYOUT_UNDEFINED;
  }
  return image_layout_map.at(layout);
}

const BidirMap<BlendOp, VkBlendOp> blend_op_map = {
    {BlendOp::add, VK_BLEND_OP_ADD},
    {BlendOp::subtract, VK_BLEND_OP_SUBTRACT},
    {BlendOp::reverse_subtract, VK_BLEND_OP_REVERSE_SUBTRACT},
    {BlendOp::min, VK_BLEND_OP_MIN},
    {BlendOp::max, VK_BLEND_OP_MAX}};

RhiReturn<VkBlendOp> blend_op_ti_to_vk(BlendOp op) {
  if (!blend_op_map.exists(op)) {
    RHI_LOG_ERROR("BlendOp cannot be mapped to vk");
    return {RhiResult::not_supported, VK_BLEND_OP_ADD};
  }
  return {RhiResult::success, blend_op_map.at(op)};
}

const BidirMap<BlendFactor, VkBlendFactor> blend_factor_map = {
    {BlendFactor::zero, VK_BLEND_FACTOR_ZERO},
    {BlendFactor::one, VK_BLEND_FACTOR_ONE},
    {BlendFactor::src_color, VK_BLEND_FACTOR_SRC_COLOR},
    {BlendFactor::one_minus_src_color, VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR},
    {BlendFactor::dst_color, VK_BLEND_FACTOR_DST_COLOR},
    {BlendFactor::one_minus_dst_color, VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR},
    {BlendFactor::src_alpha, VK_BLEND_FACTOR_SRC_ALPHA},
    {BlendFactor::one_minus_src_alpha, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA},
    {BlendFactor::dst_alpha, VK_BLEND_FACTOR_DST_ALPHA},
    {BlendFactor::one_minus_dst_alpha, VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA},
};

RhiReturn<VkBlendFactor> blend_factor_ti_to_vk(BlendFactor factor) {
  if (!blend_factor_map.exists(factor)) {
    RHI_LOG_ERROR("BlendFactor cannot be mapped to vk");
    return {RhiResult::not_supported, VK_BLEND_FACTOR_ONE};
  }
  return {RhiResult::success, blend_factor_map.at(factor)};
}

VulkanPipelineCache::VulkanPipelineCache(VulkanDevice *device,
                                         size_t initial_size,
                                         const void *initial_data)
    : device_(device) {
  cache_ = vkapi::create_pipeline_cache(device_->vk_device(), 0, initial_size,
                                        initial_data);
}

VulkanPipelineCache ::~VulkanPipelineCache() {
}

void *VulkanPipelineCache::data() noexcept {
  std::lock_guard<std::mutex> data_lock(mutex_);
  if (!cache_) {
    return nullptr;
  }

  std::lock_guard<std::mutex> cache_lock(cache_->mutex);

  try {
    constexpr int kMaxSnapshotAttempts = 3;
    for (int attempt = 0; attempt < kMaxSnapshotAttempts; ++attempt) {
      size_t queried_size = 0;
      VkResult result = device_->vk_device().functions().vkGetPipelineCacheData(
          device_->vk_device(), cache_->cache, &queried_size, nullptr);
      if (result != VK_SUCCESS) {
        char message[128];
        std::snprintf(message, sizeof(message),
                      "failed to query pipeline cache size: VkResult %d",
                      static_cast<int>(result));
        RHI_LOG_ERROR(message);
        data_shadow_.clear();
        return nullptr;
      }
      if (queried_size == 0) {
        data_shadow_.clear();
        return nullptr;
      }

      std::vector<uint8_t> snapshot(queried_size);
      size_t written_size = snapshot.size();
      result = device_->vk_device().functions().vkGetPipelineCacheData(
          device_->vk_device(), cache_->cache, &written_size, snapshot.data());
      if (result == VK_SUCCESS) {
        snapshot.resize(written_size);
        data_shadow_.swap(snapshot);
        return data_shadow_.empty() ? nullptr : data_shadow_.data();
      }
      if (result != VK_INCOMPLETE) {
        char message[128];
        std::snprintf(message, sizeof(message),
                      "failed to read pipeline cache data: VkResult %d",
                      static_cast<int>(result));
        RHI_LOG_ERROR(message);
        data_shadow_.clear();
        return nullptr;
      }
    }
  } catch (std::bad_alloc &) {
    RHI_LOG_ERROR("out of memory while snapshotting pipeline cache");
  }

  RHI_LOG_ERROR("pipeline cache snapshot did not stabilize");
  data_shadow_.clear();
  return nullptr;
}

size_t VulkanPipelineCache::size() const noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  return data_shadow_.size();
}

VulkanPipeline::VulkanPipeline(const Params &params)
    : ti_device_(*params.device),
      device_(params.device->vk_device()),
      name_(params.name),
      cache_(params.cache) {
  TI_COMPILE_PROFILER("cpp.vulkan.pipeline:" + params.name);
  VulkanPipelineDiagnostics diagnostics(params);
  try {
    diagnostics.event("preparing_layout_and_shader");
    create_descriptor_set_layout(params);
    create_shader_stages(params);
    create_pipeline_layout();
    diagnostics.event("pipeline_call_started");
    create_compute_pipeline(params);
    diagnostics.event("pipeline_call_returned", "", VK_SUCCESS);
  } catch (...) {
    // A throwing constructor does not run VulkanPipeline's destructor.
    for (auto module : shader_modules_) {
      device_.functions().vkDestroyShaderModule(device_, module, kNoVkAllocCallbacks);
    }
    shader_modules_.clear();
    try {
      throw;
    } catch (const BackendRuntimeError &error) {
      diagnostics.event("backend_error", error.what(), error.backend_code());
    } catch (const std::exception &error) {
      diagnostics.event("construction_error", error.what());
    }
    throw;
  }

  for (VkShaderModule shader_module : shader_modules_) {
    device_.functions().vkDestroyShaderModule(device_, shader_module,
                                              kNoVkAllocCallbacks);
  }
  shader_modules_.clear();
}

VulkanPipeline::VulkanPipeline(
    const Params &params,
    const RasterParams &raster_params,
    const std::vector<VertexInputBinding> &vertex_inputs,
    const std::vector<VertexInputAttribute> &vertex_attrs)
    : ti_device_(*params.device),
      device_(params.device->vk_device()),
      name_(params.name),
      cache_(params.cache) {
  this->graphics_pipeline_template_ =
      std::make_unique<GraphicsPipelineTemplate>();
  bind_point_ = VK_PIPELINE_BIND_POINT_GRAPHICS;

  try {
    create_descriptor_set_layout(params);
    create_shader_stages(params);
    create_pipeline_layout();
    create_graphics_pipeline(raster_params, vertex_inputs, vertex_attrs);
  } catch (...) {
    // The destructor is not called when construction fails. Keep shader
    // modules on success for later render-pass variants, but release every
    // module already created if any stage or template preparation throws.
    for (auto module : shader_modules_) {
      device_.functions().vkDestroyShaderModule(device_, module,
                                                kNoVkAllocCallbacks);
    }
    shader_modules_.clear();
    throw;
  }
}

void VulkanPipeline::validate_color_attachment_types(const std::vector<int> &types) const {
  TI_ERROR_IF(!graphics_pipeline_template_ ||
                  types != graphics_pipeline_template_->color_output_types,
              "Color attachment count/numeric types must match consecutive fragment output locations");
}

bool VulkanPipeline::color_attachment_blends(std::size_t index) const {
  return graphics_pipeline_template_->blend_attachments.at(index).blendEnable;
}

const std::vector<uint64_t> &VulkanPipeline::graphics_writable_buffers() const {
  RHI_ASSERT(graphics_pipeline_template_);
  return graphics_pipeline_template_->writable_buffers;
}

void VulkanPipeline::validate_sampled_texture(std::uint32_t set,
                                             std::uint32_t binding,
                                             bool comparison) const {
  const auto found = comparison_samplers_.find({set, binding});
  TI_ERROR_IF(found == comparison_samplers_.end() || found->second != comparison,
              "Graphics shader sampled-image declaration and sampler compare_op do not match");
}

void VulkanPipeline::validate_acceleration_structure_bindings(
    const std::vector<std::pair<std::uint32_t, std::uint32_t>> &bindings)
    const {
  // Reflection already indexes exactly these descriptors across all stages.
  // In particular, an ordinary draw with no AS must not scan every resource.
  std::set<std::pair<std::uint32_t, std::uint32_t>> declared(bindings.begin(),
                                                         bindings.end());
  for (const auto &[point, stages] : acceleration_structure_stages_) {
    TI_ERROR_IF(declared.find(point) == declared.end(),
                "Graphics shader AS set {} binding {} is missing", point.first,
                point.second);
  }
  TI_ERROR_IF(acceleration_structure_stages_.size() != bindings.size(),
              "Graphics AS declarations do not match shader descriptors");
}

VkPipelineStageFlags VulkanPipeline::acceleration_structure_stages(
    std::uint32_t set, std::uint32_t binding) const {
  return acceleration_structure_stages_.at({set, binding});
}

VulkanPipeline::~VulkanPipeline() {
  for (VkShaderModule shader_module : shader_modules_) {
    device_.functions().vkDestroyShaderModule(device_, shader_module,
                                              kNoVkAllocCallbacks);
  }
  shader_modules_.clear();
}

VkShaderModule VulkanPipeline::create_shader_module(
    const vkapi::DeviceHandle &device,
    const SpirvCodeView &code) {
  VkShaderModuleCreateInfo create_info{};
  create_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  create_info.codeSize = code.size;
  create_info.pCode = code.data;

  VkShaderModule shader_module;
  VkResult res = device.functions().vkCreateShaderModule(
      device, &create_info, kNoVkAllocCallbacks, &shader_module);
  RHI_THROW_UNLESS(
      res == VK_SUCCESS,
      BackendRuntimeError(
          Arch::vulkan, res, "vkCreateShaderModule",
          fmt::format("vkCreateShaderModule returned VkResult {} (entry='{}', "
                      "stage={}, bytes={})",
                      int(res), code.entry_point, int(code.stage), code.size)));
  return shader_module;
}

vkapi::IVkPipeline VulkanPipeline::graphics_pipeline(
    const VulkanRenderPassDesc &renderpass_desc,
    vkapi::IVkRenderPass renderpass) {
  std::lock_guard<std::mutex> lock(graphics_pipeline_mutex_);
  if (auto found = graphics_pipeline_.find(renderpass_desc);
      found != graphics_pipeline_.end()) {
    return found->second;
  }

  vkapi::IVkPipeline pipeline = vkapi::create_graphics_pipeline(
      device_, &graphics_pipeline_template_->pipeline_info, renderpass,
      pipeline_layout_, cache_);

  graphics_pipeline_[renderpass_desc] = pipeline;

  return pipeline;
}

vkapi::IVkPipeline VulkanPipeline::graphics_pipeline_dynamic(
    const VulkanRenderPassDesc &renderpass_desc) {
  std::lock_guard<std::mutex> lock(graphics_pipeline_mutex_);
  if (auto found = graphics_pipeline_dynamic_.find(renderpass_desc);
      found != graphics_pipeline_dynamic_.end()) {
    return found->second;
  }

  std::vector<VkFormat> color_attachment_formats;
  for (const auto &color_attachment : renderpass_desc.color_attachments) {
    color_attachment_formats.push_back(color_attachment.first);
  }

  VkPipelineRenderingCreateInfoKHR rendering_info{};
  rendering_info.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_KHR;
  rendering_info.pNext = nullptr;
  rendering_info.viewMask = 0;
  rendering_info.colorAttachmentCount =
      renderpass_desc.color_attachments.size();
  rendering_info.pColorAttachmentFormats = color_attachment_formats.data();
  rendering_info.depthAttachmentFormat = renderpass_desc.depth_attachment;
  rendering_info.stencilAttachmentFormat = VK_FORMAT_UNDEFINED;

  vkapi::IVkPipeline pipeline = vkapi::create_graphics_pipeline_dynamic(
      device_, &graphics_pipeline_template_->pipeline_info, &rendering_info,
      pipeline_layout_, cache_);

  graphics_pipeline_dynamic_[renderpass_desc] = pipeline;

  return pipeline;
}

namespace {
bool storage_members_read_only(const SpvReflectBlockVariable &block) {
  // SPIRV-Reflect aggregates NonWritable from ANY member into the root block.
  // A mixed readonly/writable block still requires stores support: inspect all
  // members instead of trusting that aggregate (or the SRV resource flag).
  if (!block.member_count)
    return false;
  for (uint32_t i = 0; i < block.member_count; ++i) {
    const auto &member = block.members[i];
    if (!(member.decoration_flags & SPV_REFLECT_DECORATION_NON_WRITABLE) &&
        !storage_members_read_only(member))
      return false;
  }
  return true;
}
}  // namespace

void VulkanPipeline::create_descriptor_set_layout(const Params &params) {
  TI_COMPILE_PROFILER("cpp.vulkan.descriptor_reflection_and_layout");
  std::map<std::pair<std::uint32_t, std::uint32_t>,
           std::pair<SpvReflectDescriptorType, std::uint32_t>>
      interface_descriptors;
  for (auto &code_view : params.code) {
    spv_reflect::ShaderModule reflection(code_view.size, code_view.data);
    RHI_THROW_UNLESS(reflection.GetResult() == SPV_REFLECT_RESULT_SUCCESS,
                     std::runtime_error("spvReflectCreateShaderModule failed"));
    const auto &module = reflection.GetShaderModule();
    const auto *entry = spvReflectGetEntryPoint(&module, code_view.entry_point.c_str());
    RHI_THROW_UNLESS(entry && static_cast<VkShaderStageFlagBits>(entry->shader_stage) == code_view.stage,
                     std::invalid_argument("SPIR-V entry point is missing or has the wrong shader stage"));
    SpvReflectResult result;

    validate_mesh_shader_limits(code_view.data, code_view.size, entry->id,
                                code_view.stage, ti_device_.vk_caps());
    if (ti_device_.disable_shared_atomic64() &&
        code_view.stage == VK_SHADER_STAGE_COMPUTE_BIT) {
      if (const char *op = shared_atomic64_opcode(
              code_view.data, code_view.size / sizeof(uint32_t))) {
        const auto &props = ti_device_.get_vk_physical_device_props();
        throw std::runtime_error(fmt::format(
            "Vulkan Workgroup 64-bit atomic Op{} disabled for '{}' on "
            "{:04x}:{:04x} (driverVersion={}, TI_VULKAN_DISABLE_SHARED_ATOMIC64). "
            "Use a non-atomic shared reduction or a supported buffer operation.",
            op, name_, props.vendorID, props.deviceID, props.driverVersion));
      }
    }

    if (bind_point_ == VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR ||
        bind_point_ == VK_PIPELINE_BIND_POINT_GRAPHICS) {
      std::uint32_t count = 0;
      result = reflection.EnumerateEntryPointPushConstantBlocks(
          code_view.entry_point.c_str(), &count, nullptr);
      RHI_THROW_UNLESS(result == SPV_REFLECT_RESULT_SUCCESS,
                       std::invalid_argument("Cannot reflect shader push constants"));
      // Neither the JIT nor native raster draw contract supplies push constants.
      // Reject this interface before accepting a pipeline with undefined inputs.
      RHI_THROW_UNLESS(bind_point_ != VK_PIPELINE_BIND_POINT_GRAPHICS || !count,
                       std::invalid_argument("Graphics push constants require an explicit binding contract"));
      std::vector<SpvReflectBlockVariable *> blocks(count);
      result = reflection.EnumerateEntryPointPushConstantBlocks(
          code_view.entry_point.c_str(), &count, blocks.data());
      RHI_THROW_UNLESS(result == SPV_REFLECT_RESULT_SUCCESS,
                       std::invalid_argument("Cannot reflect shader push constants"));
      for (const auto *block : blocks) {
        RHI_THROW_UNLESS(block->offset <= 128 && block->size <= 128 - block->offset,
                         std::invalid_argument("Ray push constants exceed the 128-byte pipeline layout"));
        required_ray_push_constant_bytes_ = std::max(
            required_ray_push_constant_bytes_, block->offset + block->size);
      }
    }

    uint32_t set_count = 0;
    // Compute task metadata describes the module-wide descriptor ABI,
    // including unused declarations in older cached/AOT shaders. Restricting
    // it to active entry-point resources makes valid supplied bindings change
    // the layout. Graphics/ray modules need entry-point-specific interfaces.
    const auto descriptor_sets = [&](uint32_t *count,
                                     SpvReflectDescriptorSet **sets) {
      if (code_view.stage == VK_SHADER_STAGE_COMPUTE_BIT)
        return reflection.EnumerateDescriptorSets(count, sets);
      return reflection.EnumerateEntryPointDescriptorSets(
          code_view.entry_point.c_str(), count, sets);
    };
    result = descriptor_sets(&set_count, nullptr);
    RHI_THROW_UNLESS(result == SPV_REFLECT_RESULT_SUCCESS,
                     std::runtime_error("Failed to enumerate number of sets"));
    std::vector<SpvReflectDescriptorSet *> desc_sets(set_count);
    result = descriptor_sets(&set_count, desc_sets.data());
    RHI_THROW_UNLESS(
        result == SPV_REFLECT_RESULT_SUCCESS,
        std::runtime_error("spvReflectEnumerateDescriptorSets failed"));

    std::uint64_t stage_sampled_images = 0;
    std::uint64_t stage_resources = 0;
    for (const SpvReflectDescriptorSet *desc_set : desc_sets) {
      for (std::uint32_t i = 0; i < desc_set->binding_count; ++i) {
        const SpvReflectDescriptorBinding *binding = desc_set->bindings[i];
        const auto &caps = ti_device_.vk_caps();
        const bool fragment_needs_read_only =
            code_view.stage == VK_SHADER_STAGE_FRAGMENT_BIT &&
            !caps.fragment_stores_and_atomics;
        const bool vertex_needs_read_only =
            (code_view.stage & (VK_SHADER_STAGE_VERTEX_BIT |
                                VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
                                VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT |
                                VK_SHADER_STAGE_GEOMETRY_BIT)) &&
            !caps.vertex_pipeline_stores_and_atomics;
        const bool storage_buffer = binding->descriptor_type ==
                                    SPV_REFLECT_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        const bool read_only =
            (graphics_pipeline_template_ || fragment_needs_read_only ||
             vertex_needs_read_only) &&
            ((binding->decoration_flags &
              SPV_REFLECT_DECORATION_NON_WRITABLE) ||
             (storage_buffer && storage_members_read_only(binding->block)));
        if (graphics_pipeline_template_ && storage_buffer && !read_only)
          graphics_pipeline_template_->writable_buffers.push_back(
              (uint64_t(desc_set->set) << 32) | binding->binding);
        if ((fragment_needs_read_only || vertex_needs_read_only) &&
            (binding->descriptor_type ==
                 SPV_REFLECT_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
             binding->descriptor_type ==
                 SPV_REFLECT_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
             binding->descriptor_type ==
                 SPV_REFLECT_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER)) {
          RHI_THROW_UNLESS(
              read_only, std::invalid_argument(
                             fragment_needs_read_only
                                 ? "Writable fragment storage requires "
                                   "fragmentStoresAndAtomics"
                                 : "Writable vertex pipeline storage requires "
                                   "vertexPipelineStoresAndAtomics"));
        }
        if (bind_point_ != VK_PIPELINE_BIND_POINT_COMPUTE) {
          const auto declaration =
              std::make_pair(binding->descriptor_type, binding->count);
          const auto [found, inserted] = interface_descriptors.emplace(
              std::make_pair(desc_set->set, binding->binding), declaration);
          RHI_THROW_UNLESS(
              inserted || found->second == declaration,
              std::invalid_argument("Shader stages must agree on descriptor "
                                    "type and array count"));
        }
        if (bind_point_ == VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR) {
          RHI_THROW_UNLESS(
              binding->count == 1 ||
                  binding->descriptor_type ==
                      SPV_REFLECT_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
                  binding->descriptor_type ==
                      SPV_REFLECT_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
              std::invalid_argument("Ray descriptor arrays are supported for "
                                    "storage buffers and combined samplers"));
        }
        RHI_THROW_UNLESS(
            binding->count > 0,
            std::invalid_argument(
                "Runtime-sized descriptor arrays require an explicit "
                "variable-count provider"));
        stage_resources += binding->count;
        if (binding->descriptor_type ==
            SPV_REFLECT_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
          stage_sampled_images += binding->count;
        }
      }
    }
    const auto &limits = ti_device_.vk_caps();
    const auto sampled_image_limit =
        std::min({limits.max_per_stage_descriptor_sampled_images,
                  limits.max_descriptor_set_sampled_images,
                  limits.max_per_stage_descriptor_samplers,
                  limits.max_descriptor_set_samplers});
    RHI_THROW_UNLESS(
        stage_sampled_images <= sampled_image_limit,
        std::invalid_argument(fmt::format(
            "Shader combined image-sampler descriptors exceed Vulkan device "
            "limits: required={}, available={} (sampled images per-stage={}, "
            "layout={}, samplers per-stage={}, layout={})",
            stage_sampled_images, sampled_image_limit,
            limits.max_per_stage_descriptor_sampled_images,
            limits.max_descriptor_set_sampled_images,
            limits.max_per_stage_descriptor_samplers,
            limits.max_descriptor_set_samplers)));
    RHI_THROW_UNLESS(
        stage_resources <= limits.max_per_stage_resources,
        std::invalid_argument(fmt::format(
            "Shader descriptor resources exceed the Vulkan per-stage limit: "
            "required={}, available={}",
            stage_resources, limits.max_per_stage_resources)));

    for (SpvReflectDescriptorSet *desc_set : desc_sets) {
      uint32_t set_index = desc_set->set;
      if (set_templates_.find(set_index) == set_templates_.end()) {
        set_templates_.insert({set_index, VulkanResourceSet(&ti_device_)});
      }
      VulkanResourceSet &set = set_templates_.at(set_index);

      for (int i = 0; i < desc_set->binding_count; i++) {
        SpvReflectDescriptorBinding *desc_binding = desc_set->bindings[i];

        if (desc_binding->descriptor_type ==
            SPV_REFLECT_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
          RHI_THROW_UNLESS(
              desc_binding->count > 0,
              std::invalid_argument(
                  "Runtime-sized storage-buffer descriptor arrays require "
                  "an explicit variable-count provider"));
          if (desc_binding->count > 1) {
            set.rw_buffer_array(
                desc_binding->binding,
                std::vector<DeviceAllocation>(desc_binding->count,
                                              kDeviceNullAllocation));
          } else {
            set.rw_buffer(desc_binding->binding, kDeviceNullPtr, 0);
          }
        } else if (desc_binding->descriptor_type ==
                   SPV_REFLECT_DESCRIPTOR_TYPE_UNIFORM_BUFFER) {
          set.buffer(desc_binding->binding, kDeviceNullPtr, 0);
        } else if (desc_binding->descriptor_type ==
                   SPV_REFLECT_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
          const auto [found, inserted] = comparison_samplers_.emplace(
              std::make_pair(set_index, desc_binding->binding), desc_binding->image.depth == 1);
          if (!inserted && found->second != (desc_binding->image.depth == 1)) {
            TI_ERROR("Shader stages disagree on comparison sampler binding");
          }
          if (desc_binding->count > 1) {
            set.image_array(
                desc_binding->binding,
                std::vector<DeviceAllocation>(desc_binding->count,
                                              kDeviceNullAllocation),
                std::vector<ImageSamplerConfig>(desc_binding->count));
          } else {
            set.image(desc_binding->binding, kDeviceNullAllocation, {});
          }
        } else if (desc_binding->descriptor_type ==
                   SPV_REFLECT_DESCRIPTOR_TYPE_STORAGE_IMAGE) {
          set.rw_image(desc_binding->binding, kDeviceNullAllocation, {});
        } else if (desc_binding->descriptor_type ==
                   SPV_REFLECT_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR) {
          if (desc_binding->count != 1) {
            TI_ERROR(
                "Acceleration-structure descriptor arrays are not supported");
          }
          set.acceleration_structure(desc_binding->binding, nullptr);
          VkPipelineStageFlags stage = 0;
          switch (entry->shader_stage) {
            case SPV_REFLECT_SHADER_STAGE_RAYGEN_BIT_KHR:
            case SPV_REFLECT_SHADER_STAGE_MISS_BIT_KHR:
            case SPV_REFLECT_SHADER_STAGE_CLOSEST_HIT_BIT_KHR:
            case SPV_REFLECT_SHADER_STAGE_ANY_HIT_BIT_KHR:
              stage = VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR;
              break;
            case SPV_REFLECT_SHADER_STAGE_VERTEX_BIT:
              stage = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT;
              break;
            case SPV_REFLECT_SHADER_STAGE_FRAGMENT_BIT:
              stage = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
              break;
            case SPV_REFLECT_SHADER_STAGE_COMPUTE_BIT:
              stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
              break;
            case SPV_REFLECT_SHADER_STAGE_TASK_BIT_EXT:
              stage = VK_PIPELINE_STAGE_TASK_SHADER_BIT_EXT;
              break;
            case SPV_REFLECT_SHADER_STAGE_MESH_BIT_EXT:
              stage = VK_PIPELINE_STAGE_MESH_SHADER_BIT_EXT;
              break;
            default:
              TI_ERROR("Unsupported acceleration-structure shader stage");
          }
          acceleration_structure_stages_[{set_index, desc_binding->binding}] |= stage;
        } else {
          RHI_THROW_UNLESS(bind_point_ != VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR,
                           std::invalid_argument("Unsupported ray descriptor type"));
          RHI_LOG_ERROR("Unrecognized binding ignored");
        }
      }
    }

    // Handle special vertex shaders stuff
    // if (code_view.stage == VK_SHADER_STAGE_VERTEX_BIT) {
    //   uint32_t attrib_count;
    //   result =
    //       spvReflectEnumerateInputVariables(&module, &attrib_count, nullptr);
    //   RHI_ASSERT(result == SPV_REFLECT_RESULT_SUCCESS);
    //   std::vector<SpvReflectInterfaceVariable *> attribs(attrib_count);
    //   result = spvReflectEnumerateInputVariables(&module, &attrib_count,
    //                                               attribs.data());
    //   RHI_ASSERT(result == SPV_REFLECT_RESULT_SUCCESS);

    //   for (SpvReflectInterfaceVariable *attrib : attribs) {
    //     uint32_t location = attrib->location;
    //     SpvReflectTypeDescription *type = attrib->type_description;
    //     TI_WARN("attrib {}:{}", location, type->type_name);
    //   }
    // }

    if (code_view.stage == VK_SHADER_STAGE_FRAGMENT_BIT) {
      uint32_t render_target_count = 0;
      result = reflection.EnumerateEntryPointOutputVariables(
          code_view.entry_point.c_str(), &render_target_count, nullptr);
      RHI_THROW_UNLESS(
          result == SPV_REFLECT_RESULT_SUCCESS,
          std::runtime_error("Failed to enumerate number of output vars"));

      std::vector<SpvReflectInterfaceVariable *> variables(render_target_count);
      result = reflection.EnumerateEntryPointOutputVariables(
          code_view.entry_point.c_str(), &render_target_count, variables.data());

      RHI_THROW_UNLESS(
          result == SPV_REFLECT_RESULT_SUCCESS,
          std::runtime_error("spvReflectEnumerateOutputVariables failed"));

      render_target_count = 0;

      for (auto var : variables) {
        // We want to remove auxiliary outputs such as frag depth
        if (static_cast<int>(var->built_in) == -1) {
          TI_ERROR_IF(var->location >= ti_device_.vk_caps().max_color_attachments,
                      "Fragment output location exceeds maxColorAttachments");
          render_target_count = std::max(render_target_count, var->location + 1);
        }
      }

      auto &output_types = graphics_pipeline_template_->color_output_types;
      output_types.resize(render_target_count, 0);
      for (const auto *var : variables) {
        if (static_cast<int>(var->built_in) == -1) {
          const auto flags = var->type_description->type_flags;
          output_types[var->location] = (flags & SPV_REFLECT_TYPE_FLAG_FLOAT)
              ? 1 : ((flags & SPV_REFLECT_TYPE_FLAG_INT)
                         ? (var->numeric.scalar.signedness ? 2 : 3) : 0);
        }
      }

      graphics_pipeline_template_->blend_attachments.resize(
          render_target_count);

      VkPipelineColorBlendAttachmentState default_state{};
      default_state.colorWriteMask =
          VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
          VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
      default_state.blendEnable = VK_FALSE;

      std::fill(graphics_pipeline_template_->blend_attachments.begin(),
                graphics_pipeline_template_->blend_attachments.end(),
                default_state);
    }
  }

  // Layouts expose each merged binding to VK_SHADER_STAGE_ALL. Count each
  // binding once across stages, and each set's update-after-bind policy once.
  // Per-stage reflection alone misses the union of distinct stage resources.
  const auto &caps = ti_device_.vk_caps();
  std::uint64_t storage_total = 0;
  std::uint64_t storage_without_update_after_bind = 0;
  for (const auto &[index, resources] : set_templates_) {
    std::uint64_t storage = 0;
    bool update_after_bind = false;
    for (const auto &[binding, descriptor] : resources.get_bindings()) {
      if (descriptor.type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
        storage += VulkanResourceSet::descriptor_count(descriptor);
      update_after_bind |= descriptor_binding_flags(descriptor, caps) != 0;
    }
    storage_total += storage;
    if (!update_after_bind)
      storage_without_update_after_bind += storage;
  }
  const auto ordinary_stage = caps.max_per_stage_descriptor_storage_buffers;
  const auto ordinary_set = caps.max_descriptor_set_storage_buffers;
  const auto uab_stage =
      caps.max_per_stage_descriptor_update_after_bind_storage_buffers;
  const auto uab_set =
      caps.max_descriptor_set_update_after_bind_storage_buffers;
  const auto ordinary_limit = std::min(ordinary_stage, ordinary_set);
  const auto total_limit = std::min(std::max(ordinary_stage, uab_stage),
                                    std::max(ordinary_set, uab_set));
  RHI_THROW_UNLESS(
      storage_without_update_after_bind <= ordinary_limit &&
          storage_total <= total_limit,
      std::invalid_argument(fmt::format(
          "Merged storage-buffer descriptors exceed Vulkan device limits: "
          "ordinary required={}, available={} (per-stage={}, layout={}), "
          "total required={}, available={} (update-after-bind count={}, "
          "per-stage={}, layout={})",
          storage_without_update_after_bind, ordinary_limit, ordinary_stage,
          ordinary_set, storage_total, total_limit,
          storage_total - storage_without_update_after_bind, uab_stage,
          uab_set)));

  // A program can have no binding sets at all.
  if (set_templates_.size()) {
    // We need to verify the set layouts are all continous
    uint32_t max_set = 0;
    for (auto &[index, layout_template] : set_templates_) {
      max_set = std::max(index, max_set);
    }
    RHI_THROW_UNLESS(
        max_set + 1 == set_templates_.size(),
        std::invalid_argument("Sets must be continous & start with 0"));

    set_layouts_.resize(set_templates_.size(), nullptr);
    for (auto &[index, layout_template] : set_templates_) {
      try {
        set_layouts_[index] = ti_device_.get_desc_set_layout(layout_template);
      } catch (const BackendRuntimeError &error) {
        throw BackendRuntimeError(
            error.backend(), error.backend_code(), error.operation(),
            fmt::format("pipeline '{}', descriptor set {}: {}", name_, index,
                        error.what()));
      }
    }
  }
}

void VulkanPipeline::create_shader_stages(const Params &params) {
  if (graphics_pipeline_template_) {
    auto &writable = graphics_pipeline_template_->writable_buffers;
    std::sort(writable.begin(), writable.end());
    writable.erase(std::unique(writable.begin(), writable.end()), writable.end());
  }
  TI_COMPILE_PROFILER("cpp.vulkan.create_shader_modules");
  // Reserve before creating handles; allocation failure cannot strand a module.
  shader_modules_.reserve(params.code.size());
  shader_stages_.reserve(params.code.size());
  shader_entry_points_.reserve(params.code.size());
  for (auto &code_view : params.code) {
    VkPipelineShaderStageCreateInfo &shader_stage_info =
        shader_stages_.emplace_back();

    if (params.require_full_subgroups ||
        spirv_declares_capability(code_view.data, code_view.size / 4,
                                  spv::CapabilityCooperativeMatrixKHR)) {
      RHI_THROW_UNLESS(
          code_view.stage == VK_SHADER_STAGE_COMPUTE_BIT &&
              ti_device_.vk_caps().compute_full_subgroups,
          std::invalid_argument("This shader requires full compute subgroups"));
      shader_stage_info.flags |=
          VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    }
    shader_entry_points_.push_back(code_view.entry_point);
    VkShaderModule shader_module = create_shader_module(device_, code_view);

    shader_stage_info.sType =
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    shader_stage_info.stage = code_view.stage;
    shader_stage_info.module = shader_module;
    shader_stage_info.pName = shader_entry_points_.back().c_str();

    shader_modules_.push_back(shader_module);
  }
}

void VulkanPipeline::create_pipeline_layout() {
  TI_COMPILE_PROFILER("cpp.vulkan.create_pipeline_layout");
  VkPushConstantRange push_constant_range{};
  push_constant_range.stageFlags = VK_SHADER_STAGE_ALL;
  push_constant_range.offset = 0;
  push_constant_range.size = 128;
  pipeline_layout_ =
      vkapi::create_pipeline_layout(device_, set_layouts_, 1,
                                    &push_constant_range);
}

void VulkanPipeline::create_compute_pipeline(const Params &params) {
  TI_COMPILE_PROFILER("cpp.vulkan.driver_create_compute_pipeline");
  std::array<char, 512> msg_buf;
  RHI_DEBUG_SNPRINTF(msg_buf.data(), msg_buf.size(),
                     "Compiling Vulkan pipeline %s", params.name.data());
  RHI_LOG_DEBUG(msg_buf.data());
  pipeline_ = vkapi::create_compute_pipeline(device_, 0, shader_stages_[0],
                                             pipeline_layout_, params.cache);
}

void VulkanPipeline::create_graphics_pipeline(
    const RasterParams &raster_params,
    const std::vector<VertexInputBinding> &vertex_inputs,
    const std::vector<VertexInputAttribute> &vertex_attrs) {
  const bool mesh_pipeline = std::any_of(
      shader_stages_.begin(), shader_stages_.end(),
      [](const VkPipelineShaderStageCreateInfo &stage) {
        return stage.stage == VK_SHADER_STAGE_MESH_BIT_EXT;
      });
  // Use dynamic viewport state. These two are just dummies
  VkViewport viewport{};
  viewport.width = 1;
  viewport.height = 1;
  viewport.x = 0;
  viewport.y = 0;
  viewport.minDepth = 0.0;
  viewport.maxDepth = 1.0;

  VkRect2D scissor{/*offset*/ {0, 0}, /*extent*/ {1, 1}};

  VkPipelineViewportStateCreateInfo &viewport_state =
      graphics_pipeline_template_->viewport_state;
  viewport_state.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
  viewport_state.viewportCount = 1;
  viewport_state.pViewports = &viewport;
  viewport_state.scissorCount = 1;
  viewport_state.pScissors = &scissor;

  for (const VertexInputBinding &binding : vertex_inputs) {
    VkVertexInputBindingDescription &desc =
        graphics_pipeline_template_->input_bindings.emplace_back();
    desc.binding = binding.binding;
    desc.stride = binding.stride;
    desc.inputRate = binding.instance ? VK_VERTEX_INPUT_RATE_INSTANCE
                                      : VK_VERTEX_INPUT_RATE_VERTEX;
  }

  for (const VertexInputAttribute &attr : vertex_attrs) {
    VkVertexInputAttributeDescription &desc =
        graphics_pipeline_template_->input_attrs.emplace_back();
    desc.binding = attr.binding;
    desc.location = attr.location;
    auto [result, vk_format] = buffer_format_ti_to_vk(attr.format);
    RHI_ASSERT(result == RhiResult::success);
    desc.format = vk_format;
    assert(desc.format != VK_FORMAT_UNDEFINED);
    desc.offset = attr.offset;
  }

  VkPipelineVertexInputStateCreateInfo &vertex_input =
      graphics_pipeline_template_->input;
  vertex_input.sType =
      VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
  vertex_input.pNext = nullptr;
  vertex_input.flags = 0;
  vertex_input.vertexBindingDescriptionCount =
      graphics_pipeline_template_->input_bindings.size();
  vertex_input.pVertexBindingDescriptions =
      graphics_pipeline_template_->input_bindings.data();
  vertex_input.vertexAttributeDescriptionCount =
      graphics_pipeline_template_->input_attrs.size();
  vertex_input.pVertexAttributeDescriptions =
      graphics_pipeline_template_->input_attrs.data();

  VkPipelineInputAssemblyStateCreateInfo &input_assembly =
      graphics_pipeline_template_->input_assembly;
  input_assembly.sType =
      VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
  static const std::unordered_map<TopologyType, VkPrimitiveTopology>
      topo_types = {
          {TopologyType::Triangles, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST},
          {TopologyType::Lines, VK_PRIMITIVE_TOPOLOGY_LINE_LIST},
          {TopologyType::Points, VK_PRIMITIVE_TOPOLOGY_POINT_LIST},
      };
  input_assembly.topology = topo_types.at(raster_params.prim_topology);
  input_assembly.primitiveRestartEnable = VK_FALSE;

  static const std::unordered_map<PolygonMode, VkPolygonMode> polygon_modes = {
      {PolygonMode::Fill, VK_POLYGON_MODE_FILL},
      {PolygonMode::Line, VK_POLYGON_MODE_LINE},
      {PolygonMode::Point, VK_POLYGON_MODE_POINT},
  };

  VkPipelineRasterizationStateCreateInfo &rasterizer =
      graphics_pipeline_template_->rasterizer;
  rasterizer.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
  rasterizer.depthClampEnable = VK_FALSE;
  rasterizer.rasterizerDiscardEnable = VK_FALSE;
  rasterizer.polygonMode = polygon_modes.at(raster_params.polygon_mode);
  rasterizer.lineWidth = 1.0f;
  rasterizer.cullMode = 0;
  if (raster_params.front_face_cull) {
    rasterizer.cullMode |= VK_CULL_MODE_FRONT_BIT;
  }
  if (raster_params.back_face_cull) {
    rasterizer.cullMode |= VK_CULL_MODE_BACK_BIT;
  }
  rasterizer.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
  const auto &depth = raster_params.depth;
  TI_ERROR_IF(!std::isfinite(depth.bias_constant) ||
                  !std::isfinite(depth.bias_slope),
              "Vulkan depth bias must be finite.");
  rasterizer.depthBiasEnable =
      depth.bias_constant != 0.0f || depth.bias_slope != 0.0f;
  rasterizer.depthBiasConstantFactor = depth.bias_constant;
  rasterizer.depthBiasSlopeFactor = depth.bias_slope;
  // Nonzero clamp requires a separately enabled device feature. Not exposed.
  rasterizer.depthBiasClamp = 0.0f;

  VkPipelineMultisampleStateCreateInfo &multisampling =
      graphics_pipeline_template_->multisampling;
  multisampling.sType =
      VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
  multisampling.sampleShadingEnable = VK_FALSE;
  multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

  VkPipelineDepthStencilStateCreateInfo &depth_stencil =
      graphics_pipeline_template_->depth_stencil;
  depth_stencil.sType =
      VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
  depth_stencil.depthTestEnable = raster_params.depth_test;
  depth_stencil.depthWriteEnable = raster_params.depth_write;
  static constexpr VkCompareOp compare_ops[] = {
      VK_COMPARE_OP_NEVER, VK_COMPARE_OP_LESS, VK_COMPARE_OP_EQUAL,
      VK_COMPARE_OP_LESS_OR_EQUAL, VK_COMPARE_OP_GREATER,
      VK_COMPARE_OP_NOT_EQUAL, VK_COMPARE_OP_GREATER_OR_EQUAL,
      VK_COMPARE_OP_ALWAYS};
  const int compare_index = static_cast<int>(depth.compare_op);
  TI_ERROR_IF(compare_index < 0 || compare_index >= 8,
              "Unsupported Vulkan depth comparison.");
  depth_stencil.depthCompareOp = compare_ops[compare_index];
  depth_stencil.depthBoundsTestEnable = VK_FALSE;
  depth_stencil.stencilTestEnable = VK_FALSE;

  VkPipelineColorBlendStateCreateInfo &color_blending =
      graphics_pipeline_template_->color_blending;
  color_blending.sType =
      VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
  color_blending.logicOpEnable = VK_FALSE;
  color_blending.logicOp = VK_LOGIC_OP_COPY;
  color_blending.attachmentCount =
      graphics_pipeline_template_->blend_attachments.size();
  color_blending.pAttachments =
      graphics_pipeline_template_->blend_attachments.data();
  color_blending.blendConstants[0] = 0.0f;
  color_blending.blendConstants[1] = 0.0f;
  color_blending.blendConstants[2] = 0.0f;
  color_blending.blendConstants[3] = 0.0f;

  if (raster_params.blending.size()) {
    TI_ERROR_IF(raster_params.blending.size() != color_blending.attachmentCount,
                "Color target state count must match fragment output locations");

    for (int i = 0; i < raster_params.blending.size(); i++) {
      auto &state = graphics_pipeline_template_->blend_attachments[i];
      auto &ti_param = raster_params.blending[i];
      state.blendEnable = ti_param.enable;
      TI_ERROR_IF(ti_param.write_mask > 15, "Invalid graphics color write mask");
      state.colorWriteMask = ti_param.write_mask;
      if (ti_param.enable) {
        {
          auto [res, op] = blend_op_ti_to_vk(ti_param.color.op);
          RHI_ASSERT(res == RhiResult::success);
          state.colorBlendOp = op;
        }
        {
          auto [res, factor] = blend_factor_ti_to_vk(ti_param.color.src_factor);
          RHI_ASSERT(res == RhiResult::success);
          state.srcColorBlendFactor = factor;
        }
        {
          auto [res, factor] = blend_factor_ti_to_vk(ti_param.color.dst_factor);
          RHI_ASSERT(res == RhiResult::success);
          state.dstColorBlendFactor = factor;
        }
        {
          auto [res, op] = blend_op_ti_to_vk(ti_param.alpha.op);
          RHI_ASSERT(res == RhiResult::success);
          state.alphaBlendOp = op;
        }
        {
          auto [res, factor] = blend_factor_ti_to_vk(ti_param.alpha.src_factor);
          RHI_ASSERT(res == RhiResult::success);
          state.srcAlphaBlendFactor = factor;
        }
        {
          auto [res, factor] = blend_factor_ti_to_vk(ti_param.alpha.dst_factor);
          RHI_ASSERT(res == RhiResult::success);
          state.dstAlphaBlendFactor = factor;
        }
      }
    }
  }

  VkPipelineDynamicStateCreateInfo &dynamic_state =
      graphics_pipeline_template_->dynamic_state;
  dynamic_state.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
  dynamic_state.pNext = nullptr;
  dynamic_state.pDynamicStates =
      graphics_pipeline_template_->dynamic_state_enables.data();
  dynamic_state.dynamicStateCount =
      graphics_pipeline_template_->dynamic_state_enables.size();

  VkGraphicsPipelineCreateInfo &pipeline_info =
      graphics_pipeline_template_->pipeline_info;
  pipeline_info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
  pipeline_info.stageCount = shader_stages_.size();
  pipeline_info.pStages = shader_stages_.data();
  pipeline_info.pVertexInputState = mesh_pipeline ? nullptr : &vertex_input;
  pipeline_info.pInputAssemblyState =
      mesh_pipeline ? nullptr : &input_assembly;
  pipeline_info.pViewportState = &viewport_state;
  pipeline_info.pRasterizationState = &rasterizer;
  pipeline_info.pMultisampleState = &multisampling;
  pipeline_info.pDepthStencilState = &depth_stencil;
  if (!ti_device_.vk_caps().independent_blend && color_blending.attachmentCount > 1) {
    const auto &states = graphics_pipeline_template_->blend_attachments;
    for (std::size_t i = 1; i < states.size(); ++i) {
      TI_ERROR_IF(std::memcmp(&states[0], &states[i], sizeof(states[0])) != 0,
                  "Different color target states require independentBlend");
    }
  }
  pipeline_info.pColorBlendState = &color_blending;
  pipeline_info.pDynamicState = &dynamic_state;
  pipeline_info.renderPass = VK_NULL_HANDLE;  // Filled in later
  pipeline_info.subpass = 0;
  pipeline_info.basePipelineHandle = VK_NULL_HANDLE;
}

VulkanResourceSet::VulkanResourceSet(VulkanDevice *device) : device_(device) {
}

VulkanResourceSet::~VulkanResourceSet() {
}

void VulkanResourceSet::set_binding(uint32_t binding, Binding new_binding) {
  auto it = bindings_.find(binding);
  if (it != bindings_.end() && it->second == new_binding) {
    return;
  }
  bindings_[binding] = std::move(new_binding);
  dirty_ = true;
}

ShaderResourceSet &VulkanResourceSet::rw_buffer(uint32_t binding,
                                                DevicePtr ptr,
                                                size_t size) {
  vkapi::IVkBuffer buffer =
      (ptr != kDeviceNullPtr) ? device_->get_vkbuffer(ptr) : nullptr;
  set_binding(binding, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        Buffer{buffer, ptr.offset, size}});
  return *this;
}

ShaderResourceSet &VulkanResourceSet::rw_buffer(uint32_t binding,
                                                DeviceAllocation alloc) {
  return rw_buffer(binding, alloc.get_ptr(0), VK_WHOLE_SIZE);
}

ShaderResourceSet &VulkanResourceSet::buffer(uint32_t binding,
                                             DevicePtr ptr,
                                             size_t size) {
  vkapi::IVkBuffer buffer =
      (ptr != kDeviceNullPtr) ? device_->get_vkbuffer(ptr) : nullptr;
  set_binding(binding, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                        Buffer{buffer, ptr.offset, size}});
  return *this;
}

ShaderResourceSet &VulkanResourceSet::buffer(uint32_t binding,
                                             DeviceAllocation alloc) {
  return buffer(binding, alloc.get_ptr(0), VK_WHOLE_SIZE);
}

ShaderResourceSet &VulkanResourceSet::image(uint32_t binding,
                                            DeviceAllocation alloc,
                                            ImageSamplerConfig sampler_config) {
  vkapi::IVkSampler sampler = nullptr;
  vkapi::IVkImageView view = nullptr;

  if (alloc != kDeviceNullAllocation) {
    sampler = device_->get_sampler(sampler_config);
    view = device_->get_vk_imageview(alloc);
  }

  set_binding(binding, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        Texture{view, sampler}});

  return *this;
}

ShaderResourceSet &VulkanResourceSet::rw_image(uint32_t binding,
                                               DeviceAllocation alloc,
                                               int lod) {
  vkapi::IVkImageView view = (alloc != kDeviceNullAllocation)
                                 ? device_->get_vk_lod_imageview(alloc, lod)
                                 : nullptr;

  set_binding(binding, {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, Image{view}});

  return *this;
}

ShaderResourceSet &VulkanResourceSet::rw_buffer_array(
    uint32_t binding,
    const std::vector<DeviceAllocation> &allocs) {
  // C-2.5 (2026-05): single binding, descriptorCount=N storage buffers.
  // Each buffer is bound with VK_WHOLE_SIZE; SPIR-V side selects chunk[k]
  // via OpAccessChain on the array variable. Empty allocs is treated as
  // an empty descriptor write (caller's responsibility to ensure non-empty
  // when shader actually reads).
  BufferArray ba;
  ba.buffers.reserve(allocs.size());
  for (const auto &alloc : allocs) {
    vkapi::IVkBuffer buffer =
        (alloc != kDeviceNullAllocation)
            ? device_->get_vkbuffer(alloc.get_ptr(0))
            : nullptr;
    ba.buffers.push_back({buffer, 0, VK_WHOLE_SIZE});
  }
  set_binding(binding, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, std::move(ba)});
  return *this;
}

ShaderResourceSet &VulkanResourceSet::rw_buffer_array_ranges(
    uint32_t binding,
    const std::vector<DeviceBufferRange> &ranges) {
  RHI_THROW_UNLESS(
      !ranges.empty() &&
          ranges.size() <= (std::numeric_limits<uint32_t>::max)(),
      std::invalid_argument(
          "Storage descriptor arrays require a nonempty uint32 count"));
  BufferArray array;
  array.buffers.reserve(ranges.size());
  for (const auto &range : ranges) {
    const auto ptr = range.pointer;
    RHI_THROW_UNLESS(
        ptr != kDeviceNullPtr && ptr.device == device_ && range.bytes,
        std::invalid_argument(
            "Storage descriptor ranges require local nonempty buffers"));
    const auto size = device_->get_vkbuffer_size(ptr);
    RHI_THROW_UNLESS(
        ptr.offset <= size && range.bytes <= size - ptr.offset,
        std::invalid_argument(
            "Storage descriptor range exceeds the logical buffer"));
    array.buffers.push_back(
        {device_->get_vkbuffer(ptr), ptr.offset, range.bytes});
  }
  set_binding(binding, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, std::move(array)});
  return *this;
}

ShaderResourceSet &VulkanResourceSet::image_array(
    uint32_t binding,
    const std::vector<DeviceAllocation> &allocs,
    const std::vector<ImageSamplerConfig> &sampler_configs) {
  RHI_THROW_UNLESS(
      !allocs.empty() && allocs.size() == sampler_configs.size(),
      std::invalid_argument(
          "Sampled-image descriptor arrays require matching nonempty "
          "allocations and sampler configurations"));
  TextureArray array;
  array.textures.reserve(allocs.size());
  for (std::size_t i = 0; i < allocs.size(); ++i) {
    vkapi::IVkSampler sampler = nullptr;
    vkapi::IVkImageView view = nullptr;
    if (allocs[i] != kDeviceNullAllocation) {
      sampler = device_->get_sampler(sampler_configs[i]);
      view = device_->get_vk_imageview(allocs[i]);
    }
    array.textures.push_back({view, sampler});
  }
  set_binding(binding, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        std::move(array)});
  return *this;
}

VulkanResourceSet &VulkanResourceSet::acceleration_structure(
    uint32_t binding,
    vkapi::IVkAccelerationStructureKHR acceleration_structure) {
  set_binding(binding,
              {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
               AccelerationStructure{std::move(acceleration_structure)}});
  return *this;
}

RhiReturn<vkapi::IVkDescriptorSet> VulkanResourceSet::finalize() {
  return finalize_impl(/*replay_dedicated=*/false,
                       /*patch_existing=*/false);
}

RhiResult VulkanResourceSet::prepare_for_replay(bool patch_existing) {
  // Some compiler tasks have no resources (for example inline-recycled sparse
  // GC). Match bind_shader_resources: they need no descriptor set allocation.
  if (bindings_.empty()) {
    return RhiResult::success;
  }
  if (patch_existing &&
      !device_->vk_caps().descriptor_update_after_bind) {
    return RhiResult::not_supported;
  }
  return finalize_impl(/*replay_dedicated=*/true, patch_existing).result;
}

RhiReturn<vkapi::IVkDescriptorSet> VulkanResourceSet::finalize_impl(
    bool replay_dedicated,
    bool patch_existing) {
  if (!dirty_ && set_) {
    // If nothing changed directly return the set
    return {RhiResult::success, set_};
  }

  if (bindings_.size() <= 0) {
    // A set can't be empty
    return {RhiResult::invalid_usage, nullptr};
  }

  if (!replay_dedicated && device_->descriptor_set_cache_enabled()) {
    if (auto cached_set = device_->find_cached_desc_set(*this)) {
      set_ = cached_set;
      layout_ = set_->ref_layout;
      dirty_ = false;
      return {RhiResult::success, set_};
    }
  }

  vkapi::IVkDescriptorSetLayout new_layout =
      device_->get_desc_set_layout(*this);
  if (new_layout != layout_) {
    if (patch_existing) {
      return {RhiResult::invalid_usage, nullptr};
    }
    // Layout changed, reset `set`.
    set_ = nullptr;
    layout_ = new_layout;
  }
  if (patch_existing && !set_) {
    return {RhiResult::invalid_usage, nullptr};
  }

  if (set_) {
    std::lock_guard<std::mutex> descriptor_set_lock(set_->mutex);
    // Normal resource sets remain immutable while command buffers own them.
    // A replay-dedicated set may be patched only after its slot fence is ready.
    if (!patch_existing && set_->recording_use_count != 0) {
      set_ = nullptr;
    }
  }

  if (!set_) {
    // If set_ is null, create a new one
    auto [status, new_set] = device_->alloc_desc_set(layout_, *this);
    if (status != RhiResult::success) {
      return {status, nullptr};
    }
    set_ = new_set;
  }

  std::forward_list<VkDescriptorBufferInfo> buffer_infos;
  std::forward_list<VkDescriptorImageInfo> image_infos;
  std::forward_list<VkWriteDescriptorSetAccelerationStructureKHR>
      acceleration_structure_infos;
  // C-2.5 (2026-05): per-BufferArray storage. Each binding owns its own
  // contiguous std::vector; the std::list keeps inner vectors stable in
  // memory across emplaces so VkWriteDescriptorSet::pBufferInfo remains
  // valid until vkUpdateDescriptorSets.
  std::list<std::vector<VkDescriptorBufferInfo>> buffer_array_infos;
  std::list<std::vector<VkDescriptorImageInfo>> image_array_infos;
  std::vector<VkWriteDescriptorSet> desc_writes;

  {
    std::unique_lock<std::mutex> descriptor_set_lock(set_->mutex);
    // A cache hit in another resource set may bind this descriptor between the
    // earlier availability check and this update lock. Retry with a replacement
    // instead of rewriting the newly recorded set.
    if (!patch_existing && set_->recording_use_count != 0) {
      descriptor_set_lock.unlock();
      set_ = nullptr;
      return finalize_impl(replay_dedicated,
                           /*patch_existing=*/false);
    }
    set_->ref_binding_objs.clear();

    for (auto &pair : bindings_) {
      uint32_t binding = pair.first;
      VkDescriptorType type = pair.second.type;
      auto &resource = pair.second.res;

      VkWriteDescriptorSet &write = desc_writes.emplace_back();
      write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      write.pNext = nullptr;
      write.dstSet = set_->set;
      write.dstBinding = binding;
      write.dstArrayElement = 0;
      write.descriptorCount = 1;
      write.descriptorType = type;
      write.pImageInfo = nullptr;
      write.pBufferInfo = nullptr;
      write.pTexelBufferView = nullptr;

      if (Buffer *buf = std::get_if<Buffer>(&resource)) {
        VkDescriptorBufferInfo &buffer_info = buffer_infos.emplace_front();
        buffer_info.buffer =
            buf->buffer ? buf->buffer->buffer : VK_NULL_HANDLE;
        buffer_info.offset = buf->offset;
        buffer_info.range = buf->size;

        write.pBufferInfo = &buffer_info;
        if (buf->buffer) {
          set_->ref_binding_objs.push_back(buf->buffer);
        }
      } else if (Image *img = std::get_if<Image>(&resource)) {
        VkDescriptorImageInfo &image_info = image_infos.emplace_front();
        image_info.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        image_info.imageView = img->view ? img->view->view : VK_NULL_HANDLE;
        image_info.sampler = VK_NULL_HANDLE;

        write.pImageInfo = &image_info;
        if (img->view) {
          set_->ref_binding_objs.push_back(img->view);
        }
      } else if (Texture *tex = std::get_if<Texture>(&resource)) {
        VkDescriptorImageInfo &image_info = image_infos.emplace_front();
        image_info.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        image_info.imageView = tex->view ? tex->view->view : VK_NULL_HANDLE;
        image_info.sampler =
            tex->sampler ? tex->sampler->sampler : VK_NULL_HANDLE;

        write.pImageInfo = &image_info;
        if (tex->view) {
          set_->ref_binding_objs.push_back(tex->view);
        }
        if (tex->sampler) {
          set_->ref_binding_objs.push_back(tex->sampler);
        }
      } else if (TextureArray *array =
                     std::get_if<TextureArray>(&resource)) {
        auto &infos = image_array_infos.emplace_back();
        infos.resize(array->textures.size());
        for (std::size_t i = 0; i < array->textures.size(); ++i) {
          const auto &tex = array->textures[i];
          infos[i].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
          infos[i].imageView = tex.view ? tex.view->view : VK_NULL_HANDLE;
          infos[i].sampler = tex.sampler ? tex.sampler->sampler : VK_NULL_HANDLE;
          if (tex.view) {
            set_->ref_binding_objs.push_back(tex.view);
          }
          if (tex.sampler) {
            set_->ref_binding_objs.push_back(tex.sampler);
          }
        }
        write.descriptorCount = static_cast<std::uint32_t>(infos.size());
        write.pImageInfo = infos.data();
      } else if (BufferArray *ba = std::get_if<BufferArray>(&resource)) {
        // C-2.5: emit N contiguous VkDescriptorBufferInfo entries; each
        // buffer is bound with offset=0, range=VK_WHOLE_SIZE. Empty array
        // is rejected by Vulkan (descriptorCount must be > 0).
        auto &infos = buffer_array_infos.emplace_back();
        infos.resize(ba->buffers.size());
        for (size_t i = 0; i < ba->buffers.size(); ++i) {
          const auto &b = ba->buffers[i];
          infos[i].buffer = b.buffer ? b.buffer->buffer : VK_NULL_HANDLE;
          infos[i].offset = b.offset;
          infos[i].range = b.size;
          if (b.buffer) {
            set_->ref_binding_objs.push_back(b.buffer);
          }
        }
        write.descriptorCount = static_cast<uint32_t>(infos.size());
        write.pBufferInfo = infos.data();
      } else if (AccelerationStructure *as =
                     std::get_if<AccelerationStructure>(&resource)) {
        auto &as_info = acceleration_structure_infos.emplace_front();
        as_info.sType =
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
        as_info.pNext = nullptr;
        as_info.accelerationStructureCount = 1;
        as_info.pAccelerationStructures = as->acceleration_structure
                                              ? &as->acceleration_structure->accel
                                              : nullptr;
        write.pNext = &as_info;
        if (as->acceleration_structure) {
          set_->ref_binding_objs.push_back(as->acceleration_structure);
        }
      } else {
        RHI_LOG_ERROR("Ignoring unsupported Descriptor Type");
      }
    }

    device_->update_descriptor_sets_locked(desc_writes);
  }

  dirty_ = false;
  if (!replay_dedicated && device_->descriptor_set_cache_enabled()) {
    device_->cache_desc_set(*this, set_);
  }

  return {RhiResult::success, set_};
}

RasterResources &VulkanRasterResources::vertex_buffer(DevicePtr ptr,
                                                      uint32_t binding) {
  vkapi::IVkBuffer buffer =
      (ptr != kDeviceNullPtr) ? device_->get_vkbuffer(ptr) : nullptr;
  if (buffer == nullptr) {
    vertex_buffers.erase(binding);
  } else {
    vertex_buffers[binding] = {buffer, ptr.offset};
  }
  return *this;
}

RasterResources &VulkanRasterResources::index_buffer(DevicePtr ptr,
                                                     size_t index_width) {
  vkapi::IVkBuffer buffer =
      (ptr != kDeviceNullPtr) ? device_->get_vkbuffer(ptr) : nullptr;
  if (buffer == nullptr) {
    index_binding = BufferBinding();
    index_type = VK_INDEX_TYPE_MAX_ENUM;
  } else {
    index_binding = {buffer, ptr.offset};
    if (index_width == 32) {
      index_type = VK_INDEX_TYPE_UINT32;
    } else if (index_width == 16) {
      index_type = VK_INDEX_TYPE_UINT16;
    }
  }
  return *this;
}

VulkanCommandList::VulkanCommandList(VulkanDevice *ti_device,
                                     VulkanStream *stream,
                                     vkapi::IVkCommandBuffer buffer)
    : ti_device_(ti_device),
      stream_(stream),
      device_(ti_device->vk_device()),
      buffer_(buffer) {
  VkCommandBufferBeginInfo info{};
  info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  info.pNext = nullptr;
  info.pInheritanceInfo = nullptr;
  info.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;

  VkCommandBufferInheritanceInfo inheritance{
      VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO};
  if (buffer->level == VK_COMMAND_BUFFER_LEVEL_SECONDARY) {
    info.pInheritanceInfo = &inheritance;
  }

  const auto result =
      buffer->device.functions().vkBeginCommandBuffer(buffer->buffer, &info);
  if (result != VK_SUCCESS) {
    buffer->reusable = false;
    throw vkapi::result_error(result, "vkBeginCommandBuffer",
                              buffer->level == VK_COMMAND_BUFFER_LEVEL_PRIMARY
                                  ? "primary command buffer"
                                  : "secondary command buffer");
  }
}

VulkanCommandList::~VulkanCommandList() {
  if (!finalized_ && buffer_->reusable) {
    // Cold preparation may discard a list without ever submitting it. Return
    // an initial, not still-recording, buffer to the pool; vkBeginCommandBuffer
    // cannot implicitly reset a buffer left in the recording state.
    const auto result =
        buffer_->device.functions().vkResetCommandBuffer(buffer_->buffer, 0);
    if (result != VK_SUCCESS) {
      buffer_->reusable = false;
      try {
        report_creation_failure(
            *ti_device_,
            vkapi::result_error(result, "vkResetCommandBuffer",
                                "discarding an unsubmitted command list"));
      } catch (...) {
        // Destruction must still release profiler reservations and the buffer.
      }
    }
  }
  if (profiler_sampler_reservations_ != 0) {
    ti_device_->profiler_discard_reserved_samplers(
        profiler_sampler_reservations_);
  }
}

void VulkanCommandList::bind_pipeline(Pipeline *p) {
  auto pipeline = static_cast<VulkanPipeline *>(p);

  if (current_pipeline_ == pipeline)
    return;

  if (pipeline->is_graphics()) {
    vkapi::IVkPipeline vk_pipeline =
        ti_device_->vk_caps().dynamic_rendering
            ? pipeline->graphics_pipeline_dynamic(current_renderpass_desc_)
            : pipeline->graphics_pipeline(current_renderpass_desc_,
                                          current_renderpass_);
    buffer_->device.functions().vkCmdBindPipeline(
        buffer_->buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
        vk_pipeline->pipeline);

    apply_raster_viewport_and_scissor();
    buffer_->device.functions().vkCmdSetLineWidth(buffer_->buffer, 1.0f);
    buffer_->refs.push_back(vk_pipeline);
  } else {
    auto vk_pipeline = pipeline->pipeline();
    buffer_->device.functions().vkCmdBindPipeline(
        buffer_->buffer, pipeline->bind_point(), vk_pipeline->pipeline);
    buffer_->refs.push_back(vk_pipeline);
  }

  current_pipeline_ = pipeline;
}

RhiResult VulkanCommandList::bind_shader_resources(ShaderResourceSet *res,
                                                   int set_index) noexcept try {
  VulkanResourceSet *set = static_cast<VulkanResourceSet *>(res);
  if (set->get_bindings().size() <= 0) {
    return RhiResult::success;
  }

  auto [status, vk_set] = set->finalize();
  if (status != RhiResult::success) {
    return status;
  }

  vkapi::IVkDescriptorSetLayout set_layout = set->get_layout();

  if (current_pipeline_->pipeline_layout()->ref_desc_layouts.empty() ||
      current_pipeline_->pipeline_layout()->ref_desc_layouts[set_index] !=
          set_layout) {
    // WARN: we have a layout mismatch
    RHI_LOG_ERROR("Layout mismatch");

    auto &templates = current_pipeline_->get_resource_set_templates();
    VulkanResourceSet &set_template = templates.at(set_index);

    for (const auto &template_binding : set_template.get_bindings()) {
      std::array<char, 256> msg_buf;
      RHI_DEBUG_SNPRINTF(msg_buf.data(), msg_buf.size(),
                         "Template binding %d: (VkDescriptorType) %d",
                         template_binding.first, template_binding.second.type);
      RHI_LOG_ERROR(msg_buf.data());
    }

    for (const auto &binding : set->get_bindings()) {
      std::array<char, 256> msg_buf;
      RHI_DEBUG_SNPRINTF(msg_buf.data(), msg_buf.size(),
                         "Binding %d: (VkDescriptorType) %d", binding.first,
                         binding.second.type);
      RHI_LOG_ERROR(msg_buf.data());
    }

    return RhiResult::invalid_usage;
  }

  VkPipelineLayout pipeline_layout =
      current_pipeline_->pipeline_layout()->layout;
  const VkPipelineBindPoint bind_point = current_pipeline_->bind_point();

  {
    std::lock_guard<std::mutex> descriptor_set_lock(vk_set->mutex);
    ++vk_set->recording_use_count;
    buffer_->device.functions().vkCmdBindDescriptorSets(
        buffer_->buffer, bind_point, pipeline_layout,
        /*firstSet=*/set_index,
        /*descriptorSetCount=*/1, &vk_set->set,
        /*dynamicOffsetCount=*/0,
        /*pDynamicOffsets=*/nullptr);
  }
  buffer_->descriptor_sets_in_use.push_back(vk_set);
  buffer_->refs.push_back(vk_set);

  return RhiResult::success;
} catch (const BackendRuntimeError &error) {
  return report_creation_failure(*ti_device_, error);
} catch (const std::bad_alloc &) {
  return RhiResult::out_of_memory;
}

RhiResult VulkanCommandList::bind_raster_resources(
    RasterResources *_res) noexcept {
  VulkanRasterResources *res = static_cast<VulkanRasterResources *>(_res);

  if (!current_pipeline_->is_graphics()) {
    return RhiResult::invalid_usage;
  }

  if (res->index_binding.buffer != nullptr) {
    // We have a valid index buffer
    if (res->index_type >= VK_INDEX_TYPE_MAX_ENUM) {
      return RhiResult::not_supported;
    }

    vkapi::IVkBuffer index_buffer = res->index_binding.buffer;
    buffer_->device.functions().vkCmdBindIndexBuffer(
        buffer_->buffer, index_buffer->buffer, res->index_binding.offset,
        res->index_type);
    buffer_->refs.push_back(index_buffer);
  }

  for (auto &[binding, buffer] : res->vertex_buffers) {
    VkDeviceSize offset_vk = buffer.offset;
    buffer_->device.functions().vkCmdBindVertexBuffers(
        buffer_->buffer, binding, 1, &buffer.buffer->buffer, &offset_vk);
    buffer_->refs.push_back(buffer.buffer);
  }

  return RhiResult::success;
}

namespace {

VkPipelineStageFlags buffer_barrier_stage_to_vk(
    BufferBarrierStage stages) noexcept {
  VkPipelineStageFlags result = 0;
  if (int(stages & BufferBarrierStage::Transfer)) {
    result |= VK_PIPELINE_STAGE_TRANSFER_BIT;
  }
  if (int(stages & BufferBarrierStage::Compute)) {
    result |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
  }
  if (int(stages & BufferBarrierStage::IndirectCommand)) {
    result |= VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT;
  }
  if (int(stages & BufferBarrierStage::ConditionalCommand)) {
    result |= VK_PIPELINE_STAGE_CONDITIONAL_RENDERING_BIT_EXT;
  }
  if (int(stages & BufferBarrierStage::Host)) {
    result |= VK_PIPELINE_STAGE_HOST_BIT;
  }
  return result;
}

VkAccessFlags buffer_barrier_access_to_vk(
    BufferBarrierAccess accesses) noexcept {
  VkAccessFlags result = 0;
  if (int(accesses & BufferBarrierAccess::TransferRead)) {
    result |= VK_ACCESS_TRANSFER_READ_BIT;
  }
  if (int(accesses & BufferBarrierAccess::TransferWrite)) {
    result |= VK_ACCESS_TRANSFER_WRITE_BIT;
  }
  if (int(accesses & BufferBarrierAccess::ShaderRead)) {
    result |= VK_ACCESS_SHADER_READ_BIT;
  }
  if (int(accesses & BufferBarrierAccess::ShaderWrite)) {
    result |= VK_ACCESS_SHADER_WRITE_BIT;
  }
  if (int(accesses & BufferBarrierAccess::IndirectCommandRead)) {
    result |= VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
  }
  if (int(accesses & BufferBarrierAccess::ConditionalCommandRead)) {
    result |= VK_ACCESS_CONDITIONAL_RENDERING_READ_BIT_EXT;
  }
  if (int(accesses & BufferBarrierAccess::HostRead)) {
    result |= VK_ACCESS_HOST_READ_BIT;
  }
  if (int(accesses & BufferBarrierAccess::HostWrite)) {
    result |= VK_ACCESS_HOST_WRITE_BIT;
  }
  if (int(accesses & BufferBarrierAccess::UniformRead)) {
    result |= VK_ACCESS_UNIFORM_READ_BIT;
  }
  return result;
}

}  // namespace

void VulkanCommandList::buffer_barrier(DevicePtr ptr, size_t size) noexcept {
  const BufferTransition transition{
      BufferBarrierStage::Transfer | BufferBarrierStage::Compute,
      BufferBarrierAccess::TransferRead |
          BufferBarrierAccess::TransferWrite |
          BufferBarrierAccess::ShaderRead |
          BufferBarrierAccess::ShaderWrite,
      BufferBarrierStage::Transfer | BufferBarrierStage::Compute,
      BufferBarrierAccess::TransferRead |
          BufferBarrierAccess::TransferWrite |
          BufferBarrierAccess::ShaderRead |
          BufferBarrierAccess::ShaderWrite,
  };
  buffer_transition(ptr, size, transition);
}

void VulkanCommandList::buffer_transition(
    DevicePtr ptr,
    size_t size,
    const BufferTransition &transition) noexcept {
  if (ptr.device != ti_device_ || ptr.alloc_id == 0) {
    RHI_LOG_ERROR("Buffer transition requires a live allocation on this device");
    return;
  }
  auto buffer = ti_device_->get_vkbuffer(ptr);
  size_t buffer_size = ti_device_->get_vkbuffer_size(ptr);

  // Clamp to buffer size
  if (ptr.offset > buffer_size) {
    return;
  }

  if (saturate_uadd<size_t>(ptr.offset, size) > buffer_size) {
    size = VK_WHOLE_SIZE;
  }

  VkBufferMemoryBarrier barrier{};
  barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
  barrier.pNext = nullptr;
  barrier.buffer = buffer->buffer;
  barrier.offset = ptr.offset;
  barrier.size = size;
  barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barrier.srcAccessMask =
      buffer_barrier_access_to_vk(transition.source_access);
  barrier.dstAccessMask =
      buffer_barrier_access_to_vk(transition.destination_access);

  const VkPipelineStageFlags source_stage =
      buffer_barrier_stage_to_vk(transition.source_stage);
  const VkPipelineStageFlags destination_stage =
      buffer_barrier_stage_to_vk(transition.destination_stage);
  if (source_stage == 0 || destination_stage == 0) {
    RHI_LOG_ERROR("Buffer transition stages must not be empty");
    return;
  }

  buffer_->device.functions().vkCmdPipelineBarrier(
      buffer_->buffer, source_stage, destination_stage,
      /*dependencyFlags=*/0, /*memoryBarrierCount=*/0, nullptr,
      /*bufferMemoryBarrierCount=*/1,
      /*pBufferMemoryBarriers=*/&barrier,
      /*imageMemoryBarrierCount=*/0,
      /*pImageMemoryBarriers=*/nullptr);
  buffer_->refs.push_back(buffer);
}

void VulkanCommandList::buffer_barrier(DeviceAllocation alloc) noexcept {
  buffer_barrier(DevicePtr{alloc, 0}, std::numeric_limits<size_t>::max());
}

void VulkanCommandList::memory_barrier() noexcept {
  VkMemoryBarrier barrier{};
  barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  barrier.pNext = nullptr;
  barrier.srcAccessMask =
      (VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
  barrier.dstAccessMask =
      (VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

  buffer_->device.functions().vkCmdPipelineBarrier(
      buffer_->buffer,
      /*srcStageMask=*/
      VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      /*dstStageMask=*/VK_PIPELINE_STAGE_TRANSFER_BIT |
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      /*srcStageMask=*/0, /*memoryBarrierCount=*/1, &barrier,
      /*bufferMemoryBarrierCount=*/0,
      /*pBufferMemoryBarriers=*/nullptr,
      /*imageMemoryBarrierCount=*/0,
      /*pImageMemoryBarriers=*/nullptr);
}

void VulkanCommandList::runtime_timing_barrier() noexcept {
  buffer_->device.functions().vkCmdPipelineBarrier(
      buffer_->buffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
      VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 0, nullptr);
}

void VulkanCommandList::graphics_memory_barrier(bool before_renderpass) noexcept {
  VkMemoryBarrier barrier{};
  barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
  barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
  // A pass may consume compute output or publish shader storage writes. The
  // compute-only memory_barrier() does not cover those graphics stages. Keep
  // this dependency at pass boundaries, without scanning every bound buffer.
  buffer_->device.functions().vkCmdPipelineBarrier(
      buffer_->buffer,
      before_renderpass ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT
                        : VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT,
      before_renderpass ? VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT
                        : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
      0, 1, &barrier, 0, nullptr, 0, nullptr);
}

void VulkanCommandList::buffer_copy(DevicePtr dst,
                                    DevicePtr src,
                                    size_t size) noexcept {
  size_t src_size = ti_device_->get_vkbuffer_size(src);
  size_t dst_size = ti_device_->get_vkbuffer_size(dst);

  // Clamp to minimum available size
  if (saturate_uadd<size_t>(src.offset, size) > src_size) {
    size = saturate_usub<size_t>(src_size, src.offset);
  }
  if (saturate_uadd<size_t>(dst.offset, size) > dst_size) {
    size = saturate_usub<size_t>(dst_size, dst.offset);
  }

  if (size == 0) {
    return;
  }

  VkBufferCopy copy_region{};
  copy_region.srcOffset = src.offset;
  copy_region.dstOffset = dst.offset;
  copy_region.size = size;

  auto src_buffer = ti_device_->get_vkbuffer(src);
  auto dst_buffer = ti_device_->get_vkbuffer(dst);
  buffer_->device.functions().vkCmdCopyBuffer(
      buffer_->buffer, src_buffer->buffer, dst_buffer->buffer,
      /*regionCount=*/1, &copy_region);
  buffer_->refs.push_back(src_buffer);
  buffer_->refs.push_back(dst_buffer);
}

void VulkanCommandList::buffer_fill(DevicePtr ptr,
                                    size_t size,
                                    uint32_t data) noexcept {
  // Align to 4 bytes
  ptr.offset = ptr.offset & size_t(-4);

  auto buffer = ti_device_->get_vkbuffer(ptr);
  size_t buffer_size = ti_device_->get_vkbuffer_size(ptr);

  // Check for overflow
  if (ptr.offset > buffer_size) {
    return;
  }

  if (saturate_uadd<size_t>(ptr.offset, size) > buffer_size) {
    size = VK_WHOLE_SIZE;
  }

  buffer_->device.functions().vkCmdFillBuffer(buffer_->buffer, buffer->buffer,
                                              ptr.offset, size, data);
  buffer_->refs.push_back(buffer);
}

void VulkanCommandList::buffer_fill_u64(DeviceAllocation dst,
                                        size_t count,
                                        uint64_t bits) noexcept {
  count = std::min(count, ti_device_->get_vkbuffer_size(dst) / sizeof(bits));
  if (!count) {
    return;
  }
  const auto bytes = count * sizeof(bits);
  const auto word = static_cast<uint32_t>(bits);
  if (word == bits >> 32) {
    buffer_fill(dst.get_ptr(0), bytes, word);
    return;
  }
  // vkCmdFillBuffer repeats one 32-bit word. Inline a bounded seed, then
  // copy the completed prefix into disjoint ranges of the same buffer.
  std::array<uint64_t, 128> seed;
  const size_t seed_count = std::min(count, seed.size());
  std::fill_n(seed.begin(), seed_count, bits);
  size_t filled = seed_count * sizeof(bits);
  const auto dst_buffer = ti_device_->get_vkbuffer(dst);
  auto &vk = buffer_->device.functions();
  vk.vkCmdUpdateBuffer(buffer_->buffer, dst_buffer->buffer, 0, filled,
                       seed.data());
  buffer_->refs.push_back(dst_buffer);
  while (filled < bytes) {
    buffer_transition(dst.get_ptr(0), filled,
                      {BufferBarrierStage::Transfer,
                       BufferBarrierAccess::TransferWrite,
                       BufferBarrierStage::Transfer,
                       BufferBarrierAccess::TransferRead});
    std::array<VkBufferCopy, 32> regions;
    uint32_t n = 0;
    size_t end = filled;
    while (end < bytes && n < regions.size()) {
      const size_t size = std::min(filled, bytes - end);
      regions[n++] = {0, end, size};
      end += size;
    }
    vk.vkCmdCopyBuffer(buffer_->buffer, dst_buffer->buffer, dst_buffer->buffer,
                       n, regions.data());
    filled = end;
  }
}

void VulkanCommandList::push_constants(const void *data,
                                       uint32_t size) noexcept {
  if (!current_pipeline_ || !data || size == 0) {
    return;
  }
  TI_ASSERT(size <= 128);
  VkPipelineLayout pipeline_layout =
      current_pipeline_->pipeline_layout()->layout;
  buffer_->device.functions().vkCmdPushConstants(
      buffer_->buffer, pipeline_layout, VK_SHADER_STAGE_ALL, 0, size, data);
}

RhiResult VulkanCommandList::dispatch(uint32_t x,
                                      uint32_t y,
                                      uint32_t z) noexcept {
  auto &dev_props = ti_device_->get_vk_physical_device_props();
  if (x > dev_props.limits.maxComputeWorkGroupCount[0] ||
      y > dev_props.limits.maxComputeWorkGroupCount[1] ||
      z > dev_props.limits.maxComputeWorkGroupCount[2]) {
    return RhiResult::not_supported;
  }
  buffer_->device.functions().vkCmdDispatch(buffer_->buffer, x, y, z);
  return RhiResult::success;
}

RhiResult VulkanCommandList::dispatch_indirect(DevicePtr indirect) noexcept {
  constexpr size_t kDispatchIndirectCommandSize = 3 * sizeof(uint32_t);
  if (indirect.device != ti_device_ || indirect.alloc_id == 0) {
    return RhiResult::invalid_usage;
  }
  if (!int(ti_device_->allocation_usage(indirect) & AllocUsage::Indirect)) {
    return RhiResult::invalid_usage;
  }
  if ((indirect.offset & (sizeof(uint32_t) - 1)) != 0) {
    return RhiResult::invalid_usage;
  }
  const size_t buffer_size = ti_device_->get_vkbuffer_size(indirect);
  if (indirect.offset > buffer_size ||
      kDispatchIndirectCommandSize > buffer_size - indirect.offset) {
    return RhiResult::invalid_usage;
  }

  auto indirect_buffer = ti_device_->get_vkbuffer(indirect);
  buffer_->device.functions().vkCmdDispatchIndirect(
      buffer_->buffer, indirect_buffer->buffer, indirect.offset);
  buffer_->refs.push_back(indirect_buffer);
  return RhiResult::success;
}

RhiResult VulkanCommandList::begin_conditional(DevicePtr predicate,
                                               bool inverted) noexcept {
  constexpr size_t kConditionalPredicateSize = sizeof(uint32_t);
  if (!ti_device_->vk_caps().conditional_rendering) {
    return RhiResult::not_supported;
  }
  if (conditional_active_ || predicate.device != ti_device_ ||
      predicate.alloc_id == 0) {
    return RhiResult::invalid_usage;
  }
  if (!int(ti_device_->allocation_usage(predicate) &
           AllocUsage::Conditional)) {
    return RhiResult::invalid_usage;
  }
  if ((predicate.offset & (alignof(uint32_t) - 1)) != 0) {
    return RhiResult::invalid_usage;
  }
  const size_t buffer_size = ti_device_->get_vkbuffer_size(predicate);
  if (predicate.offset > buffer_size ||
      kConditionalPredicateSize > buffer_size - predicate.offset) {
    return RhiResult::invalid_usage;
  }

  auto predicate_buffer = ti_device_->get_vkbuffer(predicate);
  VkConditionalRenderingBeginInfoEXT info{};
  info.sType = VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT;
  info.buffer = predicate_buffer->buffer;
  info.offset = predicate.offset;
  info.flags =
      inverted ? VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT : 0;
  buffer_->device.functions().vkCmdBeginConditionalRenderingEXT(buffer_->buffer,
                                                                &info);
  buffer_->refs.push_back(predicate_buffer);
  conditional_active_ = true;
  return RhiResult::success;
}

RhiResult VulkanCommandList::end_conditional() noexcept {
  if (!ti_device_->vk_caps().conditional_rendering) {
    return RhiResult::not_supported;
  }
  if (!conditional_active_) {
    return RhiResult::invalid_usage;
  }
  buffer_->device.functions().vkCmdEndConditionalRenderingEXT(buffer_->buffer);
  conditional_active_ = false;
  return RhiResult::success;
}

vkapi::IVkCommandBuffer VulkanCommandList::vk_command_buffer() {
  return buffer_;
}

VkCommandBuffer VulkanCommandList::begin_external_compute(
    vkapi::IDeviceObj owner) {
  buffer_->refs.push_back(std::move(owner));
  current_pipeline_ = nullptr;
  return buffer_->buffer;
}

void VulkanCommandList::execute_secondary(vkapi::IVkCommandBuffer buffer) {
  buffer_->refs.push_back(buffer);
  current_pipeline_ = nullptr;
  buffer_->device.functions().vkCmdExecuteCommands(buffer_->buffer, 1,
                                                   &buffer->buffer);
}

std::function<void(CommandList *)> VulkanCommandList::finalize_secondary(
    std::shared_ptr<void> resource_owner) {
  struct Resources : vkapi::DeviceObj {
    std::shared_ptr<void> owner;
  };
  auto buffer = finalize();
  TI_ERROR_IF(buffer->level != VK_COMMAND_BUFFER_LEVEL_SECONDARY,
              "Only secondary commands may be finalized for embedding");
  auto resources = std::make_shared<Resources>();
  resources->owner = std::move(resource_owner);
  buffer->refs.push_back(std::move(resources));
  return [buffer = std::move(buffer)](CommandList *parent) {
    static_cast<VulkanCommandList *>(parent)->execute_secondary(buffer);
  };
}

void VulkanCommandList::set_next_renderpass_color_final_layout(
    ImageLayout layout) {
  TI_ERROR_IF(layout != ImageLayout::color_attachment &&
                  layout != ImageLayout::present_src,
              "Vulkan render-pass color final layout must be color_attachment "
              "or present_src.");
  current_renderpass_desc_.color_final_layout =
      image_layout_ti_to_vk(layout);
}

void VulkanCommandList::begin_renderpass(int x0,
                                         int y0,
                                         int x1,
                                         int y1,
                                         uint32_t num_color_attachments,
                                         DeviceAllocation *color_attachments,
                                         bool *color_clear,
                                         std::vector<float> *clear_colors,
                                         DeviceAllocation *depth_attachment,
                                         bool depth_clear) {
  begin_renderpass_impl(x0, y0, x1, y1, num_color_attachments,
                       color_attachments, color_clear, nullptr, clear_colors,
                       depth_attachment, depth_clear);
}

void VulkanCommandList::begin_renderpass_typed(
    int x0, int y0, int x1, int y1, uint32_t num_color_attachments,
    const DeviceAllocation *color_attachments, const bool *color_clear,
    const VkClearColorValue *clear_colors,
    DeviceAllocation *depth_attachment, bool depth_clear,
    const vkapi::IVkImageView *color_views) {
  begin_renderpass_impl(x0, y0, x1, y1, num_color_attachments,
                       color_attachments, color_clear, clear_colors, nullptr,
                       depth_attachment, depth_clear, color_views);
}

void VulkanCommandList::begin_renderpass_impl(
    int x0, int y0, int x1, int y1, uint32_t num_color_attachments,
    const DeviceAllocation *color_attachments, const bool *color_clear,
    const VkClearColorValue *clear_colors, const std::vector<float> *float_colors,
    DeviceAllocation *depth_attachment, bool depth_clear,
    const vkapi::IVkImageView *color_views) {
  const auto clear_value = [&](uint32_t i) {
    if (clear_colors) {
      return clear_colors[i];
    }
    VkClearColorValue value{};
    std::copy_n(float_colors[i].data(), 4, value.float32);
    return value;
  };
  VulkanRenderPassDesc &rp_desc = current_renderpass_desc_;
  current_renderpass_desc_.color_attachments.clear();
  rp_desc.clear_depth = depth_clear;
  const float clear_depth_value = next_depth_clear_value_;
  next_depth_clear_value_ = 0.0f;

  VkRect2D render_area{/*offset*/ {x0, y0},
                       /*extent*/ {uint32_t(x1 - x0), uint32_t(y1 - y0)}};

  viewport_width_ = render_area.extent.width;
  viewport_height_ = render_area.extent.height;
  viewport_x_ = render_area.offset.x;
  viewport_y_ = render_area.offset.y;

  // Dynamic rendering codepath
  if (ti_device_->vk_caps().dynamic_rendering) {
    current_dynamic_targets_.clear();

    std::vector<VkRenderingAttachmentInfoKHR> color_attachment_infos(
        num_color_attachments);
    for (uint32_t i = 0; i < num_color_attachments; i++) {
      auto [image, view, format] =
          ti_device_->get_vk_image(color_attachments[i]);
      if (color_views) view = color_views[i];
      buffer_->refs.push_back(view);
      bool clear = color_clear[i];
      rp_desc.color_attachments.emplace_back(format, clear);

      VkRenderingAttachmentInfoKHR &attachment_info = color_attachment_infos[i];
      attachment_info.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_KHR;
      attachment_info.pNext = nullptr;
      attachment_info.imageView = view->view;
      attachment_info.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      attachment_info.resolveMode = VK_RESOLVE_MODE_NONE;
      attachment_info.resolveImageView = VK_NULL_HANDLE;
      attachment_info.resolveImageLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      attachment_info.loadOp =
          clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
      attachment_info.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
      if (clear) {
        attachment_info.clearValue.color = clear_value(i);
      }

      current_dynamic_targets_.push_back(image);
    }

    VkRenderingInfoKHR render_info{};
    render_info.sType = VK_STRUCTURE_TYPE_RENDERING_INFO_KHR;
    render_info.pNext = nullptr;
    render_info.flags = 0;
    render_info.renderArea = render_area;
    render_info.layerCount = 1;
    render_info.viewMask = 0;
    render_info.colorAttachmentCount = num_color_attachments;
    render_info.pColorAttachments = color_attachment_infos.data();
    render_info.pDepthAttachment = nullptr;
    render_info.pStencilAttachment = nullptr;

    VkRenderingAttachmentInfo depth_attachment_info{};
    if (depth_attachment) {
      auto [image, view, format] = ti_device_->get_vk_image(*depth_attachment);
      rp_desc.depth_attachment = format;

      depth_attachment_info.sType =
          VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_KHR;
      depth_attachment_info.pNext = nullptr;
      depth_attachment_info.imageView = view->view;
      depth_attachment_info.imageLayout =
          image_layout_ti_to_vk(ImageLayout::depth_attachment);
      depth_attachment_info.resolveMode = VK_RESOLVE_MODE_NONE;
      depth_attachment_info.resolveImageView = VK_NULL_HANDLE;
      depth_attachment_info.resolveImageLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      depth_attachment_info.loadOp = depth_clear ? VK_ATTACHMENT_LOAD_OP_CLEAR
                                                 : VK_ATTACHMENT_LOAD_OP_LOAD;
      depth_attachment_info.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
      depth_attachment_info.clearValue.depthStencil = {clear_depth_value, 0};

      render_info.pDepthAttachment = &depth_attachment_info;

      current_dynamic_targets_.push_back(image);
    } else {
      rp_desc.depth_attachment = VK_FORMAT_UNDEFINED;
    }

    buffer_->device.functions().vkCmdBeginRenderingKHR(buffer_->buffer,
                                                       &render_info);

    return;
  }

  // VkRenderpass & VkFramebuffer codepath
  bool has_depth = false;

  if (depth_attachment) {
    auto [image, view, format] = ti_device_->get_vk_image(*depth_attachment);
    rp_desc.depth_attachment = format;
    has_depth = true;
  } else {
    rp_desc.depth_attachment = VK_FORMAT_UNDEFINED;
  }

  std::vector<VkClearValue> clear_values(num_color_attachments +
                                         (has_depth ? 1 : 0));

  VulkanFramebufferDesc fb_desc;

  for (uint32_t i = 0; i < num_color_attachments; i++) {
    auto [image, view, format] = ti_device_->get_vk_image(color_attachments[i]);
    if (color_views) view = color_views[i];
    rp_desc.color_attachments.emplace_back(format, color_clear[i]);
    fb_desc.attachments.push_back(view);
    clear_values[i].color = clear_value(i);
  }

  if (has_depth) {
    auto [depth_image, depth_view, depth_format] =
        ti_device_->get_vk_image(*depth_attachment);
    clear_values[num_color_attachments].depthStencil =
        VkClearDepthStencilValue{clear_depth_value, 0};
    fb_desc.attachments.push_back(depth_view);
  }

  current_renderpass_ = ti_device_->get_renderpass(rp_desc);

  fb_desc.width = x1 - x0;
  fb_desc.height = y1 - y0;
  fb_desc.renderpass = current_renderpass_;

  current_framebuffer_ = ti_device_->get_framebuffer(fb_desc);

  VkRenderPassBeginInfo begin_info{};
  begin_info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
  begin_info.pNext = nullptr;
  begin_info.renderPass = current_renderpass_->renderpass;
  begin_info.framebuffer = current_framebuffer_->framebuffer;
  begin_info.renderArea = render_area;
  begin_info.clearValueCount = clear_values.size();
  begin_info.pClearValues = clear_values.data();

  buffer_->device.functions().vkCmdBeginRenderPass(buffer_->buffer, &begin_info,
                                                   VK_SUBPASS_CONTENTS_INLINE);
  buffer_->refs.push_back(current_renderpass_);
  buffer_->refs.push_back(current_framebuffer_);
}

void VulkanCommandList::end_renderpass() {
  if (ti_device_->vk_caps().dynamic_rendering) {
    buffer_->device.functions().vkCmdEndRenderingKHR(buffer_->buffer);

    if (0) {
      std::vector<VkImageMemoryBarrier> memory_barriers(
          current_dynamic_targets_.size());
      for (int i = 0; i < current_dynamic_targets_.size(); i++) {
        VkImageMemoryBarrier &barrier = memory_barriers[i];
        barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barrier.pNext = nullptr;
        barrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        // FIXME: Change this spec to stay in color attachment
        barrier.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = current_dynamic_targets_[i]->image;
        barrier.subresourceRange.aspectMask =
            VK_IMAGE_ASPECT_COLOR_BIT | VK_IMAGE_ASPECT_DEPTH_BIT;
        barrier.subresourceRange.baseMipLevel = 0;
        barrier.subresourceRange.levelCount = VK_REMAINING_MIP_LEVELS;
        barrier.subresourceRange.baseArrayLayer = 0;
        barrier.subresourceRange.layerCount = VK_REMAINING_ARRAY_LAYERS;
      }

      buffer_->device.functions().vkCmdPipelineBarrier(
          buffer_->buffer, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
          VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
          /*dependencyFlags=*/0, /*memoryBarrierCount=*/0,
          /*pMemoryBarriers=*/nullptr,
          /*bufferMemoryBarrierCount=*/0,
          /*pBufferMemoryBarriers=*/nullptr,
          /*imageMemoryBarrierCount=*/memory_barriers.size(),
          /*pImageMemoryBarriers=*/memory_barriers.data());
    }
    current_dynamic_targets_.clear();

    return;
  }

  buffer_->device.functions().vkCmdEndRenderPass(buffer_->buffer);

  current_renderpass_ = VK_NULL_HANDLE;
  current_framebuffer_ = VK_NULL_HANDLE;
}

void VulkanCommandList::draw(uint32_t num_verticies, uint32_t start_vertex) {
  buffer_->device.functions().vkCmdDraw(buffer_->buffer, num_verticies,
                                        /*instanceCount=*/1, start_vertex,
                                        /*firstInstance=*/0);
}

void VulkanCommandList::draw_instance(uint32_t num_verticies,
                                      uint32_t num_instances,
                                      uint32_t start_vertex,
                                      uint32_t start_instance) {
  buffer_->device.functions().vkCmdDraw(buffer_->buffer, num_verticies,
                                        num_instances, start_vertex,
                                        start_instance);
}

void VulkanCommandList::draw_indexed(uint32_t num_indicies,
                                     int32_t vertex_offset,
                                     uint32_t start_index) {
  buffer_->device.functions().vkCmdDrawIndexed(buffer_->buffer, num_indicies,
                                               /*instanceCount=*/1, start_index,
                                               vertex_offset,
                                               /*firstInstance=*/0);
}

void VulkanCommandList::draw_indexed_instance(uint32_t num_indicies,
                                              uint32_t num_instances,
                                              int32_t vertex_offset,
                                              uint32_t start_index,
                                              uint32_t start_instance) {
  buffer_->device.functions().vkCmdDrawIndexed(buffer_->buffer, num_indicies,
                                               num_instances, start_index,
                                               vertex_offset, start_instance);
}

namespace {

RhiResult validate_draw_indirect_buffer(VulkanDevice *device,
                                        DevicePtr indirect,
                                        uint32_t draw_count,
                                        uint32_t stride,
                                        size_t command_size) noexcept {
  if (indirect.device != device || indirect.alloc_id == 0 || draw_count == 0) {
    return RhiResult::invalid_usage;
  }
  if (!int(device->allocation_usage(indirect) & AllocUsage::Indirect) ||
      (indirect.offset & (sizeof(uint32_t) - 1)) != 0 ||
      stride < command_size || (stride & (sizeof(uint32_t) - 1)) != 0) {
    return RhiResult::invalid_usage;
  }
  const auto &caps = device->vk_caps();
  if (draw_count > caps.max_draw_indirect_count) {
    return RhiResult::not_supported;
  }
  if (draw_count > 1 && !caps.multi_draw_indirect) {
    return RhiResult::not_supported;
  }
  const size_t buffer_size = device->get_vkbuffer_size(indirect);
  if (indirect.offset > buffer_size) {
    return RhiResult::invalid_usage;
  }
  const size_t count_minus_one = static_cast<size_t>(draw_count - 1);
  if (count_minus_one >
      ((std::numeric_limits<size_t>::max)() - command_size) / stride) {
    return RhiResult::invalid_usage;
  }
  const size_t required = count_minus_one * stride + command_size;
  if (required > buffer_size - indirect.offset) {
    return RhiResult::invalid_usage;
  }
  return RhiResult::success;
}

RhiResult validate_draw_count_buffer(VulkanDevice *device,
                                     DevicePtr count) noexcept {
  if (count.device != device || count.alloc_id == 0 ||
      !int(device->allocation_usage(count) & AllocUsage::Indirect) ||
      (count.offset & (sizeof(uint32_t) - 1)) != 0) {
    return RhiResult::invalid_usage;
  }
  const size_t buffer_size = device->get_vkbuffer_size(count);
  if (count.offset > buffer_size ||
      sizeof(uint32_t) > buffer_size - count.offset) {
    return RhiResult::invalid_usage;
  }
  return RhiResult::success;
}

}  // namespace

RhiResult VulkanCommandList::draw_indirect(DevicePtr indirect,
                                           uint32_t draw_count,
                                           uint32_t stride) noexcept {
  if (!current_pipeline_ || !current_pipeline_->is_graphics() ||
      current_renderpass_ == VK_NULL_HANDLE) {
    return RhiResult::invalid_usage;
  }
  const auto result = validate_draw_indirect_buffer(
      ti_device_, indirect, draw_count, stride, sizeof(VkDrawIndirectCommand));
  if (result != RhiResult::success) {
    return result;
  }
  auto buffer = ti_device_->get_vkbuffer(indirect);
  buffer_->device.functions().vkCmdDrawIndirect(
      buffer_->buffer, buffer->buffer, indirect.offset, draw_count, stride);
  buffer_->refs.push_back(buffer);
  return RhiResult::success;
}

RhiResult VulkanCommandList::draw_indexed_indirect(
    DevicePtr indirect,
    uint32_t draw_count,
    uint32_t stride) noexcept {
  if (!current_pipeline_ || !current_pipeline_->is_graphics() ||
      current_renderpass_ == VK_NULL_HANDLE) {
    return RhiResult::invalid_usage;
  }
  const auto result = validate_draw_indirect_buffer(
      ti_device_, indirect, draw_count, stride,
      sizeof(VkDrawIndexedIndirectCommand));
  if (result != RhiResult::success) {
    return result;
  }
  auto buffer = ti_device_->get_vkbuffer(indirect);
  buffer_->device.functions().vkCmdDrawIndexedIndirect(
      buffer_->buffer, buffer->buffer, indirect.offset, draw_count, stride);
  buffer_->refs.push_back(buffer);
  return RhiResult::success;
}

RhiResult VulkanCommandList::draw_indirect_count(
    DevicePtr indirect,
    DevicePtr count,
    uint32_t max_draw_count,
    uint32_t stride) noexcept {
  if (!ti_device_->vk_caps().draw_indirect_count || !current_pipeline_ ||
      !current_pipeline_->is_graphics() ||
      current_renderpass_ == VK_NULL_HANDLE) {
    return RhiResult::not_supported;
  }
  const auto indirect_result = validate_draw_indirect_buffer(
      ti_device_, indirect, max_draw_count, stride,
      sizeof(VkDrawIndirectCommand));
  if (indirect_result != RhiResult::success) {
    return indirect_result;
  }
  const auto count_result = validate_draw_count_buffer(ti_device_, count);
  if (count_result != RhiResult::success) {
    return count_result;
  }
  auto indirect_buffer = ti_device_->get_vkbuffer(indirect);
  auto count_buffer = ti_device_->get_vkbuffer(count);
  if (ti_device_->vk_caps().vk_api_version >= VK_API_VERSION_1_2) {
    buffer_->device.functions().vkCmdDrawIndirectCount(
        buffer_->buffer, indirect_buffer->buffer, indirect.offset,
        count_buffer->buffer, count.offset, max_draw_count, stride);
  } else {
    buffer_->device.functions().vkCmdDrawIndirectCountKHR(
        buffer_->buffer, indirect_buffer->buffer, indirect.offset,
        count_buffer->buffer, count.offset, max_draw_count, stride);
  }
  buffer_->refs.push_back(indirect_buffer);
  buffer_->refs.push_back(count_buffer);
  return RhiResult::success;
}

RhiResult VulkanCommandList::draw_indexed_indirect_count(
    DevicePtr indirect,
    DevicePtr count,
    uint32_t max_draw_count,
    uint32_t stride) noexcept {
  if (!ti_device_->vk_caps().draw_indirect_count || !current_pipeline_ ||
      !current_pipeline_->is_graphics() ||
      current_renderpass_ == VK_NULL_HANDLE) {
    return RhiResult::not_supported;
  }
  const auto indirect_result = validate_draw_indirect_buffer(
      ti_device_, indirect, max_draw_count, stride,
      sizeof(VkDrawIndexedIndirectCommand));
  if (indirect_result != RhiResult::success) {
    return indirect_result;
  }
  const auto count_result = validate_draw_count_buffer(ti_device_, count);
  if (count_result != RhiResult::success) {
    return count_result;
  }
  auto indirect_buffer = ti_device_->get_vkbuffer(indirect);
  auto count_buffer = ti_device_->get_vkbuffer(count);
  if (ti_device_->vk_caps().vk_api_version >= VK_API_VERSION_1_2) {
    buffer_->device.functions().vkCmdDrawIndexedIndirectCount(
        buffer_->buffer, indirect_buffer->buffer, indirect.offset,
        count_buffer->buffer, count.offset, max_draw_count, stride);
  } else {
    buffer_->device.functions().vkCmdDrawIndexedIndirectCountKHR(
        buffer_->buffer, indirect_buffer->buffer, indirect.offset,
        count_buffer->buffer, count.offset, max_draw_count, stride);
  }
  buffer_->refs.push_back(indirect_buffer);
  buffer_->refs.push_back(count_buffer);
  return RhiResult::success;
}

RhiResult VulkanCommandList::draw_mesh_tasks(uint32_t group_count_x,
                                              uint32_t group_count_y,
                                              uint32_t group_count_z,
                                              bool task_shader) noexcept {
  const auto &caps = ti_device_->vk_caps();
  if (!caps.mesh_shader || (task_shader && !caps.task_shader) ||
      device_.functions().vkCmdDrawMeshTasksEXT == nullptr ||
      current_pipeline_ == nullptr || !current_pipeline_->is_graphics() ||
      current_renderpass_ == VK_NULL_HANDLE || group_count_x == 0 ||
      group_count_y == 0 || group_count_z == 0) {
    return RhiResult::not_supported;
  }
  if (!caps.mesh_group_count_valid(group_count_x, group_count_y, group_count_z,
                                    task_shader)) {
    return RhiResult::invalid_usage;
  }
  buffer_->device.functions().vkCmdDrawMeshTasksEXT(
      buffer_->buffer, group_count_x, group_count_y, group_count_z);
  return RhiResult::success;
}

void VulkanCommandList::image_transition(DeviceAllocation img,
                                         ImageLayout old_layout_,
                                         ImageLayout new_layout_) {
  auto [image, view, format] = ti_device_->get_vk_image(img);

  VkImageLayout old_layout = image_layout_ti_to_vk(old_layout_);
  VkImageLayout new_layout = image_layout_ti_to_vk(new_layout_);

  VkImageMemoryBarrier barrier{};
  barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
  barrier.oldLayout = old_layout;
  barrier.newLayout = new_layout;
  barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barrier.image = image->image;
  if (format == VK_FORMAT_D16_UNORM || format == VK_FORMAT_D32_SFLOAT) {
    barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
  } else if (format == VK_FORMAT_D24_UNORM_S8_UINT) {
    barrier.subresourceRange.aspectMask =
        VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
  } else {
    barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
  }
  barrier.subresourceRange.baseMipLevel = 0;
  barrier.subresourceRange.levelCount = image->mip_levels;
  barrier.subresourceRange.baseArrayLayer = 0;
  barrier.subresourceRange.layerCount = image->array_layers;

  VkPipelineStageFlags source_stage;
  VkPipelineStageFlags destination_stage;

  // Layout alone does not identify the shader stage: these images are shared
  // by compute and graphics. TOP_OF_PIPE cannot make shader writes available
  // or delay shader reads. ALL_COMMANDS covers the queue's supported stages;
  // it does not introduce a host wait or a queue-family ownership transfer.
  static const std::unordered_map<VkImageLayout, VkPipelineStageFlags> stages{
      {VK_IMAGE_LAYOUT_UNDEFINED, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT},
      {VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT},
      {VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_TRANSFER_BIT},
      {VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_TRANSFER_BIT},
      {VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
       VK_PIPELINE_STAGE_ALL_COMMANDS_BIT},
      {VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
       VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT},
      {VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
       VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
           VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT},
      {VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
       VK_PIPELINE_STAGE_ALL_COMMANDS_BIT},
      {VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT}};

  static const std::unordered_map<VkImageLayout, VkAccessFlags> access{
      {VK_IMAGE_LAYOUT_UNDEFINED, 0},
      {VK_IMAGE_LAYOUT_GENERAL,
       VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT},
      {VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT},
      {VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_TRANSFER_READ_BIT},
      {VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_READ_BIT},
      {VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
       VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
           VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT},
      {VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
       VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
           VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT},
      {VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
       VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_SHADER_READ_BIT},
      {VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_ACCESS_MEMORY_READ_BIT}};

  if (stages.find(old_layout) == stages.end() ||
      stages.find(new_layout) == stages.end()) {
    throw std::invalid_argument("unsupported layout transition!");
  }
  source_stage = stages.at(old_layout);
  destination_stage = stages.at(new_layout);

  if (access.find(old_layout) == access.end() ||
      access.find(new_layout) == access.end()) {
    throw std::invalid_argument("unsupported layout transition!");
  }
  barrier.srcAccessMask = access.at(old_layout);
  barrier.dstAccessMask = access.at(new_layout);

  buffer_->device.functions().vkCmdPipelineBarrier(
      buffer_->buffer, source_stage, destination_stage, 0, 0, nullptr, 0,
      nullptr, 1, &barrier);
  buffer_->refs.push_back(image);
}

inline void buffer_image_copy_ti_to_vk(VkBufferImageCopy &copy_info,
                                       size_t offset,
                                       const BufferImageCopyParams &params) {
  copy_info.bufferOffset = offset;
  copy_info.bufferRowLength = params.buffer_row_length;
  copy_info.bufferImageHeight = params.buffer_image_height;
  copy_info.imageExtent.width = params.image_extent.x;
  copy_info.imageExtent.height = params.image_extent.y;
  copy_info.imageExtent.depth = params.image_extent.z;
  copy_info.imageOffset.x = params.image_offset.x;
  copy_info.imageOffset.y = params.image_offset.y;
  copy_info.imageOffset.z = params.image_offset.z;
  copy_info.imageSubresource.aspectMask =
      params.image_aspect_flag;  // FIXME: add option in BufferImageCopyParams
                                 // to support copying depth images
                                 // FIXED: added an option in
                                 // BufferImageCopyParams as image_aspect_flag
                                 // by yuhaoLong(mocki)
  copy_info.imageSubresource.baseArrayLayer = params.image_base_layer;
  copy_info.imageSubresource.layerCount = params.image_layer_count;
  copy_info.imageSubresource.mipLevel = params.image_mip_level;
}

void VulkanCommandList::buffer_to_image(DeviceAllocation dst_img,
                                        DevicePtr src_buf,
                                        ImageLayout img_layout,
                                        const BufferImageCopyParams &params) {
  VkBufferImageCopy copy_info{};
  buffer_image_copy_ti_to_vk(copy_info, src_buf.offset, params);

  auto [image, view, format] = ti_device_->get_vk_image(dst_img);
  auto buffer = ti_device_->get_vkbuffer(src_buf);

  buffer_->device.functions().vkCmdCopyBufferToImage(
      buffer_->buffer, buffer->buffer, image->image,
      image_layout_ti_to_vk(img_layout), 1, &copy_info);
  buffer_->refs.push_back(image);
  buffer_->refs.push_back(buffer);
}

void VulkanCommandList::image_to_buffer(DevicePtr dst_buf,
                                        DeviceAllocation src_img,
                                        ImageLayout img_layout,
                                        const BufferImageCopyParams &params) {
  VkBufferImageCopy copy_info{};
  buffer_image_copy_ti_to_vk(copy_info, dst_buf.offset, params);

  auto [image, view, format] = ti_device_->get_vk_image(src_img);
  auto buffer = ti_device_->get_vkbuffer(dst_buf);

  buffer_->device.functions().vkCmdCopyImageToBuffer(
      buffer_->buffer, image->image, image_layout_ti_to_vk(img_layout),
      buffer->buffer, 1, &copy_info);
  buffer_->refs.push_back(image);
  buffer_->refs.push_back(buffer);
}

void VulkanCommandList::copy_image(DeviceAllocation dst_img,
                                   DeviceAllocation src_img,
                                   ImageLayout dst_img_layout,
                                   ImageLayout src_img_layout,
                                   const ImageCopyParams &params) {
  VkImageCopy copy{};
  copy.srcSubresource.aspectMask = params.image_aspect_flag;
  copy.srcSubresource.mipLevel = params.source_mip_level;
  copy.srcSubresource.baseArrayLayer = params.source_base_layer;
  copy.srcSubresource.layerCount = params.layer_count;
  copy.srcOffset = {params.source_offset.x, params.source_offset.y,
                    params.source_offset.z};
  copy.dstSubresource.aspectMask = params.image_aspect_flag;
  copy.dstSubresource.mipLevel = params.destination_mip_level;
  copy.dstSubresource.baseArrayLayer = params.destination_base_layer;
  copy.dstSubresource.layerCount = params.layer_count;
  copy.dstOffset = {params.destination_offset.x, params.destination_offset.y,
                    params.destination_offset.z};
  copy.extent.width = params.width;
  copy.extent.height = params.height;
  copy.extent.depth = params.depth;

  auto [dst_vk_image, dst_view, dst_format] = ti_device_->get_vk_image(dst_img);
  auto [src_vk_image, src_view, src_format] = ti_device_->get_vk_image(src_img);

  buffer_->device.functions().vkCmdCopyImage(
      buffer_->buffer, src_vk_image->image,
      image_layout_ti_to_vk(src_img_layout), dst_vk_image->image,
      image_layout_ti_to_vk(dst_img_layout), 1, &copy);

  buffer_->refs.push_back(dst_vk_image);
  buffer_->refs.push_back(src_vk_image);
}

void VulkanCommandList::blit_image(DeviceAllocation dst_img,
                                   DeviceAllocation src_img,
                                   ImageLayout dst_img_layout,
                                   ImageLayout src_img_layout,
                                   const ImageBlitParams &params) {
  VkImageBlit blit{};
  blit.srcSubresource.aspectMask = params.image_aspect_flag;
  blit.srcSubresource.mipLevel = params.source.mip_level;
  blit.srcSubresource.baseArrayLayer = params.source.base_layer;
  blit.srcSubresource.layerCount = params.layer_count;
  blit.srcOffsets[0] = {params.source.offset.x, params.source.offset.y,
                        params.source.offset.z};
  blit.srcOffsets[1] = {
      params.source.offset.x + static_cast<int32_t>(params.source.extent.x),
      params.source.offset.y + static_cast<int32_t>(params.source.extent.y),
      params.source.offset.z + static_cast<int32_t>(params.source.extent.z)};
  blit.dstSubresource.aspectMask = params.image_aspect_flag;
  blit.dstSubresource.mipLevel = params.destination.mip_level;
  blit.dstSubresource.baseArrayLayer = params.destination.base_layer;
  blit.dstSubresource.layerCount = params.layer_count;
  blit.dstOffsets[0] = {params.destination.offset.x,
                        params.destination.offset.y,
                        params.destination.offset.z};
  blit.dstOffsets[1] = {
      params.destination.offset.x +
          static_cast<int32_t>(params.destination.extent.x),
      params.destination.offset.y +
          static_cast<int32_t>(params.destination.extent.y),
      params.destination.offset.z +
          static_cast<int32_t>(params.destination.extent.z)};

  auto [dst_vk_image, dst_view, dst_format] = ti_device_->get_vk_image(dst_img);
  auto [src_vk_image, src_view, src_format] = ti_device_->get_vk_image(src_img);

  buffer_->device.functions().vkCmdBlitImage(
      buffer_->buffer, src_vk_image->image,
      image_layout_ti_to_vk(src_img_layout), dst_vk_image->image,
      image_layout_ti_to_vk(dst_img_layout), 1, &blit,
      params.linear_filter ? VK_FILTER_LINEAR : VK_FILTER_NEAREST);

  buffer_->refs.push_back(dst_vk_image);
  buffer_->refs.push_back(src_vk_image);
}

void VulkanCommandList::set_line_width(float width) {
  if (ti_device_->vk_caps().wide_line) {
    buffer_->device.functions().vkCmdSetLineWidth(buffer_->buffer, width);
  }
}

vkapi::IVkRenderPass VulkanCommandList::current_renderpass() {
  if (ti_device_->vk_caps().dynamic_rendering) {
    vkapi::IVkRenderPass rp =
        ti_device_->get_renderpass(current_renderpass_desc_);
    buffer_->refs.push_back(rp);
    return rp;
  }
  return current_renderpass_;
}

vkapi::IVkCommandBuffer VulkanCommandList::finalize() {
  if (!finalized_) {
    TI_ASSERT(!conditional_active_);
    if (end_result_ != VK_SUCCESS) {
      throw vkapi::result_error(end_result_, "vkEndCommandBuffer",
                                "previously failed command list");
    }
    end_result_ =
        buffer_->device.functions().vkEndCommandBuffer(buffer_->buffer);
    if (end_result_ != VK_SUCCESS) {
      buffer_->reusable = false;
      ti_device_->raise_vk_error(end_result_, "vkEndCommandBuffer",
                                 "finalizing a command list");
    }
    finalized_ = true;
  }
  return buffer_;
}

namespace {

constexpr std::size_t kVulkanMaxInFlightCommandBuffersPerStream = 64;
std::atomic<std::uint64_t> next_vulkan_stream_registry_id{1};

// take_completed_profiler_samplers() transfers the command list's reservation
// before submission can allocate. Return it on rejection; an accepted pending
// batch or the device profiler takes ownership only after publication succeeds.
class ProfilerSamplerReservation {
 public:
  ProfilerSamplerReservation(VulkanDevice &device, std::size_t count)
      : device_(device), count_(count) {
  }
  ~ProfilerSamplerReservation() {
    if (count_ != 0)
      device_.profiler_discard_reserved_samplers(count_);
  }
  ProfilerSamplerReservation(const ProfilerSamplerReservation &) = delete;
  ProfilerSamplerReservation &operator=(const ProfilerSamplerReservation &) =
      delete;

  void transfer() noexcept {
    count_ = 0;
  }
  void adopt(std::size_t count) noexcept {
    count_ = count;
  }

 private:
  VulkanDevice &device_;
  std::size_t count_;
};

static_assert(std::is_nothrow_move_constructible_v<VulkanProfilerSampler>);
static_assert(std::is_nothrow_move_assignable_v<VulkanProfilerSampler>);

// Caller holds profiler_mutex_ through publication. Preserve amortized growth
// rather than reserving exactly one extra sampler on every profiled submit.
void reserve_profiler_publication(std::vector<VulkanProfilerSampler> &samplers,
                                  std::size_t count) {
  if (count > samplers.max_size() - samplers.size())
    throw std::length_error("Vulkan profiler sampler capacity exhausted");
  const auto required = samplers.size() + count;
  if (required > samplers.capacity()) {
    const auto grown = samplers.capacity() +
                       std::min(samplers.capacity(),
                                samplers.max_size() - samplers.capacity());
    samplers.reserve(std::max(required, grown));
  }
}

}  // namespace

struct VulkanDevice::ThreadLocalStreams {
  struct ThreadExitRegistration {
    ThreadExitRegistration(std::weak_ptr<ThreadLocalStreams> streams,
                           std::thread::id thread_id);
    ~ThreadExitRegistration();

    std::weak_ptr<ThreadLocalStreams> streams;
    std::thread::id thread_id;
  };

  ThreadLocalStreams(std::uint64_t registry_id,
                     std::thread::id owner_thread_id)
      : id(registry_id), owner_thread_id(owner_thread_id) {
  }

  void register_thread_exit(
      const std::shared_ptr<ThreadLocalStreams> &owner,
      std::thread::id thread_id);
  void retire(std::thread::id thread_id) noexcept;

  const std::uint64_t id;
  const std::thread::id owner_thread_id;
  std::mutex map_mutex;
  unordered_map<std::thread::id, std::unique_ptr<VulkanStream>> map;
};

VulkanDevice::ThreadLocalStreams::ThreadExitRegistration::
    ThreadExitRegistration(std::weak_ptr<ThreadLocalStreams> streams_,
                           std::thread::id thread_id_)
    : streams(std::move(streams_)), thread_id(thread_id_) {
}

VulkanDevice::ThreadLocalStreams::ThreadExitRegistration::
    ~ThreadExitRegistration() {
  if (auto owner = streams.lock()) {
    owner->retire(thread_id);
  }
}

void VulkanDevice::ThreadLocalStreams::register_thread_exit(
    const std::shared_ptr<ThreadLocalStreams> &owner,
    std::thread::id thread_id) {
  if (thread_id == owner_thread_id) {
    return;
  }
  thread_local unordered_map<
      std::uint64_t, std::unique_ptr<ThreadExitRegistration>>
      registrations;
  for (auto it = registrations.begin(); it != registrations.end();) {
    if (it->second->streams.expired()) {
      it = registrations.erase(it);
    } else {
      ++it;
    }
  }
  if (registrations.find(id) == registrations.end()) {
    registrations.emplace(
        id, std::make_unique<ThreadExitRegistration>(owner, thread_id));
  }
}

void VulkanDevice::ThreadLocalStreams::retire(
    std::thread::id thread_id) noexcept {
  std::unique_ptr<VulkanStream> stream;
  {
    std::lock_guard<std::mutex> lock(map_mutex);
    const auto found = map.find(thread_id);
    if (found == map.end()) {
      return;
    }
    stream = std::move(found->second);
    map.erase(found);
  }
  try {
    stream->command_sync();
  } catch (...) {
    // Thread-exit cleanup must not terminate the process. The stream already
    // reports backend failures through the owning device before throwing.
  }
}

VulkanDevice::VulkanDevice()
    : compute_streams_(std::make_shared<ThreadLocalStreams>(
          next_vulkan_stream_registry_id.fetch_add(
              1, std::memory_order_relaxed),
          std::this_thread::get_id())),
      graphics_streams_(std::make_shared<ThreadLocalStreams>(
          next_vulkan_stream_registry_id.fetch_add(
              1, std::memory_order_relaxed),
          std::this_thread::get_id())) {
  const int configured_profiler_records = get_environ_config(
      "TI_KERNEL_PROFILER_MAX_RECORDS", 131072);
  profiler_record_capacity_ = std::clamp<size_t>(
      static_cast<size_t>(std::max(1, configured_profiler_records)), 1,
      kMaximumProfilerRecordCapacity);

  DeviceCapabilityConfig caps{};
  caps.set(DeviceCapability::spirv_version, 0x10000);
  set_caps(std::move(caps));
}

void VulkanDevice::init_vulkan_structs(Params &params) {
  instance_ = params.instance;
  device_ = vkapi::DeviceHandle(params.instance, params.device);
  physical_device_ = params.physical_device;
  compute_queue_ = params.compute_queue;
  compute_queue_family_index_ = params.compute_queue_family_index;
  graphics_queue_ = params.graphics_queue;
  graphics_queue_family_index_ = params.graphics_queue_family_index;
  vk_caps_.timeline_semaphore = params.timeline_semaphore;
  if (compute_queue_family_index_ == graphics_queue_family_index_ &&
      !params.additional_graphics_queues.empty())
    throw std::invalid_argument("Shared Vulkan families require one additional queue list");
  const auto add_queues = [&](const auto &queues, auto &pool) {
    for (auto queue : queues) {
      if (!queue || queue == compute_queue_ || queue == graphics_queue_ ||
          additional_queue_states_.count(queue))
        throw std::invalid_argument("Additional Vulkan execution queues must be distinct");
      auto state = std::make_unique<AdditionalExecutionQueue>();
      state->queue = queue;
      additional_queue_states_.emplace(queue, state.get());
      pool.push_back(std::move(state));
    }
  };
  add_queues(params.additional_compute_queues, additional_compute_queues_);
  add_queues(params.additional_graphics_queues, additional_graphics_queues_);

  create_vma_allocator();
  {
    std::lock_guard<std::mutex> lock(descriptor_pool_mutex_);
    RHI_ASSERT(new_descriptor_pool_locked() == RhiResult::success &&
               "Failed to allocate initial descriptor pool");
  }

  device_.instance_functions().vkGetPhysicalDeviceProperties(
      physical_device_, &vk_device_properties_);
  disable_shared_atomic64_ =
      get_environ_config("TI_VULKAN_DISABLE_SHARED_ATOMIC64", 0) != 0;
}

VulkanDevice::~VulkanDevice() {
  // The creator also owns a VulkanDevice while selecting the adapter.
  if (!device_)
    return;
  // Note: Ideally whoever allocated the buffer & image should be responsible
  // for deallocation as well.
  // These manual deallocations work as last resort for the case where we
  // have GGUI window whose lifetime is controlled by Python but
  // shares the same underlying VulkanDevice with Program. In an extreme
  // edge case when Python shuts down and program gets destructed before
  // GGUI Window, buffers and images allocated through GGUI window won't
  // be properly deallocated before VulkanDevice destruction. This isn't
  // the most proper fix but is less intrusive compared to other
  // approaches.
  bool backend_complete = false;
  if (backend_calls_safe()) {
    const VkResult wait_result = device_.functions().vkDeviceWaitIdle(device_);
    backend_complete = wait_result == VK_SUCCESS;
    if (wait_result != VK_SUCCESS) {
      try {
        BackendRuntimeError error(
            Arch::vulkan, static_cast<std::int64_t>(wait_result),
            "vkDeviceWaitIdle", "Vulkan device wait failed during teardown");
        report_backend_error(error);
      } catch (...) {
        // A destructor must not replace the first backend failure.
      }
    }
  }

  retire_execution_timelines(backend_complete);

  InteropDeviceReleaseCallback interop_device_release = nullptr;
  {
    std::lock_guard<std::mutex> lock(interop_cleanup_mutex_);
    interop_device_release = interop_device_release_;
  }
  if (interop_device_release != nullptr) {
    interop_device_release(this);
  }

  allocations_.clear();
  image_allocations_.clear();

  compute_streams_.reset();
  graphics_streams_.reset();

  renderpass_pools_.clear();
  desc_set_cache_.clear();
  desc_set_cache_lru_.clear();
  desc_set_layouts_.clear();
  desc_pool_ = nullptr;
  image_samplers_.clear();

  vmaDestroyAllocator(allocator_);
  vmaDestroyAllocator(allocator_export_);
}

RhiResult VulkanDevice::create_pipeline_cache(
    PipelineCache **out_cache,
    size_t initial_size,
    const void *initial_data) noexcept {
  *out_cache = nullptr;
  try {
    auto *cache = new VulkanPipelineCache(this, initial_size, initial_data);
    if (!cache->is_valid()) {
      delete cache;
      return RhiResult::error;
    }
    *out_cache = cache;
  } catch (const BackendRuntimeError &error) {
    return report_creation_failure(*this, error);
  } catch (std::bad_alloc &) {
    return RhiResult::out_of_memory;
  }
  return RhiResult::success;
}

UPipeline VulkanDevice::create_compute_pipeline_checked(
    const PipelineSourceDesc &src,
    std::string name,
    PipelineCache *cache,
    bool require_full_subgroups) {
  if (src.type != PipelineSourceType::spirv_binary ||
      src.stage != PipelineStageType::compute) {
    throw std::invalid_argument("Expected a SPIR-V compute pipeline");
  }

  if (src.data == nullptr || src.size == 0) {
    throw std::invalid_argument("Pipeline source cannot be empty");
  }

  SpirvCodeView code;
  code.data = (uint32_t *)src.data;
  code.size = src.size;
  code.stage = VK_SHADER_STAGE_COMPUTE_BIT;

  VulkanPipeline::Params params;
  params.code = {code};
  params.require_full_subgroups = require_full_subgroups;
  params.device = this;
  params.name = std::move(name);
  params.cache =
      cache ? static_cast<VulkanPipelineCache *>(cache)->vk_pipeline_cache()
            : nullptr;

  try {
    return std::make_unique<VulkanPipeline>(params);
  } catch (const BackendRuntimeError &error) {
    BackendRuntimeError located(
        error.backend(), error.backend_code(), error.operation(),
        fmt::format("compute pipeline '{}', SPIR-V {} bytes: {}", params.name,
                    src.size, error.what()));
    report_backend_error(located);
    throw located;
  }
}

RhiResult VulkanDevice::create_pipeline(Pipeline **out_pipeline,
                                        const PipelineSourceDesc &src,
                                        std::string name,
                                        PipelineCache *cache) noexcept {
  *out_pipeline = nullptr;
  try {
    *out_pipeline =
        create_compute_pipeline_checked(src, std::move(name), cache).release();
  } catch (const BackendRuntimeError &error) {
    // BackendRuntimeError derives from TaichiError, not std::runtime_error.
    // Keep the raw failure inside this noexcept RHI boundary.
    RHI_LOG_ERROR(error.what());
    return RhiResult::error;
  } catch (std::invalid_argument &e) {
    RHI_LOG_ERROR(e.what());
    return RhiResult::invalid_usage;
  } catch (std::runtime_error &e) {
    RHI_LOG_ERROR(e.what());
    return RhiResult::error;
  } catch (std::bad_alloc &e) {
    RHI_LOG_ERROR(e.what());
    return RhiResult::out_of_memory;
  }

  return RhiResult::success;
}

void VulkanDevice::set_default_pipeline_cache(PipelineCache *cache) noexcept {
  default_pipeline_cache_ = cache;
}

RhiResult VulkanDevice::allocate_memory(const AllocParams &params,
                                        DeviceAllocation *out_devalloc) {
  return allocate_buffer(params, out_devalloc, false);
}

RhiResult VulkanDevice::allocate_buffer(const AllocParams &params,
                                        DeviceAllocation *out_devalloc,
                                        bool exclusive_compute) {
  return allocate_buffer(params, out_devalloc, exclusive_compute, nullptr);
}

RhiResult VulkanDevice::allocate_buffer(const AllocParams &params,
                                        DeviceAllocation *out_devalloc,
                                        bool exclusive_compute,
                                        std::exception_ptr *error) {
  RHI_ASSERT(params.size > 0);

  VkBufferCreateInfo buffer_info{};
  buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  buffer_info.pNext = nullptr;
  buffer_info.size = params.size;
  // FIXME: How to express this in a backend-neutral way?
  buffer_info.usage =
      VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
  if (int(params.usage & AllocUsage::Storage)) {
    buffer_info.usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
  }
  if (int(params.usage & AllocUsage::Uniform)) {
    buffer_info.usage |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
  }
  if (int(params.usage & AllocUsage::Vertex)) {
    buffer_info.usage |= VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
  }
  if (int(params.usage & AllocUsage::Index)) {
    buffer_info.usage |= VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
  }
  if (int(params.usage & AllocUsage::Indirect)) {
    buffer_info.usage |= VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
  }
  if (int(params.usage & AllocUsage::Conditional)) {
    buffer_info.usage |= VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT;
  }
  if (int(params.usage & AllocUsage::AccelerationStructureBuildInput)) {
    buffer_info.usage |=
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
  }
  if (int(params.usage & AllocUsage::AccelerationStructureStorage)) {
    buffer_info.usage |= VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR;
  }
  if (int(params.usage & AllocUsage::MicromapBuildInput)) {
    buffer_info.usage |= VK_BUFFER_USAGE_MICROMAP_BUILD_INPUT_READ_ONLY_BIT_EXT;
  }
  if (int(params.usage & AllocUsage::MicromapStorage)) {
    buffer_info.usage |= VK_BUFFER_USAGE_MICROMAP_STORAGE_BIT_EXT;
  }
  const bool needs_device_address =
      int(params.usage & AllocUsage::DeviceAddress) ||
      int(params.usage & AllocUsage::ShaderBindingTable) ||
      int(params.usage & AllocUsage::AccelerationStructureBuildInput) ||
      int(params.usage & AllocUsage::AccelerationStructureStorage);
  if (int(params.usage & AllocUsage::ShaderBindingTable)) {
    if (!vk_caps().ray_tracing_pipeline) {
      return RhiResult::not_supported;
    }
    buffer_info.usage |= VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR;
  }
  if (needs_device_address) {
    if (!vk_caps().buffer_device_address) {
      return RhiResult::not_supported;
    }
    buffer_info.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  }

  uint32_t queue_family_indices[] = {compute_queue_family_index_,
                                     graphics_queue_family_index_};

  if (exclusive_compute ||
      compute_queue_family_index_ == graphics_queue_family_index_) {
    buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  } else {
    buffer_info.sharingMode = VK_SHARING_MODE_CONCURRENT;
    buffer_info.queueFamilyIndexCount = 2;
    buffer_info.pQueueFamilyIndices = queue_family_indices;
  }

  VkExternalMemoryBufferCreateInfo external_mem_buffer_create_info = {};
  external_mem_buffer_create_info.sType =
      VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
  external_mem_buffer_create_info.pNext = nullptr;

#if defined(_WIN32) || defined(_WIN64)
  external_mem_buffer_create_info.handleTypes =
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
#else
  external_mem_buffer_create_info.handleTypes =
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT_KHR;
#endif

  bool export_sharing = params.export_sharing && vk_caps().external_memory;

  VmaAllocationCreateInfo alloc_info{};
  if (export_sharing) {
    alloc_info.flags |= VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
    buffer_info.pNext = &external_mem_buffer_create_info;
  }
#ifdef __APPLE__
  // weird behavior on apple: these flags are needed even if either read or
  // write is required
  if (params.host_read || params.host_write) {
#else
  if (params.host_read && params.host_write) {
#endif  //__APPLE__
    // This should be the unified memory on integrated GPUs
    alloc_info.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                               VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    alloc_info.preferredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
#ifdef __APPLE__
    // weird behavior on apple: if coherent bit is not set, then the memory
    // writes between map() and unmap() cannot be seen by gpu
    alloc_info.preferredFlags |= VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
#endif  //__APPLE__
  } else if (params.host_read) {
    alloc_info.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    alloc_info.preferredFlags = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
  } else if (params.host_write) {
    alloc_info.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    if (int(params.usage & AllocUsage::Upload)) {
      alloc_info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
    } else {
      alloc_info.preferredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    }
  } else {
    alloc_info.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
  }

  if (get_caps().get(DeviceCapability::spirv_has_physical_storage_buffer) &&
      ((buffer_info.usage & VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) ||
       (buffer_info.usage &
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR) ||
       (buffer_info.usage &
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR) ||
       (buffer_info.usage & VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR))) {
    buffer_info.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT_KHR;
  }

  vkapi::IVkBuffer buffer;
  try {
    buffer = vkapi::create_buffer(
        device_, export_sharing ? allocator_export_ : allocator_, &buffer_info,
        &alloc_info);
  } catch (const BackendRuntimeError &failure) {
    if (error)
      *error = std::current_exception();
    return report_creation_failure(*this, failure);
  }
  AllocationInternal &alloc = allocations_.acquire();
  alloc.generation =
      allocation_generation_counter_.fetch_add(1, std::memory_order_relaxed);
  alloc.usage = params.usage;
  alloc.buffer_size = params.size;

  alloc.buffer = std::move(buffer);
  vmaGetAllocationInfo(alloc.buffer->allocator, alloc.buffer->allocation,
                       &alloc.alloc_info);
  alloc.host_read = params.host_read;
  alloc.host_write = params.host_write;
  alloc.mapped = nullptr;
  alloc.mapped_offset = 0;
  alloc.mapped_size = VK_WHOLE_SIZE;

  if (get_caps().get(DeviceCapability::spirv_has_physical_storage_buffer) ||
      needs_device_address) {
    VkBufferDeviceAddressInfoKHR info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO_KHR;
    info.buffer = alloc.buffer->buffer;
    info.pNext = nullptr;
    alloc.addr =
        device_.functions().vkGetBufferDeviceAddressKHR(device_, &info);
  }

  *out_devalloc = DeviceAllocation{this, (uint64_t)&alloc};
  return RhiResult::success;
}

bool VulkanDevice::image_blit_supported(BufferFormat source_format,
                                        BufferFormat destination_format,
                                        bool linear_filter) const {
  auto [source_result, source_vk_format] =
      buffer_format_ti_to_vk(source_format);
  auto [destination_result, destination_vk_format] =
      buffer_format_ti_to_vk(destination_format);
  if (source_result != RhiResult::success ||
      destination_result != RhiResult::success) {
    return false;
  }
  VkFormatProperties source_properties{};
  VkFormatProperties destination_properties{};
  device_.instance_functions().vkGetPhysicalDeviceFormatProperties(
      physical_device_, source_vk_format, &source_properties);
  device_.instance_functions().vkGetPhysicalDeviceFormatProperties(
      physical_device_, destination_vk_format, &destination_properties);
  const VkFormatFeatureFlags source_required =
      VK_FORMAT_FEATURE_BLIT_SRC_BIT |
      (linear_filter ? VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT : 0);
  return (source_properties.optimalTilingFeatures & source_required) ==
             source_required &&
         (destination_properties.optimalTilingFeatures &
          VK_FORMAT_FEATURE_BLIT_DST_BIT) != 0;
}

VkDeviceAddress VulkanDevice::get_buffer_device_address(
    DeviceAllocation handle) const {
  return get_alloc_internal(handle).addr;
}

RhiResult VulkanDevice::map_internal(AllocationInternal &alloc_int,
                                     size_t offset,
                                     size_t size,
                                     void **mapped_ptr,
                                     std::exception_ptr *error) {
  if (!mapped_ptr)
    return RhiResult::invalid_usage;
  *mapped_ptr = nullptr;
  if (alloc_int.mapped != nullptr) {
    RHI_LOG_ERROR("Memory can not be mapped multiple times");
    return RhiResult::invalid_usage;
  }
  if (offset > alloc_int.alloc_info.size ||
      (size != VK_WHOLE_SIZE && size > alloc_int.alloc_info.size - offset)) {
    RHI_LOG_ERROR("Mapping out of range");
    return RhiResult::invalid_usage;
  }

  auto failed = [&](VkResult result, const char *operation) {
    auto failure = vkapi::result_error(result, operation,
                                       "mapping host-visible buffer memory");
    report_backend_error(failure);
    if (error)
      *error = std::make_exception_ptr(failure);
    auto status = log_rhi_failure(failure);
    return result == VK_ERROR_MEMORY_MAP_FAILED ? RhiResult::invalid_usage
                                                : status;
  };
  void *mapped = nullptr;
  if (alloc_int.buffer->allocator) {
    auto allocator = alloc_int.buffer->allocator;
    auto allocation = alloc_int.buffer->allocation;
    VkResult res = vmaMapMemory(allocator, allocation, &mapped);
    if (res != VK_SUCCESS)
      return failed(res, "vmaMapMemory");
    if (alloc_int.host_read) {
      res = vmaInvalidateAllocation(allocator, allocation, offset, size);
      if (res != VK_SUCCESS) {
        vmaUnmapMemory(allocator, allocation);
        return failed(res, "vmaInvalidateAllocation");
      }
    }
    mapped = static_cast<uint8_t *>(mapped) + offset;
  } else {
    // A flush/invalidate range must lie inside the mapped region, including
    // any padding up to a non-coherent atom boundary.
    const auto range = mapped_range(alloc_int, offset, size);
    const auto &vk = device_.functions();
    VkResult res = vk.vkMapMemory(device_, range.memory, range.offset,
                                  range.size, 0, &mapped);
    if (res != VK_SUCCESS)
      return failed(res, "vkMapMemory");
    if (alloc_int.host_read) {
      res = vk.vkInvalidateMappedMemoryRanges(device_, 1, &range);
      if (res != VK_SUCCESS) {
        vk.vkUnmapMemory(device_, range.memory);
        return failed(res, "vkInvalidateMappedMemoryRanges");
      }
    }
    mapped = static_cast<uint8_t *>(mapped) +
             (alloc_int.alloc_info.offset + offset - range.offset);
  }
  *mapped_ptr = alloc_int.mapped = mapped;
  alloc_int.mapped_offset = offset;
  alloc_int.mapped_size = size;
  return RhiResult::success;
}

VkMappedMemoryRange VulkanDevice::mapped_range(
    const AllocationInternal &allocation,
    VkDeviceSize offset,
    VkDeviceSize size) const {
  VkMappedMemoryRange range{};
  range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
  range.memory = allocation.alloc_info.deviceMemory;
  const auto begin = allocation.alloc_info.offset + offset;
  if (!allocation.host_read && !allocation.host_write) {
    range.offset = begin;
    range.size = size;
    return range;
  }
  const VkDeviceSize atom = vk_device_properties_.limits.nonCoherentAtomSize;
  range.offset = begin - begin % atom;
  if (size == VK_WHOLE_SIZE || size == allocation.alloc_info.size - offset) {
    range.size = VK_WHOLE_SIZE;
  } else {
    const VkDeviceSize end = begin + size;
    range.size = end - range.offset + (atom - end % atom) % atom;
  }
  return range;
}

void VulkanDevice::dealloc_memory(DeviceAllocation handle) {
  const uint64_t generation = allocation_generation(handle);
  InteropAllocationReleaseCallback interop_allocation_release = nullptr;
  {
    std::lock_guard<std::mutex> lock(interop_cleanup_mutex_);
    interop_allocation_release = interop_allocation_release_;
  }
  if (interop_allocation_release != nullptr) {
    interop_allocation_release(this, handle.alloc_id, generation);
  }
  allocations_.release(&get_alloc_internal(handle));
}

ShaderResourceSet *VulkanDevice::create_resource_set() {
  return new VulkanResourceSet(this);
}

RasterResources *VulkanDevice::create_raster_resources() {
  return new VulkanRasterResources(this);
}

uint64_t VulkanDevice::get_memory_physical_pointer(DeviceAllocation handle) {
  return uint64_t(get_alloc_internal(handle).addr);
}

RhiResult VulkanDevice::map_range(DevicePtr ptr,
                                  uint64_t size,
                                  void **mapped_ptr) {
  return map_range(ptr, size, mapped_ptr, nullptr);
}

RhiResult VulkanDevice::map_range(DevicePtr ptr,
                                  uint64_t size,
                                  void **mapped_ptr,
                                  std::exception_ptr *error) {
  return map_internal(get_alloc_internal(ptr), ptr.offset, size, mapped_ptr,
                      error);
}

RhiResult VulkanDevice::map(DeviceAllocation alloc, void **mapped_ptr) {
  return map(alloc, mapped_ptr, nullptr);
}

RhiResult VulkanDevice::map(DeviceAllocation alloc,
                            void **mapped_ptr,
                            std::exception_ptr *error) {
  return map_internal(get_alloc_internal(alloc), 0, VK_WHOLE_SIZE, mapped_ptr,
                      error);
}

void VulkanDevice::unmap(DevicePtr ptr) {
  return this->VulkanDevice::unmap(DeviceAllocation(ptr));
}

void VulkanDevice::unmap(DeviceAllocation alloc) {
  AllocationInternal &alloc_int = get_alloc_internal(alloc);

  if (alloc_int.mapped == nullptr) {
    throw std::invalid_argument(
        fmt::format("Vulkan allocation {} is not mapped", alloc.alloc_id));
  }

  VkResult result = VK_SUCCESS;
  const bool managed = alloc_int.buffer->allocator != nullptr;
  if (managed) {
    if (alloc_int.host_write) {
      result = vmaFlushAllocation(
          alloc_int.buffer->allocator, alloc_int.buffer->allocation,
          alloc_int.mapped_offset, alloc_int.mapped_size);
    }
    vmaUnmapMemory(alloc_int.buffer->allocator, alloc_int.buffer->allocation);
  } else {
    if (alloc_int.host_write) {
      const auto range = mapped_range(alloc_int, alloc_int.mapped_offset,
                                      alloc_int.mapped_size);
      result =
          device_.functions().vkFlushMappedMemoryRanges(device_, 1, &range);
    }
    device_.functions().vkUnmapMemory(device_,
                                      alloc_int.alloc_info.deviceMemory);
  }
  alloc_int.mapped = nullptr;
  alloc_int.mapped_offset = 0;
  alloc_int.mapped_size = VK_WHOLE_SIZE;
  if (result != VK_SUCCESS)
    raise_vk_error(result,
                   managed ? "vmaFlushAllocation" : "vkFlushMappedMemoryRanges",
                   "flushing host writes before unmapping buffer memory");
}

RhiResult VulkanDevice::upload_data(DevicePtr *device_ptr,
                                    const void **data,
                                    size_t *size,
                                    int num_alloc) noexcept {
  return upload_data(device_ptr, data, size, num_alloc, nullptr);
}

RhiResult VulkanDevice::upload_data(DevicePtr *device_ptr,
                                    const void **data,
                                    size_t *size,
                                    int num_alloc,
                                    std::exception_ptr *error) noexcept try {
  if (!device_ptr || !data || !size || num_alloc < 0) {
    return RhiResult::invalid_usage;
  }
  if (num_alloc == 0) {
    return RhiResult::success;
  }

  std::vector<DeviceAllocationUnique> stagings;
  stagings.reserve(num_alloc);
  for (int i = 0; i < num_alloc; i++) {
    if (device_ptr[i].device != this || !data[i]) {
      return RhiResult::invalid_usage;
    }
    auto [staging, res] = allocate_memory_unique(
        {size[i], /*host_write=*/true, /*host_read=*/false,
         /*export_sharing=*/false, AllocUsage::Upload});
    if (res != RhiResult::success) {
      return res;
    }

    void *mapped{nullptr};
    res = map(*staging, &mapped, error);
    if (res != RhiResult::success) {
      return res;
    }
    std::memcpy(mapped, data[i], size[i]);
    unmap(*staging);
    stagings.push_back(std::move(staging));
  }

  Stream *stream = get_compute_stream();
  auto cmdlist = create_command_list_checked(*stream, "Recording Vulkan upload");
  for (int i = 0; i < num_alloc; i++) {
    cmdlist->buffer_copy(device_ptr[i], stagings[i]->get_ptr(0), size[i]);
  }
  stream->submit_synced(cmdlist.get());
  return RhiResult::success;
} catch (const BackendRuntimeError &failure) {
  if (error)
    *error = std::current_exception();
  return log_rhi_failure(failure);
} catch (const std::bad_alloc &) {
  return RhiResult::out_of_memory;
} catch (...) {
  if (error)
    *error = std::current_exception();
  return RhiResult::error;
}

RhiResult VulkanDevice::readback_data(
    DevicePtr *device_ptr,
    void **data,
    size_t *size,
    int num_alloc,
    const std::vector<StreamSemaphore> &wait_sema) noexcept {
  return readback_data(device_ptr, data, size, num_alloc, wait_sema, nullptr);
}

RhiResult VulkanDevice::readback_data(
    DevicePtr *device_ptr,
    void **data,
    size_t *size,
    int num_alloc,
    const std::vector<StreamSemaphore> &wait_sema,
    std::exception_ptr *error) noexcept try {
  if (!device_ptr || !data || !size || num_alloc < 0) {
    return RhiResult::invalid_usage;
  }
  if (num_alloc == 0) {
    return RhiResult::success;
  }

  Stream *stream = get_compute_stream();
  auto cmdlist = create_command_list_checked(*stream, "Recording Vulkan readback");

  std::vector<DeviceAllocationUnique> stagings;
  stagings.reserve(num_alloc);
  for (int i = 0; i < num_alloc; i++) {
    if (device_ptr[i].device != this || !data[i]) {
      return RhiResult::invalid_usage;
    }
    auto [staging, alloc_res] = allocate_memory_unique(
        {size[i], /*host_write=*/false, /*host_read=*/true,
         /*export_sharing=*/false, AllocUsage::None});
    if (alloc_res != RhiResult::success) {
      return alloc_res;
    }

    cmdlist->buffer_copy(staging->get_ptr(0), device_ptr[i], size[i]);
    stagings.push_back(std::move(staging));
  }
  stream->submit_synced(cmdlist.get(), wait_sema);

  for (int i = 0; i < num_alloc; i++) {
    void *mapped{nullptr};
    auto res = map(*stagings[i], &mapped, error);
    if (res != RhiResult::success) {
      return res;
    }
    std::memcpy(data[i], mapped, size[i]);
    unmap(*stagings[i]);
  }
  return RhiResult::success;
} catch (const BackendRuntimeError &failure) {
  if (error)
    *error = std::current_exception();
  return log_rhi_failure(failure);
} catch (const std::bad_alloc &) {
  return RhiResult::out_of_memory;
} catch (...) {
  if (error)
    *error = std::current_exception();
  return RhiResult::error;
}

void VulkanDevice::memcpy_internal(DevicePtr dst,
                                   DevicePtr src,
                                   uint64_t size) {
  // Compute queues are guaranteed to support transfer commands. A dedicated
  // transfer family would also require queue-family ownership transitions and
  // a measured copy/compute overlap policy; keep small internal copies on the
  // existing externally synchronized compute queue until such a workload is
  // demonstrated.
  Stream *stream = get_compute_stream();
  auto cmd = create_command_list_checked(*stream, "recording a device copy");
  cmd->buffer_copy(dst, src, size);
  stream->submit_synced(cmd.get());
}

uint32_t VulkanDevice::created_compute_queue_count() const noexcept {
  return static_cast<uint32_t>(additional_compute_queues_.size()) + 1;
}

const VulkanDevice::ExecutionQueuePool &VulkanDevice::execution_queue_pool(
    VulkanExecutionQueueKind kind) const {
  if (kind != VulkanExecutionQueueKind::compute &&
      kind != VulkanExecutionQueueKind::graphics)
    throw std::invalid_argument("Invalid Vulkan execution queue kind");
  return kind == VulkanExecutionQueueKind::graphics &&
                 graphics_queue_family_index_ != compute_queue_family_index_
             ? additional_graphics_queues_ : additional_compute_queues_;
}

VulkanDevice::ExecutionQueuePool &VulkanDevice::execution_queue_pool(
    VulkanExecutionQueueKind kind) {
  return const_cast<ExecutionQueuePool &>(
      static_cast<const VulkanDevice &>(*this).execution_queue_pool(kind));
}

uint32_t VulkanDevice::created_execution_queue_count(
    VulkanExecutionQueueKind kind) const {
  return static_cast<uint32_t>(execution_queue_pool(kind).size()) + 1;
}

uint32_t VulkanDevice::execution_queue_family_index(
    VulkanExecutionQueueKind kind) const {
  (void)execution_queue_pool(kind);
  return kind == VulkanExecutionQueueKind::graphics
             ? graphics_queue_family_index_ : compute_queue_family_index_;
}

VkQueue VulkanDevice::execution_queue_at(VulkanExecutionQueueKind kind,
                                        uint32_t index) const {
  const auto &pool = execution_queue_pool(kind);
  if (index > pool.size())
    throw std::out_of_range("Vulkan execution queue was not created by this owner");
  return index ? pool[index - 1]->queue
               : (kind == VulkanExecutionQueueKind::graphics ? graphics_queue_ : compute_queue_);
}

std::unique_ptr<VulkanStream> VulkanDevice::create_execution_stream(
    VulkanExecutionQueueKind kind, uint32_t index) {
  throw_if_backend_submission_disallowed("create Vulkan execution stream");
  const auto family = execution_queue_family_index(kind);
  const VkQueueFlags required = VK_QUEUE_COMPUTE_BIT |
      (kind == VulkanExecutionQueueKind::graphics ? VK_QUEUE_GRAPHICS_BIT : 0);
  if ((queue_family_flags(family) & required) != required)
    throw std::invalid_argument("Vulkan execution queue family lacks requested capabilities");
  return std::make_unique<VulkanStream>(*this, execution_queue_at(kind, index), family);
}

VkQueueFlags VulkanDevice::queue_family_flags(uint32_t family) const {
  uint32_t count = 0;
  device_.instance_functions().vkGetPhysicalDeviceQueueFamilyProperties(
      physical_device_, &count, nullptr);
  std::vector<VkQueueFamilyProperties> properties(count);
  device_.instance_functions().vkGetPhysicalDeviceQueueFamilyProperties(
      physical_device_, &count, properties.data());
  return family < count ? properties[family].queueFlags : 0;
}

VkQueue VulkanDevice::compute_queue_at(uint32_t index) const {
  if (index >= created_compute_queue_count())
    throw std::out_of_range("Vulkan compute queue was not created by this owner");
  return index == 0 ? compute_queue_ : additional_compute_queues_[index - 1]->queue;
}

std::unique_ptr<VulkanStream> VulkanDevice::create_compute_stream(uint32_t index) {
  throw_if_backend_submission_disallowed("create Vulkan compute stream");
  return std::make_unique<VulkanStream>(*this, compute_queue_at(index),
                                         compute_queue_family_index_);
}

Stream *VulkanDevice::get_compute_stream() {
  const auto streams = compute_streams_;
  const auto thread_id = std::this_thread::get_id();
  VulkanStream *result = nullptr;
  bool inserted = false;
  {
    std::lock_guard<std::mutex> lock(streams->map_mutex);
    auto iter = streams->map.find(thread_id);
    if (iter == streams->map.end()) {
      auto stream = std::make_unique<VulkanStream>(
          *this, compute_queue_, compute_queue_family_index_);
      result = stream.get();
      streams->map.emplace(thread_id, std::move(stream));
      inserted = true;
    } else {
      result = iter->second.get();
    }
  }
  if (inserted) {
    streams->register_thread_exit(streams, thread_id);
  }
  return result;
}

uint32_t VulkanDevice::queue_timestamp_valid_bits(
    uint32_t queue_family_index) const {
  uint32_t count = 0;
  device_.instance_functions().vkGetPhysicalDeviceQueueFamilyProperties(
      physical_device_, &count, nullptr);
  if (queue_family_index >= count) {
    return 0;
  }
  std::vector<VkQueueFamilyProperties> properties(count);
  device_.instance_functions().vkGetPhysicalDeviceQueueFamilyProperties(
      physical_device_, &count, properties.data());
  return properties[queue_family_index].timestampValidBits;
}

namespace {
constexpr uint32_t kProfilerQueriesPerPool = 128;
}

void VulkanCommandList::begin_profiler_scope(const std::string &kernel_name) {
  const uint32_t bits = stream_->timestamp_valid_bits();
  TI_ERROR_IF(bits == 0 || bits > 64, "Vulkan queue lacks usable timestamps");
  VulkanProfilerSampler scope{kernel_name, nullptr, nullptr, 0, bits};
  // Only reuse disjoint slots in this recording. A replay or another queue
  // must never reset a pool whose earlier timestamps still have a reader.
  if (profiler_scopes_.empty() && !completed_profiler_samplers_.empty()) {
    const auto &last = completed_profiler_samplers_.back();
    if (last.first_query + 2 < kProfilerQueriesPerPool) {
      scope.query_pool = last.query_pool;
      scope.first_query = last.first_query + 2;
    }
  }
  if (!scope.query_pool) {
    scope.query_pool = vkapi::create_query_pool(ti_device_->vk_device(),
                                                 kProfilerQueriesPerPool);
    buffer_->refs.push_back(scope.query_pool);
    buffer_->device.functions().vkCmdResetQueryPool(
        buffer_->buffer, scope.query_pool->query_pool, 0, kProfilerQueriesPerPool);
  }
  profiler_scopes_.push_back(std::move(scope));
  const auto &active = profiler_scopes_.back();
  buffer_->device.functions().vkCmdWriteTimestamp(
      buffer_->buffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
      active.query_pool->query_pool, active.first_query);
}

void VulkanCommandList::end_profiler_scope() {
  RHI_ASSERT(!profiler_scopes_.empty() &&
             "Profiler scope ended without a matching begin");
  auto &active = profiler_scopes_.back();
  buffer_->device.functions().vkCmdWriteTimestamp(
      buffer_->buffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
      active.query_pool->query_pool, active.first_query + 1);
  ti_device_->profiler_reserve_samplers(1);
  ++profiler_sampler_reservations_;
  completed_profiler_samplers_.push_back(std::move(active));
  profiler_scopes_.pop_back();
}

void VulkanCommandList::write_runtime_timestamp(
    const vkapi::IVkQueryPool &query_pool,
    std::uint32_t query,
    VkPipelineStageFlagBits stage,
    bool reset) {
  TI_ERROR_IF(!query_pool, "Vulkan runtime timestamp query pool is null");
  if (reset) {
    buffer_->device.functions().vkCmdResetQueryPool(
        buffer_->buffer, query_pool->query_pool, 0, 2);
  }
  buffer_->device.functions().vkCmdWriteTimestamp(
      buffer_->buffer, stage, query_pool->query_pool, query);
  buffer_->refs.push_back(query_pool);
}

std::vector<VulkanProfilerSampler>
VulkanCommandList::take_completed_profiler_samplers() {
  // Keep the device-level reservations: they become owned by the submitted
  // samplers and are released when their results are collected.
  profiler_sampler_reservations_ = 0;
  return std::move(completed_profiler_samplers_);
}

void VulkanDevice::profiler_collect_samplers(
    std::vector<VulkanProfilerSampler> samplers) {
  if (samplers.empty()) {
    return;
  }

  std::vector<std::pair<std::string, double>> records;
  ProfilerSamplerReservation reservation(*this, samplers.size());
  records.reserve(samplers.size());
  uint64_t ticks[kProfilerQueriesPerPool];
  for (size_t i = 0; i < samplers.size();) {
    const auto &first = samplers[i];
    uint32_t count = 1;
    while (i + count < samplers.size() &&
           samplers[i + count].query_pool == first.query_pool &&
           samplers[i + count].first_query == first.first_query + count * 2) {
      ++count;
    }
    const VkResult result = vk_device().functions().vkGetQueryPoolResults(
        vk_device(), first.query_pool->query_pool, first.first_query, count * 2,
        sizeof(ticks), ticks, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
    if (result != VK_SUCCESS) {
      raise_vk_error(result, "vkGetQueryPoolResults",
                     "Failed to get Vulkan profiler query results");
    }
    const double period = vk_device_properties_.limits.timestampPeriod;
    for (uint32_t j = 0; j < count; ++j) {
      const auto elapsed = timestamp_delta(ticks[2 * j], ticks[2 * j + 1],
                                           first.valid_bits);
      records.emplace_back(std::move(samplers[i + j].kernel_name),
                           elapsed * period / 1e6);
    }
    i += count;
  }

  {
    std::lock_guard<std::mutex> lock(profiler_mutex_);
    TI_ASSERT(profiler_pending_sampler_count_ >= samplers.size());
    profiler_pending_sampler_count_ -= samplers.size();
    reservation.transfer();
    sampled_records_.insert(sampled_records_.end(),
                            std::make_move_iterator(records.begin()),
                            std::make_move_iterator(records.end()));
  }
}

void VulkanDevice::profiler_sync_fences(
    const std::vector<vkapi::IVkFence> &fences) {
  if (fences.empty()) {
    return;
  }

  std::vector<VulkanProfilerSampler> completed_samplers;
  {
    std::lock_guard<std::mutex> lock(profiler_mutex_);
    std::vector<VulkanProfilerSampler> still_pending;
    still_pending.reserve(samplers_.size());
    completed_samplers.reserve(samplers_.size());
    for (auto &sampler : samplers_) {
      bool completed = std::find(fences.begin(), fences.end(), sampler.fence) !=
                       fences.end();
      if (completed) {
        completed_samplers.push_back(std::move(sampler));
      } else {
        still_pending.push_back(std::move(sampler));
      }
    }
    samplers_ = std::move(still_pending);
  }
  profiler_collect_samplers(std::move(completed_samplers));
}

void VulkanDevice::profiler_sync() {
  std::vector<VulkanProfilerSampler> samplers;
  {
    std::lock_guard<std::mutex> lock(profiler_mutex_);
    samplers.swap(samplers_);
  }

  std::vector<vkapi::IVkFence> fences;
  ProfilerSamplerReservation reservation(*this, samplers.size());
  fences.reserve(samplers.size());
  for (const auto &sampler : samplers) {
    TI_ASSERT(sampler.fence != nullptr);
    if (std::find(fences.begin(), fences.end(), sampler.fence) ==
        fences.end()) {
      fences.push_back(sampler.fence);
    }
  }
  for (const auto &fence : fences) {
    std::lock_guard<std::mutex> lock(fence->mutex);
    VkResult result = VK_SUCCESS;
    {
      ScopedBackendWaitTelemetry wait_scope(&backend_wait_telemetry_);
      result = fence->device.functions().vkWaitForFences(
          fence->device, /*fenceCount=*/1, &fence->fence, VK_TRUE, UINT64_MAX);
    }
    if (result != VK_SUCCESS) {
      raise_vk_error(result, "vkWaitForFences",
                     "Failed to wait for a Vulkan profiler fence");
    }
  }

  reservation.transfer();
  profiler_collect_samplers(std::move(samplers));
}

std::vector<std::pair<std::string, double>>
VulkanDevice::profiler_flush_sampled_time() {
  std::vector<std::pair<std::string, double>> records;
  {
    std::lock_guard<std::mutex> lock(profiler_mutex_);
    records.swap(sampled_records_);
  }
  return records;
}

Stream *VulkanDevice::get_graphics_stream() {
  const auto streams = graphics_streams_;
  const auto thread_id = std::this_thread::get_id();
  VulkanStream *result = nullptr;
  bool inserted = false;
  {
    std::lock_guard<std::mutex> lock(streams->map_mutex);
    auto iter = streams->map.find(thread_id);
    if (iter == streams->map.end()) {
      auto stream = std::make_unique<VulkanStream>(
          *this, graphics_queue_, graphics_queue_family_index_);
      result = stream.get();
      streams->map.emplace(thread_id, std::move(stream));
      inserted = true;
    } else {
      result = iter->second.get();
    }
  }
  if (inserted) {
    streams->register_thread_exit(streams, thread_id);
  }
  return result;
}

void VulkanDevice::wait_idle() {
  std::scoped_lock lock(compute_streams_->map_mutex,
                        graphics_streams_->map_mutex);
  for (auto &entry : compute_streams_->map) {
    entry.second->command_sync();
  }
  for (auto &entry : graphics_streams_->map) {
    entry.second->command_sync();
  }
}

std::pair<size_t, size_t> VulkanDevice::debug_stream_cache_counts() {
  std::scoped_lock lock(compute_streams_->map_mutex,
                        graphics_streams_->map_mutex);
  return {compute_streams_->map.size(), graphics_streams_->map.size()};
}

std::unique_lock<std::mutex> VulkanDevice::acquire_queue_lock(VkQueue queue) {
  TI_ASSERT(queue != VK_NULL_HANDLE);
  // Compute and graphics can alias queue index 0. Resolve compute first so
  // aliased handles share one mutex and one telemetry source while distinct
  // queues remain independent.
  if (queue == compute_queue_) {
    return compute_queue_lock_telemetry_.acquire(compute_queue_mutex_);
  }
  if (const auto found = additional_queue_states_.find(queue);
      found != additional_queue_states_.end())
    return found->second->telemetry.acquire(found->second->mutex);
  TI_ASSERT(queue == graphics_queue_);
  return graphics_queue_lock_telemetry_.acquire(graphics_queue_mutex_);
}

std::weak_ptr<vkapi::DeviceObjVkFence> &VulkanDevice::queue_tail_fence_locked(
    VkQueue queue) {
  // Match acquire_queue_lock(): aliased compute/graphics queues share a tail.
  if (queue == compute_queue_) {
    return compute_queue_tail_fence_;
  }
  if (const auto found = additional_queue_states_.find(queue);
      found != additional_queue_states_.end())
    return found->second->tail_fence;
  TI_ASSERT(queue == graphics_queue_);
  return graphics_queue_tail_fence_;
}

VulkanRuntimeTelemetrySnapshot VulkanDevice::runtime_telemetry_snapshot()
    const noexcept {
  const auto compute = compute_queue_lock_telemetry_.snapshot();
  const auto graphics = graphics_queue_lock_telemetry_.snapshot();
  return {
      backend_wait_telemetry_.snapshot(),
      {
          compute.sampled_acquisitions + graphics.sampled_acquisitions,
          compute.contended_acquisitions + graphics.contended_acquisitions,
          compute.sampled_wait_ns + graphics.sampled_wait_ns,
      },
  };
}

void VulkanCommandList::set_raster_viewport_and_scissor(int x0,
                                                         int y0,
                                                         int x1,
                                                         int y1) {
  RHI_ASSERT(x0 >= 0 && y0 >= 0 && x1 > x0 && y1 > y0);
  viewport_x_ = x0;
  viewport_y_ = y0;
  viewport_width_ = static_cast<uint32_t>(x1 - x0);
  viewport_height_ = static_cast<uint32_t>(y1 - y0);
  if (current_pipeline_ != nullptr && current_pipeline_->is_graphics()) {
    apply_raster_viewport_and_scissor();
  }
}

void VulkanCommandList::apply_raster_viewport_and_scissor() {
  VkViewport viewport{};
  viewport.x = static_cast<float>(viewport_x_);
  viewport.y = static_cast<float>(viewport_y_);
  viewport.width = static_cast<float>(viewport_width_);
  viewport.height = static_cast<float>(viewport_height_);
  viewport.minDepth = 0.0f;
  viewport.maxDepth = 1.0f;
  VkRect2D scissor{/*offset=*/{viewport_x_, viewport_y_},
                   /*extent=*/{viewport_width_, viewport_height_}};
  buffer_->device.functions().vkCmdSetViewport(buffer_->buffer, 0, 1,
                                               &viewport);
  buffer_->device.functions().vkCmdSetScissor(buffer_->buffer, 0, 1, &scissor);
}

void VulkanDevice::raise_vk_error(VkResult result,
                                  const char *operation,
                                  const char *context) const {
  auto error = vkapi::result_error(result, operation, context);
  report_backend_error(error);
  throw error;
}

VulkanQueueSubmissionSnapshot
VulkanDevice::queue_submission_snapshot() const noexcept {
  return {
      queue_submit_calls_.load(std::memory_order_relaxed),
      submitted_command_buffers_.load(std::memory_order_relaxed),
      batched_queue_submit_calls_.load(std::memory_order_relaxed),
      batched_command_buffers_.load(std::memory_order_relaxed),
  };
}

bool VulkanStreamSemaphoreObject::is_ready() const {
  if (!fence_ref) {
    return false;
  }
  if (fault_reporter_) {
    fault_reporter_->throw_if_submission_disallowed("Vulkan fence query");
  }
  std::lock_guard<std::mutex> lock(fence_ref->mutex);
  VkResult res = fence_ref->device.functions().vkGetFenceStatus(
      fence_ref->device, fence_ref->fence);
  if (res == VK_SUCCESS) {
    return true;
  }
  if (res == VK_NOT_READY) {
    return false;
  }
  auto error = vkapi::result_error(res, "vkGetFenceStatus",
                                   "Failed to query Vulkan fence status");
  if (fault_reporter_) {
    fault_reporter_->report_backend_error(error, 0);
  }
  throw error;
}

bool VulkanStreamSemaphoreObject::wait() const {
  if (!fence_ref) {
    return false;
  }
  if (fault_reporter_) {
    fault_reporter_->throw_if_submission_disallowed("Vulkan fence wait");
  }
  // Wait and query are read-only host operations. Our fences are never reset
  // in place and fence_ref retains this handle throughout the call. Taking
  // the query mutex here would stall queue retirement and new submissions.
  VkResult result = VK_SUCCESS;
  {
    ScopedBackendWaitTelemetry wait_scope(wait_telemetry_);
    result = fence_ref->device.functions().vkWaitForFences(
        fence_ref->device, /*fenceCount=*/1, &fence_ref->fence, VK_TRUE,
        UINT64_MAX);
  }
  if (result != VK_SUCCESS) {
    auto error = vkapi::result_error(result, "vkWaitForFences",
                                     "Failed to wait for Vulkan fence");
    if (fault_reporter_) {
      fault_reporter_->report_backend_error(error, 0);
    }
    throw error;
  }
  return true;
}

RhiResult VulkanStream::new_command_list(CommandList **out_cmdlist) noexcept
    try {
  *out_cmdlist = nullptr;
  *out_cmdlist = begin_commands(VK_COMMAND_BUFFER_LEVEL_PRIMARY).release();
  return RhiResult::success;
} catch (const BackendRuntimeError &error) {
  return log_rhi_failure(error);
} catch (const std::bad_alloc &) {
  return RhiResult::out_of_memory;
}

std::unique_ptr<VulkanCommandList> VulkanStream::begin_commands(
    VkCommandBufferLevel level) try {
  auto buffer = vkapi::allocate_command_buffer(command_pool_, level);
  return std::make_unique<VulkanCommandList>(&device_, this, std::move(buffer));
} catch (const BackendRuntimeError &error) {
  device_.report_backend_error(error);
  throw;
}

std::unique_ptr<CommandList> VulkanStream::new_secondary_command_list() {
  return begin_commands(VK_COMMAND_BUFFER_LEVEL_SECONDARY);
}

void VulkanStream::retire_completed_cmdbuffers() {
  if (submitted_cmdbuffers_.empty()) {
    return;
  }
  std::vector<vkapi::IVkFence> completed_fences;
  completed_fences.reserve(submitted_cmdbuffers_.size());
  std::vector<unsigned char> completed(submitted_cmdbuffers_.size(), 0);
  // Finish all allocation and fallible fence queries before moving an owner.
  // A later query failure must not destroy earlier still-pending records.
  for (std::size_t i = 0; i < submitted_cmdbuffers_.size(); ++i) {
    const auto &tracked = submitted_cmdbuffers_[i];
    std::lock_guard<std::mutex> lock(tracked.fence->mutex);
    VkResult res = tracked.fence->device.functions().vkGetFenceStatus(
        tracked.fence->device, tracked.fence->fence);
    if (res == VK_SUCCESS) {
      completed_fences.push_back(tracked.fence);
      completed[i] = 1;
      continue;
    }
    if (res == VK_NOT_READY) {
      continue;
    }
    device_.raise_vk_error(res, "vkGetFenceStatus",
                           "Failed to retire a Vulkan command buffer");
  }
  static_assert(std::is_nothrow_move_assignable_v<TrackedCmdbuf>);
  std::size_t retained = 0;
  for (std::size_t i = 0; i < submitted_cmdbuffers_.size(); ++i) {
    if (!completed[i]) {
      if (retained != i)
        submitted_cmdbuffers_[retained] = std::move(submitted_cmdbuffers_[i]);
      ++retained;
    }
  }
  submitted_cmdbuffers_.erase(submitted_cmdbuffers_.begin() + retained,
                            submitted_cmdbuffers_.end());
  // Profiler samplers are tracked separately from command buffers. If an
  // already-complete submission is retired here, command_sync() can no longer
  // discover its fence, so collect its query results before dropping that
  // ownership edge.
  device_.profiler_sync_fences(completed_fences);
}
void VulkanStream::apply_in_flight_backpressure() {
  if (submitted_cmdbuffers_.size() <
      kVulkanMaxInFlightCommandBuffersPerStream) {
    return;
  }

  // A producer can otherwise enqueue faster than the device completes work
  // forever, retaining one command buffer, fence, semaphore and resource set
  // per submission. Waiting for only the oldest fence keeps normal async
  // execution unchanged while bounding that host-side backlog.
  const auto &oldest_fence = submitted_cmdbuffers_.front().fence;
  VkResult result = VK_SUCCESS;
  {
    std::lock_guard<std::mutex> lock(oldest_fence->mutex);
    ScopedBackendWaitTelemetry wait_scope(device_.backend_wait_telemetry());
    result = oldest_fence->device.functions().vkWaitForFences(
        oldest_fence->device, /*fenceCount=*/1, &oldest_fence->fence, VK_TRUE,
        UINT64_MAX);
  }
  if (result != VK_SUCCESS) {
    device_.raise_vk_error(
        result, "vkWaitForFences",
        "Failed to apply Vulkan in-flight submission backpressure");
  }
  retire_completed_cmdbuffers();
  TI_ASSERT(submitted_cmdbuffers_.size() <
            kVulkanMaxInFlightCommandBuffersPerStream);
}

StreamSemaphore VulkanStream::submit(
    CommandList *cmdlist_,
    const std::vector<StreamSemaphore> &wait_semaphores) {
  return submit_with_semaphores(cmdlist_, wait_semaphores, {});
}

StreamSemaphore VulkanStream::submit_with_semaphores(
    CommandList *cmdlist_,
    const std::vector<StreamSemaphore> &wait_semaphores,
    const std::vector<StreamSemaphore> &signal_semaphores) {
  device_.throw_if_backend_submission_disallowed("Vulkan queue submit");
  std::lock_guard<std::mutex> submission_lock(submission_mutex_);
  VulkanCommandList *cmdlist = static_cast<VulkanCommandList *>(cmdlist_);
  vkapi::IVkCommandBuffer buffer;
  std::vector<VulkanProfilerSampler> profiler_samplers;
  if (cmdlist) {
    buffer = cmdlist->finalize();
    profiler_samplers = cmdlist->take_completed_profiler_samplers();
  } else {
    // Preserve the existing barrier and queue submission shape, but record
    // the resource-free command buffer only once for this stream. Vulkan
    // command lists use SIMULTANEOUS_USE, so overlapping submissions need
    // neither a slot scan nor a host wait before reusing these commands.
    if (!dependency_commands_) {
      auto dependency = begin_commands(VK_COMMAND_BUFFER_LEVEL_PRIMARY);
      dependency->memory_barrier();
      dependency_commands_ = dependency->finalize();
    }
    buffer = dependency_commands_;
  }
  ProfilerSamplerReservation profiler_reservation(device_,
                                                 profiler_samplers.size());

  VkSubmitInfo submit_info{};
  submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  submit_info.commandBufferCount = 1;
  submit_info.pCommandBuffers = &buffer->buffer;

  std::vector<VkSemaphore> vk_wait_semaphores;
  std::vector<VkPipelineStageFlags> vk_wait_stages;
  std::vector<vkapi::IDeviceObj> submit_refs;
  std::vector<std::shared_ptr<VulkanTimelinePoint>> timeline_refs;
  std::vector<std::uint64_t> wait_values;
  std::vector<std::uint64_t> signal_values;

  for (const StreamSemaphore &sema_ : wait_semaphores) {
    if (auto point = std::dynamic_pointer_cast<VulkanTimelinePoint>(sema_)) {
      const auto &state = *point->state_;
      const auto highest = state.highest_enqueued.load(std::memory_order_acquire);
      if (state.device != device_.vk_device() || !state.semaphore ||
          point->value() > highest || highest - point->value() > state.max_difference)
        throw std::invalid_argument("Vulkan dependency is foreign, retired, or not enqueued");
      const auto prior = std::find(vk_wait_semaphores.begin(), vk_wait_semaphores.end(),
                                   state.semaphore->semaphore);
      if (prior != vk_wait_semaphores.end()) {
        const auto index = std::distance(vk_wait_semaphores.begin(), prior);
        wait_values[index] = std::max(wait_values[index], point->value());
        timeline_refs.push_back(std::move(point));
        continue;
      }
      vk_wait_semaphores.push_back(state.semaphore->semaphore);
      wait_values.push_back(point->value());
      timeline_refs.push_back(std::move(point));
    } else {
      auto sema = std::dynamic_pointer_cast<VulkanStreamSemaphoreObject>(sema_);
      if (!sema || !sema->vkapi_ref || sema->vkapi_ref->device != device_.vk_device())
        throw std::invalid_argument("Vulkan submission received an invalid wait semaphore");
      vk_wait_semaphores.push_back(sema->vkapi_ref->semaphore);
      wait_values.push_back(0);
      submit_refs.push_back(sema->vkapi_ref);
    }
    vk_wait_stages.push_back(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
  }

  submit_info.pWaitSemaphores = vk_wait_semaphores.data();
  submit_info.waitSemaphoreCount = vk_wait_semaphores.size();
  submit_info.pWaitDstStageMask = vk_wait_stages.data();

  auto semaphore = vkapi::create_semaphore(device_.vk_device(), 0);
  submit_refs.push_back(semaphore);

  std::vector<VkSemaphore> vk_signal_semaphores;
  vk_signal_semaphores.reserve(signal_semaphores.size() + 1);
  vk_signal_semaphores.push_back(semaphore->semaphore);
  signal_values.push_back(0);
  for (const StreamSemaphore &sema_ : signal_semaphores) {
    auto sema = std::dynamic_pointer_cast<VulkanStreamSemaphoreObject>(sema_);
    TI_ERROR_IF(!sema || !sema->vkapi_ref ||
                    sema->vkapi_ref->device != device_.vk_device(),
                "Vulkan submission received an invalid signal semaphore");
    vk_signal_semaphores.push_back(sema->vkapi_ref->semaphore);
    submit_refs.push_back(sema->vkapi_ref);
    signal_values.push_back(0);
  }
  std::shared_ptr<VulkanTimelinePoint> prefix;
  if (device_.vk_caps().timeline_semaphore) {
    if (!timeline_)
      timeline_ = device_.create_execution_timeline();
    if (timeline_reserved_ == UINT64_MAX)
      throw std::overflow_error("Vulkan stream timeline counter exhausted");
    const auto value = timeline_reserved_ + 1;
    if (value - timeline_completed_ > timeline_->max_difference) {
      timeline_completed_ = timeline_->completed();
      if (value - timeline_completed_ > timeline_->max_difference)
        throw std::overflow_error("Vulkan stream exceeds device timeline value-difference limit");
    }
    prefix.reset(new VulkanTimelinePoint(timeline_, value));
    vk_signal_semaphores.push_back(timeline_->semaphore->semaphore);
    signal_values.push_back(value);
    timeline_refs.push_back(prefix);
  }
  VkTimelineSemaphoreSubmitInfo timeline_info{
      VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
  if (!timeline_refs.empty()) {
    timeline_info.waitSemaphoreValueCount = static_cast<uint32_t>(wait_values.size());
    timeline_info.pWaitSemaphoreValues = wait_values.data();
    timeline_info.signalSemaphoreValueCount = static_cast<uint32_t>(signal_values.size());
    timeline_info.pSignalSemaphoreValues = signal_values.data();
    submit_info.pNext = &timeline_info;
  }
  submit_info.signalSemaphoreCount =
      static_cast<uint32_t>(vk_signal_semaphores.size());
  submit_info.pSignalSemaphores = vk_signal_semaphores.data();

  if (submission_batch_depth_ != 0) {
    if (!submission_batch_fence_) {
      submission_batch_fence_ = vkapi::create_fence(device_.vk_device(), 0);
    }
    auto completion = std::make_shared<VulkanStreamSemaphoreObject>(
        device_.backend_fault_reporter(), semaphore,
        submission_batch_fence_, device_.backend_wait_telemetry(), prefix);
    pending_batch_submissions_.push_back(
        PendingBatchSubmission{
            buffer,
            std::move(vk_wait_semaphores),
            std::move(vk_wait_stages),
            std::move(vk_signal_semaphores),
            std::move(submit_refs),
            std::move(profiler_samplers),
            std::move(wait_values),
            std::move(signal_values),
            std::move(timeline_refs), prefix});
    profiler_reservation.transfer();
    if (prefix)
      timeline_reserved_ = prefix->value();
    submission_batch_completion_ = completion;
    return completion;
  }

  auto fence = vkapi::create_fence(device_.vk_device(), 0);
  auto completion = std::make_shared<VulkanStreamSemaphoreObject>(
      device_.backend_fault_reporter(), semaphore, fence,
      device_.backend_wait_telemetry(), prefix);

  // Resource tracking, check previously submitted commands
  retire_completed_cmdbuffers();
  apply_in_flight_backpressure();

  // No host allocation may follow an accepted queue submit: the completion
  // has not yet reached its caller, and the queue tail is only a weak pointer.
  TrackedCmdbuf tracked{fence, {buffer}, std::move(submit_refs),
                        std::move(timeline_refs)};
  static_assert(std::is_nothrow_move_constructible_v<TrackedCmdbuf>);
  submitted_cmdbuffers_.reserve(kVulkanMaxInFlightCommandBuffersPerStream);
  // Keep the profiler capacity reservation exclusive until publication. Empty
  // profiling submissions do not acquire the profiler mutex.
  std::unique_lock<std::mutex> profiler_lock(device_.profiler_mutex_,
                                            std::defer_lock);
  if (!profiler_samplers.empty()) {
    profiler_lock.lock();
    reserve_profiler_publication(device_.samplers_, profiler_samplers.size());
  }

  VkResult submit_result = VK_SUCCESS;
  {
    auto queue_lock = device_.acquire_queue_lock(queue_);
    auto &tail_fence = device_.queue_tail_fence_locked(queue_);
    submit_result = device_.vk_device().functions().vkQueueSubmit(
        queue_, /*submitCount=*/1, &submit_info,
        /*fence=*/fence->fence);
    if (submit_result == VK_SUCCESS) {
      tail_fence = fence;
    } else {
      tail_fence.reset();
    }
  }
  if (submit_result != VK_SUCCESS) {
    if (profiler_lock.owns_lock())
      profiler_lock.unlock();
    device_.raise_vk_error(submit_result, "vkQueueSubmit",
                           "Vulkan queue submission failed");
  }
  if (prefix) {
    timeline_reserved_ = prefix->value();
    timeline_->highest_enqueued.store(prefix->value(), std::memory_order_release);
  }
  device_.queue_submit_calls_.fetch_add(1, std::memory_order_relaxed);
  device_.submitted_command_buffers_.fetch_add(
      1, std::memory_order_relaxed);
  submitted_cmdbuffers_.push_back(std::move(tracked));
  for (auto &sampler : profiler_samplers) {
    sampler.fence = fence;
  }
  if (!profiler_samplers.empty()) {
    device_.samplers_.insert(device_.samplers_.end(),
                            std::make_move_iterator(profiler_samplers.begin()),
                            std::make_move_iterator(profiler_samplers.end()));
  }
  profiler_reservation.transfer();
  return completion;
}

StreamSemaphore VulkanStream::submit_dependency(
    const std::vector<StreamSemaphore> &wait_semaphores) {
  // Use immutable bridge commands, not a new command list per dependency.
  return submit_with_semaphores(nullptr, wait_semaphores, {});
}

void VulkanStream::begin_submission_batch() {
  device_.throw_if_backend_submission_disallowed(
      "Vulkan submission batch begin");
  std::lock_guard<std::mutex> submission_lock(submission_mutex_);
  if (submission_batch_depth_++ == 0) {
    TI_ASSERT(pending_batch_submissions_.empty());
    submission_batch_fence_.reset();
    submission_batch_completion_.reset();
  }
}

StreamSemaphore VulkanStream::end_submission_batch() {
  device_.throw_if_backend_submission_disallowed(
      "Vulkan submission batch end");
  std::lock_guard<std::mutex> submission_lock(submission_mutex_);
  TI_ERROR_IF(submission_batch_depth_ == 0,
              "Vulkan submission batch is not active");
  if (--submission_batch_depth_ != 0) {
    return nullptr;
  }
  return flush_submission_batch_locked();
}

StreamSemaphore VulkanStream::flush_submission_batch() {
  device_.throw_if_backend_submission_disallowed(
      "Vulkan submission batch flush");
  std::lock_guard<std::mutex> submission_lock(submission_mutex_);
  return flush_submission_batch_locked();
}

bool VulkanStream::is_last_submission(const StreamSemaphore &completion) {
  if (!completion) {
    return false;
  }
  const auto &token =
      static_cast<const VulkanStreamSemaphoreObject &>(*completion);
  auto queue_lock = device_.acquire_queue_lock(queue_);
  return token.fence_ref &&
         device_.queue_tail_fence_locked(queue_).lock() == token.fence_ref;
}

StreamSemaphore VulkanStream::flush_submission_batch_locked() {
  if (pending_batch_submissions_.empty()) {
    submission_batch_fence_.reset();
    return std::exchange(submission_batch_completion_, nullptr);
  }

  std::vector<VkSubmitInfo> submit_infos(
      pending_batch_submissions_.size());
  std::vector<VkTimelineSemaphoreSubmitInfo> timeline_infos(submit_infos.size());
  for (std::size_t i = 0; i < pending_batch_submissions_.size(); ++i) {
    auto &pending = pending_batch_submissions_[i];
    auto &info = submit_infos[i];
    info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    info.commandBufferCount = 1;
    info.pCommandBuffers = &pending.buffer->buffer;
    info.waitSemaphoreCount =
        static_cast<std::uint32_t>(pending.wait_semaphores.size());
    info.pWaitSemaphores = pending.wait_semaphores.data();
    info.pWaitDstStageMask = pending.wait_stages.data();
    info.signalSemaphoreCount =
        static_cast<std::uint32_t>(pending.signal_semaphores.size());
    info.pSignalSemaphores = pending.signal_semaphores.data();
    if (!pending.timeline_refs.empty()) {
      auto &timeline_info = timeline_infos[i];
      timeline_info.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
      timeline_info.waitSemaphoreValueCount = static_cast<uint32_t>(pending.wait_values.size());
      timeline_info.pWaitSemaphoreValues = pending.wait_values.data();
      timeline_info.signalSemaphoreValueCount = static_cast<uint32_t>(pending.signal_values.size());
      timeline_info.pSignalSemaphoreValues = pending.signal_values.data();
      info.pNext = &timeline_info;
    }
  }

  retire_completed_cmdbuffers();
  apply_in_flight_backpressure();
  // Copy shared ownership before enqueue; pending submissions remain intact if
  // preparation throws. No resource object or native allocation is duplicated.
  TrackedCmdbuf tracked;
  tracked.fence = submission_batch_fence_;
  tracked.buffers.reserve(pending_batch_submissions_.size());
  std::size_t profiler_count = 0;
  for (const auto &pending : pending_batch_submissions_) {
    tracked.buffers.push_back(pending.buffer);
    tracked.submit_refs.insert(tracked.submit_refs.end(),
                               pending.submit_refs.begin(),
                               pending.submit_refs.end());
    tracked.timeline_refs.insert(tracked.timeline_refs.end(),
                                 pending.timeline_refs.begin(),
                                 pending.timeline_refs.end());
    if (pending.profiler_samplers.size() >
        std::numeric_limits<std::size_t>::max() - profiler_count)
      throw std::length_error("Vulkan profiler sampler count overflow");
    profiler_count += pending.profiler_samplers.size();
  }
  static_assert(std::is_nothrow_move_constructible_v<TrackedCmdbuf>);
  submitted_cmdbuffers_.reserve(kVulkanMaxInFlightCommandBuffersPerStream);
  // On pre-enqueue host failure the pending batch still owns its reservations.
  // Only native rejection clears it and transfers them to this rollback guard.
  ProfilerSamplerReservation rejected_profiler_reservation(device_, 0);
  std::unique_lock<std::mutex> profiler_lock(device_.profiler_mutex_,
                                            std::defer_lock);
  if (profiler_count != 0) {
    profiler_lock.lock();
    reserve_profiler_publication(device_.samplers_, profiler_count);
  }
  VkResult submit_result = VK_SUCCESS;
  {
    auto queue_lock = device_.acquire_queue_lock(queue_);
    auto &tail_fence = device_.queue_tail_fence_locked(queue_);
    submit_result = device_.vk_device().functions().vkQueueSubmit(
        queue_, static_cast<std::uint32_t>(submit_infos.size()),
        submit_infos.data(), submission_batch_fence_->fence);
    if (submit_result == VK_SUCCESS) {
      tail_fence = submission_batch_fence_;
    } else {
      tail_fence.reset();
    }
  }
  if (submit_result != VK_SUCCESS) {
    if (profiler_lock.owns_lock())
      profiler_lock.unlock();
    rejected_profiler_reservation.adopt(profiler_count);
    pending_batch_submissions_.clear();
    submission_batch_fence_.reset();
    submission_batch_completion_.reset();
    device_.raise_vk_error(submit_result, "vkQueueSubmit",
                           "Vulkan batched queue submission failed");
  }
  if (const auto &prefix = pending_batch_submissions_.back().prefix)
    timeline_->highest_enqueued.store(prefix->value(), std::memory_order_release);
  device_.queue_submit_calls_.fetch_add(1, std::memory_order_relaxed);
  device_.submitted_command_buffers_.fetch_add(
      pending_batch_submissions_.size(), std::memory_order_relaxed);
  device_.batched_queue_submit_calls_.fetch_add(
      1, std::memory_order_relaxed);
  device_.batched_command_buffers_.fetch_add(
      pending_batch_submissions_.size(), std::memory_order_relaxed);

  submitted_cmdbuffers_.push_back(std::move(tracked));
  for (auto &pending : pending_batch_submissions_) {
    for (auto &sampler : pending.profiler_samplers) {
      sampler.fence = submission_batch_fence_;
    }
    if (!pending.profiler_samplers.empty()) {
      device_.samplers_.insert(
          device_.samplers_.end(),
          std::make_move_iterator(pending.profiler_samplers.begin()),
          std::make_move_iterator(pending.profiler_samplers.end()));
    }
  }
  pending_batch_submissions_.clear();
  submission_batch_fence_.reset();
  return std::exchange(submission_batch_completion_, nullptr);
}

StreamSemaphore VulkanStream::submit_synced(
    CommandList *cmdlist,
    const std::vector<StreamSemaphore> &wait_semaphores) {
  auto sema = submit(cmdlist, wait_semaphores);
  command_sync();
  return sema;
}

void VulkanStream::command_sync() {
  device_.throw_if_backend_submission_disallowed("Vulkan stream wait");
  std::vector<vkapi::IVkFence> fences;
  {
    std::lock_guard<std::mutex> submission_lock(submission_mutex_);
    // A host readback can synchronize a prefix of an open Graph batch. Submit
    // its pending commands before waiting, but keep the batch depth so later
    // segments retain the outer transaction and receive their own tail fence.
    if (submission_batch_depth_ != 0) {
      flush_submission_batch_locked();
    }
    fences.reserve(submitted_cmdbuffers_.size());
    for (const auto &tracked : submitted_cmdbuffers_) {
      fences.push_back(tracked.fence);
    }
    for (const auto &fence : fences) {
      std::lock_guard<std::mutex> lock(fence->mutex);
      VkResult result = VK_SUCCESS;
      {
        ScopedBackendWaitTelemetry wait_scope(
            device_.backend_wait_telemetry());
        result = fence->device.functions().vkWaitForFences(
            fence->device, /*fenceCount=*/1, &fence->fence, VK_TRUE,
            UINT64_MAX);
      }
      if (result != VK_SUCCESS) {
        device_.raise_vk_error(result, "vkWaitForFences",
                               "Failed to wait for a Vulkan stream fence");
      }
    }
    retire_completed_cmdbuffers();
  }
  // The fences above make only this stream's query results available. Do not
  // drain or wait for profiler work submitted by another stream.
  device_.profiler_sync_fences(fences);
}

std::size_t VulkanStream::debug_in_flight_command_buffer_count() {
  std::lock_guard<std::mutex> submission_lock(submission_mutex_);
  retire_completed_cmdbuffers();
  std::size_t count = 0;
  for (const auto &submission : submitted_cmdbuffers_) {
    count += submission.buffers.size();
  }
  return count;
}

std::unique_ptr<Pipeline> VulkanDevice::create_raster_pipeline(
    const std::vector<PipelineSourceDesc> &src,
    const RasterParams &raster_params,
    const std::vector<VertexInputBinding> &vertex_inputs,
    const std::vector<VertexInputAttribute> &vertex_attrs,
    std::string name) {
  VulkanPipeline::Params params;
  params.code = {};
  params.device = this;
  params.name = name;
  params.cache = default_pipeline_cache_
                     ? static_cast<VulkanPipelineCache *>(
                           default_pipeline_cache_)->vk_pipeline_cache()
                     : nullptr;

  for (auto &src_desc : src) {
    SpirvCodeView &code = params.code.emplace_back();
    code.data = (uint32_t *)src_desc.data;
    code.size = src_desc.size;
    code.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    if (src_desc.stage == PipelineStageType::fragment) {
      code.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    } else if (src_desc.stage == PipelineStageType::vertex) {
      code.stage = VK_SHADER_STAGE_VERTEX_BIT;
    } else if (src_desc.stage == PipelineStageType::geometry) {
      code.stage = VK_SHADER_STAGE_GEOMETRY_BIT;
    } else if (src_desc.stage == PipelineStageType::tesselation_control) {
      code.stage = VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;
    } else if (src_desc.stage == PipelineStageType::tesselation_eval) {
      code.stage = VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
    } else if (src_desc.stage == PipelineStageType::task) {
      code.stage = VK_SHADER_STAGE_TASK_BIT_EXT;
    } else if (src_desc.stage == PipelineStageType::mesh) {
      code.stage = VK_SHADER_STAGE_MESH_BIT_EXT;
    }
  }

  return std::make_unique<VulkanPipeline>(params, raster_params, vertex_inputs,
                                          vertex_attrs);
}

std::unique_ptr<Surface> VulkanDevice::create_surface(
    const SurfaceConfig &config) {
  return std::make_unique<VulkanSurface>(this, config);
}

std::tuple<VkDeviceMemory, size_t, size_t>
VulkanDevice::get_vkmemory_offset_size(const DeviceAllocation &alloc) const {
  auto &buffer_alloc = get_alloc_internal(alloc);
  return std::make_tuple(buffer_alloc.alloc_info.deviceMemory,
                         buffer_alloc.alloc_info.offset,
                         buffer_alloc.alloc_info.size);
}

vkapi::IVkBuffer VulkanDevice::get_vkbuffer(
    const DeviceAllocation &alloc) const {
  const AllocationInternal &alloc_int = get_alloc_internal(alloc);

  return alloc_int.buffer;
}

size_t VulkanDevice::get_vkbuffer_size(const DeviceAllocation &alloc) const {
  const AllocationInternal &alloc_int = get_alloc_internal(alloc);

  return alloc_int.buffer_size;
}

std::tuple<vkapi::IVkImage, vkapi::IVkImageView, VkFormat>
VulkanDevice::get_vk_image(const DeviceAllocation &alloc) const {
  const ImageAllocInternal &alloc_int = get_image_alloc_internal(alloc);

  return std::make_tuple(alloc_int.image, alloc_int.view,
                         alloc_int.image->format);
}

vkapi::IVkFramebuffer VulkanDevice::get_framebuffer(
    const VulkanFramebufferDesc &desc) {
  // We won't pool framebuffer and resuse it, as doing so requires hashing the
  // referenced IVkImageView objects, which might destruct unless we hold strong
  // references. Thus doing so is way too ugly, and Vulkan is moving towards
  // dynamic rendering anyways.
  vkapi::IVkFramebuffer framebuffer = vkapi::create_framebuffer(
      0, desc.renderpass, desc.attachments, desc.width, desc.height, 1);

  return framebuffer;
}

vkapi::IVkSampler VulkanDevice::get_sampler(
    const ImageSamplerConfig &config) {
  std::lock_guard<std::mutex> lock(descriptor_mutex_);
  for (const auto &[key, sampler] : image_samplers_) {
    if (key == config) {
      return sampler;
    }
  }

  const auto &limits = get_vk_physical_device_props().limits;
  TI_ERROR_IF(!std::isfinite(config.lod_bias) ||
                  !std::isfinite(config.min_lod) ||
                  !std::isfinite(config.max_lod) ||
                  !std::isfinite(config.max_anisotropy),
              "Sampler LOD and anisotropy values must be finite");
  TI_ERROR_IF(config.min_lod < 0.0f ||
                  (config.max_lod != -1.0f &&
                   config.max_lod < config.min_lod) ||
                  (config.max_lod == -1.0f &&
                   config.min_lod > VK_LOD_CLAMP_NONE),
              "Sampler LOD clamps require 0 <= min_lod <= max_lod");
  TI_ERROR_IF(std::abs(config.lod_bias) > limits.maxSamplerLodBias,
              "Sampler lod_bias exceeds device maxSamplerLodBias ({})",
              limits.maxSamplerLodBias);
  TI_ERROR_IF(config.max_anisotropy < 1.0f ||
                  config.max_anisotropy > limits.maxSamplerAnisotropy,
              "Sampler max_anisotropy must be within [1, {}] on this device",
              limits.maxSamplerAnisotropy);
  TI_ERROR_IF(config.max_anisotropy > 1.0f && !vk_caps().sampler_anisotropy,
              "Sampler anisotropy is not enabled on this Vulkan device");
  TI_ERROR_IF(config.compare_op < -1 || config.compare_op > 7,
              "Invalid sampler compare_op");

  TI_ERROR_IF(config.reduction_mode < 0 || config.reduction_mode > 2,
              "Invalid sampler reduction mode");
  TI_ERROR_IF(config.reduction_mode && !vk_caps().sampler_filter_minmax,
              "Sampler min/max reduction is not enabled on this Vulkan device");
  TI_ERROR_IF(config.reduction_mode && config.compare_op >= 0,
              "Comparison sampling requires weighted-average reduction");
  const auto to_filter = [](ImageFilter filter) {
    return filter == ImageFilter::nearest ? VK_FILTER_NEAREST
                                          : VK_FILTER_LINEAR;
  };
  const auto to_address_mode = [](ImageAddressMode mode) {
    switch (mode) {
      case ImageAddressMode::repeat:
        return VK_SAMPLER_ADDRESS_MODE_REPEAT;
      case ImageAddressMode::mirrored_repeat:
        return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
      case ImageAddressMode::clamp_to_edge:
        return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    }
    TI_NOT_IMPLEMENTED;
  };

  VkSamplerCreateInfo sampler_info{};
  sampler_info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
  VkSamplerReductionModeCreateInfo reduction{};
  if (config.reduction_mode) {
    reduction.sType = VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO;
    reduction.reductionMode = static_cast<VkSamplerReductionMode>(config.reduction_mode);
    sampler_info.pNext = &reduction;
  }
  sampler_info.magFilter = to_filter(config.mag_filter);
  sampler_info.minFilter = to_filter(config.min_filter);
  sampler_info.addressModeU = to_address_mode(config.address_mode_u);
  sampler_info.addressModeV = to_address_mode(config.address_mode_v);
  sampler_info.addressModeW = to_address_mode(config.address_mode_w);
  sampler_info.anisotropyEnable = config.max_anisotropy > 1.0f;
  sampler_info.maxAnisotropy = config.max_anisotropy;
  sampler_info.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK;
  sampler_info.unnormalizedCoordinates = VK_FALSE;
  sampler_info.compareEnable = config.compare_op >= 0;
  sampler_info.compareOp = config.compare_op < 0 ? VK_COMPARE_OP_ALWAYS
                                                : static_cast<VkCompareOp>(config.compare_op);
  sampler_info.mipmapMode = config.mip_filter == ImageFilter::linear
                                ? VK_SAMPLER_MIPMAP_MODE_LINEAR
                                : VK_SAMPLER_MIPMAP_MODE_NEAREST;
  sampler_info.mipLodBias = config.lod_bias;
  sampler_info.minLod = config.min_lod;
  sampler_info.maxLod =
      config.max_lod == -1.0f ? VK_LOD_CLAMP_NONE : config.max_lod;

  auto sampler = vkapi::create_sampler(device_, sampler_info);
  image_samplers_.emplace_back(config, sampler);
  return sampler;
}

vkapi::IVkSampler VulkanDevice::get_default_sampler() {
  return get_sampler({});
}

DeviceAllocation VulkanDevice::import_vkbuffer(vkapi::IVkBuffer buffer,
                                               size_t size,
                                               VkDeviceMemory memory,
                                               VkDeviceSize offset,
                                               AllocUsage usage) {
  AllocationInternal &alloc_int = allocations_.acquire();
  alloc_int.generation =
      allocation_generation_counter_.fetch_add(1, std::memory_order_relaxed);

  alloc_int.external = true;
  alloc_int.usage = usage;
  alloc_int.buffer = buffer;
  alloc_int.buffer_size = size;
  alloc_int.mapped = nullptr;
  const bool import_needs_device_address =
      int(usage & AllocUsage::DeviceAddress) ||
      int(usage & AllocUsage::ShaderBindingTable) ||
      int(usage & AllocUsage::AccelerationStructureBuildInput) ||
      int(usage & AllocUsage::AccelerationStructureStorage);
  if (get_caps().get(DeviceCapability::spirv_has_physical_storage_buffer) ||
      import_needs_device_address) {
    VkBufferDeviceAddressInfoKHR info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    info.buffer = buffer->buffer;
    info.pNext = nullptr;
    alloc_int.addr =
        device_.functions().vkGetBufferDeviceAddress(device_, &info);
  }

  alloc_int.alloc_info.size = size;
  alloc_int.alloc_info.deviceMemory = memory;
  alloc_int.alloc_info.offset = offset;

  return DeviceAllocation{this, reinterpret_cast<uint64_t>(&alloc_int)};
}

DeviceAllocation VulkanDevice::import_vk_image(vkapi::IVkImage image,
                                               vkapi::IVkImageView view,
                                               VkImageLayout layout) {
  ImageAllocInternal &alloc_int = image_allocations_.acquire();

  alloc_int.external = true;
  alloc_int.image = image;
  alloc_int.view = view;
  alloc_int.view_lods.emplace_back(view);

  return DeviceAllocation{this, reinterpret_cast<uint64_t>(&alloc_int)};
}

vkapi::IVkImageView VulkanDevice::get_vk_imageview(
    const DeviceAllocation &alloc) const {
  return std::get<1>(get_vk_image(alloc));
}

vkapi::IVkImageView VulkanDevice::get_vk_lod_imageview(
    const DeviceAllocation &alloc,
    int lod) const {
  const auto &views = get_image_alloc_internal(alloc).view_lods;
  TI_ERROR_IF(lod < 0 || size_t(lod) >= views.size(),
              "Vulkan image has no view for the requested mip level");
  return views[lod];
}

DeviceAllocation VulkanDevice::create_image(const ImageParams &params) {
  // Reject unsupported explicit sampling state before registering an image.
  // Existing storage-only images keep their default sampler behavior.
  if (params.sampler_config.has_extended_sampling()) {
    if (params.sampler_config.compare_op >= 0) {
      TI_ERROR_IF(params.format != BufferFormat::depth32f || params.dimension != ImageDimension::d2D,
                  "Comparison sampling requires a 2D depth32f image");
      VkFormatProperties properties{};
      device_.instance_functions().vkGetPhysicalDeviceFormatProperties(
          physical_device_, VK_FORMAT_D32_SFLOAT, &properties);
      TI_ERROR_IF(!(properties.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT),
                  "Vulkan device cannot sample depth32f images");
    }
    const bool needs_linear = !params.sampler_config.reduction_mode &&
                              (params.sampler_config.mip_filter == ImageFilter::linear ||
                               params.sampler_config.max_anisotropy > 1.0f);
    if (needs_linear || params.sampler_config.reduction_mode) {
      const auto [result, format] = buffer_format_ti_to_vk(params.format);
      TI_ERROR_IF(result != RhiResult::success,
                  "Unsupported Vulkan sampler image format");
      VkFormatProperties properties{};
      device_.instance_functions().vkGetPhysicalDeviceFormatProperties(
          physical_device_, format, &properties);
      TI_ERROR_IF(params.sampler_config.reduction_mode &&
                      !(properties.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_MINMAX_BIT),
                  "Vulkan image format does not support min/max filtering");
      TI_ERROR_IF(needs_linear && !(properties.optimalTilingFeatures &
                    VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT),
                  "Vulkan image format does not support linear mip or "
                  "anisotropic filtering");
    }
    get_sampler(params.sampler_config);
  }
  const auto num_mip_levels = params.mip_levels;
  uint32_t max_mip_levels = 0;
  for (auto extent = std::max({params.x, params.y, params.z}); extent > 0;
       extent >>= 1) {
    ++max_mip_levels;
  }
  TI_ERROR_IF(num_mip_levels == 0 || num_mip_levels > max_mip_levels,
              "Vulkan image mip count is outside the complete chain");

  ImageAllocInternal pending;

  bool is_depth = params.format == BufferFormat::depth16 ||
                  params.format == BufferFormat::depth24stencil8 ||
                  params.format == BufferFormat::depth32f;

  VkImageCreateInfo image_info{};
  image_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
  image_info.pNext = nullptr;
  if (params.dimension == ImageDimension::d1D) {
    image_info.imageType = VK_IMAGE_TYPE_1D;
  } else if (params.dimension == ImageDimension::d2D) {
    image_info.imageType = VK_IMAGE_TYPE_2D;
  } else if (params.dimension == ImageDimension::d3D) {
    image_info.imageType = VK_IMAGE_TYPE_3D;
  }
  image_info.extent.width = params.x;
  image_info.extent.height = params.y;
  image_info.extent.depth = params.z;
  image_info.mipLevels = num_mip_levels;
  image_info.arrayLayers = 1;
  auto [result, vk_format] = buffer_format_ti_to_vk(params.format);
  assert(result == RhiResult::success);
  image_info.format = vk_format;
  image_info.tiling = VK_IMAGE_TILING_OPTIMAL;
  image_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  image_info.usage =
      VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
  if (params.usage & ImageAllocUsage::Sampled) {
    image_info.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
  }

  if (is_depth) {
    if (params.usage & ImageAllocUsage::Storage) {
      image_info.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    }
    if (params.usage & ImageAllocUsage::Attachment) {
      image_info.usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    }
  } else {
    if (params.usage & ImageAllocUsage::Storage) {
      image_info.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    }
    if (params.usage & ImageAllocUsage::Attachment) {
      image_info.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    }
  }
  image_info.samples = VK_SAMPLE_COUNT_1_BIT;

  uint32_t queue_family_indices[] = {compute_queue_family_index_,
                                     graphics_queue_family_index_};

  if (compute_queue_family_index_ == graphics_queue_family_index_) {
    image_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  } else {
    image_info.sharingMode = VK_SHARING_MODE_CONCURRENT;
    image_info.queueFamilyIndexCount = 2;
    image_info.pQueueFamilyIndices = queue_family_indices;
  }

  bool export_sharing = params.export_sharing && vk_caps_.external_memory;

  VkExternalMemoryImageCreateInfo external_mem_image_create_info = {};
  if (export_sharing) {
    external_mem_image_create_info.sType =
        VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO;
    external_mem_image_create_info.pNext = nullptr;

#if defined(_WIN32) || defined(_WIN64)
    external_mem_image_create_info.handleTypes =
        VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
#else
    external_mem_image_create_info.handleTypes =
        VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT_KHR;
#endif
    image_info.pNext = &external_mem_image_create_info;
  }

  VmaAllocationCreateInfo alloc_info{};
  if (params.export_sharing) {
    alloc_info.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
  }
  alloc_info.usage = VMA_MEMORY_USAGE_GPU_ONLY;

  pending.image = vkapi::create_image(
      device_, export_sharing ? allocator_export_ : allocator_, &image_info,
      &alloc_info);
  vmaGetAllocationInfo(pending.image->allocator, pending.image->allocation,
                       &pending.alloc_info);

  VkImageViewCreateInfo view_info{};
  view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
  view_info.pNext = nullptr;
  if (params.dimension == ImageDimension::d1D) {
    view_info.viewType = VK_IMAGE_VIEW_TYPE_1D;
  } else if (params.dimension == ImageDimension::d2D) {
    view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
  } else if (params.dimension == ImageDimension::d3D) {
    view_info.viewType = VK_IMAGE_VIEW_TYPE_3D;
  }
  view_info.format = image_info.format;
  view_info.components.r = VK_COMPONENT_SWIZZLE_IDENTITY;
  view_info.components.g = VK_COMPONENT_SWIZZLE_IDENTITY;
  view_info.components.b = VK_COMPONENT_SWIZZLE_IDENTITY;
  view_info.components.a = VK_COMPONENT_SWIZZLE_IDENTITY;
  view_info.subresourceRange.aspectMask =
      is_depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
  view_info.subresourceRange.baseMipLevel = 0;
  view_info.subresourceRange.levelCount = num_mip_levels;
  view_info.subresourceRange.baseArrayLayer = 0;
  view_info.subresourceRange.layerCount = 1;

  pending.view = vkapi::create_image_view(device_, pending.image, &view_info);

  for (int i = 0; i < num_mip_levels; i++) {
    view_info.subresourceRange.baseMipLevel = i;
    view_info.subresourceRange.levelCount = 1;
    pending.view_lods.push_back(
        vkapi::create_image_view(device_, pending.image, &view_info));
  }

  auto &alloc = image_allocations_.acquire();
  alloc = std::move(pending);
  DeviceAllocation handle{this, reinterpret_cast<uint64_t>(&alloc)};

  if (params.initial_layout != ImageLayout::undefined) {
    try {
      image_transition(handle, ImageLayout::undefined, params.initial_layout);
    } catch (...) {
      image_allocations_.release(&alloc);
      throw;
    }
  }

  return handle;
}

void VulkanDevice::destroy_image(DeviceAllocation handle) {
  image_allocations_.release(&get_image_alloc_internal(handle));
}

vkapi::IVkRenderPass VulkanDevice::get_renderpass(
    const VulkanRenderPassDesc &desc) {
  std::lock_guard<std::mutex> lock(renderpass_mutex_);
  if (renderpass_pools_.find(desc) != renderpass_pools_.end()) {
    return renderpass_pools_.at(desc);
  }

  std::vector<VkAttachmentDescription> attachments;
  std::vector<VkAttachmentReference> color_attachments;

  VkAttachmentReference depth_attachment{};

  uint32_t i = 0;
  for (auto &[format, clear] : desc.color_attachments) {
    VkAttachmentDescription &description = attachments.emplace_back();
    description.flags = 0;
    description.format = format;
    description.samples = VK_SAMPLE_COUNT_1_BIT;
    description.loadOp =
        clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
    description.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    description.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    description.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    description.initialLayout = clear ? VK_IMAGE_LAYOUT_UNDEFINED
                                      : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

    description.finalLayout = desc.color_final_layout;

    VkAttachmentReference &ref = color_attachments.emplace_back();
    ref.attachment = i;
    ref.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    i += 1;
  }

  if (desc.depth_attachment != VK_FORMAT_UNDEFINED) {
    VkAttachmentDescription &description = attachments.emplace_back();
    description.flags = 0;
    description.format = desc.depth_attachment;
    description.samples = VK_SAMPLE_COUNT_1_BIT;
    description.loadOp = desc.clear_depth ? VK_ATTACHMENT_LOAD_OP_CLEAR
                                          : VK_ATTACHMENT_LOAD_OP_LOAD;
    description.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    description.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    description.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    description.initialLayout =
        desc.clear_depth ? VK_IMAGE_LAYOUT_UNDEFINED
                         : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

    description.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

    depth_attachment.attachment = i;
    depth_attachment.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
  }

  VkSubpassDescription subpass{};
  subpass.flags = 0;
  subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
  subpass.inputAttachmentCount = 0;
  subpass.pInputAttachments = nullptr;
  subpass.colorAttachmentCount = color_attachments.size();
  subpass.pColorAttachments = color_attachments.data();
  subpass.pResolveAttachments = nullptr;
  subpass.pDepthStencilAttachment = desc.depth_attachment == VK_FORMAT_UNDEFINED
                                        ? nullptr
                                        : &depth_attachment;
  subpass.preserveAttachmentCount = 0;
  subpass.pPreserveAttachments = nullptr;

  VkRenderPassCreateInfo renderpass_info{};
  renderpass_info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
  renderpass_info.pNext = nullptr;
  renderpass_info.flags = 0;
  renderpass_info.attachmentCount = attachments.size();
  renderpass_info.pAttachments = attachments.data();
  renderpass_info.subpassCount = 1;
  renderpass_info.pSubpasses = &subpass;
  renderpass_info.dependencyCount = 0;
  renderpass_info.pDependencies = nullptr;

  vkapi::IVkRenderPass renderpass =
      vkapi::create_render_pass(device_, &renderpass_info);

  renderpass_pools_.insert({desc, renderpass});

  return renderpass;
}

vkapi::IVkDescriptorSetLayout VulkanDevice::get_desc_set_layout(
    VulkanResourceSet &set) {
  std::lock_guard<std::mutex> lock(descriptor_mutex_);
  size_t hash = 0;
  for (const auto &[binding, resource] : set.get_bindings()) {
    rhi_impl::hash_combine(hash, binding);
    rhi_impl::hash_combine(hash, resource.type);
    rhi_impl::hash_combine(hash, VulkanResourceSet::descriptor_count(resource));
    rhi_impl::hash_combine(hash, descriptor_binding_flags(resource, vk_caps()));
  }
  const auto candidates = desc_set_layouts_.equal_range(hash);
  for (auto it = candidates.first; it != candidates.second; ++it) {
    const auto &entry = it->second;
    if (entry.bindings.size() != set.get_bindings().size())
      continue;
    size_t i = 0;
    bool match = true;
    for (const auto &[binding, resource] : set.get_bindings()) {
      const auto &expected = entry.bindings[i];
      if (binding != expected.binding ||
          resource.type != expected.descriptorType ||
          VulkanResourceSet::descriptor_count(resource) !=
              expected.descriptorCount ||
          descriptor_binding_flags(resource, vk_caps()) != entry.flags[i]) {
        match = false;
        break;
      }
      ++i;
    }
    if (match)
      return entry.layout;
  }

  std::vector<VkDescriptorSetLayoutBinding> bindings;
  std::vector<VkDescriptorBindingFlags> binding_flags;
  bool has_update_after_bind_binding = false;
  for (const auto &pair : set.get_bindings()) {
    const auto descriptor_count =
        VulkanResourceSet::descriptor_count(pair.second);
    if (descriptor_count == 0) {
      RHI_LOG_ERROR("Descriptor array bindings must not be empty");
      return nullptr;
    }
    bindings.push_back(
        VkDescriptorSetLayoutBinding{/*binding=*/pair.first, pair.second.type,
                                     descriptor_count, VK_SHADER_STAGE_ALL,
                                     /*pImmutableSamplers=*/nullptr});
    const auto flags = descriptor_binding_flags(pair.second, vk_caps());
    binding_flags.push_back(flags);
    has_update_after_bind_binding |= flags != 0;
  }

  VkDescriptorSetLayoutBindingFlagsCreateInfo binding_flags_info{};
  binding_flags_info.sType =
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
  binding_flags_info.bindingCount = binding_flags.size();
  binding_flags_info.pBindingFlags = binding_flags.data();

  VkDescriptorSetLayoutCreateInfo create_info{};
  create_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  create_info.pNext =
      has_update_after_bind_binding ? &binding_flags_info : nullptr;
  create_info.flags =
      has_update_after_bind_binding
          ? VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT
          : VkDescriptorSetLayoutCreateFlags{0};
  create_info.bindingCount = bindings.size();
  create_info.pBindings = bindings.data();

  auto layout = vkapi::create_descriptor_set_layout(device_, &create_info);
  desc_set_layouts_.emplace(
      hash, CachedDescriptorSetLayout{std::move(bindings),
                                      std::move(binding_flags), layout});
  return layout;
}

vkapi::IVkDescriptorSet VulkanDevice::find_cached_desc_set(
    const VulkanResourceSet &set) {
  std::lock_guard<std::mutex> lock(descriptor_mutex_);
  if (!descriptor_set_cache_enabled_) {
    return nullptr;
  }
  auto it = desc_set_cache_.find(set);
  if (it == desc_set_cache_.end()) {
    ++desc_set_cache_misses_;
    return nullptr;
  }
  ++desc_set_cache_hits_;
  if (should_touch_desc_set_cache_lru_locked()) {
    auto &entry = it->second;
    if (entry.has_lru_entry) {
      desc_set_cache_lru_.splice(desc_set_cache_lru_.end(),
                                 desc_set_cache_lru_, entry.lru_it);
    } else {
      desc_set_cache_lru_.push_back(it->first);
      entry.lru_it = std::prev(desc_set_cache_lru_.end());
      entry.has_lru_entry = true;
    }
  }
  return it->second.set;
}

void VulkanDevice::cache_desc_set(const VulkanResourceSet &set,
                                  vkapi::IVkDescriptorSet desc_set) {
  std::lock_guard<std::mutex> lock(descriptor_mutex_);
  if (!descriptor_set_cache_enabled_ || !desc_set) {
    return;
  }
  auto existing = desc_set_cache_.find(set);
  if (existing != desc_set_cache_.end()) {
    existing->second.set = desc_set;
    if (should_touch_desc_set_cache_lru_locked()) {
      auto &entry = existing->second;
      if (entry.has_lru_entry) {
        desc_set_cache_lru_.splice(desc_set_cache_lru_.end(),
                                   desc_set_cache_lru_, entry.lru_it);
      } else {
        desc_set_cache_lru_.push_back(existing->first);
        entry.lru_it = std::prev(desc_set_cache_lru_.end());
        entry.has_lru_entry = true;
      }
    }
    return;
  }
  if (desc_set_cache_.size() >= desc_set_cache_capacity_) {
    if (descriptor_set_cache_lru_) {
      if (desc_set_cache_lru_.empty() && !desc_set_cache_.empty()) {
        desc_set_cache_evictions_ += desc_set_cache_.size();
        desc_set_cache_.clear();
      }
      size_t evict_count = desc_set_cache_capacity_ / 4u;
      if (evict_count == 0) {
        evict_count = 1;
      }
      while (evict_count-- > 0 && !desc_set_cache_lru_.empty()) {
        desc_set_cache_.erase(desc_set_cache_lru_.front());
        desc_set_cache_lru_.pop_front();
        ++desc_set_cache_evictions_;
      }
    } else {
      desc_set_cache_evictions_ += desc_set_cache_.size();
      desc_set_cache_.clear();
      desc_set_cache_lru_.clear();
    }
  }
  auto [inserted, _] = desc_set_cache_.emplace(set, CachedDescriptorSet{});
  inserted->second.set = desc_set;
  if (descriptor_set_cache_lru_) {
    desc_set_cache_lru_.push_back(inserted->first);
    inserted->second.lru_it = std::prev(desc_set_cache_lru_.end());
    inserted->second.has_lru_entry = true;
  }
}

bool VulkanDevice::should_touch_desc_set_cache_lru_locked() const {
  if (!descriptor_set_cache_lru_) {
    return false;
  }
  const size_t touch_threshold =
      std::max<size_t>(size_t{1}, desc_set_cache_capacity_ * 3u / 4u);
  return desc_set_cache_.size() >= touch_threshold;
}

RhiReturn<vkapi::IVkDescriptorSet> VulkanDevice::alloc_desc_set(
    vkapi::IVkDescriptorSetLayout layout,
    const VulkanResourceSet &required_resources) {
  std::lock_guard<std::mutex> lock(descriptor_pool_mutex_);
  // Some drivers keep allocating past maxSets. Rotate even on those drivers;
  // recorded sets keep the old pool alive until their last user retires.
  if (desc_pool_->remaining_sets != 0) {
    try {
      return {RhiResult::success,
              vkapi::allocate_descriptor_sets(desc_pool_, layout)};
    } catch (const BackendRuntimeError &error) {
      if (error.backend_code() != VK_ERROR_OUT_OF_POOL_MEMORY &&
          error.backend_code() != VK_ERROR_FRAGMENTED_POOL)
        throw;
    }
  }
  const auto status = new_descriptor_pool_locked(&required_resources);
  if (status != RhiResult::success)
    return {status, nullptr};
  // A failure on a fresh pool is actionable; propagate its original VkResult.
  return {RhiResult::success,
          vkapi::allocate_descriptor_sets(desc_pool_, layout)};
}

void VulkanDevice::update_descriptor_sets_locked(
    const std::vector<VkWriteDescriptorSet> &desc_writes) {
  device_.functions().vkUpdateDescriptorSets(device_, desc_writes.size(),
                                             desc_writes.data(),
                                             /*descriptorCopyCount=*/0,
                                             /*pDescriptorCopies=*/nullptr);
}

void VulkanDevice::create_vma_allocator() {
  VmaAllocatorCreateInfo allocatorInfo = {};
  allocatorInfo.vulkanApiVersion = vk_caps().vk_api_version;
  allocatorInfo.physicalDevice = physical_device_;
  allocatorInfo.device = device_;
  allocatorInfo.instance = instance_;

  VmaVulkanFunctions vk_vma_functions{};
  vk_vma_functions.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
  vk_vma_functions.vkGetDeviceProcAddr =
      device_.instance_functions().vkGetDeviceProcAddr;

  allocatorInfo.pVulkanFunctions = &vk_vma_functions;

  if (get_caps().get(DeviceCapability::spirv_has_physical_storage_buffer) ||
      vk_caps().buffer_device_address) {
    allocatorInfo.flags |= VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
  }

  vmaCreateAllocator(&allocatorInfo, &allocator_);

  VkPhysicalDeviceMemoryProperties properties;
  device_.instance_functions().vkGetPhysicalDeviceMemoryProperties(
      physical_device_, &properties);

  std::vector<VkExternalMemoryHandleTypeFlags> flags(
      properties.memoryTypeCount);

  for (int i = 0; i < properties.memoryTypeCount; i++) {
    auto flag = properties.memoryTypes[i].propertyFlags;
    if (flag & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
#if defined(_WIN32) || defined(_WIN64)
      flags[i] = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
#else
      flags[i] = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
#endif
    } else {
      flags[i] = 0;
    }
  }

  allocatorInfo.pTypeExternalMemoryHandleTypes = flags.data();

  vmaCreateAllocator(&allocatorInfo, &allocator_export_);
}

RhiResult VulkanDevice::new_descriptor_pool_locked(
    const VulkanResourceSet *required_resources) {
  std::vector<VkDescriptorPoolSize> pool_sizes{
      {VK_DESCRIPTOR_TYPE_SAMPLER, 64},
      {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 256},
      {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 256},
      {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 256},
      {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 256},
      {VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 256},
      {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 256},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 512},
      {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 128},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 128},
      {VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 128}};
  if (vk_caps().acceleration_structure) {
    pool_sizes.push_back(
        {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 64});
  }
  if (required_resources != nullptr) {
    std::map<VkDescriptorType, std::uint64_t> required_counts;
    for (const auto &[binding, resource] :
         required_resources->get_bindings()) {
      (void)binding;
      const auto descriptor_count =
          VulkanResourceSet::descriptor_count(resource);
      if (descriptor_count == 0) {
        return RhiResult::invalid_usage;
      }
      required_counts[resource.type] += descriptor_count;
    }
    for (const auto &[type, required_count] : required_counts) {
      if (required_count >
          (std::numeric_limits<std::uint32_t>::max)()) {
        return RhiResult::invalid_usage;
      }
      const auto pool_size = std::find_if(
          pool_sizes.begin(), pool_sizes.end(), [&](const auto &candidate) {
            return candidate.type == type;
          });
      if (pool_size == pool_sizes.end()) {
        pool_sizes.push_back(
            {type, static_cast<std::uint32_t>(required_count)});
      } else {
        pool_size->descriptorCount = std::max(
            pool_size->descriptorCount,
            static_cast<std::uint32_t>(required_count));
      }
    }
  }
  VkDescriptorPoolCreateInfo pool_info = {};
  pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  pool_info.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
  if (vk_caps().descriptor_update_after_bind ||
      vk_caps().descriptor_storage_buffer_update_after_bind) {
    pool_info.flags |= VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
  }
  pool_info.maxSets = 64;
  pool_info.poolSizeCount = pool_sizes.size();
  pool_info.pPoolSizes = pool_sizes.data();
  auto new_desc_pool = vkapi::create_descriptor_pool(device_, &pool_info);

  if (!new_desc_pool) {
    return RhiResult::out_of_memory;
  }

  desc_pool_ = new_desc_pool;

  return RhiResult::success;
}

VkPresentModeKHR choose_swap_present_mode(
    const std::vector<VkPresentModeKHR> &available_present_modes,
    bool vsync,
    bool adaptive,
    bool fifo_latest_ready_supported) {
  return detail::select_present_mode(available_present_modes, vsync, adaptive,
                                     fifo_latest_ready_supported);
}

uint32_t choose_swapchain_image_count(
    const VkSurfaceCapabilitiesKHR &capabilities) {
  uint32_t requested_image_count =
      std::max<uint32_t>(capabilities.minImageCount, 4);
  if (capabilities.maxImageCount == 0) {
    return requested_image_count;
  }
  return std::min<uint32_t>(capabilities.maxImageCount, requested_image_count);
}

VulkanSurface::VulkanSurface(VulkanDevice *device, const SurfaceConfig &config)
    : config_(config), device_(device) {
  width_ = config.width;
  height_ = config.height;

  if (config.native_surface_handle) {
    surface_ = (VkSurfaceKHR)config.native_surface_handle;

    create_swap_chain();
    swapchain_needs_recreate_ = swapchain_ == VK_NULL_HANDLE;
  } else {
    create_offscreen_images();
  }
}

void VulkanSurface::create_offscreen_images() {
  ImageParams params = {ImageDimension::d2D,
                        BufferFormat::rgba8,
                        ImageLayout::present_src,
                        width_,
                        height_,
                        1,
                        false};
  image_format_ = BufferFormat::rgba8;
  swapchain_images_.push_back(device_->create_image(params));
  swapchain_images_.push_back(device_->create_image(params));
}

void VulkanSurface::destroy_offscreen_images() {
  for (auto &img : swapchain_images_) {
    device_->destroy_image(img);
  }
  swapchain_images_.clear();
}

void VulkanSurface::create_swap_chain() {
  auto choose_surface_format =
      [](const std::vector<VkSurfaceFormatKHR> &availableFormats) {
        for (const auto &availableFormat : availableFormats) {
          if (availableFormat.format == VK_FORMAT_B8G8R8A8_UNORM &&
              availableFormat.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            return availableFormat;
          }
        }
        return availableFormats[0];
      };

  VkSurfaceCapabilitiesKHR capabilities;
  device_->vk_device()
      .instance_functions()
      .vkGetPhysicalDeviceSurfaceCapabilitiesKHR(device_->vk_physical_device(),
                                                 surface_, &capabilities);
  VkBool32 supported = false;
  device_->vk_device()
      .instance_functions()
      .vkGetPhysicalDeviceSurfaceSupportKHR(
          device_->vk_physical_device(), device_->graphics_queue_family_index(),
          surface_, &supported);

  if (!supported) {
    RHI_LOG_ERROR("Selected queue does not support presenting");
    return;
  }

  uint32_t formatCount;
  device_->vk_device()
      .instance_functions()
      .vkGetPhysicalDeviceSurfaceFormatsKHR(device_->vk_physical_device(),
                                            surface_, &formatCount, nullptr);
  std::vector<VkSurfaceFormatKHR> surface_formats(formatCount);
  device_->vk_device()
      .instance_functions()
      .vkGetPhysicalDeviceSurfaceFormatsKHR(device_->vk_physical_device(),
                                            surface_, &formatCount,
                                            surface_formats.data());

  VkSurfaceFormatKHR surface_format = choose_surface_format(surface_formats);

  uint32_t present_mode_count;
  std::vector<VkPresentModeKHR> present_modes;
  device_->vk_device()
      .instance_functions()
      .vkGetPhysicalDeviceSurfacePresentModesKHR(device_->vk_physical_device(),
                                                 surface_, &present_mode_count,
                                                 nullptr);

  if (present_mode_count != 0) {
    present_modes.resize(present_mode_count);
    device_->vk_device()
        .instance_functions()
        .vkGetPhysicalDeviceSurfacePresentModesKHR(
            device_->vk_physical_device(), surface_, &present_mode_count,
            present_modes.data());
  }
  VkPresentModeKHR present_mode =
      choose_swap_present_mode(
          present_modes, config_.vsync, config_.adaptive,
          device_->vk_caps().present_mode_fifo_latest_ready);

  VkExtent2D extent = {uint32_t(width_), uint32_t(height_)};
  extent.width =
      std::max(capabilities.minImageExtent.width,
               std::min(capabilities.maxImageExtent.width, extent.width));
  extent.height =
      std::max(capabilities.minImageExtent.height,
               std::min(capabilities.maxImageExtent.height, extent.height));
  {
    std::array<char, 512> msg_buf;
    RHI_DEBUG_SNPRINTF(msg_buf.data(), msg_buf.size(),
                       "Creating suface of %u x %u, present mode %d",
                       extent.width, extent.height, present_mode);
    RHI_LOG_DEBUG(msg_buf.data());
  }
  VkImageUsageFlags usage =
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

  this->width_ = extent.width;
  this->height_ = extent.height;

  VkSwapchainCreateInfoKHR createInfo{};
  createInfo.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
  createInfo.pNext = nullptr;
  createInfo.flags = 0;
  createInfo.surface = surface_;
  uint32_t requested_image_count = choose_swapchain_image_count(capabilities);
  createInfo.minImageCount = requested_image_count;
  createInfo.imageFormat = surface_format.format;
  createInfo.imageColorSpace = surface_format.colorSpace;
  createInfo.imageExtent = extent;
  createInfo.imageArrayLayers = 1;
  createInfo.imageUsage = usage;
  createInfo.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
  createInfo.queueFamilyIndexCount = 0;
  createInfo.pQueueFamilyIndices = nullptr;
  createInfo.preTransform = capabilities.currentTransform;
  createInfo.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
  createInfo.presentMode = present_mode;
  createInfo.clipped = VK_TRUE;
  createInfo.oldSwapchain = VK_NULL_HANDLE;

  if (device_->vk_device().functions().vkCreateSwapchainKHR(
          device_->vk_device(), &createInfo, kNoVkAllocCallbacks,
          &swapchain_) != VK_SUCCESS) {
    RHI_LOG_ERROR("Failed to create swapchain");
    return;
  }

  uint32_t num_images;
  device_->vk_device().functions().vkGetSwapchainImagesKHR(
      device_->vk_device(), swapchain_, &num_images, nullptr);
  std::vector<VkImage> swapchain_images(num_images);
  device_->vk_device().functions().vkGetSwapchainImagesKHR(
      device_->vk_device(), swapchain_, &num_images, swapchain_images.data());

  auto [result, image_format] = buffer_format_vk_to_ti(surface_format.format);
  RHI_ASSERT(result == RhiResult::success);
  image_format_ = image_format;

  for (VkImage img : swapchain_images) {
    vkapi::IVkImage image = vkapi::create_image(
        device_->vk_device(), img, surface_format.format, VK_IMAGE_TYPE_2D,
        VkExtent3D{uint32_t(width_), uint32_t(height_), 1}, 1u, 1u, usage);

    VkImageViewCreateInfo create_info{};
    create_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    create_info.image = image->image;
    create_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    create_info.format = image->format;
    create_info.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    create_info.subresourceRange.baseMipLevel = 0;
    create_info.subresourceRange.levelCount = 1;
    create_info.subresourceRange.baseArrayLayer = 0;
    create_info.subresourceRange.layerCount = 1;

    vkapi::IVkImageView view =
        vkapi::create_image_view(device_->vk_device(), image, &create_info);

    swapchain_images_.push_back(
        device_->import_vk_image(image, view, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR));
  }

  image_available_.clear();
  image_available_.reserve(swapchain_images_.size());
  for (size_t i = 0; i < swapchain_images_.size(); ++i) {
    image_available_.push_back(vkapi::create_semaphore(device_->vk_device(), 0));
  }
  image_available_index_ = 0;
  present_waits_by_image_.clear();
  present_waits_by_image_.resize(swapchain_images_.size());
}

void VulkanSurface::destroy_swap_chain() {
  if (swapchain_ == VK_NULL_HANDLE) {
    return;
  }
  // Rendering fences do not cover vkQueuePresentKHR's semaphore waits.
  // Retire those waits on the present queue before releasing the swapchain's
  // retained semaphores. This is a cold resize/close boundary, not a frame
  // submission wait. Without swapchain-maintenance present fences, queue idle
  // is the conventional WSI teardown fallback.
  const bool has_present_waits = std::any_of(
      present_waits_by_image_.begin(), present_waits_by_image_.end(),
      [](const auto &waits) { return !waits.empty(); });
  if (has_present_waits && device_->backend_calls_safe()) {
    VkResult result;
    {
      auto queue_lock = device_->acquire_queue_lock(device_->graphics_queue());
      ScopedBackendWaitTelemetry wait_scope(device_->backend_wait_telemetry());
      result = device_->vk_device().functions().vkQueueWaitIdle(
          device_->graphics_queue());
    }
    if (result != VK_SUCCESS) {
      try {
        device_->report_backend_error(BackendRuntimeError(
            Arch::vulkan, static_cast<std::int64_t>(result), "vkQueueWaitIdle",
            "Vulkan present queue wait failed during swapchain retirement"));
      } catch (...) {
        // Keep destruction non-throwing and preserve the first backend error.
      }
    }
  }
  for (auto &alloc : swapchain_images_) {
    std::get<1>(device_->get_vk_image(alloc)) = nullptr;
    device_->destroy_image(alloc);
  }
  image_available_.clear();
  present_waits_by_image_.clear();
  swapchain_images_.clear();
  device_->vk_device().functions().vkDestroySwapchainKHR(device_->vk_device(),
                                                         swapchain_, nullptr);
  swapchain_ = VK_NULL_HANDLE;
}

int VulkanSurface::get_image_count() {
  return swapchain_images_.size();
}

bool VulkanSurface::handle_surface_result(VkResult result,
                                          const char *operation) {
  switch (classify_vulkan_surface_result(result)) {
    case VulkanSurfaceResult::kSuccess:
      return true;
    case VulkanSurfaceResult::kSuboptimal:
      swapchain_needs_recreate_ = true;
      return true;
    case VulkanSurfaceResult::kOutOfDate:
      swapchain_needs_recreate_ = true;
      return false;
    case VulkanSurfaceResult::kDeviceLost:
      if (!device_lost_) {
        char message[160];
        std::snprintf(message, sizeof(message), "Vulkan device lost while %s",
                      operation);
        RHI_LOG_ERROR(message);
      }
      device_lost_ = true;
      device_->raise_vk_error(result, operation,
                              "Vulkan surface operation lost the device");
    case VulkanSurfaceResult::kError:
      char message[160];
      std::snprintf(message, sizeof(message),
                    "Vulkan surface %s failed with VkResult %d", operation,
                    static_cast<int>(result));
      RHI_LOG_ERROR(message);
      return false;
  }
  return false;
}

VulkanSurface::~VulkanSurface() {
  if (config_.native_surface_handle) {
    destroy_swap_chain();
  } else {
    destroy_offscreen_images();
  }
}

void VulkanSurface::resize(uint32_t width, uint32_t height) {
  if (device_lost_) {
    return;
  }
  if (config_.native_surface_handle) {
    destroy_swap_chain();
  } else {
    destroy_offscreen_images();
  }
  this->width_ = width;
  this->height_ = height;
  if (config_.native_surface_handle) {
    create_swap_chain();
    swapchain_needs_recreate_ = swapchain_ == VK_NULL_HANDLE;
  } else {
    create_offscreen_images();
  }
}

std::pair<uint32_t, uint32_t> VulkanSurface::get_size() {
  return std::make_pair(width_, height_);
}

StreamSemaphore VulkanSurface::acquire_next_image() {
  SurfaceImage surface_image = acquire_surface_image();
  return surface_image.image_available;
}

SurfaceImage VulkanSurface::acquire_surface_image() {
  SurfaceImage surface_image;
  if (!config_.native_surface_handle) {
    image_index_ = (image_index_ + 1) % uint32_t(swapchain_images_.size());
    surface_image.image = swapchain_images_[image_index_];
    surface_image.image_index = image_index_;
    return surface_image;
  } else {
    device_->throw_if_backend_submission_disallowed(
        "Vulkan swapchain image acquire");
    if (swapchain_needs_recreate_ || device_lost_ ||
        swapchain_ == VK_NULL_HANDLE || image_available_.empty()) {
      return surface_image;
    }
    auto image_available = image_available_[image_available_index_];
    VkResult res = VK_SUCCESS;
    {
      ScopedBackendWaitTelemetry wait_scope(
          device_->backend_wait_telemetry());
      res = device_->vk_device().functions().vkAcquireNextImageKHR(
          device_->vk_device(), swapchain_, uint64_t(4 * 1e9),
          image_available->semaphore, VK_NULL_HANDLE, &image_index_);
    }
    if (!handle_surface_result(res, "acquiring the next swapchain image")) {
      return surface_image;
    }
    image_available_index_ =
        (image_available_index_ + 1) % uint32_t(image_available_.size());
    surface_image.image_available =
        std::make_shared<VulkanStreamSemaphoreObject>(
            device_->backend_fault_reporter(), image_available, nullptr,
            device_->backend_wait_telemetry());
    surface_image.image = swapchain_images_[image_index_];
    surface_image.image_index = image_index_;
    return surface_image;
  }
}

bool VulkanSurface::try_acquire_surface_image(SurfaceImage *surface_image) {
  if (!config_.native_surface_handle) {
    *surface_image = acquire_surface_image();
    return true;
  }

  device_->throw_if_backend_submission_disallowed(
      "Vulkan swapchain image acquire");

  if (swapchain_needs_recreate_ || device_lost_ ||
      swapchain_ == VK_NULL_HANDLE || image_available_.empty()) {
    return false;
  }

  auto image_available = image_available_[image_available_index_];
  VkResult res = device_->vk_device().functions().vkAcquireNextImageKHR(
      device_->vk_device(), swapchain_, 0, image_available->semaphore,
      VK_NULL_HANDLE, &image_index_);
  if (res == VK_NOT_READY || res == VK_TIMEOUT) {
    return false;
  }
  if (!handle_surface_result(res, "acquiring the next swapchain image")) {
    return false;
  }

  image_available_index_ =
      (image_available_index_ + 1) % uint32_t(image_available_.size());
  surface_image->image_available =
      std::make_shared<VulkanStreamSemaphoreObject>(
          device_->backend_fault_reporter(), image_available, nullptr,
          device_->backend_wait_telemetry());
  surface_image->image = swapchain_images_[image_index_];
  surface_image->image_index = image_index_;
  return true;
}

std::vector<StreamSemaphore> VulkanSurface::take_present_waits_after_acquire(
    uint32_t image_index) {
  if (image_index >= present_waits_by_image_.size()) {
    return {};
  }
  auto waits = std::move(present_waits_by_image_[image_index]);
  present_waits_by_image_[image_index].clear();
  return waits;
}

DeviceAllocation VulkanSurface::get_target_image() {
  return swapchain_images_[image_index_];
}

BufferFormat VulkanSurface::image_format() {
  return image_format_;
}

void VulkanSurface::present_image(
    const std::vector<StreamSemaphore> &wait_semaphores) {
  if (!config_.native_surface_handle) {
    return;
  }
  SurfaceImage surface_image;
  surface_image.image = swapchain_images_[image_index_];
  surface_image.image_index = image_index_;
  present_surface_image(surface_image, wait_semaphores);
}

void VulkanSurface::present_surface_image(
    const SurfaceImage &surface_image,
    const std::vector<StreamSemaphore> &wait_semaphores) {
  if (!config_.native_surface_handle) {
    return;
  }
  device_->throw_if_backend_submission_disallowed("Vulkan queue present");
  if (device_lost_) {
    return;
  }
  if (swapchain_ == VK_NULL_HANDLE) {
    RHI_LOG_ERROR("Cannot present image without a valid Vulkan swapchain");
    return;
  }

  std::vector<VkSemaphore> vk_wait_semaphores;
  std::vector<StreamSemaphore> tracked_wait_semaphores;

  // Already transitioned to `present_src` at the end of the render pass.
  // device_->image_transition(get_target_image(),
  // ImageLayout::color_attachment,
  //                          ImageLayout::present_src);

  for (const StreamSemaphore &sema_ : wait_semaphores) {
    if (!sema_) {
      continue;
    }
    auto sema = std::static_pointer_cast<VulkanStreamSemaphoreObject>(sema_);
    vk_wait_semaphores.push_back(sema->vkapi_ref->semaphore);
    tracked_wait_semaphores.push_back(sema_);
  }

  VkPresentInfoKHR presentInfo{};
  presentInfo.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
  presentInfo.waitSemaphoreCount = vk_wait_semaphores.size();
  presentInfo.pWaitSemaphores = vk_wait_semaphores.data();
  presentInfo.swapchainCount = 1;
  presentInfo.pSwapchains = &swapchain_;
  presentInfo.pImageIndices = &surface_image.image_index;
  presentInfo.pResults = nullptr;

  VkResult present_result = VK_SUCCESS;
  {
    auto queue_lock =
        device_->acquire_queue_lock(device_->graphics_queue());
    // Presentation has no fence in our stream completion domain. This also
    // invalidates the compute tail when both roles share the same queue.
    device_->queue_tail_fence_locked(device_->graphics_queue()).reset();
    present_result = device_->vk_device().functions().vkQueuePresentKHR(
        device_->graphics_queue(), &presentInfo);
  }
  handle_surface_result(present_result, "presenting a swapchain image");
  if (surface_image.image_index < present_waits_by_image_.size()) {
    present_waits_by_image_[surface_image.image_index] =
        std::move(tracked_wait_semaphores);
  }
}

namespace {

std::atomic<std::uint64_t> next_vulkan_timing_stream_id{1};

class VulkanStreamGpuTimingObject final : public StreamGpuTimingObject {
 public:
  VulkanStreamGpuTimingObject(VulkanDevice *device,
                              std::uint32_t timestamp_valid_bits,
                              double timestamp_period_ns,
                              std::uint64_t stream_id)
      : device_(device),
        query_pool_(vkapi::create_query_pool(device->vk_device())),
        timestamp_valid_bits_(timestamp_valid_bits),
        timestamp_period_ns_(timestamp_period_ns),
        stream_id_(stream_id) {
    TI_ASSERT(device_ != nullptr);
    TI_ASSERT(query_pool_ != nullptr);
  }

  const vkapi::IVkQueryPool &query_pool() const {
    return query_pool_;
  }

  void mark_ended() noexcept {
    ended_.store(true, std::memory_order_release);
  }

  StreamGpuTimingSnapshot snapshot() const override {
    StreamGpuTimingSnapshot result;
    result.measurement_path_changed = true;
    result.stream_id = stream_id_;
    if (!ended_.load(std::memory_order_acquire)) {
      result.status = "not_ended";
      return result;
    }
    if (timestamp_valid_bits_ == 0) {
      result.status = "unsupported";
      return result;
    }

    std::uint64_t timestamps[2]{};
    const VkResult query_result =
        device_->vk_device().functions().vkGetQueryPoolResults(
            device_->vk_device(), query_pool_->query_pool, 0, 2,
            sizeof(timestamps), timestamps, sizeof(std::uint64_t),
            VK_QUERY_RESULT_64_BIT);
    if (query_result == VK_NOT_READY) {
      result.status = "not_ready";
      return result;
    }
    if (query_result != VK_SUCCESS) {
      device_->raise_vk_error(
          query_result, "vkGetQueryPoolResults",
          "Failed to read ticket-owned Vulkan GPU timestamps");
    }

    const auto ticks =
        timestamp_delta(timestamps[0], timestamps[1], timestamp_valid_bits_);
    const long double duration_ns =
        static_cast<long double>(ticks) * timestamp_period_ns_;
    if (duration_ns < 0.0L ||
        duration_ns >
            static_cast<long double>(
                (std::numeric_limits<std::uint64_t>::max)())) {
      result.status = "overflow";
      return result;
    }
    result.available = true;
    result.duration_ns = static_cast<std::uint64_t>(duration_ns + 0.5L);
    result.exact = true;
    result.status = "instrumented_exact";
    // VkQueryPool storage is driver opaque. Never report a fabricated byte
    // count in Forge-owned memory accounting.
    result.driver_owned_bytes_known = false;
    return result;
  }

 private:
  VulkanDevice *device_{nullptr};
  vkapi::IVkQueryPool query_pool_;
  std::uint32_t timestamp_valid_bits_{0};
  long double timestamp_period_ns_{0.0L};
  std::uint64_t stream_id_{0};
  std::atomic<bool> ended_{false};
};

}  // namespace

VulkanStream::VulkanStream(VulkanDevice &device,
                           VkQueue queue,
                           uint32_t queue_family_index)
    : device_(device),
      queue_(queue),
      queue_family_index_(queue_family_index),
      stream_id_(next_vulkan_timing_stream_id.fetch_add(
          1, std::memory_order_relaxed)) {
  command_pool_ = vkapi::create_command_pool(
      device_.vk_device(), VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      queue_family_index);
}

uint32_t VulkanStream::timestamp_valid_bits() {
  auto bits = timestamp_valid_bits_.load(std::memory_order_relaxed);
  if (bits == UINT32_MAX) {
    bits = device_.queue_timestamp_valid_bits(queue_family_index_);
    const auto period =
        device_.get_vk_physical_device_props().limits.timestampPeriod;
    if (bits > 64 || !(period > 0))
      bits = 0;
    timestamp_valid_bits_.store(bits, std::memory_order_relaxed);
  }
  return bits;
}

StreamGpuTiming VulkanStream::begin_gpu_timing() {
  TI_ERROR_IF(submission_batch_depth_ == 0,
              "Vulkan GPU timing requires an active submission batch");
  const std::uint32_t valid_bits = timestamp_valid_bits();
  if (valid_bits == 0) {
    return nullptr;
  }
  auto timing = std::make_shared<VulkanStreamGpuTimingObject>(
      &device_, valid_bits,
      static_cast<double>(
          device_.get_vk_physical_device_props().limits.timestampPeriod),
      stream_id_);
  auto cmdlist = begin_commands(VK_COMMAND_BUFFER_LEVEL_PRIMARY);
  cmdlist->write_runtime_timestamp(timing->query_pool(), 0,
                                   VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, true);
  submit(cmdlist.get());
  return timing;
}

StreamGpuTiming VulkanStream::begin_gpu_timing_inline(
    CommandList *cmdlist) {
  // Recording an immutable diagnostic variant does not submit queue work.
  // Its owner must prevent query reuse until completion snapshots are frozen.
  TI_ERROR_IF(cmdlist == nullptr,
              "Vulkan inline GPU timing requires a command list");
  const std::uint32_t valid_bits = timestamp_valid_bits();
  if (valid_bits == 0) {
    return nullptr;
  }
  auto timing = std::make_shared<VulkanStreamGpuTimingObject>(
      &device_, valid_bits,
      static_cast<double>(
          device_.get_vk_physical_device_props().limits.timestampPeriod),
      stream_id_);
  auto *vulkan_cmdlist = dynamic_cast<VulkanCommandList *>(cmdlist);
  TI_ERROR_IF(vulkan_cmdlist == nullptr,
              "Vulkan inline GPU timing requires a Vulkan command list");
  vulkan_cmdlist->write_runtime_timestamp(
      timing->query_pool(), 0, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, true);
  return timing;
}

void VulkanStream::end_gpu_timing(const StreamGpuTiming &timing) {
  if (!timing) {
    return;
  }
  TI_ERROR_IF(submission_batch_depth_ == 0,
              "Vulkan GPU timing requires an active submission batch");
  auto vulkan_timing =
      std::dynamic_pointer_cast<VulkanStreamGpuTimingObject>(timing);
  TI_ERROR_IF(!vulkan_timing,
              "Vulkan stream received a timing object from another backend");
  auto cmdlist = begin_commands(VK_COMMAND_BUFFER_LEVEL_PRIMARY);
  cmdlist->write_runtime_timestamp(vulkan_timing->query_pool(), 1,
                                   VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, false);
  submit(cmdlist.get());
  vulkan_timing->mark_ended();
}

void VulkanStream::end_gpu_timing_inline(const StreamGpuTiming &timing,
                                         CommandList *cmdlist) {
  if (!timing) {
    return;
  }
  TI_ERROR_IF(cmdlist == nullptr,
              "Vulkan inline GPU timing requires a command list");
  auto vulkan_timing =
      std::dynamic_pointer_cast<VulkanStreamGpuTimingObject>(timing);
  TI_ERROR_IF(!vulkan_timing,
              "Vulkan stream received a timing object from another backend");
  auto *vulkan_cmdlist = dynamic_cast<VulkanCommandList *>(cmdlist);
  TI_ERROR_IF(vulkan_cmdlist == nullptr,
              "Vulkan inline GPU timing requires a Vulkan command list");
  vulkan_cmdlist->write_runtime_timestamp(
      vulkan_timing->query_pool(), 1, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
      false);
  vulkan_timing->mark_ended();
}

VulkanStream::~VulkanStream() {
}

}  // namespace vulkan
}  // namespace taichi::lang
