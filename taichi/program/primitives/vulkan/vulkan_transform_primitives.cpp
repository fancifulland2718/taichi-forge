#include "taichi/program/primitives/vulkan/vulkan_primitive_support.h"

#if defined(TI_WITH_VULKAN)

namespace taichi::lang {
using namespace vulkan_primitive_detail;

namespace {
static const uint32_t kTransformI32AffineSpv[] =
#include "taichi/program/vulkan_sort_shaders/transform_i32_affine.comp.spv.h"
    ;
static const uint32_t kTransformI32AffineDenseSpv[] =
#include "taichi/program/vulkan_sort_shaders/transform_i32_affine_dense.comp.spv.h"
    ;
static const uint32_t kTransformF32AffineSpv[] =
#include "taichi/program/vulkan_sort_shaders/transform_f32_affine.comp.spv.h"
    ;
static const uint32_t kTransformIndexedI32AffineSpv[] =
#include "taichi/program/vulkan_sort_shaders/transform_indexed_i32_affine.comp.spv.h"
    ;
static const uint32_t kTransformIndexedF32AffineSpv[] =
#include "taichi/program/vulkan_sort_shaders/transform_indexed_f32_affine.comp.spv.h"
    ;
static const uint32_t kTransformU64AffineSpv[] =
#include "taichi/program/vulkan_sort_shaders/transform_u64_affine.comp.spv.h"
    ;
static const uint32_t kTransformF64AffineSpv[] =
#include "taichi/program/vulkan_sort_shaders/transform_f64_affine.comp.spv.h"
    ;
static const uint32_t kAddMergeI32Spv[] =
#include "taichi/program/vulkan_sort_shaders/add_merge_i32.comp.spv.h"
    ;
static const uint32_t kAddMergeF32Spv[] =
#include "taichi/program/vulkan_sort_shaders/add_merge_f32.comp.spv.h"
    ;
static const uint32_t kAddMergeU32Spv[] =
#include "taichi/program/vulkan_sort_shaders/add_merge_u32.comp.spv.h"
    ;
static const uint32_t kAddMergeU64Spv[] =
#include "taichi/program/vulkan_sort_shaders/add_merge_u64.comp.spv.h"
    ;
static const uint32_t kAddMergeI64Spv[] =
#include "taichi/program/vulkan_sort_shaders/add_merge_i64.comp.spv.h"
    ;
static const uint32_t kAddMergeF64Spv[] =
#include "taichi/program/vulkan_sort_shaders/add_merge_f64.comp.spv.h"
    ;

struct VulkanTransformCache {
  Device *device{nullptr};
  size_t cached_bytes{0};
  std::unique_ptr<Pipeline> transform_i32_affine_dense;
  std::unique_ptr<Pipeline> transform_i32_affine;
  std::unique_ptr<Pipeline> transform_f32_affine;
  std::unique_ptr<Pipeline> transform_indexed_i32_affine;
  std::unique_ptr<Pipeline> transform_indexed_f32_affine;
  std::unique_ptr<Pipeline> transform_u64_affine;
  std::unique_ptr<Pipeline> transform_f64_affine;
  std::unique_ptr<ShaderResourceSet> dense_i32_affine_bindings;
  std::unique_ptr<ShaderResourceSet> affine_bindings;
  std::unique_ptr<ShaderResourceSet> indexed_affine_bindings;
  VulkanRwBufferReplay<2> dense_i32_affine_replay;
  VulkanRwBufferReplay<2> affine_replay;
  VulkanRwBufferReplay<5> indexed_affine_replay;
  VulkanCommandReplayCache dense_i32_affine_command_replay;
  VulkanCommandReplayCache affine_command_replay;
  VulkanCommandReplayCache indexed_affine_command_replay;

  void clear_allocs() {
    dense_i32_affine_command_replay.reset();
    affine_command_replay.reset();
    indexed_affine_command_replay.reset();
    dense_i32_affine_bindings.reset();
    affine_bindings.reset();
    indexed_affine_bindings.reset();
    dense_i32_affine_replay.reset();
    affine_replay.reset();
    indexed_affine_replay.reset();
    cached_bytes = 0;
  }

  ~VulkanTransformCache() {
    clear_allocs();
  }

  size_t allocated_bytes() const noexcept {
    return cached_bytes;
  }

  void ensure_pipelines(Device *dev) {
    if (device == dev) {
      return;
    }
    if (device && device != dev) {
      clear_allocs();
      transform_i32_affine_dense.reset();
      transform_i32_affine.reset();
      transform_f32_affine.reset();
      transform_indexed_i32_affine.reset();
      transform_indexed_f32_affine.reset();
      transform_u64_affine.reset();
      transform_f64_affine.reset();
      affine_bindings.reset();
      indexed_affine_bindings.reset();
    }
    device = dev;
  }

  Pipeline *dense_i32_pipeline(Device *dev) {
    ensure_pipelines(dev);
    if (!transform_i32_affine_dense) {
      transform_i32_affine_dense =
          create_pipeline(dev, kTransformI32AffineDenseSpv,
                          "vulkan_transform_i32_affine_dense");
    }
    return transform_i32_affine_dense.get();
  }

  Pipeline *pipeline_for(Device *dev, int value_type, bool has_float64) {
    ensure_pipelines(dev);
    if (value_type == 0 || value_type == 2) {
      if (!transform_i32_affine) {
        transform_i32_affine = create_pipeline(
            dev, kTransformI32AffineSpv, "vulkan_transform_i32_affine");
      }
      return transform_i32_affine.get();
    }
    if (value_type == 1) {
      if (!transform_f32_affine) {
        transform_f32_affine = create_pipeline(
            dev, kTransformF32AffineSpv, "vulkan_transform_f32_affine");
      }
      return transform_f32_affine.get();
    }
    if (value_type == 3 || value_type == 4) {
      if (!transform_u64_affine) {
        transform_u64_affine = create_pipeline(
            dev, kTransformU64AffineSpv, "vulkan_transform_u64_affine");
      }
      return transform_u64_affine.get();
    }
    if (value_type == 5) {
      TI_ERROR_IF(!has_float64,
                  "Vulkan native f64 transform requires shader Float64 "
                  "device capability.");
      if (!transform_f64_affine) {
        transform_f64_affine = create_pipeline(
            dev, kTransformF64AffineSpv, "vulkan_transform_f64_affine");
      }
      return transform_f64_affine.get();
    }
    TI_ERROR("Unsupported Vulkan transform value type.");
  }

  Pipeline *indexed_pipeline_for(Device *dev, int value_type) {
    ensure_pipelines(dev);
    if (value_type == 0 || value_type == 2) {
      if (!transform_indexed_i32_affine) {
        transform_indexed_i32_affine = create_pipeline(
            dev, kTransformIndexedI32AffineSpv,
            "vulkan_transform_indexed_i32_affine");
      }
      return transform_indexed_i32_affine.get();
    }
    if (value_type == 1) {
      if (!transform_indexed_f32_affine) {
        transform_indexed_f32_affine = create_pipeline(
            dev, kTransformIndexedF32AffineSpv,
            "vulkan_transform_indexed_f32_affine");
      }
      return transform_indexed_f32_affine.get();
    }
    TI_ERROR("Unsupported Vulkan indexed transform value type.");
  }

  ShaderResourceSet *cached_affine_resource_set() {
    if (!affine_bindings) {
      affine_bindings.reset(device->create_resource_set());
    }
    return affine_bindings.get();
  }

  ShaderResourceSet *cached_dense_i32_affine_resource_set() {
    if (!dense_i32_affine_bindings) {
      dense_i32_affine_bindings.reset(device->create_resource_set());
    }
    return dense_i32_affine_bindings.get();
  }

  ShaderResourceSet *cached_indexed_affine_resource_set() {
    if (!indexed_affine_bindings) {
      indexed_affine_bindings.reset(device->create_resource_set());
    }
    return indexed_affine_bindings.get();
  }
};

struct VulkanAddMergeCache {
  Device *device{nullptr};
  size_t cached_bytes{0};
  std::array<std::unique_ptr<Pipeline>, 6> pipelines;
  std::unique_ptr<ShaderResourceSet> bindings;
  VulkanRwBufferReplay<2> binding_replay;
  VulkanCommandReplayCache command_replay;

  void clear_allocs() {
    command_replay.reset();
    bindings.reset();
    binding_replay.reset();
    cached_bytes = 0;
  }

  ~VulkanAddMergeCache() {
    clear_allocs();
  }

  size_t allocated_bytes() const noexcept {
    return cached_bytes;
  }

  void ensure_device(Device *dev) {
    if (device == dev) {
      return;
    }
    if (device && device != dev) {
      clear_allocs();
      for (auto &pipeline : pipelines) {
        pipeline.reset();
      }
    }
    device = dev;
  }

  Pipeline *pipeline_for(Device *dev, int value_type, bool has_float64) {
    ensure_device(dev);
    TI_ERROR_IF(value_type < 0 || value_type > 5,
                "Unsupported Vulkan add-merge value type.");
    if (value_type == 5) {
      TI_ERROR_IF(!has_float64,
                  "Vulkan f64 add-merge requires shader Float64 device "
                  "capability.");
    }
    auto &pipeline = pipelines[value_type];
    if (pipeline) {
      return pipeline.get();
    }
    switch (value_type) {
      case 1:
        pipeline =
            create_pipeline(dev, kAddMergeF32Spv, "vulkan_add_merge_f32");
        break;
      case 2:
        pipeline =
            create_pipeline(dev, kAddMergeU32Spv, "vulkan_add_merge_u32");
        break;
      case 3:
        pipeline =
            create_pipeline(dev, kAddMergeU64Spv, "vulkan_add_merge_u64");
        break;
      case 4:
        pipeline =
            create_pipeline(dev, kAddMergeI64Spv, "vulkan_add_merge_i64");
        break;
      case 5:
        pipeline =
            create_pipeline(dev, kAddMergeF64Spv, "vulkan_add_merge_f64");
        break;
      default:
        pipeline =
            create_pipeline(dev, kAddMergeI32Spv, "vulkan_add_merge_i32");
        break;
    }
    return pipeline.get();
  }

  ShaderResourceSet *cached_resource_set() {
    if (!bindings) {
      bindings.reset(device->create_resource_set());
    }
    return bindings.get();
  }
};

auto get_transform_cache(Program *program, Device *device) {
  return acquire_vulkan_cache<VulkanTransformCache>(
      program, PrimitiveWorkspaceFamily::transform,
      [device](auto &cache) { cache.ensure_pipelines(device); });
}

auto get_add_merge_cache(Program *program, Device *device) {
  return acquire_vulkan_cache<VulkanAddMergeCache>(
      program, PrimitiveWorkspaceFamily::scatter_add,
      [device](auto &cache) { cache.ensure_device(device); });
}

struct VulkanPreparedTransform {
  std::function<void(Device *, CommandList *)> record;
  VulkanCommandReplayKey key;
  bool dense{false};
};

VulkanPreparedTransform prepare_vulkan_transform(
    Program *program,
    Device *device,
    VulkanTransformCache &cache,
    DeviceAllocation src_alloc,
    DeviceAllocation dst_alloc,
    std::size_t n,
    std::size_t src_element_size,
    std::size_t dst_element_size,
    int value_type,
    std::size_t lane_count,
    std::size_t src_offset,
    std::size_t src_stride,
    std::size_t dst_offset,
    std::size_t dst_stride,
    double scale,
    double bias,
    bool member_source,
    bool member_destination,
    bool trusted = false) {
  if (!trusted) {
    TI_ERROR_IF(src_alloc.device == nullptr || dst_alloc.device == nullptr,
                "Vulkan native transform received null storage.");
    TI_ERROR_IF(lane_count <= 0,
                "Vulkan native transform lane count must be positive.");
  }
  const std::size_t value_size = vulkan_transform_value_size(value_type);
  const std::size_t payload_size =
      static_cast<std::size_t>(lane_count) * value_size;
  if (!member_source) {
    if (!trusted) {
      TI_ERROR_IF(src_element_size != value_size,
                  "Vulkan native transform dtype does not match value type.");
    }
    src_stride = payload_size;
  }
  if (!member_destination) {
    if (!trusted) {
      TI_ERROR_IF(dst_element_size != value_size,
                  "Vulkan native transform destination dtype does not match "
                  "value type.");
    }
    dst_stride = payload_size;
  }
  auto check_strided = [&](const char *role, std::size_t role_offset,
                           std::size_t role_stride) {
    TI_ERROR_IF(role_stride < payload_size,
                "Vulkan native transform {} stride is smaller than payload.",
                role);
    TI_ERROR_IF(role_offset % value_size != 0 ||
                    role_stride % value_size != 0,
                "Vulkan native transform {} offset/stride must align to value "
                "size.",
                role);
    TI_ERROR_IF(role_offset % sizeof(uint32_t) != 0 ||
                    role_stride % sizeof(uint32_t) != 0,
                "Vulkan native transform {} offset/stride must be "
                "uint32-word aligned.",
                role);
  };
  if (!trusted && member_source) {
    check_strided("source", src_offset, src_stride);
  }
  if (!trusted && member_destination) {
    check_strided("destination", dst_offset, dst_stride);
  }
  if (!trusted) {
    const auto &caps = device->get_caps();
    TI_ERROR_IF(value_type < 0 || value_type > 5 ||
                    ((value_type == 3 || value_type == 4) &&
                     !caps.get(DeviceCapability::spirv_has_int64)) ||
                    (value_type == 5 &&
                     !caps.get(DeviceCapability::spirv_has_float64)),
                "Vulkan native transform value type is not supported by this "
                "device.");
    TI_ERROR_IF(
        n > static_cast<std::size_t>(std::numeric_limits<uint32_t>::max()),
        "Vulkan native transform currently supports at most UINT32_MAX items.");
  }

  TI_ERROR_IF(lane_count && n > std::numeric_limits<size_t>::max() / lane_count,
              "Vulkan transform scalar count overflows address space");
  const size_t scalar_count = n * lane_count;
  if (!trusted) {
    TI_ERROR_IF(scalar_count >
                    static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
                "Vulkan native transform scalar item count exceeds UINT32_MAX.");
  }
  if (n == 0) {
    return {};
  }

  // Scalars in a root allocation need not start on an SSBO descriptor
  // boundary. Use the existing strided shader with an aligned enclosing view.
  const auto limits = device->get_storage_buffer_binding_limits();
  const auto alignment = limits.offset_alignment;
  TI_ERROR_IF(!alignment, "Vulkan transform requires storage buffer alignment");
  member_source = member_source || src_offset % alignment != 0;
  member_destination = member_destination || dst_offset % alignment != 0;
  const auto src_binding_offset = (src_offset / alignment) * alignment;
  const auto dst_binding_offset = (dst_offset / alignment) * alignment;
  const auto src_shader_offset = src_offset - src_binding_offset;
  const auto dst_shader_offset = dst_offset - dst_binding_offset;

  const bool use_dense_i32_affine =
      (value_type == 0 || value_type == 2) && lane_count == 1 &&
      !member_source && !member_destination &&
      get_environ_config("TI_VULKAN_TRANSFORM_DENSE_I32_AFFINE", 1) != 0;
  if (use_dense_i32_affine) {
    uint32_t scale_word = 0;
    uint32_t bias_word = 0;
    if (value_type == 0) {
      scale_word = static_cast<uint32_t>(static_cast<int32_t>(scale));
      bias_word = static_cast<uint32_t>(static_cast<int32_t>(bias));
    } else {
      scale_word = static_cast<uint32_t>(scale);
      bias_word = static_cast<uint32_t>(bias);
    }
    ShaderResourceSet *bindings = cache.cached_dense_i32_affine_resource_set();
    Pipeline *pipeline = cache.dense_i32_pipeline(device);
    std::array<uint32_t, 3> push_words{scale_word, bias_word,
                                       static_cast<uint32_t>(n)};
    const size_t src_bytes = n * value_size;
    const size_t dst_bytes = n * value_size;
    const uint32_t push_bytes =
        static_cast<uint32_t>(push_words.size() * sizeof(uint32_t));
    const uint32_t groups =
        static_cast<uint32_t>((n + kBlockSize - 1) / kBlockSize);
    const bool profiler_scopes = program && program->profiler != nullptr;
    cache.dense_i32_affine_replay.rw_buffer(bindings, 0, src_alloc,
                                            src_offset, src_bytes);
    cache.dense_i32_affine_replay.rw_buffer(bindings, 1, dst_alloc,
                                            dst_offset, dst_bytes);
    auto record_transform_dense =
        [src_alloc, dst_alloc, bindings, pipeline, src_offset, dst_offset,
         src_bytes, dst_bytes, push_words, push_bytes, groups, profiler_scopes](
            Device * /*op_device*/, CommandList *cmdlist) {
          dispatch_pipeline_with_push_constants(
              cmdlist, pipeline, bindings, push_words.data(), push_bytes,
              groups, 1, 1,
              profiler_scopes ? "vulkan_transform_i32_affine_dense" : nullptr);
          cmdlist->buffer_barrier(dst_alloc.get_ptr(dst_offset), dst_bytes);
        };
    VulkanCommandReplayKey command_key;
    command_key.push(30);
    command_key.push(static_cast<uint64_t>(value_type));
    command_key.push(src_alloc.alloc_id);
    command_key.push(vulkan_allocation_generation(src_alloc));
    command_key.push(src_offset);
    command_key.push(static_cast<uint64_t>(src_bytes));
    command_key.push(dst_alloc.alloc_id);
    command_key.push(vulkan_allocation_generation(dst_alloc));
    command_key.push(dst_offset);
    command_key.push(static_cast<uint64_t>(dst_bytes));
    command_key.push(groups);
    for (uint32_t word : push_words) {
      command_key.push(word);
    }
    command_key.push_ptr(pipeline);
    command_key.push_ptr(bindings);
    return {record_transform_dense, command_key, true};
  }

  std::array<uint32_t, 10> param_words{0, 0, 0, 0, 0, 0, 0, 0, 0, 1};
  if (value_type == 0) {
    param_words[0] = static_cast<uint32_t>(static_cast<int32_t>(scale));
    param_words[1] = static_cast<uint32_t>(static_cast<int32_t>(bias));
  } else if (value_type == 2) {
    param_words[0] = static_cast<uint32_t>(scale);
    param_words[1] = static_cast<uint32_t>(bias);
  } else if (value_type == 1) {
    float scale_f32 = static_cast<float>(scale);
    float bias_f32 = static_cast<float>(bias);
    std::memcpy(&param_words[0], &scale_f32, sizeof(param_words[0]));
    std::memcpy(&param_words[1], &bias_f32, sizeof(param_words[1]));
  } else {
    uint64_t scale_u64 = 0;
    uint64_t bias_u64 = 0;
    if (value_type == 4) {
      scale_u64 = static_cast<uint64_t>(static_cast<int64_t>(scale));
      bias_u64 = static_cast<uint64_t>(static_cast<int64_t>(bias));
    } else if (value_type == 5) {
      std::memcpy(&scale_u64, &scale, sizeof(scale_u64));
      std::memcpy(&bias_u64, &bias, sizeof(bias_u64));
    } else {
      scale_u64 = static_cast<uint64_t>(scale);
      bias_u64 = static_cast<uint64_t>(bias);
    }
    param_words[0] = static_cast<uint32_t>(scale_u64);
    param_words[1] = static_cast<uint32_t>(scale_u64 >> 32);
    param_words[2] = static_cast<uint32_t>(bias_u64);
    param_words[3] = static_cast<uint32_t>(bias_u64 >> 32);
  }
  param_words[4] = static_cast<uint32_t>(n);
  const uint32_t packed_stride_words =
      static_cast<uint32_t>(payload_size / sizeof(uint32_t));
  param_words[5] =
      member_source ? static_cast<uint32_t>(src_shader_offset / sizeof(uint32_t)) : 0;
  param_words[6] = member_source
                       ? static_cast<uint32_t>(src_stride / sizeof(uint32_t))
                       : packed_stride_words;
  param_words[7] = member_destination
                       ? static_cast<uint32_t>(dst_shader_offset / sizeof(uint32_t))
                       : 0;
  param_words[8] = member_destination
                       ? static_cast<uint32_t>(dst_stride / sizeof(uint32_t))
                       : packed_stride_words;
  param_words[9] = static_cast<uint32_t>(lane_count);

  ShaderResourceSet *bindings = cache.cached_affine_resource_set();
  const bool has_float64 =
      device->get_caps().get(DeviceCapability::spirv_has_float64) != 0;
  Pipeline *pipeline = cache.pipeline_for(device, value_type, has_float64);
  const size_t src_bytes =
      member_source ? strided_binding_bytes(n, payload_size, src_shader_offset,
                                            src_stride)
                    : scalar_count * value_size;
  const size_t dst_bytes =
      member_destination ? strided_binding_bytes(n, payload_size, dst_shader_offset,
                                                 dst_stride)
                         : scalar_count * value_size;
  TI_ERROR_IF(src_bytes > limits.max_range || dst_bytes > limits.max_range ||
                  src_bytes / sizeof(uint32_t) > std::numeric_limits<uint32_t>::max() ||
                  dst_bytes / sizeof(uint32_t) > std::numeric_limits<uint32_t>::max(),
              "Vulkan transform exceeds descriptor range or shader address ABI");
  const uint32_t push_bytes =
      static_cast<uint32_t>(param_words.size() * sizeof(uint32_t));
  const uint32_t groups =
      static_cast<uint32_t>((scalar_count + kBlockSize - 1) / kBlockSize);
  const bool profiler_scopes = program && program->profiler != nullptr;
  cache.affine_replay.rw_buffer(bindings, 0, src_alloc, src_binding_offset,
                                src_bytes);
  cache.affine_replay.rw_buffer(bindings, 1, dst_alloc, dst_binding_offset,
                                dst_bytes);

  auto record_transform_affine =
      [dst_alloc, bindings, pipeline, dst_binding_offset, dst_bytes,
       param_words, push_bytes, groups, profiler_scopes](
          Device * /*op_device*/, CommandList *cmdlist) {
        dispatch_pipeline_with_push_constants(
            cmdlist, pipeline, bindings, param_words.data(), push_bytes, groups,
            1, 1, profiler_scopes ? "vulkan_transform_affine" : nullptr);
        cmdlist->buffer_barrier(dst_alloc.get_ptr(dst_binding_offset),
                                dst_bytes);
      };
  VulkanCommandReplayKey command_key;
  command_key.push(31);
  command_key.push(static_cast<uint64_t>(value_type));
  command_key.push(static_cast<uint64_t>(lane_count));
  command_key.push(member_source ? 1 : 0);
  command_key.push(member_destination ? 1 : 0);
  command_key.push(src_alloc.alloc_id);
  command_key.push(vulkan_allocation_generation(src_alloc));
  command_key.push(src_binding_offset);
  command_key.push(static_cast<uint64_t>(src_bytes));
  command_key.push(dst_alloc.alloc_id);
  command_key.push(vulkan_allocation_generation(dst_alloc));
  command_key.push(dst_binding_offset);
  command_key.push(static_cast<uint64_t>(dst_bytes));
  command_key.push(groups);
  for (uint32_t word : param_words) {
    command_key.push(word);
  }
  command_key.push_ptr(pipeline);
  command_key.push_ptr(bindings);
  return {record_transform_affine, command_key, false};
}

class FixedVulkanTransform final : public NativeOperation {
 public:
  FixedVulkanTransform(Device &device, const TransformOperation &op)
      : device_(device), src_(op.src.pointer), dst_(op.dst.pointer) {
    if (op.size > std::numeric_limits<std::uint32_t>::max())
      throw std::invalid_argument("Transform exceeds its Vulkan uint32 shader ABI");
    const auto addressing = qualify_transform_addressing(Arch::vulkan, device, op);
    const std::size_t width = op.value_type < 3 ? 4 : 8;
    const auto record = transform_item_bytes(op);
    const auto bytes = op.size * record;
    if (bytes > device.get_storage_buffer_binding_limits().max_range)
      throw std::invalid_argument("Transform exceeds Vulkan descriptor range");
    const bool member = op.strategy == TransformStrategy::strided_scalar ||
                        !op.element_shape.empty();
    cache_.ensure_pipelines(&device);
    prepared_ = prepare_vulkan_transform(
        nullptr, &device, cache_, src_, dst_, op.size, record, record, op.value_type,
        record / width, src_.offset + addressing.src_offset, addressing.src_stride,
        dst_.offset + addressing.dst_offset, addressing.dst_stride, op.scale,
        op.bias, member, member);
  }
  Arch arch() const override { return Arch::vulkan; }
  Device &device() const override { return device_; }
  std::size_t workspace_bytes() const override { return cache_.allocated_bytes(); }
  void record_vulkan(Device *device, CommandList *commands) override {
    prepared_.record(device, commands);
  }
  NativeVulkanRecordingRequirements vulkan_recording_requirements() const override {
    NativeVulkanRecordingRequirements result;
    result.buffers = std::vector<DeviceAllocation>{src_, dst_};
    return result;
  }
 private:
  Device &device_;
  DevicePtr src_, dst_;
  VulkanTransformCache cache_;
  VulkanPreparedTransform prepared_;
};

std::size_t vulkan_transform_affine_storage_impl(
    Program *program,
    DeviceAllocation src_alloc,
    DeviceAllocation dst_alloc,
    std::size_t n,
    std::size_t src_element_size,
    std::size_t dst_element_size,
    int value_type,
    int lane_count,
    std::size_t src_offset,
    std::size_t src_stride,
    std::size_t dst_offset,
    std::size_t dst_stride,
    double scale,
    double bias,
    bool member_source,
    bool member_destination,
    bool trusted = false) {
  if (!trusted) {
    TI_ERROR_IF(program->compile_config().arch != Arch::vulkan,
                "Vulkan native transform is only available on Vulkan.");
  }
  Device *device = program->get_compute_device();
  TI_ERROR_IF(!device, "Vulkan native transform requires a compute device.");
  auto cache_lease = get_transform_cache(program, device);
  auto &cache = *cache_lease;
  auto prepared = prepare_vulkan_transform(
      program, device, cache, src_alloc, dst_alloc, n, src_element_size,
      dst_element_size, value_type, lane_count, src_offset, src_stride,
      dst_offset, dst_stride, scale, bias, member_source, member_destination,
      trusted);
  if (!prepared.record)
    return 0;
  auto &replay = prepared.dense ? cache.dense_i32_affine_command_replay
                               : cache.affine_command_replay;
  if (!replay.submit_or_record(program, device, prepared.key,
                               program->profiler != nullptr, prepared.record))
    program->enqueue_compute_op_lambda(prepared.record, {});
  return cache.cached_bytes;
}

std::size_t vulkan_transform_affine_ndarray_impl(Program *program,
                                                 Ndarray *src,
                                                 Ndarray *dst,
                                                 int value_type,
                                                 int lane_count,
                                                 std::size_t src_offset,
                                                 std::size_t src_stride,
                                                 std::size_t dst_offset,
                                                  std::size_t dst_stride,
                                                  double scale,
                                                  double bias,
                                                  bool member_source,
                                                  bool member_destination,
                                                  bool trusted = false) {
  if (!trusted) {
    TI_ERROR_IF(!src || !dst, "Vulkan native transform received null ndarray.");
    TI_ERROR_IF(src->get_nelement() != dst->get_nelement(),
                "Vulkan native transform source and destination sizes differ.");
    if (member_source || member_destination) {
      if (lane_count == 1) {
        check_vulkan_transform_strided_request(src, dst, value_type, src_offset,
                                               src_stride, dst_offset,
                                               dst_stride);
      } else {
        check_vulkan_transform_packed_strided_request(
            src, dst, value_type, lane_count, src_offset, src_stride, dst_offset,
            dst_stride);
      }
    } else {
      const std::size_t value_size = vulkan_transform_value_size(value_type);
      TI_ERROR_IF(src->get_element_size() != dst->get_element_size(),
                  "Vulkan native transform source and destination dtypes "
                  "differ.");
      TI_ERROR_IF(src->get_element_size() != value_size,
                  "Vulkan native transform dtype does not match value type.");
    }
  }
  return vulkan_transform_affine_storage_impl(
      program, src->ndarray_alloc_, dst->ndarray_alloc_, src->get_nelement(),
      src->get_element_size(), dst->get_element_size(), value_type, lane_count,
      src_offset, src_stride, dst_offset, dst_stride, scale, bias,
      member_source, member_destination, trusted);
}

VulkanPreparedTransform prepare_vulkan_indexed_transform(
    Program *program,
    Device *device,
    VulkanTransformCache &cache,
    const IndexedTransformOperation &op) {
  validate_indexed_transform_operation(*device, op);
  const auto maximum = std::numeric_limits<std::uint32_t>::max();
  TI_ERROR_IF(op.src_size > maximum || op.index_size > maximum ||
                  op.dst_size > maximum,
              "Indexed transform exceeds its Vulkan uint32 shader ABI");
  const auto limits = device->get_storage_buffer_binding_limits();
  TI_ERROR_IF(!limits.offset_alignment,
              "Indexed transform requires storage-buffer alignment");
  const std::array<const NativeArrayBinding *, 5> arrays{
      &op.src, &op.indices, &op.dst, &op.transformed, &op.gathered};
  std::array<std::uint32_t, 10> push{0, 0,
      static_cast<std::uint32_t>(op.index_size),
      static_cast<std::uint32_t>(op.src_size),
      static_cast<std::uint32_t>(op.dst_size)};
  std::array<std::size_t, 5> offsets{}, bytes{};
  std::array<NativeStorageRange, 5> ranges;
  for (std::size_t i = 0; i < arrays.size(); ++i) {
    const auto &array = *arrays[i];
    validate_native_shader_storage(Arch::vulkan, array.pointer);
    ranges[i] = resolve_native_storage_range(Arch::vulkan, array.pointer,
                                             array.bytes);
    TI_ERROR_IF(array.pointer.offset % 4,
                "Indexed transform requires uint32-word alignment");
    offsets[i] = (array.pointer.offset / limits.offset_alignment) *
                 limits.offset_alignment;
    const auto head = array.pointer.offset - offsets[i];
    TI_ERROR_IF(head % 4 || head > limits.max_range ||
                    array.bytes > limits.max_range - head ||
                    head / 4 + array.bytes / 4 > maximum,
                "Indexed transform exceeds Vulkan descriptor/shader range");
    bytes[i] = head + array.bytes;
    push[5 + i] = static_cast<std::uint32_t>(head / 4);
  }
  validate_native_disjoint_writes(
      {ranges[0], ranges[1]},
      {{ranges[2], std::nullopt}, {ranges[3], std::nullopt},
       {ranges[4], std::nullopt}});
  if (op.value_type == 1) {
    const float scale = op.scale, bias = op.bias;
    std::memcpy(&push[0], &scale, sizeof(scale));
    std::memcpy(&push[1], &bias, sizeof(bias));
  } else if (op.value_type == 0) {
    push[0] = static_cast<std::uint32_t>(static_cast<std::int32_t>(op.scale));
    push[1] = static_cast<std::uint32_t>(static_cast<std::int32_t>(op.bias));
  } else {
    push[0] = static_cast<std::uint32_t>(op.scale);
    push[1] = static_cast<std::uint32_t>(op.bias);
  }
  auto *pipeline = cache.indexed_pipeline_for(device, op.value_type);
  auto *bindings = cache.cached_indexed_affine_resource_set();
  VulkanCommandReplayKey key;
  key.push(33);
  key.push(static_cast<std::uint64_t>(op.value_type));
  for (std::size_t i = 0; i < arrays.size(); ++i) {
    cache.indexed_affine_replay.rw_buffer(bindings, i, arrays[i]->pointer,
                                          offsets[i], bytes[i]);
    push_vulkan_command_key_range(key, arrays[i]->pointer, offsets[i], bytes[i]);
  }
  const auto groups = static_cast<std::uint32_t>(
      (std::max(op.src_size, op.index_size) + kBlockSize - 1) / kBlockSize);
  key.push(groups);
  for (auto word : push) key.push(word);
  key.push_ptr(pipeline);
  key.push_ptr(bindings);
  const bool profiler = program && program->profiler;
  const std::array<std::pair<DevicePtr, std::size_t>, 3> outputs{{
      {op.dst.pointer, op.dst.bytes}, {op.transformed.pointer, op.transformed.bytes},
      {op.gathered.pointer, op.gathered.bytes}}};
  auto record = [pipeline, bindings, push, groups, profiler, outputs](
                    Device *, CommandList *commands) {
    dispatch_pipeline_with_push_constants(
        commands, pipeline, bindings, push.data(), sizeof(push), groups, 1, 1,
        profiler ? "vulkan_transform_indexed_affine" : nullptr);
    for (const auto &output : outputs)
      commands->buffer_barrier(output.first, output.second);
  };
  return {record, key, false};
}

class FixedVulkanIndexedTransform final : public NativeOperation {
 public:
  FixedVulkanIndexedTransform(Device &device, const IndexedTransformOperation &op)
      : device_(device) {
    prepared_ = prepare_vulkan_indexed_transform(nullptr, &device, cache_, op);
    for (const auto *array : {&op.src, &op.indices, &op.dst,
                              &op.transformed, &op.gathered})
      buffers_.push_back(array->pointer);
  }
  Arch arch() const override { return Arch::vulkan; }
  Device &device() const override { return device_; }
  std::size_t workspace_bytes() const override { return cache_.allocated_bytes(); }
  void record_vulkan(Device *device, CommandList *commands) override {
    prepared_.record(device, commands);
  }
  NativeVulkanRecordingRequirements vulkan_recording_requirements() const override {
    NativeVulkanRecordingRequirements result;
    result.buffers = buffers_;
    return result;
  }
 private:
  Device &device_;
  std::vector<DeviceAllocation> buffers_;
  VulkanTransformCache cache_;
  VulkanPreparedTransform prepared_;
};

std::size_t vulkan_transform_indexed_affine_ndarray_impl(
    Program *program, Ndarray *src, Ndarray *transformed, Ndarray *indices,
    Ndarray *gathered, Ndarray *dst, int value_type, double scale, double bias) {
  TI_ERROR_IF(program->compile_config().arch != Arch::vulkan,
              "Indexed transform requires Vulkan");
  auto binding = [](Ndarray *array) {
    TI_ERROR_IF(!array || array->shape.size() != 1 ||
                    !array->get_element_shape().empty(),
                "Indexed transform requires packed scalar 1D ndarrays");
    return NativeArrayBinding{
        array->ndarray_alloc_.get_ptr(0),
        array->get_nelement() * array->get_element_size(),
        array->get_element_data_type(),
        {array->get_nelement()}, {}, 0};
  };
  const auto source = binding(src), intermediate = binding(transformed);
  const auto index = binding(indices), selected = binding(gathered);
  const auto destination = binding(dst);
  IndexedTransformOperation op{source.shape[0], index.shape[0],
      destination.shape[0], value_type, scale, bias, source, intermediate,
      index, selected, destination};
  auto *device = program->get_compute_device();
  TI_ERROR_IF(!device, "Indexed transform requires a compute device");
  auto lease = get_transform_cache(program, device);
  auto &cache = *lease;
  auto prepared = prepare_vulkan_indexed_transform(program, device, cache, op);
  if (!cache.indexed_affine_command_replay.submit_or_record(
          program, device, prepared.key, program->profiler != nullptr,
          prepared.record))
    program->enqueue_compute_op_lambda(prepared.record, {});
  return cache.cached_bytes;
}

std::size_t vulkan_add_merge_storage_impl(Program *program,
                                          DeviceAllocation src_alloc,
                                          DeviceAllocation dst_alloc,
                                          size_t n,
                                          size_t src_element_size,
                                          size_t dst_element_size,
                                          int value_type,
                                          size_t src_offset,
                                          size_t src_stride,
                                          size_t dst_offset,
                                          size_t dst_stride) {
  TI_ERROR_IF(program->compile_config().arch != Arch::vulkan,
              "Vulkan native add-merge is only available on Vulkan.");
  const size_t value_size = vulkan_transform_value_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "Vulkan native add-merge received an unsupported value type.");
  TI_ERROR_IF(src_element_size < value_size || dst_element_size < value_size,
              "Vulkan native add-merge element size is smaller than value "
              "size.");
  TI_ERROR_IF(src_offset % value_size != 0 || src_stride % value_size != 0 ||
                  dst_offset % value_size != 0 ||
                  dst_stride % value_size != 0,
              "Vulkan native add-merge offsets and strides must align to "
              "value size.");
  if (n == 0) {
    return 0;
  }
  TI_ERROR_IF(n > static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native add-merge currently supports at most UINT32_MAX "
              "items.");
  TI_ERROR_IF((src_stride != 0 && src_stride < value_size) ||
                  dst_stride < value_size,
              "Vulkan native add-merge stride is smaller than value size.");
  Device *device = program->get_compute_device();
  TI_ERROR_IF(!device,
              "Vulkan native add-merge requires a compute device.");
  auto cache_lease = get_add_merge_cache(program, device);
  auto &cache = *cache_lease;
  const uint32_t src_offset_items =
      static_cast<uint32_t>(src_offset / value_size);
  const uint32_t src_stride_items =
      static_cast<uint32_t>(src_stride / value_size);
  const uint32_t dst_offset_items =
      static_cast<uint32_t>(dst_offset / value_size);
  const uint32_t dst_stride_items =
      static_cast<uint32_t>(dst_stride / value_size);
  const std::array<uint32_t, 6> param_words{
      static_cast<uint32_t>(n), src_offset_items, src_stride_items,
      dst_offset_items, dst_stride_items, 0};
  const bool has_float64 =
      program->get_device_caps().get(DeviceCapability::spirv_has_float64) != 0;
  Pipeline *pipeline = cache.pipeline_for(device, value_type, has_float64);
  ShaderResourceSet *bindings = cache.cached_resource_set();
  const size_t src_bytes =
      strided_binding_bytes(n, value_size, src_offset, src_stride);
  const size_t dst_bytes =
      strided_binding_bytes(n, value_size, dst_offset, dst_stride);
  const uint32_t push_bytes =
      static_cast<uint32_t>(param_words.size() * sizeof(uint32_t));
  const uint32_t groups =
      static_cast<uint32_t>((n + kBlockSize - 1) / kBlockSize);
  const bool profiler_scopes = program->profiler != nullptr;
  cache.binding_replay.rw_buffer(bindings, 0, src_alloc, 0, src_bytes);
  cache.binding_replay.rw_buffer(bindings, 1, dst_alloc, 0, dst_bytes);
  auto record_add_merge =
      [dst_alloc, bindings, pipeline, dst_bytes, param_words, push_bytes,
       groups, profiler_scopes](Device * /*op_device*/, CommandList *cmdlist) {
        dispatch_pipeline_with_push_constants(
            cmdlist, pipeline, bindings, param_words.data(), push_bytes,
            groups, 1, 1, profiler_scopes ? "vulkan_add_merge" : nullptr);
        cmdlist->buffer_barrier(dst_alloc.get_ptr(0), dst_bytes);
      };
  VulkanCommandReplayKey command_key;
  command_key.push(32);
  command_key.push(static_cast<uint64_t>(value_type));
  command_key.push(src_alloc.alloc_id);
  command_key.push(vulkan_allocation_generation(src_alloc));
  command_key.push(static_cast<uint64_t>(src_bytes));
  command_key.push(dst_alloc.alloc_id);
  command_key.push(vulkan_allocation_generation(dst_alloc));
  command_key.push(static_cast<uint64_t>(dst_bytes));
  command_key.push(groups);
  for (uint32_t word : param_words) {
    command_key.push(word);
  }
  command_key.push_ptr(pipeline);
  command_key.push_ptr(bindings);
  if (!cache.command_replay.submit_or_record(program, device, command_key,
                                             profiler_scopes,
                                             record_add_merge)) {
    program->enqueue_compute_op_lambda(record_add_merge, {});
  }
  return 0;
}

std::size_t vulkan_add_merge_ndarray_impl(Program *program,
                                          Ndarray *src,
                                          Ndarray *dst,
                                          int value_type,
                                          std::size_t src_offset,
                                          std::size_t src_stride,
                                          std::size_t dst_offset,
                                          std::size_t dst_stride) {
  TI_ERROR_IF(!src || !dst, "Vulkan native add-merge received null ndarray.");
  TI_ERROR_IF(src->shape.size() != 1 || dst->shape.size() != 1,
              "Vulkan native add-merge expects 1D ndarrays.");
  TI_ERROR_IF(src->get_nelement() != dst->get_nelement(),
              "Vulkan native add-merge source and destination sizes differ.");
  const size_t value_size = vulkan_transform_value_size(value_type);
  TI_ERROR_IF(src_stride < value_size || dst_stride < value_size,
              "Vulkan native add-merge received an invalid stride.");
  return vulkan_add_merge_storage_impl(
      program, src->ndarray_alloc_, dst->ndarray_alloc_, src->get_nelement(),
      src->get_element_size(), dst->get_element_size(), value_type, src_offset,
      src_stride, dst_offset, dst_stride);
}
}  // namespace

namespace gfx {
std::shared_ptr<NativeOperation> prepare_vulkan_indexed_transform_operation(
    Device &device, const IndexedTransformOperation &operation) {
  return std::make_shared<FixedVulkanIndexedTransform>(device, operation);
}
std::shared_ptr<NativeOperation> prepare_vulkan_transform_operation(
    Device &device, const TransformOperation &operation) {
  return std::make_shared<FixedVulkanTransform>(device, operation);
}
}  // namespace gfx

bool Program::vulkan_add_merge_available() const {
  return compile_config().arch == Arch::vulkan;
}

bool Program::vulkan_add_merge_value_type_available(int value_type) const {
  if (compile_config().arch != Arch::vulkan) {
    return false;
  }
  if (value_type >= 0 && value_type <= 4) {
    return true;
  }
  if (value_type == 5) {
    return const_cast<Program *>(this)
               ->get_device_caps()
               .get(DeviceCapability::spirv_has_float64) != 0;
  }
  return false;
}

std::size_t Program::vulkan_add_merge_ndarray(Ndarray *src,
                                              Ndarray *dst,
                                              int value_type) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(!vulkan_add_merge_value_type_available(value_type),
              "Vulkan native add-merge does not support the requested value "
              "type.");
  const size_t value_size = vulkan_transform_value_size(value_type);
  TI_ERROR_IF(!src || !dst, "Vulkan native add-merge received null ndarray.");
  TI_ERROR_IF(src->shape.size() != 1 || dst->shape.size() != 1,
              "Vulkan native add-merge expects 1D ndarrays.");
  TI_ERROR_IF(src->get_nelement() != dst->get_nelement(),
              "Vulkan native add-merge source and destination sizes differ.");
  const size_t src_element_size = src->get_element_size();
  const size_t dst_element_size = dst->get_element_size();
  TI_ERROR_IF(src_element_size != dst_element_size ||
                  src_element_size < value_size ||
                  src_element_size % value_size != 0,
              "Vulkan native add-merge payload does not match value type.");
  const size_t scalar_items =
      src->get_nelement() * (src_element_size / value_size);
  return vulkan_add_merge_storage_impl(
      this, src->ndarray_alloc_, dst->ndarray_alloc_, scalar_items, value_size,
      value_size, value_type, 0, value_size, 0, value_size);
}

std::size_t Program::vulkan_add_merge_strided_ndarray(
    Ndarray *src,
    Ndarray *dst,
    int value_type,
    std::size_t src_offset,
    std::size_t src_stride,
    std::size_t dst_offset,
    std::size_t dst_stride) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(!vulkan_add_merge_value_type_available(value_type),
              "Vulkan native strided add-merge does not support the requested "
              "value type.");
  return vulkan_add_merge_ndarray_impl(this, src, dst, value_type, src_offset,
                                       src_stride, dst_offset, dst_stride);
}

std::size_t Program::vulkan_add_merge_dense_field(Ndarray *src,
                                                  SNode *dst,
                                                  int value_type,
                                                  std::size_t n) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native dense field add-merge is only available on "
              "Vulkan.");
  TI_ERROR_IF(!src || !dst,
              "Vulkan native dense field add-merge received a null input.");
  TI_ERROR_IF(!vulkan_add_merge_value_type_available(value_type),
              "Vulkan native dense field add-merge does not support the "
              "requested value type.");
  const size_t value_size = vulkan_transform_value_size(value_type);
  TI_ERROR_IF(src->shape.size() != 1 || src->get_nelement() != n ||
                  src->get_element_size() != value_size,
              "Vulkan native dense field add-merge source shape or dtype "
              "mismatch.");
  DevicePtr dst_ptr = get_dense_field_device_ptr(dst);
  const size_t dst_stride = get_dense_field_stride(dst, value_size);
  DeviceAllocation dst_alloc{dst_ptr.device, dst_ptr.alloc_id};
  return vulkan_add_merge_storage_impl(
      this, src->ndarray_alloc_, dst_alloc, n, value_size, value_size,
      value_type, 0, value_size, dst_ptr.offset, dst_stride);
}

std::size_t Program::vulkan_add_merge_dense_field_packed(SNode *src,
                                                         SNode *dst,
                                                         int value_type,
                                                         std::size_t n,
                                                         int lane_count) {
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native packed dense field add-merge is only available "
              "on Vulkan.");
  TI_ERROR_IF(!src || !dst,
              "Vulkan native packed dense field add-merge received a null "
              "field.");
  TI_ERROR_IF(!vulkan_add_merge_value_type_available(value_type),
              "Vulkan native packed dense field add-merge does not support "
              "the requested value type.");
  TI_ERROR_IF(lane_count <= 0,
              "Vulkan native packed dense field add-merge received an invalid "
              "lane count.");
  const size_t value_size = vulkan_transform_value_size(value_type);
  const size_t lanes = static_cast<size_t>(lane_count);
  TI_ERROR_IF(n > std::numeric_limits<size_t>::max() / lanes,
              "Vulkan native packed dense field add-merge received an "
              "oversized request.");
  const size_t scalar_items = n * lanes;
  if (scalar_items == 0) {
    return 0;
  }
  const size_t expected_stride = lanes * value_size;
  DevicePtr src_ptr = get_dense_field_device_ptr(src);
  DevicePtr dst_ptr = get_dense_field_device_ptr(dst);
  const size_t src_stride = get_dense_field_stride(src, value_size);
  const size_t dst_stride = get_dense_field_stride(dst, value_size);
  TI_ERROR_IF(src_stride != expected_stride || dst_stride != expected_stride,
              "Vulkan native packed dense field add-merge expects packed "
              "contiguous dense MatrixField gradients.");
  DeviceAllocation src_alloc{src_ptr.device, src_ptr.alloc_id};
  DeviceAllocation dst_alloc{dst_ptr.device, dst_ptr.alloc_id};
  return vulkan_add_merge_storage_impl(
      this, src_alloc, dst_alloc, scalar_items, value_size, value_size,
      value_type, src_ptr.offset, value_size, dst_ptr.offset, value_size);
}

std::size_t Program::vulkan_add_scalar_field_to_dense_field(SNode *src,
                                                            SNode *dst,
                                                            int value_type,
                                                            std::size_t n) {
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native scalar-to-dense add is only available on "
              "Vulkan.");
  TI_ERROR_IF(!src || !dst,
              "Vulkan native scalar-to-dense add received a null field.");
  TI_ERROR_IF(!vulkan_add_merge_value_type_available(value_type),
              "Vulkan native scalar-to-dense add does not support the "
              "requested value type.");
  const size_t value_size = vulkan_transform_value_size(value_type);
  DevicePtr src_ptr = get_dense_field_device_ptr(src);
  DevicePtr dst_ptr = get_dense_field_device_ptr(dst);
  const size_t dst_stride = get_dense_field_stride(dst, value_size);
  DeviceAllocation src_alloc{src_ptr.device, src_ptr.alloc_id};
  DeviceAllocation dst_alloc{dst_ptr.device, dst_ptr.alloc_id};
  return vulkan_add_merge_storage_impl(
      this, src_alloc, dst_alloc, n, value_size, value_size, value_type,
      src_ptr.offset, 0, dst_ptr.offset, dst_stride);
}

std::size_t Program::vulkan_transform_affine_ndarray(Ndarray *src,
                                                     Ndarray *dst,
                                                     int value_type,
                                                     double scale,
                                                     double bias) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  return vulkan_transform_affine_ndarray_impl(
      this, src, dst, value_type, 1, 0,
      vulkan_transform_value_size(value_type), 0,
      vulkan_transform_value_size(value_type), scale, bias, false, false);
}

std::size_t Program::vulkan_transform_affine_ndarray_trusted(Ndarray *src,
                                                             Ndarray *dst,
                                                             int value_type,
                                                             double scale,
                                                             double bias) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  const size_t value_size = vulkan_transform_value_size(value_type);
  return vulkan_transform_affine_ndarray_impl(
      this, src, dst, value_type, 1, 0, value_size, 0, value_size, scale, bias,
      false, false, true);
}

std::size_t Program::vulkan_transform_indexed_affine_ndarray(Ndarray *src,
                                                              Ndarray *transformed,
                                                              Ndarray *indices,
                                                              Ndarray *gathered,
                                                              Ndarray *dst,
                                                              int value_type,
                                                              double scale,
                                                              double bias) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  return vulkan_transform_indexed_affine_ndarray_impl(
      this, src, transformed, indices, gathered, dst, value_type, scale, bias);
}

std::size_t Program::vulkan_transform_affine_member_ndarray(
    Ndarray *src,
    Ndarray *dst,
    int value_type,
    std::size_t offset,
    std::size_t stride,
    double scale,
    double bias) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  return vulkan_transform_affine_ndarray_impl(
      this, src, dst, value_type, 1, offset, stride, 0,
      vulkan_transform_value_size(value_type), scale, bias, true, false);
}

std::size_t Program::vulkan_transform_affine_strided_ndarray(
    Ndarray *src,
    Ndarray *dst,
    int value_type,
    std::size_t src_offset,
    std::size_t src_stride,
    std::size_t dst_offset,
    std::size_t dst_stride,
    double scale,
    double bias) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  return vulkan_transform_affine_ndarray_impl(
      this, src, dst, value_type, 1, src_offset, src_stride, dst_offset,
      dst_stride, scale, bias, true, true);
}

std::size_t Program::vulkan_transform_affine_strided_ndarray_trusted(
    Ndarray *src,
    Ndarray *dst,
    int value_type,
    std::size_t src_offset,
    std::size_t src_stride,
    std::size_t dst_offset,
    std::size_t dst_stride,
    double scale,
    double bias) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  return vulkan_transform_affine_ndarray_impl(
      this, src, dst, value_type, 1, src_offset, src_stride, dst_offset,
      dst_stride, scale, bias, true, true, true);
}

std::size_t Program::vulkan_transform_affine_packed_strided_ndarray(
    Ndarray *src,
    Ndarray *dst,
    int value_type,
    int lane_count,
    std::size_t src_offset,
    std::size_t src_stride,
    std::size_t dst_offset,
    std::size_t dst_stride,
    double scale,
    double bias) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  return vulkan_transform_affine_ndarray_impl(
      this, src, dst, value_type, lane_count, src_offset, src_stride,
      dst_offset, dst_stride, scale, bias, true, true);
}

std::size_t Program::vulkan_transform_affine_dense_field(SNode *src,
                                                         SNode *dst,
                                                         int value_type,
                                                         std::size_t n,
                                                         double scale,
                                                         double bias) {
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native dense field transform is only available on "
              "Vulkan.");
  TI_ERROR_IF(!src || !dst,
              "Vulkan native dense field transform received null field.");
  const size_t value_size = vulkan_transform_value_size(value_type);
  DevicePtr src_ptr = get_dense_field_device_ptr(src);
  DevicePtr dst_ptr = get_dense_field_device_ptr(dst);
  const size_t src_stride = get_dense_field_stride(src, value_size);
  const size_t dst_stride = get_dense_field_stride(dst, value_size);
  DeviceAllocation src_alloc{src_ptr.device, src_ptr.alloc_id};
  DeviceAllocation dst_alloc{dst_ptr.device, dst_ptr.alloc_id};
  const bool contiguous = src_stride == value_size && dst_stride == value_size;
  return vulkan_transform_affine_storage_impl(
      this, src_alloc, dst_alloc, n, value_size, value_size, value_type, 1,
      src_ptr.offset, src_stride, dst_ptr.offset, dst_stride, scale, bias,
      !contiguous, !contiguous);
}

std::size_t Program::vulkan_transform_affine_dense_field_trusted(SNode *src,
                                                                 SNode *dst,
                                                                 int value_type,
                                                                 std::size_t n,
                                                                 double scale,
                                                                 double bias) {
  const size_t value_size = vulkan_transform_value_size(value_type);
  DevicePtr src_ptr = get_dense_field_device_ptr(src);
  DevicePtr dst_ptr = get_dense_field_device_ptr(dst);
  const size_t src_stride = get_dense_field_stride(src, value_size);
  const size_t dst_stride = get_dense_field_stride(dst, value_size);
  DeviceAllocation src_alloc{src_ptr.device, src_ptr.alloc_id};
  DeviceAllocation dst_alloc{dst_ptr.device, dst_ptr.alloc_id};
  const bool contiguous = src_stride == value_size && dst_stride == value_size;
  return vulkan_transform_affine_storage_impl(
      this, src_alloc, dst_alloc, n, value_size, value_size, value_type, 1,
      src_ptr.offset, src_stride, dst_ptr.offset, dst_stride, scale, bias,
      !contiguous, !contiguous, true);
}

std::size_t Program::vulkan_transform_affine_dense_field_packed(
    SNode *src,
    SNode *dst,
    int value_type,
    std::size_t n,
    int lane_count,
    double scale,
    double bias) {
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native packed dense field transform is only available "
              "on Vulkan.");
  TI_ERROR_IF(!src || !dst,
              "Vulkan native packed dense field transform received null "
              "field.");
  const size_t value_size = vulkan_transform_value_size(value_type);
  TI_ERROR_IF(value_size == 0 || lane_count <= 0,
              "Vulkan native packed dense field transform received an "
              "invalid value type or lane count.");
  const size_t item_bytes = value_size * static_cast<size_t>(lane_count);
  DevicePtr src_ptr = get_dense_field_device_ptr(src);
  DevicePtr dst_ptr = get_dense_field_device_ptr(dst);
  TI_ERROR_IF(get_dense_field_stride(src, value_size) != item_bytes ||
                  get_dense_field_stride(dst, value_size) != item_bytes,
              "Vulkan native packed dense field transform expects a packed "
              "contiguous MatrixField layout.");
  DeviceAllocation src_alloc{src_ptr.device, src_ptr.alloc_id};
  DeviceAllocation dst_alloc{dst_ptr.device, dst_ptr.alloc_id};
  return vulkan_transform_affine_storage_impl(
      this, src_alloc, dst_alloc, n, item_bytes, item_bytes, value_type,
      lane_count, src_ptr.offset, item_bytes, dst_ptr.offset, item_bytes, scale,
      bias, true, true);
}

std::size_t Program::vulkan_zero_dense_field(SNode *dst,
                                             int value_type,
                                             std::size_t n) {
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native dense field zero-fill is only available on "
              "Vulkan.");
  TI_ERROR_IF(!dst, "Vulkan native dense field zero-fill received null field.");
  const size_t value_size = vulkan_transform_value_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "Vulkan native dense field zero-fill received an unsupported "
              "value type.");
  DevicePtr dst_ptr = get_dense_field_device_ptr(dst);
  const size_t dst_stride = get_dense_field_stride(dst, value_size);
  TI_ERROR_IF(dst_stride < value_size,
              "Vulkan native dense field zero-fill received an invalid field "
              "stride.");
  if (n == 0) {
    return 0;
  }
  DeviceAllocation dst_alloc{dst_ptr.device, dst_ptr.alloc_id};
  TI_ERROR_IF(!dst_alloc.device,
              "Vulkan native dense field zero-fill received null storage.");
  if (dst_stride == value_size) {
    Device *device = program_impl_->get_compute_device();
    TI_ERROR_IF(!device,
                "Vulkan native dense field zero-fill requires a compute "
                "device.");
    const size_t dst_bytes = n * value_size;
    auto record_zero = [dst_alloc, dst_offset = dst_ptr.offset, dst_bytes](
                           Device * /*op_device*/, CommandList *cmdlist) {
      cmdlist->buffer_fill(dst_alloc.get_ptr(dst_offset), dst_bytes, 0);
      cmdlist->buffer_barrier(dst_alloc.get_ptr(dst_offset), dst_bytes);
    };
    enqueue_compute_op_lambda(record_zero, {});
    return 0;
  }
  return vulkan_transform_affine_storage_impl(
      this, dst_alloc, dst_alloc, n, value_size, value_size, value_type, 1,
      dst_ptr.offset, dst_stride, dst_ptr.offset, dst_stride, 0.0, 0.0, true,
      true);
}

std::size_t Program::vulkan_zero_dense_fields(
    const std::vector<SNode *> &dsts,
    const std::vector<int> &value_types,
    const std::vector<std::size_t> &ns) {
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native dense field zero-fill is only available on "
              "Vulkan.");
  TI_ERROR_IF(dsts.size() != value_types.size() || dsts.size() != ns.size(),
              "Vulkan native dense field zero-fill batch received mismatched "
              "inputs.");
  struct FillRange {
    DeviceAllocation alloc;
    std::size_t offset{0};
    std::size_t bytes{0};
  };
  std::vector<FillRange> fills;
  fills.reserve(dsts.size());
  for (std::size_t i = 0; i < dsts.size(); ++i) {
    SNode *dst = dsts[i];
    TI_ERROR_IF(!dst,
                "Vulkan native dense field zero-fill batch received null "
                "field.");
    const size_t value_size = vulkan_transform_value_size(value_types[i]);
    TI_ERROR_IF(value_size == 0,
                "Vulkan native dense field zero-fill batch received an "
                "unsupported value type.");
    DevicePtr dst_ptr = get_dense_field_device_ptr(dst);
    const size_t dst_stride = get_dense_field_stride(dst, value_size);
    TI_ERROR_IF(dst_stride < value_size,
                "Vulkan native dense field zero-fill batch received an "
                "invalid field stride.");
    if (ns[i] == 0) {
      continue;
    }
    TI_ERROR_IF(dst_stride != value_size,
                "Vulkan native dense field zero-fill batch currently supports "
                "only contiguous dense fields.");
    DeviceAllocation dst_alloc{dst_ptr.device, dst_ptr.alloc_id};
    TI_ERROR_IF(!dst_alloc.device,
                "Vulkan native dense field zero-fill batch received null "
                "storage.");
    fills.push_back(FillRange{dst_alloc, dst_ptr.offset, ns[i] * value_size});
  }
  if (fills.empty()) {
    return 0;
  }
  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(!device,
              "Vulkan native dense field zero-fill batch requires a compute "
              "device.");
  auto record_zero = [fills = std::move(fills)](
                         Device * /*op_device*/, CommandList *cmdlist) {
    for (const auto &fill : fills) {
      cmdlist->buffer_fill(fill.alloc.get_ptr(fill.offset), fill.bytes, 0);
    }
    for (const auto &fill : fills) {
      cmdlist->buffer_barrier(fill.alloc.get_ptr(fill.offset), fill.bytes);
    }
  };
  enqueue_compute_op_lambda(record_zero, {});
  return 0;
}

}  // namespace taichi::lang

#endif  // TI_WITH_VULKAN
