#include "taichi/program/primitives/vulkan/vulkan_primitive_support.h"

#if defined(TI_WITH_VULKAN)

namespace taichi::lang {
using namespace vulkan_primitive_detail;

namespace {
static const uint32_t kGatherU32ByI32Spv[] =
#include "taichi/program/vulkan_sort_shaders/gather_u32_by_i32.comp.spv.h"
    ;
static const uint32_t kScatterU32ByI32Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_u32_by_i32.comp.spv.h"
    ;
static const uint32_t kScatterDenseU32ByI32Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_dense_u32_by_i32.comp.spv.h"
    ;
static const uint32_t kGatherStridedU32ByI32Spv[] =
#include "taichi/program/vulkan_sort_shaders/gather_strided_u32_by_i32.comp.spv.h"
    ;
static const uint32_t kScatterStridedU32ByI32Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_strided_u32_by_i32.comp.spv.h"
    ;
static const uint32_t kScatterAddI32ByI32Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_add_i32_by_i32.comp.spv.h"
    ;
static const uint32_t kScatterAddF32ByI32Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_add_f32_by_i32.comp.spv.h"
    ;
static const uint32_t kScatterAddF32ByI32CasSpv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_add_f32_by_i32_cas.comp.spv.h"
    ;
static const uint32_t kScatterAddU32ByI32Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_add_u32_by_i32.comp.spv.h"
    ;
static const uint32_t kScatterAddU64ByI32Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_add_u64_by_i32.comp.spv.h"
    ;
static const uint32_t kScatterAddI64ByI32Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_add_i64_by_i32.comp.spv.h"
    ;
static const uint32_t kScatterAddF64ByI32Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_add_f64_by_i32.comp.spv.h"
    ;
static const uint32_t kScatterAddI32ByI32StridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_add_i32_by_i32_strided.comp.spv.h"
    ;
static const uint32_t kScatterAddF32ByI32StridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_add_f32_by_i32_strided.comp.spv.h"
    ;
static const uint32_t kScatterAddF32ByI32StridedCasSpv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_add_f32_by_i32_strided_cas.comp.spv.h"
    ;
static const uint32_t kScatterAddU32ByI32StridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_add_u32_by_i32_strided.comp.spv.h"
    ;
static const uint32_t kScatterAddU64ByI32StridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_add_u64_by_i32_strided.comp.spv.h"
    ;
static const uint32_t kScatterAddI64ByI32StridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_add_i64_by_i32_strided.comp.spv.h"
    ;
static const uint32_t kScatterAddF64ByI32StridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_add_f64_by_i32_strided.comp.spv.h"
    ;
static const uint32_t kScatterAddI32ByI32PackedSpv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_add_i32_by_i32_packed.comp.spv.h"
    ;
static const uint32_t kScatterAddF32ByI32PackedSpv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_add_f32_by_i32_packed.comp.spv.h"
    ;
static const uint32_t kScatterAddF32ByI32PackedCasSpv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_add_f32_by_i32_packed_cas.comp.spv.h"
    ;
static const uint32_t kScatterAddU32ByI32PackedSpv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_add_u32_by_i32_packed.comp.spv.h"
    ;
static const uint32_t kScatterAddU64ByI32PackedSpv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_add_u64_by_i32_packed.comp.spv.h"
    ;
static const uint32_t kScatterAddI64ByI32PackedSpv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_add_i64_by_i32_packed.comp.spv.h"
    ;
static const uint32_t kScatterAddF64ByI32PackedSpv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_add_f64_by_i32_packed.comp.spv.h"
    ;

struct VulkanIndexedCopyCache {
  Device *device{nullptr};
  size_t cached_bytes{0};
  std::unique_ptr<Pipeline> gather_u32_by_i32;
  std::unique_ptr<Pipeline> scatter_u32_by_i32;
  std::unique_ptr<Pipeline> scatter_dense_u32_by_i32;
  std::unique_ptr<Pipeline> gather_strided_u32_by_i32;
  std::unique_ptr<Pipeline> scatter_strided_u32_by_i32;
  std::unique_ptr<Pipeline> scatter_add_i32_by_i32;
  std::unique_ptr<Pipeline> scatter_add_f32_by_i32;
  std::unique_ptr<Pipeline> scatter_add_u32_by_i32;
  std::unique_ptr<Pipeline> scatter_add_u64_by_i32;
  std::unique_ptr<Pipeline> scatter_add_i64_by_i32;
  std::unique_ptr<Pipeline> scatter_add_f64_by_i32;
  std::array<std::unique_ptr<Pipeline>, 6> scatter_add_strided;
  std::array<std::unique_ptr<Pipeline>, 6> scatter_add_packed;
  std::unique_ptr<ShaderResourceSet> gather_bindings;
  std::unique_ptr<ShaderResourceSet> scatter_bindings;
  std::unique_ptr<ShaderResourceSet> gather_strided_bindings;
  std::unique_ptr<ShaderResourceSet> scatter_strided_bindings;
  std::unique_ptr<ShaderResourceSet> scatter_add_i32_bindings;
  std::unique_ptr<ShaderResourceSet> scatter_add_f32_bindings;
  std::unique_ptr<ShaderResourceSet> scatter_add_u32_bindings;
  std::unique_ptr<ShaderResourceSet> scatter_add_u64_bindings;
  std::unique_ptr<ShaderResourceSet> scatter_add_i64_bindings;
  std::unique_ptr<ShaderResourceSet> scatter_add_f64_bindings;
  std::array<std::unique_ptr<ShaderResourceSet>, 6> scatter_add_strided_bindings;
  std::array<std::unique_ptr<ShaderResourceSet>, 6> scatter_add_packed_bindings;
  VulkanRwBufferReplay<3> gather_replay;
  VulkanRwBufferReplay<3> scatter_replay;
  VulkanRwBufferReplay<3> gather_strided_replay;
  VulkanRwBufferReplay<3> scatter_strided_replay;
  std::array<VulkanRwBufferReplay<3>, 6> scatter_add_replay;
  std::array<VulkanRwBufferReplay<3>, 6> scatter_add_strided_replay;
  std::array<VulkanRwBufferReplay<3>, 6> scatter_add_packed_replay;
  VulkanCommandReplayCache gather_command_replay;
  VulkanCommandReplayCache scatter_command_replay;
  VulkanCommandReplayCache gather_strided_command_replay;
  VulkanCommandReplayCache scatter_strided_command_replay;
  std::array<VulkanCommandReplayCache, 6> scatter_add_command_replay;
  std::array<VulkanCommandReplayCache, 6> scatter_add_strided_command_replay;
  std::array<VulkanCommandReplayCache, 6> scatter_add_packed_command_replay;

  void clear_allocs() {
    reset_binding_replay();
    cached_bytes = 0;
  }

  ~VulkanIndexedCopyCache() {
    clear_allocs();
  }

  size_t allocated_bytes() const noexcept {
    return cached_bytes;
  }

  void reset_binding_replay() {
    gather_replay.reset();
    scatter_replay.reset();
    gather_strided_replay.reset();
    scatter_strided_replay.reset();
    gather_command_replay.reset();
    scatter_command_replay.reset();
    gather_strided_command_replay.reset();
    scatter_strided_command_replay.reset();
    for (auto &replay : scatter_add_replay) {
      replay.reset();
    }
    for (auto &replay : scatter_add_strided_replay) {
      replay.reset();
    }
    for (auto &replay : scatter_add_packed_replay) {
      replay.reset();
    }
    for (auto &replay : scatter_add_command_replay) {
      replay.reset();
    }
    for (auto &replay : scatter_add_strided_command_replay) {
      replay.reset();
    }
    for (auto &replay : scatter_add_packed_command_replay) {
      replay.reset();
    }
  }

  void ensure_pipelines(Device *dev) {
    if (device == dev) {
      return;
    }
    if (device && device != dev) {
      clear_allocs();
      gather_u32_by_i32.reset();
      scatter_u32_by_i32.reset();
      scatter_dense_u32_by_i32.reset();
      gather_strided_u32_by_i32.reset();
      scatter_strided_u32_by_i32.reset();
      scatter_add_i32_by_i32.reset();
      scatter_add_f32_by_i32.reset();
      scatter_add_u32_by_i32.reset();
      scatter_add_u64_by_i32.reset();
      scatter_add_i64_by_i32.reset();
      scatter_add_f64_by_i32.reset();
      for (auto &pipeline : scatter_add_strided) {
        pipeline.reset();
      }
      for (auto &pipeline : scatter_add_packed) {
        pipeline.reset();
      }
      gather_bindings.reset();
      scatter_bindings.reset();
      gather_strided_bindings.reset();
      scatter_strided_bindings.reset();
      scatter_add_i32_bindings.reset();
      scatter_add_f32_bindings.reset();
      scatter_add_u32_bindings.reset();
      scatter_add_u64_bindings.reset();
      scatter_add_i64_bindings.reset();
      scatter_add_f64_bindings.reset();
      for (auto &bindings : scatter_add_strided_bindings) {
        bindings.reset();
      }
      for (auto &bindings : scatter_add_packed_bindings) {
        bindings.reset();
      }
      reset_binding_replay();
    }
    device = dev;
  }

  Pipeline *indexed_copy_pipeline(bool scatter, bool strided) {
    if (!scatter && !strided) {
      if (!gather_u32_by_i32) {
        gather_u32_by_i32 = create_pipeline(
            device, kGatherU32ByI32Spv, "vulkan_gather_u32_by_i32");
      }
      return gather_u32_by_i32.get();
    }
    if (scatter && !strided) {
      if (!scatter_u32_by_i32) {
        scatter_u32_by_i32 = create_pipeline(
            device, kScatterU32ByI32Spv, "vulkan_scatter_u32_by_i32");
      }
      return scatter_u32_by_i32.get();
    }
    if (!scatter && strided) {
      if (!gather_strided_u32_by_i32) {
        gather_strided_u32_by_i32 = create_pipeline(
            device, kGatherStridedU32ByI32Spv,
            "vulkan_gather_strided_u32_by_i32");
      }
      return gather_strided_u32_by_i32.get();
    }
    if (!scatter_strided_u32_by_i32) {
      scatter_strided_u32_by_i32 = create_pipeline(
          device, kScatterStridedU32ByI32Spv,
          "vulkan_scatter_strided_u32_by_i32");
    }
    return scatter_strided_u32_by_i32.get();
  }

  Pipeline *indexed_copy_dense_u32_scatter_pipeline() {
    if (!scatter_dense_u32_by_i32) {
      scatter_dense_u32_by_i32 = create_pipeline(
          device, kScatterDenseU32ByI32Spv,
          "vulkan_scatter_dense_u32_by_i32");
    }
    return scatter_dense_u32_by_i32.get();
  }

  void ensure_scatter_add_strided_pipeline(int value_type) {
    if (scatter_add_strided[value_type]) {
      return;
    }
    switch (value_type) {
      case 1:
        scatter_add_strided[value_type] = create_f32_indexed_add_pipeline(
            device, kScatterAddF32ByI32StridedSpv, kScatterAddF32ByI32StridedCasSpv,
            "vulkan_scatter_add_f32_by_i32_strided");
        return;
      case 2:
        scatter_add_strided[value_type] = create_pipeline(
            device, kScatterAddU32ByI32StridedSpv,
            "vulkan_scatter_add_u32_by_i32_strided");
        return;
      case 3:
        scatter_add_strided[value_type] = create_pipeline(
            device, kScatterAddU64ByI32StridedSpv,
            "vulkan_scatter_add_u64_by_i32_strided");
        return;
      case 4:
        scatter_add_strided[value_type] = create_pipeline(
            device, kScatterAddI64ByI32StridedSpv,
            "vulkan_scatter_add_i64_by_i32_strided");
        return;
      case 5:
        scatter_add_strided[value_type] = create_pipeline(
            device, kScatterAddF64ByI32StridedSpv,
            "vulkan_scatter_add_f64_by_i32_strided");
        return;
      default:
        scatter_add_strided[value_type] = create_pipeline(
            device, kScatterAddI32ByI32StridedSpv,
            "vulkan_scatter_add_i32_by_i32_strided");
        return;
    }
  }

  void ensure_scatter_add_packed_pipeline(int value_type) {
    if (scatter_add_packed[value_type]) {
      return;
    }
    switch (value_type) {
      case 1:
        scatter_add_packed[value_type] = create_f32_indexed_add_pipeline(
            device, kScatterAddF32ByI32PackedSpv, kScatterAddF32ByI32PackedCasSpv,
            "vulkan_scatter_add_f32_by_i32_packed");
        return;
      case 2:
        scatter_add_packed[value_type] = create_pipeline(
            device, kScatterAddU32ByI32PackedSpv,
            "vulkan_scatter_add_u32_by_i32_packed");
        return;
      case 3:
        scatter_add_packed[value_type] = create_pipeline(
            device, kScatterAddU64ByI32PackedSpv,
            "vulkan_scatter_add_u64_by_i32_packed");
        return;
      case 4:
        scatter_add_packed[value_type] = create_pipeline(
            device, kScatterAddI64ByI32PackedSpv,
            "vulkan_scatter_add_i64_by_i32_packed");
        return;
      case 5:
        scatter_add_packed[value_type] = create_pipeline(
            device, kScatterAddF64ByI32PackedSpv,
            "vulkan_scatter_add_f64_by_i32_packed");
        return;
      default:
        scatter_add_packed[value_type] = create_pipeline(
            device, kScatterAddI32ByI32PackedSpv,
            "vulkan_scatter_add_i32_by_i32_packed");
        return;
    }
  }

  ShaderResourceSet *cached_resource_set(bool scatter) {
    auto &bindings = scatter ? scatter_bindings : gather_bindings;
    if (!bindings) {
      bindings.reset(device->create_resource_set());
    }
    return bindings.get();
  }

  ShaderResourceSet *cached_strided_resource_set(bool scatter) {
    auto &bindings = scatter ? scatter_strided_bindings : gather_strided_bindings;
    if (!bindings) {
      bindings.reset(device->create_resource_set());
    }
    return bindings.get();
  }

  ShaderResourceSet *cached_scatter_add_resource_set(int value_type) {
    auto &bindings = value_type == 1   ? scatter_add_f32_bindings
                     : value_type == 2 ? scatter_add_u32_bindings
                     : value_type == 3 ? scatter_add_u64_bindings
                     : value_type == 4 ? scatter_add_i64_bindings
                     : value_type == 5 ? scatter_add_f64_bindings
                                       : scatter_add_i32_bindings;
    if (!bindings) {
      bindings.reset(device->create_resource_set());
    }
    return bindings.get();
  }

  ShaderResourceSet *cached_scatter_add_strided_resource_set(int value_type) {
    auto &bindings = scatter_add_strided_bindings[value_type];
    if (!bindings) {
      bindings.reset(device->create_resource_set());
    }
    return bindings.get();
  }

  ShaderResourceSet *cached_scatter_add_packed_resource_set(int value_type) {
    auto &bindings = scatter_add_packed_bindings[value_type];
    if (!bindings) {
      bindings.reset(device->create_resource_set());
    }
    return bindings.get();
  }

  Pipeline *scatter_add_pipeline(int value_type) {
    if (value_type == 1) {
      if (!scatter_add_f32_by_i32) {
        scatter_add_f32_by_i32 = create_f32_indexed_add_pipeline(
            device, kScatterAddF32ByI32Spv, kScatterAddF32ByI32CasSpv,
            "vulkan_scatter_add_f32_by_i32");
      }
      return scatter_add_f32_by_i32.get();
    }
    if (value_type == 3) {
      if (device->get_caps().get(DeviceCapability::spirv_has_int64) == 0 ||
          device->get_caps().get(DeviceCapability::spirv_has_atomic_int64) ==
              0) {
        return nullptr;
      }
      if (!scatter_add_u64_by_i32) {
        scatter_add_u64_by_i32 = create_pipeline(
            device, kScatterAddU64ByI32Spv, "vulkan_scatter_add_u64_by_i32");
      }
      return scatter_add_u64_by_i32.get();
    }
    if (value_type == 4) {
      if (device->get_caps().get(DeviceCapability::spirv_has_int64) == 0 ||
          device->get_caps().get(DeviceCapability::spirv_has_atomic_int64) ==
              0) {
        return nullptr;
      }
      if (!scatter_add_i64_by_i32) {
        scatter_add_i64_by_i32 = create_pipeline(
            device, kScatterAddI64ByI32Spv, "vulkan_scatter_add_i64_by_i32");
      }
      return scatter_add_i64_by_i32.get();
    }
    if (value_type == 5) {
      if (device->get_caps().get(DeviceCapability::spirv_has_float64) == 0 ||
          device->get_caps().get(
              DeviceCapability::spirv_has_atomic_float64_add) == 0) {
        return nullptr;
      }
      if (!scatter_add_f64_by_i32) {
        scatter_add_f64_by_i32 = create_pipeline(
            device, kScatterAddF64ByI32Spv, "vulkan_scatter_add_f64_by_i32");
      }
      return scatter_add_f64_by_i32.get();
    }
    if (value_type == 2) {
      if (!scatter_add_u32_by_i32) {
        scatter_add_u32_by_i32 = create_pipeline(
            device, kScatterAddU32ByI32Spv, "vulkan_scatter_add_u32_by_i32");
      }
      return scatter_add_u32_by_i32.get();
    }
    if (!scatter_add_i32_by_i32) {
      scatter_add_i32_by_i32 = create_pipeline(
          device, kScatterAddI32ByI32Spv, "vulkan_scatter_add_i32_by_i32");
    }
    return scatter_add_i32_by_i32.get();
  }

  Pipeline *scatter_add_strided_pipeline(int value_type) const {
    return scatter_add_strided[value_type].get();
  }

  Pipeline *scatter_add_packed_pipeline(int value_type) const {
    return scatter_add_packed[value_type].get();
  }
};

auto get_indexed_copy_cache(Program *program, Device *device) {
  return acquire_vulkan_cache<VulkanIndexedCopyCache>(
      program, PrimitiveWorkspaceFamily::indexed,
      [device](auto &cache) { cache.ensure_pipelines(device); });
}

struct VulkanPreparedScatterAdd {
  std::function<void(Device *, CommandList *)> record;
  VulkanCommandReplayKey key;
  int variant;  // dense scalar, strided scalar, packed tensor
};

VulkanPreparedScatterAdd prepare_vulkan_scatter_add(
    Program *program,
    Device *device,
    VulkanIndexedCopyCache &cache,
    DevicePtr src,
    DevicePtr indices,
    DevicePtr dst,
    size_t n,
    size_t dst_items,
    int value_type,
    size_t src_stride,
    size_t dst_stride,
    size_t lanes = 1) {
  TI_ERROR_IF(
      !vulkan_scatter_add_type_available(device->get_caps(), value_type),
      "Vulkan scatter-add dtype atomics are unavailable");
  const auto width = vulkan_scan_value_type_size(value_type);
  const auto maximum = std::numeric_limits<uint32_t>::max();
  TI_ERROR_IF(!n || !dst_items || !lanes || n > maximum ||
                  lanes > maximum / n ||
                  lanes > std::numeric_limits<size_t>::max() / width,
              "Vulkan scatter-add exceeds its scalar-count ABI");
  const auto payload = width * lanes;
  TI_ERROR_IF(lanes > 1 && (src_stride != payload || dst_stride != payload),
              "Vulkan scatter-add tensor payloads require packed strides");
  const auto source =
      vulkan_indexed_buffer_view(device, src, n, payload, src_stride, width);
  const auto index = vulkan_indexed_buffer_view(device, indices, n, 4, 4, 4);
  const auto destination = vulkan_indexed_buffer_view(
      device, dst, dst_items, payload, dst_stride, width);
  const bool dense = lanes == 1 && src_stride == width && dst_stride == width &&
                     !source.offset && !index.offset && !destination.offset;
  const int variant = dense ? 0 : lanes == 1 ? 1 : 2;
  Pipeline *pipeline;
  ShaderResourceSet *bindings;
  if (dense) {
    bindings = cache.cached_scatter_add_resource_set(value_type);
    pipeline = cache.scatter_add_pipeline(value_type);
  } else if (lanes == 1) {
    cache.ensure_scatter_add_strided_pipeline(value_type);
    bindings = cache.cached_scatter_add_strided_resource_set(value_type);
    pipeline = cache.scatter_add_strided_pipeline(value_type);
  } else {
    cache.ensure_scatter_add_packed_pipeline(value_type);
    bindings = cache.cached_scatter_add_packed_resource_set(value_type);
    pipeline = cache.scatter_add_packed_pipeline(value_type);
  }
  TI_ERROR_IF(!pipeline, "Vulkan scatter-add pipeline is unavailable");
  auto &replay = dense        ? cache.scatter_add_replay[value_type]
                 : lanes == 1 ? cache.scatter_add_strided_replay[value_type]
                              : cache.scatter_add_packed_replay[value_type];
  replay.rw_buffer(bindings, 0, source.binding, source.binding.offset,
                   source.bytes);
  replay.rw_buffer(bindings, 1, index.binding, index.binding.offset,
                   index.bytes);
  replay.rw_buffer(bindings, 2, destination.binding, destination.binding.offset,
                   destination.bytes);
  const auto bound =
      static_cast<uint32_t>(std::min<size_t>(dst_items, size_t{1} << 31));
  const std::array<uint32_t, 7> params =
      lanes == 1
          ? std::array<uint32_t, 7>{static_cast<uint32_t>(n),
                                    source.offset,
                                    static_cast<uint32_t>(src_stride / width),
                                    bound,
                                    destination.offset,
                                    static_cast<uint32_t>(dst_stride / width),
                                    index.offset}
          : std::array<uint32_t, 7>{static_cast<uint32_t>(n),
                                    source.offset,
                                    bound,
                                    destination.offset,
                                    static_cast<uint32_t>(lanes),
                                    index.offset,
                                    0};
  const auto scalar_count = n * lanes;
  const auto groups = static_cast<uint32_t>(scalar_count / kBlockSize +
                                            (scalar_count % kBlockSize != 0));
  const auto push_bytes =
      static_cast<uint32_t>((lanes == 1 ? 7 : 6) * sizeof(uint32_t));
  const bool profile = program && program->profiler;
  auto record = [pipeline, bindings, destination, groups, params, push_bytes,
                 dense, profile](Device *, CommandList *commands) {
    const char *scope = profile ? "vulkan_scatter_add" : nullptr;
    if (dense)
      dispatch_pipeline(commands, pipeline, bindings, groups, 1, 1, scope);
    else
      dispatch_pipeline_with_push_constants(commands, pipeline, bindings,
                                            params.data(), push_bytes, groups,
                                            1, 1, scope);
    commands->buffer_barrier(destination.binding, destination.bytes);
  };
  VulkanCommandReplayKey key;
  key.push(0x10041);
  key.push(value_type);
  key.push(variant);
  for (const auto &v : {source, index, destination})
    push_vulkan_command_key_range(key, v.binding, v.binding.offset, v.bytes);
  for (const auto word : params)
    key.push(word);
  key.push_ptr(pipeline);
  key.push_ptr(bindings);
  return {record, key, variant};
}

void submit_vulkan_scatter_add(Program *program,
                               Device *device,
                               VulkanIndexedCopyCache &cache,
                               const VulkanPreparedScatterAdd &prepared,
                               int value_type) {
  auto &replay = prepared.variant == 0
                     ? cache.scatter_add_command_replay[value_type]
                 : prepared.variant == 1
                     ? cache.scatter_add_strided_command_replay[value_type]
                     : cache.scatter_add_packed_command_replay[value_type];
  if (!replay.submit_or_record(program, device, prepared.key,
                               program->profiler != nullptr, prepared.record))
    program->enqueue_compute_op_lambda(prepared.record, {});
}

struct VulkanPreparedIndexedCopy {
  std::function<void(Device *, CommandList *)> record;
  VulkanCommandReplayKey key;
  bool dense{false};
};

VulkanPreparedIndexedCopy prepare_vulkan_indexed_copy(
    Program *program,
    Device *device,
    VulkanIndexedCopyCache &cache,
    DevicePtr src,
    DevicePtr indices,
    DevicePtr dst,
    size_t n,
    size_t src_items,
    size_t dst_items,
    size_t item_bytes,
    size_t src_stride,
    size_t dst_stride,
    bool scatter) {
  const auto maximum = std::numeric_limits<uint32_t>::max();
  TI_ERROR_IF(!n || !item_bytes || item_bytes % 4 || n > maximum ||
                  item_bytes / 4 > maximum / n,
              "Vulkan indexed copy exceeds its uint32 word-count ABI");
  const auto source = vulkan_indexed_buffer_view(device, src, src_items,
                                                 item_bytes, src_stride, 4);
  const auto index = vulkan_indexed_buffer_view(device, indices, n, 4, 4, 4);
  const auto destination = vulkan_indexed_buffer_view(
      device, dst, dst_items, item_bytes, dst_stride, 4);
  const bool dense = src_items && dst_items && item_bytes == 4 &&
                     src_stride == 4 && dst_stride == 4 && !source.offset &&
                     !index.offset && !destination.offset;
  auto *bindings = dense ? cache.cached_resource_set(scatter)
                         : cache.cached_strided_resource_set(scatter);
  auto *pipeline = dense && scatter
                       ? cache.indexed_copy_dense_u32_scatter_pipeline()
                       : cache.indexed_copy_pipeline(scatter, !dense);
  auto &replay = dense ? (scatter ? cache.scatter_replay : cache.gather_replay)
                       : (scatter ? cache.scatter_strided_replay
                                  : cache.gather_strided_replay);
  replay.rw_buffer(bindings, 0, source.binding, source.binding.offset,
                   source.bytes);
  replay.rw_buffer(bindings, 1, index.binding, index.binding.offset,
                   index.bytes);
  replay.rw_buffer(bindings, 2, destination.binding, destination.binding.offset,
                   destination.bytes);
  const auto words = n * (item_bytes / 4);
  const auto groups =
      static_cast<uint32_t>(words / kBlockSize + (words % kBlockSize != 0));
  // Signed i32 indices cannot name positions above INT32_MAX, even when the
  // backing array is larger. Preserve that semantic bound without truncation.
  const auto bound =
      std::min<size_t>(scatter ? dst_items : src_items, size_t{1} << 31);
  const std::array<uint32_t, 8> params{static_cast<uint32_t>(n),
                                       static_cast<uint32_t>(bound),
                                       static_cast<uint32_t>(item_bytes / 4),
                                       source.offset,
                                       static_cast<uint32_t>(src_stride / 4),
                                       destination.offset,
                                       static_cast<uint32_t>(dst_stride / 4),
                                       index.offset};
  const bool profile = program && program->profiler;
  auto record = [pipeline, bindings, destination, groups, params, dense,
                 scatter, profile](Device *, CommandList *commands) {
    const char *scope =
        profile ? (scatter ? "vulkan_scatter" : "vulkan_gather") : nullptr;
    if (dense)
      dispatch_pipeline(commands, pipeline, bindings, groups, 1, 1, scope);
    else
      dispatch_pipeline_with_push_constants(
          commands, pipeline, bindings, params.data(),
          static_cast<uint32_t>(params.size() * sizeof(uint32_t)), groups, 1, 1,
          scope);
    commands->buffer_barrier(destination.binding, destination.bytes);
  };
  VulkanCommandReplayKey key;
  key.push(0x10040);
  key.push(scatter);
  key.push(dense);
  for (const auto &v : {source, index, destination})
    push_vulkan_command_key_range(key, v.binding, v.binding.offset, v.bytes);
  for (const auto word : params)
    key.push(word);
  key.push_ptr(pipeline);
  key.push_ptr(bindings);
  return {record, key, dense};
}

void submit_vulkan_indexed_copy(Program *program,
                                Device *device,
                                VulkanIndexedCopyCache &cache,
                                const VulkanPreparedIndexedCopy &prepared,
                                bool scatter) {
  auto &replay = prepared.dense
                     ? (scatter ? cache.scatter_command_replay
                                : cache.gather_command_replay)
                     : (scatter ? cache.scatter_strided_command_replay
                                : cache.gather_strided_command_replay);
  if (!replay.submit_or_record(program, device, prepared.key,
                               program->profiler != nullptr, prepared.record))
    program->enqueue_compute_op_lambda(prepared.record, {});
}

class FixedVulkanScatterAdd final : public NativeOperation {
 public:
  FixedVulkanScatterAdd(Device &device, const ScatterAddOperation &op)
      : device_(device),
        src_(op.src.pointer),
        indices_(op.indices.pointer),
        dst_(op.dst.pointer) {
    validate_scatter_add_storage(Arch::vulkan, op);
    cache_.ensure_pipelines(&device);
    const auto width = vulkan_scan_value_type_size(op.value_type);
    const auto record = scatter_add_item_bytes(op);
    prepared_ = prepare_vulkan_scatter_add(
        nullptr, &device, cache_, src_, indices_, dst_, op.size, op.dst_items,
        op.value_type, record, record, record / width);
  }
  Arch arch() const override {
    return Arch::vulkan;
  }
  Device &device() const override {
    return device_;
  }
  std::size_t workspace_bytes() const override {
    return 0;
  }
  void record_vulkan(Device *device, CommandList *commands) override {
    prepared_.record(device, commands);
  }
  NativeVulkanRecordingRequirements vulkan_recording_requirements()
      const override {
    NativeVulkanRecordingRequirements result;
    result.buffers = std::vector<DeviceAllocation>{src_, indices_, dst_};
    return result;
  }

 private:
  Device &device_;
  DevicePtr src_, indices_, dst_;
  VulkanIndexedCopyCache cache_;
  VulkanPreparedScatterAdd prepared_;
};

class FixedVulkanIndexedCopy final : public NativeOperation {
 public:
  FixedVulkanIndexedCopy(Device &device, const IndexedCopyOperation &op)
      : device_(device),
        src_(op.src.pointer),
        indices_(op.indices.pointer),
        dst_(op.dst.pointer) {
    validate_indexed_copy_storage(Arch::vulkan, op);
    cache_.ensure_pipelines(&device);
    const auto bytes = indexed_copy_item_bytes(op);
    prepared_ = prepare_vulkan_indexed_copy(
        nullptr, &device, cache_, src_, indices_, dst_, op.size,
        op.scatter ? op.size : op.src_items,
        op.scatter ? op.dst_items : op.size, bytes, bytes, bytes, op.scatter);
  }
  Arch arch() const override {
    return Arch::vulkan;
  }
  Device &device() const override {
    return device_;
  }
  std::size_t workspace_bytes() const override {
    return 0;
  }
  void record_vulkan(Device *device, CommandList *commands) override {
    prepared_.record(device, commands);
  }
  NativeVulkanRecordingRequirements vulkan_recording_requirements()
      const override {
    NativeVulkanRecordingRequirements result;
    result.buffers = std::vector<DeviceAllocation>{src_, indices_, dst_};
    return result;
  }

 private:
  Device &device_;
  DevicePtr src_, indices_, dst_;
  VulkanIndexedCopyCache cache_;
  VulkanPreparedIndexedCopy prepared_;
};
}  // namespace

namespace gfx {
std::shared_ptr<NativeOperation> prepare_vulkan_scatter_add_operation(
    Device &device, const ScatterAddOperation &operation) {
  return std::make_shared<FixedVulkanScatterAdd>(device, operation);
}
std::shared_ptr<NativeOperation> prepare_vulkan_indexed_copy_operation(
    Device &device,
    const IndexedCopyOperation &operation) {
  return std::make_shared<FixedVulkanIndexedCopy>(device, operation);
}
}  // namespace gfx

bool Program::vulkan_indexed_copy_available() const {
  return compile_config().arch == Arch::vulkan;
}

bool Program::vulkan_scatter_add_available() const {
  return compile_config().arch == Arch::vulkan;
}

bool Program::vulkan_scatter_add_value_type_available(int value_type) const {
  return compile_config().arch == Arch::vulkan &&
         vulkan_scatter_add_type_available(
             const_cast<Program *>(this)->get_device_caps(), value_type);
}

std::size_t Program::vulkan_gather_ndarray(Ndarray *src,
                                           Ndarray *indices,
                                           Ndarray *dst) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native gather is only available on Vulkan.");
  TI_ERROR_IF(!src || !indices || !dst,
              "Vulkan native gather received a null ndarray.");
  TI_ERROR_IF(src->shape.size() != 1 || indices->shape.size() != 1 ||
                  dst->shape.size() != 1,
              "Vulkan native gather currently expects 1D ndarrays.");
  TI_ERROR_IF(indices->get_nelement() != dst->get_nelement(),
              "Vulkan native gather expects indices and destination sizes to "
              "match.");
  TI_ERROR_IF(src->get_element_size() != dst->get_element_size(),
              "Vulkan native gather source and destination dtypes differ.");
  const size_t item_bytes = src->get_element_size();
  TI_ERROR_IF(item_bytes == 0 || item_bytes % sizeof(uint32_t) != 0 ||
                  indices->get_element_size() != sizeof(int32_t),
              "Vulkan native gather currently expects 4-byte aligned values "
              "and i32 indices.");
  TI_ERROR_IF(indices->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native gather currently supports at most UINT32_MAX "
              "items.");
  const size_t n = indices->get_nelement();
  if (n == 0) {
    return 0;
  }
  const size_t item_words = item_bytes / sizeof(uint32_t);
  const size_t word_count = n * item_words;
  TI_ERROR_IF(word_count >
                  static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native gather word count exceeds UINT32_MAX.");
  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(!device, "Vulkan native gather requires a compute device.");
  auto cache_lease = get_indexed_copy_cache(this, device);
  auto &cache = *cache_lease;
  auto prepared = prepare_vulkan_indexed_copy(
      this, device, cache, src->ndarray_alloc_.get_ptr(),
      indices->ndarray_alloc_.get_ptr(), dst->ndarray_alloc_.get_ptr(), n,
      src->get_nelement(), dst->get_nelement(), item_bytes, item_bytes,
      item_bytes, false);
  submit_vulkan_indexed_copy(this, device, cache, prepared, false);
  return cache.cached_bytes;
}

std::size_t Program::vulkan_gather_strided_ndarray(
    Ndarray *src,
    Ndarray *indices,
    Ndarray *dst,
    std::size_t item_bytes,
    std::size_t src_offset,
    std::size_t src_stride,
    std::size_t dst_offset,
    std::size_t dst_stride) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native strided gather is only available on Vulkan.");
  check_vulkan_indexed_copy_strided_request(
      src, indices, dst, item_bytes, src_offset, src_stride, dst_offset,
      dst_stride, false);
  const size_t n = indices->get_nelement();
  if (n == 0) {
    return 0;
  }
  const size_t item_words = item_bytes / sizeof(uint32_t);
  const size_t word_count = n * item_words;
  TI_ERROR_IF(word_count >
                  static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native strided gather word count exceeds UINT32_MAX.");
  TI_ERROR_IF(src->get_nelement() >
                  static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native strided gather source size exceeds UINT32_MAX.");
  auto check_word_param = [](const char *name, size_t value) {
    TI_ERROR_IF(value / sizeof(uint32_t) >
                    static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
                "Vulkan native strided gather {} exceeds UINT32_MAX words.",
                name);
  };
  check_word_param("source offset", src_offset);
  check_word_param("source stride", src_stride);
  check_word_param("destination offset", dst_offset);
  check_word_param("destination stride", dst_stride);

  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(!device, "Vulkan native strided gather requires a compute device.");
  auto cache_lease = get_indexed_copy_cache(this, device);
  auto &cache = *cache_lease;
  auto prepared = prepare_vulkan_indexed_copy(
      this, device, cache, src->ndarray_alloc_.get_ptr(src_offset),
      indices->ndarray_alloc_.get_ptr(),
      dst->ndarray_alloc_.get_ptr(dst_offset), n, src->get_nelement(),
      dst->get_nelement(), item_bytes, src_stride, dst_stride, false);
  submit_vulkan_indexed_copy(this, device, cache, prepared, false);
  return cache.cached_bytes;
}

std::size_t Program::vulkan_gather_dense_field(SNode *src,
                                               Ndarray *indices,
                                               SNode *dst,
                                               int value_type,
                                               std::size_t src_n,
                                               std::size_t dst_n) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native dense field gather is only available on Vulkan.");
  check_vulkan_indexed_copy_dense_field_request(
      this, src, indices, dst, value_type, src_n, dst_n, false);
  const size_t n = indices->get_nelement();
  if (n == 0) {
    return 0;
  }
  const size_t item_bytes = vulkan_transform_value_size(value_type);
  const size_t item_words = item_bytes / sizeof(uint32_t);
  const size_t word_count = n * item_words;
  TI_ERROR_IF(word_count >
                  static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native dense field gather word count exceeds "
              "UINT32_MAX.");
  TI_ERROR_IF(src_n >
                  static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native dense field gather source size exceeds "
              "UINT32_MAX.");
  DevicePtr src_ptr = get_dense_field_device_ptr(src);
  DevicePtr dst_ptr = get_dense_field_device_ptr(dst);
  const size_t src_stride = get_dense_field_stride(src, item_bytes);
  const size_t dst_stride = get_dense_field_stride(dst, item_bytes);
  auto check_word_param = [](const char *name, size_t value) {
    TI_ERROR_IF(value / sizeof(uint32_t) >
                    static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
                "Vulkan native dense field gather {} exceeds UINT32_MAX "
                "words.",
                name);
  };
  check_word_param("source offset", src_ptr.offset);
  check_word_param("source stride", src_stride);
  check_word_param("destination offset", dst_ptr.offset);
  check_word_param("destination stride", dst_stride);

  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(!device,
              "Vulkan native dense field gather requires a compute device.");
  auto cache_lease = get_indexed_copy_cache(this, device);
  auto &cache = *cache_lease;
  auto prepared = prepare_vulkan_indexed_copy(
      this, device, cache, src_ptr, indices->ndarray_alloc_.get_ptr(), dst_ptr,
      n, src_n, dst_n, item_bytes, src_stride, dst_stride, false);
  submit_vulkan_indexed_copy(this, device, cache, prepared, false);
  return cache.cached_bytes;
}

std::size_t Program::vulkan_gather_dense_field_packed(SNode *src,
                                                      Ndarray *indices,
                                                      SNode *dst,
                                                      int value_type,
                                                      std::size_t src_n,
                                                      std::size_t dst_n,
                                                      int lane_count) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native packed dense field gather is only available on "
              "Vulkan.");
  TI_ERROR_IF(!indices || indices->shape.size() != 1 ||
                  indices->get_nelement() != dst_n ||
                  indices->get_element_size() != sizeof(int32_t),
              "Vulkan native packed dense field gather expects 1D i32 "
              "indices matching destination size.");
  const size_t n = indices->get_nelement();
  if (n == 0) {
    return 0;
  }
  const size_t value_size = vulkan_transform_value_size(value_type);
  TI_ERROR_IF(value_size == 0 || lane_count <= 0,
              "Vulkan native packed dense field gather received an invalid "
              "value type or lane count.");
  const size_t item_bytes = value_size * static_cast<size_t>(lane_count);
  const size_t item_words = item_bytes / sizeof(uint32_t);
  const size_t word_count = n * item_words;
  TI_ERROR_IF(word_count >
                  static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native packed dense field gather word count exceeds "
              "UINT32_MAX.");
  TI_ERROR_IF(src_n >
                  static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native packed dense field gather source size exceeds "
              "UINT32_MAX.");
  DevicePtr src_ptr = get_dense_field_device_ptr(src);
  DevicePtr dst_ptr = get_dense_field_device_ptr(dst);
  TI_ERROR_IF(get_dense_field_stride(src, value_size) != item_bytes ||
                  get_dense_field_stride(dst, value_size) != item_bytes,
              "Vulkan native packed dense field gather expects a packed "
              "contiguous MatrixField layout.");
  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(!device,
              "Vulkan native packed dense field gather requires a compute "
              "device.");
  auto cache_lease = get_indexed_copy_cache(this, device);
  auto &cache = *cache_lease;
  auto prepared = prepare_vulkan_indexed_copy(
      this, device, cache, src_ptr, indices->ndarray_alloc_.get_ptr(), dst_ptr,
      n, src_n, dst_n, item_bytes, item_bytes, item_bytes, false);
  submit_vulkan_indexed_copy(this, device, cache, prepared, false);
  return cache.cached_bytes;
}

std::size_t Program::vulkan_gather_dense_field_packed_indices_field(
    SNode *src,
    SNode *indices,
    SNode *dst,
    int value_type,
    std::size_t src_n,
    std::size_t indices_n,
    std::size_t dst_n,
    int lane_count) {
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native packed dense field gather is only available on "
              "Vulkan.");
  TI_ERROR_IF(indices_n != dst_n,
              "Vulkan native packed dense field gather expects field indices "
              "matching destination size.");
  const size_t n = indices_n;
  if (n == 0) {
    return 0;
  }
  const size_t value_size = vulkan_transform_value_size(value_type);
  TI_ERROR_IF(value_size == 0 || lane_count <= 0,
              "Vulkan native packed dense field gather received an invalid "
              "value type or lane count.");
  const size_t item_bytes = value_size * static_cast<size_t>(lane_count);
  const size_t item_words = item_bytes / sizeof(uint32_t);
  const size_t word_count = n * item_words;
  TI_ERROR_IF(word_count >
                  static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native packed dense field gather word count exceeds "
              "UINT32_MAX.");
  TI_ERROR_IF(src_n >
                  static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native packed dense field gather source size exceeds "
              "UINT32_MAX.");
  DevicePtr src_ptr = get_dense_field_device_ptr(src);
  DevicePtr indices_ptr = get_dense_field_device_ptr(indices);
  DevicePtr dst_ptr = get_dense_field_device_ptr(dst);
  TI_ERROR_IF(get_dense_field_stride(src, value_size) != item_bytes ||
                  get_dense_field_stride(dst, value_size) != item_bytes,
              "Vulkan native packed dense field gather expects a packed "
              "contiguous MatrixField layout.");
  TI_ERROR_IF(get_dense_field_stride(indices, sizeof(int32_t)) !=
                  sizeof(int32_t),
              "Vulkan native packed dense field gather requires contiguous "
              "i32 field indices.");
  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(!device,
              "Vulkan native packed dense field gather requires a compute "
              "device.");
  auto cache_lease = get_indexed_copy_cache(this, device);
  auto &cache = *cache_lease;
  auto prepared = prepare_vulkan_indexed_copy(
      this, device, cache, src_ptr, indices_ptr, dst_ptr, n, src_n, dst_n,
      item_bytes, item_bytes, item_bytes, false);
  submit_vulkan_indexed_copy(this, device, cache, prepared, false);
  return cache.cached_bytes;
}

std::size_t Program::vulkan_gather_dense_field_indices_field(
    SNode *src,
    SNode *indices,
    SNode *dst,
    int value_type,
    std::size_t src_n,
    std::size_t indices_n,
    std::size_t dst_n) {
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native dense field gather is only available on Vulkan.");
  check_vulkan_indexed_copy_dense_field_indices_field_request(
      this, src, indices, dst, value_type, src_n, indices_n, dst_n, false);
  const size_t n = indices_n;
  if (n == 0) {
    return 0;
  }
  const size_t item_bytes = vulkan_transform_value_size(value_type);
  const size_t item_words = item_bytes / sizeof(uint32_t);
  const size_t word_count = n * item_words;
  TI_ERROR_IF(word_count >
                  static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native dense field gather word count exceeds "
              "UINT32_MAX.");
  TI_ERROR_IF(src_n >
                  static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native dense field gather source size exceeds "
              "UINT32_MAX.");
  DevicePtr src_ptr = get_dense_field_device_ptr(src);
  DevicePtr indices_ptr = get_dense_field_device_ptr(indices);
  DevicePtr dst_ptr = get_dense_field_device_ptr(dst);
  const size_t src_stride = get_dense_field_stride(src, item_bytes);
  const size_t dst_stride = get_dense_field_stride(dst, item_bytes);
  TI_ERROR_IF(src_stride != item_bytes || dst_stride != item_bytes,
              "Vulkan native dense field gather with field indices currently "
              "requires contiguous source and destination fields.");

  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(!device,
              "Vulkan native dense field gather requires a compute device.");
  auto cache_lease = get_indexed_copy_cache(this, device);
  auto &cache = *cache_lease;
  auto prepared = prepare_vulkan_indexed_copy(
      this, device, cache, src_ptr, indices_ptr, dst_ptr, n, src_n, dst_n,
      item_bytes, item_bytes, item_bytes, false);
  submit_vulkan_indexed_copy(this, device, cache, prepared, false);
  return cache.cached_bytes;
}

std::size_t Program::vulkan_scatter_ndarray(Ndarray *src,
                                            Ndarray *indices,
                                            Ndarray *dst) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native scatter is only available on Vulkan.");
  TI_ERROR_IF(!src || !indices || !dst,
              "Vulkan native scatter received a null ndarray.");
  TI_ERROR_IF(src->shape.size() != 1 || indices->shape.size() != 1 ||
                  dst->shape.size() != 1,
              "Vulkan native scatter currently expects 1D ndarrays.");
  TI_ERROR_IF(src->get_nelement() != indices->get_nelement(),
              "Vulkan native scatter expects source and indices sizes to "
              "match.");
  TI_ERROR_IF(src->get_element_size() != dst->get_element_size(),
              "Vulkan native scatter source and destination dtypes differ.");
  const size_t item_bytes = src->get_element_size();
  TI_ERROR_IF(item_bytes == 0 || item_bytes % sizeof(uint32_t) != 0 ||
                  indices->get_element_size() != sizeof(int32_t),
              "Vulkan native scatter currently expects 4-byte aligned values "
              "and i32 indices.");
  TI_ERROR_IF(indices->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native scatter currently supports at most UINT32_MAX "
              "items.");
  const size_t n = indices->get_nelement();
  if (n == 0) {
    return 0;
  }
  const size_t item_words = item_bytes / sizeof(uint32_t);
  const size_t word_count = n * item_words;
  TI_ERROR_IF(word_count >
                  static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native scatter word count exceeds UINT32_MAX.");
  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(!device, "Vulkan native scatter requires a compute device.");
  auto cache_lease = get_indexed_copy_cache(this, device);
  auto &cache = *cache_lease;
  auto prepared = prepare_vulkan_indexed_copy(
      this, device, cache, src->ndarray_alloc_.get_ptr(),
      indices->ndarray_alloc_.get_ptr(), dst->ndarray_alloc_.get_ptr(), n,
      src->get_nelement(), dst->get_nelement(), item_bytes, item_bytes,
      item_bytes, true);
  submit_vulkan_indexed_copy(this, device, cache, prepared, true);
  return cache.cached_bytes;
}

std::size_t Program::vulkan_scatter_strided_ndarray(
    Ndarray *src,
    Ndarray *indices,
    Ndarray *dst,
    std::size_t item_bytes,
    std::size_t src_offset,
    std::size_t src_stride,
    std::size_t dst_offset,
    std::size_t dst_stride) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native strided scatter is only available on Vulkan.");
  check_vulkan_indexed_copy_strided_request(
      src, indices, dst, item_bytes, src_offset, src_stride, dst_offset,
      dst_stride, true);
  const size_t n = indices->get_nelement();
  if (n == 0) {
    return 0;
  }
  const size_t item_words = item_bytes / sizeof(uint32_t);
  const size_t word_count = n * item_words;
  TI_ERROR_IF(word_count >
                  static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native strided scatter word count exceeds UINT32_MAX.");
  TI_ERROR_IF(dst->get_nelement() >
                  static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native strided scatter destination size exceeds "
              "UINT32_MAX.");
  auto check_word_param = [](const char *name, size_t value) {
    TI_ERROR_IF(value / sizeof(uint32_t) >
                    static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
                "Vulkan native strided scatter {} exceeds UINT32_MAX words.",
                name);
  };
  check_word_param("source offset", src_offset);
  check_word_param("source stride", src_stride);
  check_word_param("destination offset", dst_offset);
  check_word_param("destination stride", dst_stride);

  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(!device,
              "Vulkan native strided scatter requires a compute device.");
  auto cache_lease = get_indexed_copy_cache(this, device);
  auto &cache = *cache_lease;
  auto prepared = prepare_vulkan_indexed_copy(
      this, device, cache, src->ndarray_alloc_.get_ptr(src_offset),
      indices->ndarray_alloc_.get_ptr(),
      dst->ndarray_alloc_.get_ptr(dst_offset), n, src->get_nelement(),
      dst->get_nelement(), item_bytes, src_stride, dst_stride, true);
  submit_vulkan_indexed_copy(this, device, cache, prepared, true);
  return cache.cached_bytes;
}

std::size_t Program::vulkan_scatter_dense_field(SNode *src,
                                                Ndarray *indices,
                                                SNode *dst,
                                                int value_type,
                                                std::size_t src_n,
                                                std::size_t dst_n) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native dense field scatter is only available on "
              "Vulkan.");
  check_vulkan_indexed_copy_dense_field_request(
      this, src, indices, dst, value_type, src_n, dst_n, true);
  const size_t n = indices->get_nelement();
  if (n == 0) {
    return 0;
  }
  const size_t item_bytes = vulkan_transform_value_size(value_type);
  const size_t item_words = item_bytes / sizeof(uint32_t);
  const size_t word_count = n * item_words;
  TI_ERROR_IF(word_count >
                  static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native dense field scatter word count exceeds "
              "UINT32_MAX.");
  TI_ERROR_IF(dst_n >
                  static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native dense field scatter destination size exceeds "
              "UINT32_MAX.");
  DevicePtr src_ptr = get_dense_field_device_ptr(src);
  DevicePtr dst_ptr = get_dense_field_device_ptr(dst);
  const size_t src_stride = get_dense_field_stride(src, item_bytes);
  const size_t dst_stride = get_dense_field_stride(dst, item_bytes);
  auto check_word_param = [](const char *name, size_t value) {
    TI_ERROR_IF(value / sizeof(uint32_t) >
                    static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
                "Vulkan native dense field scatter {} exceeds UINT32_MAX "
                "words.",
                name);
  };
  check_word_param("source offset", src_ptr.offset);
  check_word_param("source stride", src_stride);
  check_word_param("destination offset", dst_ptr.offset);
  check_word_param("destination stride", dst_stride);

  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(!device,
              "Vulkan native dense field scatter requires a compute device.");
  auto cache_lease = get_indexed_copy_cache(this, device);
  auto &cache = *cache_lease;
  auto prepared = prepare_vulkan_indexed_copy(
      this, device, cache, src_ptr, indices->ndarray_alloc_.get_ptr(), dst_ptr,
      n, src_n, dst_n, item_bytes, src_stride, dst_stride, true);
  submit_vulkan_indexed_copy(this, device, cache, prepared, true);
  return cache.cached_bytes;
}

std::size_t Program::vulkan_scatter_dense_field_packed(SNode *src,
                                                       Ndarray *indices,
                                                       SNode *dst,
                                                       int value_type,
                                                       std::size_t src_n,
                                                       std::size_t dst_n,
                                                       int lane_count) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native packed dense field scatter is only available on "
              "Vulkan.");
  TI_ERROR_IF(!indices || indices->shape.size() != 1 ||
                  indices->get_nelement() != src_n ||
                  indices->get_element_size() != sizeof(int32_t),
              "Vulkan native packed dense field scatter expects 1D i32 "
              "indices matching source size.");
  const size_t n = indices->get_nelement();
  if (n == 0) {
    return 0;
  }
  const size_t value_size = vulkan_transform_value_size(value_type);
  TI_ERROR_IF(value_size == 0 || lane_count <= 0,
              "Vulkan native packed dense field scatter received an invalid "
              "value type or lane count.");
  const size_t item_bytes = value_size * static_cast<size_t>(lane_count);
  const size_t item_words = item_bytes / sizeof(uint32_t);
  const size_t word_count = n * item_words;
  TI_ERROR_IF(word_count >
                  static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native packed dense field scatter word count exceeds "
              "UINT32_MAX.");
  TI_ERROR_IF(dst_n >
                  static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native packed dense field scatter destination size "
              "exceeds UINT32_MAX.");
  DevicePtr src_ptr = get_dense_field_device_ptr(src);
  DevicePtr dst_ptr = get_dense_field_device_ptr(dst);
  TI_ERROR_IF(get_dense_field_stride(src, value_size) != item_bytes ||
                  get_dense_field_stride(dst, value_size) != item_bytes,
              "Vulkan native packed dense field scatter expects a packed "
              "contiguous MatrixField layout.");
  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(!device,
              "Vulkan native packed dense field scatter requires a compute "
              "device.");
  auto cache_lease = get_indexed_copy_cache(this, device);
  auto &cache = *cache_lease;
  auto prepared = prepare_vulkan_indexed_copy(
      this, device, cache, src_ptr, indices->ndarray_alloc_.get_ptr(), dst_ptr,
      n, src_n, dst_n, item_bytes, item_bytes, item_bytes, true);
  submit_vulkan_indexed_copy(this, device, cache, prepared, true);
  return cache.cached_bytes;
}

std::size_t Program::vulkan_scatter_dense_field_packed_indices_field(
    SNode *src,
    SNode *indices,
    SNode *dst,
    int value_type,
    std::size_t src_n,
    std::size_t indices_n,
    std::size_t dst_n,
    int lane_count) {
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native packed dense field scatter is only available on "
              "Vulkan.");
  TI_ERROR_IF(src_n != indices_n,
              "Vulkan native packed dense field scatter expects field indices "
              "matching source size.");
  const size_t n = indices_n;
  if (n == 0) {
    return 0;
  }
  const size_t value_size = vulkan_transform_value_size(value_type);
  TI_ERROR_IF(value_size == 0 || lane_count <= 0,
              "Vulkan native packed dense field scatter received an invalid "
              "value type or lane count.");
  const size_t item_bytes = value_size * static_cast<size_t>(lane_count);
  const size_t item_words = item_bytes / sizeof(uint32_t);
  const size_t word_count = n * item_words;
  TI_ERROR_IF(word_count >
                  static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native packed dense field scatter word count exceeds "
              "UINT32_MAX.");
  TI_ERROR_IF(dst_n >
                  static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native packed dense field scatter destination size "
              "exceeds UINT32_MAX.");
  DevicePtr src_ptr = get_dense_field_device_ptr(src);
  DevicePtr indices_ptr = get_dense_field_device_ptr(indices);
  DevicePtr dst_ptr = get_dense_field_device_ptr(dst);
  TI_ERROR_IF(get_dense_field_stride(src, value_size) != item_bytes ||
                  get_dense_field_stride(dst, value_size) != item_bytes,
              "Vulkan native packed dense field scatter expects a packed "
              "contiguous MatrixField layout.");
  TI_ERROR_IF(get_dense_field_stride(indices, sizeof(int32_t)) !=
                  sizeof(int32_t),
              "Vulkan native packed dense field scatter requires contiguous "
              "i32 field indices.");
  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(!device,
              "Vulkan native packed dense field scatter requires a compute "
              "device.");
  auto cache_lease = get_indexed_copy_cache(this, device);
  auto &cache = *cache_lease;
  auto prepared = prepare_vulkan_indexed_copy(
      this, device, cache, src_ptr, indices_ptr, dst_ptr, n, src_n, dst_n,
      item_bytes, item_bytes, item_bytes, true);
  submit_vulkan_indexed_copy(this, device, cache, prepared, true);
  return cache.cached_bytes;
}

std::size_t Program::vulkan_scatter_dense_field_indices_field(
    SNode *src,
    SNode *indices,
    SNode *dst,
    int value_type,
    std::size_t src_n,
    std::size_t indices_n,
    std::size_t dst_n) {
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native dense field scatter is only available on "
              "Vulkan.");
  check_vulkan_indexed_copy_dense_field_indices_field_request(
      this, src, indices, dst, value_type, src_n, indices_n, dst_n, true);
  const size_t n = indices_n;
  if (n == 0) {
    return 0;
  }
  const size_t item_bytes = vulkan_transform_value_size(value_type);
  const size_t item_words = item_bytes / sizeof(uint32_t);
  const size_t word_count = n * item_words;
  TI_ERROR_IF(word_count >
                  static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native dense field scatter word count exceeds "
              "UINT32_MAX.");
  TI_ERROR_IF(dst_n >
                  static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native dense field scatter destination size exceeds "
              "UINT32_MAX.");
  DevicePtr src_ptr = get_dense_field_device_ptr(src);
  DevicePtr indices_ptr = get_dense_field_device_ptr(indices);
  DevicePtr dst_ptr = get_dense_field_device_ptr(dst);
  const size_t src_stride = get_dense_field_stride(src, item_bytes);
  const size_t dst_stride = get_dense_field_stride(dst, item_bytes);
  TI_ERROR_IF(src_stride != item_bytes || dst_stride != item_bytes,
              "Vulkan native dense field scatter with field indices currently "
              "requires contiguous source and destination fields.");

  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(!device,
              "Vulkan native dense field scatter requires a compute device.");
  auto cache_lease = get_indexed_copy_cache(this, device);
  auto &cache = *cache_lease;
  auto prepared = prepare_vulkan_indexed_copy(
      this, device, cache, src_ptr, indices_ptr, dst_ptr, n, src_n, dst_n,
      item_bytes, item_bytes, item_bytes, true);
  submit_vulkan_indexed_copy(this, device, cache, prepared, true);
  return cache.cached_bytes;
}

std::size_t Program::vulkan_scatter_add_ndarray(Ndarray *src,
                                                Ndarray *indices,
                                                Ndarray *dst,
                                                int value_type) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native scatter-add is only available on Vulkan.");
  TI_ERROR_IF(!src || !indices || !dst,
              "Vulkan native scatter-add received a null ndarray.");
  TI_ERROR_IF(src->shape.size() != 1 || indices->shape.size() != 1 ||
                  dst->shape.size() != 1,
              "Vulkan native scatter-add currently expects 1D ndarrays.");
  TI_ERROR_IF(src->get_nelement() != indices->get_nelement(),
              "Vulkan native scatter-add expects source and indices sizes to "
              "match.");
  TI_ERROR_IF(src->get_element_size() != dst->get_element_size(),
              "Vulkan native scatter-add source and destination dtypes differ.");
  TI_ERROR_IF(!vulkan_scatter_add_value_type_available(value_type),
              "Vulkan native scatter-add does not support the requested value "
              "type.");
  const size_t value_size = vulkan_scan_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0, "Unsupported Vulkan scatter-add value type.");
  TI_ERROR_IF(src->get_element_size() != value_size ||
                  indices->get_element_size() != sizeof(int32_t),
              "Vulkan native scatter-add dtype does not match the requested "
              "value type and i32 indices.");
  TI_ERROR_IF(indices->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native scatter-add currently supports at most UINT32_MAX "
              "source items.");
  const size_t n = indices->get_nelement();
  if (n == 0 || dst->get_nelement() == 0) {
    return 0;
  }
  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(!device, "Vulkan native scatter-add requires a compute device.");
  auto cache_lease = get_indexed_copy_cache(this, device);
  auto &cache = *cache_lease;
  auto prepared = prepare_vulkan_scatter_add(
      this, device, cache, src->ndarray_alloc_.get_ptr(),
      indices->ndarray_alloc_.get_ptr(), dst->ndarray_alloc_.get_ptr(), n,
      dst->get_nelement(), value_type, value_size, value_size, 1);
  submit_vulkan_scatter_add(this, device, cache, prepared, value_type);
  return cache.cached_bytes;
}

std::size_t Program::vulkan_scatter_add_member_ndarray(
    Ndarray *src,
    Ndarray *indices,
    Ndarray *dst,
    int value_type,
    std::size_t offset,
    std::size_t stride) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  return vulkan_scatter_add_strided_ndarray(
      src, indices, dst, value_type, offset, stride, 0,
      vulkan_scan_value_type_size(value_type));
}

std::size_t Program::vulkan_scatter_add_strided_ndarray(
    Ndarray *src,
    Ndarray *indices,
    Ndarray *dst,
    int value_type,
    std::size_t src_offset,
    std::size_t src_stride,
    std::size_t dst_offset,
    std::size_t dst_stride) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native strided scatter-add is only available on Vulkan.");
  check_vulkan_scatter_add_strided_request(
      src, indices, dst, value_type, src_offset, src_stride, dst_offset,
      dst_stride);
  TI_ERROR_IF(!vulkan_scatter_add_value_type_available(value_type),
              "Vulkan native strided scatter-add does not support the "
              "requested value type.");
  const size_t value_size = vulkan_scan_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "Unsupported Vulkan strided scatter-add value type.");
  TI_ERROR_IF(indices->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native strided scatter-add currently supports at most "
              "UINT32_MAX source items.");
  const size_t n = indices->get_nelement();
  if (n == 0 || dst->get_nelement() == 0) {
    return 0;
  }
  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(!device,
              "Vulkan native strided scatter-add requires a compute device.");
  auto cache_lease = get_indexed_copy_cache(this, device);
  auto &cache = *cache_lease;
  auto prepared = prepare_vulkan_scatter_add(
      this, device, cache, src->ndarray_alloc_.get_ptr(src_offset),
      indices->ndarray_alloc_.get_ptr(),
      dst->ndarray_alloc_.get_ptr(dst_offset), n, dst->get_nelement(),
      value_type, src_stride, dst_stride, 1);
  submit_vulkan_scatter_add(this, device, cache, prepared, value_type);
  return cache.cached_bytes;
}

std::size_t Program::vulkan_scatter_add_dense_field(SNode *src,
                                                    Ndarray *indices,
                                                    SNode *dst,
                                                    int value_type,
                                                    std::size_t src_n,
                                                    std::size_t dst_n) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native dense field scatter-add is only available on "
              "Vulkan.");
  TI_ERROR_IF(!src || !indices || !dst,
              "Vulkan native dense field scatter-add received a null "
              "argument.");
  TI_ERROR_IF(indices->shape.size() != 1,
              "Vulkan native dense field scatter-add expects 1D indices.");
  TI_ERROR_IF(indices->get_element_size() != sizeof(int32_t),
              "Vulkan native dense field scatter-add expects i32 indices.");
  TI_ERROR_IF(src_n != indices->get_nelement(),
              "Vulkan native dense field scatter-add expects source and "
              "indices sizes to match.");
  TI_ERROR_IF(!vulkan_scatter_add_value_type_available(value_type),
              "Vulkan native dense field scatter-add does not support the "
              "requested value type.");
  const size_t value_size = vulkan_scan_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "Unsupported Vulkan dense field scatter-add value type.");
  const size_t n = indices->get_nelement();
  if (n == 0 || dst_n == 0) {
    return 0;
  }
  TI_ERROR_IF(n > static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native dense field scatter-add currently supports at "
              "most UINT32_MAX source items.");
  TI_ERROR_IF(dst_n > static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native dense field scatter-add destination size exceeds "
              "UINT32_MAX.");
  DevicePtr src_ptr = get_dense_field_device_ptr(src);
  DevicePtr dst_ptr = get_dense_field_device_ptr(dst);
  const size_t src_stride = get_dense_field_stride(src, value_size);
  const size_t dst_stride = get_dense_field_stride(dst, value_size);
  auto check_param = [value_size](const char *name, size_t value) {
    TI_ERROR_IF(value % value_size != 0,
                "Vulkan native dense field scatter-add {} must align to "
                "value size.",
                name);
    TI_ERROR_IF(value / value_size >
                    static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
                "Vulkan native dense field scatter-add {} exceeds UINT32_MAX "
                "items.",
                name);
  };
  TI_ERROR_IF(src_stride < value_size || dst_stride < value_size,
              "Vulkan native dense field scatter-add received an invalid "
              "field stride.");
  check_param("source offset", src_ptr.offset);
  check_param("source stride", src_stride);
  check_param("destination offset", dst_ptr.offset);
  check_param("destination stride", dst_stride);

  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(!device,
              "Vulkan native dense field scatter-add requires a compute "
              "device.");
  auto cache_lease = get_indexed_copy_cache(this, device);
  auto &cache = *cache_lease;
  auto prepared = prepare_vulkan_scatter_add(
      this, device, cache, src_ptr, indices->ndarray_alloc_.get_ptr(), dst_ptr,
      n, dst_n, value_type, src_stride, dst_stride, 1);
  submit_vulkan_scatter_add(this, device, cache, prepared, value_type);
  return cache.cached_bytes;
}

std::size_t Program::vulkan_scatter_add_dense_field_packed(
    SNode *src,
    Ndarray *indices,
    SNode *dst,
    int value_type,
    std::size_t src_n,
    std::size_t dst_n,
    int lane_count) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native packed dense field scatter-add is only "
              "available on Vulkan.");
  TI_ERROR_IF(!src || !indices || !dst,
              "Vulkan native packed dense field scatter-add received a null "
              "argument.");
  TI_ERROR_IF(indices->shape.size() != 1 ||
                  indices->get_element_size() != sizeof(int32_t) ||
                  indices->get_nelement() != src_n,
              "Vulkan native packed dense field scatter-add expects 1D i32 "
              "indices matching source size.");
  TI_ERROR_IF(!vulkan_scatter_add_value_type_available(value_type),
              "Vulkan native packed dense field scatter-add does not support "
              "the requested value type.");
  const size_t value_size = vulkan_scan_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0 || lane_count <= 0,
              "Vulkan native packed dense field scatter-add received an "
              "invalid value type or lane count.");
  const size_t item_bytes = value_size * static_cast<size_t>(lane_count);
  const size_t n = indices->get_nelement();
  if (n == 0 || dst_n == 0) {
    return 0;
  }
  TI_ERROR_IF(n > static_cast<size_t>(std::numeric_limits<uint32_t>::max()) ||
                  dst_n >
                      static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native packed dense field scatter-add item count "
              "exceeds UINT32_MAX.");
  DevicePtr src_ptr = get_dense_field_device_ptr(src);
  DevicePtr dst_ptr = get_dense_field_device_ptr(dst);
  TI_ERROR_IF(get_dense_field_stride(src, value_size) != item_bytes ||
                  get_dense_field_stride(dst, value_size) != item_bytes,
              "Vulkan native packed dense field scatter-add expects a packed "
              "contiguous MatrixField layout.");
  auto check_param = [value_size](const char *name, size_t value) {
    TI_ERROR_IF(value % value_size != 0,
                "Vulkan native packed dense field scatter-add {} must align "
                "to value size.",
                name);
    TI_ERROR_IF(value / value_size >
                    static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
                "Vulkan native packed dense field scatter-add {} exceeds "
                "UINT32_MAX items.",
                name);
  };
  check_param("source offset", src_ptr.offset);
  check_param("destination offset", dst_ptr.offset);
  check_param("item stride", item_bytes);

  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(!device,
              "Vulkan native packed dense field scatter-add requires a "
              "compute device.");
  auto cache_lease = get_indexed_copy_cache(this, device);
  auto &cache = *cache_lease;
  auto prepared = prepare_vulkan_scatter_add(
      this, device, cache, src_ptr, indices->ndarray_alloc_.get_ptr(), dst_ptr,
      n, dst_n, value_type, item_bytes, item_bytes,
      static_cast<size_t>(lane_count));
  submit_vulkan_scatter_add(this, device, cache, prepared, value_type);
  return cache.cached_bytes;
}

std::size_t Program::vulkan_scatter_add_dense_field_packed_indices_field(
    SNode *src,
    SNode *indices,
    SNode *dst,
    int value_type,
    std::size_t src_n,
    std::size_t indices_n,
    std::size_t dst_n,
    int lane_count) {
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native packed dense field scatter-add is only "
              "available on Vulkan.");
  TI_ERROR_IF(!src || !indices || !dst,
              "Vulkan native packed dense field scatter-add received a null "
              "argument.");
  TI_ERROR_IF(src_n != indices_n,
              "Vulkan native packed dense field scatter-add expects source "
              "and field-index sizes to match.");
  TI_ERROR_IF(!vulkan_scatter_add_value_type_available(value_type),
              "Vulkan native packed dense field scatter-add does not support "
              "the requested value type.");
  const size_t value_size = vulkan_scan_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0 || lane_count <= 0,
              "Vulkan native packed dense field scatter-add received an "
              "invalid value type or lane count.");
  const size_t item_bytes = value_size * static_cast<size_t>(lane_count);
  const size_t n = indices_n;
  if (n == 0 || dst_n == 0) {
    return 0;
  }
  TI_ERROR_IF(n > static_cast<size_t>(std::numeric_limits<uint32_t>::max()) ||
                  dst_n >
                      static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native packed dense field scatter-add item count "
              "exceeds UINT32_MAX.");
  DevicePtr src_ptr = get_dense_field_device_ptr(src);
  DevicePtr indices_ptr = get_dense_field_device_ptr(indices);
  DevicePtr dst_ptr = get_dense_field_device_ptr(dst);
  TI_ERROR_IF(get_dense_field_stride(src, value_size) != item_bytes ||
                  get_dense_field_stride(dst, value_size) != item_bytes,
              "Vulkan native packed dense field scatter-add expects a packed "
              "contiguous MatrixField layout.");
  TI_ERROR_IF(get_dense_field_stride(indices, sizeof(int32_t)) !=
                  sizeof(int32_t),
              "Vulkan native packed dense field scatter-add requires "
              "contiguous i32 field indices.");
  auto check_param = [value_size](const char *name, size_t value) {
    TI_ERROR_IF(value % value_size != 0,
                "Vulkan native packed dense field scatter-add {} must align "
                "to value size.",
                name);
    TI_ERROR_IF(value / value_size >
                    static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
                "Vulkan native packed dense field scatter-add {} exceeds "
                "UINT32_MAX items.",
                name);
  };
  check_param("source offset", src_ptr.offset);
  check_param("destination offset", dst_ptr.offset);
  check_param("item stride", item_bytes);

  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(!device,
              "Vulkan native packed dense field scatter-add requires a "
              "compute device.");
  auto cache_lease = get_indexed_copy_cache(this, device);
  auto &cache = *cache_lease;
  auto prepared = prepare_vulkan_scatter_add(
      this, device, cache, src_ptr, indices_ptr, dst_ptr, n, dst_n, value_type,
      item_bytes, item_bytes, static_cast<size_t>(lane_count));
  submit_vulkan_scatter_add(this, device, cache, prepared, value_type);
  return cache.cached_bytes;
}

std::size_t Program::vulkan_scatter_add_dense_field_indices_field(
    SNode *src,
    SNode *indices,
    SNode *dst,
    int value_type,
    std::size_t src_n,
    std::size_t indices_n,
    std::size_t dst_n) {
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native dense field scatter-add is only available on "
              "Vulkan.");
  check_vulkan_indexed_copy_dense_field_indices_field_request(
      this, src, indices, dst, value_type, src_n, indices_n, dst_n, true);
  TI_ERROR_IF(!vulkan_scatter_add_value_type_available(value_type),
              "Vulkan native dense field scatter-add does not support the "
              "requested value type.");
  const size_t value_size = vulkan_scan_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "Unsupported Vulkan dense field scatter-add value type.");
  const size_t n = indices_n;
  if (n == 0 || dst_n == 0) {
    return 0;
  }
  TI_ERROR_IF(n > static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native dense field scatter-add currently supports at "
              "most UINT32_MAX source items.");
  TI_ERROR_IF(dst_n > static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native dense field scatter-add destination size exceeds "
              "UINT32_MAX.");
  DevicePtr src_ptr = get_dense_field_device_ptr(src);
  DevicePtr indices_ptr = get_dense_field_device_ptr(indices);
  DevicePtr dst_ptr = get_dense_field_device_ptr(dst);
  const size_t src_stride = get_dense_field_stride(src, value_size);
  const size_t dst_stride = get_dense_field_stride(dst, value_size);
  TI_ERROR_IF(src_stride != value_size || dst_stride != value_size,
              "Vulkan native dense field scatter-add with field indices "
              "currently requires contiguous source and destination fields.");

  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(!device,
              "Vulkan native dense field scatter-add requires a compute "
              "device.");
  auto cache_lease = get_indexed_copy_cache(this, device);
  auto &cache = *cache_lease;
  auto prepared = prepare_vulkan_scatter_add(
      this, device, cache, src_ptr, indices_ptr, dst_ptr, n, dst_n, value_type,
      src_stride, dst_stride, 1);
  submit_vulkan_scatter_add(this, device, cache, prepared, value_type);
  return cache.cached_bytes;
}

}  // namespace taichi::lang

#endif  // TI_WITH_VULKAN
