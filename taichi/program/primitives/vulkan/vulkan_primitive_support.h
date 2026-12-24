#pragma once

#include "taichi/rhi/device.h"
#include "taichi/program/program.h"
#include "taichi/common/sparse_block_size.h"
#include "taichi/runtime/native_operation.h"
#include "taichi/runtime/native_sort.h"
#include "taichi/runtime/native_scan.h"
#include "taichi/runtime/native_reduce.h"
#include "taichi/runtime/native_transform.h"
#include "taichi/runtime/native_indexed_copy.h"
#include "taichi/runtime/native_scatter_add.h"
#include "taichi/runtime/native_histogram.h"
#include "taichi/runtime/vulkan_diagnostic.h"
#include "taichi/runtime/vulkan_grouped_reduce.h"
#include "taichi/runtime/vulkan_bucket_builder.h"
#include "taichi/runtime/native_array_contract.h"
#include "taichi/system/timer.h"
#include "taichi/util/environ_config.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <utility>
#include <vector>

#if defined(TI_WITH_VULKAN)
#include "taichi/program/vulkan_command_replay.h"
#include "taichi/rhi/vulkan/vulkan_device.h"
#include "taichi/rhi/vulkan/vulkan_primitive_policy.h"

namespace taichi::lang::vulkan_primitive_detail {



inline constexpr uint32_t kBlockSize = 256;

inline size_t vulkan_resource_replay_ring_capacity(size_t requested = 1) {
  const int configured =
      get_environ_config("TI_VULKAN_RESOURCE_REPLAY_RING_SIZE", 32);
  const size_t base =
      static_cast<size_t>(std::max(1, configured));
  return std::max(base, requested);
}

struct VulkanResourceSetRing {
  Device *device{nullptr};
  std::vector<std::unique_ptr<ShaderResourceSet>> sets;
  size_t cursor{0};
  size_t capacity{0};
  bool exact_capacity{false};

  void reset() {
    sets.clear();
    cursor = 0;
    capacity = 0;
    device = nullptr;
  }

  void ensure_device(Device *dev, size_t requested = 1) {
    const auto needed = exact_capacity
                            ? requested
                            : vulkan_resource_replay_ring_capacity(requested);
    if (device == dev) {
      capacity = std::max(capacity, needed);
      return;
    }
    reset();
    device = dev;
    capacity = needed;
  }

  void rewind_for(size_t requested) {
    TI_ASSERT(requested <= capacity);
    if (cursor > capacity - requested) {
      cursor = 0;
    }
  }

  std::pair<ShaderResourceSet *, size_t> next_slot(Device *dev) {
    ensure_device(dev);
    if (cursor >= capacity) {
      cursor = 0;
    }
    if (cursor == sets.size()) {
      sets.emplace_back(dev->create_resource_set());
    }
    const size_t slot = cursor;
    ShaderResourceSet *result = sets[slot].get();
    ++cursor;
    return {result, slot};
  }

  ShaderResourceSet *next(Device *dev) {
    return next_slot(dev).first;
  }

  void ensure_preallocated(Device *dev, size_t requested) {
    ensure_device(dev, requested);
    while (sets.size() < capacity) {
      sets.emplace_back(dev->create_resource_set());
    }
  }
};

struct VulkanRwBufferBindingKey {
  DeviceAllocation alloc{kDeviceNullAllocation};
  uint64_t generation{0};
  uint64_t offset{0};
  size_t bytes{0};
  bool valid{false};

  bool matches(DeviceAllocation requested_alloc,
               uint64_t requested_generation,
               uint64_t requested_offset,
               size_t requested_bytes) const {
    return valid && alloc == requested_alloc &&
           generation == requested_generation && offset == requested_offset &&
           bytes == requested_bytes;
  }

  void set(DeviceAllocation requested_alloc,
           uint64_t requested_generation,
           uint64_t requested_offset,
           size_t requested_bytes) {
    alloc = requested_alloc;
    generation = requested_generation;
    offset = requested_offset;
    bytes = requested_bytes;
    valid = true;
  }

  void reset() {
    alloc = kDeviceNullAllocation;
    generation = 0;
    offset = 0;
    bytes = 0;
    valid = false;
  }
};

struct VulkanRwBufferBindingRequest {
  DeviceAllocation alloc{kDeviceNullAllocation};
  uint64_t offset{0};
  size_t bytes{0};
};

inline VulkanRwBufferBindingRequest rw_buffer_request(DeviceAllocation alloc,
                                               uint64_t offset,
                                               size_t bytes) {
  return {alloc, offset, bytes};
}

inline uint64_t vulkan_allocation_generation(DeviceAllocation alloc) {
  if (alloc == kDeviceNullAllocation) {
    return 0;
  }
  return static_cast<vulkan::VulkanDevice *>(alloc.device)
      ->allocation_generation(alloc);
}

template <size_t N>
struct VulkanRwBufferReplay {
  std::array<VulkanRwBufferBindingKey, N> bindings;

  void reset() {
    for (auto &binding : bindings) {
      binding.reset();
    }
  }

  bool rw_buffer(ShaderResourceSet *resource_set,
                 uint32_t binding,
                 DeviceAllocation alloc,
                 uint64_t offset,
                 size_t bytes) {
    auto &cached = bindings[binding];
    const uint64_t generation = vulkan_allocation_generation(alloc);
    if (cached.matches(alloc, generation, offset, bytes)) {
      return false;
    }
    resource_set->rw_buffer(binding, alloc.get_ptr(offset), bytes);
    cached.set(alloc, generation, offset, bytes);
    return true;
  }

  bool matches(uint32_t binding,
               DeviceAllocation alloc,
               uint64_t offset,
               size_t bytes) const {
    const auto &cached = bindings[binding];
    if (!cached.valid) {
      return false;
    }
    const uint64_t generation = vulkan_allocation_generation(alloc);
    return cached.matches(alloc, generation, offset, bytes);
  }
};

inline void prepare_resource_set_replay(Program *program,
                                 Device *device,
                                 VulkanResourceSetRing &ring,
                                 size_t requested);

template <size_t N>
struct VulkanReplayResourceSet {
  ShaderResourceSet *bindings{nullptr};
  VulkanRwBufferReplay<N> *replay{nullptr};
};

inline void push_vulkan_command_key_range(VulkanCommandReplayKey &key,
                                   DeviceAllocation alloc,
                                   uint64_t offset,
                                   size_t bytes) {
  key.push(alloc.alloc_id);
  key.push(vulkan_allocation_generation(alloc));
  key.push(offset);
  key.push(static_cast<uint64_t>(bytes));
}

template <size_t N>
struct VulkanResourceSetReplayRing {
  Device *device{nullptr};
  VulkanResourceSetRing ring;
  std::vector<VulkanRwBufferReplay<N>> replays;
  bool hot_valid{false};
  size_t hot_slot{0};

  void reset() {
    ring.reset();
    replays.clear();
    device = nullptr;
    hot_valid = false;
    hot_slot = 0;
  }

  void prepare(Program *program, Device *dev, size_t requested) {
    if (requested == 0) {
      return;
    }
    if (device != dev) {
      replays.clear();
      device = dev;
      hot_valid = false;
    }
    ring.ensure_device(dev, requested);
    // VulkanResourceSet::finalize() replaces a descriptor set while its old
    // instance is pinned by a recorded or submitted command buffer. Reusing a
    // wrapper slot therefore does not require a device wait: the command
    // buffer owns the exact descriptor set it recorded until fence retirement.
    ring.rewind_for(requested);
    (void)program;
    if (replays.size() < ring.capacity) {
      replays.resize(ring.capacity);
    }
  }

  VulkanReplayResourceSet<N> next(Device *dev) {
    auto [bindings, slot] = ring.next_slot(dev);
    if (device != dev) {
      replays.clear();
      device = dev;
      hot_valid = false;
    }
    if (replays.size() <= slot) {
      replays.resize(slot + 1);
    }
    hot_valid = true;
    hot_slot = slot;
    return {bindings, &replays[slot]};
  }

  bool hot_matches(
      const std::array<VulkanRwBufferBindingRequest, N> &requests) const {
    if (!hot_valid || hot_slot >= ring.sets.size() ||
        hot_slot >= replays.size()) {
      return false;
    }
    const auto &replay = replays[hot_slot];
    for (uint32_t i = 0; i < N; ++i) {
      if (!replay.matches(i, requests[i].alloc, requests[i].offset,
                          requests[i].bytes)) {
        return false;
      }
    }
    return true;
  }

  VulkanReplayResourceSet<N> bind(
      Program *program,
      Device *dev,
      const std::array<VulkanRwBufferBindingRequest, N> &requests) {
    if (device != dev) {
      replays.clear();
      device = dev;
      hot_valid = false;
    }
    if (hot_matches(requests)) {
      return {ring.sets[hot_slot].get(), &replays[hot_slot]};
    }
    prepare(program, dev, 1);
    auto resource = next(dev);
    for (uint32_t i = 0; i < N; ++i) {
      resource.replay->rw_buffer(resource.bindings, i, requests[i].alloc,
                                 requests[i].offset, requests[i].bytes);
    }
    return resource;
  }
};

inline void prepare_resource_set_replay(Program *program,
                                 Device *device,
                                 VulkanResourceSetRing &ring,
                                 size_t requested) {
  if (requested == 0) {
    return;
  }
  ring.ensure_device(device, requested);
  ring.rewind_for(requested);
  (void)program;
  ring.ensure_preallocated(device, requested);
}

struct VulkanSortCpuProfileSample {
  uint64_t sort_calls{0};
  uint64_t lambda_calls{0};
  uint64_t workspace_reallocs{0};
  uint64_t realloc_sync_calls{0};
  uint64_t internal_sync_calls{0};
  uint64_t dispatch_calls{0};
  uint64_t bind_pipeline_calls{0};
  uint64_t bind_shader_resources_calls{0};
  uint64_t resource_set_calls{0};
  uint64_t resource_set_create_calls{0};
  uint64_t rw_buffer_calls{0};
  uint64_t buffer_fill_calls{0};
  uint64_t buffer_barrier_calls{0};
  uint64_t buffer_copy_calls{0};
  double total_call_us{0.0};
  double get_cache_us{0.0};
  double ensure_workspace_us{0.0};
  double enqueue_us{0.0};
  double realloc_sync_us{0.0};
  double internal_sync_us{0.0};
  double lambda_total_us{0.0};
  double radix8_body_us{0.0};
  double bind_pipeline_us{0.0};
  double bind_shader_resources_us{0.0};
  double profiler_scope_us{0.0};
  double dispatch_us{0.0};
  double resource_set_us{0.0};
  double rw_buffer_us{0.0};
  double buffer_fill_us{0.0};
  double buffer_barrier_us{0.0};
  double buffer_copy_us{0.0};

  void add(const VulkanSortCpuProfileSample &other) {
#define TI_VULKAN_SORT_PROFILE_ADD_FIELD(name) name += other.name
    TI_VULKAN_SORT_PROFILE_ADD_FIELD(sort_calls);
    TI_VULKAN_SORT_PROFILE_ADD_FIELD(lambda_calls);
    TI_VULKAN_SORT_PROFILE_ADD_FIELD(workspace_reallocs);
    TI_VULKAN_SORT_PROFILE_ADD_FIELD(realloc_sync_calls);
    TI_VULKAN_SORT_PROFILE_ADD_FIELD(internal_sync_calls);
    TI_VULKAN_SORT_PROFILE_ADD_FIELD(dispatch_calls);
    TI_VULKAN_SORT_PROFILE_ADD_FIELD(bind_pipeline_calls);
    TI_VULKAN_SORT_PROFILE_ADD_FIELD(bind_shader_resources_calls);
    TI_VULKAN_SORT_PROFILE_ADD_FIELD(resource_set_calls);
    TI_VULKAN_SORT_PROFILE_ADD_FIELD(resource_set_create_calls);
    TI_VULKAN_SORT_PROFILE_ADD_FIELD(rw_buffer_calls);
    TI_VULKAN_SORT_PROFILE_ADD_FIELD(buffer_fill_calls);
    TI_VULKAN_SORT_PROFILE_ADD_FIELD(buffer_barrier_calls);
    TI_VULKAN_SORT_PROFILE_ADD_FIELD(buffer_copy_calls);
    TI_VULKAN_SORT_PROFILE_ADD_FIELD(total_call_us);
    TI_VULKAN_SORT_PROFILE_ADD_FIELD(get_cache_us);
    TI_VULKAN_SORT_PROFILE_ADD_FIELD(ensure_workspace_us);
    TI_VULKAN_SORT_PROFILE_ADD_FIELD(enqueue_us);
    TI_VULKAN_SORT_PROFILE_ADD_FIELD(realloc_sync_us);
    TI_VULKAN_SORT_PROFILE_ADD_FIELD(internal_sync_us);
    TI_VULKAN_SORT_PROFILE_ADD_FIELD(lambda_total_us);
    TI_VULKAN_SORT_PROFILE_ADD_FIELD(radix8_body_us);
    TI_VULKAN_SORT_PROFILE_ADD_FIELD(bind_pipeline_us);
    TI_VULKAN_SORT_PROFILE_ADD_FIELD(bind_shader_resources_us);
    TI_VULKAN_SORT_PROFILE_ADD_FIELD(profiler_scope_us);
    TI_VULKAN_SORT_PROFILE_ADD_FIELD(dispatch_us);
    TI_VULKAN_SORT_PROFILE_ADD_FIELD(resource_set_us);
    TI_VULKAN_SORT_PROFILE_ADD_FIELD(rw_buffer_us);
    TI_VULKAN_SORT_PROFILE_ADD_FIELD(buffer_fill_us);
    TI_VULKAN_SORT_PROFILE_ADD_FIELD(buffer_barrier_us);
    TI_VULKAN_SORT_PROFILE_ADD_FIELD(buffer_copy_us);
#undef TI_VULKAN_SORT_PROFILE_ADD_FIELD
  }
};

inline double profile_time_us() {
  return Time::get_time() * 1000000.0;
}

inline std::unique_ptr<Pipeline> create_pipeline_from_spv(Device *device,
                                                   const uint32_t *spv,
                                                   size_t spv_bytes,
                                                   const std::string &name) {
  PipelineSourceDesc desc{PipelineSourceType::spirv_binary,
                          spv,
                          spv_bytes,
                          PipelineStageType::compute};
  return create_compute_pipeline_checked(*device, desc, name);
}

template <size_t N>
inline std::unique_ptr<Pipeline> create_pipeline(Device *device,
                                          const uint32_t (&spv)[N],
                                          const std::string &name) {
  return create_pipeline_from_spv(device, spv, sizeof(spv), name);
}

template <size_t N, size_t M>
inline std::unique_ptr<Pipeline> create_f32_indexed_add_pipeline(
    Device *device,
    const uint32_t (&native)[N],
    const uint32_t (&cas)[M],
    const std::string &name) {
  if (device->get_caps().get(DeviceCapability::spirv_has_atomic_float_add)) {
    return create_pipeline(device, native, name);
  }
  return create_pipeline(device, cas, name + "_cas");
}

inline vulkan::PrimitiveSubgroups check_primitive_workgroup(Device *device,
                                                     const char *operation) {
  const auto caps =
      vulkan::primitive_subgroups(*static_cast<vulkan::VulkanDevice *>(device));
  TI_ERROR_IF(!caps.supports_workgroup(),
              "Vulkan {} needs 256 invocations along X, device limit is {}",
              operation, caps.max_threads);
  return caps;
}

inline UPipeline create_subgroup_pipeline(Device *device,
                                   const uint32_t *spv,
                                   size_t bytes,
                                   const std::string &name) {
  // SPIR-V 1.6 permits varying subgroup widths even without a stage flag.
  TI_ERROR_IF(spv[1] >= 0x00010600, "{} requires fixed-width subgroup SPIR-V",
              name);
  PipelineSourceDesc desc{PipelineSourceType::spirv_binary, spv, bytes,
                          PipelineStageType::compute};
  return static_cast<vulkan::VulkanDevice *>(device)
      ->create_compute_pipeline_checked(desc, name, nullptr,
                                        /*require_full_subgroups=*/true);
}

template <size_t N>
inline UPipeline create_subgroup_pipeline(Device *device,
                                   const uint32_t (&spv)[N],
                                   const std::string &name) {
  return create_subgroup_pipeline(device, spv, sizeof(spv), name);
}

template <typename Cache, typename Prepare>
PrimitiveWorkspaceArena::Lease<Cache> acquire_vulkan_cache(
    Program *program,
    PrimitiveWorkspaceFamily family,
    Prepare prepare) {
  TI_ERROR_IF(program == nullptr,
              "Vulkan primitive workspace requires a Program owner");
  auto lease = program->primitive_workspace_arena().acquire<Cache>(
      {PrimitiveWorkspaceBackend::vulkan, family, 0, 0},
      [] { return std::make_shared<Cache>(); });
  prepare(*lease);
  return lease;
}

inline void dispatch_pipeline(CommandList *cmdlist,
                       Pipeline *pipeline,
                       ShaderResourceSet *bindings,
                       uint32_t groups,
                       uint32_t groups_y,
                       uint32_t groups_z,
                       const char *scope_name,
                       VulkanSortCpuProfileSample *profile = nullptr) {
  if (profile) {
    double start = profile_time_us();
    cmdlist->bind_pipeline(pipeline);
    profile->bind_pipeline_calls++;
    profile->bind_pipeline_us += profile_time_us() - start;
  } else {
    cmdlist->bind_pipeline(pipeline);
  }
  RhiResult bind_status;
  if (profile) {
    double start = profile_time_us();
    bind_status = cmdlist->bind_shader_resources(bindings);
    profile->bind_shader_resources_calls++;
    profile->bind_shader_resources_us += profile_time_us() - start;
  } else {
    bind_status = cmdlist->bind_shader_resources(bindings);
  }
  TI_ERROR_IF(bind_status != RhiResult::success,
              "Vulkan sort resource binding failed: RhiResult({})",
              bind_status);
  if (scope_name && profile) {
    double start = profile_time_us();
    cmdlist->begin_profiler_scope(scope_name);
    profile->profiler_scope_us += profile_time_us() - start;
  } else if (scope_name) {
    cmdlist->begin_profiler_scope(scope_name);
  }
  RhiResult dispatch_status;
  if (profile) {
    double start = profile_time_us();
    dispatch_status = cmdlist->dispatch(groups, groups_y, groups_z);
    profile->dispatch_calls++;
    profile->dispatch_us += profile_time_us() - start;
  } else {
    dispatch_status = cmdlist->dispatch(groups, groups_y, groups_z);
  }
  if (scope_name && profile) {
    double start = profile_time_us();
    cmdlist->end_profiler_scope();
    profile->profiler_scope_us += profile_time_us() - start;
  } else if (scope_name) {
    cmdlist->end_profiler_scope();
  }
  TI_ERROR_IF(dispatch_status != RhiResult::success,
              "Vulkan sort dispatch failed: RhiResult({})", dispatch_status);
}

inline void dispatch_pipeline_with_push_constants(CommandList *cmdlist,
                                           Pipeline *pipeline,
                                           ShaderResourceSet *bindings,
                                           const void *push_data,
                                           uint32_t push_bytes,
                                           uint32_t groups,
                                           uint32_t groups_y,
                                           uint32_t groups_z,
                                           const char *scope_name = nullptr,
                                           VulkanSortCpuProfileSample *profile =
                                               nullptr) {
  if (profile) {
    double start = profile_time_us();
    cmdlist->bind_pipeline(pipeline);
    profile->bind_pipeline_calls++;
    profile->bind_pipeline_us += profile_time_us() - start;
  } else {
    cmdlist->bind_pipeline(pipeline);
  }
  RhiResult bind_status;
  if (profile) {
    double start = profile_time_us();
    bind_status = cmdlist->bind_shader_resources(bindings);
    profile->bind_shader_resources_calls++;
    profile->bind_shader_resources_us += profile_time_us() - start;
  } else {
    bind_status = cmdlist->bind_shader_resources(bindings);
  }
  TI_ERROR_IF(bind_status != RhiResult::success,
              "Vulkan sort resource binding failed: RhiResult({})",
              bind_status);
  static_cast<vulkan::VulkanCommandList *>(cmdlist)->push_constants(push_data,
                                                                    push_bytes);
  if (scope_name && profile) {
    double start = profile_time_us();
    cmdlist->begin_profiler_scope(scope_name);
    profile->profiler_scope_us += profile_time_us() - start;
  } else if (scope_name) {
    cmdlist->begin_profiler_scope(scope_name);
  }
  RhiResult dispatch_status;
  if (profile) {
    double start = profile_time_us();
    dispatch_status = cmdlist->dispatch(groups, groups_y, groups_z);
    profile->dispatch_calls++;
    profile->dispatch_us += profile_time_us() - start;
  } else {
    dispatch_status = cmdlist->dispatch(groups, groups_y, groups_z);
  }
  if (scope_name && profile) {
    double start = profile_time_us();
    cmdlist->end_profiler_scope();
    profile->profiler_scope_us += profile_time_us() - start;
  } else if (scope_name) {
    cmdlist->end_profiler_scope();
  }
  TI_ERROR_IF(dispatch_status != RhiResult::success,
              "Vulkan sort dispatch failed: RhiResult({})", dispatch_status);
}

inline std::vector<size_t> scan_level_lengths(size_t n) {
  std::vector<size_t> levels;
  while (n > 0) {
    levels.push_back(n);
    if (n <= kBlockSize) {
      break;
    }
    n = (n + kBlockSize - 1) / kBlockSize;
  }
  return levels;
}

inline size_t scan_workspace_bytes(const std::vector<size_t> &levels,
                            size_t item_size,
                            size_t alignment) {
  size_t bytes = 0;
  for (size_t i = 1; i < levels.size(); ++i) {
    bytes += (alignment - bytes % alignment) % alignment;
    bytes += levels[i] * item_size;
  }
  return bytes;
}

inline size_t vulkan_scan_value_type_size(int value_type) {
  switch (value_type) {
    case 0:
    case 1:
    case 2:
      return sizeof(uint32_t);
    case 3:
    case 4:
    case 5:
      return sizeof(uint64_t);
    default:
      return 0;
  }
}

inline size_t strided_binding_bytes(size_t n,
                             size_t value_size,
                             size_t offset,
                             size_t stride) {
  if (n == 0) {
    return value_size;
  }
  return offset + (n - 1) * stride + value_size;
}

inline bool supports_vulkan_primitive_workgroup(const Program &program) {
  if (program.compile_config().arch != Arch::vulkan)
    return false;
  auto *device = static_cast<vulkan::VulkanDevice *>(
      const_cast<Program &>(program).get_compute_device());
  return device && vulkan::primitive_subgroups(*device).supports_workgroup();
}

inline std::size_t vulkan_transform_value_size(int value_type) {
  TI_ERROR_IF(value_type < 0 || value_type > 5,
              "Vulkan native transform received an unsupported value type.");
  return (value_type == 3 || value_type == 4 || value_type == 5)
             ? sizeof(uint64_t)
             : sizeof(uint32_t);
}


inline void check_vulkan_transform_strided_range(const char *role,
                                          Ndarray *arr,
                                          size_t logical_items,
                                          size_t value_size,
                                          size_t offset,
                                          size_t stride) {
  TI_ERROR_IF(stride < value_size,
              "Vulkan native strided transform {} stride is smaller than "
              "value size.",
              role);
  TI_ERROR_IF(offset % value_size != 0 || stride % value_size != 0,
              "Vulkan native strided transform {} offset/stride must align "
              "to value size.",
              role);
  TI_ERROR_IF(offset % sizeof(uint32_t) != 0 ||
                  stride % sizeof(uint32_t) != 0,
              "Vulkan native strided transform {} offset/stride must be "
              "uint32-word aligned.",
              role);
  if (logical_items == 0) {
    return;
  }
  const size_t buffer_bytes = arr->get_nelement() * arr->get_element_size();
  TI_ERROR_IF(buffer_bytes < value_size,
              "Vulkan native strided transform {} buffer is smaller than "
              "value size.",
              role);
  TI_ERROR_IF(offset > buffer_bytes - value_size,
              "Vulkan native strided transform {} offset is out of bounds.",
              role);
  const size_t last = offset + (logical_items - 1) * stride + value_size;
  TI_ERROR_IF(last > buffer_bytes,
              "Vulkan native strided transform {} range is out of bounds.",
              role);
}

inline void check_vulkan_transform_strided_request(Ndarray *src,
                                            Ndarray *dst,
                                            int value_type,
                                            size_t src_offset,
                                            size_t src_stride,
                                            size_t dst_offset,
                                            size_t dst_stride) {
  TI_ERROR_IF(!src || !dst,
              "Vulkan native strided transform received a null ndarray.");
  TI_ERROR_IF(src->get_nelement() != dst->get_nelement(),
              "Vulkan native strided transform source and destination sizes "
              "differ.");
  const size_t value_size = vulkan_transform_value_size(value_type);
  check_vulkan_transform_strided_range("source", src, src->get_nelement(),
                                       value_size, src_offset, src_stride);
  check_vulkan_transform_strided_range("destination", dst, dst->get_nelement(),
                                       value_size, dst_offset, dst_stride);
}

inline void check_vulkan_transform_packed_strided_range(const char *role,
                                                 Ndarray *arr,
                                                 size_t logical_items,
                                                 size_t value_size,
                                                 int lane_count,
                                                 size_t offset,
                                                 size_t stride) {
  TI_ERROR_IF(lane_count <= 0,
              "Vulkan native packed strided transform lane count must be "
              "positive.");
  const size_t payload_bytes = static_cast<size_t>(lane_count) * value_size;
  TI_ERROR_IF(stride < payload_bytes,
              "Vulkan native packed strided transform {} stride is smaller "
              "than payload.",
              role);
  TI_ERROR_IF(offset % value_size != 0 || stride % value_size != 0,
              "Vulkan native packed strided transform {} offset/stride must "
              "align to value size.",
              role);
  TI_ERROR_IF(offset % sizeof(uint32_t) != 0 ||
                  stride % sizeof(uint32_t) != 0,
              "Vulkan native packed strided transform {} offset/stride must "
              "be uint32-word aligned.",
              role);
  if (logical_items == 0) {
    return;
  }
  const size_t buffer_bytes = arr->get_nelement() * arr->get_element_size();
  TI_ERROR_IF(buffer_bytes < payload_bytes,
              "Vulkan native packed strided transform {} buffer is smaller "
              "than payload.",
              role);
  TI_ERROR_IF(offset > buffer_bytes - payload_bytes,
              "Vulkan native packed strided transform {} offset is out of "
              "bounds.",
              role);
  const size_t last =
      offset + (logical_items - 1) * stride + payload_bytes;
  TI_ERROR_IF(last > buffer_bytes,
              "Vulkan native packed strided transform {} range is out of "
              "bounds.",
              role);
}

inline void check_vulkan_transform_packed_strided_request(Ndarray *src,
                                                   Ndarray *dst,
                                                   int value_type,
                                                   int lane_count,
                                                   size_t src_offset,
                                                   size_t src_stride,
                                                   size_t dst_offset,
                                                   size_t dst_stride) {
  TI_ERROR_IF(!src || !dst,
              "Vulkan native packed strided transform received a null "
              "ndarray.");
  TI_ERROR_IF(src->get_nelement() != dst->get_nelement(),
              "Vulkan native packed strided transform source and destination "
              "sizes differ.");
  const size_t value_size = vulkan_transform_value_size(value_type);
  check_vulkan_transform_packed_strided_range(
      "source", src, src->get_nelement(), value_size, lane_count, src_offset,
      src_stride);
  check_vulkan_transform_packed_strided_range(
      "destination", dst, dst->get_nelement(), value_size, lane_count,
      dst_offset, dst_stride);
}

inline void check_vulkan_indexed_copy_strided_request(Ndarray *src,
                                               Ndarray *indices,
                                               Ndarray *dst,
                                               std::size_t item_bytes,
                                               std::size_t src_offset,
                                               std::size_t src_stride,
                                               std::size_t dst_offset,
                                               std::size_t dst_stride,
                                               bool scatter) {
  TI_ERROR_IF(!src || !indices || !dst,
              "Vulkan native strided indexed-copy received a null ndarray.");
  TI_ERROR_IF(src->shape.size() != 1 || indices->shape.size() != 1 ||
                  dst->shape.size() != 1,
              "Vulkan native strided indexed-copy expects 1D ndarrays.");
  TI_ERROR_IF(indices->get_element_size() != sizeof(int32_t),
              "Vulkan native strided indexed-copy expects i32 indices.");
  TI_ERROR_IF(item_bytes == 0 || item_bytes % sizeof(uint32_t) != 0,
              "Vulkan native strided indexed-copy item size must be a "
              "positive uint32-word multiple.");
  if (scatter) {
    TI_ERROR_IF(src->get_nelement() != indices->get_nelement(),
                "Vulkan native strided scatter expects source and indices "
                "sizes to match.");
  } else {
    TI_ERROR_IF(indices->get_nelement() != dst->get_nelement(),
                "Vulkan native strided gather expects indices and destination "
                "sizes to match.");
  }
  auto check_range = [&](const char *role, Ndarray *arr,
                         std::size_t logical_items, std::size_t offset,
                         std::size_t stride) {
    TI_ERROR_IF(stride < item_bytes,
                "Vulkan native strided indexed-copy {} stride is smaller "
                "than item size.",
                role);
    TI_ERROR_IF(offset % sizeof(uint32_t) != 0 ||
                    stride % sizeof(uint32_t) != 0,
                "Vulkan native strided indexed-copy {} offset/stride must "
                "be uint32-word aligned.",
                role);
    if (logical_items == 0) {
      return;
    }
    const std::size_t bytes = arr->get_nelement() * arr->get_element_size();
    TI_ERROR_IF(bytes < item_bytes,
                "Vulkan native strided indexed-copy {} buffer is smaller "
                "than item size.",
                role);
    TI_ERROR_IF(offset > bytes - item_bytes,
                "Vulkan native strided indexed-copy {} offset is out of "
                "bounds.",
                role);
    const std::size_t last = offset + (logical_items - 1) * stride + item_bytes;
    TI_ERROR_IF(last > bytes,
                "Vulkan native strided indexed-copy {} range is out of "
                "bounds.",
                role);
  };
  check_range("source", src, src->get_nelement(), src_offset, src_stride);
  check_range("destination", dst, dst->get_nelement(), dst_offset,
              dst_stride);
}

inline void check_vulkan_indexed_copy_dense_field_request(Program *program,
                                                   SNode *src,
                                                   Ndarray *indices,
                                                   SNode *dst,
                                                   int value_type,
                                                   std::size_t src_n,
                                                   std::size_t dst_n,
                                                   bool scatter) {
  TI_ERROR_IF(!program || !src || !indices || !dst,
              "Vulkan native dense field indexed-copy received a null "
              "argument.");
  TI_ERROR_IF(indices->shape.size() != 1,
              "Vulkan native dense field indexed-copy expects 1D indices.");
  TI_ERROR_IF(indices->get_element_size() != sizeof(int32_t),
              "Vulkan native dense field indexed-copy expects i32 indices.");
  const std::size_t item_bytes = vulkan_transform_value_size(value_type);
  TI_ERROR_IF(item_bytes == 0 || item_bytes % sizeof(uint32_t) != 0,
              "Vulkan native dense field indexed-copy item size must be a "
              "positive uint32-word multiple.");
  if (scatter) {
    TI_ERROR_IF(src_n != indices->get_nelement(),
                "Vulkan native dense field scatter expects source and "
                "indices sizes to match.");
  } else {
    TI_ERROR_IF(indices->get_nelement() != dst_n,
                "Vulkan native dense field gather expects indices and "
                "destination sizes to match.");
  }
  const std::size_t src_stride = program->get_dense_field_stride(src, item_bytes);
  const std::size_t dst_stride = program->get_dense_field_stride(dst, item_bytes);
  TI_ERROR_IF(src_stride < item_bytes || dst_stride < item_bytes,
              "Vulkan native dense field indexed-copy received an invalid "
              "field stride.");
  TI_ERROR_IF(src_stride % sizeof(uint32_t) != 0 ||
                  dst_stride % sizeof(uint32_t) != 0,
              "Vulkan native dense field indexed-copy stride must be "
              "uint32-word aligned.");
}

inline void check_vulkan_indexed_copy_dense_field_indices_field_request(
    Program *program,
    SNode *src,
    SNode *indices,
    SNode *dst,
    int value_type,
    std::size_t src_n,
    std::size_t indices_n,
    std::size_t dst_n,
    bool scatter) {
  TI_ERROR_IF(!program || !src || !indices || !dst,
              "Vulkan native dense field indexed-copy received a null "
              "argument.");
  const std::size_t item_bytes = vulkan_transform_value_size(value_type);
  TI_ERROR_IF(item_bytes == 0 || item_bytes % sizeof(uint32_t) != 0,
              "Vulkan native dense field indexed-copy item size must be a "
              "positive uint32-word multiple.");
  if (scatter) {
    TI_ERROR_IF(src_n != indices_n,
                "Vulkan native dense field scatter expects source and "
                "indices sizes to match.");
  } else {
    TI_ERROR_IF(indices_n != dst_n,
                "Vulkan native dense field gather expects indices and "
                "destination sizes to match.");
  }
  const std::size_t src_stride = program->get_dense_field_stride(src, item_bytes);
  const std::size_t index_stride =
      program->get_dense_field_stride(indices, sizeof(int32_t));
  const std::size_t dst_stride = program->get_dense_field_stride(dst, item_bytes);
  TI_ERROR_IF(src_stride < item_bytes || dst_stride < item_bytes ||
                  index_stride < sizeof(int32_t),
              "Vulkan native dense field indexed-copy received an invalid "
              "field stride.");
  TI_ERROR_IF(index_stride != sizeof(int32_t),
              "Vulkan native dense field indexed-copy currently requires "
              "contiguous i32 indices when indices are stored in a field.");
  TI_ERROR_IF(src_stride % sizeof(uint32_t) != 0 ||
                  dst_stride % sizeof(uint32_t) != 0,
              "Vulkan native dense field indexed-copy stride must be "
              "uint32-word aligned.");
}


inline void check_vulkan_reduce_strided_request(Ndarray *values,
                                         Ndarray *output,
                                         int value_type,
                                         std::size_t values_offset,
                                         std::size_t values_stride,
                                         std::size_t output_offset,
                                         std::size_t output_stride,
                                         int op) {
  TI_ERROR_IF(!values || !output,
              "Vulkan native strided reduce received null ndarray.");
  TI_ERROR_IF(values->shape.size() != 1 || output->shape.size() != 1,
              "Vulkan native strided reduce expects 1D ndarrays.");
  TI_ERROR_IF(values->get_nelement() == 0,
              "Vulkan native strided reduce expects at least one input item.");
  TI_ERROR_IF(output->get_nelement() < 1,
              "Vulkan native strided reduce output must contain at least one "
              "item.");
  const std::size_t value_size = vulkan_transform_value_size(value_type);
  TI_ERROR_IF(op < 0 || op > 2,
              "Vulkan native strided reduce supports only sum/min/max "
              "operations.");
  auto check_range = [&](const char *role, Ndarray *arr,
                         std::size_t logical_items, std::size_t offset,
                         std::size_t stride) {
    TI_ERROR_IF(stride < value_size,
                "Vulkan native strided reduce {} stride is smaller than "
                "value size.",
                role);
    TI_ERROR_IF(offset % value_size != 0 || stride % value_size != 0,
                "Vulkan native strided reduce {} offset/stride must align "
                "to value size.",
                role);
    const std::size_t bytes = arr->get_nelement() * arr->get_element_size();
    TI_ERROR_IF(bytes < value_size,
                "Vulkan native strided reduce {} buffer is smaller than "
                "value size.",
                role);
    TI_ERROR_IF(offset > bytes - value_size,
                "Vulkan native strided reduce {} offset is out of bounds.",
                role);
    const std::size_t last =
        offset + (logical_items - 1) * stride + value_size;
    TI_ERROR_IF(last > bytes,
                "Vulkan native strided reduce {} range is out of bounds.",
                role);
    TI_ERROR_IF(offset % sizeof(uint32_t) != 0 ||
                    stride % sizeof(uint32_t) != 0,
                "Vulkan native strided reduce {} offset/stride must be "
                "uint32-word aligned.",
                role);
  };
  check_range("source", values, values->get_nelement(), values_offset,
              values_stride);
  check_range("destination", output, 1, output_offset, output_stride);
}

inline void check_vulkan_scan_member_request(Ndarray *data,
                                      int value_type,
                                      std::size_t offset,
                                      std::size_t stride) {
  TI_ERROR_IF(!data, "Vulkan native strided scan received null ndarray.");
  TI_ERROR_IF(data->shape.size() != 1,
              "Vulkan native strided scan expects a 1D ndarray.");
  const std::size_t value_size = vulkan_scan_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "Vulkan native strided scan received an unsupported value type.");
  TI_ERROR_IF(stride < value_size,
              "Vulkan native strided scan source stride is smaller than value "
              "size.");
  TI_ERROR_IF(offset % value_size != 0 || stride % value_size != 0,
              "Vulkan native strided scan source offset/stride must align to "
              "value size.");
  const std::size_t n = data->get_nelement();
  if (n == 0) {
    return;
  }
  const std::size_t src_bytes = n * data->get_element_size();
  TI_ERROR_IF(src_bytes < value_size,
              "Vulkan native strided scan source buffer is smaller than "
              "value size.");
  TI_ERROR_IF(offset > src_bytes - value_size,
              "Vulkan native strided scan source offset is out of bounds.");
  const std::size_t last = offset + (n - 1) * stride + value_size;
  TI_ERROR_IF(last > src_bytes,
              "Vulkan native strided scan source range is out of bounds.");
  TI_ERROR_IF(offset % sizeof(uint32_t) != 0 || stride % sizeof(uint32_t) != 0,
              "Vulkan native strided scan source offset/stride must be "
              "uint32-word aligned.");
}



inline void check_vulkan_strided_range(const char *op_name,
                                const char *arg_name,
                                Ndarray *arr,
                                size_t logical_items,
                                size_t value_size,
                                size_t offset,
                                size_t stride) {
  TI_ERROR_IF(stride < value_size,
              "{} {} stride is smaller than value size.", op_name, arg_name);
  TI_ERROR_IF(offset % value_size != 0 || stride % value_size != 0,
              "{} {} offset/stride must align to value size.", op_name,
              arg_name);
  TI_ERROR_IF(offset % sizeof(uint32_t) != 0 ||
                  stride % sizeof(uint32_t) != 0,
              "{} {} offset/stride must be uint32-word aligned.", op_name,
              arg_name);
  if (logical_items == 0) {
    return;
  }
  const size_t buffer_bytes = logical_items * arr->get_element_size();
  TI_ERROR_IF(buffer_bytes < value_size,
              "{} {} buffer is smaller than value size.", op_name, arg_name);
  TI_ERROR_IF(offset > buffer_bytes - value_size,
              "{} {} offset is out of bounds.", op_name, arg_name);
  const size_t last = offset + (logical_items - 1) * stride + value_size;
  TI_ERROR_IF(last > buffer_bytes, "{} {} range is out of bounds.", op_name,
              arg_name);
}

inline void check_vulkan_scatter_add_strided_request(Ndarray *src,
                                              Ndarray *indices,
                                              Ndarray *dst,
                                              int value_type,
                                              size_t src_offset,
                                              size_t src_stride,
                                              size_t dst_offset,
                                              size_t dst_stride) {
  const char *op_name = "Vulkan native strided scatter-add";
  TI_ERROR_IF(!src || !indices || !dst, "{} received a null ndarray.",
              op_name);
  TI_ERROR_IF(src->shape.size() != 1 || indices->shape.size() != 1 ||
                  dst->shape.size() != 1,
              "{} expects 1D ndarrays.", op_name);
  TI_ERROR_IF(src->get_nelement() != indices->get_nelement(),
              "{} source and indices sizes differ.", op_name);
  const size_t value_size = vulkan_scan_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0, "{} received an unsupported value type.",
              op_name);
  TI_ERROR_IF(indices->get_element_size() != sizeof(int32_t),
              "{} expects i32 indices.", op_name);
  check_vulkan_strided_range(op_name, "source", src, src->get_nelement(),
                             value_size, src_offset, src_stride);
  check_vulkan_strided_range(op_name, "destination", dst, dst->get_nelement(),
                             value_size, dst_offset, dst_stride);
}

inline void check_vulkan_grouped_reduce_strided_keys_request(Ndarray *keys,
                                                      Ndarray *values,
                                                      Ndarray *output,
                                                      int value_type,
                                                      size_t keys_offset,
                                                      size_t keys_stride,
                                                      size_t values_offset,
                                                      size_t values_stride,
                                                      size_t output_offset,
                                                      size_t output_stride,
                                                      int op) {
  const char *op_name = "Vulkan native strided grouped reduce";
  TI_ERROR_IF(!keys || !values || !output, "{} received a null ndarray.",
              op_name);
  TI_ERROR_IF(keys->shape.size() != 1 || values->shape.size() != 1 ||
                  output->shape.size() != 1,
              "{} expects 1D ndarrays.", op_name);
  TI_ERROR_IF(keys->get_nelement() != values->get_nelement(),
              "{} keys and values sizes differ.", op_name);
  TI_ERROR_IF(output->get_nelement() == 0,
              "{} output must contain at least one group.", op_name);
  const size_t value_size = vulkan_scan_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0, "{} received an unsupported value type.",
              op_name);
  TI_ERROR_IF(op != 0, "{} currently supports only sum.", op_name);
  check_vulkan_strided_range(op_name, "keys", keys, keys->get_nelement(),
                             sizeof(int32_t), keys_offset, keys_stride);
  check_vulkan_strided_range(op_name, "values", values, values->get_nelement(),
                             value_size, values_offset, values_stride);
  check_vulkan_strided_range(op_name, "output", output, output->get_nelement(),
                             value_size, output_offset, output_stride);
}

struct VulkanPreparedCommand {
  std::function<void(Device *, CommandList *)> record;
  VulkanCommandReplayKey key;
};

// Descriptor views share one alignment/range contract across plain indexed
// copies and atomic accumulation. address_unit is the shader array element.
struct VulkanIndexedBufferView {
  DevicePtr binding;
  size_t bytes;
  uint32_t offset;
};

inline VulkanIndexedBufferView vulkan_indexed_buffer_view(Device *device,
                                                   DevicePtr pointer,
                                                   size_t count,
                                                   size_t width,
                                                   size_t stride,
                                                   size_t address_unit) {
  const auto limits = device->get_storage_buffer_binding_limits();
  TI_ERROR_IF(!limits.offset_alignment || !address_unit || !width ||
                  pointer.device != device || pointer.offset % address_unit ||
                  width % address_unit || stride % address_unit ||
                  stride < width,
              "Vulkan indexed buffer has incompatible alignment or stride");
  const auto residual = pointer.offset % limits.offset_alignment;
  const auto address_max = std::numeric_limits<size_t>::max();
  TI_ERROR_IF(
      residual % address_unit || width > address_max - residual ||
          (count && count - 1 > (address_max - residual - width) / stride),
      "Vulkan indexed buffer overflows its typed address space");
  const auto bytes = residual + (count ? (count - 1) * stride : 0) + width;
  const auto maximum = std::numeric_limits<uint32_t>::max();
  TI_ERROR_IF(
      bytes > limits.max_range || bytes / address_unit > maximum ||
          stride / address_unit > maximum,
      "Vulkan indexed buffer exceeds descriptor range or shader address ABI");
  pointer.offset -= residual;
  return {pointer, bytes, static_cast<uint32_t>(residual / address_unit)};
}

struct VulkanMetricReduceCache;

template <typename Cache>
class FixedVulkanPreparedOperation final : public NativeOperation {
 public:
  template <typename Prepare>
  FixedVulkanPreparedOperation(Device &device,
                        std::vector<DeviceAllocation> buffers,
                        Prepare prepare)
      : device_(device), buffers_(std::move(buffers)) {
    prepared_ = prepare(cache_);
    if constexpr (std::is_same_v<Cache, VulkanMetricReduceCache>) {
      if (cache_.partial != kDeviceNullAllocation)
        buffers_.push_back(cache_.partial);
    }
  }
  Arch arch() const override {
    return Arch::vulkan;
  }
  Device &device() const override {
    return device_;
  }
  size_t workspace_bytes() const override {
    if constexpr (std::is_same_v<Cache, VulkanMetricReduceCache>)
      return cache_.allocated_bytes();
    return 0;
  }
  void record_vulkan(Device *device, CommandList *commands) override {
    prepared_.record(device, commands);
  }
  NativeVulkanRecordingRequirements vulkan_recording_requirements()
      const override {
    NativeVulkanRecordingRequirements result;
    result.buffers = buffers_;
    return result;
  }

 private:
  Device &device_;
  std::vector<DeviceAllocation> buffers_;
  Cache cache_;
  VulkanPreparedCommand prepared_;
};

inline bool vulkan_scatter_add_type_available(const DeviceCapabilityConfig &caps,
                                       int type) {
  // i32/u32 use core atomics. f32 also has a storage-buffer CAS implementation.
  if (type >= 0 && type <= 2)
    return true;
  if (type == 3 || type == 4)
    return caps.get(DeviceCapability::spirv_has_int64) &&
           caps.get(DeviceCapability::spirv_has_atomic_int64);
  if (type == 5)
    return caps.get(DeviceCapability::spirv_has_float64) &&
           caps.get(DeviceCapability::spirv_has_atomic_float64_add);
  return false;
}

std::size_t vulkan_reduce_storage_impl(Program *program,
                                       DeviceAllocation values_alloc,
                                       DeviceAllocation output_alloc,
                                       std::size_t n,
                                       std::size_t values_element_size,
                                       std::size_t output_element_size,
                                       int value_type,
                                       int op,
                                       std::size_t offset,
                                       std::size_t stride,
                                       std::size_t output_offset,
                                       std::size_t output_stride,
                                       bool member_source,
                                       bool member_destination);

bool sparse_sort_needs_growth(Program *program,
                              Device *device,
                              std::size_t capacity,
                              bool &use_radix8);

std::size_t reserve_sparse_sort(Program *program,
                                Device *device,
                                std::size_t capacity,
                                bool use_radix8);

bool sparse_scan_needs_growth(Program *program,
                              Device *device,
                              std::size_t scan_workspace_request);

std::size_t reserve_sparse_scan(Program *program,
                                Device *device,
                                std::size_t scan_workspace_request);

}  // namespace taichi::lang::vulkan_primitive_detail

#endif  // TI_WITH_VULKAN
