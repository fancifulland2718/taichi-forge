#include "taichi/program/primitives/vulkan/vulkan_primitive_support.h"

#if defined(TI_WITH_VULKAN)

namespace taichi::lang {
using namespace vulkan_primitive_detail;

namespace {
static const uint32_t kHistogramI32ClearSpv[] =
#include "taichi/program/vulkan_sort_shaders/histogram_i32_clear.comp.spv.h"
    ;
static const uint32_t kHistogramI32CountDirectSpv[] =
#include "taichi/program/vulkan_sort_shaders/histogram_i32_count_direct.comp.spv.h"
    ;
static const uint32_t kHistogramI32CountPrivateSpv[] =
#include "taichi/program/vulkan_sort_shaders/histogram_i32_count_private.comp.spv.h"
    ;
static const uint32_t kHistogramI32CountPrivateSharedSpv[] =
#include "taichi/program/vulkan_sort_shaders/histogram_i32_count_private_shared.comp.spv.h"
    ;
static const uint32_t kHistogramI32ReducePrivateSpv[] =
#include "taichi/program/vulkan_sort_shaders/histogram_i32_reduce_private.comp.spv.h"
    ;
static const uint32_t kHistogramI32SingleSharedSpv[] =
#include "taichi/program/vulkan_sort_shaders/histogram_i32_single_shared.comp.spv.h"
    ;
static const uint32_t kHistogramU32CountDirectSpv[] =
#include "taichi/program/vulkan_sort_shaders/histogram_u32_count_direct.comp.spv.h"
    ;
static const uint32_t kHistogramU32CountPrivateSpv[] =
#include "taichi/program/vulkan_sort_shaders/histogram_u32_count_private.comp.spv.h"
    ;
static const uint32_t kHistogramU32CountPrivateSharedSpv[] =
#include "taichi/program/vulkan_sort_shaders/histogram_u32_count_private_shared.comp.spv.h"
    ;
static const uint32_t kHistogramU32SingleSharedSpv[] =
#include "taichi/program/vulkan_sort_shaders/histogram_u32_single_shared.comp.spv.h"
    ;
static const uint32_t kHistogramI64ClearSpv[] =
#include "taichi/program/vulkan_sort_shaders/histogram_i64_clear.comp.spv.h"
    ;
static const uint32_t kHistogramI32I64CountDirectSpv[] =
#include "taichi/program/vulkan_sort_shaders/histogram_i32_i64_count_direct.comp.spv.h"
    ;
static const uint32_t kHistogramI32I64CountPrivateSpv[] =
#include "taichi/program/vulkan_sort_shaders/histogram_i32_i64_count_private.comp.spv.h"
    ;
static const uint32_t kHistogramI32I64CountPrivateSharedSpv[] =
#include "taichi/program/vulkan_sort_shaders/histogram_i32_i64_count_private_shared.comp.spv.h"
    ;
static const uint32_t kHistogramI64ReducePrivateSpv[] =
#include "taichi/program/vulkan_sort_shaders/histogram_i64_reduce_private.comp.spv.h"
    ;
static const uint32_t kHistogramU32I64CountDirectSpv[] =
#include "taichi/program/vulkan_sort_shaders/histogram_u32_i64_count_direct.comp.spv.h"
    ;
static const uint32_t kHistogramU32I64CountPrivateSpv[] =
#include "taichi/program/vulkan_sort_shaders/histogram_u32_i64_count_private.comp.spv.h"
    ;
static const uint32_t kHistogramU32I64CountPrivateSharedSpv[] =
#include "taichi/program/vulkan_sort_shaders/histogram_u32_i64_count_private_shared.comp.spv.h"
    ;

constexpr uint32_t kHistogramPrivateChunkSize = 2048;

struct VulkanHistogramCache {
  Device *device{nullptr};
  size_t partial_capacity{0};
  size_t cached_bytes{0};
  DeviceAllocation partial{kDeviceNullAllocation};
  std::unique_ptr<Pipeline> histogram_i32_clear;
  std::unique_ptr<Pipeline> histogram_i32_count_direct;
  std::unique_ptr<Pipeline> histogram_i32_count_private;
  std::unique_ptr<Pipeline> histogram_i32_count_private_shared;
  std::unique_ptr<Pipeline> histogram_i32_reduce_private;
  std::unique_ptr<Pipeline> histogram_i32_single_shared;
  std::unique_ptr<Pipeline> histogram_u32_count_direct;
  std::unique_ptr<Pipeline> histogram_u32_count_private;
  std::unique_ptr<Pipeline> histogram_u32_count_private_shared;
  std::unique_ptr<Pipeline> histogram_u32_single_shared;
  std::unique_ptr<Pipeline> histogram_i64_clear;
  std::unique_ptr<Pipeline> histogram_i32_i64_count_direct;
  std::unique_ptr<Pipeline> histogram_i32_i64_count_private;
  std::unique_ptr<Pipeline> histogram_i32_i64_count_private_shared;
  std::unique_ptr<Pipeline> histogram_i64_reduce_private;
  std::unique_ptr<Pipeline> histogram_u32_i64_count_direct;
  std::unique_ptr<Pipeline> histogram_u32_i64_count_private;
  std::unique_ptr<Pipeline> histogram_u32_i64_count_private_shared;
  VulkanResourceSetReplayRing<1> clear_bindings;
  VulkanResourceSetReplayRing<2> count_direct_bindings;
  VulkanResourceSetReplayRing<2> count_private_bindings;
  VulkanResourceSetReplayRing<2> count_private_shared_bindings;
  VulkanResourceSetReplayRing<2> reduce_private_bindings;
  VulkanResourceSetReplayRing<2> single_shared_bindings;
  VulkanCommandReplayCache ndarray_command_replay;
  VulkanCommandReplayCache dense_field_command_replay;

  void reset_resource_sets() {
    clear_bindings.reset();
    count_direct_bindings.reset();
    count_private_bindings.reset();
    count_private_shared_bindings.reset();
    reduce_private_bindings.reset();
    single_shared_bindings.reset();
    ndarray_command_replay.reset();
    dense_field_command_replay.reset();
  }

  void reset_pipelines() {
    histogram_i32_clear.reset();
    histogram_i32_count_direct.reset();
    histogram_i32_count_private.reset();
    histogram_i32_count_private_shared.reset();
    histogram_i32_reduce_private.reset();
    histogram_i32_single_shared.reset();
    histogram_u32_count_direct.reset();
    histogram_u32_count_private.reset();
    histogram_u32_count_private_shared.reset();
    histogram_u32_single_shared.reset();
    histogram_i64_clear.reset();
    histogram_i32_i64_count_direct.reset();
    histogram_i32_i64_count_private.reset();
    histogram_i32_i64_count_private_shared.reset();
    histogram_i64_reduce_private.reset();
    histogram_u32_i64_count_direct.reset();
    histogram_u32_i64_count_private.reset();
    histogram_u32_i64_count_private_shared.reset();
    reset_resource_sets();
  }

  void clear_allocs() {
    reset_resource_sets();
    if (device && partial != kDeviceNullAllocation) {
      device->dealloc_memory(partial);
    }
    partial = kDeviceNullAllocation;
    partial_capacity = 0;
    cached_bytes = 0;
  }

  ~VulkanHistogramCache() {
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
      reset_pipelines();
    }
    device = dev;
  }

  bool supports_i64_bins() const {
    return device &&
           device->get_caps().get(DeviceCapability::spirv_has_int64) != 0 &&
           device->get_caps().get(DeviceCapability::spirv_has_atomic_int64) !=
               0;
  }

  Pipeline *clear_pipeline(int bin_type) {
    if (bin_type == 4) {
      TI_ERROR_IF(!supports_i64_bins(),
                  "Vulkan histogram i64 bins are not supported by this device.");
      if (!histogram_i64_clear) {
        histogram_i64_clear = create_pipeline(
            device, kHistogramI64ClearSpv, "vulkan_histogram_i64_clear");
      }
      return histogram_i64_clear.get();
    }
    if (!histogram_i32_clear) {
      histogram_i32_clear = create_pipeline(
          device, kHistogramI32ClearSpv, "vulkan_histogram_i32_clear");
    }
    return histogram_i32_clear.get();
  }

  Pipeline *reduce_private_pipeline(int bin_type) {
    if (bin_type == 4) {
      TI_ERROR_IF(!supports_i64_bins(),
                  "Vulkan histogram i64 bins are not supported by this device.");
      if (!histogram_i64_reduce_private) {
        histogram_i64_reduce_private = create_pipeline(
            device, kHistogramI64ReducePrivateSpv,
            "vulkan_histogram_i64_reduce_private");
      }
      return histogram_i64_reduce_private.get();
    }
    if (!histogram_i32_reduce_private) {
      histogram_i32_reduce_private = create_pipeline(
          device, kHistogramI32ReducePrivateSpv,
          "vulkan_histogram_i32_reduce_private");
    }
    return histogram_i32_reduce_private.get();
  }

  Pipeline *count_direct_pipeline(int value_type, int bin_type) {
    if (bin_type == 4) {
      TI_ERROR_IF(!supports_i64_bins(),
                  "Vulkan histogram i64 bins are not supported by this device.");
      if (value_type == 2) {
        if (!histogram_u32_i64_count_direct) {
          histogram_u32_i64_count_direct = create_pipeline(
              device, kHistogramU32I64CountDirectSpv,
              "vulkan_histogram_u32_i64_count_direct");
        }
        return histogram_u32_i64_count_direct.get();
      }
      if (!histogram_i32_i64_count_direct) {
        histogram_i32_i64_count_direct = create_pipeline(
            device, kHistogramI32I64CountDirectSpv,
            "vulkan_histogram_i32_i64_count_direct");
      }
      return histogram_i32_i64_count_direct.get();
    }
    if (value_type == 2) {
      if (!histogram_u32_count_direct) {
        histogram_u32_count_direct = create_pipeline(
            device, kHistogramU32CountDirectSpv,
            "vulkan_histogram_u32_count_direct");
      }
      return histogram_u32_count_direct.get();
    }
    if (!histogram_i32_count_direct) {
      histogram_i32_count_direct = create_pipeline(
          device, kHistogramI32CountDirectSpv,
          "vulkan_histogram_i32_count_direct");
    }
    return histogram_i32_count_direct.get();
  }

  Pipeline *count_private_pipeline(int value_type, int bin_type) {
    if (bin_type == 4) {
      TI_ERROR_IF(!supports_i64_bins(),
                  "Vulkan histogram i64 bins are not supported by this device.");
      if (value_type == 2) {
        if (!histogram_u32_i64_count_private) {
          histogram_u32_i64_count_private = create_pipeline(
              device, kHistogramU32I64CountPrivateSpv,
              "vulkan_histogram_u32_i64_count_private");
        }
        return histogram_u32_i64_count_private.get();
      }
      if (!histogram_i32_i64_count_private) {
        histogram_i32_i64_count_private = create_pipeline(
            device, kHistogramI32I64CountPrivateSpv,
            "vulkan_histogram_i32_i64_count_private");
      }
      return histogram_i32_i64_count_private.get();
    }
    if (value_type == 2) {
      if (!histogram_u32_count_private) {
        histogram_u32_count_private = create_pipeline(
            device, kHistogramU32CountPrivateSpv,
            "vulkan_histogram_u32_count_private");
      }
      return histogram_u32_count_private.get();
    }
    if (!histogram_i32_count_private) {
      histogram_i32_count_private = create_pipeline(
          device, kHistogramI32CountPrivateSpv,
          "vulkan_histogram_i32_count_private");
    }
    return histogram_i32_count_private.get();
  }

  Pipeline *count_private_shared_pipeline(int value_type) {
    if (value_type == 2) {
      if (!histogram_u32_count_private_shared) {
        histogram_u32_count_private_shared = create_pipeline(
            device, kHistogramU32CountPrivateSharedSpv,
            "vulkan_histogram_u32_count_private_shared");
      }
      return histogram_u32_count_private_shared.get();
    }
    if (!histogram_i32_count_private_shared) {
      histogram_i32_count_private_shared = create_pipeline(
          device, kHistogramI32CountPrivateSharedSpv,
          "vulkan_histogram_i32_count_private_shared");
    }
    return histogram_i32_count_private_shared.get();
  }

  Pipeline *count_private_shared_pipeline(int value_type, int bin_type) {
    if (bin_type == 4) {
      TI_ERROR_IF(!supports_i64_bins(),
                  "Vulkan histogram i64 bins are not supported by this device.");
      if (value_type == 2) {
        if (!histogram_u32_i64_count_private_shared) {
          histogram_u32_i64_count_private_shared = create_pipeline(
              device, kHistogramU32I64CountPrivateSharedSpv,
              "vulkan_histogram_u32_i64_count_private_shared");
        }
        return histogram_u32_i64_count_private_shared.get();
      }
      if (!histogram_i32_i64_count_private_shared) {
        histogram_i32_i64_count_private_shared = create_pipeline(
            device, kHistogramI32I64CountPrivateSharedSpv,
            "vulkan_histogram_i32_i64_count_private_shared");
      }
      return histogram_i32_i64_count_private_shared.get();
    }
    return count_private_shared_pipeline(value_type);
  }

  Pipeline *single_shared_pipeline(int value_type) {
    if (value_type == 2) {
      if (!histogram_u32_single_shared) {
        histogram_u32_single_shared = create_pipeline(
            device, kHistogramU32SingleSharedSpv,
            "vulkan_histogram_u32_single_shared");
      }
      return histogram_u32_single_shared.get();
    }
    if (!histogram_i32_single_shared) {
      histogram_i32_single_shared = create_pipeline(
          device, kHistogramI32SingleSharedSpv,
          "vulkan_histogram_i32_single_shared");
    }
    return histogram_i32_single_shared.get();
  }

  const char *clear_scope(int bin_type) const {
    return bin_type == 4 ? "vulkan_histogram_i64_clear_bins"
                         : "vulkan_histogram_i32_clear_bins";
  }

  const char *reduce_private_scope(int bin_type) const {
    return bin_type == 4 ? "vulkan_histogram_i64_reduce_private"
                         : "vulkan_histogram_i32_reduce_private";
  }

  const char *count_direct_scope(int value_type, int bin_type) const {
    if (bin_type == 4) {
      return value_type == 2 ? "vulkan_histogram_u32_i64_count_direct"
                             : "vulkan_histogram_i32_i64_count_direct";
    }
    return value_type == 2 ? "vulkan_histogram_u32_count_direct"
                           : "vulkan_histogram_i32_count_direct";
  }

  const char *count_private_scope(int value_type,
                                  int bin_type,
                                  bool shared) const {
    if (bin_type == 4) {
      if (value_type == 2) {
        return shared ? "vulkan_histogram_u32_i64_count_private_shared"
                      : "vulkan_histogram_u32_i64_count_private";
      }
      return shared ? "vulkan_histogram_i32_i64_count_private_shared"
                    : "vulkan_histogram_i32_i64_count_private";
    }
    if (value_type == 2) {
      return shared ? "vulkan_histogram_u32_count_private_shared"
                    : "vulkan_histogram_u32_count_private";
    }
    return shared ? "vulkan_histogram_i32_count_private_shared"
                  : "vulkan_histogram_i32_count_private";
  }

  const char *single_shared_scope(int value_type) const {
    return value_type == 2 ? "vulkan_histogram_u32_single_shared"
                           : "vulkan_histogram_i32_single_shared";
  }

  DeviceAllocation alloc_storage(size_t bytes) {
    DeviceAllocation alloc{kDeviceNullAllocation};
    Device::AllocParams params;
    params.size = bytes;
    params.usage = AllocUsage::Storage;
    RhiResult res = device->allocate_memory(params, &alloc);
    TI_ERROR_IF(res != RhiResult::success,
                "Failed to allocate Vulkan histogram workspace: RhiResult({})",
                res);
    return alloc;
  }

  bool needs_partial_realloc(size_t bytes) const {
    return partial_capacity < bytes;
  }

  bool has_workspace_allocs() const {
    return partial != kDeviceNullAllocation;
  }

  void clear_partial_alloc() {
    if (device && partial != kDeviceNullAllocation) {
      device->dealloc_memory(partial);
    }
    partial = kDeviceNullAllocation;
    partial_capacity = 0;
    cached_bytes = 0;
  }

  void ensure_partial(size_t bytes) {
    if (bytes == 0 || !needs_partial_realloc(bytes)) {
      cached_bytes = partial_capacity;
      return;
    }
    clear_partial_alloc();
    partial = alloc_storage(bytes);
    partial_capacity = bytes;
    cached_bytes = partial_capacity;
  }

  VulkanReplayResourceSet<1> bind_clear_resource_set(Program *program,
                                                     DeviceAllocation alloc,
                                                     uint64_t offset,
                                                     size_t bytes) {
    return clear_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 1>{
            rw_buffer_request(alloc, offset, bytes)});
  }

  VulkanReplayResourceSet<2> bind_count_direct_resource_set(
      Program *program,
      DeviceAllocation values_alloc,
      uint64_t values_offset,
      size_t value_bytes,
      DeviceAllocation bins_alloc,
      uint64_t bins_offset,
      size_t bin_bytes) {
    return count_direct_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 2>{
            rw_buffer_request(values_alloc, values_offset, value_bytes),
            rw_buffer_request(bins_alloc, bins_offset, bin_bytes)});
  }

  VulkanReplayResourceSet<2> bind_count_private_resource_set(
      Program *program,
      bool shared,
      DeviceAllocation values_alloc,
      uint64_t values_offset,
      size_t value_bytes,
      DeviceAllocation partial_alloc,
      uint64_t partial_offset,
      size_t partial_bytes) {
    auto &bindings =
        shared ? count_private_shared_bindings : count_private_bindings;
    return bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 2>{
            rw_buffer_request(values_alloc, values_offset, value_bytes),
            rw_buffer_request(partial_alloc, partial_offset, partial_bytes)});
  }

  VulkanReplayResourceSet<2> bind_reduce_private_resource_set(
      Program *program,
      DeviceAllocation partial_alloc,
      uint64_t partial_offset,
      size_t partial_bytes,
      DeviceAllocation bins_alloc,
      uint64_t bins_offset,
      size_t bin_bytes) {
    return reduce_private_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 2>{
            rw_buffer_request(partial_alloc, partial_offset, partial_bytes),
            rw_buffer_request(bins_alloc, bins_offset, bin_bytes)});
  }

  VulkanReplayResourceSet<2> bind_single_shared_resource_set(
      Program *program,
      DeviceAllocation values_alloc,
      uint64_t values_offset,
      size_t value_bytes,
      DeviceAllocation bins_alloc,
      uint64_t bins_offset,
      size_t bin_bytes) {
    return single_shared_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 2>{
            rw_buffer_request(values_alloc, values_offset, value_bytes),
            rw_buffer_request(bins_alloc, bins_offset, bin_bytes)});
  }
};

auto get_histogram_cache(Program *program, Device *device) {
  return acquire_vulkan_cache<VulkanHistogramCache>(
      program, PrimitiveWorkspaceFamily::histogram,
      [device](auto &cache) { cache.ensure_pipelines(device); });
}

VulkanHistogramPolicy vulkan_histogram_policy_from_environment() {
  const auto preference = [](const char *name, int fallback) {
    return static_cast<uint64_t>(std::max(0, get_environ_config(name, fallback)));
  };
  return {preference("TI_VULKAN_HISTOGRAM_PRIVATE_MIN_N", 65536),
          preference("TI_VULKAN_HISTOGRAM_PRIVATE_MAX_BINS", 512),
          preference("TI_VULKAN_HISTOGRAM_SINGLE_SHARED_MAX_N", 4096)};
}

struct VulkanPreparedHistogram {
  std::function<void(Device *, CommandList *)> record;
  VulkanCommandReplayKey key;
};

VulkanPreparedHistogram prepare_vulkan_histogram(Program *program,
                                                 Device *device,
                                                 VulkanHistogramCache &cache,
                                                 DevicePtr values,
                                                 DevicePtr bins,
                                                 size_t n,
                                                 size_t num_bins,
                                                 int value_type,
                                                 int bin_type,
                                                 VulkanHistogramPolicy policy) {
  cache.ensure_pipelines(device);
  TI_ERROR_IF(
      !(value_type == 0 || value_type == 2) ||
          !(bin_type == 0 || (bin_type == 4 && cache.supports_i64_bins())),
      "Vulkan histogram value/counter capabilities are unavailable");
  const auto maximum = std::numeric_limits<uint32_t>::max();
  TI_ERROR_IF(!num_bins || n > maximum || num_bins > maximum,
              "Vulkan histogram exceeds its uint32 count ABI");
  const size_t bin_size = bin_type == 4 ? 8 : 4;
  VulkanIndexedBufferView source{kDeviceNullPtr, 0, 0};
  if (n)
    source = vulkan_indexed_buffer_view(device, values, n, 4, 4, 4);
  const auto destination = vulkan_indexed_buffer_view(
      device, bins, num_bins, bin_size, bin_size, bin_size);
  const bool single = n && bin_type == 0 && num_bins <= 4096 &&
                      policy.single_shared_max_n > 0 &&
                      n <= policy.single_shared_max_n;
  bool private_bins =
      n && !single &&
      (!policy.private_min_n || n >= policy.private_min_n) &&
      (!policy.private_max_bins || num_bins <= policy.private_max_bins);
  size_t chunks =
      n / kHistogramPrivateChunkSize + (n % kHistogramPrivateChunkSize != 0);
  size_t partial_items = 0, partial_bytes = 0;
  if (private_bins) {
    const auto limit = device->get_storage_buffer_binding_limits().max_range;
    // A private layout may exceed the descriptor/address ABI even though the
    // direct histogram fits. Select the direct algorithm in that case.
    private_bins =
        num_bins <= maximum / chunks &&
        num_bins <= std::numeric_limits<size_t>::max() / bin_size / chunks &&
        num_bins <= limit / bin_size / chunks;
    if (private_bins) {
      partial_items = chunks * num_bins;
      partial_bytes = partial_items * bin_size;
      if (cache.has_workspace_allocs() &&
          cache.needs_partial_realloc(partial_bytes) && program)
        program->synchronize();
      cache.ensure_partial(partial_bytes);
    }
  }
  if (!private_bins)
    chunks = 0;
  const std::array<uint32_t, 5> params{
      static_cast<uint32_t>(n), static_cast<uint32_t>(num_bins), source.offset,
      destination.offset, static_cast<uint32_t>(chunks)};
  const auto groups = [](size_t count) {
    return static_cast<uint32_t>(count / kBlockSize +
                                 (count % kBlockSize != 0));
  };
  struct Stage {
    Pipeline *pipeline{nullptr};
    ShaderResourceSet *bindings{nullptr};
    std::array<uint32_t, 5> params{};
    uint32_t groups{0};
    DevicePtr output{kDeviceNullPtr};
    size_t bytes{0};
    const char *scope{nullptr};
  };
  std::array<Stage, 3> stages{};
  size_t count = 0;
  const auto add = [&](Pipeline *pipeline, ShaderResourceSet *bindings,
                       uint32_t groups, DevicePtr output, size_t bytes,
                       const char *scope) -> Stage & {
    auto &stage = stages[count++];
    stage = {pipeline, bindings, params, groups, output, bytes, scope};
    return stage;
  };
  if (single) {
    auto *bindings = cache
                         .bind_single_shared_resource_set(
                             program, source.binding, source.binding.offset,
                             source.bytes, destination.binding,
                             destination.binding.offset, destination.bytes)
                         .bindings;
    add(cache.single_shared_pipeline(value_type), bindings, 1,
        destination.binding, destination.bytes,
        cache.single_shared_scope(value_type));
  } else if (private_bins) {
    const bool shared = num_bins <= 4096;
    Pipeline *pipeline =
        shared ? cache.count_private_shared_pipeline(value_type, bin_type)
               : nullptr;
    const auto partial = cache.partial.get_ptr();
    if (!pipeline) {
      auto *bindings =
          cache.bind_clear_resource_set(program, partial, 0, partial_bytes)
              .bindings;
      auto &stage =
          add(cache.clear_pipeline(bin_type), bindings, groups(partial_items),
              partial, partial_bytes, cache.clear_scope(bin_type));
      stage.params[0] = static_cast<uint32_t>(partial_items);
      stage.params[3] = 0;
    }
    const bool private_shared = pipeline != nullptr;
    auto *bindings =
        cache
            .bind_count_private_resource_set(
                program, private_shared, source.binding, source.binding.offset,
                source.bytes, partial, 0, partial_bytes)
            .bindings;
    add(private_shared ? pipeline
                       : cache.count_private_pipeline(value_type, bin_type),
        bindings, private_shared ? static_cast<uint32_t>(chunks) : groups(n),
        partial, partial_bytes,
        cache.count_private_scope(value_type, bin_type, private_shared));
    bindings = cache
                   .bind_reduce_private_resource_set(
                       program, partial, 0, partial_bytes, destination.binding,
                       destination.binding.offset, destination.bytes)
                   .bindings;
    add(cache.reduce_private_pipeline(bin_type), bindings, groups(num_bins),
        destination.binding, destination.bytes,
        cache.reduce_private_scope(bin_type));
  } else {
    auto *bindings = cache
                         .bind_clear_resource_set(program, destination.binding,
                                                  destination.binding.offset,
                                                  destination.bytes)
                         .bindings;
    auto &clear = add(cache.clear_pipeline(bin_type), bindings,
                      groups(num_bins), destination.binding, destination.bytes,
                      cache.clear_scope(bin_type));
    clear.params[0] = static_cast<uint32_t>(num_bins);
    if (n) {
      bindings = cache
                     .bind_count_direct_resource_set(
                         program, source.binding, source.binding.offset,
                         source.bytes, destination.binding,
                         destination.binding.offset, destination.bytes)
                     .bindings;
      add(cache.count_direct_pipeline(value_type, bin_type), bindings,
          groups(n), destination.binding, destination.bytes,
          cache.count_direct_scope(value_type, bin_type));
    }
  }
  const bool profile = program && program->profiler;
  auto record = [stages, count, profile](Device *, CommandList *commands) {
    for (size_t i = 0; i < count; ++i) {
      const auto &s = stages[i];
      dispatch_pipeline_with_push_constants(
          commands, s.pipeline, s.bindings, s.params.data(), sizeof(s.params),
          s.groups, 1, 1, profile ? s.scope : nullptr);
      commands->buffer_barrier(s.output, s.bytes);
    }
  };
  VulkanCommandReplayKey key;
  key.push(0x10051);
  key.push(value_type);
  key.push(bin_type);
  key.push(count);
  for (const auto &view : {source, destination})
    push_vulkan_command_key_range(key, view.binding, view.binding.offset,
                                  view.bytes);
  for (size_t i = 0; i < count; ++i) {
    const auto &s = stages[i];
    key.push_ptr(s.pipeline);
    key.push_ptr(s.bindings);
    key.push(s.groups);
    for (auto word : s.params)
      key.push(word);
    push_vulkan_command_key_range(key, s.output, s.output.offset, s.bytes);
  }
  return {record, key};
}

void submit_vulkan_histogram(Program *program,
                             Device *device,
                             VulkanCommandReplayCache &replay,
                             const VulkanPreparedHistogram &prepared) {
  if (!replay.submit_or_record(program, device, prepared.key,
                               program->profiler != nullptr, prepared.record))
    program->enqueue_compute_op_lambda(prepared.record, {});
}

class FixedVulkanHistogram final : public NativeOperation {
 public:
  FixedVulkanHistogram(Device &device, const HistogramOperation &op)
      : device_(device), values_(op.values.pointer), bins_(op.bins.pointer) {
    validate_histogram_storage(Arch::vulkan, op);
    prepared_ = prepare_vulkan_histogram(
        nullptr, &device, cache_, values_, bins_, op.size, op.num_bins,
        op.value_type, op.bin_type, op.vulkan_policy);
  }
  Arch arch() const override { return Arch::vulkan; }
  Device &device() const override { return device_; }
  size_t workspace_bytes() const override { return cache_.allocated_bytes(); }
  void record_vulkan(Device *device, CommandList *commands) override {
    prepared_.record(device, commands);
  }
  NativeVulkanRecordingRequirements vulkan_recording_requirements() const override {
    NativeVulkanRecordingRequirements result;
    result.buffers = std::vector<DeviceAllocation>{values_, bins_};
    if (cache_.partial != kDeviceNullAllocation)
      result.buffers->push_back(cache_.partial);
    return result;
  }
 private:
  Device &device_;
  DevicePtr values_, bins_;
  VulkanHistogramCache cache_;
  VulkanPreparedHistogram prepared_;
};
}  // namespace

namespace gfx {
std::shared_ptr<NativeOperation> prepare_vulkan_histogram_operation(
    Device &device, const HistogramOperation &operation) {
  return std::make_shared<FixedVulkanHistogram>(device, operation);
}
}  // namespace gfx

bool Program::vulkan_histogram_available() const {
  return compile_config().arch == Arch::vulkan;
}

bool Program::vulkan_histogram_value_type_available(int value_type,
                                                    int bin_type) const {
  if (compile_config().arch != Arch::vulkan ||
      !(value_type == 0 || value_type == 2)) {
    return false;
  }
  if (bin_type == 0) {
    return true;
  }
  if (bin_type == 4) {
    const auto caps = const_cast<Program *>(this)->get_device_caps();
    return caps.get(DeviceCapability::spirv_has_int64) != 0 &&
           caps.get(DeviceCapability::spirv_has_atomic_int64) != 0;
  }
  return false;
}

std::size_t Program::vulkan_histogram_i32_ndarray(Ndarray *values,
                                                  Ndarray *bins) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  return vulkan_histogram_ndarray(values, bins, 0, 0);
}

std::size_t Program::vulkan_histogram_ndarray(Ndarray *values,
                                              Ndarray *bins,
                                              int value_type,
                                              int bin_type) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native histogram is only available on Vulkan.");
  TI_ERROR_IF(!values || !bins,
              "Vulkan native histogram received null ndarray.");
  TI_ERROR_IF(values->shape.size() != 1 || bins->shape.size() != 1,
              "Vulkan native histogram expects 1D ndarrays.");
  TI_ERROR_IF(
      !vulkan_histogram_value_type_available(value_type, bin_type),
      "Vulkan native histogram received an unsupported value/bin type.");
  const size_t value_size =
      value_type == 2 ? sizeof(uint32_t) : sizeof(int32_t);
  const size_t bin_size = bin_type == 4 ? sizeof(int64_t) : sizeof(int32_t);
  TI_ERROR_IF(values->get_element_size() != value_size ||
                  bins->get_element_size() != bin_size,
              "Vulkan native histogram received mismatched value/bin dtypes.");
  TI_ERROR_IF(bins->get_nelement() == 0,
              "Vulkan native histogram expects at least one bin.");

  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(!device, "Vulkan histogram requires a compute device");
  auto lease = get_histogram_cache(this, device);
  auto &cache = *lease;
  auto prepared = prepare_vulkan_histogram(
      this, device, cache, values->ndarray_alloc_.get_ptr(),
      bins->ndarray_alloc_.get_ptr(), values->get_nelement(),
      bins->get_nelement(), value_type, bin_type,
      vulkan_histogram_policy_from_environment());
  submit_vulkan_histogram(this, device, cache.ndarray_command_replay, prepared);
  return cache.cached_bytes;
}

std::size_t Program::vulkan_histogram_dense_field(SNode *values,
                                                  SNode *bins,
                                                  int value_type,
                                                  int bin_type,
                                                  std::size_t n,
                                                  std::size_t num_bins) {
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native dense field histogram is only available on "
              "Vulkan.");
  TI_ERROR_IF(!values || !bins,
              "Vulkan native dense field histogram received null field.");
  TI_ERROR_IF(!vulkan_histogram_value_type_available(value_type, bin_type),
              "Vulkan native dense field histogram received an unsupported "
              "value/bin type.");
  const size_t value_size =
      value_type == 2 ? sizeof(uint32_t) : sizeof(int32_t);
  const size_t bin_size = bin_type == 4 ? sizeof(int64_t) : sizeof(int32_t);
  TI_ERROR_IF(num_bins == 0,
              "Vulkan native dense field histogram expects at least one bin.");
  DevicePtr values_ptr = get_dense_field_device_ptr(values);
  DevicePtr bins_ptr = get_dense_field_device_ptr(bins);
  const size_t value_stride = get_dense_field_stride(values, value_size);
  const size_t bin_stride = get_dense_field_stride(bins, bin_size);
  TI_ERROR_IF(value_stride != value_size || bin_stride != bin_size,
              "Vulkan native dense field histogram requires contiguous dense "
              "field values and bins.");

  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(!device, "Vulkan histogram requires a compute device");
  auto lease = get_histogram_cache(this, device);
  auto &cache = *lease;
  auto prepared = prepare_vulkan_histogram(
      this, device, cache, values_ptr, bins_ptr, n, num_bins, value_type,
      bin_type, vulkan_histogram_policy_from_environment());
  submit_vulkan_histogram(this, device, cache.dense_field_command_replay,
                          prepared);
  return cache.cached_bytes;
}

}  // namespace taichi::lang

#endif  // TI_WITH_VULKAN
