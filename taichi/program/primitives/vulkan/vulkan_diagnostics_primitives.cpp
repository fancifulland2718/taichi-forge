#include "taichi/program/primitives/vulkan/vulkan_primitive_support.h"

#if defined(TI_WITH_VULKAN)

namespace taichi::lang {
using namespace vulkan_primitive_detail;

namespace {
static const uint32_t kCheckCountI32Spv[] =
#include "taichi/program/vulkan_sort_shaders/check_count_i32.comp.spv.h"
    ;
static const uint32_t kCheckCountF32Spv[] =
#include "taichi/program/vulkan_sort_shaders/check_count_f32.comp.spv.h"
    ;
static const uint32_t kCheckCountU32Spv[] =
#include "taichi/program/vulkan_sort_shaders/check_count_u32.comp.spv.h"
    ;
static const uint32_t kCheckCountU64Spv[] =
#include "taichi/program/vulkan_sort_shaders/check_count_u64.comp.spv.h"
    ;
static const uint32_t kCheckCountI64Spv[] =
#include "taichi/program/vulkan_sort_shaders/check_count_i64.comp.spv.h"
    ;
static const uint32_t kCheckCountF64Spv[] =
#include "taichi/program/vulkan_sort_shaders/check_count_f64.comp.spv.h"
    ;
static const uint32_t kMetricReduceF32Spv[] =
#include "taichi/program/vulkan_sort_shaders/metric_reduce_f32.comp.spv.h"
    ;
static const uint32_t kMetricReduceF64Spv[] =
#include "taichi/program/vulkan_sort_shaders/metric_reduce_f64.comp.spv.h"
    ;

struct VulkanCheckCountSpv {
  const uint32_t *spv{nullptr};
  size_t bytes{0};
  const char *dtype_name{nullptr};
};

VulkanCheckCountSpv vulkan_check_count_spv(int value_type) {
  switch (value_type) {
    case 0:
      return {kCheckCountI32Spv, sizeof(kCheckCountI32Spv), "i32"};
    case 1:
      return {kCheckCountF32Spv, sizeof(kCheckCountF32Spv), "f32"};
    case 2:
      return {kCheckCountU32Spv, sizeof(kCheckCountU32Spv), "u32"};
    case 3:
      return {kCheckCountU64Spv, sizeof(kCheckCountU64Spv), "u64"};
    case 4:
      return {kCheckCountI64Spv, sizeof(kCheckCountI64Spv), "i64"};
    case 5:
      return {kCheckCountF64Spv, sizeof(kCheckCountF64Spv), "f64"};
  }
  return {};
}

struct VulkanCheckCountCache {
  Device *device{nullptr};
  size_t cached_bytes{0};
  std::array<std::unique_ptr<Pipeline>, 6> pipelines;
  VulkanResourceSetReplayRing<2> bindings;
  VulkanCommandReplayCache command_replay;

  void clear_allocs() {
    bindings.reset();
    command_replay.reset();
    cached_bytes = 0;
  }

  ~VulkanCheckCountCache() {
    clear_allocs();
  }

  size_t allocated_bytes() const noexcept {
    return cached_bytes;
  }

  void reset_pipelines() {
    for (auto &pipeline : pipelines) {
      pipeline.reset();
    }
    clear_allocs();
  }

  void ensure_device(Device *dev) {
    if (device == dev) {
      return;
    }
    if (device && device != dev) {
      reset_pipelines();
    }
    device = dev;
  }

  Pipeline *pipeline_for(Device *dev, int value_type) {
    ensure_device(dev);
    TI_ERROR_IF(value_type < 0 || value_type >= 6,
                "Vulkan native check_count received an unsupported value "
                "type.");
    if (!pipelines[value_type]) {
      const auto info = vulkan_check_count_spv(value_type);
      TI_ERROR_IF(!info.spv || info.bytes == 0,
                  "Vulkan native check_count could not find shader for value "
                  "type {}.",
                  value_type);
      pipelines[value_type] = create_pipeline_from_spv(
          dev, info.spv, info.bytes,
          fmt::format("vulkan_check_count_{}", info.dtype_name));
    }
    return pipelines[value_type].get();
  }

  VulkanReplayResourceSet<2> bind_resource_set(
      Program *program,
      DeviceAllocation values_alloc,
      uint64_t values_offset,
      size_t values_bytes,
      DeviceAllocation output_alloc,
      uint64_t output_offset,
      size_t output_bytes) {
    return bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 2>{
            rw_buffer_request(values_alloc, values_offset, values_bytes),
            rw_buffer_request(output_alloc, output_offset, output_bytes)});
  }
};

}  // namespace

namespace vulkan_primitive_detail {
struct VulkanMetricReduceCache {
  Device *device{nullptr};
  size_t cached_bytes{0};
  std::unique_ptr<Pipeline> metric_reduce_f32;
  std::unique_ptr<Pipeline> metric_reduce_f64;
  static constexpr uint32_t max_partial_count = 1024;
  DeviceAllocation partial{kDeviceNullAllocation};
  VulkanResourceSetReplayRing<3> final_bindings;
  VulkanResourceSetReplayRing<3> bindings;
  VulkanCommandReplayCache command_replay;

  void clear_allocs() {
    bindings.reset();
    final_bindings.reset();
    command_replay.reset();
    if (partial != kDeviceNullAllocation) {
      device->dealloc_memory(partial);
      partial = kDeviceNullAllocation;
    }
    cached_bytes = 0;
  }

  ~VulkanMetricReduceCache() {
    clear_allocs();
  }

  size_t allocated_bytes() const noexcept {
    return cached_bytes;
  }

  void reset_pipelines() {
    metric_reduce_f32.reset();
    metric_reduce_f64.reset();
    clear_allocs();
  }

  void ensure_device(Device *dev) {
    if (device == dev) {
      return;
    }
    if (device && device != dev) {
      reset_pipelines();
    }
    device = dev;
  }

  Pipeline *pipeline_for(Device *dev, int value_type) {
    ensure_device(dev);
    if (value_type == 5) {
      if (!metric_reduce_f64)
        metric_reduce_f64 = create_pipeline_from_spv(
            dev, kMetricReduceF64Spv, sizeof(kMetricReduceF64Spv),
            "vulkan_metric_reduce_f64");
      return metric_reduce_f64.get();
    }
    if (!metric_reduce_f32) {
      metric_reduce_f32 = create_pipeline_from_spv(
          dev, kMetricReduceF32Spv, sizeof(kMetricReduceF32Spv),
          "vulkan_metric_reduce_f32");
    }
    return metric_reduce_f32.get();
  }

  VulkanReplayResourceSet<3> bind_resource_set(
      Program *program,
      DeviceAllocation values_alloc,
      uint64_t values_offset,
      size_t values_bytes,
      DeviceAllocation other_alloc,
      uint64_t other_offset,
      size_t other_bytes,
      DeviceAllocation output_alloc,
      uint64_t output_offset,
      size_t output_bytes) {
    return bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 3>{
            rw_buffer_request(values_alloc, values_offset, values_bytes),
            rw_buffer_request(other_alloc, other_offset, other_bytes),
            rw_buffer_request(output_alloc, output_offset, output_bytes)});
  }
};
}  // namespace vulkan_primitive_detail

namespace {

auto get_check_count_cache(Program *program, Device *device) {
  return acquire_vulkan_cache<VulkanCheckCountCache>(
      program, PrimitiveWorkspaceFamily::check,
      [device](auto &cache) { cache.ensure_device(device); });
}

auto get_metric_reduce_cache(Program *program, Device *device) {
  return acquire_vulkan_cache<VulkanMetricReduceCache>(
      program, PrimitiveWorkspaceFamily::metric,
      [device](auto &cache) { cache.ensure_device(device); });
}

VulkanPreparedCommand prepare_vulkan_check(Program *program,
                                              Device *device,
                                              VulkanCheckCountCache &cache,
                                              gfx::VulkanDiagnosticInput values,
                                              DevicePtr output,
                                              size_t n,
                                              int value_type,
                                              int check_op,
                                              int32_t lower,
                                              int32_t upper,
                                              uint64_t items_per_group);
VulkanPreparedCommand prepare_vulkan_metric(
    Program *program,
    Device *device,
    VulkanMetricReduceCache &cache,
    gfx::VulkanDiagnosticInput values,
    gfx::VulkanDiagnosticInput other,
    DevicePtr output,
    size_t n,
    int value_type,
    int metric_op,
    uint64_t items_per_group);

std::size_t vulkan_check_count_storage_impl(Program *program,
                                            DeviceAllocation values_alloc,
                                            DeviceAllocation output_alloc,
                                            std::size_t n,
                                            std::size_t values_element_size,
                                            int value_type,
                                            int check_op,
                                            int lower,
                                            int upper,
                                            std::size_t offset,
                                            std::size_t stride) {
  TI_ERROR_IF(program->compile_config().arch != Arch::vulkan,
              "Vulkan native check_count is only available on Vulkan.");
  TI_ERROR_IF(
      !n || values_element_size < vulkan_transform_value_size(value_type),
      "Vulkan native check_count requires nonempty typed storage.");
  Device *device = program->get_compute_device();
  TI_ERROR_IF(!device, "Vulkan native check_count requires a compute device.");
  auto lease = get_check_count_cache(program, device);
  auto &cache = *lease;
  const auto prepared = prepare_vulkan_check(
      program, device, cache, {values_alloc.get_ptr(offset), stride},
      output_alloc.get_ptr(), n, value_type, check_op, lower, upper,
      std::max(256, get_environ_config("TI_VULKAN_CHECK_COUNT_ITEMS_PER_GROUP",
                                       16384)));
  if (!cache.command_replay.submit_or_record(program, device, prepared.key,
                                             program->profiler != nullptr,
                                             prepared.record))
    program->enqueue_compute_op_lambda(prepared.record, {});
  return 0;
}

std::size_t vulkan_check_count_ndarray_impl(Program *program,
                                            Ndarray *values,
                                            Ndarray *output,
                                            int value_type,
                                            int check_op,
                                            int lower,
                                            int upper,
                                            std::size_t offset,
                                            std::size_t stride,
                                            bool member_source) {
  TI_ERROR_IF(!values || !output,
              "Vulkan native check_count received null ndarray.");
  TI_ERROR_IF(values->shape.size() != 1 || output->shape.size() != 1,
              "Vulkan native check_count expects 1D ndarrays.");
  TI_ERROR_IF(values->get_nelement() == 0,
              "Vulkan native check_count expects at least one input item.");
  TI_ERROR_IF(output->get_nelement() < 1,
              "Vulkan native check_count output must contain at least one "
              "item.");
  const size_t value_size = vulkan_transform_value_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "Vulkan native check_count received an unsupported value type.");
  if (!member_source) {
    TI_ERROR_IF(values->get_element_size() != value_size,
              "Vulkan native check_count dtype does not match value type.");
    offset = 0;
    stride = value_size;
  } else {
    check_vulkan_strided_range("Vulkan native check_count", "source", values,
                               values->get_nelement(), value_size, offset,
                               stride);
  }
  TI_ERROR_IF(output->get_element_size() != sizeof(int32_t),
              "Vulkan native check_count output must be i32.");
  const size_t n = values->get_nelement();
  return vulkan_check_count_storage_impl(
      program, values->ndarray_alloc_, output->ndarray_alloc_, n,
      values->get_element_size(), value_type, check_op, lower, upper, offset,
      stride);
}

std::size_t vulkan_metric_reduce_storage_impl(Program *program,
                                              DeviceAllocation values_alloc,
                                              DeviceAllocation other_alloc,
                                              DeviceAllocation output_alloc,
                                              std::size_t n,
                                              int value_type,
                                              int metric_op,
                                              std::size_t values_offset,
                                              std::size_t values_stride,
                                              std::size_t other_offset,
                                              std::size_t other_stride) {
  TI_ERROR_IF(
      program->compile_config().arch != Arch::vulkan || !n,
      "Vulkan native metric_reduce requires Vulkan and nonempty input.");
  Device *device = program->get_compute_device();
  TI_ERROR_IF(!device,
              "Vulkan native metric_reduce requires a compute device.");
  auto lease = get_metric_reduce_cache(program, device);
  auto &cache = *lease;
  const auto prepared = prepare_vulkan_metric(
      program, device, cache,
      {values_alloc.get_ptr(values_offset), values_stride},
      {other_alloc.get_ptr(other_offset), other_stride}, output_alloc.get_ptr(),
      n, value_type, metric_op,
      std::max(256, get_environ_config(
                        "TI_VULKAN_METRIC_REDUCE_ITEMS_PER_GROUP", 16384)));
  if (!cache.command_replay.submit_or_record(program, device, prepared.key,
                                             program->profiler != nullptr,
                                             prepared.record))
    program->enqueue_compute_op_lambda(prepared.record, {});
  return cache.allocated_bytes();
}

std::size_t vulkan_metric_reduce_ndarray_impl(Program *program,
                                              Ndarray *values,
                                              Ndarray *other,
                                              Ndarray *output,
                                              int value_type,
                                              int metric_op,
                                              std::size_t values_offset,
                                              std::size_t values_stride,
                                              std::size_t other_offset,
                                              std::size_t other_stride,
                                              bool member_source) {
  TI_ERROR_IF(!values || !output,
              "Vulkan native metric_reduce received null ndarray.");
  TI_ERROR_IF(values->shape.size() != 1 || output->shape.size() != 1,
              "Vulkan native metric_reduce expects 1D ndarrays.");
  TI_ERROR_IF(values->get_nelement() == 0,
              "Vulkan native metric_reduce expects at least one input item.");
  TI_ERROR_IF(output->get_nelement() < 1,
              "Vulkan native metric_reduce output must contain at least one "
              "item.");
  TI_ERROR_IF(!program->vulkan_metric_reduce_value_type_available(value_type),
              "Vulkan native metric_reduce requires f32 or supported f64.");
  TI_ERROR_IF(metric_op < 0 || metric_op > 1,
              "Vulkan native metric_reduce received an unsupported metric op.");
  TI_ERROR_IF(metric_op == 1 && !other,
              "Vulkan native max_abs_delta received a null rhs ndarray.");
  if (!other) {
    other = values;
    other_offset = values_offset;
    other_stride = values_stride;
  }
  TI_ERROR_IF(other->shape.size() != 1,
              "Vulkan native metric_reduce rhs must be a 1D ndarray.");
  TI_ERROR_IF(other->get_nelement() != values->get_nelement(),
              "Vulkan native metric_reduce inputs must have the same length.");
  const size_t value_size = vulkan_transform_value_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "Vulkan native metric_reduce received an unsupported value "
              "type.");
  if (!member_source) {
    TI_ERROR_IF(values->get_element_size() != value_size ||
                    other->get_element_size() != value_size,
                "Vulkan native metric_reduce dtype does not match value "
                "type.");
    values_offset = 0;
    values_stride = value_size;
    other_offset = 0;
    other_stride = value_size;
  } else {
    check_vulkan_strided_range("Vulkan native metric_reduce", "source", values,
                               values->get_nelement(), value_size,
                               values_offset, values_stride);
    check_vulkan_strided_range("Vulkan native metric_reduce", "rhs", other,
                               other->get_nelement(), value_size,
                               other_offset, other_stride);
  }
  TI_ERROR_IF(output->get_element_size() != value_size,
              "Vulkan native metric_reduce output dtype does not match value "
              "type.");
  const size_t n = values->get_nelement();
  return vulkan_metric_reduce_storage_impl(
      program, values->ndarray_alloc_, other->ndarray_alloc_,
      output->ndarray_alloc_, n, value_type, metric_op, values_offset,
      values_stride, other_offset, other_stride);
}

uint32_t vulkan_diagnostic_groups(size_t n, uint64_t items_per_group) {
  // 65535 is Vulkan's portable minimum maxComputeWorkGroupCount[0], not an
  // input-size limit: both diagnostic shaders use grid-stride traversal.
  const auto items = std::max(uint64_t(256), items_per_group);
  return static_cast<uint32_t>(
      std::min(uint64_t(65535), n / items + (n % items != 0)));
}

VulkanPreparedCommand prepare_vulkan_check(Program *program,
                                              Device *device,
                                              VulkanCheckCountCache &cache,
                                              gfx::VulkanDiagnosticInput values,
                                              DevicePtr output,
                                              size_t n,
                                              int value_type,
                                              int check_op,
                                              int32_t lower,
                                              int32_t upper,
                                              uint64_t items_per_group) {
  const auto &caps = device->get_caps();
  TI_ERROR_IF(
      value_type < 0 || value_type > 5 || check_op < 0 || check_op > 5 ||
          ((value_type == 3 || value_type == 4) &&
           !caps.get(DeviceCapability::spirv_has_int64)) ||
          (value_type == 5 && !caps.get(DeviceCapability::spirv_has_float64)),
      "Vulkan check_count type or operation is unavailable.");
  TI_ERROR_IF(check_op == 5 && (value_type == 1 || value_type == 5),
              "Vulkan bounds checks require integer inputs.");
  TI_ERROR_IF(n > UINT32_MAX,
              "Vulkan check_count exceeds its uint32 count ABI.");
  const auto width = vulkan_transform_value_size(value_type);
  cache.ensure_device(device);
  const auto destination =
      vulkan_indexed_buffer_view(device, output, 1, 4, 4, 4);
  VulkanIndexedBufferView source{kDeviceNullPtr, 0, 0};
  Pipeline *pipeline = nullptr;
  ShaderResourceSet *bindings = nullptr;
  if (n) {
    source = vulkan_indexed_buffer_view(device, values.pointer, n, width,
                                        values.stride, width);
    pipeline = cache.pipeline_for(device, value_type);
    bindings =
        cache
            .bind_resource_set(program, source.binding, source.binding.offset,
                               source.bytes, destination.binding,
                               destination.binding.offset, destination.bytes)
            .bindings;
  }
  const auto groups = vulkan_diagnostic_groups(n, items_per_group);
  const std::array<uint32_t, 8> params{
      static_cast<uint32_t>(check_op),
      static_cast<uint32_t>(lower),
      static_cast<uint32_t>(upper),
      static_cast<uint32_t>(n),
      source.offset,
      n ? static_cast<uint32_t>(values.stride / width) : 0,
      destination.offset,
      0};
  const bool profile = program && program->profiler;
  auto record = [output, pipeline, bindings, params, groups, value_type,
                 profile, destination](Device *, CommandList *commands) {
    commands->buffer_fill(output, sizeof(int32_t), 0);
    commands->buffer_barrier(output, sizeof(int32_t));
    if (groups) {
      const char *scopes[] = {
          "vulkan_check_count_i32", "vulkan_check_count_f32",
          "vulkan_check_count_u32", "vulkan_check_count_u64",
          "vulkan_check_count_i64", "vulkan_check_count_f64"};
      dispatch_pipeline_with_push_constants(
          commands, pipeline, bindings, params.data(), sizeof(params), groups,
          1, 1, profile ? scopes[value_type] : nullptr);
      commands->buffer_barrier(destination.binding, destination.bytes);
    }
  };
  VulkanCommandReplayKey key;
  key.push(0x10090);
  key.push(value_type);
  key.push(groups);
  for (const auto &view : {source, destination})
    push_vulkan_command_key_range(key, view.binding, view.binding.offset,
                                  view.bytes);
  for (const auto word : params)
    key.push(word);
  key.push_ptr(pipeline);
  key.push_ptr(bindings);
  return {record, key};
}

VulkanPreparedCommand prepare_vulkan_metric(
    Program *program,
    Device *device,
    VulkanMetricReduceCache &cache,
    gfx::VulkanDiagnosticInput values,
    gfx::VulkanDiagnosticInput other,
    DevicePtr output,
    size_t n,
    int value_type,
    int metric_op,
    uint64_t items_per_group) {
  const bool wide = value_type == 5;
  TI_ERROR_IF(
      (value_type != 1 && !wide) || metric_op < 0 || metric_op > 1 ||
          (wide && !device->get_caps().get(DeviceCapability::spirv_has_float64)),
      "Vulkan metric_reduce requires f32 or supported f64 and a valid operation.");
  TI_ERROR_IF(n > UINT32_MAX,
              "Vulkan metric_reduce exceeds its uint32 count ABI.");
  if (metric_op == 0)
    other = values;  // The shader does not read rhs for max_abs.
  cache.ensure_device(device);
  const auto width = vulkan_transform_value_size(value_type);
  auto groups = vulkan_diagnostic_groups(n, items_per_group);
  if (wide)
    groups = std::min(groups, VulkanMetricReduceCache::max_partial_count);
  const auto destination =
      vulkan_indexed_buffer_view(device, output, 1, width, width, width);
  auto first_output = destination;
  ShaderResourceSet *finish = nullptr;
  if (wide && groups > 1) {
    // A bounded, cache-owned scratch allocation avoids resize waits and
    // supports the same two dispatches during fixed Graph replay.
    if (cache.partial == kDeviceNullAllocation) {
      Device::AllocParams alloc;
      alloc.size = VulkanMetricReduceCache::max_partial_count * width;
      alloc.usage = AllocUsage::Storage;
      TI_ERROR_IF(
          device->allocate_memory(alloc, &cache.partial) != RhiResult::success,
          "Failed to allocate Vulkan f64 metric scratch.");
      cache.cached_bytes = alloc.size;
    }
    first_output = vulkan_indexed_buffer_view(
        device, cache.partial.get_ptr(), groups, width, width, width);
    const auto scratch = rw_buffer_request(cache.partial, 0, first_output.bytes);
    const auto result = rw_buffer_request(
        destination.binding, destination.binding.offset, destination.bytes);
    finish = cache.final_bindings
                 .bind(program, device, {scratch, scratch, result})
                 .bindings;
  }
  VulkanIndexedBufferView source{kDeviceNullPtr, 0, 0},
      rhs{kDeviceNullPtr, 0, 0};
  Pipeline *pipeline = nullptr;
  ShaderResourceSet *bindings = nullptr;
  if (n) {
    source = vulkan_indexed_buffer_view(device, values.pointer, n, width,
                                        values.stride, width);
    rhs = vulkan_indexed_buffer_view(device, other.pointer, n, width, other.stride,
                                     width);
    pipeline = cache.pipeline_for(device, value_type);
    bindings =
        cache
            .bind_resource_set(program, source.binding, source.binding.offset,
                               source.bytes, rhs.binding, rhs.binding.offset,
                               rhs.bytes, first_output.binding,
                               first_output.binding.offset, first_output.bytes)
            .bindings;
  }
  const std::array<uint32_t, 8> params{
      static_cast<uint32_t>(metric_op),
      static_cast<uint32_t>(n),
      source.offset,
      n ? static_cast<uint32_t>(values.stride / width) : 0,
      rhs.offset,
      n ? static_cast<uint32_t>(other.stride / width) : 0,
      first_output.offset,
      0};
  const bool profile = program && program->profiler;
  auto record = [output, pipeline, bindings, params, groups, metric_op, profile,
                 destination, first_output, finish, width, wide](
                    Device *, CommandList *commands) {
    if (!wide || !groups) {
      commands->buffer_fill(output, width, 0);
      commands->buffer_barrier(output, width);
    }
    if (groups) {
      dispatch_pipeline_with_push_constants(
          commands, pipeline, bindings, params.data(), sizeof(params), groups,
          1, 1,
          profile
              ? (wide ? (metric_op ? "vulkan_max_abs_delta_f64" : "vulkan_max_abs_f64")
                      : (metric_op ? "vulkan_max_abs_delta_f32" : "vulkan_max_abs_f32"))
              : nullptr);
      if (finish) {
        commands->buffer_barrier(first_output.binding, first_output.bytes);
        const std::array<uint32_t, 8> last{
            0, groups, first_output.offset, 1, 0, 1, destination.offset, 0};
        dispatch_pipeline_with_push_constants(
            commands, pipeline, finish, last.data(), sizeof(last), 1, 1, 1,
            profile ? "vulkan_metric_final_f64" : nullptr);
        commands->buffer_barrier(first_output.binding, first_output.bytes);
      }
      commands->buffer_barrier(destination.binding, destination.bytes);
    }
  };
  VulkanCommandReplayKey key;
  key.push(0x10091);
  key.push(groups);
  if (finish) {
    key.push_ptr(finish);
    push_vulkan_command_key_range(key, first_output.binding,
                                  first_output.binding.offset, first_output.bytes);
  }
  for (const auto &view : {source, rhs, destination})
    push_vulkan_command_key_range(key, view.binding, view.binding.offset,
                                  view.bytes);
  for (const auto word : params)
    key.push(word);
  key.push_ptr(pipeline);
  key.push_ptr(bindings);
  return {record, key};
}

std::vector<DeviceAllocation> qualify_vulkan_diagnostic_storage(
    Device &device,
    DevicePtr output,
    size_t n,
    size_t width,
    std::initializer_list<gfx::VulkanDiagnosticInput> inputs,
    size_t output_width = sizeof(int32_t)) {
  TI_ERROR_IF(output.device != &device,
              "Vulkan diagnostic output has a different owner.");
  validate_native_shader_storage(Arch::vulkan, output);
  const auto write = resolve_native_storage_range(Arch::vulkan, output, output_width);
  std::vector<DeviceAllocation> buffers{output};
  std::vector<NativeStorageRange> reads;
  if (n) {
    for (const auto &input : inputs) {
      TI_ERROR_IF(
          input.pointer.device != &device || !width || input.stride < width,
          "Vulkan diagnostic source has an invalid owner or stride.");
      TI_ERROR_IF(
          n - 1 > (std::numeric_limits<size_t>::max() - width) / input.stride,
          "Vulkan diagnostic source byte range overflows.");
      validate_native_shader_storage(Arch::vulkan, input.pointer);
      const auto bytes = strided_binding_bytes(n, width, 0, input.stride);
      reads.push_back(
          resolve_native_storage_range(Arch::vulkan, input.pointer, bytes));
      buffers.push_back(input.pointer);
    }
  }
  validate_native_read_write_disjoint(reads, {write});
  return buffers;
}
}  // namespace

namespace gfx {
std::shared_ptr<NativeOperation> prepare_vulkan_check_operation(
    Device &device,
    VulkanDiagnosticInput values,
    DevicePtr output,
    size_t count,
    int value_type,
    int check_op,
    int32_t lower,
    int32_t upper,
    uint64_t items_per_group) {
  auto buffers = qualify_vulkan_diagnostic_storage(
      device, output, count, vulkan_transform_value_size(value_type), {values});
  return std::make_shared<FixedVulkanPreparedOperation<VulkanCheckCountCache>>(
      device, std::move(buffers), [&](VulkanCheckCountCache &cache) {
        return prepare_vulkan_check(nullptr, &device, cache, values, output,
                                    count, value_type, check_op, lower, upper,
                                    items_per_group);
      });
}
std::shared_ptr<NativeOperation> prepare_vulkan_metric_operation(
    Device &device,
    VulkanDiagnosticInput values,
    VulkanDiagnosticInput other,
    DevicePtr output,
    size_t count,
    int value_type,
    int metric_op,
    uint64_t items_per_group) {
  const auto width = vulkan_transform_value_size(value_type);
  auto buffers = qualify_vulkan_diagnostic_storage(
      device, output, count, width, {values, metric_op ? other : values}, width);
  return std::make_shared<FixedVulkanPreparedOperation<VulkanMetricReduceCache>>(
      device, std::move(buffers), [&](VulkanMetricReduceCache &cache) {
        return prepare_vulkan_metric(nullptr, &device, cache, values, other,
                                     output, count, value_type, metric_op,
                                     items_per_group);
      });
}
}  // namespace gfx

bool Program::vulkan_check_count_available() const {
  return compile_config().arch == Arch::vulkan;
}

bool Program::vulkan_check_count_value_type_available(int value_type) const {
  return vulkan_reduce_value_type_available(value_type);
}

bool Program::vulkan_metric_reduce_available() const {
  return compile_config().arch == Arch::vulkan;
}

bool Program::vulkan_metric_reduce_value_type_available(int value_type) const {
  if (compile_config().arch != Arch::vulkan)
    return false;
  return value_type == 1 ||
         (value_type == 5 && const_cast<Program *>(this)->get_device_caps().get(
                                 DeviceCapability::spirv_has_float64));
}

std::size_t Program::vulkan_check_count_ndarray(Ndarray *values,
                                                Ndarray *output,
                                                int value_type,
                                                int check_op,
                                                int lower,
                                                int upper) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native check_count is only available on Vulkan.");
  return vulkan_check_count_ndarray_impl(this, values, output, value_type,
                                         check_op, lower, upper, 0,
                                         vulkan_transform_value_size(value_type),
                                         false);
}

std::size_t Program::vulkan_check_count_strided_ndarray(Ndarray *values,
                                                        Ndarray *output,
                                                        int value_type,
                                                        std::size_t offset,
                                                        std::size_t stride,
                                                        int check_op,
                                                        int lower,
                                                        int upper) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native strided check_count is only available on "
              "Vulkan.");
  return vulkan_check_count_ndarray_impl(this, values, output, value_type,
                                         check_op, lower, upper, offset,
                                         stride, true);
}

std::size_t Program::vulkan_check_count_dense_field(SNode *values,
                                                    Ndarray *output,
                                                    int value_type,
                                                    std::size_t n,
                                                    int check_op,
                                                    int lower,
                                                    int upper) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native dense field check_count is only available on "
              "Vulkan.");
  TI_ERROR_IF(!values || !output,
              "Vulkan native dense field check_count received a null "
              "argument.");
  TI_ERROR_IF(output->shape.size() != 1 || output->get_nelement() < 1 ||
                  output->get_element_size() != sizeof(int32_t),
              "Vulkan native dense field check_count output must be a "
              "non-empty i32 ndarray.");
  const size_t value_size = vulkan_transform_value_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "Vulkan native dense field check_count received an unsupported "
              "value type.");
  DevicePtr values_ptr = get_dense_field_device_ptr(values);
  const size_t stride = get_dense_field_stride(values, value_size);
  DeviceAllocation values_alloc{values_ptr.device, values_ptr.alloc_id};
  return vulkan_check_count_storage_impl(
      this, values_alloc, output->ndarray_alloc_, n, value_size, value_type,
      check_op, lower, upper, values_ptr.offset, stride);
}

std::size_t Program::vulkan_metric_reduce_ndarray(Ndarray *values,
                                                  Ndarray *other,
                                                  Ndarray *output,
                                                  int value_type,
                                                  int metric_op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native metric_reduce is only available on Vulkan.");
  return vulkan_metric_reduce_ndarray_impl(this, values, other, output,
                                           value_type, metric_op, 0,
                                           vulkan_transform_value_size(value_type),
                                           0,
                                           vulkan_transform_value_size(value_type),
                                           false);
}

std::size_t Program::vulkan_metric_reduce_strided_ndarray(
    Ndarray *values,
    Ndarray *other,
    Ndarray *output,
    int value_type,
    std::size_t values_offset,
    std::size_t values_stride,
    std::size_t other_offset,
    std::size_t other_stride,
    int metric_op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native strided metric_reduce is only available on "
              "Vulkan.");
  return vulkan_metric_reduce_ndarray_impl(
      this, values, other, output, value_type, metric_op, values_offset,
      values_stride, other_offset, other_stride, true);
}

std::size_t Program::vulkan_metric_reduce_dense_field(SNode *values,
                                                      SNode *other,
                                                      Ndarray *output,
                                                      int value_type,
                                                      std::size_t n,
                                                      int metric_op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native dense field metric_reduce is only available on "
              "Vulkan.");
  TI_ERROR_IF(!values || !output,
              "Vulkan native dense field metric_reduce received a null "
              "argument.");
  if (!other) {
    other = values;
  }
  const size_t value_size = vulkan_transform_value_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "Vulkan native dense field metric_reduce received an unsupported "
              "value type.");
  TI_ERROR_IF(output->shape.size() != 1 || output->get_nelement() < 1 ||
                  output->get_element_size() != value_size,
              "Vulkan native dense field metric_reduce output must be a "
              "non-empty ndarray matching value type.");
  DevicePtr values_ptr = get_dense_field_device_ptr(values);
  DevicePtr other_ptr = get_dense_field_device_ptr(other);
  const size_t values_stride = get_dense_field_stride(values, value_size);
  const size_t other_stride = get_dense_field_stride(other, value_size);
  DeviceAllocation values_alloc{values_ptr.device, values_ptr.alloc_id};
  DeviceAllocation other_alloc{other_ptr.device, other_ptr.alloc_id};
  return vulkan_metric_reduce_storage_impl(
      this, values_alloc, other_alloc, output->ndarray_alloc_, n, value_type,
      metric_op, values_ptr.offset, values_stride, other_ptr.offset,
      other_stride);
}

std::size_t Program::vulkan_metric_reduce_dense_field_strided_ndarray(
    SNode *field,
    Ndarray *array,
    Ndarray *output,
    int value_type,
    std::size_t n,
    std::size_t array_offset,
    std::size_t array_stride,
    bool field_is_values,
    int metric_op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native mixed metric_reduce is only available on "
              "Vulkan.");
  TI_ERROR_IF(!field || !array || !output,
              "Vulkan native mixed metric_reduce received a null argument.");
  TI_ERROR_IF(array->shape.size() != 1 || output->shape.size() != 1,
              "Vulkan native mixed metric_reduce expects 1D ndarrays.");
  TI_ERROR_IF(n == 0,
              "Vulkan native mixed metric_reduce expects at least one input "
              "item.");
  TI_ERROR_IF(array->get_nelement() != n,
              "Vulkan native mixed metric_reduce inputs must have the same "
              "length.");
  const size_t value_size = vulkan_transform_value_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "Vulkan native mixed metric_reduce received an unsupported "
              "value type.");
  TI_ERROR_IF(output->get_nelement() < 1 ||
                  output->get_element_size() != value_size,
              "Vulkan native mixed metric_reduce output must be a non-empty "
              "ndarray matching value type.");
  check_vulkan_strided_range("Vulkan native mixed metric_reduce", "ndarray",
                             array, n, value_size, array_offset,
                             array_stride);
  DevicePtr field_ptr = get_dense_field_device_ptr(field);
  const size_t field_stride = get_dense_field_stride(field, value_size);
  DeviceAllocation field_alloc{field_ptr.device, field_ptr.alloc_id};
  if (field_is_values) {
    return vulkan_metric_reduce_storage_impl(
        this, field_alloc, array->ndarray_alloc_, output->ndarray_alloc_, n,
        value_type, metric_op, field_ptr.offset, field_stride, array_offset,
        array_stride);
  }
  return vulkan_metric_reduce_storage_impl(
      this, array->ndarray_alloc_, field_alloc, output->ndarray_alloc_, n,
      value_type, metric_op, array_offset, array_stride, field_ptr.offset,
      field_stride);
}

}  // namespace taichi::lang

#endif  // TI_WITH_VULKAN
