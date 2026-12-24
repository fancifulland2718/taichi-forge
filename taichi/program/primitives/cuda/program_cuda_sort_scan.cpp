#include "taichi/program/primitives/program_primitive_support.h"
#include "taichi/ir/statements.h"
#include "taichi/system/timeline.h"
#include "taichi/system/threading.h"
#include "taichi/ir/snode.h"
#include "taichi/rhi/common/host_memory_pool.h"

#include "taichi/rhi/cuda/cuda_capability.h"
#ifdef TI_WITH_LLVM
#include "taichi/rhi/cpu/cpu_device.h"
#endif
#include "taichi/program/parallel_executor.h"

#include <chrono>
#include <cstddef>
#include <functional>
#include <limits>
#include <stdexcept>
#include <thread>
#include <unordered_set>
#include <utility>

#ifdef TI_WITH_CUDA
#include "taichi/rhi/cuda/cuda_context.h"
#include "taichi/runtime/cuda/execution_domain.h"
#include "taichi/rhi/cuda/cuda_driver.h"
#include "taichi/rhi/cuda/cuda_primitives.h"
#include "taichi/rhi/cuda/primitives/hierarchical_ptx.h"
#endif

#ifdef TI_WITH_LLVM
#include "taichi/rhi/llvm/device_memory_pool.h"
#include "taichi/runtime/program_impls/llvm/llvm_program.h"
#include "taichi/runtime/llvm/unified_aot_module_builder.h"
#include "taichi/codegen/llvm/struct_llvm.h"
#endif
#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <thread>
#include <type_traits>
#include <unordered_set>
#include <vector>

namespace taichi::lang {
using namespace primitive_detail;

bool Program::cuda_device_radix_sort_available() const {
#ifdef TI_WITH_CUDA
  return compile_config().arch == Arch::cuda &&
         cuda::driver_hierarchical_available();
#else
  return false;
#endif
}

std::size_t Program::cuda_device_radix_sort_ndarray(Ndarray *keys,
                                                    Ndarray *values,
                                                    int key_type,
                                                    int value_type,
                                                    int nan_policy) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA Driver stable sort is only available on CUDA.");
  TI_ERROR_IF(!keys || keys->shape.size() != 1,
              "CUDA Driver stable sort expects a 1D keys ndarray.");
  const bool has_values = values != nullptr;
  TI_ERROR_IF(has_values && (values->shape.size() != 1 ||
                             values->get_nelement() != keys->get_nelement()),
              "CUDA Driver stable sort expects a matching 1D values ndarray.");
  const std::size_t expected_key_size = sort_key_type_size(key_type);
  TI_ERROR_IF(
      expected_key_size == 0 || keys->get_element_size() != expected_key_size,
      "CUDA Driver stable sort key dtype does not match key_type.");
  TI_ERROR_IF(nan_policy < 0 || nan_policy > 1,
              "CUDA Driver stable sort received an unsupported NaN policy.");
  const std::size_t expected_value_size = primitive_value_type_size(value_type);
  const std::size_t actual_value_size =
      has_values ? values->get_element_size() : 0;
  TI_ERROR_IF(
      has_values && (expected_value_size == 0 || actual_value_size == 0 ||
                     actual_value_size % sizeof(std::uint32_t) != 0),
      "CUDA Driver stable sort value payload must be 4-byte aligned.");
  TI_ERROR_IF(keys->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA Driver stable sort supports at most INT_MAX items.");
  if (keys->get_nelement() <= 1) {
    return 0;
  }
#ifdef TI_WITH_CUDA
  return cuda::driver_stable_radix_sort_strided(
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(keys)),
      has_values ? reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(values))
                 : nullptr,
      static_cast<int>(keys->get_nelement()),
      static_cast<cuda::CudaDriverSortKeyType>(key_type),
      has_values ? static_cast<int>(actual_value_size / sizeof(std::uint32_t))
                 : 0,
      0, expected_key_size, 0, actual_value_size, has_values, nan_policy,
      nullptr, &primitive_workspace_arena_);
#else
  TI_NOT_IMPLEMENTED;
#endif
}

std::size_t Program::cuda_device_radix_sort_dense_field(SNode *keys,
                                                        SNode *values,
                                                        int key_type,
                                                        int value_type,
                                                        std::size_t n,
                                                        int nan_policy) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA Driver dense-field stable sort is only available on CUDA.");
  TI_ERROR_IF(!keys, "CUDA Driver dense-field stable sort received null keys.");
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA Driver dense-field stable sort supports at most INT_MAX "
              "items.");
  const std::size_t expected_key_size = sort_key_type_size(key_type);
  TI_ERROR_IF(expected_key_size == 0,
              "CUDA Driver dense-field stable sort received an unsupported "
              "key type.");
  TI_ERROR_IF(nan_policy < 0 || nan_policy > 1,
              "CUDA Driver dense-field stable sort received an unsupported "
              "NaN policy.");
  const bool has_values = values != nullptr;
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(has_values && value_size == 0,
              "CUDA Driver dense-field stable sort received an unsupported "
              "value type.");
  const std::size_t keys_stride =
      get_dense_field_stride(keys, expected_key_size);
  const std::size_t values_stride =
      has_values ? get_dense_field_stride(values, value_size) : 0;
  TI_ERROR_IF(keys_stride < expected_key_size ||
                  (has_values && values_stride < value_size),
              "CUDA Driver dense-field stable sort received an invalid "
              "field stride.");
  if (n <= 1) {
    return 0;
  }
#ifdef TI_WITH_CUDA
  auto raw_ptr = [this](DevicePtr ptr, const char *op_name) {
    TI_ERROR_IF(!ptr.device, "{} received a null dense-field device.", op_name);
    DeviceAllocation alloc{ptr.device, ptr.alloc_id};
    auto *base = program_impl_->get_device_alloc_info_ptr(alloc);
    TI_ERROR_IF(!base, "{} received a null dense-field pointer.", op_name);
    return static_cast<void *>(reinterpret_cast<std::uint8_t *>(base) +
                               ptr.offset);
  };
  return cuda::driver_stable_radix_sort_strided(
      raw_ptr(get_dense_field_device_ptr(keys),
              "CUDA Driver dense-field stable sort"),
      has_values ? raw_ptr(get_dense_field_device_ptr(values),
                           "CUDA Driver dense-field stable sort")
                 : nullptr,
      static_cast<int>(n), static_cast<cuda::CudaDriverSortKeyType>(key_type),
      has_values ? static_cast<int>(value_size / sizeof(std::uint32_t)) : 0, 0,
      keys_stride, 0, values_stride, has_values, nan_policy, nullptr,
      &primitive_workspace_arena_);
#else
  TI_NOT_IMPLEMENTED;
#endif
}

void Program::cuda_device_radix_sort_clear_workspace() {
#ifdef TI_WITH_CUDA
  if (compile_config().arch == Arch::cuda) {
    auto submission_guard = acquire_runtime_resource_submission_guard();
    synchronize();
    primitive_workspace_arena_.clear(PrimitiveWorkspaceBackend::cuda,
                                     PrimitiveWorkspaceFamily::ordering);
    primitive_workspace_arena_.clear(PrimitiveWorkspaceBackend::cuda,
                                     PrimitiveWorkspaceFamily::ordering_aux);
  }
#endif
}

std::size_t Program::cuda_device_radix_sort_workspace_bytes() const {
#ifdef TI_WITH_CUDA
  if (compile_config().arch == Arch::cuda) {
    const auto ordering = static_cast<std::size_t>(
        primitive_workspace_arena_
            .snapshot(PrimitiveWorkspaceBackend::cuda,
                      PrimitiveWorkspaceFamily::ordering)
            .reserved_bytes);
    const auto auxiliary = static_cast<std::size_t>(
        primitive_workspace_arena_
            .snapshot(PrimitiveWorkspaceBackend::cuda,
                      PrimitiveWorkspaceFamily::ordering_aux)
            .reserved_bytes);
    return ordering + auxiliary;
  }
#endif
  return 0;
}

bool Program::cuda_cub_radix_sort_available() const {
#ifdef TI_WITH_CUDA
  return compile_config().arch == Arch::cuda &&
         cuda::cub_radix_sort_available();
#else
  return false;
#endif
}

std::size_t Program::cuda_cub_radix_sort_ndarray(Ndarray *keys,
                                                 Ndarray *values,
                                                 int key_type,
                                                 int value_type,
                                                 int mode,
                                                 int nan_policy) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA CUB sort is only available on the CUDA backend.");
  TI_ERROR_IF(!keys, "CUDA CUB sort received null keys ndarray.");
  TI_ERROR_IF(keys->shape.size() != 1,
              "CUDA CUB sort currently expects a 1D ndarray.");
  const bool has_values = values != nullptr;
  if (has_values) {
    TI_ERROR_IF(values->shape.size() != 1,
                "CUDA CUB sort values must be a 1D ndarray.");
    TI_ERROR_IF(values->get_nelement() != keys->get_nelement(),
                "CUDA CUB sort keys and values must have the same length.");
  }
#ifdef TI_WITH_CUDA
  std::size_t expected_key_size = 0;
  const std::size_t expected_value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(mode < 0 || mode > 1,
              "CUDA CUB sort received an unsupported sort mode.");
  TI_ERROR_IF(nan_policy < 0 || nan_policy > 1,
              "CUDA CUB sort received an unsupported NaN policy.");
  TI_ERROR_IF(has_values && expected_value_size == 0,
              "CUDA CUB sort received an unsupported value type.");
  const std::size_t actual_value_size =
      has_values ? values->get_element_size() : expected_value_size;
  const auto cub_key_type = static_cast<cuda::CubSortKeyType>(key_type);
  const auto cub_value_type = static_cast<cuda::CubSortValueType>(value_type);
  const auto cub_mode = static_cast<cuda::CubSortMode>(mode);
  const auto cub_nan_policy =
      static_cast<cuda::CubSortNanPolicy>(nan_policy);
  switch (cub_key_type) {
    case cuda::CubSortKeyType::u32:
    case cuda::CubSortKeyType::i32:
    case cuda::CubSortKeyType::f32:
      expected_key_size = 4;
      break;
    case cuda::CubSortKeyType::u64:
    case cuda::CubSortKeyType::i64:
    case cuda::CubSortKeyType::f64:
      expected_key_size = 8;
      break;
  }
  TI_ERROR_IF(expected_key_size == 0,
              "CUDA CUB sort received an unsupported key type.");
  TI_ERROR_IF(keys->get_element_size() != expected_key_size,
              "CUDA CUB sort key dtype does not match the requested key type.");
  TI_ERROR_IF(has_values &&
                  (actual_value_size == 0 ||
                   actual_value_size % sizeof(uint32_t) != 0),
              "CUDA CUB sort value payload must be 4-byte aligned.");
  if (cub_mode == cuda::CubSortMode::split32) {
    TI_ERROR_IF(cub_key_type != cuda::CubSortKeyType::u64 &&
                    cub_key_type != cuda::CubSortKeyType::i64 &&
                    cub_key_type != cuda::CubSortKeyType::f64,
                "CUDA CUB split32 sort supports only u64/i64/f64 keys.");
  }
#endif
  auto key_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(keys));
  auto value_ptr = has_values
                       ? reinterpret_cast<void *>(
                             get_ndarray_data_ptr_as_int(values))
                       : nullptr;
#ifdef TI_WITH_CUDA
  void *stream = nullptr;
  return cuda::cub_radix_sort(
      key_ptr, value_ptr, static_cast<int>(keys->get_nelement()),
      cub_key_type, cub_value_type, cub_mode, cub_nan_policy, has_values,
      has_values ? static_cast<int>(actual_value_size / sizeof(uint32_t)) : 0,
      stream, &primitive_workspace_arena_);
#else
  TI_ERROR(
      "CUDA CUB sort requires building Taichi with TI_WITH_CUDA=ON and "
      "TI_WITH_CUDA_TOOLKIT=ON.");
#endif
}

std::size_t Program::cuda_cub_radix_sort_dense_field(SNode *keys,
                                                     SNode *values,
                                                     int key_type,
                                                     int value_type,
                                                     std::size_t n,
                                                     int mode,
                                                     int nan_policy) {
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA CUB dense field sort is only available on CUDA.");
  TI_ERROR_IF(!keys, "CUDA CUB dense field sort received null keys.");
#ifdef TI_WITH_CUDA
  const std::size_t expected_key_size = sort_key_type_size(key_type);
  const std::size_t expected_value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(expected_key_size == 0,
              "CUDA CUB dense field sort received an unsupported key type.");
  TI_ERROR_IF(mode < 0 || mode > 1,
              "CUDA CUB dense field sort received an unsupported sort mode.");
  TI_ERROR_IF(nan_policy < 0 || nan_policy > 1,
              "CUDA CUB dense field sort received an unsupported NaN policy.");
  const bool has_values = values != nullptr;
  TI_ERROR_IF(has_values && expected_value_size == 0,
              "CUDA CUB dense field sort received an unsupported value type.");
  const std::size_t key_stride = get_dense_field_stride(keys, expected_key_size);
  TI_ERROR_IF(key_stride != expected_key_size,
              "CUDA CUB dense field sort requires contiguous dense field keys.");
  std::size_t value_stride = 0;
  if (has_values) {
    value_stride = get_dense_field_stride(values, expected_value_size);
    TI_ERROR_IF(value_stride != expected_value_size,
                "CUDA CUB dense field sort requires contiguous dense field values.");
  }
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA CUB dense field sort currently supports at most INT_MAX items.");
  if (n <= 1) {
    return 0;
  }
  auto raw_ptr = [this](DevicePtr ptr, const char *op_name) {
    TI_ERROR_IF(!ptr.device, "{} received a null dense field device.",
                op_name);
    DeviceAllocation alloc{ptr.device, ptr.alloc_id};
    auto *base = program_impl_->get_device_alloc_info_ptr(alloc);
    TI_ERROR_IF(!base, "{} received a null dense field data pointer.",
                op_name);
    return static_cast<void *>(reinterpret_cast<uint8_t *>(base) + ptr.offset);
  };
  void *key_ptr =
      raw_ptr(get_dense_field_device_ptr(keys), "CUDA CUB dense field sort");
  void *value_ptr =
      has_values
          ? raw_ptr(get_dense_field_device_ptr(values),
                    "CUDA CUB dense field sort")
          : nullptr;
  void *stream = nullptr;
  return cuda::cub_radix_sort(
      key_ptr, value_ptr, static_cast<int>(n),
      static_cast<cuda::CubSortKeyType>(key_type),
      static_cast<cuda::CubSortValueType>(value_type),
      static_cast<cuda::CubSortMode>(mode),
      static_cast<cuda::CubSortNanPolicy>(nan_policy), has_values,
      has_values ? static_cast<int>(value_stride / sizeof(uint32_t)) : 0,
      stream, &primitive_workspace_arena_);
#else
  TI_ERROR(
      "CUDA CUB dense field sort requires building Taichi with TI_WITH_CUDA=ON "
      "and TI_WITH_CUDA_TOOLKIT=ON.");
#endif
}

void Program::cuda_cub_radix_sort_clear_workspace() {
#ifdef TI_WITH_CUDA
  if (compile_config().arch == Arch::cuda) {
    clear_primitive_workspaces_for(PrimitiveWorkspaceBackend::cuda,
                                   PrimitiveWorkspaceFamily::ordering);
  }
#endif
}

std::size_t Program::cuda_cub_radix_sort_workspace_bytes() const {
#ifdef TI_WITH_CUDA
  if (compile_config().arch == Arch::cuda) {
    return cuda::cub_radix_sort_cached_bytes(
        const_cast<PrimitiveWorkspaceArena *>(&primitive_workspace_arena_));
  }
#endif
  return 0;
}

bool Program::cuda_device_scan_available() const {
#ifdef TI_WITH_CUDA
  return compile_config().arch == Arch::cuda &&
         cuda::driver_hierarchical_available();
#else
  return false;
#endif
}

std::size_t Program::cuda_device_inclusive_scan_ndarray(Ndarray *data,
                                                        int value_type) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA Driver scan is only available on CUDA.");
  TI_ERROR_IF(!data, "CUDA Driver scan received a null ndarray.");
  TI_ERROR_IF(data->shape.size() != 1,
              "CUDA Driver scan currently expects a 1D ndarray.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0 || data->get_element_size() != value_size,
              "CUDA Driver scan dtype does not match its value type.");
  TI_ERROR_IF(data->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA Driver scan currently supports at most INT_MAX items.");
  if (data->get_nelement() <= 1) {
    return 0;
  }
#ifdef TI_WITH_CUDA
  auto *data_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(data));
  return cuda::driver_inclusive_scan_strided(
      data_ptr, static_cast<int>(data->get_nelement()),
      static_cast<cuda::CudaTransformValueType>(value_type), 0, value_size,
      false, nullptr, &primitive_workspace_arena_);
#else
  TI_NOT_IMPLEMENTED;
#endif
}

std::size_t Program::cuda_device_inclusive_reverse_scan_ndarray(
    Ndarray *data,
    int value_type) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA Driver reverse scan is only available on CUDA.");
  TI_ERROR_IF(!data, "CUDA Driver reverse scan received a null ndarray.");
  TI_ERROR_IF(data->shape.size() != 1,
              "CUDA Driver reverse scan currently expects a 1D ndarray.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0 || data->get_element_size() != value_size,
              "CUDA Driver reverse scan dtype does not match its value type.");
  TI_ERROR_IF(data->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA Driver reverse scan supports at most INT_MAX items.");
  if (data->get_nelement() <= 1) {
    return 0;
  }
#ifdef TI_WITH_CUDA
  auto *data_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(data));
  return cuda::driver_inclusive_scan_strided(
      data_ptr, static_cast<int>(data->get_nelement()),
      static_cast<cuda::CudaTransformValueType>(value_type), 0, value_size,
      true, nullptr, &primitive_workspace_arena_);
#else
  TI_NOT_IMPLEMENTED;
#endif
}

std::size_t Program::cuda_device_inclusive_scan_member_ndarray(
    Ndarray *data,
    int value_type,
    std::size_t offset,
    std::size_t stride) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA Driver strided scan is only available on CUDA.");
  check_scan_member_request("CUDA Driver", data, value_type, offset, stride);
  TI_ERROR_IF(data->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA Driver strided scan supports at most INT_MAX items.");
  if (data->get_nelement() <= 1) {
    return 0;
  }
#ifdef TI_WITH_CUDA
  auto *data_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(data));
  return cuda::driver_inclusive_scan_strided(
      data_ptr, static_cast<int>(data->get_nelement()),
      static_cast<cuda::CudaTransformValueType>(value_type), offset, stride,
      false, nullptr, &primitive_workspace_arena_);
#else
  TI_NOT_IMPLEMENTED;
#endif
}

std::size_t Program::cuda_device_inclusive_reverse_scan_member_ndarray(
    Ndarray *data,
    int value_type,
    std::size_t offset,
    std::size_t stride) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA Driver reverse strided scan is only available on CUDA.");
  check_scan_member_request("CUDA Driver reverse", data, value_type, offset,
                            stride);
  TI_ERROR_IF(data->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA Driver reverse strided scan supports at most INT_MAX "
              "items.");
  if (data->get_nelement() <= 1) {
    return 0;
  }
#ifdef TI_WITH_CUDA
  auto *data_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(data));
  return cuda::driver_inclusive_scan_strided(
      data_ptr, static_cast<int>(data->get_nelement()),
      static_cast<cuda::CudaTransformValueType>(value_type), offset, stride,
      true, nullptr, &primitive_workspace_arena_);
#else
  TI_NOT_IMPLEMENTED;
#endif
}

std::size_t Program::cuda_device_inclusive_scan_dense_field(
    SNode *data,
    int value_type,
    std::size_t n) {
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA Driver dense field scan is only available on CUDA.");
  TI_ERROR_IF(!data, "CUDA Driver scan received a null dense field.");
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA Driver dense field scan supports at most INT_MAX items.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CUDA Driver dense field scan received an unsupported type.");
  const std::size_t stride = get_dense_field_stride(data, value_size);
  TI_ERROR_IF(stride < value_size,
              "CUDA Driver dense field scan received an invalid stride.");
  if (n <= 1) {
    return 0;
  }
#ifdef TI_WITH_CUDA
  DevicePtr device_ptr = get_dense_field_device_ptr(data);
  DeviceAllocation allocation{device_ptr.device, device_ptr.alloc_id};
  auto *base = program_impl_->get_device_alloc_info_ptr(allocation);
  TI_ERROR_IF(!base,
              "CUDA Driver dense field scan received a null data pointer.");
  auto *data_ptr = reinterpret_cast<std::uint8_t *>(base) + device_ptr.offset;
  return cuda::driver_inclusive_scan_strided(
      data_ptr, static_cast<int>(n),
      static_cast<cuda::CudaTransformValueType>(value_type), 0, stride, false,
      nullptr, &primitive_workspace_arena_);
#else
  TI_NOT_IMPLEMENTED;
#endif
}

std::size_t Program::cuda_device_inclusive_reverse_scan_dense_field(
    SNode *data,
    int value_type,
    std::size_t n) {
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA Driver reverse dense field scan is only available on "
              "CUDA.");
  TI_ERROR_IF(!data,
              "CUDA Driver reverse scan received a null dense field.");
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA Driver reverse dense field scan supports at most INT_MAX "
              "items.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CUDA Driver reverse dense field scan received an unsupported "
              "type.");
  const std::size_t stride = get_dense_field_stride(data, value_size);
  TI_ERROR_IF(stride < value_size,
              "CUDA Driver reverse dense field scan received an invalid "
              "stride.");
  if (n <= 1) {
    return 0;
  }
#ifdef TI_WITH_CUDA
  DevicePtr device_ptr = get_dense_field_device_ptr(data);
  DeviceAllocation allocation{device_ptr.device, device_ptr.alloc_id};
  auto *base = program_impl_->get_device_alloc_info_ptr(allocation);
  TI_ERROR_IF(!base,
              "CUDA Driver reverse dense field scan received a null data "
              "pointer.");
  auto *data_ptr = reinterpret_cast<std::uint8_t *>(base) + device_ptr.offset;
  return cuda::driver_inclusive_scan_strided(
      data_ptr, static_cast<int>(n),
      static_cast<cuda::CudaTransformValueType>(value_type), 0, stride, true,
      nullptr, &primitive_workspace_arena_);
#else
  TI_NOT_IMPLEMENTED;
#endif
}

std::size_t Program::cuda_device_inclusive_scan_dense_field_packed(
    SNode *data,
    int value_type,
    std::size_t n,
    int lane_count) {
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA Driver packed dense field scan is only available on "
              "CUDA.");
  TI_ERROR_IF(!data,
              "CUDA Driver packed scan received a null dense field.");
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA Driver packed scan supports at most INT_MAX items.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  const std::size_t item_bytes = dense_field_packed_bytes(
      value_type, 1, lane_count, "CUDA Driver packed dense field scan");
  check_dense_field_packed_stride(this, data, value_type, lane_count,
                                  "CUDA Driver packed dense field scan");
  if (n <= 1) {
    return 0;
  }
#ifdef TI_WITH_CUDA
  DevicePtr device_ptr = get_dense_field_device_ptr(data);
  DeviceAllocation allocation{device_ptr.device, device_ptr.alloc_id};
  auto *base = program_impl_->get_device_alloc_info_ptr(allocation);
  TI_ERROR_IF(!base,
              "CUDA Driver packed scan received a null data pointer.");
  auto *data_ptr = reinterpret_cast<std::uint8_t *>(base) + device_ptr.offset;
  std::size_t workspace_bytes = 0;
  for (int lane = 0; lane < lane_count; ++lane) {
    workspace_bytes = std::max(
        workspace_bytes,
        cuda::driver_inclusive_scan_strided(
            data_ptr, static_cast<int>(n),
            static_cast<cuda::CudaTransformValueType>(value_type),
            static_cast<std::size_t>(lane) * value_size, item_bytes, false,
            nullptr, &primitive_workspace_arena_));
  }
  return workspace_bytes;
#else
  TI_NOT_IMPLEMENTED;
#endif
}

std::size_t Program::cuda_device_inclusive_reverse_scan_dense_field_packed(
    SNode *data,
    int value_type,
    std::size_t n,
    int lane_count) {
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA Driver reverse packed dense field scan is only available "
              "on CUDA.");
  TI_ERROR_IF(!data,
              "CUDA Driver reverse packed scan received a null field.");
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA Driver reverse packed scan supports at most INT_MAX "
              "items.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  const std::size_t item_bytes = dense_field_packed_bytes(
      value_type, 1, lane_count,
      "CUDA Driver reverse packed dense field scan");
  check_dense_field_packed_stride(
      this, data, value_type, lane_count,
      "CUDA Driver reverse packed dense field scan");
  if (n <= 1) {
    return 0;
  }
#ifdef TI_WITH_CUDA
  DevicePtr device_ptr = get_dense_field_device_ptr(data);
  DeviceAllocation allocation{device_ptr.device, device_ptr.alloc_id};
  auto *base = program_impl_->get_device_alloc_info_ptr(allocation);
  TI_ERROR_IF(!base,
              "CUDA Driver reverse packed scan received a null data pointer.");
  auto *data_ptr = reinterpret_cast<std::uint8_t *>(base) + device_ptr.offset;
  std::size_t workspace_bytes = 0;
  for (int lane = 0; lane < lane_count; ++lane) {
    workspace_bytes = std::max(
        workspace_bytes,
        cuda::driver_inclusive_scan_strided(
            data_ptr, static_cast<int>(n),
            static_cast<cuda::CudaTransformValueType>(value_type),
            static_cast<std::size_t>(lane) * value_size, item_bytes, true,
            nullptr, &primitive_workspace_arena_));
  }
  return workspace_bytes;
#else
  TI_NOT_IMPLEMENTED;
#endif
}

void Program::cuda_device_scan_clear_workspace() {
#ifdef TI_WITH_CUDA
  if (compile_config().arch == Arch::cuda) {
    clear_primitive_workspaces_for(PrimitiveWorkspaceBackend::cuda,
                                   PrimitiveWorkspaceFamily::scan);
  }
#endif
}

std::size_t Program::cuda_device_scan_workspace_bytes() const {
#ifdef TI_WITH_CUDA
  if (compile_config().arch == Arch::cuda) {
    return static_cast<std::size_t>(
        primitive_workspace_arena_
            .snapshot(PrimitiveWorkspaceBackend::cuda,
                      PrimitiveWorkspaceFamily::scan)
            .reserved_bytes);
  }
#endif
  return 0;
}

bool Program::cuda_cub_scan_available() const {
#ifdef TI_WITH_CUDA
  return compile_config().arch == Arch::cuda &&
         cuda::cub_inclusive_scan_available();
#else
  return false;
#endif
}

std::size_t Program::cuda_cub_inclusive_scan_ndarray(Ndarray *data,
                                                     int value_type) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA CUB scan is only available on the CUDA backend.");
  TI_ERROR_IF(!data, "CUDA CUB scan received a null ndarray.");
  TI_ERROR_IF(data->shape.size() != 1,
              "CUDA CUB scan currently expects a 1D ndarray.");
#ifdef TI_WITH_CUDA
  const auto cub_value_type = static_cast<cuda::CubScanValueType>(value_type);
  std::size_t expected_value_size = 0;
  switch (cub_value_type) {
    case cuda::CubScanValueType::i32:
      expected_value_size = sizeof(int32_t);
      break;
    case cuda::CubScanValueType::f32:
      expected_value_size = sizeof(float);
      break;
    case cuda::CubScanValueType::u32:
      expected_value_size = sizeof(uint32_t);
      break;
    case cuda::CubScanValueType::u64:
      expected_value_size = sizeof(uint64_t);
      break;
    case cuda::CubScanValueType::i64:
      expected_value_size = sizeof(int64_t);
      break;
    case cuda::CubScanValueType::f64:
      expected_value_size = sizeof(double);
      break;
  }
  TI_ERROR_IF(expected_value_size == 0,
              "CUDA CUB scan received an unsupported value type.");
  TI_ERROR_IF(data->get_element_size() != expected_value_size,
              "CUDA CUB scan dtype does not match the requested value type.");
  auto data_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(data));
  void *stream = nullptr;
  return cuda::cub_inclusive_scan(
      data_ptr, static_cast<int>(data->get_nelement()), cub_value_type, stream,
      &primitive_workspace_arena_);
#else
  TI_ERROR(
      "CUDA CUB scan requires building Taichi with TI_WITH_CUDA=ON and "
      "TI_WITH_CUDA_TOOLKIT=ON.");
#endif
}

std::size_t Program::cuda_cub_inclusive_reverse_scan_ndarray(Ndarray *data,
                                                             int value_type) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA CUB reverse scan is only available on the CUDA backend.");
  TI_ERROR_IF(!data, "CUDA CUB reverse scan received a null ndarray.");
  TI_ERROR_IF(data->shape.size() != 1,
              "CUDA CUB reverse scan currently expects a 1D ndarray.");
#ifdef TI_WITH_CUDA
  const auto cub_value_type = static_cast<cuda::CubScanValueType>(value_type);
  std::size_t expected_value_size = 0;
  switch (cub_value_type) {
    case cuda::CubScanValueType::i32:
      expected_value_size = sizeof(int32_t);
      break;
    case cuda::CubScanValueType::f32:
      expected_value_size = sizeof(float);
      break;
    case cuda::CubScanValueType::u32:
      expected_value_size = sizeof(uint32_t);
      break;
    case cuda::CubScanValueType::u64:
      expected_value_size = sizeof(uint64_t);
      break;
    case cuda::CubScanValueType::i64:
      expected_value_size = sizeof(int64_t);
      break;
    case cuda::CubScanValueType::f64:
      expected_value_size = sizeof(double);
      break;
  }
  TI_ERROR_IF(expected_value_size == 0,
              "CUDA CUB reverse scan received an unsupported value type.");
  TI_ERROR_IF(data->get_element_size() != expected_value_size,
              "CUDA CUB reverse scan dtype does not match the requested "
              "value type.");
  auto data_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(data));
  void *stream = nullptr;
  return cuda::cub_inclusive_reverse_scan(
      data_ptr, static_cast<int>(data->get_nelement()), cub_value_type, stream,
      &primitive_workspace_arena_);
#else
  TI_ERROR(
      "CUDA CUB reverse scan requires building Taichi with TI_WITH_CUDA=ON "
      "and TI_WITH_CUDA_TOOLKIT=ON.");
#endif
}

std::size_t Program::cuda_cub_inclusive_scan_member_ndarray(
    Ndarray *data,
    int value_type,
    std::size_t offset,
    std::size_t stride) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA CUB strided scan is only available on the CUDA backend.");
  check_scan_member_request("CUDA CUB", data, value_type, offset, stride);
  TI_ERROR_IF(data->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA CUB strided scan currently supports at most INT_MAX "
              "items.");
  if (data->get_nelement() <= 1) {
    return 0;
  }
#ifdef TI_WITH_CUDA
  auto data_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(data));
  void *stream = nullptr;
  return cuda::cub_inclusive_scan_strided(
      data_ptr, static_cast<int>(data->get_nelement()),
      static_cast<cuda::CubScanValueType>(value_type), offset, stride, stream,
      &primitive_workspace_arena_);
#else
  TI_ERROR(
      "CUDA CUB strided scan requires building Taichi with TI_WITH_CUDA=ON "
      "and TI_WITH_CUDA_TOOLKIT=ON.");
#endif
}

std::size_t Program::cuda_cub_inclusive_reverse_scan_member_ndarray(
    Ndarray *data,
    int value_type,
    std::size_t offset,
    std::size_t stride) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA CUB reverse strided scan is only available on the CUDA "
              "backend.");
  check_scan_member_request("CUDA CUB reverse", data, value_type, offset,
                            stride);
  TI_ERROR_IF(data->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA CUB reverse strided scan currently supports at most "
              "INT_MAX items.");
  if (data->get_nelement() <= 1) {
    return 0;
  }
#ifdef TI_WITH_CUDA
  auto data_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(data));
  void *stream = nullptr;
  return cuda::cub_inclusive_reverse_scan_strided(
      data_ptr, static_cast<int>(data->get_nelement()),
      static_cast<cuda::CubScanValueType>(value_type), offset, stride, stream,
      &primitive_workspace_arena_);
#else
  TI_ERROR(
      "CUDA CUB reverse strided scan requires building Taichi with "
      "TI_WITH_CUDA=ON and TI_WITH_CUDA_TOOLKIT=ON.");
#endif
}

std::size_t Program::cuda_cub_inclusive_scan_dense_field(SNode *data,
                                                         int value_type,
                                                         std::size_t n) {
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA CUB dense field scan is only available on CUDA.");
  TI_ERROR_IF(!data, "CUDA CUB dense field scan received a null field.");
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA CUB dense field scan currently supports at most INT_MAX "
              "items.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CUDA CUB dense field scan received an unsupported value type.");
  const std::size_t stride = get_dense_field_stride(data, value_size);
  TI_ERROR_IF(stride < value_size,
              "CUDA CUB dense field scan received an invalid field stride.");
  if (n <= 1) {
    return 0;
  }
#ifdef TI_WITH_CUDA
  DevicePtr device_ptr = get_dense_field_device_ptr(data);
  DeviceAllocation alloc{device_ptr.device, device_ptr.alloc_id};
  auto *base = program_impl_->get_device_alloc_info_ptr(alloc);
  TI_ERROR_IF(!base,
              "CUDA CUB dense field scan received a null data pointer.");
  void *data_ptr =
      static_cast<void *>(reinterpret_cast<uint8_t *>(base) + device_ptr.offset);
  void *stream = nullptr;
  return cuda::cub_inclusive_scan_strided(
      data_ptr, static_cast<int>(n),
      static_cast<cuda::CubScanValueType>(value_type), 0, stride, stream,
      &primitive_workspace_arena_);
#else
  TI_ERROR(
      "CUDA CUB dense field scan requires building Taichi with "
      "TI_WITH_CUDA=ON and TI_WITH_CUDA_TOOLKIT=ON.");
#endif
}

std::size_t Program::cuda_cub_inclusive_reverse_scan_dense_field(
    SNode *data,
    int value_type,
    std::size_t n) {
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA CUB dense field reverse scan is only available on CUDA.");
  TI_ERROR_IF(!data,
              "CUDA CUB dense field reverse scan received a null field.");
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA CUB dense field reverse scan currently supports at most "
              "INT_MAX items.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CUDA CUB dense field reverse scan received an unsupported "
              "value type.");
  const std::size_t stride = get_dense_field_stride(data, value_size);
  TI_ERROR_IF(stride < value_size,
              "CUDA CUB dense field reverse scan received an invalid field "
              "stride.");
  if (n <= 1) {
    return 0;
  }
#ifdef TI_WITH_CUDA
  DevicePtr device_ptr = get_dense_field_device_ptr(data);
  DeviceAllocation alloc{device_ptr.device, device_ptr.alloc_id};
  auto *base = program_impl_->get_device_alloc_info_ptr(alloc);
  TI_ERROR_IF(!base,
              "CUDA CUB dense field reverse scan received a null data "
              "pointer.");
  void *data_ptr =
      static_cast<void *>(reinterpret_cast<uint8_t *>(base) + device_ptr.offset);
  void *stream = nullptr;
  return cuda::cub_inclusive_reverse_scan_strided(
      data_ptr, static_cast<int>(n),
      static_cast<cuda::CubScanValueType>(value_type), 0, stride, stream,
      &primitive_workspace_arena_);
#else
  TI_ERROR(
      "CUDA CUB dense field reverse scan requires building Taichi with "
      "TI_WITH_CUDA=ON and TI_WITH_CUDA_TOOLKIT=ON.");
#endif
}

std::size_t Program::cuda_cub_inclusive_scan_dense_field_packed(
    SNode *data,
    int value_type,
    std::size_t n,
    int lane_count) {
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA CUB packed dense field scan is only available on CUDA.");
  TI_ERROR_IF(!data, "CUDA CUB packed dense field scan received a null field.");
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA CUB packed dense field scan currently supports at most "
              "INT_MAX items.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  const std::size_t item_bytes = dense_field_packed_bytes(
      value_type, 1, lane_count, "CUDA CUB packed dense field scan");
  check_dense_field_packed_stride(this, data, value_type, lane_count,
                                  "CUDA CUB packed dense field scan");
  if (n <= 1) {
    return 0;
  }
#ifdef TI_WITH_CUDA
  DevicePtr device_ptr = get_dense_field_device_ptr(data);
  DeviceAllocation alloc{device_ptr.device, device_ptr.alloc_id};
  auto *base = program_impl_->get_device_alloc_info_ptr(alloc);
  TI_ERROR_IF(!base,
              "CUDA CUB packed dense field scan received a null data pointer.");
  auto *data_ptr = reinterpret_cast<uint8_t *>(base) + device_ptr.offset;
  void *stream = nullptr;
  std::size_t temp_bytes = 0;
  for (int lane = 0; lane < lane_count; ++lane) {
    temp_bytes = std::max(
        temp_bytes,
        cuda::cub_inclusive_scan_strided(
            data_ptr, static_cast<int>(n),
            static_cast<cuda::CubScanValueType>(value_type),
            static_cast<std::size_t>(lane) * value_size, item_bytes, stream,
            &primitive_workspace_arena_));
  }
  return temp_bytes;
#else
  TI_ERROR(
      "CUDA CUB packed dense field scan requires building Taichi with "
      "TI_WITH_CUDA=ON and TI_WITH_CUDA_TOOLKIT=ON.");
#endif
}

std::size_t Program::cuda_cub_inclusive_reverse_scan_dense_field_packed(
    SNode *data,
    int value_type,
    std::size_t n,
    int lane_count) {
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA CUB packed dense field reverse scan is only available on "
              "CUDA.");
  TI_ERROR_IF(!data,
              "CUDA CUB packed dense field reverse scan received a null "
              "field.");
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA CUB packed dense field reverse scan currently supports at "
              "most INT_MAX items.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  const std::size_t item_bytes = dense_field_packed_bytes(
      value_type, 1, lane_count, "CUDA CUB packed dense field reverse scan");
  check_dense_field_packed_stride(this, data, value_type, lane_count,
                                  "CUDA CUB packed dense field reverse scan");
  if (n <= 1) {
    return 0;
  }
#ifdef TI_WITH_CUDA
  DevicePtr device_ptr = get_dense_field_device_ptr(data);
  DeviceAllocation alloc{device_ptr.device, device_ptr.alloc_id};
  auto *base = program_impl_->get_device_alloc_info_ptr(alloc);
  TI_ERROR_IF(!base,
              "CUDA CUB packed dense field reverse scan received a null data "
              "pointer.");
  auto *data_ptr = reinterpret_cast<uint8_t *>(base) + device_ptr.offset;
  void *stream = nullptr;
  std::size_t temp_bytes = 0;
  for (int lane = 0; lane < lane_count; ++lane) {
    temp_bytes = std::max(
        temp_bytes,
        cuda::cub_inclusive_reverse_scan_strided(
            data_ptr, static_cast<int>(n),
            static_cast<cuda::CubScanValueType>(value_type),
            static_cast<std::size_t>(lane) * value_size, item_bytes, stream,
            &primitive_workspace_arena_));
  }
  return temp_bytes;
#else
  TI_ERROR(
      "CUDA CUB packed dense field reverse scan requires building Taichi with "
      "TI_WITH_CUDA=ON and TI_WITH_CUDA_TOOLKIT=ON.");
#endif
}

void Program::cuda_cub_scan_clear_workspace() {
#ifdef TI_WITH_CUDA
  if (compile_config().arch == Arch::cuda) {
    clear_primitive_workspaces_for(PrimitiveWorkspaceBackend::cuda,
                                   PrimitiveWorkspaceFamily::scan);
  }
#endif
}

std::size_t Program::cuda_cub_scan_workspace_bytes() const {
#ifdef TI_WITH_CUDA
  if (compile_config().arch == Arch::cuda) {
    return cuda::cub_inclusive_scan_cached_bytes(
        const_cast<PrimitiveWorkspaceArena *>(&primitive_workspace_arena_));
  }
#endif
  return 0;
}

bool Program::cuda_device_compact_available() const {
#ifdef TI_WITH_CUDA
  return compile_config().arch == Arch::cuda &&
         cuda::driver_hierarchical_available();
#else
  return false;
#endif
}
std::size_t Program::cuda_device_compact_ndarray(Ndarray *values,
                                                 Ndarray *flags,
                                                 Ndarray *output,
                                                 Ndarray *count,
                                                 int value_type) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA Driver compact is only available on CUDA.");
  TI_ERROR_IF(!values || !flags || !output || !count,
              "CUDA Driver compact received a null ndarray.");
  TI_ERROR_IF(values->shape.size() != 1 || flags->shape.size() != 1 ||
                  output->shape.size() != 1 || count->shape.size() != 1,
              "CUDA Driver compact expects 1D ndarrays.");
  TI_ERROR_IF(values->get_nelement() != flags->get_nelement() ||
                  values->get_nelement() > output->get_nelement(),
              "CUDA Driver compact expects matching values/flags and "
              "sufficient output capacity.");
  TI_ERROR_IF(count->get_nelement() < 1,
              "CUDA Driver compact count must contain at least one item.");
  const std::size_t expected_value_bytes =
      primitive_value_type_size(value_type);
  TI_ERROR_IF(expected_value_bytes == 0,
              "CUDA Driver compact received an unsupported value type.");
  const std::size_t item_bytes = values->get_element_size();
  TI_ERROR_IF(item_bytes == 0 || item_bytes % sizeof(std::uint32_t) != 0 ||
                  output->get_element_size() != item_bytes ||
                  flags->get_element_size() != sizeof(std::int32_t) ||
                  count->get_element_size() != sizeof(std::int32_t),
              "CUDA Driver compact received mismatched dtypes or a payload "
              "that is not 4-byte aligned.");
  TI_ERROR_IF(values->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA Driver compact supports at most INT_MAX items.");
  const int item_words = static_cast<int>(item_bytes / sizeof(std::uint32_t));
#ifdef TI_WITH_CUDA
  return cuda::driver_compact_strided(
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(values)),
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(flags)),
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(output)),
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(count)),
      static_cast<int>(values->get_nelement()), item_words, 0, item_bytes, 0,
      sizeof(std::int32_t), 0, item_bytes, 0, nullptr,
      &primitive_workspace_arena_);
#else
  TI_NOT_IMPLEMENTED;
#endif
}
std::size_t Program::cuda_device_compact_dense_field(SNode *values,
                                                     SNode *flags,
                                                     SNode *output,
                                                     SNode *count,
                                                     int value_type,
                                                     std::size_t n) {
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA Driver dense-field compact is only available on CUDA.");
  TI_ERROR_IF(!values || !flags || !output || !count,
              "CUDA Driver dense-field compact received a null field.");
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA Driver dense-field compact supports at most INT_MAX "
              "items.");
  const std::size_t item_bytes = primitive_value_type_size(value_type);
  TI_ERROR_IF(item_bytes == 0 || item_bytes % sizeof(std::uint32_t) != 0,
              "CUDA Driver dense-field compact received an unsupported value "
              "type.");
  const std::size_t values_stride = get_dense_field_stride(values, item_bytes);
  const std::size_t flags_stride =
      get_dense_field_stride(flags, sizeof(std::int32_t));
  const std::size_t output_stride = get_dense_field_stride(output, item_bytes);
  const std::size_t count_stride =
      get_dense_field_stride(count, sizeof(std::int32_t));
  TI_ERROR_IF(
      values_stride < item_bytes || flags_stride < sizeof(std::int32_t) ||
          output_stride < item_bytes || count_stride < sizeof(std::int32_t),
      "CUDA Driver dense-field compact received an invalid stride.");
#ifdef TI_WITH_CUDA
  auto raw_ptr = [this](DevicePtr ptr, const char *op_name) {
    TI_ERROR_IF(!ptr.device, "{} received a null dense-field device.", op_name);
    DeviceAllocation alloc{ptr.device, ptr.alloc_id};
    auto *base = program_impl_->get_device_alloc_info_ptr(alloc);
    TI_ERROR_IF(!base, "{} received a null dense-field pointer.", op_name);
    return static_cast<void *>(reinterpret_cast<std::uint8_t *>(base) +
                               ptr.offset);
  };
  return cuda::driver_compact_strided(
      raw_ptr(get_dense_field_device_ptr(values),
              "CUDA Driver dense-field compact"),
      raw_ptr(get_dense_field_device_ptr(flags),
              "CUDA Driver dense-field compact"),
      raw_ptr(get_dense_field_device_ptr(output),
              "CUDA Driver dense-field compact"),
      raw_ptr(get_dense_field_device_ptr(count),
              "CUDA Driver dense-field compact"),
      static_cast<int>(n), static_cast<int>(item_bytes / sizeof(std::uint32_t)),
      0, values_stride, 0, flags_stride, 0, output_stride, 0, nullptr,
      &primitive_workspace_arena_);
#else
  TI_NOT_IMPLEMENTED;
#endif
}

void Program::cuda_device_compact_clear_workspace() {
#ifdef TI_WITH_CUDA
  if (compile_config().arch == Arch::cuda) {
    clear_primitive_workspaces_for(PrimitiveWorkspaceBackend::cuda,
                                   PrimitiveWorkspaceFamily::compact);
  }
#endif
}

std::size_t Program::cuda_device_compact_workspace_bytes() const {
#ifdef TI_WITH_CUDA
  if (compile_config().arch == Arch::cuda) {
    return static_cast<std::size_t>(
        primitive_workspace_arena_
            .snapshot(PrimitiveWorkspaceBackend::cuda,
                      PrimitiveWorkspaceFamily::compact)
            .reserved_bytes);
  }
#endif
  return 0;
}

bool Program::cuda_cub_select_available() const {
#ifdef TI_WITH_CUDA
  return compile_config().arch == Arch::cuda && cuda::cub_select_available();
#else
  return false;
#endif
}

std::size_t Program::cuda_cub_select_ndarray(Ndarray *values,
                                             Ndarray *flags,
                                             Ndarray *output,
                                             Ndarray *count,
                                             int value_type) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA CUB select is only available on the CUDA backend.");
  TI_ERROR_IF(!values || !flags || !output || !count,
              "CUDA CUB select received a null ndarray.");
  TI_ERROR_IF(values->shape.size() != 1 || flags->shape.size() != 1 ||
                  output->shape.size() != 1 || count->shape.size() != 1,
              "CUDA CUB select currently expects 1D ndarrays.");
  TI_ERROR_IF(values->get_nelement() != flags->get_nelement() ||
                  values->get_nelement() > output->get_nelement(),
              "CUDA CUB select expects values/flags to have the same length "
              "and output to have at least that many elements.");
  TI_ERROR_IF(count->get_nelement() < 1,
              "CUDA CUB select count ndarray must have at least one element.");
  std::size_t expected_value_bytes = 0;
  switch (value_type) {
    case 0:
    case 1:
    case 2:
      expected_value_bytes = sizeof(uint32_t);
      break;
    case 3:
    case 4:
    case 5:
      expected_value_bytes = sizeof(uint64_t);
      break;
    default:
      TI_ERROR("CUDA CUB select received an unsupported value type.");
  }
  TI_ERROR_IF(expected_value_bytes == 0,
              "CUDA CUB select received an unsupported value type.");
  const std::size_t item_bytes = values->get_element_size();
  TI_ERROR_IF(item_bytes == 0 || item_bytes % sizeof(uint32_t) != 0 ||
                  output->get_element_size() != item_bytes ||
                  flags->get_element_size() != sizeof(int32_t) ||
                  count->get_element_size() != sizeof(int32_t),
              "CUDA CUB select received mismatched value/flag/count dtypes or "
              "a non-4-byte-aligned payload.");
  TI_ERROR_IF(values->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA CUB select currently supports at most INT_MAX items.");
  const int item_words = static_cast<int>(item_bytes / sizeof(uint32_t));
  TI_ERROR_IF(values->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max() /
                                           item_words),
              "CUDA CUB select word count exceeds INT_MAX.");
#ifdef TI_WITH_CUDA
  auto values_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(values));
  auto flags_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(flags));
  auto output_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(output));
  auto count_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(count));
  void *stream = nullptr;
  return cuda::cub_select_flagged(
      values_ptr, flags_ptr, output_ptr, count_ptr,
      static_cast<int>(values->get_nelement()),
      static_cast<cuda::CubSelectValueType>(value_type), item_words, stream,
      &primitive_workspace_arena_);
#else
  TI_ERROR(
      "CUDA CUB select requires building Taichi with TI_WITH_CUDA=ON and "
      "TI_WITH_CUDA_TOOLKIT=ON.");
#endif
}

std::size_t Program::cuda_cub_select_dense_field(SNode *values,
                                                 SNode *flags,
                                                 SNode *output,
                                                 SNode *count,
                                                 int value_type,
                                                 std::size_t n) {
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA CUB dense field select is only available on CUDA.");
  TI_ERROR_IF(!values || !flags || !output || !count,
              "CUDA CUB dense field select received a null field.");
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA CUB dense field select currently supports at most INT_MAX "
              "items.");
  const std::size_t item_bytes = primitive_value_type_size(value_type);
  TI_ERROR_IF(item_bytes == 0,
              "CUDA CUB dense field select received an unsupported value type.");
  TI_ERROR_IF(item_bytes % sizeof(uint32_t) != 0,
              "CUDA CUB dense field select requires 4-byte-aligned payloads.");
  const std::size_t values_stride = get_dense_field_stride(values, item_bytes);
  const std::size_t flags_stride =
      get_dense_field_stride(flags, sizeof(int32_t));
  const std::size_t output_stride = get_dense_field_stride(output, item_bytes);
  const std::size_t count_stride =
      get_dense_field_stride(count, sizeof(int32_t));
  TI_ERROR_IF(values_stride != item_bytes || output_stride != item_bytes ||
                  flags_stride != sizeof(int32_t) ||
                  count_stride < sizeof(int32_t),
              "CUDA CUB dense field select requires contiguous values, flags, "
              "and output fields.");
  const std::size_t item_words = item_bytes / sizeof(uint32_t);
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max() /
                                           item_words),
              "CUDA CUB dense field select word count exceeds INT_MAX.");
#ifdef TI_WITH_CUDA
  auto raw_ptr = [this](DevicePtr ptr, const char *op_name) {
    TI_ERROR_IF(!ptr.device, "{} received a null dense field device.",
                op_name);
    DeviceAllocation alloc{ptr.device, ptr.alloc_id};
    auto *base = program_impl_->get_device_alloc_info_ptr(alloc);
    TI_ERROR_IF(!base, "{} received a null dense field data pointer.",
                op_name);
    return static_cast<void *>(reinterpret_cast<uint8_t *>(base) + ptr.offset);
  };
  void *values_ptr = raw_ptr(get_dense_field_device_ptr(values),
                             "CUDA CUB dense field select");
  void *flags_ptr =
      raw_ptr(get_dense_field_device_ptr(flags), "CUDA CUB dense field select");
  void *output_ptr = raw_ptr(get_dense_field_device_ptr(output),
                             "CUDA CUB dense field select");
  void *count_ptr =
      raw_ptr(get_dense_field_device_ptr(count), "CUDA CUB dense field select");
  void *stream = nullptr;
  return cuda::cub_select_flagged(
      values_ptr, flags_ptr, output_ptr, count_ptr, static_cast<int>(n),
      static_cast<cuda::CubSelectValueType>(value_type),
      static_cast<int>(item_words), stream, &primitive_workspace_arena_);
#else
  TI_ERROR(
      "CUDA CUB dense field select requires building Taichi with "
      "TI_WITH_CUDA=ON and TI_WITH_CUDA_TOOLKIT=ON.");
#endif
}

std::size_t Program::cuda_cub_select_i32_ndarray(Ndarray *values,
                                                 Ndarray *flags,
                                                 Ndarray *output,
                                                 Ndarray *count) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  return cuda_cub_select_ndarray(values, flags, output, count, 0);
}

void Program::cuda_cub_select_clear_workspace() {
#ifdef TI_WITH_CUDA
  if (compile_config().arch == Arch::cuda) {
    clear_primitive_workspaces_for(PrimitiveWorkspaceBackend::cuda,
                                   PrimitiveWorkspaceFamily::compact);
  }
#endif
}

std::size_t Program::cuda_cub_select_workspace_bytes() const {
#ifdef TI_WITH_CUDA
  if (compile_config().arch == Arch::cuda) {
    return cuda::cub_select_cached_bytes(
        const_cast<PrimitiveWorkspaceArena *>(&primitive_workspace_arena_));
  }
#endif
  return 0;
}

}  // namespace taichi::lang
