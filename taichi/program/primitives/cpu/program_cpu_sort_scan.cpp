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

namespace {
using cpu::cpu_sort_key_before;
using cpu::cpu_stable_sort_impl;

template <typename KeyT>
std::size_t cpu_stable_sort_value_dispatch(KeyT *keys,
                                           void *values,
                                           std::size_t n,
                                           int value_type,
                                           bool descending,
                                           int nan_policy) {
  if (!values) {
    return cpu_stable_sort_impl<KeyT, int32_t>(
        keys, nullptr, n, descending, nan_policy);
  }
  switch (value_type) {
    case 0:
      return cpu_stable_sort_impl<KeyT, int32_t>(
          keys, reinterpret_cast<int32_t *>(values), n, descending,
          nan_policy);
    case 1:
      return cpu_stable_sort_impl<KeyT, float>(
          keys, reinterpret_cast<float *>(values), n, descending, nan_policy);
    case 2:
      return cpu_stable_sort_impl<KeyT, uint32_t>(
          keys, reinterpret_cast<uint32_t *>(values), n, descending,
          nan_policy);
    case 3:
      return cpu_stable_sort_impl<KeyT, uint64_t>(
          keys, reinterpret_cast<uint64_t *>(values), n, descending,
          nan_policy);
    case 4:
      return cpu_stable_sort_impl<KeyT, int64_t>(
          keys, reinterpret_cast<int64_t *>(values), n, descending,
          nan_policy);
    case 5:
      return cpu_stable_sort_impl<KeyT, double>(
          keys, reinterpret_cast<double *>(values), n, descending, nan_policy);
    default:
      TI_ERROR("CPU native sort received an unsupported value type.");
  }
}

template <typename KeyT>
std::size_t cpu_stable_sort_raw_values(KeyT *keys,
                                       void *values,
                                       std::size_t n,
                                       std::size_t item_bytes,
                                       bool descending,
                                       int nan_policy) {
  if (n <= 1) {
    return 0;
  }
  auto *value_bytes = static_cast<uint8_t *>(values);
  std::vector<std::size_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](std::size_t lhs,
                                                   std::size_t rhs) {
    return cpu_sort_key_before<KeyT>(
        keys[lhs], keys[rhs], descending, nan_policy);
  });

  std::vector<KeyT> sorted_keys(n);
  std::vector<uint8_t> sorted_values(n * item_bytes);
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t src = order[i];
    sorted_keys[i] = keys[src];
    std::memcpy(sorted_values.data() + i * item_bytes,
                value_bytes + src * item_bytes, item_bytes);
  }
  std::memcpy(keys, sorted_keys.data(), n * sizeof(KeyT));
  std::memcpy(value_bytes, sorted_values.data(), sorted_values.size());
  return order.size() * sizeof(std::size_t) + sorted_keys.size() * sizeof(KeyT) +
         sorted_values.size();
}

template <typename T>
std::size_t cpu_scan_typed(T *data_ptr, std::size_t n) {
  TI_ERROR_IF(!data_ptr, "CPU native scan received a null data pointer.");
  T prefix{};
  for (std::size_t i = 0; i < n; ++i) {
    prefix += data_ptr[i];
    data_ptr[i] = prefix;
  }
  return 0;
}

template <typename T>
std::size_t cpu_reverse_scan_typed(T *data_ptr, std::size_t n) {
  TI_ERROR_IF(!data_ptr, "CPU native reverse scan received a null data pointer.");
  T suffix{};
  for (std::size_t i = n; i-- > 0;) {
    suffix += data_ptr[i];
    data_ptr[i] = suffix;
  }
  return 0;
}

template <typename T>
std::size_t cpu_scan_strided_typed(uint8_t *data_ptr,
                                   std::size_t n,
                                   std::size_t offset,
                                   std::size_t stride) {
  TI_ERROR_IF(!data_ptr, "CPU native strided scan received a null data pointer.");
  T prefix{};
  for (std::size_t i = 0; i < n; ++i) {
    auto *value = reinterpret_cast<T *>(data_ptr + offset + i * stride);
    prefix += *value;
    *value = prefix;
  }
  return 0;
}

template <typename T>
std::size_t cpu_reverse_scan_strided_typed(uint8_t *data_ptr,
                                           std::size_t n,
                                           std::size_t offset,
                                           std::size_t stride) {
  TI_ERROR_IF(!data_ptr,
              "CPU native reverse strided scan received a null data pointer.");
  T suffix{};
  for (std::size_t i = n; i-- > 0;) {
    auto *value = reinterpret_cast<T *>(data_ptr + offset + i * stride);
    suffix += *value;
    *value = suffix;
  }
  return 0;
}
}  // namespace

bool Program::cpu_stable_sort_available() const {
  return arch_is_cpu(compile_config().arch);
}

std::size_t Program::cpu_stable_sort_ndarray(Ndarray *keys,
                                             Ndarray *values,
                                             int key_type,
                                             int value_type,
                                             bool descending,
                                             int nan_policy) {
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native sort is only available on CPU backends.");
  TI_ERROR_IF(!keys, "CPU native sort received null keys ndarray.");
  TI_ERROR_IF(keys->shape.size() != 1,
              "CPU native sort currently expects a 1D ndarray.");
  TI_ERROR_IF(nan_policy < 0 || nan_policy > 1,
              "CPU native sort received an unsupported NaN policy.");
  const bool has_values = values != nullptr;
  if (has_values) {
    TI_ERROR_IF(values->shape.size() != 1,
                "CPU native sort values must be a 1D ndarray.");
    TI_ERROR_IF(values->get_nelement() != keys->get_nelement(),
                "CPU native sort keys and values must have the same length.");
    const std::size_t expected_value_size = primitive_value_type_size(value_type);
    TI_ERROR_IF(expected_value_size == 0,
                "CPU native sort received an unsupported value type.");
    TI_ERROR_IF(values->get_element_size() == 0 ||
                    values->get_element_size() % sizeof(uint32_t) != 0,
                "CPU native sort value payload must be 4-byte aligned.");
  }

  const std::size_t n = keys->get_nelement();
  void *value_ptr = has_values
                        ? reinterpret_cast<void *>(
                              get_ndarray_data_ptr_as_int(values))
                        : nullptr;
  auto key_ptr = get_ndarray_data_ptr_as_int(keys);
  TI_ERROR_IF(!key_ptr, "CPU native sort received a null key pointer.");
  TI_ERROR_IF(has_values && !value_ptr,
              "CPU native sort received a null value pointer.");
  const std::size_t expected_value_size =
      has_values ? primitive_value_type_size(value_type) : 0;
  const std::size_t value_item_bytes =
      has_values ? values->get_element_size() : 0;
  const bool raw_value_payload =
      has_values && value_item_bytes != expected_value_size;

  switch (key_type) {
    case 0:
      TI_ERROR_IF(keys->get_element_size() != sizeof(uint32_t),
                  "CPU native sort key dtype does not match ti.u32.");
      if (raw_value_payload) {
        return cpu_stable_sort_raw_values(reinterpret_cast<uint32_t *>(key_ptr),
                                          value_ptr, n, value_item_bytes,
                                          descending, nan_policy);
      }
      return cpu_stable_sort_value_dispatch(
          reinterpret_cast<uint32_t *>(key_ptr), value_ptr, n, value_type,
          descending, nan_policy);
    case 1:
      TI_ERROR_IF(keys->get_element_size() != sizeof(int32_t),
                  "CPU native sort key dtype does not match ti.i32.");
      if (raw_value_payload) {
        return cpu_stable_sort_raw_values(reinterpret_cast<int32_t *>(key_ptr),
                                          value_ptr, n, value_item_bytes,
                                          descending, nan_policy);
      }
      return cpu_stable_sort_value_dispatch(
          reinterpret_cast<int32_t *>(key_ptr), value_ptr, n, value_type,
          descending, nan_policy);
    case 2:
      TI_ERROR_IF(keys->get_element_size() != sizeof(float),
                  "CPU native sort key dtype does not match ti.f32.");
      if (raw_value_payload) {
        return cpu_stable_sort_raw_values(reinterpret_cast<float *>(key_ptr),
                                          value_ptr, n, value_item_bytes,
                                          descending, nan_policy);
      }
      return cpu_stable_sort_value_dispatch(
          reinterpret_cast<float *>(key_ptr), value_ptr, n, value_type,
          descending, nan_policy);
    case 3:
      TI_ERROR_IF(keys->get_element_size() != sizeof(uint64_t),
                  "CPU native sort key dtype does not match ti.u64.");
      if (raw_value_payload) {
        return cpu_stable_sort_raw_values(reinterpret_cast<uint64_t *>(key_ptr),
                                          value_ptr, n, value_item_bytes,
                                          descending, nan_policy);
      }
      return cpu_stable_sort_value_dispatch(
          reinterpret_cast<uint64_t *>(key_ptr), value_ptr, n, value_type,
          descending, nan_policy);
    case 4:
      TI_ERROR_IF(keys->get_element_size() != sizeof(int64_t),
                  "CPU native sort key dtype does not match ti.i64.");
      if (raw_value_payload) {
        return cpu_stable_sort_raw_values(reinterpret_cast<int64_t *>(key_ptr),
                                          value_ptr, n, value_item_bytes,
                                          descending, nan_policy);
      }
      return cpu_stable_sort_value_dispatch(
          reinterpret_cast<int64_t *>(key_ptr), value_ptr, n, value_type,
          descending, nan_policy);
    case 5:
      TI_ERROR_IF(keys->get_element_size() != sizeof(double),
                  "CPU native sort key dtype does not match ti.f64.");
      if (raw_value_payload) {
        return cpu_stable_sort_raw_values(reinterpret_cast<double *>(key_ptr),
                                          value_ptr, n, value_item_bytes,
                                          descending, nan_policy);
      }
      return cpu_stable_sort_value_dispatch(
          reinterpret_cast<double *>(key_ptr), value_ptr, n, value_type,
          descending, nan_policy);
    default:
      TI_ERROR("CPU native sort received an unsupported key type.");
  }
}

std::size_t Program::cpu_stable_sort_dense_field(SNode *keys,
                                                 SNode *values,
                                                 int key_type,
                                                 int value_type,
                                                 std::size_t n,
                                                 bool descending,
                                                 int nan_policy) {
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU dense field sort is only available on CPU backends.");
  TI_ERROR_IF(!keys, "CPU dense field sort received null keys.");
  TI_ERROR_IF(nan_policy < 0 || nan_policy > 1,
              "CPU dense field sort received an unsupported NaN policy.");
  const std::size_t key_size = sort_key_type_size(key_type);
  TI_ERROR_IF(key_size == 0,
              "CPU dense field sort received an unsupported key type.");
  const bool has_values = values != nullptr;
  const std::size_t expected_value_size =
      has_values ? primitive_value_type_size(value_type) : 0;
  TI_ERROR_IF(has_values && expected_value_size == 0,
              "CPU dense field sort received an unsupported value type.");
  if (n <= 1) {
    return 0;
  }
  std::size_t key_stride = 0;
  auto *key_ptr_bytes = map_cpu_dense_field(
      this, keys, key_size == sizeof(uint64_t) ? 3 : 0, n,
      "CPU dense field sort", &key_stride);
  TI_ERROR_IF(key_stride != key_size,
              "CPU dense field sort requires contiguous dense field keys.");
  void *value_ptr = nullptr;
  std::size_t value_stride = 0;
  if (has_values) {
    auto *value_ptr_bytes = map_cpu_dense_field(
        this, values, value_type, n, "CPU dense field sort", &value_stride);
    TI_ERROR_IF(value_stride != expected_value_size,
                "CPU dense field sort requires contiguous dense field values.");
    value_ptr = value_ptr_bytes;
  }
  switch (key_type) {
    case 0:
      return cpu_stable_sort_value_dispatch(
          reinterpret_cast<uint32_t *>(key_ptr_bytes), value_ptr, n,
          value_type, descending, nan_policy);
    case 1:
      return cpu_stable_sort_value_dispatch(
          reinterpret_cast<int32_t *>(key_ptr_bytes), value_ptr, n, value_type,
          descending, nan_policy);
    case 2:
      return cpu_stable_sort_value_dispatch(
          reinterpret_cast<float *>(key_ptr_bytes), value_ptr, n, value_type,
          descending, nan_policy);
    case 3:
      return cpu_stable_sort_value_dispatch(
          reinterpret_cast<uint64_t *>(key_ptr_bytes), value_ptr, n,
          value_type, descending, nan_policy);
    case 4:
      return cpu_stable_sort_value_dispatch(
          reinterpret_cast<int64_t *>(key_ptr_bytes), value_ptr, n, value_type,
          descending, nan_policy);
    case 5:
      return cpu_stable_sort_value_dispatch(
          reinterpret_cast<double *>(key_ptr_bytes), value_ptr, n, value_type,
          descending, nan_policy);
    default:
      TI_ERROR("CPU dense field sort received an unsupported key type.");
  }
}

bool Program::cpu_scan_available() const {
  return arch_is_cpu(compile_config().arch);
}

std::size_t Program::cpu_inclusive_scan_ndarray(Ndarray *data,
                                                int value_type) {
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native scan is only available on CPU backends.");
  TI_ERROR_IF(!data, "CPU native scan received a null ndarray.");
  TI_ERROR_IF(data->shape.size() != 1,
              "CPU native scan currently expects a 1D ndarray.");
  const std::size_t expected_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(expected_size == 0,
              "CPU native scan received an unsupported value type.");
  TI_ERROR_IF(data->get_element_size() != expected_size,
              "CPU native scan dtype does not match the requested value type.");
  auto ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(data));
  TI_ERROR_IF(!ptr, "CPU native scan received a null data pointer.");
  const std::size_t n = data->get_nelement();

  cpu::inclusive_scan(ptr, n, value_type);
  return 0;
}

std::size_t Program::cpu_inclusive_reverse_scan_ndarray(Ndarray *data,
                                                        int value_type) {
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native reverse scan is only available on CPU backends.");
  TI_ERROR_IF(!data, "CPU native reverse scan received a null ndarray.");
  TI_ERROR_IF(data->shape.size() != 1,
              "CPU native reverse scan currently expects a 1D ndarray.");
  const std::size_t expected_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(expected_size == 0,
              "CPU native reverse scan received an unsupported value type.");
  TI_ERROR_IF(data->get_element_size() != expected_size,
              "CPU native reverse scan dtype does not match the requested "
              "value type.");
  auto ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(data));
  TI_ERROR_IF(!ptr, "CPU native reverse scan received a null data pointer.");
  const std::size_t n = data->get_nelement();

  switch (value_type) {
    case 0:
      return cpu_reverse_scan_typed(reinterpret_cast<int32_t *>(ptr), n);
    case 1:
      return cpu_reverse_scan_typed(reinterpret_cast<float *>(ptr), n);
    case 2:
      return cpu_reverse_scan_typed(reinterpret_cast<uint32_t *>(ptr), n);
    case 3:
      return cpu_reverse_scan_typed(reinterpret_cast<uint64_t *>(ptr), n);
    case 4:
      return cpu_reverse_scan_typed(reinterpret_cast<int64_t *>(ptr), n);
    case 5:
      return cpu_reverse_scan_typed(reinterpret_cast<double *>(ptr), n);
    default:
      TI_ERROR("CPU native reverse scan received an unsupported value type.");
  }
}

std::size_t Program::cpu_inclusive_scan_member_ndarray(Ndarray *data,
                                                       int value_type,
                                                       std::size_t offset,
                                                       std::size_t stride) {
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native strided scan is only available on CPU backends.");
  check_scan_member_request("CPU native", data, value_type, offset, stride);
  auto ptr = reinterpret_cast<uint8_t *>(get_ndarray_data_ptr_as_int(data));
  TI_ERROR_IF(!ptr, "CPU native strided scan received a null data pointer.");
  const std::size_t n = data->get_nelement();

  switch (value_type) {
    case 0:
      return cpu_scan_strided_typed<int32_t>(ptr, n, offset, stride);
    case 1:
      return cpu_scan_strided_typed<float>(ptr, n, offset, stride);
    case 2:
      return cpu_scan_strided_typed<uint32_t>(ptr, n, offset, stride);
    case 3:
      return cpu_scan_strided_typed<uint64_t>(ptr, n, offset, stride);
    case 4:
      return cpu_scan_strided_typed<int64_t>(ptr, n, offset, stride);
    case 5:
      return cpu_scan_strided_typed<double>(ptr, n, offset, stride);
    default:
      TI_ERROR("CPU native strided scan received an unsupported value type.");
  }
}

std::size_t Program::cpu_inclusive_reverse_scan_member_ndarray(
    Ndarray *data,
    int value_type,
    std::size_t offset,
    std::size_t stride) {
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native reverse strided scan is only available on CPU "
              "backends.");
  check_scan_member_request("CPU native reverse", data, value_type, offset,
                            stride);
  auto ptr = reinterpret_cast<uint8_t *>(get_ndarray_data_ptr_as_int(data));
  TI_ERROR_IF(!ptr,
              "CPU native reverse strided scan received a null data pointer.");
  const std::size_t n = data->get_nelement();

  switch (value_type) {
    case 0:
      return cpu_reverse_scan_strided_typed<int32_t>(ptr, n, offset, stride);
    case 1:
      return cpu_reverse_scan_strided_typed<float>(ptr, n, offset, stride);
    case 2:
      return cpu_reverse_scan_strided_typed<uint32_t>(ptr, n, offset, stride);
    case 3:
      return cpu_reverse_scan_strided_typed<uint64_t>(ptr, n, offset, stride);
    case 4:
      return cpu_reverse_scan_strided_typed<int64_t>(ptr, n, offset, stride);
    case 5:
      return cpu_reverse_scan_strided_typed<double>(ptr, n, offset, stride);
    default:
      TI_ERROR(
          "CPU native reverse strided scan received an unsupported value type.");
  }
}

std::size_t Program::cpu_inclusive_scan_dense_field(SNode *data,
                                                    int value_type,
                                                    std::size_t n) {
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native dense field scan is only available on CPU backends.");
  TI_ERROR_IF(n == 0, "CPU native dense field scan expects at least one item.");
  std::size_t stride = 0;
  auto *ptr = map_cpu_dense_field(this, data, value_type, n,
                                  "CPU native dense field scan", &stride);
  switch (value_type) {
    case 0:
      if (stride == sizeof(int32_t)) {
        return cpu_scan_typed(reinterpret_cast<int32_t *>(ptr), n);
      }
      return cpu_scan_strided_typed<int32_t>(ptr, n, 0, stride);
    case 1:
      if (stride == sizeof(float)) {
        return cpu_scan_typed(reinterpret_cast<float *>(ptr), n);
      }
      return cpu_scan_strided_typed<float>(ptr, n, 0, stride);
    case 2:
      if (stride == sizeof(uint32_t)) {
        return cpu_scan_typed(reinterpret_cast<uint32_t *>(ptr), n);
      }
      return cpu_scan_strided_typed<uint32_t>(ptr, n, 0, stride);
    case 3:
      if (stride == sizeof(uint64_t)) {
        return cpu_scan_typed(reinterpret_cast<uint64_t *>(ptr), n);
      }
      return cpu_scan_strided_typed<uint64_t>(ptr, n, 0, stride);
    case 4:
      if (stride == sizeof(int64_t)) {
        return cpu_scan_typed(reinterpret_cast<int64_t *>(ptr), n);
      }
      return cpu_scan_strided_typed<int64_t>(ptr, n, 0, stride);
    case 5:
      if (stride == sizeof(double)) {
        return cpu_scan_typed(reinterpret_cast<double *>(ptr), n);
      }
      return cpu_scan_strided_typed<double>(ptr, n, 0, stride);
    default:
      TI_ERROR("CPU native dense field scan received an unsupported value type.");
  }
}

std::size_t Program::cpu_inclusive_reverse_scan_dense_field(SNode *data,
                                                            int value_type,
                                                            std::size_t n) {
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native dense field reverse scan is only available on CPU "
              "backends.");
  TI_ERROR_IF(n == 0,
              "CPU native dense field reverse scan expects at least one item.");
  std::size_t stride = 0;
  auto *ptr = map_cpu_dense_field(this, data, value_type, n,
                                  "CPU native dense field reverse scan",
                                  &stride);
  switch (value_type) {
    case 0:
      if (stride == sizeof(int32_t)) {
        return cpu_reverse_scan_typed(reinterpret_cast<int32_t *>(ptr), n);
      }
      return cpu_reverse_scan_strided_typed<int32_t>(ptr, n, 0, stride);
    case 1:
      if (stride == sizeof(float)) {
        return cpu_reverse_scan_typed(reinterpret_cast<float *>(ptr), n);
      }
      return cpu_reverse_scan_strided_typed<float>(ptr, n, 0, stride);
    case 2:
      if (stride == sizeof(uint32_t)) {
        return cpu_reverse_scan_typed(reinterpret_cast<uint32_t *>(ptr), n);
      }
      return cpu_reverse_scan_strided_typed<uint32_t>(ptr, n, 0, stride);
    case 3:
      if (stride == sizeof(uint64_t)) {
        return cpu_reverse_scan_typed(reinterpret_cast<uint64_t *>(ptr), n);
      }
      return cpu_reverse_scan_strided_typed<uint64_t>(ptr, n, 0, stride);
    case 4:
      if (stride == sizeof(int64_t)) {
        return cpu_reverse_scan_typed(reinterpret_cast<int64_t *>(ptr), n);
      }
      return cpu_reverse_scan_strided_typed<int64_t>(ptr, n, 0, stride);
    case 5:
      if (stride == sizeof(double)) {
        return cpu_reverse_scan_typed(reinterpret_cast<double *>(ptr), n);
      }
      return cpu_reverse_scan_strided_typed<double>(ptr, n, 0, stride);
    default:
      TI_ERROR(
          "CPU native dense field reverse scan received an unsupported value "
          "type.");
  }
}

std::size_t Program::cpu_inclusive_scan_dense_field_packed(SNode *data,
                                                           int value_type,
                                                           std::size_t n,
                                                           int lane_count) {
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native packed dense field scan is only available on CPU "
              "backends.");
  if (n <= 1) {
    return 0;
  }
  const std::size_t value_size = primitive_value_type_size(value_type);
  const std::size_t item_bytes = dense_field_packed_bytes(
      value_type, 1, lane_count, "CPU native packed dense field scan");
  auto *ptr = map_cpu_dense_field_packed(
      this, data, value_type, n, lane_count,
      "CPU native packed dense field scan");
  switch (value_type) {
    case 0:
      for (int lane = 0; lane < lane_count; ++lane) {
        cpu_scan_strided_typed<int32_t>(
            ptr, n, static_cast<std::size_t>(lane) * value_size, item_bytes);
      }
      return 0;
    case 1:
      for (int lane = 0; lane < lane_count; ++lane) {
        cpu_scan_strided_typed<float>(
            ptr, n, static_cast<std::size_t>(lane) * value_size, item_bytes);
      }
      return 0;
    case 2:
      for (int lane = 0; lane < lane_count; ++lane) {
        cpu_scan_strided_typed<uint32_t>(
            ptr, n, static_cast<std::size_t>(lane) * value_size, item_bytes);
      }
      return 0;
    case 3:
      for (int lane = 0; lane < lane_count; ++lane) {
        cpu_scan_strided_typed<uint64_t>(
            ptr, n, static_cast<std::size_t>(lane) * value_size, item_bytes);
      }
      return 0;
    case 4:
      for (int lane = 0; lane < lane_count; ++lane) {
        cpu_scan_strided_typed<int64_t>(
            ptr, n, static_cast<std::size_t>(lane) * value_size, item_bytes);
      }
      return 0;
    case 5:
      for (int lane = 0; lane < lane_count; ++lane) {
        cpu_scan_strided_typed<double>(
            ptr, n, static_cast<std::size_t>(lane) * value_size, item_bytes);
      }
      return 0;
    default:
      TI_ERROR(
          "CPU native packed dense field scan received an unsupported value "
          "type.");
  }
}

std::size_t Program::cpu_inclusive_reverse_scan_dense_field_packed(
    SNode *data,
    int value_type,
    std::size_t n,
    int lane_count) {
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native packed dense field reverse scan is only available "
              "on CPU backends.");
  if (n <= 1) {
    return 0;
  }
  const std::size_t value_size = primitive_value_type_size(value_type);
  const std::size_t item_bytes = dense_field_packed_bytes(
      value_type, 1, lane_count, "CPU native packed dense field reverse scan");
  auto *ptr = map_cpu_dense_field_packed(
      this, data, value_type, n, lane_count,
      "CPU native packed dense field reverse scan");
  switch (value_type) {
    case 0:
      for (int lane = 0; lane < lane_count; ++lane) {
        cpu_reverse_scan_strided_typed<int32_t>(
            ptr, n, static_cast<std::size_t>(lane) * value_size, item_bytes);
      }
      return 0;
    case 1:
      for (int lane = 0; lane < lane_count; ++lane) {
        cpu_reverse_scan_strided_typed<float>(
            ptr, n, static_cast<std::size_t>(lane) * value_size, item_bytes);
      }
      return 0;
    case 2:
      for (int lane = 0; lane < lane_count; ++lane) {
        cpu_reverse_scan_strided_typed<uint32_t>(
            ptr, n, static_cast<std::size_t>(lane) * value_size, item_bytes);
      }
      return 0;
    case 3:
      for (int lane = 0; lane < lane_count; ++lane) {
        cpu_reverse_scan_strided_typed<uint64_t>(
            ptr, n, static_cast<std::size_t>(lane) * value_size, item_bytes);
      }
      return 0;
    case 4:
      for (int lane = 0; lane < lane_count; ++lane) {
        cpu_reverse_scan_strided_typed<int64_t>(
            ptr, n, static_cast<std::size_t>(lane) * value_size, item_bytes);
      }
      return 0;
    case 5:
      for (int lane = 0; lane < lane_count; ++lane) {
        cpu_reverse_scan_strided_typed<double>(
            ptr, n, static_cast<std::size_t>(lane) * value_size, item_bytes);
      }
      return 0;
    default:
      TI_ERROR(
          "CPU native packed dense field reverse scan received an unsupported "
          "value type.");
  }
}

std::size_t Program::cpu_scan_workspace_bytes() const {
  return 0;
}

}  // namespace taichi::lang
