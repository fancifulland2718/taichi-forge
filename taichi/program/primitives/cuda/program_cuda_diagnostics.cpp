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

bool Program::cuda_device_check_count_available() const {
#ifdef TI_WITH_CUDA
  return compile_config().arch == Arch::cuda &&
         cuda::driver_check_count_available();
#else
  return false;
#endif
}

std::size_t Program::cuda_device_check_count_ndarray(Ndarray *values,
                                                  Ndarray *output,
                                                  int value_type,
                                                  int check_op,
                                                  int lower,
                                                  int upper) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA driver check_count is only available on CUDA.");
  TI_ERROR_IF(!values || !output,
              "CUDA driver check_count received a null ndarray.");
  TI_ERROR_IF(values->shape.size() != 1 || output->shape.size() != 1,
              "CUDA driver check_count expects 1D ndarrays.");
  TI_ERROR_IF(values->get_nelement() == 0,
              "CUDA driver check_count expects at least one input item.");
  TI_ERROR_IF(output->get_nelement() < 1,
              "CUDA driver check_count output must contain at least one item.");
  TI_ERROR_IF(output->get_element_size() != sizeof(int32_t),
              "CUDA driver check_count output must be i32.");
  const std::size_t expected_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(expected_size == 0,
              "CUDA driver check_count received an unsupported value type.");
  TI_ERROR_IF(values->get_element_size() != expected_size,
              "CUDA driver check_count dtype does not match value type.");
  TI_ERROR_IF(check_op < 0 || check_op > 5,
              "CUDA driver check_count received an unsupported check op.");
  TI_ERROR_IF(values->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA driver check_count currently supports at most INT_MAX items.");
#ifdef TI_WITH_CUDA
  void *values_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(values));
  void *output_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(output));
  void *stream = nullptr;
  return cuda::driver_check_count(
      values_ptr, output_ptr, static_cast<int>(values->get_nelement()),
      static_cast<cuda::CudaTransformValueType>(value_type), 0, expected_size,
      static_cast<cuda::CudaCheckOp>(check_op), lower, upper, stream);
#else
  TI_ERROR(
      "CUDA driver check_count requires building Taichi with TI_WITH_CUDA=ON.");
#endif
}

std::size_t Program::cuda_device_check_count_strided_ndarray(
    Ndarray *values,
    Ndarray *output,
    int value_type,
    std::size_t offset,
    std::size_t stride,
    int check_op,
    int lower,
    int upper) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA driver strided check_count is only available on CUDA.");
  TI_ERROR_IF(!values || !output,
              "CUDA driver strided check_count received a null ndarray.");
  TI_ERROR_IF(values->shape.size() != 1 || output->shape.size() != 1,
              "CUDA driver strided check_count expects 1D ndarrays.");
  TI_ERROR_IF(values->get_nelement() == 0,
              "CUDA driver strided check_count expects at least one input item.");
  TI_ERROR_IF(output->get_nelement() < 1,
              "CUDA driver strided check_count output must contain at least one "
              "item.");
  TI_ERROR_IF(output->get_element_size() != sizeof(int32_t),
              "CUDA driver strided check_count output must be i32.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CUDA driver strided check_count received an unsupported value "
              "type.");
  TI_ERROR_IF(check_op < 0 || check_op > 5,
              "CUDA driver strided check_count received an unsupported check op.");
  TI_ERROR_IF(stride < value_size || offset % value_size != 0 ||
                  stride % value_size != 0,
              "CUDA driver strided check_count received invalid offset/stride.");
  const std::size_t n = values->get_nelement();
  const std::size_t src_bytes = n * values->get_element_size();
  TI_ERROR_IF(src_bytes < value_size || offset > src_bytes - value_size ||
                  offset + (n - 1) * stride + value_size > src_bytes,
              "CUDA driver strided check_count source range is out of bounds.");
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA driver strided check_count currently supports at most "
              "INT_MAX items.");
#ifdef TI_WITH_CUDA
  void *values_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(values));
  void *output_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(output));
  void *stream = nullptr;
  return cuda::driver_check_count(
      values_ptr, output_ptr, static_cast<int>(n),
      static_cast<cuda::CudaTransformValueType>(value_type), offset, stride,
      static_cast<cuda::CudaCheckOp>(check_op), lower, upper, stream);
#else
  TI_ERROR(
      "CUDA driver strided check_count requires building Taichi with "
      "TI_WITH_CUDA=ON.");
#endif
}

std::size_t Program::cuda_device_check_count_dense_field(SNode *values,
                                                      Ndarray *output,
                                                      int value_type,
                                                      std::size_t n,
                                                      int check_op,
                                                      int lower,
                                                      int upper) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA driver dense field check_count is only available on CUDA.");
  TI_ERROR_IF(!values || !output,
              "CUDA driver dense field check_count received a null argument.");
  TI_ERROR_IF(n == 0,
              "CUDA driver dense field check_count expects at least one item.");
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA driver dense field check_count currently supports at most "
              "INT_MAX items.");
  TI_ERROR_IF(output->shape.size() != 1 || output->get_nelement() < 1 ||
                  output->get_element_size() != sizeof(int32_t),
              "CUDA driver dense field check_count output must be a non-empty "
              "i32 ndarray.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CUDA driver dense field check_count received an unsupported value "
              "type.");
  TI_ERROR_IF(check_op < 0 || check_op > 5,
              "CUDA driver dense field check_count received an unsupported check "
              "op.");
  const std::size_t stride = get_dense_field_stride(values, value_size);
  TI_ERROR_IF(stride < value_size,
              "CUDA driver dense field check_count received an invalid field "
              "stride.");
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
                             "CUDA driver dense field check_count");
  void *output_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(output));
  void *stream = nullptr;
  return cuda::driver_check_count(
      values_ptr, output_ptr, static_cast<int>(n),
      static_cast<cuda::CudaTransformValueType>(value_type), 0, stride,
      static_cast<cuda::CudaCheckOp>(check_op), lower, upper, stream);
#else
  TI_ERROR(
      "CUDA driver dense field check_count requires building Taichi with "
      "TI_WITH_CUDA=ON.");
#endif
}

void Program::cuda_device_check_count_clear_workspace() {
  // Driver diagnostics own no temporary allocation.
}

std::size_t Program::cuda_device_check_count_workspace_bytes() const {
  return 0;
}

bool Program::cuda_device_metric_reduce_available() const {
#ifdef TI_WITH_CUDA
  return compile_config().arch == Arch::cuda &&
         cuda::driver_metric_reduce_available();
#else
  return false;
#endif
}

bool Program::cuda_device_metric_reduce_value_type_available(
    int value_type) const {
#ifdef TI_WITH_CUDA
  return compile_config().arch == Arch::cuda &&
         (value_type == static_cast<int>(cuda::CudaTransformValueType::f32) ||
          value_type == static_cast<int>(cuda::CudaTransformValueType::f64));
#else
  return false;
#endif
}

std::size_t Program::cuda_device_metric_reduce_ndarray(Ndarray *values,
                                                    Ndarray *other,
                                                    Ndarray *output,
                                                    int value_type,
                                                    int metric_op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA driver metric_reduce is only available on CUDA.");
  TI_ERROR_IF(!values || !output,
              "CUDA driver metric_reduce received a null ndarray.");
  TI_ERROR_IF(values->shape.size() != 1 || output->shape.size() != 1,
              "CUDA driver metric_reduce expects 1D ndarrays.");
  TI_ERROR_IF(values->get_nelement() == 0,
              "CUDA driver metric_reduce expects at least one input item.");
  TI_ERROR_IF(output->get_nelement() < 1,
              "CUDA driver metric_reduce output must contain at least one item.");
  TI_ERROR_IF(metric_op < 0 || metric_op > 1,
              "CUDA driver metric_reduce received an unsupported metric op.");
  TI_ERROR_IF(metric_op == 1 && !other,
              "CUDA driver max_abs_delta received a null rhs ndarray.");
  if (other) {
    TI_ERROR_IF(other->shape.size() != 1,
                "CUDA driver metric_reduce rhs must be a 1D ndarray.");
    TI_ERROR_IF(other->get_nelement() != values->get_nelement(),
                "CUDA driver metric_reduce inputs must have the same length.");
  }
  const std::size_t expected_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(expected_size == 0,
              "CUDA driver metric_reduce received an unsupported value type.");
  TI_ERROR_IF(!cuda_device_metric_reduce_value_type_available(value_type),
              "CUDA driver metric_reduce currently supports only f32/f64.");
  TI_ERROR_IF(values->get_element_size() != expected_size ||
                  output->get_element_size() != expected_size ||
                  (other && other->get_element_size() != expected_size),
              "CUDA driver metric_reduce dtype does not match value type.");
  TI_ERROR_IF(values->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA driver metric_reduce currently supports at most INT_MAX "
              "items.");
#ifdef TI_WITH_CUDA
  void *values_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(values));
  void *other_ptr =
      other ? reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(other))
            : nullptr;
  void *output_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(output));
  void *stream = nullptr;
  return cuda::driver_metric_reduce(
      values_ptr, other_ptr, output_ptr,
      static_cast<int>(values->get_nelement()),
      static_cast<cuda::CudaTransformValueType>(value_type), 0, expected_size, 0,
      expected_size, static_cast<cuda::CudaMetricOp>(metric_op), stream);
#else
  TI_ERROR(
      "CUDA driver metric_reduce requires building Taichi with TI_WITH_CUDA=ON.");
#endif
}

std::size_t Program::cuda_device_metric_reduce_strided_ndarray(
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
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA driver strided metric_reduce is only available on CUDA.");
  TI_ERROR_IF(!values || !output,
              "CUDA driver strided metric_reduce received a null ndarray.");
  TI_ERROR_IF(values->shape.size() != 1 || output->shape.size() != 1,
              "CUDA driver strided metric_reduce expects 1D ndarrays.");
  TI_ERROR_IF(values->get_nelement() == 0,
              "CUDA driver strided metric_reduce expects at least one item.");
  TI_ERROR_IF(output->get_nelement() < 1,
              "CUDA driver strided metric_reduce output must contain at least "
              "one item.");
  TI_ERROR_IF(metric_op < 0 || metric_op > 1,
              "CUDA driver strided metric_reduce received an unsupported metric "
              "op.");
  TI_ERROR_IF(metric_op == 1 && !other,
              "CUDA driver strided max_abs_delta received a null rhs ndarray.");
  if (!other) {
    other = values;
    other_offset = values_offset;
    other_stride = values_stride;
  }
  TI_ERROR_IF(other->shape.size() != 1,
              "CUDA driver strided metric_reduce rhs must be a 1D ndarray.");
  TI_ERROR_IF(other->get_nelement() != values->get_nelement(),
              "CUDA driver strided metric_reduce inputs must have the same "
              "length.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CUDA driver strided metric_reduce received an unsupported value "
              "type.");
  TI_ERROR_IF(!cuda_device_metric_reduce_value_type_available(value_type),
              "CUDA driver strided metric_reduce currently supports only "
              "f32/f64.");
  TI_ERROR_IF(output->get_element_size() != value_size,
              "CUDA driver strided metric_reduce output dtype does not match "
              "value type.");
  auto check_range = [&](const char *role, Ndarray *arr, std::size_t offset,
                         std::size_t stride) {
    TI_ERROR_IF(stride < value_size || offset % value_size != 0 ||
                    stride % value_size != 0,
                "CUDA driver strided metric_reduce {} received invalid "
                "offset/stride.",
                role);
    const std::size_t bytes = arr->get_nelement() * arr->get_element_size();
    TI_ERROR_IF(bytes < value_size || offset > bytes - value_size ||
                    offset + (arr->get_nelement() - 1) * stride + value_size >
                        bytes,
                "CUDA driver strided metric_reduce {} range is out of bounds.",
                role);
  };
  check_range("source", values, values_offset, values_stride);
  check_range("rhs", other, other_offset, other_stride);
  const std::size_t n = values->get_nelement();
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA driver strided metric_reduce currently supports at most "
              "INT_MAX items.");
#ifdef TI_WITH_CUDA
  void *values_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(values));
  void *other_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(other));
  void *output_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(output));
  void *stream = nullptr;
  return cuda::driver_metric_reduce(
      values_ptr, other_ptr, output_ptr, static_cast<int>(n),
      static_cast<cuda::CudaTransformValueType>(value_type), values_offset,
      values_stride, other_offset, other_stride,
      static_cast<cuda::CudaMetricOp>(metric_op), stream);
#else
  TI_ERROR(
      "CUDA driver strided metric_reduce requires building Taichi with "
      "TI_WITH_CUDA=ON.");
#endif
}

std::size_t Program::cuda_device_metric_reduce_dense_field(SNode *values,
                                                        SNode *other,
                                                        Ndarray *output,
                                                        int value_type,
                                                        std::size_t n,
                                                        int metric_op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA driver dense field metric_reduce is only available on CUDA.");
  TI_ERROR_IF(!values || !output,
              "CUDA driver dense field metric_reduce received a null argument.");
  if (!other) {
    other = values;
  }
  TI_ERROR_IF(n == 0,
              "CUDA driver dense field metric_reduce expects at least one item.");
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA driver dense field metric_reduce currently supports at most "
              "INT_MAX items.");
  TI_ERROR_IF(output->shape.size() != 1 || output->get_nelement() < 1,
              "CUDA driver dense field metric_reduce output must be a non-empty "
              "ndarray.");
  TI_ERROR_IF(metric_op < 0 || metric_op > 1,
              "CUDA driver dense field metric_reduce received an unsupported "
              "metric op.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CUDA driver dense field metric_reduce received an unsupported "
              "value type.");
  TI_ERROR_IF(!cuda_device_metric_reduce_value_type_available(value_type),
              "CUDA driver dense field metric_reduce currently supports only "
              "f32/f64.");
  TI_ERROR_IF(output->get_element_size() != value_size,
              "CUDA driver dense field metric_reduce output dtype does not match "
              "value type.");
  const std::size_t values_stride = get_dense_field_stride(values, value_size);
  const std::size_t other_stride = get_dense_field_stride(other, value_size);
  TI_ERROR_IF(values_stride < value_size || other_stride < value_size,
              "CUDA driver dense field metric_reduce received an invalid field "
              "stride.");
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
                             "CUDA driver dense field metric_reduce");
  void *other_ptr = raw_ptr(get_dense_field_device_ptr(other),
                            "CUDA driver dense field metric_reduce");
  void *output_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(output));
  void *stream = nullptr;
  return cuda::driver_metric_reduce(
      values_ptr, other_ptr, output_ptr, static_cast<int>(n),
      static_cast<cuda::CudaTransformValueType>(value_type), 0, values_stride, 0,
      other_stride, static_cast<cuda::CudaMetricOp>(metric_op), stream);
#else
  TI_ERROR(
      "CUDA driver dense field metric_reduce requires building Taichi with "
      "TI_WITH_CUDA=ON.");
#endif
}

std::size_t Program::cuda_device_metric_reduce_dense_field_strided_ndarray(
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
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA driver mixed metric_reduce is only available on CUDA.");
  TI_ERROR_IF(!field || !array || !output,
              "CUDA driver mixed metric_reduce received a null argument.");
  TI_ERROR_IF(n == 0,
              "CUDA driver mixed metric_reduce expects at least one item.");
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA driver mixed metric_reduce currently supports at most "
              "INT_MAX items.");
  TI_ERROR_IF(array->shape.size() != 1 || output->shape.size() != 1,
              "CUDA driver mixed metric_reduce expects 1D ndarrays.");
  TI_ERROR_IF(array->get_nelement() != n,
              "CUDA driver mixed metric_reduce inputs must have the same length.");
  TI_ERROR_IF(output->get_nelement() < 1,
              "CUDA driver mixed metric_reduce output must be a non-empty "
              "ndarray.");
  TI_ERROR_IF(metric_op < 0 || metric_op > 1,
              "CUDA driver mixed metric_reduce received an unsupported metric "
              "op.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CUDA driver mixed metric_reduce received an unsupported value "
              "type.");
  TI_ERROR_IF(!cuda_device_metric_reduce_value_type_available(value_type),
              "CUDA driver mixed metric_reduce currently supports only f32/f64.");
  TI_ERROR_IF(output->get_element_size() != value_size,
              "CUDA driver mixed metric_reduce output dtype does not match value "
              "type.");
  const std::size_t array_bytes =
      array->get_nelement() * array->get_element_size();
  TI_ERROR_IF(array_stride < value_size || array_offset % value_size != 0 ||
                  array_stride % value_size != 0 || array_bytes < value_size ||
                  array_offset > array_bytes - value_size ||
                  array_offset + (n - 1) * array_stride + value_size >
                      array_bytes,
              "CUDA driver mixed metric_reduce ndarray range is out of bounds.");
  const std::size_t field_stride = get_dense_field_stride(field, value_size);
  TI_ERROR_IF(field_stride < value_size,
              "CUDA driver mixed metric_reduce received an invalid field stride.");
#ifdef TI_WITH_CUDA
  auto raw_field_ptr = [this](DevicePtr ptr, const char *op_name) {
    TI_ERROR_IF(!ptr.device, "{} received a null dense field device.",
                op_name);
    DeviceAllocation alloc{ptr.device, ptr.alloc_id};
    auto *base = program_impl_->get_device_alloc_info_ptr(alloc);
    TI_ERROR_IF(!base, "{} received a null dense field data pointer.",
                op_name);
    return static_cast<void *>(reinterpret_cast<uint8_t *>(base) + ptr.offset);
  };
  void *field_ptr = raw_field_ptr(get_dense_field_device_ptr(field),
                                  "CUDA driver mixed metric_reduce");
  void *array_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(array));
  void *output_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(output));
  void *stream = nullptr;
  if (field_is_values) {
    return cuda::driver_metric_reduce(
        field_ptr, array_ptr, output_ptr, static_cast<int>(n),
        static_cast<cuda::CudaTransformValueType>(value_type), 0, field_stride,
        array_offset, array_stride, static_cast<cuda::CudaMetricOp>(metric_op),
        stream);
  }
  return cuda::driver_metric_reduce(
      array_ptr, field_ptr, output_ptr, static_cast<int>(n),
      static_cast<cuda::CudaTransformValueType>(value_type), array_offset,
      array_stride, 0, field_stride,
      static_cast<cuda::CudaMetricOp>(metric_op), stream);
#else
  TI_ERROR(
      "CUDA driver mixed metric_reduce requires building Taichi with "
      "TI_WITH_CUDA=ON.");
#endif
}

void Program::cuda_device_metric_reduce_clear_workspace() {
  // Driver diagnostics own no temporary allocation.
}

std::size_t Program::cuda_device_metric_reduce_workspace_bytes() const {
  return 0;
}


bool Program::cuda_cub_check_count_available() const {
#ifdef TI_WITH_CUDA
  return compile_config().arch == Arch::cuda &&
         cuda::cub_check_count_available();
#else
  return false;
#endif
}

std::size_t Program::cuda_cub_check_count_ndarray(Ndarray *values,
                                                  Ndarray *output,
                                                  int value_type,
                                                  int check_op,
                                                  int lower,
                                                  int upper) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA CUB check_count is only available on CUDA.");
  TI_ERROR_IF(!values || !output,
              "CUDA CUB check_count received a null ndarray.");
  TI_ERROR_IF(values->shape.size() != 1 || output->shape.size() != 1,
              "CUDA CUB check_count expects 1D ndarrays.");
  TI_ERROR_IF(values->get_nelement() == 0,
              "CUDA CUB check_count expects at least one input item.");
  TI_ERROR_IF(output->get_nelement() < 1,
              "CUDA CUB check_count output must contain at least one item.");
  TI_ERROR_IF(output->get_element_size() != sizeof(int32_t),
              "CUDA CUB check_count output must be i32.");
  const std::size_t expected_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(expected_size == 0,
              "CUDA CUB check_count received an unsupported value type.");
  TI_ERROR_IF(values->get_element_size() != expected_size,
              "CUDA CUB check_count dtype does not match value type.");
  TI_ERROR_IF(check_op < 0 || check_op > 5,
              "CUDA CUB check_count received an unsupported check op.");
  TI_ERROR_IF(values->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA CUB check_count currently supports at most INT_MAX items.");
#ifdef TI_WITH_CUDA
  void *values_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(values));
  void *output_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(output));
  void *stream = nullptr;
  return cuda::cub_check_count(
      values_ptr, output_ptr, static_cast<int>(values->get_nelement()),
      static_cast<cuda::CubReduceValueType>(value_type),
      static_cast<cuda::CudaCheckOp>(check_op), lower, upper, stream,
      &primitive_workspace_arena_);
#else
  TI_ERROR(
      "CUDA CUB check_count requires building Taichi with TI_WITH_CUDA=ON.");
#endif
}

std::size_t Program::cuda_cub_check_count_strided_ndarray(
    Ndarray *values,
    Ndarray *output,
    int value_type,
    std::size_t offset,
    std::size_t stride,
    int check_op,
    int lower,
    int upper) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA CUB strided check_count is only available on CUDA.");
  TI_ERROR_IF(!values || !output,
              "CUDA CUB strided check_count received a null ndarray.");
  TI_ERROR_IF(values->shape.size() != 1 || output->shape.size() != 1,
              "CUDA CUB strided check_count expects 1D ndarrays.");
  TI_ERROR_IF(values->get_nelement() == 0,
              "CUDA CUB strided check_count expects at least one input item.");
  TI_ERROR_IF(output->get_nelement() < 1,
              "CUDA CUB strided check_count output must contain at least one "
              "item.");
  TI_ERROR_IF(output->get_element_size() != sizeof(int32_t),
              "CUDA CUB strided check_count output must be i32.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CUDA CUB strided check_count received an unsupported value "
              "type.");
  TI_ERROR_IF(check_op < 0 || check_op > 5,
              "CUDA CUB strided check_count received an unsupported check op.");
  TI_ERROR_IF(stride < value_size || offset % value_size != 0 ||
                  stride % value_size != 0,
              "CUDA CUB strided check_count received invalid offset/stride.");
  const std::size_t n = values->get_nelement();
  const std::size_t src_bytes = n * values->get_element_size();
  TI_ERROR_IF(src_bytes < value_size || offset > src_bytes - value_size ||
                  offset + (n - 1) * stride + value_size > src_bytes,
              "CUDA CUB strided check_count source range is out of bounds.");
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA CUB strided check_count currently supports at most "
              "INT_MAX items.");
#ifdef TI_WITH_CUDA
  void *values_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(values));
  void *output_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(output));
  void *stream = nullptr;
  return cuda::cub_check_count_strided(
      values_ptr, output_ptr, static_cast<int>(n),
      static_cast<cuda::CubReduceValueType>(value_type), offset, stride,
      static_cast<cuda::CudaCheckOp>(check_op), lower, upper, stream,
      &primitive_workspace_arena_);
#else
  TI_ERROR(
      "CUDA CUB strided check_count requires building Taichi with "
      "TI_WITH_CUDA=ON.");
#endif
}

std::size_t Program::cuda_cub_check_count_dense_field(SNode *values,
                                                      Ndarray *output,
                                                      int value_type,
                                                      std::size_t n,
                                                      int check_op,
                                                      int lower,
                                                      int upper) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA CUB dense field check_count is only available on CUDA.");
  TI_ERROR_IF(!values || !output,
              "CUDA CUB dense field check_count received a null argument.");
  TI_ERROR_IF(n == 0,
              "CUDA CUB dense field check_count expects at least one item.");
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA CUB dense field check_count currently supports at most "
              "INT_MAX items.");
  TI_ERROR_IF(output->shape.size() != 1 || output->get_nelement() < 1 ||
                  output->get_element_size() != sizeof(int32_t),
              "CUDA CUB dense field check_count output must be a non-empty "
              "i32 ndarray.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CUDA CUB dense field check_count received an unsupported value "
              "type.");
  TI_ERROR_IF(check_op < 0 || check_op > 5,
              "CUDA CUB dense field check_count received an unsupported check "
              "op.");
  const std::size_t stride = get_dense_field_stride(values, value_size);
  TI_ERROR_IF(stride < value_size,
              "CUDA CUB dense field check_count received an invalid field "
              "stride.");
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
                             "CUDA CUB dense field check_count");
  void *output_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(output));
  void *stream = nullptr;
  return cuda::cub_check_count_strided(
      values_ptr, output_ptr, static_cast<int>(n),
      static_cast<cuda::CubReduceValueType>(value_type), 0, stride,
      static_cast<cuda::CudaCheckOp>(check_op), lower, upper, stream,
      &primitive_workspace_arena_);
#else
  TI_ERROR(
      "CUDA CUB dense field check_count requires building Taichi with "
      "TI_WITH_CUDA=ON.");
#endif
}

void Program::cuda_cub_check_count_clear_workspace() {
#ifdef TI_WITH_CUDA
  if (compile_config().arch == Arch::cuda) {
    clear_primitive_workspaces_for(PrimitiveWorkspaceBackend::cuda,
                                   PrimitiveWorkspaceFamily::check);
  }
#endif
}

std::size_t Program::cuda_cub_check_count_workspace_bytes() const {
#ifdef TI_WITH_CUDA
  if (compile_config().arch == Arch::cuda) {
    return cuda::cub_check_count_cached_bytes(
        const_cast<PrimitiveWorkspaceArena *>(&primitive_workspace_arena_));
  }
#endif
  return 0;
}

bool Program::cuda_cub_metric_reduce_available() const {
#ifdef TI_WITH_CUDA
  return compile_config().arch == Arch::cuda &&
         cuda::cub_metric_reduce_available();
#else
  return false;
#endif
}

bool Program::cuda_cub_metric_reduce_value_type_available(
    int value_type) const {
#ifdef TI_WITH_CUDA
  return cuda::cub_metric_reduce_value_type_available(
      static_cast<cuda::CubReduceValueType>(value_type));
#else
  return false;
#endif
}

std::size_t Program::cuda_cub_metric_reduce_ndarray(Ndarray *values,
                                                    Ndarray *other,
                                                    Ndarray *output,
                                                    int value_type,
                                                    int metric_op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA CUB metric_reduce is only available on CUDA.");
  TI_ERROR_IF(!values || !output,
              "CUDA CUB metric_reduce received a null ndarray.");
  TI_ERROR_IF(values->shape.size() != 1 || output->shape.size() != 1,
              "CUDA CUB metric_reduce expects 1D ndarrays.");
  TI_ERROR_IF(values->get_nelement() == 0,
              "CUDA CUB metric_reduce expects at least one input item.");
  TI_ERROR_IF(output->get_nelement() < 1,
              "CUDA CUB metric_reduce output must contain at least one item.");
  TI_ERROR_IF(metric_op < 0 || metric_op > 1,
              "CUDA CUB metric_reduce received an unsupported metric op.");
  TI_ERROR_IF(metric_op == 1 && !other,
              "CUDA CUB max_abs_delta received a null rhs ndarray.");
  if (other) {
    TI_ERROR_IF(other->shape.size() != 1,
                "CUDA CUB metric_reduce rhs must be a 1D ndarray.");
    TI_ERROR_IF(other->get_nelement() != values->get_nelement(),
                "CUDA CUB metric_reduce inputs must have the same length.");
  }
  const std::size_t expected_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(expected_size == 0,
              "CUDA CUB metric_reduce received an unsupported value type.");
  TI_ERROR_IF(!cuda_cub_metric_reduce_value_type_available(value_type),
              "CUDA CUB metric_reduce currently supports only f32/f64.");
  TI_ERROR_IF(values->get_element_size() != expected_size ||
                  output->get_element_size() != expected_size ||
                  (other && other->get_element_size() != expected_size),
              "CUDA CUB metric_reduce dtype does not match value type.");
  TI_ERROR_IF(values->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA CUB metric_reduce currently supports at most INT_MAX "
              "items.");
#ifdef TI_WITH_CUDA
  void *values_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(values));
  void *other_ptr =
      other ? reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(other))
            : nullptr;
  void *output_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(output));
  void *stream = nullptr;
  return cuda::cub_metric_reduce(
      values_ptr, other_ptr, output_ptr,
      static_cast<int>(values->get_nelement()),
      static_cast<cuda::CubReduceValueType>(value_type),
      static_cast<cuda::CudaMetricOp>(metric_op), stream,
      &primitive_workspace_arena_);
#else
  TI_ERROR(
      "CUDA CUB metric_reduce requires building Taichi with TI_WITH_CUDA=ON.");
#endif
}

std::size_t Program::cuda_cub_metric_reduce_strided_ndarray(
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
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA CUB strided metric_reduce is only available on CUDA.");
  TI_ERROR_IF(!values || !output,
              "CUDA CUB strided metric_reduce received a null ndarray.");
  TI_ERROR_IF(values->shape.size() != 1 || output->shape.size() != 1,
              "CUDA CUB strided metric_reduce expects 1D ndarrays.");
  TI_ERROR_IF(values->get_nelement() == 0,
              "CUDA CUB strided metric_reduce expects at least one item.");
  TI_ERROR_IF(output->get_nelement() < 1,
              "CUDA CUB strided metric_reduce output must contain at least "
              "one item.");
  TI_ERROR_IF(metric_op < 0 || metric_op > 1,
              "CUDA CUB strided metric_reduce received an unsupported metric "
              "op.");
  TI_ERROR_IF(metric_op == 1 && !other,
              "CUDA CUB strided max_abs_delta received a null rhs ndarray.");
  if (!other) {
    other = values;
    other_offset = values_offset;
    other_stride = values_stride;
  }
  TI_ERROR_IF(other->shape.size() != 1,
              "CUDA CUB strided metric_reduce rhs must be a 1D ndarray.");
  TI_ERROR_IF(other->get_nelement() != values->get_nelement(),
              "CUDA CUB strided metric_reduce inputs must have the same "
              "length.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CUDA CUB strided metric_reduce received an unsupported value "
              "type.");
  TI_ERROR_IF(!cuda_cub_metric_reduce_value_type_available(value_type),
              "CUDA CUB strided metric_reduce currently supports only "
              "f32/f64.");
  TI_ERROR_IF(output->get_element_size() != value_size,
              "CUDA CUB strided metric_reduce output dtype does not match "
              "value type.");
  auto check_range = [&](const char *role, Ndarray *arr, std::size_t offset,
                         std::size_t stride) {
    TI_ERROR_IF(stride < value_size || offset % value_size != 0 ||
                    stride % value_size != 0,
                "CUDA CUB strided metric_reduce {} received invalid "
                "offset/stride.",
                role);
    const std::size_t bytes = arr->get_nelement() * arr->get_element_size();
    TI_ERROR_IF(bytes < value_size || offset > bytes - value_size ||
                    offset + (arr->get_nelement() - 1) * stride + value_size >
                        bytes,
                "CUDA CUB strided metric_reduce {} range is out of bounds.",
                role);
  };
  check_range("source", values, values_offset, values_stride);
  check_range("rhs", other, other_offset, other_stride);
  const std::size_t n = values->get_nelement();
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA CUB strided metric_reduce currently supports at most "
              "INT_MAX items.");
#ifdef TI_WITH_CUDA
  void *values_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(values));
  void *other_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(other));
  void *output_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(output));
  void *stream = nullptr;
  return cuda::cub_metric_reduce_strided(
      values_ptr, other_ptr, output_ptr, static_cast<int>(n),
      static_cast<cuda::CubReduceValueType>(value_type), values_offset,
      values_stride, other_offset, other_stride,
      static_cast<cuda::CudaMetricOp>(metric_op), stream,
      &primitive_workspace_arena_);
#else
  TI_ERROR(
      "CUDA CUB strided metric_reduce requires building Taichi with "
      "TI_WITH_CUDA=ON.");
#endif
}

std::size_t Program::cuda_cub_metric_reduce_dense_field(SNode *values,
                                                        SNode *other,
                                                        Ndarray *output,
                                                        int value_type,
                                                        std::size_t n,
                                                        int metric_op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA CUB dense field metric_reduce is only available on CUDA.");
  TI_ERROR_IF(!values || !output,
              "CUDA CUB dense field metric_reduce received a null argument.");
  if (!other) {
    other = values;
  }
  TI_ERROR_IF(n == 0,
              "CUDA CUB dense field metric_reduce expects at least one item.");
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA CUB dense field metric_reduce currently supports at most "
              "INT_MAX items.");
  TI_ERROR_IF(output->shape.size() != 1 || output->get_nelement() < 1,
              "CUDA CUB dense field metric_reduce output must be a non-empty "
              "ndarray.");
  TI_ERROR_IF(metric_op < 0 || metric_op > 1,
              "CUDA CUB dense field metric_reduce received an unsupported "
              "metric op.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CUDA CUB dense field metric_reduce received an unsupported "
              "value type.");
  TI_ERROR_IF(!cuda_cub_metric_reduce_value_type_available(value_type),
              "CUDA CUB dense field metric_reduce currently supports only "
              "f32/f64.");
  TI_ERROR_IF(output->get_element_size() != value_size,
              "CUDA CUB dense field metric_reduce output dtype does not match "
              "value type.");
  const std::size_t values_stride = get_dense_field_stride(values, value_size);
  const std::size_t other_stride = get_dense_field_stride(other, value_size);
  TI_ERROR_IF(values_stride < value_size || other_stride < value_size,
              "CUDA CUB dense field metric_reduce received an invalid field "
              "stride.");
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
                             "CUDA CUB dense field metric_reduce");
  void *other_ptr = raw_ptr(get_dense_field_device_ptr(other),
                            "CUDA CUB dense field metric_reduce");
  void *output_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(output));
  void *stream = nullptr;
  return cuda::cub_metric_reduce_strided(
      values_ptr, other_ptr, output_ptr, static_cast<int>(n),
      static_cast<cuda::CubReduceValueType>(value_type), 0, values_stride, 0,
      other_stride, static_cast<cuda::CudaMetricOp>(metric_op), stream,
      &primitive_workspace_arena_);
#else
  TI_ERROR(
      "CUDA CUB dense field metric_reduce requires building Taichi with "
      "TI_WITH_CUDA=ON.");
#endif
}

std::size_t Program::cuda_cub_metric_reduce_dense_field_strided_ndarray(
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
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA CUB mixed metric_reduce is only available on CUDA.");
  TI_ERROR_IF(!field || !array || !output,
              "CUDA CUB mixed metric_reduce received a null argument.");
  TI_ERROR_IF(n == 0,
              "CUDA CUB mixed metric_reduce expects at least one item.");
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA CUB mixed metric_reduce currently supports at most "
              "INT_MAX items.");
  TI_ERROR_IF(array->shape.size() != 1 || output->shape.size() != 1,
              "CUDA CUB mixed metric_reduce expects 1D ndarrays.");
  TI_ERROR_IF(array->get_nelement() != n,
              "CUDA CUB mixed metric_reduce inputs must have the same length.");
  TI_ERROR_IF(output->get_nelement() < 1,
              "CUDA CUB mixed metric_reduce output must be a non-empty "
              "ndarray.");
  TI_ERROR_IF(metric_op < 0 || metric_op > 1,
              "CUDA CUB mixed metric_reduce received an unsupported metric "
              "op.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CUDA CUB mixed metric_reduce received an unsupported value "
              "type.");
  TI_ERROR_IF(!cuda_cub_metric_reduce_value_type_available(value_type),
              "CUDA CUB mixed metric_reduce currently supports only f32/f64.");
  TI_ERROR_IF(output->get_element_size() != value_size,
              "CUDA CUB mixed metric_reduce output dtype does not match value "
              "type.");
  const std::size_t array_bytes =
      array->get_nelement() * array->get_element_size();
  TI_ERROR_IF(array_stride < value_size || array_offset % value_size != 0 ||
                  array_stride % value_size != 0 || array_bytes < value_size ||
                  array_offset > array_bytes - value_size ||
                  array_offset + (n - 1) * array_stride + value_size >
                      array_bytes,
              "CUDA CUB mixed metric_reduce ndarray range is out of bounds.");
  const std::size_t field_stride = get_dense_field_stride(field, value_size);
  TI_ERROR_IF(field_stride < value_size,
              "CUDA CUB mixed metric_reduce received an invalid field stride.");
#ifdef TI_WITH_CUDA
  auto raw_field_ptr = [this](DevicePtr ptr, const char *op_name) {
    TI_ERROR_IF(!ptr.device, "{} received a null dense field device.",
                op_name);
    DeviceAllocation alloc{ptr.device, ptr.alloc_id};
    auto *base = program_impl_->get_device_alloc_info_ptr(alloc);
    TI_ERROR_IF(!base, "{} received a null dense field data pointer.",
                op_name);
    return static_cast<void *>(reinterpret_cast<uint8_t *>(base) + ptr.offset);
  };
  void *field_ptr = raw_field_ptr(get_dense_field_device_ptr(field),
                                  "CUDA CUB mixed metric_reduce");
  void *array_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(array));
  void *output_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(output));
  void *stream = nullptr;
  if (field_is_values) {
    return cuda::cub_metric_reduce_strided(
        field_ptr, array_ptr, output_ptr, static_cast<int>(n),
        static_cast<cuda::CubReduceValueType>(value_type), 0, field_stride,
        array_offset, array_stride, static_cast<cuda::CudaMetricOp>(metric_op),
        stream, &primitive_workspace_arena_);
  }
  return cuda::cub_metric_reduce_strided(
      array_ptr, field_ptr, output_ptr, static_cast<int>(n),
      static_cast<cuda::CubReduceValueType>(value_type), array_offset,
      array_stride, 0, field_stride,
      static_cast<cuda::CudaMetricOp>(metric_op), stream,
      &primitive_workspace_arena_);
#else
  TI_ERROR(
      "CUDA CUB mixed metric_reduce requires building Taichi with "
      "TI_WITH_CUDA=ON.");
#endif
}

void Program::cuda_cub_metric_reduce_clear_workspace() {
#ifdef TI_WITH_CUDA
  if (compile_config().arch == Arch::cuda) {
    clear_primitive_workspaces_for(PrimitiveWorkspaceBackend::cuda,
                                   PrimitiveWorkspaceFamily::metric);
  }
#endif
}

std::size_t Program::cuda_cub_metric_reduce_workspace_bytes() const {
#ifdef TI_WITH_CUDA
  if (compile_config().arch == Arch::cuda) {
    return cuda::cub_metric_reduce_cached_bytes(
        const_cast<PrimitiveWorkspaceArena *>(&primitive_workspace_arena_));
  }
#endif
  return 0;
}

}  // namespace taichi::lang
