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

bool Program::cuda_device_reduce_available() const {
#ifdef TI_WITH_CUDA
  return compile_config().arch == Arch::cuda &&
         cuda::driver_hierarchical_available();
#else
  return false;
#endif
}

std::size_t Program::cuda_device_reduce_ndarray(Ndarray *values,
                                                Ndarray *output,
                                                int value_type,
                                                int op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA Driver reduce is only available on CUDA.");
  TI_ERROR_IF(!values || !output,
              "CUDA Driver reduce received a null ndarray.");
  TI_ERROR_IF(values->shape.size() != 1 || output->shape.size() != 1,
              "CUDA Driver reduce currently expects 1D ndarrays.");
  TI_ERROR_IF(values->get_nelement() == 0 || output->get_nelement() == 0,
              "CUDA Driver reduce requires non-empty input/output.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0 || values->get_element_size() != value_size ||
                  output->get_element_size() != value_size,
              "CUDA Driver reduce received mismatched dtypes.");
  TI_ERROR_IF(op < 0 || op > 2,
              "CUDA Driver reduce received an unsupported operation.");
  TI_ERROR_IF(values->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA Driver reduce supports at most INT_MAX items.");
#ifdef TI_WITH_CUDA
  auto *values_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(values));
  auto *output_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(output));
  return cuda::driver_reduce_strided(
      values_ptr, output_ptr, static_cast<int>(values->get_nelement()),
      static_cast<cuda::CudaTransformValueType>(value_type), 0, value_size, 0,
      value_size, static_cast<cuda::CudaHierarchicalReduceOp>(op), nullptr,
      &primitive_workspace_arena_);
#else
  TI_NOT_IMPLEMENTED;
#endif
}

std::size_t Program::cuda_device_reduce_member_ndarray(
    Ndarray *values,
    Ndarray *output,
    int value_type,
    std::size_t offset,
    std::size_t stride,
    int op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA Driver strided reduce is only available on CUDA.");
  check_reduce_member_request("CUDA Driver", values, output, value_type,
                              offset, stride, op);
  TI_ERROR_IF(values->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA Driver strided reduce supports at most INT_MAX items.");
#ifdef TI_WITH_CUDA
  auto *values_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(values));
  auto *output_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(output));
  return cuda::driver_reduce_strided(
      values_ptr, output_ptr, static_cast<int>(values->get_nelement()),
      static_cast<cuda::CudaTransformValueType>(value_type), offset, stride, 0,
      output->get_element_size(),
      static_cast<cuda::CudaHierarchicalReduceOp>(op), nullptr,
      &primitive_workspace_arena_);
#else
  TI_NOT_IMPLEMENTED;
#endif
}

std::size_t Program::cuda_device_reduce_strided_ndarray(
    Ndarray *values,
    Ndarray *output,
    int value_type,
    std::size_t values_offset,
    std::size_t values_stride,
    std::size_t output_offset,
    std::size_t output_stride,
    int op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA Driver strided reduce is only available on CUDA.");
  check_reduce_strided_request("CUDA Driver", values, output, value_type,
                               values_offset, values_stride, output_offset,
                               output_stride, op);
  TI_ERROR_IF(values->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA Driver strided reduce supports at most INT_MAX items.");
#ifdef TI_WITH_CUDA
  auto *values_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(values));
  auto *output_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(output));
  return cuda::driver_reduce_strided(
      values_ptr, output_ptr, static_cast<int>(values->get_nelement()),
      static_cast<cuda::CudaTransformValueType>(value_type), values_offset,
      values_stride, output_offset, output_stride,
      static_cast<cuda::CudaHierarchicalReduceOp>(op), nullptr,
      &primitive_workspace_arena_);
#else
  TI_NOT_IMPLEMENTED;
#endif
}

std::size_t Program::cuda_device_reduce_dense_field(SNode *values,
                                                    SNode *output,
                                                    int value_type,
                                                    std::size_t n,
                                                    int op) {
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA Driver dense field reduce is only available on CUDA.");
  TI_ERROR_IF(!values || !output,
              "CUDA Driver dense field reduce received a null field.");
  TI_ERROR_IF(n == 0 ||
                  n > static_cast<std::size_t>(
                          std::numeric_limits<int>::max()),
              "CUDA Driver dense field reduce requires 1..INT_MAX items.");
  TI_ERROR_IF(op < 0 || op > 2,
              "CUDA Driver dense field reduce received an unsupported op.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CUDA Driver dense field reduce received an unsupported type.");
  const std::size_t values_stride =
      get_dense_field_stride(values, value_size);
  const std::size_t output_stride =
      get_dense_field_stride(output, value_size);
  TI_ERROR_IF(values_stride < value_size || output_stride < value_size,
              "CUDA Driver dense field reduce received an invalid stride.");
#ifdef TI_WITH_CUDA
  auto raw_ptr = [this](DevicePtr ptr, const char *op_name) {
    TI_ERROR_IF(!ptr.device, "{} received a null dense field device.", op_name);
    DeviceAllocation allocation{ptr.device, ptr.alloc_id};
    auto *base = program_impl_->get_device_alloc_info_ptr(allocation);
    TI_ERROR_IF(!base, "{} received a null dense field data pointer.",
                op_name);
    return static_cast<void *>(reinterpret_cast<std::uint8_t *>(base) +
                               ptr.offset);
  };
  void *values_ptr = raw_ptr(get_dense_field_device_ptr(values),
                             "CUDA Driver dense field reduce");
  void *output_ptr = raw_ptr(get_dense_field_device_ptr(output),
                             "CUDA Driver dense field reduce");
  return cuda::driver_reduce_strided(
      values_ptr, output_ptr, static_cast<int>(n),
      static_cast<cuda::CudaTransformValueType>(value_type), 0, values_stride,
      0, output_stride, static_cast<cuda::CudaHierarchicalReduceOp>(op),
      nullptr, &primitive_workspace_arena_);
#else
  TI_NOT_IMPLEMENTED;
#endif
}

std::size_t Program::cuda_device_reduce_dense_field_packed(
    SNode *values,
    SNode *output,
    int value_type,
    std::size_t n,
    int lane_count,
    int op) {
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA Driver packed dense field reduce is only available on "
              "CUDA.");
  TI_ERROR_IF(!values || !output,
              "CUDA Driver packed reduce received a null field.");
  TI_ERROR_IF(n == 0 ||
                  n > static_cast<std::size_t>(
                          std::numeric_limits<int>::max()),
              "CUDA Driver packed reduce requires 1..INT_MAX items.");
  TI_ERROR_IF(op < 0 || op > 2,
              "CUDA Driver packed reduce received an unsupported op.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  const std::size_t item_bytes = dense_field_packed_bytes(
      value_type, 1, lane_count, "CUDA Driver packed dense field reduce");
  check_dense_field_packed_stride(this, values, value_type, lane_count,
                                  "CUDA Driver packed dense field reduce");
  check_dense_field_packed_stride(this, output, value_type, lane_count,
                                  "CUDA Driver packed dense field reduce");
#ifdef TI_WITH_CUDA
  auto raw_ptr = [this](DevicePtr ptr, const char *op_name) {
    TI_ERROR_IF(!ptr.device, "{} received a null dense field device.", op_name);
    DeviceAllocation allocation{ptr.device, ptr.alloc_id};
    auto *base = program_impl_->get_device_alloc_info_ptr(allocation);
    TI_ERROR_IF(!base, "{} received a null dense field data pointer.",
                op_name);
    return reinterpret_cast<std::uint8_t *>(base) + ptr.offset;
  };
  auto *values_ptr = raw_ptr(get_dense_field_device_ptr(values),
                             "CUDA Driver packed dense field reduce");
  auto *output_ptr = raw_ptr(get_dense_field_device_ptr(output),
                             "CUDA Driver packed dense field reduce");
  std::size_t workspace_bytes = 0;
  for (int lane = 0; lane < lane_count; ++lane) {
    const std::size_t lane_offset =
        static_cast<std::size_t>(lane) * value_size;
    workspace_bytes = std::max(
        workspace_bytes,
        cuda::driver_reduce_strided(
            values_ptr, output_ptr, static_cast<int>(n),
            static_cast<cuda::CudaTransformValueType>(value_type), lane_offset,
            item_bytes, lane_offset, item_bytes,
            static_cast<cuda::CudaHierarchicalReduceOp>(op), nullptr,
            &primitive_workspace_arena_));
  }
  return workspace_bytes;
#else
  TI_NOT_IMPLEMENTED;
#endif
}

void Program::cuda_device_reduce_clear_workspace() {
#ifdef TI_WITH_CUDA
  if (compile_config().arch == Arch::cuda) {
    clear_primitive_workspaces_for(PrimitiveWorkspaceBackend::cuda,
                                   PrimitiveWorkspaceFamily::reduce);
  }
#endif
}

std::size_t Program::cuda_device_reduce_workspace_bytes() const {
#ifdef TI_WITH_CUDA
  if (compile_config().arch == Arch::cuda) {
    return static_cast<std::size_t>(
        primitive_workspace_arena_
            .snapshot(PrimitiveWorkspaceBackend::cuda,
                      PrimitiveWorkspaceFamily::reduce)
            .reserved_bytes);
  }
#endif
  return 0;
}

bool Program::cuda_cub_reduce_available() const {
#ifdef TI_WITH_CUDA
  return compile_config().arch == Arch::cuda && cuda::cub_reduce_available();
#else
  return false;
#endif
}

std::size_t Program::cuda_cub_reduce_ndarray(Ndarray *values,
                                             Ndarray *output,
                                             int value_type,
                                             int op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA CUB reduce is only available on CUDA.");
  TI_ERROR_IF(!values || !output,
              "CUDA CUB reduce received a null ndarray.");
  TI_ERROR_IF(values->shape.size() != 1 || output->shape.size() != 1,
              "CUDA CUB reduce currently expects 1D ndarrays.");
  TI_ERROR_IF(values->get_nelement() == 0,
              "CUDA CUB reduce expects at least one input item.");
  TI_ERROR_IF(output->get_nelement() < 1,
              "CUDA CUB reduce output ndarray must have at least one item.");
  TI_ERROR_IF(values->get_element_size() != output->get_element_size(),
              "CUDA CUB reduce expects matching input/output element sizes.");
  const std::size_t expected_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(expected_size == 0,
              "CUDA CUB reduce received an unsupported value type.");
  TI_ERROR_IF(values->get_element_size() != expected_size,
              "CUDA CUB reduce dtype does not match value type.");
  TI_ERROR_IF(op < 0 || op > 2,
              "CUDA CUB reduce received an unsupported op.");
#ifdef TI_WITH_CUDA
  auto values_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(values));
  auto output_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(output));
  void *stream = nullptr;
  return cuda::cub_reduce(values_ptr, output_ptr,
                          static_cast<int>(values->get_nelement()),
                          static_cast<cuda::CubReduceValueType>(value_type),
                          static_cast<cuda::CubReduceOp>(op), stream,
                          &primitive_workspace_arena_);
#else
  TI_ERROR(
      "CUDA CUB reduce requires building Taichi with TI_WITH_CUDA=ON and "
      "TI_WITH_CUDA_TOOLKIT=ON.");
#endif
}

std::size_t Program::cuda_cub_reduce_member_ndarray(Ndarray *values,
                                                    Ndarray *output,
                                                    int value_type,
                                                    std::size_t offset,
                                                    std::size_t stride,
                                                    int op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA CUB strided reduce is only available on CUDA.");
  check_reduce_member_request("CUDA CUB", values, output, value_type, offset,
                              stride, op);
  TI_ERROR_IF(values->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA CUB strided reduce currently supports at most INT_MAX "
              "items.");
#ifdef TI_WITH_CUDA
  auto values_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(values));
  auto output_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(output));
  void *stream = nullptr;
  return cuda::cub_reduce_strided(
      values_ptr, output_ptr, static_cast<int>(values->get_nelement()),
      static_cast<cuda::CubReduceValueType>(value_type), offset, stride,
      static_cast<cuda::CubReduceOp>(op), stream,
      &primitive_workspace_arena_);
#else
  TI_ERROR(
      "CUDA CUB strided reduce requires building Taichi with TI_WITH_CUDA=ON "
      "and TI_WITH_CUDA_TOOLKIT=ON.");
#endif
}

std::size_t Program::cuda_cub_reduce_strided_ndarray(
    Ndarray *values,
    Ndarray *output,
    int value_type,
    std::size_t values_offset,
    std::size_t values_stride,
    std::size_t output_offset,
    std::size_t output_stride,
    int op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA CUB strided reduce is only available on CUDA.");
  check_reduce_strided_request("CUDA CUB", values, output, value_type,
                               values_offset, values_stride, output_offset,
                               output_stride, op);
  TI_ERROR_IF(values->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA CUB strided reduce currently supports at most INT_MAX "
              "items.");
#ifdef TI_WITH_CUDA
  auto values_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(values));
  auto output_ptr = reinterpret_cast<void *>(
      get_ndarray_data_ptr_as_int(output) + output_offset);
  void *stream = nullptr;
  return cuda::cub_reduce_strided(
      values_ptr, output_ptr, static_cast<int>(values->get_nelement()),
      static_cast<cuda::CubReduceValueType>(value_type), values_offset,
      values_stride, static_cast<cuda::CubReduceOp>(op), stream,
      &primitive_workspace_arena_);
#else
  TI_ERROR(
      "CUDA CUB strided reduce requires building Taichi with TI_WITH_CUDA=ON "
      "and TI_WITH_CUDA_TOOLKIT=ON.");
#endif
}

std::size_t Program::cuda_cub_reduce_dense_field(SNode *values,
                                                 SNode *output,
                                                 int value_type,
                                                 std::size_t n,
                                                 int op) {
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA CUB dense field reduce is only available on CUDA.");
  TI_ERROR_IF(!values || !output,
              "CUDA CUB dense field reduce received a null field.");
  TI_ERROR_IF(n == 0,
              "CUDA CUB dense field reduce expects at least one input item.");
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA CUB dense field reduce currently supports at most INT_MAX "
              "items.");
  TI_ERROR_IF(op < 0 || op > 2,
              "CUDA CUB dense field reduce received an unsupported op.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CUDA CUB dense field reduce received an unsupported value type.");
  const std::size_t stride = get_dense_field_stride(values, value_size);
  TI_ERROR_IF(stride < value_size,
              "CUDA CUB dense field reduce received an invalid field stride.");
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
  void *values_ptr =
      raw_ptr(get_dense_field_device_ptr(values), "CUDA CUB dense field reduce");
  void *output_ptr =
      raw_ptr(get_dense_field_device_ptr(output), "CUDA CUB dense field reduce");
  void *stream = nullptr;
  return cuda::cub_reduce_strided(
      values_ptr, output_ptr, static_cast<int>(n),
      static_cast<cuda::CubReduceValueType>(value_type), 0, stride,
      static_cast<cuda::CubReduceOp>(op), stream,
      &primitive_workspace_arena_);
#else
  TI_ERROR(
      "CUDA CUB dense field reduce requires building Taichi with "
      "TI_WITH_CUDA=ON and TI_WITH_CUDA_TOOLKIT=ON.");
#endif
}

std::size_t Program::cuda_cub_reduce_dense_field_packed(SNode *values,
                                                        SNode *output,
                                                        int value_type,
                                                        std::size_t n,
                                                        int lane_count,
                                                        int op) {
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA CUB packed dense field reduce is only available on CUDA.");
  TI_ERROR_IF(!values || !output,
              "CUDA CUB packed dense field reduce received a null field.");
  TI_ERROR_IF(n == 0,
              "CUDA CUB packed dense field reduce expects at least one input "
              "item.");
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA CUB packed dense field reduce currently supports at most "
              "INT_MAX items.");
  TI_ERROR_IF(op < 0 || op > 2,
              "CUDA CUB packed dense field reduce received an unsupported op.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CUDA CUB packed dense field reduce received an unsupported "
              "value type.");
  const std::size_t item_bytes =
      dense_field_packed_bytes(value_type, 1, lane_count,
                               "CUDA CUB packed dense field reduce");
  check_dense_field_packed_stride(this, values, value_type, lane_count,
                                  "CUDA CUB packed dense field reduce");
  check_dense_field_packed_stride(this, output, value_type, lane_count,
                                  "CUDA CUB packed dense field reduce");
#ifdef TI_WITH_CUDA
  auto raw_ptr = [this](DevicePtr ptr, const char *op_name) {
    TI_ERROR_IF(!ptr.device, "{} received a null dense field device.",
                op_name);
    DeviceAllocation alloc{ptr.device, ptr.alloc_id};
    auto *base = program_impl_->get_device_alloc_info_ptr(alloc);
    TI_ERROR_IF(!base, "{} received a null dense field data pointer.",
                op_name);
    return reinterpret_cast<uint8_t *>(base) + ptr.offset;
  };
  auto *values_ptr = raw_ptr(get_dense_field_device_ptr(values),
                             "CUDA CUB packed dense field reduce");
  auto *output_ptr = raw_ptr(get_dense_field_device_ptr(output),
                             "CUDA CUB packed dense field reduce");
  void *stream = nullptr;
  std::size_t temp_bytes = 0;
  for (int lane = 0; lane < lane_count; ++lane) {
    const std::size_t lane_offset =
        static_cast<std::size_t>(lane) * value_size;
    temp_bytes = std::max(
        temp_bytes,
        cuda::cub_reduce_strided(
            values_ptr, output_ptr + lane_offset, static_cast<int>(n),
            static_cast<cuda::CubReduceValueType>(value_type), lane_offset,
            item_bytes, static_cast<cuda::CubReduceOp>(op), stream,
            &primitive_workspace_arena_));
  }
  return temp_bytes;
#else
  TI_ERROR(
      "CUDA CUB packed dense field reduce requires building Taichi with "
      "TI_WITH_CUDA=ON and TI_WITH_CUDA_TOOLKIT=ON.");
#endif
}

void Program::cuda_cub_reduce_clear_workspace() {
#ifdef TI_WITH_CUDA
  if (compile_config().arch == Arch::cuda) {
    clear_primitive_workspaces_for(PrimitiveWorkspaceBackend::cuda,
                                   PrimitiveWorkspaceFamily::reduce);
  }
#endif
}

std::size_t Program::cuda_cub_reduce_workspace_bytes() const {
#ifdef TI_WITH_CUDA
  if (compile_config().arch == Arch::cuda) {
    return cuda::cub_reduce_cached_bytes(
        const_cast<PrimitiveWorkspaceArena *>(&primitive_workspace_arena_));
  }
#endif
  return 0;
}

}  // namespace taichi::lang
