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
template <typename T>
std::size_t cpu_reduce_typed(const T *values_ptr,
                             T *output_ptr,
                             int op,
                             std::size_t n,
                             int max_threads,
                             int target_threads,
                             bool use_parallel) {
  if (use_parallel) {
    std::vector<T> partial(target_threads);
    cpu::reduce(values_ptr, output_ptr, op, n, target_threads, partial.data(),
                get_cpu_primitive_thread_pool(max_threads));
    return std::size_t(target_threads) * sizeof(T);
  }
  cpu::reduce(values_ptr, output_ptr, op, n, 1, static_cast<T *>(nullptr),
              nullptr);
  return 0;
}

template <typename T>
std::size_t cpu_reduce_strided_typed(const uint8_t *values_ptr,
                                     T *output_ptr,
                                     int op,
                                     std::size_t n,
                                     std::size_t offset,
                                     std::size_t stride,
                                     int max_threads,
                                     int target_threads,
                                     bool use_parallel) {
  TI_ERROR_IF(!values_ptr || !output_ptr,
              "CPU native strided reduce received a null data pointer.");

  if (use_parallel) {
    std::vector<T> partial(target_threads);
    cpu::reduce_strided(values_ptr, output_ptr, op, n, offset, stride,
                         target_threads, partial.data(),
                         get_cpu_primitive_thread_pool(max_threads));
    return partial.size() * sizeof(T);
  }
  cpu::reduce_strided(values_ptr, output_ptr, op, n, offset, stride,
                       1, static_cast<T *>(nullptr), nullptr);
  return 0;
}

template <typename Read>
std::size_t cpu_check_count_read(Read values, int32_t *output, int op,
                                 int lower, int upper, std::size_t n,
                                 int max_threads, int partitions) {
  TI_ERROR_IF(!output, "CPU native check received a null output.");
  std::vector<uint64_t> partial(partitions > 1 ? partitions : 0);
  auto *pool = partitions > 1 ? get_cpu_primitive_thread_pool(max_threads) : nullptr;
  const auto count = cpu::check_count(values, n, op, lower, upper, partitions,
                                       partial.data(), pool);
  output[0] = cpu::encode_check_count_i32(count);
  return partial.size() * sizeof(uint64_t);
}

template <typename T>
std::size_t cpu_check_count_typed(const T *values, int32_t *output, int op,
                                  int lower, int upper, std::size_t n,
                                  int max_threads, int target_threads,
                                  bool use_parallel) {
  return cpu_check_count_read(cpu::DiagnosticPackedRead<T>{values}, output,
                               op, lower, upper, n, max_threads,
                               use_parallel ? target_threads : 1);
}

template <typename T>
std::size_t cpu_check_count_strided_typed(const uint8_t *values,
                                          std::size_t offset, std::size_t stride,
                                          int32_t *output, int op, int lower,
                                          int upper, std::size_t n,
                                          int max_threads, int target_threads,
                                          bool use_parallel) {
  if (!offset && stride == sizeof(T))
    return cpu_check_count_typed(reinterpret_cast<const T *>(values), output,
                                  op, lower, upper, n, max_threads,
                                  target_threads, use_parallel);
  return cpu_check_count_read(cpu::DiagnosticStridedRead<T>{values, offset, stride},
                               output, op, lower, upper, n, max_threads,
                               use_parallel ? target_threads : 1);
}

template <typename Read>
std::size_t cpu_metric_reduce_read(Read values, Read other,
                                    typename Read::value_type *output, int op,
                                    std::size_t n, int max_threads, int partitions) {
  TI_ERROR_IF(!output, "CPU native metric received a null output.");
  using T = typename Read::value_type;
  std::vector<T> partial(partitions > 1 ? partitions : 0);
  auto *pool = partitions > 1 ? get_cpu_primitive_thread_pool(max_threads) : nullptr;
  output[0] = cpu::metric_reduce(values, other, n, op, partitions,
                                  partial.data(), pool);
  return partial.size() * sizeof(T);
}

template <typename T>
std::size_t cpu_metric_reduce_typed(const T *values, const T *other, T *output,
                                    int op, std::size_t n, int max_threads,
                                    int target_threads, bool use_parallel) {
  return cpu_metric_reduce_read(cpu::DiagnosticPackedRead<T>{values},
                                 cpu::DiagnosticPackedRead<T>{other}, output,
                                 op, n, max_threads, use_parallel ? target_threads : 1);
}

template <typename T>
std::size_t cpu_metric_reduce_strided_typed(const uint8_t *values,
                                            const uint8_t *other, T *output,
                                            int op, std::size_t n,
                                            std::size_t values_offset,
                                            std::size_t values_stride,
                                            std::size_t other_offset,
                                            std::size_t other_stride,
                                            int max_threads, int target_threads,
                                            bool use_parallel) {
  if (!values_offset && values_stride == sizeof(T) &&
      (!other || (!other_offset && other_stride == sizeof(T))))
    return cpu_metric_reduce_typed(reinterpret_cast<const T *>(values),
                                    reinterpret_cast<const T *>(other), output,
                                    op, n, max_threads, target_threads, use_parallel);
  return cpu_metric_reduce_read(
      cpu::DiagnosticStridedRead<T>{values, values_offset, values_stride},
      cpu::DiagnosticStridedRead<T>{other, other_offset, other_stride},
      output, op, n, max_threads, use_parallel ? target_threads : 1);
}
}  // namespace

bool Program::cpu_reduce_available() const {
  return arch_is_cpu(compile_config().arch);
}

std::size_t Program::cpu_reduce_ndarray(Ndarray *values,
                                        Ndarray *output,
                                        int value_type,
                                        int op) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native reduce is only available on CPU backends.");
  TI_ERROR_IF(!values || !output,
              "CPU native reduce received a null ndarray.");
  TI_ERROR_IF(values->shape.size() != 1 || output->shape.size() != 1,
              "CPU native reduce expects 1D ndarrays.");
  TI_ERROR_IF(values->get_nelement() == 0,
              "CPU native reduce expects at least one input item.");
  TI_ERROR_IF(output->get_nelement() < 1,
              "CPU native reduce output must contain at least one item.");
  TI_ERROR_IF(values->get_element_size() != output->get_element_size(),
              "CPU native reduce expects matching input/output element sizes.");
  const std::size_t expected_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(expected_size == 0,
              "CPU native reduce received an unsupported value type.");
  TI_ERROR_IF(values->get_element_size() != expected_size,
              "CPU native reduce dtype does not match value type.");
  TI_ERROR_IF(op < 0 || op > 2,
              "CPU native reduce received an unsupported op.");

  const std::size_t n = values->get_nelement();
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int chunk_items = 32768;
  const int target_threads = static_cast<int>(
      std::min<std::size_t>((n + chunk_items - 1) / chunk_items,
                            static_cast<std::size_t>(max_threads)));
  const bool use_parallel = cpu_use_parallel_aggregation(n, target_threads);

  switch (value_type) {
    case 0:
      return cpu_reduce_typed(
          reinterpret_cast<int32_t *>(get_ndarray_data_ptr_as_int(values)),
          reinterpret_cast<int32_t *>(get_ndarray_data_ptr_as_int(output)), op,
          n, max_threads, target_threads, use_parallel);
    case 1:
      return cpu_reduce_typed(
          reinterpret_cast<float *>(get_ndarray_data_ptr_as_int(values)),
          reinterpret_cast<float *>(get_ndarray_data_ptr_as_int(output)), op, n,
          max_threads, target_threads, use_parallel);
    case 2:
      return cpu_reduce_typed(
          reinterpret_cast<uint32_t *>(get_ndarray_data_ptr_as_int(values)),
          reinterpret_cast<uint32_t *>(get_ndarray_data_ptr_as_int(output)), op,
          n, max_threads, target_threads, use_parallel);
    case 3:
      return cpu_reduce_typed(
          reinterpret_cast<uint64_t *>(get_ndarray_data_ptr_as_int(values)),
          reinterpret_cast<uint64_t *>(get_ndarray_data_ptr_as_int(output)), op,
          n, max_threads, target_threads, use_parallel);
    case 4:
      return cpu_reduce_typed(
          reinterpret_cast<int64_t *>(get_ndarray_data_ptr_as_int(values)),
          reinterpret_cast<int64_t *>(get_ndarray_data_ptr_as_int(output)), op,
          n, max_threads, target_threads, use_parallel);
    case 5:
      return cpu_reduce_typed(
          reinterpret_cast<double *>(get_ndarray_data_ptr_as_int(values)),
          reinterpret_cast<double *>(get_ndarray_data_ptr_as_int(output)), op,
          n, max_threads, target_threads, use_parallel);
  }
  TI_NOT_IMPLEMENTED;
  return 0;
}

std::size_t Program::cpu_reduce_member_ndarray(Ndarray *values,
                                               Ndarray *output,
                                               int value_type,
                                               std::size_t offset,
                                               std::size_t stride,
                                               int op) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native strided reduce is only available on CPU backends.");
  check_reduce_member_request("CPU native", values, output, value_type, offset,
                              stride, op);

  const std::size_t n = values->get_nelement();
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int chunk_items = 32768;
  const int target_threads = static_cast<int>(
      std::min<std::size_t>((n + chunk_items - 1) / chunk_items,
                            static_cast<std::size_t>(max_threads)));
  const bool use_parallel = cpu_use_parallel_aggregation(n, target_threads);

  const auto values_addr = get_ndarray_data_ptr_as_int(values);
  const auto output_addr = get_ndarray_data_ptr_as_int(output);
  TI_ERROR_IF(!values_addr || !output_addr,
              "CPU native strided reduce received a null data pointer.");
  const auto *values_ptr = reinterpret_cast<const uint8_t *>(values_addr);
  switch (value_type) {
    case 0:
      return cpu_reduce_strided_typed<int32_t>(
          values_ptr, reinterpret_cast<int32_t *>(output_addr), op, n, offset,
          stride, max_threads, target_threads, use_parallel);
    case 1:
      return cpu_reduce_strided_typed<float>(
          values_ptr, reinterpret_cast<float *>(output_addr), op, n, offset,
          stride, max_threads, target_threads, use_parallel);
    case 2:
      return cpu_reduce_strided_typed<uint32_t>(
          values_ptr, reinterpret_cast<uint32_t *>(output_addr), op, n, offset,
          stride, max_threads, target_threads, use_parallel);
    case 3:
      return cpu_reduce_strided_typed<uint64_t>(
          values_ptr, reinterpret_cast<uint64_t *>(output_addr), op, n, offset,
          stride, max_threads, target_threads, use_parallel);
    case 4:
      return cpu_reduce_strided_typed<int64_t>(
          values_ptr, reinterpret_cast<int64_t *>(output_addr), op, n, offset,
          stride, max_threads, target_threads, use_parallel);
    case 5:
      return cpu_reduce_strided_typed<double>(
          values_ptr, reinterpret_cast<double *>(output_addr), op, n, offset,
          stride, max_threads, target_threads, use_parallel);
  }
  TI_NOT_IMPLEMENTED;
  return 0;
}

std::size_t Program::cpu_reduce_strided_ndarray(Ndarray *values,
                                                Ndarray *output,
                                                int value_type,
                                                std::size_t values_offset,
                                                std::size_t values_stride,
                                                std::size_t output_offset,
                                                std::size_t output_stride,
                                                int op) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native strided reduce is only available on CPU backends.");
  check_reduce_strided_request("CPU native", values, output, value_type,
                               values_offset, values_stride, output_offset,
                               output_stride, op);

  const std::size_t n = values->get_nelement();
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int chunk_items = 32768;
  const int target_threads = static_cast<int>(
      std::min<std::size_t>((n + chunk_items - 1) / chunk_items,
                            static_cast<std::size_t>(max_threads)));
  const bool use_parallel = cpu_use_parallel_aggregation(n, target_threads);

  const auto values_addr = get_ndarray_data_ptr_as_int(values);
  const auto output_addr = get_ndarray_data_ptr_as_int(output);
  TI_ERROR_IF(!values_addr || !output_addr,
              "CPU native strided reduce received a null data pointer.");
  const auto *values_ptr = reinterpret_cast<const uint8_t *>(values_addr);
  auto *output_ptr = reinterpret_cast<uint8_t *>(output_addr + output_offset);
  switch (value_type) {
    case 0:
      return cpu_reduce_strided_typed<int32_t>(
          values_ptr, reinterpret_cast<int32_t *>(output_ptr), op, n,
          values_offset, values_stride, max_threads, target_threads,
          use_parallel);
    case 1:
      return cpu_reduce_strided_typed<float>(
          values_ptr, reinterpret_cast<float *>(output_ptr), op, n,
          values_offset, values_stride, max_threads, target_threads,
          use_parallel);
    case 2:
      return cpu_reduce_strided_typed<uint32_t>(
          values_ptr, reinterpret_cast<uint32_t *>(output_ptr), op, n,
          values_offset, values_stride, max_threads, target_threads,
          use_parallel);
    case 3:
      return cpu_reduce_strided_typed<uint64_t>(
          values_ptr, reinterpret_cast<uint64_t *>(output_ptr), op, n,
          values_offset, values_stride, max_threads, target_threads,
          use_parallel);
    case 4:
      return cpu_reduce_strided_typed<int64_t>(
          values_ptr, reinterpret_cast<int64_t *>(output_ptr), op, n,
          values_offset, values_stride, max_threads, target_threads,
          use_parallel);
    case 5:
      return cpu_reduce_strided_typed<double>(
          values_ptr, reinterpret_cast<double *>(output_ptr), op, n,
          values_offset, values_stride, max_threads, target_threads,
          use_parallel);
  }
  TI_NOT_IMPLEMENTED;
  return 0;
}

std::size_t Program::cpu_reduce_dense_field(SNode *values,
                                            SNode *output,
                                            int value_type,
                                            std::size_t n,
                                            int op) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native dense field reduce is only available on CPU "
              "backends.");
  TI_ERROR_IF(n == 0,
              "CPU native dense field reduce expects at least one input item.");
  TI_ERROR_IF(op < 0 || op > 2,
              "CPU native dense field reduce received an unsupported op.");
  std::size_t values_stride = 0;
  const auto *values_ptr = map_cpu_dense_field(
      this, values, value_type, n, "CPU native dense field reduce",
      &values_stride);
  auto *output_ptr = map_cpu_dense_field(
      this, output, value_type, 1, "CPU native dense field reduce", nullptr);
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int chunk_items = 32768;
  const int target_threads = static_cast<int>(
      std::min<std::size_t>((n + chunk_items - 1) / chunk_items,
                            static_cast<std::size_t>(max_threads)));
  const bool use_parallel = cpu_use_parallel_aggregation(n, target_threads);
  switch (value_type) {
    case 0:
      if (values_stride == sizeof(int32_t)) {
        return cpu_reduce_typed(
            reinterpret_cast<const int32_t *>(values_ptr),
            reinterpret_cast<int32_t *>(output_ptr), op, n, max_threads,
            target_threads, use_parallel);
      }
      return cpu_reduce_strided_typed<int32_t>(
          values_ptr, reinterpret_cast<int32_t *>(output_ptr), op, n, 0,
          values_stride, max_threads, target_threads, use_parallel);
    case 1:
      if (values_stride == sizeof(float)) {
        return cpu_reduce_typed(reinterpret_cast<const float *>(values_ptr),
                                reinterpret_cast<float *>(output_ptr), op, n,
                                max_threads, target_threads, use_parallel);
      }
      return cpu_reduce_strided_typed<float>(
          values_ptr, reinterpret_cast<float *>(output_ptr), op, n, 0,
          values_stride, max_threads, target_threads, use_parallel);
    case 2:
      if (values_stride == sizeof(uint32_t)) {
        return cpu_reduce_typed(
            reinterpret_cast<const uint32_t *>(values_ptr),
            reinterpret_cast<uint32_t *>(output_ptr), op, n, max_threads,
            target_threads, use_parallel);
      }
      return cpu_reduce_strided_typed<uint32_t>(
          values_ptr, reinterpret_cast<uint32_t *>(output_ptr), op, n, 0,
          values_stride, max_threads, target_threads, use_parallel);
    case 3:
      if (values_stride == sizeof(uint64_t)) {
        return cpu_reduce_typed(
            reinterpret_cast<const uint64_t *>(values_ptr),
            reinterpret_cast<uint64_t *>(output_ptr), op, n, max_threads,
            target_threads, use_parallel);
      }
      return cpu_reduce_strided_typed<uint64_t>(
          values_ptr, reinterpret_cast<uint64_t *>(output_ptr), op, n, 0,
          values_stride, max_threads, target_threads, use_parallel);
    case 4:
      if (values_stride == sizeof(int64_t)) {
        return cpu_reduce_typed(
            reinterpret_cast<const int64_t *>(values_ptr),
            reinterpret_cast<int64_t *>(output_ptr), op, n, max_threads,
            target_threads, use_parallel);
      }
      return cpu_reduce_strided_typed<int64_t>(
          values_ptr, reinterpret_cast<int64_t *>(output_ptr), op, n, 0,
          values_stride, max_threads, target_threads, use_parallel);
    case 5:
      if (values_stride == sizeof(double)) {
        return cpu_reduce_typed(reinterpret_cast<const double *>(values_ptr),
                                reinterpret_cast<double *>(output_ptr), op, n,
                                max_threads, target_threads, use_parallel);
      }
      return cpu_reduce_strided_typed<double>(
          values_ptr, reinterpret_cast<double *>(output_ptr), op, n, 0,
          values_stride, max_threads, target_threads, use_parallel);
    default:
      TI_ERROR(
          "CPU native dense field reduce received an unsupported value type.");
  }
}

std::size_t Program::cpu_reduce_dense_field_packed(SNode *values,
                                                   SNode *output,
                                                   int value_type,
                                                   std::size_t n,
                                                   int lane_count,
                                                   int op) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native packed dense field reduce is only available on CPU "
              "backends.");
  TI_ERROR_IF(n == 0,
              "CPU native packed dense field reduce expects at least one "
              "input item.");
  TI_ERROR_IF(op < 0 || op > 2,
              "CPU native packed dense field reduce received an unsupported "
              "op.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CPU native packed dense field reduce received an unsupported "
              "value type.");
  const std::size_t item_bytes =
      dense_field_packed_bytes(value_type, 1, lane_count,
                               "CPU native packed dense field reduce");
  const auto *values_ptr = map_cpu_dense_field_packed(
      this, values, value_type, n, lane_count,
      "CPU native packed dense field reduce");
  auto *output_ptr = map_cpu_dense_field_packed(
      this, output, value_type, 1, lane_count,
      "CPU native packed dense field reduce");
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int chunk_items = 32768;
  const int target_threads = static_cast<int>(
      std::min<std::size_t>((n + chunk_items - 1) / chunk_items,
                            static_cast<std::size_t>(max_threads)));
  const bool use_parallel = cpu_use_parallel_aggregation(n, target_threads);
  std::size_t temp_bytes = 0;
  for (int lane = 0; lane < lane_count; ++lane) {
    const std::size_t lane_offset =
        static_cast<std::size_t>(lane) * value_size;
    auto *lane_output = output_ptr + lane_offset;
    switch (value_type) {
      case 0:
        temp_bytes = std::max(
            temp_bytes,
            cpu_reduce_strided_typed<int32_t>(
                values_ptr, reinterpret_cast<int32_t *>(lane_output), op, n,
                lane_offset, item_bytes, max_threads, target_threads,
                use_parallel));
        break;
      case 1:
        temp_bytes = std::max(
            temp_bytes,
            cpu_reduce_strided_typed<float>(
                values_ptr, reinterpret_cast<float *>(lane_output), op, n,
                lane_offset, item_bytes, max_threads, target_threads,
                use_parallel));
        break;
      case 2:
        temp_bytes = std::max(
            temp_bytes,
            cpu_reduce_strided_typed<uint32_t>(
                values_ptr, reinterpret_cast<uint32_t *>(lane_output), op, n,
                lane_offset, item_bytes, max_threads, target_threads,
                use_parallel));
        break;
      case 3:
        temp_bytes = std::max(
            temp_bytes,
            cpu_reduce_strided_typed<uint64_t>(
                values_ptr, reinterpret_cast<uint64_t *>(lane_output), op, n,
                lane_offset, item_bytes, max_threads, target_threads,
                use_parallel));
        break;
      case 4:
        temp_bytes = std::max(
            temp_bytes,
            cpu_reduce_strided_typed<int64_t>(
                values_ptr, reinterpret_cast<int64_t *>(lane_output), op, n,
                lane_offset, item_bytes, max_threads, target_threads,
                use_parallel));
        break;
      case 5:
        temp_bytes = std::max(
            temp_bytes,
            cpu_reduce_strided_typed<double>(
                values_ptr, reinterpret_cast<double *>(lane_output), op, n,
                lane_offset, item_bytes, max_threads, target_threads,
                use_parallel));
        break;
      default:
        TI_ERROR(
            "CPU native packed dense field reduce received an unsupported "
            "value type.");
    }
  }
  return temp_bytes;
}

std::size_t Program::cpu_reduce_workspace_bytes() const {
  return 0;
}

bool Program::cpu_check_count_available() const {
  return arch_is_cpu(compile_config().arch);
}

std::size_t Program::cpu_check_count_ndarray(Ndarray *values,
                                             Ndarray *output,
                                             int value_type,
                                             int check_op,
                                             int lower,
                                             int upper) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native check_count is only available on CPU backends.");
  TI_ERROR_IF(!values || !output,
              "CPU native check_count received a null ndarray.");
  TI_ERROR_IF(values->shape.size() != 1 || output->shape.size() != 1,
              "CPU native check_count expects 1D ndarrays.");
  TI_ERROR_IF(values->get_nelement() == 0,
              "CPU native check_count expects at least one input item.");
  TI_ERROR_IF(output->get_nelement() < 1,
              "CPU native check_count output must contain at least one item.");
  TI_ERROR_IF(output->get_element_size() != sizeof(int32_t),
              "CPU native check_count output must be i32.");
  const std::size_t expected_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(expected_size == 0,
              "CPU native check_count received an unsupported value type.");
  TI_ERROR_IF(values->get_element_size() != expected_size,
              "CPU native check_count dtype does not match value type.");
  TI_ERROR_IF(check_op < 0 || check_op > 5,
              "CPU native check_count received an unsupported check op.");

  const std::size_t n = values->get_nelement();
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int target_threads = cpu::reduce_partitions(n, max_threads);
  const bool use_parallel = target_threads > 1;
  const auto values_addr = get_ndarray_data_ptr_as_int(values);
  const auto output_addr = get_ndarray_data_ptr_as_int(output);
  auto *output_ptr = reinterpret_cast<int32_t *>(output_addr);
  switch (value_type) {
    case 0:
      return cpu_check_count_typed(
          reinterpret_cast<const int32_t *>(values_addr), output_ptr, check_op,
          lower, upper, n, max_threads, target_threads, use_parallel);
    case 1:
      return cpu_check_count_typed(
          reinterpret_cast<const float *>(values_addr), output_ptr, check_op,
          lower, upper, n, max_threads, target_threads, use_parallel);
    case 2:
      return cpu_check_count_typed(
          reinterpret_cast<const uint32_t *>(values_addr), output_ptr, check_op,
          lower, upper, n, max_threads, target_threads, use_parallel);
    case 3:
      return cpu_check_count_typed(
          reinterpret_cast<const uint64_t *>(values_addr), output_ptr, check_op,
          lower, upper, n, max_threads, target_threads, use_parallel);
    case 4:
      return cpu_check_count_typed(
          reinterpret_cast<const int64_t *>(values_addr), output_ptr, check_op,
          lower, upper, n, max_threads, target_threads, use_parallel);
    case 5:
      return cpu_check_count_typed(
          reinterpret_cast<const double *>(values_addr), output_ptr, check_op,
          lower, upper, n, max_threads, target_threads, use_parallel);
  }
  TI_NOT_IMPLEMENTED;
  return 0;
}

std::size_t Program::cpu_check_count_strided_ndarray(Ndarray *values,
                                                     Ndarray *output,
                                                     int value_type,
                                                     std::size_t offset,
                                                     std::size_t stride,
                                                     int check_op,
                                                     int lower,
                                                     int upper) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native strided check_count is only available on CPU "
              "backends.");
  TI_ERROR_IF(!values || !output,
              "CPU native strided check_count received a null ndarray.");
  TI_ERROR_IF(values->shape.size() != 1 || output->shape.size() != 1,
              "CPU native strided check_count expects 1D ndarrays.");
  TI_ERROR_IF(values->get_nelement() == 0,
              "CPU native strided check_count expects at least one item.");
  TI_ERROR_IF(output->get_nelement() < 1 ||
                  output->get_element_size() != sizeof(int32_t),
              "CPU native strided check_count output must be a non-empty i32 "
              "ndarray.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CPU native strided check_count received an unsupported value "
              "type.");
  TI_ERROR_IF(check_op < 0 || check_op > 5,
              "CPU native strided check_count received an unsupported check "
              "op.");
  const std::size_t n = values->get_nelement();
  const std::size_t src_bytes = n * values->get_element_size();
  TI_ERROR_IF(stride < value_size || offset % value_size != 0 ||
                  stride % value_size != 0 || src_bytes < value_size ||
                  offset > src_bytes - value_size ||
                  offset + (n - 1) * stride + value_size > src_bytes,
              "CPU native strided check_count source range is out of bounds.");
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int target_threads = cpu::reduce_partitions(n, max_threads);
  const bool use_parallel = target_threads > 1;
  const auto values_addr = get_ndarray_data_ptr_as_int(values);
  const auto output_addr = get_ndarray_data_ptr_as_int(output);
  auto *values_ptr = reinterpret_cast<const uint8_t *>(values_addr);
  auto *output_ptr = reinterpret_cast<int32_t *>(output_addr);
  switch (value_type) {
    case 0:
      return cpu_check_count_strided_typed<int32_t>(
          values_ptr, offset, stride, output_ptr, check_op, lower, upper, n,
          max_threads, target_threads, use_parallel);
    case 1:
      return cpu_check_count_strided_typed<float>(
          values_ptr, offset, stride, output_ptr, check_op, lower, upper, n,
          max_threads, target_threads, use_parallel);
    case 2:
      return cpu_check_count_strided_typed<uint32_t>(
          values_ptr, offset, stride, output_ptr, check_op, lower, upper, n,
          max_threads, target_threads, use_parallel);
    case 3:
      return cpu_check_count_strided_typed<uint64_t>(
          values_ptr, offset, stride, output_ptr, check_op, lower, upper, n,
          max_threads, target_threads, use_parallel);
    case 4:
      return cpu_check_count_strided_typed<int64_t>(
          values_ptr, offset, stride, output_ptr, check_op, lower, upper, n,
          max_threads, target_threads, use_parallel);
    case 5:
      return cpu_check_count_strided_typed<double>(
          values_ptr, offset, stride, output_ptr, check_op, lower, upper, n,
          max_threads, target_threads, use_parallel);
  }
  TI_NOT_IMPLEMENTED;
  return 0;
}

std::size_t Program::cpu_check_count_dense_field(SNode *values,
                                                 Ndarray *output,
                                                 int value_type,
                                                 std::size_t n,
                                                 int check_op,
                                                 int lower,
                                                 int upper) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native dense field check_count is only available on CPU "
              "backends.");
  TI_ERROR_IF(!values || !output,
              "CPU native dense field check_count received a null argument.");
  TI_ERROR_IF(n == 0,
              "CPU native dense field check_count expects at least one item.");
  TI_ERROR_IF(output->shape.size() != 1 || output->get_nelement() < 1 ||
                  output->get_element_size() != sizeof(int32_t),
              "CPU native dense field check_count output must be a non-empty "
              "i32 ndarray.");
  TI_ERROR_IF(check_op < 0 || check_op > 5,
              "CPU native dense field check_count received an unsupported "
              "check op.");
  std::size_t stride = 0;
  const auto *values_ptr = map_cpu_dense_field(
      this, values, value_type, n, "CPU native dense field check_count",
      &stride);
  auto *output_ptr =
      reinterpret_cast<int32_t *>(get_ndarray_data_ptr_as_int(output));
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int target_threads = cpu::reduce_partitions(n, max_threads);
  const bool use_parallel = target_threads > 1;
  switch (value_type) {
    case 0:
      return cpu_check_count_strided_typed<int32_t>(
          values_ptr, 0, stride, output_ptr, check_op, lower, upper, n,
          max_threads, target_threads, use_parallel);
    case 1:
      return cpu_check_count_strided_typed<float>(
          values_ptr, 0, stride, output_ptr, check_op, lower, upper, n,
          max_threads, target_threads, use_parallel);
    case 2:
      return cpu_check_count_strided_typed<uint32_t>(
          values_ptr, 0, stride, output_ptr, check_op, lower, upper, n,
          max_threads, target_threads, use_parallel);
    case 3:
      return cpu_check_count_strided_typed<uint64_t>(
          values_ptr, 0, stride, output_ptr, check_op, lower, upper, n,
          max_threads, target_threads, use_parallel);
    case 4:
      return cpu_check_count_strided_typed<int64_t>(
          values_ptr, 0, stride, output_ptr, check_op, lower, upper, n,
          max_threads, target_threads, use_parallel);
    case 5:
      return cpu_check_count_strided_typed<double>(
          values_ptr, 0, stride, output_ptr, check_op, lower, upper, n,
          max_threads, target_threads, use_parallel);
    default:
      TI_ERROR(
          "CPU native dense field check_count received an unsupported value "
          "type.");
  }
}

std::size_t Program::cpu_check_count_workspace_bytes() const {
  return 0;
}

bool Program::cpu_metric_reduce_available() const {
  return arch_is_cpu(compile_config().arch);
}

bool Program::cpu_metric_reduce_value_type_available(int value_type) const {
  return value_type == 1 || value_type == 5;
}

std::size_t Program::cpu_metric_reduce_ndarray(Ndarray *values,
                                               Ndarray *other,
                                               Ndarray *output,
                                               int value_type,
                                               int metric_op) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native metric_reduce is only available on CPU backends.");
  TI_ERROR_IF(!values || !output,
              "CPU native metric_reduce received a null ndarray.");
  TI_ERROR_IF(values->shape.size() != 1 || output->shape.size() != 1,
              "CPU native metric_reduce expects 1D ndarrays.");
  TI_ERROR_IF(values->get_nelement() == 0,
              "CPU native metric_reduce expects at least one input item.");
  TI_ERROR_IF(output->get_nelement() < 1,
              "CPU native metric_reduce output must contain at least one item.");
  TI_ERROR_IF(metric_op < 0 || metric_op > 1,
              "CPU native metric_reduce received an unsupported metric op.");
  TI_ERROR_IF(metric_op == 1 && !other,
              "CPU native max_abs_delta received a null rhs ndarray.");
  if (other) {
    TI_ERROR_IF(other->shape.size() != 1,
                "CPU native metric_reduce rhs must be a 1D ndarray.");
    TI_ERROR_IF(other->get_nelement() != values->get_nelement(),
                "CPU native metric_reduce inputs must have the same length.");
  }
  const std::size_t expected_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(expected_size == 0,
              "CPU native metric_reduce received an unsupported value type.");
  TI_ERROR_IF(!cpu_metric_reduce_value_type_available(value_type),
              "CPU native metric_reduce currently supports only f32/f64.");
  TI_ERROR_IF(values->get_element_size() != expected_size ||
                  output->get_element_size() != expected_size ||
                  (other && other->get_element_size() != expected_size),
              "CPU native metric_reduce dtype does not match value type.");

  const std::size_t n = values->get_nelement();
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int target_threads = cpu::reduce_partitions(n, max_threads);
  const bool use_parallel = target_threads > 1;
  const auto values_addr = get_ndarray_data_ptr_as_int(values);
  const auto other_addr = other ? get_ndarray_data_ptr_as_int(other) : 0;
  const auto output_addr = get_ndarray_data_ptr_as_int(output);
  switch (value_type) {
    case 1:
      return cpu_metric_reduce_typed(
          reinterpret_cast<const float *>(values_addr),
          reinterpret_cast<const float *>(other_addr),
          reinterpret_cast<float *>(output_addr), metric_op, n, max_threads,
          target_threads, use_parallel);
    case 5:
      return cpu_metric_reduce_typed(
          reinterpret_cast<const double *>(values_addr),
          reinterpret_cast<const double *>(other_addr),
          reinterpret_cast<double *>(output_addr), metric_op, n, max_threads,
          target_threads, use_parallel);
  }
  TI_NOT_IMPLEMENTED;
  return 0;
}

std::size_t Program::cpu_metric_reduce_strided_ndarray(
    Ndarray *values,
    Ndarray *other,
    Ndarray *output,
    int value_type,
    std::size_t values_offset,
    std::size_t values_stride,
    std::size_t other_offset,
    std::size_t other_stride,
    int metric_op) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native strided metric_reduce is only available on CPU "
              "backends.");
  TI_ERROR_IF(!values || !output,
              "CPU native strided metric_reduce received a null ndarray.");
  TI_ERROR_IF(values->shape.size() != 1 || output->shape.size() != 1,
              "CPU native strided metric_reduce expects 1D ndarrays.");
  TI_ERROR_IF(values->get_nelement() == 0,
              "CPU native strided metric_reduce expects at least one item.");
  TI_ERROR_IF(output->get_nelement() < 1,
              "CPU native strided metric_reduce output must contain at least "
              "one item.");
  TI_ERROR_IF(metric_op < 0 || metric_op > 1,
              "CPU native strided metric_reduce received an unsupported "
              "metric op.");
  TI_ERROR_IF(metric_op == 1 && !other,
              "CPU native strided max_abs_delta received a null rhs ndarray.");
  if (!other) {
    other = values;
    other_offset = values_offset;
    other_stride = values_stride;
  }
  TI_ERROR_IF(other->shape.size() != 1,
              "CPU native strided metric_reduce rhs must be a 1D ndarray.");
  TI_ERROR_IF(other->get_nelement() != values->get_nelement(),
              "CPU native strided metric_reduce inputs must have the same "
              "length.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CPU native strided metric_reduce received an unsupported value "
              "type.");
  TI_ERROR_IF(!cpu_metric_reduce_value_type_available(value_type),
              "CPU native strided metric_reduce currently supports only "
              "f32/f64.");
  TI_ERROR_IF(output->get_element_size() != value_size,
              "CPU native strided metric_reduce output dtype does not match "
              "value type.");
  auto check_range = [&](const char *role, Ndarray *arr, std::size_t offset,
                         std::size_t stride) {
    const std::size_t bytes = arr->get_nelement() * arr->get_element_size();
    TI_ERROR_IF(stride < value_size || offset % value_size != 0 ||
                    stride % value_size != 0 || bytes < value_size ||
                    offset > bytes - value_size ||
                    offset + (arr->get_nelement() - 1) * stride + value_size >
                        bytes,
                "CPU native strided metric_reduce {} range is out of bounds.",
                role);
  };
  check_range("source", values, values_offset, values_stride);
  check_range("rhs", other, other_offset, other_stride);
  const std::size_t n = values->get_nelement();
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int target_threads = cpu::reduce_partitions(n, max_threads);
  const bool use_parallel = target_threads > 1;
  const auto values_addr = get_ndarray_data_ptr_as_int(values);
  const auto other_addr = get_ndarray_data_ptr_as_int(other);
  const auto output_addr = get_ndarray_data_ptr_as_int(output);
  const auto *values_ptr = reinterpret_cast<const uint8_t *>(values_addr);
  const auto *other_ptr = reinterpret_cast<const uint8_t *>(other_addr);
  switch (value_type) {
    case 1:
      return cpu_metric_reduce_strided_typed<float>(
          values_ptr, other_ptr, reinterpret_cast<float *>(output_addr),
          metric_op, n, values_offset, values_stride, other_offset,
          other_stride, max_threads, target_threads, use_parallel);
    case 5:
      return cpu_metric_reduce_strided_typed<double>(
          values_ptr, other_ptr, reinterpret_cast<double *>(output_addr),
          metric_op, n, values_offset, values_stride, other_offset,
          other_stride, max_threads, target_threads, use_parallel);
  }
  TI_NOT_IMPLEMENTED;
  return 0;
}

std::size_t Program::cpu_metric_reduce_dense_field(SNode *values,
                                                   SNode *other,
                                                   Ndarray *output,
                                                   int value_type,
                                                   std::size_t n,
                                                   int metric_op) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native dense field metric_reduce is only available on CPU "
              "backends.");
  TI_ERROR_IF(!values || !output,
              "CPU native dense field metric_reduce received a null argument.");
  if (!other) {
    other = values;
  }
  TI_ERROR_IF(n == 0,
              "CPU native dense field metric_reduce expects at least one "
              "item.");
  TI_ERROR_IF(output->shape.size() != 1 || output->get_nelement() < 1,
              "CPU native dense field metric_reduce output must be a "
              "non-empty ndarray.");
  TI_ERROR_IF(metric_op < 0 || metric_op > 1,
              "CPU native dense field metric_reduce received an unsupported "
              "metric op.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CPU native dense field metric_reduce received an unsupported "
              "value type.");
  TI_ERROR_IF(!cpu_metric_reduce_value_type_available(value_type),
              "CPU native dense field metric_reduce currently supports only "
              "f32/f64.");
  TI_ERROR_IF(output->get_element_size() != value_size,
              "CPU native dense field metric_reduce output dtype does not "
              "match value type.");
  std::size_t values_stride = 0;
  std::size_t other_stride = 0;
  const auto *values_ptr = map_cpu_dense_field(
      this, values, value_type, n, "CPU native dense field metric_reduce",
      &values_stride);
  const auto *other_ptr = map_cpu_dense_field(
      this, other, value_type, n, "CPU native dense field metric_reduce",
      &other_stride);
  const auto output_addr = get_ndarray_data_ptr_as_int(output);
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int target_threads = cpu::reduce_partitions(n, max_threads);
  const bool use_parallel = target_threads > 1;
  switch (value_type) {
    case 1:
      return cpu_metric_reduce_strided_typed<float>(
          values_ptr, other_ptr, reinterpret_cast<float *>(output_addr),
          metric_op, n, 0, values_stride, 0, other_stride, max_threads,
          target_threads, use_parallel);
    case 5:
      return cpu_metric_reduce_strided_typed<double>(
          values_ptr, other_ptr, reinterpret_cast<double *>(output_addr),
          metric_op, n, 0, values_stride, 0, other_stride, max_threads,
          target_threads, use_parallel);
  }
  TI_NOT_IMPLEMENTED;
  return 0;
}

std::size_t Program::cpu_metric_reduce_dense_field_strided_ndarray(
    SNode *field,
    Ndarray *array,
    Ndarray *output,
    int value_type,
    std::size_t n,
    std::size_t array_offset,
    std::size_t array_stride,
    bool field_is_values,
    int metric_op) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native mixed metric_reduce is only available on CPU "
              "backends.");
  TI_ERROR_IF(!field || !array || !output,
              "CPU native mixed metric_reduce received a null argument.");
  TI_ERROR_IF(n == 0,
              "CPU native mixed metric_reduce expects at least one item.");
  TI_ERROR_IF(array->shape.size() != 1 || output->shape.size() != 1,
              "CPU native mixed metric_reduce expects 1D ndarrays.");
  TI_ERROR_IF(array->get_nelement() != n,
              "CPU native mixed metric_reduce inputs must have the same "
              "length.");
  TI_ERROR_IF(output->get_nelement() < 1,
              "CPU native mixed metric_reduce output must contain at least "
              "one item.");
  TI_ERROR_IF(metric_op < 0 || metric_op > 1,
              "CPU native mixed metric_reduce received an unsupported metric "
              "op.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CPU native mixed metric_reduce received an unsupported value "
              "type.");
  TI_ERROR_IF(!cpu_metric_reduce_value_type_available(value_type),
              "CPU native mixed metric_reduce currently supports only "
              "f32/f64.");
  TI_ERROR_IF(output->get_element_size() != value_size,
              "CPU native mixed metric_reduce output dtype does not match "
              "value type.");
  const std::size_t array_bytes =
      array->get_nelement() * array->get_element_size();
  TI_ERROR_IF(array_stride < value_size || array_offset % value_size != 0 ||
                  array_stride % value_size != 0 || array_bytes < value_size ||
                  array_offset > array_bytes - value_size ||
                  array_offset + (n - 1) * array_stride + value_size >
                      array_bytes,
              "CPU native mixed metric_reduce ndarray range is out of bounds.");
  std::size_t field_stride = 0;
  const auto *field_ptr = map_cpu_dense_field(
      this, field, value_type, n, "CPU native mixed metric_reduce",
      &field_stride);
  const auto array_addr = get_ndarray_data_ptr_as_int(array);
  const auto output_addr = get_ndarray_data_ptr_as_int(output);
  const auto *array_ptr = reinterpret_cast<const uint8_t *>(array_addr);
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int target_threads = cpu::reduce_partitions(n, max_threads);
  const bool use_parallel = target_threads > 1;
  const auto *values_ptr = field_is_values ? field_ptr : array_ptr;
  const auto *other_ptr = field_is_values ? array_ptr : field_ptr;
  const std::size_t values_offset = field_is_values ? 0 : array_offset;
  const std::size_t values_stride = field_is_values ? field_stride : array_stride;
  const std::size_t other_offset = field_is_values ? array_offset : 0;
  const std::size_t other_stride = field_is_values ? array_stride : field_stride;
  switch (value_type) {
    case 1:
      return cpu_metric_reduce_strided_typed<float>(
          values_ptr, other_ptr, reinterpret_cast<float *>(output_addr),
          metric_op, n, values_offset, values_stride, other_offset,
          other_stride, max_threads, target_threads, use_parallel);
    case 5:
      return cpu_metric_reduce_strided_typed<double>(
          values_ptr, other_ptr, reinterpret_cast<double *>(output_addr),
          metric_op, n, values_offset, values_stride, other_offset,
          other_stride, max_threads, target_threads, use_parallel);
  }
  TI_NOT_IMPLEMENTED;
  return 0;
}

std::size_t Program::cpu_metric_reduce_workspace_bytes() const {
  return 0;
}

}  // namespace taichi::lang
