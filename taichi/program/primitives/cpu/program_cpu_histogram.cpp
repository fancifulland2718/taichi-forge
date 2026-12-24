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
template <typename ValueT>
bool cpu_histogram_valid_bin(ValueT bin, std::size_t num_bins) {
  return cpu::histogram_valid_bin(bin, num_bins);
}

template <typename ValueT, typename CounterT>
std::size_t cpu_histogram_typed(const ValueT *values_ptr,
                                CounterT *bins_ptr,
                                std::size_t n,
                                std::size_t num_bins,
                                int max_threads,
                                int target_threads,
                                bool use_parallel) {
  TI_ERROR_IF(!values_ptr || !bins_ptr,
              "CPU native histogram received a null data pointer.");
  if (use_parallel) {
    const auto bytes =
        cpu::aggregation_workspace_bytes<CounterT>(num_bins, target_threads);
    std::vector<CounterT> partial(bytes / sizeof(CounterT), CounterT{});
    auto pool = get_cpu_primitive_thread_pool(max_threads);
    cpu::histogram(values_ptr, bins_ptr, n, num_bins, target_threads,
                   partial.data(), pool);
    return bytes;
  }
  cpu::histogram(values_ptr, bins_ptr, n, num_bins, 1,
                 static_cast<CounterT *>(nullptr), nullptr);
  return 0;
}

template <typename ValueT, typename CounterT>
std::size_t cpu_histogram_strided_typed(const uint8_t *values_ptr,
                                        std::size_t value_stride,
                                        uint8_t *bins_ptr,
                                        std::size_t bin_stride,
                                        std::size_t n,
                                        std::size_t num_bins) {
  TI_ERROR_IF(!values_ptr || !bins_ptr,
              "CPU native strided histogram received a null data pointer.");
  for (std::size_t bin = 0; bin < num_bins; ++bin) {
    *reinterpret_cast<CounterT *>(bins_ptr + bin * bin_stride) = CounterT{};
  }
  for (std::size_t i = 0; i < n; ++i) {
    ValueT bin =
        *reinterpret_cast<const ValueT *>(values_ptr + i * value_stride);
    if (cpu_histogram_valid_bin(bin, num_bins)) {
      auto *counter =
          reinterpret_cast<CounterT *>(bins_ptr +
                                       static_cast<std::size_t>(bin) *
                                           bin_stride);
      *counter += 1;
    }
  }
  return 0;
}
}  // namespace

bool Program::cpu_histogram_available() const {
  return arch_is_cpu(compile_config().arch);
}

std::size_t Program::cpu_histogram_i32_ndarray(Ndarray *values,
                                               Ndarray *bins) {
  return cpu_histogram_ndarray(values, bins, 0, 0);
}

std::size_t Program::cpu_histogram_ndarray(Ndarray *values,
                                           Ndarray *bins,
                                           int value_type,
                                           int bin_type) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native histogram is only available on CPU backends.");
  TI_ERROR_IF(!values || !bins,
              "CPU native histogram received a null ndarray.");
  TI_ERROR_IF(values->shape.size() != 1 || bins->shape.size() != 1,
              "CPU native histogram expects 1D ndarrays.");
  TI_ERROR_IF(value_type != 0 && value_type != 2,
              "CPU native histogram currently supports only i32/u32 bin ids.");
  const std::size_t value_size = value_type == 2 ? sizeof(uint32_t)
                                                 : sizeof(int32_t);
  const std::size_t bin_size = histogram_bin_type_size(bin_type);
  TI_ERROR_IF(bin_size == 0,
              "CPU native histogram currently supports only i32/i64 bins.");
  TI_ERROR_IF(values->get_element_size() != value_size ||
                  bins->get_element_size() != bin_size,
              "CPU native histogram received mismatched value/bin dtypes.");
  TI_ERROR_IF(bins->get_nelement() == 0,
              "CPU native histogram expects at least one bin.");
  if (bin_type == 0) {
    TI_ERROR_IF(values->get_nelement() >
                    static_cast<std::size_t>(
                        std::numeric_limits<int32_t>::max()),
                "CPU native histogram input is too large for i32 bin counts.");
  }

  auto *values_ptr =
      reinterpret_cast<const void *>(get_ndarray_data_ptr_as_int(values));
  auto *bins_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(bins));
  TI_ERROR_IF(!values_ptr || !bins_ptr,
              "CPU native histogram received a null data pointer.");

  const std::size_t n = values->get_nelement();
  const std::size_t num_bins = bins->get_nelement();
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int target_threads = cpu::histogram_partitions(n, num_bins, max_threads);
  const bool use_parallel = target_threads > 1;
  if (value_type == 2 && bin_type == 4) {
    return cpu_histogram_typed(static_cast<const uint32_t *>(values_ptr),
                               static_cast<int64_t *>(bins_ptr), n, num_bins,
                               max_threads, target_threads, use_parallel);
  }
  if (value_type == 2) {
    return cpu_histogram_typed(static_cast<const uint32_t *>(values_ptr),
                               static_cast<int32_t *>(bins_ptr), n, num_bins,
                               max_threads, target_threads, use_parallel);
  }
  if (bin_type == 4) {
    return cpu_histogram_typed(static_cast<const int32_t *>(values_ptr),
                               static_cast<int64_t *>(bins_ptr), n, num_bins,
                               max_threads, target_threads, use_parallel);
  }
  return cpu_histogram_typed(static_cast<const int32_t *>(values_ptr),
                             static_cast<int32_t *>(bins_ptr), n, num_bins,
                             max_threads, target_threads, use_parallel);
}

std::size_t Program::cpu_histogram_dense_field(SNode *values,
                                               SNode *bins,
                                               int value_type,
                                               int bin_type,
                                               std::size_t n,
                                               std::size_t num_bins) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native dense field histogram is only available on CPU "
              "backends.");
  TI_ERROR_IF(!values || !bins,
              "CPU native dense field histogram received a null field.");
  TI_ERROR_IF(value_type != 0 && value_type != 2,
              "CPU native dense field histogram currently supports only "
              "i32/u32 bin ids.");
  const std::size_t value_size = value_type == 2 ? sizeof(uint32_t)
                                                 : sizeof(int32_t);
  const std::size_t bin_size = histogram_bin_type_size(bin_type);
  TI_ERROR_IF(bin_size == 0,
              "CPU native dense field histogram currently supports only "
              "i32/i64 bins.");
  TI_ERROR_IF(num_bins == 0,
              "CPU native dense field histogram expects at least one bin.");
  if (bin_type == 0) {
    TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int32_t>::max()),
                "CPU native dense field histogram input is too large for i32 "
                "bin counts.");
  }
  std::size_t value_stride = 0;
  std::size_t bin_stride = 0;
  const auto *values_ptr = map_cpu_dense_field(
      this, values, value_type, n, "CPU native dense field histogram",
      &value_stride);
  auto *bins_ptr = map_cpu_dense_field(
      this, bins, bin_type, num_bins, "CPU native dense field histogram",
      &bin_stride);
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int target_threads = cpu::histogram_partitions(n, num_bins, max_threads);
  const bool contiguous =
      value_stride == value_size && bin_stride == bin_size;
  const bool use_parallel = contiguous && target_threads > 1;
  if (value_type == 2 && bin_type == 4) {
    if (contiguous) {
      return cpu_histogram_typed(reinterpret_cast<const uint32_t *>(values_ptr),
                                 reinterpret_cast<int64_t *>(bins_ptr), n,
                                 num_bins, max_threads, target_threads,
                                 use_parallel);
    }
    return cpu_histogram_strided_typed<uint32_t, int64_t>(
        values_ptr, value_stride, bins_ptr, bin_stride, n, num_bins);
  }
  if (value_type == 2) {
    if (contiguous) {
      return cpu_histogram_typed(reinterpret_cast<const uint32_t *>(values_ptr),
                                 reinterpret_cast<int32_t *>(bins_ptr), n,
                                 num_bins, max_threads, target_threads,
                                 use_parallel);
    }
    return cpu_histogram_strided_typed<uint32_t, int32_t>(
        values_ptr, value_stride, bins_ptr, bin_stride, n, num_bins);
  }
  if (bin_type == 4) {
    if (contiguous) {
      return cpu_histogram_typed(reinterpret_cast<const int32_t *>(values_ptr),
                                 reinterpret_cast<int64_t *>(bins_ptr), n,
                                 num_bins, max_threads, target_threads,
                                 use_parallel);
    }
    return cpu_histogram_strided_typed<int32_t, int64_t>(
        values_ptr, value_stride, bins_ptr, bin_stride, n, num_bins);
  }
  if (contiguous) {
    return cpu_histogram_typed(reinterpret_cast<const int32_t *>(values_ptr),
                               reinterpret_cast<int32_t *>(bins_ptr), n,
                               num_bins, max_threads, target_threads,
                               use_parallel);
  }
  return cpu_histogram_strided_typed<int32_t, int32_t>(
      values_ptr, value_stride, bins_ptr, bin_stride, n, num_bins);
}

std::size_t Program::cpu_histogram_workspace_bytes() const {
  return 0;
}

}  // namespace taichi::lang
