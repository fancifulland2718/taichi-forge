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

bool Program::cuda_device_histogram_available() const {
#ifdef TI_WITH_CUDA
  return compile_config().arch == Arch::cuda &&
         cuda::driver_hierarchical_available();
#else
  return false;
#endif
}

std::size_t Program::cuda_device_histogram_ndarray(Ndarray *values,
                                                   Ndarray *bins,
                                                   int value_type,
                                                   int bin_type) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA Driver histogram is only available on CUDA.");
  TI_ERROR_IF(!values || !bins,
              "CUDA Driver histogram received a null ndarray.");
  TI_ERROR_IF(values->shape.size() != 1 || bins->shape.size() != 1,
              "CUDA Driver histogram currently expects 1D ndarrays.");
  TI_ERROR_IF(value_type != 0 && value_type != 2,
              "CUDA Driver histogram supports only i32/u32 bin ids.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  const std::size_t bin_size = histogram_bin_type_size(bin_type);
  TI_ERROR_IF(bin_size == 0,
              "CUDA Driver histogram supports only i32/i64 counters.");
  TI_ERROR_IF(values->get_element_size() != value_size ||
                  bins->get_element_size() != bin_size,
              "CUDA Driver histogram received mismatched dtypes.");
  TI_ERROR_IF(bins->get_nelement() == 0,
              "CUDA Driver histogram expects at least one bin.");
  TI_ERROR_IF(values->get_nelement() >
                      static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
                  bins->get_nelement() >
                      static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA Driver histogram supports at most INT_MAX items/bins.");
#ifdef TI_WITH_CUDA
  auto *values_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(values));
  auto *bins_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(bins));
  return cuda::driver_histogram_strided(
      values_ptr, bins_ptr, static_cast<int>(values->get_nelement()),
      static_cast<int>(bins->get_nelement()),
      static_cast<cuda::CudaTransformValueType>(value_type),
      static_cast<cuda::CudaTransformValueType>(bin_type), 0, value_size, 0,
      bin_size, nullptr);
#else
  TI_NOT_IMPLEMENTED;
#endif
}

std::size_t Program::cuda_device_histogram_dense_field(
    SNode *values,
    SNode *bins,
    int value_type,
    int bin_type,
    std::size_t n,
    std::size_t num_bins) {
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA Driver dense field histogram is only available on CUDA.");
  TI_ERROR_IF(!values || !bins,
              "CUDA Driver dense field histogram received a null field.");
  TI_ERROR_IF(value_type != 0 && value_type != 2,
              "CUDA Driver histogram supports only i32/u32 bin ids.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  const std::size_t bin_size = histogram_bin_type_size(bin_type);
  TI_ERROR_IF(bin_size == 0,
              "CUDA Driver histogram supports only i32/i64 counters.");
  TI_ERROR_IF(num_bins == 0,
              "CUDA Driver histogram expects at least one bin.");
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
                  num_bins >
                      static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA Driver histogram supports at most INT_MAX items/bins.");
  const std::size_t value_stride =
      get_dense_field_stride(values, value_size);
  const std::size_t bin_stride = get_dense_field_stride(bins, bin_size);
  TI_ERROR_IF(value_stride < value_size || bin_stride < bin_size,
              "CUDA Driver histogram received an invalid field stride.");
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
                             "CUDA Driver dense field histogram");
  void *bins_ptr = raw_ptr(get_dense_field_device_ptr(bins),
                           "CUDA Driver dense field histogram");
  return cuda::driver_histogram_strided(
      values_ptr, bins_ptr, static_cast<int>(n), static_cast<int>(num_bins),
      static_cast<cuda::CudaTransformValueType>(value_type),
      static_cast<cuda::CudaTransformValueType>(bin_type), 0, value_stride, 0,
      bin_stride, nullptr);
#else
  TI_NOT_IMPLEMENTED;
#endif
}

void Program::cuda_device_histogram_clear_workspace() {
#ifdef TI_WITH_CUDA
  if (compile_config().arch == Arch::cuda) {
    clear_primitive_workspaces_for(PrimitiveWorkspaceBackend::cuda,
                                   PrimitiveWorkspaceFamily::histogram);
  }
#endif
}

std::size_t Program::cuda_device_histogram_workspace_bytes() const {
#ifdef TI_WITH_CUDA
  if (compile_config().arch == Arch::cuda) {
    return static_cast<std::size_t>(
        primitive_workspace_arena_
            .snapshot(PrimitiveWorkspaceBackend::cuda,
                      PrimitiveWorkspaceFamily::histogram)
            .reserved_bytes);
  }
#endif
  return 0;
}

bool Program::cuda_cub_histogram_available() const {
#ifdef TI_WITH_CUDA
  return compile_config().arch == Arch::cuda && cuda::cub_histogram_available();
#else
  return false;
#endif
}

std::size_t Program::cuda_cub_histogram_i32_ndarray(Ndarray *values,
                                                    Ndarray *bins) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  return cuda_cub_histogram_ndarray(values, bins, 0, 0);
}

std::size_t Program::cuda_cub_histogram_ndarray(Ndarray *values,
                                                Ndarray *bins,
                                                int value_type,
                                                int bin_type) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA CUB histogram is only available on CUDA.");
  TI_ERROR_IF(!values || !bins,
              "CUDA CUB histogram received a null ndarray.");
  TI_ERROR_IF(values->shape.size() != 1 || bins->shape.size() != 1,
              "CUDA CUB histogram currently expects 1D ndarrays.");
  TI_ERROR_IF(value_type != 0 && value_type != 2,
              "CUDA CUB histogram currently supports only i32/u32 bin ids.");
  const std::size_t value_size = value_type == 2 ? sizeof(uint32_t)
                                                 : sizeof(int32_t);
  const std::size_t bin_size = histogram_bin_type_size(bin_type);
  TI_ERROR_IF(bin_size == 0,
              "CUDA CUB histogram currently supports only i32/i64 bins.");
  TI_ERROR_IF(values->get_element_size() != value_size ||
                  bins->get_element_size() != bin_size,
              "CUDA CUB histogram received mismatched value/bin dtypes.");
  TI_ERROR_IF(bins->get_nelement() == 0,
              "CUDA CUB histogram expects at least one bin.");
#ifdef TI_WITH_CUDA
  auto values_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(values));
  auto bins_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(bins));
  void *stream = nullptr;
  return cuda::cub_histogram_even(
      values_ptr, bins_ptr, static_cast<int>(values->get_nelement()),
      static_cast<int>(bins->get_nelement()),
      static_cast<cuda::CubHistogramValueType>(value_type),
      static_cast<cuda::CubHistogramBinType>(bin_type),
      stream, &primitive_workspace_arena_);
#else
  TI_ERROR(
      "CUDA CUB histogram requires building Taichi with TI_WITH_CUDA=ON and "
      "TI_WITH_CUDA_TOOLKIT=ON.");
#endif
}

std::size_t Program::cuda_cub_histogram_dense_field(SNode *values,
                                                    SNode *bins,
                                                    int value_type,
                                                    int bin_type,
                                                    std::size_t n,
                                                    std::size_t num_bins) {
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA CUB dense field histogram is only available on CUDA.");
  TI_ERROR_IF(!values || !bins,
              "CUDA CUB dense field histogram received a null field.");
  TI_ERROR_IF(value_type != 0 && value_type != 2,
              "CUDA CUB dense field histogram currently supports only i32/u32 "
              "bin ids.");
  const std::size_t value_size = value_type == 2 ? sizeof(uint32_t)
                                                 : sizeof(int32_t);
  const std::size_t bin_size = histogram_bin_type_size(bin_type);
  TI_ERROR_IF(bin_size == 0,
              "CUDA CUB dense field histogram currently supports only i32/i64 "
              "bins.");
  TI_ERROR_IF(num_bins == 0,
              "CUDA CUB dense field histogram expects at least one bin.");
  const std::size_t value_stride = get_dense_field_stride(values, value_size);
  const std::size_t bin_stride = get_dense_field_stride(bins, bin_size);
  TI_ERROR_IF(value_stride != value_size || bin_stride != bin_size,
              "CUDA CUB dense field histogram requires contiguous dense field "
              "values and bins.");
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
                             "CUDA CUB dense field histogram");
  void *bins_ptr =
      raw_ptr(get_dense_field_device_ptr(bins), "CUDA CUB dense field histogram");
  void *stream = nullptr;
  return cuda::cub_histogram_even(
      values_ptr, bins_ptr, static_cast<int>(n), static_cast<int>(num_bins),
      static_cast<cuda::CubHistogramValueType>(value_type),
      static_cast<cuda::CubHistogramBinType>(bin_type), stream,
      &primitive_workspace_arena_);
#else
  TI_ERROR(
      "CUDA CUB dense field histogram requires building Taichi with "
      "TI_WITH_CUDA=ON and TI_WITH_CUDA_TOOLKIT=ON.");
#endif
}

void Program::cuda_cub_histogram_clear_workspace() {
#ifdef TI_WITH_CUDA
  if (compile_config().arch == Arch::cuda) {
    clear_primitive_workspaces_for(PrimitiveWorkspaceBackend::cuda,
                                   PrimitiveWorkspaceFamily::histogram);
  }
#endif
}

std::size_t Program::cuda_cub_histogram_workspace_bytes() const {
#ifdef TI_WITH_CUDA
  if (compile_config().arch == Arch::cuda) {
    return cuda::cub_histogram_cached_bytes(
        const_cast<PrimitiveWorkspaceArena *>(&primitive_workspace_arena_));
  }
#endif
  return 0;
}

}  // namespace taichi::lang
