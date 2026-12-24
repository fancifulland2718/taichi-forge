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
#ifdef TI_WITH_CUDA
std::size_t cuda_scatter_add_contiguous(void *src,
                                        void *indices,
                                        void *dst,
                                        std::size_t n,
                                        std::size_t dst_n,
                                        int value_type) {
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA scatter-add currently supports at most INT_MAX source "
              "items.");
  TI_ERROR_IF(dst_n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA scatter-add currently supports destination sizes up to "
              "INT_MAX items.");
  void *stream = nullptr;
  const std::size_t value_size = primitive_value_type_size(value_type);
  return cuda::driver_scatter_add_strided(
      src, indices, dst, static_cast<int>(n), static_cast<int>(dst_n),
      static_cast<cuda::CudaTransformValueType>(value_type), 0, value_size, 0,
      sizeof(std::int32_t), 0, value_size, stream);
}
#endif
}  // namespace

bool Program::cuda_device_scatter_add_available() const {
#ifdef TI_WITH_CUDA
  return compile_config().arch == Arch::cuda &&
         cuda::driver_hierarchical_available();
#else
  return false;
#endif
}

std::size_t Program::cuda_device_scatter_add_ndarray(Ndarray *src,
                                                     Ndarray *indices,
                                                     Ndarray *dst,
                                                     int value_type) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA scatter-add is only available on CUDA.");
  TI_ERROR_IF(!src || !indices || !dst,
              "CUDA toolkit scatter-add received a null ndarray.");
  TI_ERROR_IF(src->shape.size() != 1 || indices->shape.size() != 1 ||
                  dst->shape.size() != 1,
              "CUDA toolkit scatter-add currently expects 1D ndarrays.");
  TI_ERROR_IF(src->get_nelement() != indices->get_nelement(),
              "CUDA toolkit scatter-add expects source and indices sizes to "
              "match.");
  TI_ERROR_IF(src->get_element_size() != dst->get_element_size(),
              "CUDA toolkit scatter-add source and destination dtypes differ.");
  const std::size_t expected_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(expected_size == 0,
              "CUDA toolkit scatter-add received an unsupported value type.");
  TI_ERROR_IF(src->get_element_size() != expected_size ||
                  indices->get_element_size() != sizeof(int32_t),
              "CUDA toolkit scatter-add dtype does not match value type or "
              "indices are not i32.");
  TI_ERROR_IF(indices->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA toolkit scatter-add currently supports at most INT_MAX "
              "source items.");
  TI_ERROR_IF(dst->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA toolkit scatter-add currently supports destination sizes "
              "up to INT_MAX items.");
#ifdef TI_WITH_CUDA
  auto *src_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(src));
  auto *indices_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(indices));
  auto *dst_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(dst));
  return cuda_scatter_add_contiguous(src_ptr, indices_ptr, dst_ptr,
                                     indices->get_nelement(),
                                     dst->get_nelement(), value_type);
#else
  TI_ERROR(
      "CUDA scatter-add requires building Taichi with TI_WITH_CUDA=ON and "
      "TI_WITH_CUDA_TOOLKIT=ON.");
#endif
}

std::size_t Program::cuda_device_scatter_add_member_ndarray(
    Ndarray *src,
    Ndarray *indices,
    Ndarray *dst,
    int value_type,
    std::size_t offset,
    std::size_t stride) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA toolkit strided scatter-add is only available on CUDA.");
  check_scatter_add_member_request("CUDA toolkit", src, indices, dst,
                                   value_type, offset, stride);
  TI_ERROR_IF(indices->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA toolkit strided scatter-add currently supports at most "
              "INT_MAX source items.");
  TI_ERROR_IF(dst->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA toolkit strided scatter-add currently supports "
              "destination sizes up to INT_MAX items.");
#ifdef TI_WITH_CUDA
  void *stream = nullptr;
  return cuda::driver_scatter_add_strided(
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(src)),
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(indices)),
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(dst)),
      static_cast<int>(indices->get_nelement()),
      static_cast<int>(dst->get_nelement()),
      static_cast<cuda::CudaTransformValueType>(value_type), offset, stride, 0,
      sizeof(std::int32_t), offset, stride, stream);
#else
  TI_ERROR(
      "CUDA strided scatter-add requires building Taichi with TI_WITH_CUDA=ON "
      "and TI_WITH_CUDA_TOOLKIT=ON.");
#endif
}

std::size_t Program::cuda_device_scatter_add_strided_ndarray(
    Ndarray *src,
    Ndarray *indices,
    Ndarray *dst,
    int value_type,
    std::size_t src_offset,
    std::size_t src_stride,
    std::size_t dst_offset,
    std::size_t dst_stride) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA toolkit strided scatter-add is only available on CUDA.");
  check_scatter_add_strided_request("CUDA toolkit", src, indices, dst,
                                    value_type, src_offset, src_stride,
                                    dst_offset, dst_stride);
  TI_ERROR_IF(indices->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA toolkit strided scatter-add currently supports at most "
              "INT_MAX source items.");
  TI_ERROR_IF(dst->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA toolkit strided scatter-add currently supports "
              "destination sizes up to INT_MAX items.");
#ifdef TI_WITH_CUDA
  void *stream = nullptr;
  return cuda::driver_scatter_add_strided(
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(src)),
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(indices)),
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(dst)),
      static_cast<int>(indices->get_nelement()),
      static_cast<int>(dst->get_nelement()),
      static_cast<cuda::CudaTransformValueType>(value_type), src_offset,
      src_stride, 0, sizeof(std::int32_t), dst_offset, dst_stride, stream);
#else
  TI_ERROR(
      "CUDA strided scatter-add requires building Taichi with TI_WITH_CUDA=ON "
      "and TI_WITH_CUDA_TOOLKIT=ON.");
#endif
}

std::size_t Program::cuda_device_scatter_add_dense_field(SNode *src,
                                                         Ndarray *indices,
                                                         SNode *dst,
                                                         int value_type,
                                                         std::size_t src_n,
                                                         std::size_t dst_n) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA toolkit dense field scatter-add is only available on "
              "CUDA.");
  check_indexed_copy_dense_field_request(this, "CUDA toolkit", src, indices,
                                         dst, value_type, src_n, dst_n, true);
  const std::size_t n = indices->get_nelement();
  if (n == 0 || dst_n == 0) {
    return 0;
  }
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA toolkit dense field scatter-add currently supports at "
              "most INT_MAX source items.");
  TI_ERROR_IF(dst_n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA toolkit dense field scatter-add currently supports "
              "destination sizes up to INT_MAX items.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  const std::size_t src_stride = get_dense_field_stride(src, value_size);
  const std::size_t dst_stride = get_dense_field_stride(dst, value_size);
#ifdef TI_WITH_CUDA
  auto raw_ptr = [this](DevicePtr ptr, const char *op_name) {
    TI_ERROR_IF(!ptr.device, "{} received a null dense field device.", op_name);
    DeviceAllocation alloc{ptr.device, ptr.alloc_id};
    auto *base = program_impl_->get_device_alloc_info_ptr(alloc);
    TI_ERROR_IF(!base, "{} received a null dense field data pointer.", op_name);
    return static_cast<void *>(reinterpret_cast<uint8_t *>(base) + ptr.offset);
  };
  void *src_ptr = raw_ptr(get_dense_field_device_ptr(src),
                          "CUDA toolkit dense field scatter-add");
  auto *indices_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(indices));
  void *dst_ptr = raw_ptr(get_dense_field_device_ptr(dst),
                          "CUDA toolkit dense field scatter-add");
  void *stream = nullptr;
  return cuda::driver_scatter_add_strided(
      src_ptr, indices_ptr, dst_ptr, static_cast<int>(n),
      static_cast<int>(dst_n),
      static_cast<cuda::CudaTransformValueType>(value_type), 0, src_stride, 0,
      sizeof(std::int32_t), 0, dst_stride, stream);
#else
  TI_ERROR(
      "CUDA dense field scatter-add requires building Taichi with "
      "TI_WITH_CUDA=ON and TI_WITH_CUDA_TOOLKIT=ON.");
#endif
}

std::size_t Program::cuda_device_scatter_add_dense_field_indices_field(
    SNode *src,
    SNode *indices,
    SNode *dst,
    int value_type,
    std::size_t src_n,
    std::size_t indices_n,
    std::size_t dst_n) {
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA toolkit dense field scatter-add is only available on "
              "CUDA.");
  check_indexed_copy_dense_field_indices_field_request(
      this, "CUDA toolkit", src, indices, dst, value_type, src_n, indices_n,
      dst_n, true);
  const std::size_t n = indices_n;
  if (n == 0 || dst_n == 0) {
    return 0;
  }
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA toolkit dense field scatter-add currently supports at "
              "most INT_MAX source items.");
  TI_ERROR_IF(dst_n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA toolkit dense field scatter-add currently supports "
              "destination sizes up to INT_MAX items.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  const std::size_t src_stride = get_dense_field_stride(src, value_size);
  const std::size_t indices_stride =
      get_dense_field_stride(indices, sizeof(std::int32_t));
  const std::size_t dst_stride = get_dense_field_stride(dst, value_size);
#ifdef TI_WITH_CUDA
  auto raw_ptr = [this](DevicePtr ptr, const char *op_name) {
    TI_ERROR_IF(!ptr.device, "{} received a null dense field device.", op_name);
    DeviceAllocation alloc{ptr.device, ptr.alloc_id};
    auto *base = program_impl_->get_device_alloc_info_ptr(alloc);
    TI_ERROR_IF(!base, "{} received a null dense field data pointer.", op_name);
    return static_cast<void *>(reinterpret_cast<uint8_t *>(base) + ptr.offset);
  };
  void *src_ptr = raw_ptr(get_dense_field_device_ptr(src),
                          "CUDA toolkit dense field scatter-add");
  void *indices_ptr = raw_ptr(get_dense_field_device_ptr(indices),
                              "CUDA toolkit dense field scatter-add");
  void *dst_ptr = raw_ptr(get_dense_field_device_ptr(dst),
                          "CUDA toolkit dense field scatter-add");
  void *stream = nullptr;
  return cuda::driver_scatter_add_strided(
      src_ptr, indices_ptr, dst_ptr, static_cast<int>(n),
      static_cast<int>(dst_n),
      static_cast<cuda::CudaTransformValueType>(value_type), 0, src_stride, 0,
      indices_stride, 0, dst_stride, stream);
#else
  TI_ERROR(
      "CUDA dense field scatter-add requires building Taichi with "
      "TI_WITH_CUDA=ON and TI_WITH_CUDA_TOOLKIT=ON.");
#endif
}

bool Program::cuda_device_bucket_builder_available() const {
#ifdef TI_WITH_CUDA
  return compile_config().arch == Arch::cuda &&
         cuda::driver_hierarchical_available();
#else
  return false;
#endif
}

std::size_t Program::cuda_device_bucket_builder_i32_ndarray(Ndarray *keys,
                                                            Ndarray *values,
                                                            Ndarray *offsets,
                                                            Ndarray *output,
                                                            Ndarray *cursor) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  return cuda_device_bucket_builder_ndarray(keys, values, offsets, output,
                                            cursor, 0);
}

std::size_t Program::cuda_device_bucket_builder_ndarray(Ndarray *keys,
                                                        Ndarray *values,
                                                        Ndarray *offsets,
                                                        Ndarray *output,
                                                        Ndarray *cursor,
                                                        int value_type) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA toolkit bucket builder is only available on CUDA.");
  TI_ERROR_IF(!keys || !values || !offsets || !output || !cursor,
              "CUDA toolkit bucket builder received a null ndarray.");
  TI_ERROR_IF(keys->shape.size() != 1 || values->shape.size() != 1 ||
                  offsets->shape.size() != 1 || output->shape.size() != 1 ||
                  cursor->shape.size() != 1,
              "CUDA toolkit bucket builder expects 1D ndarrays.");
  TI_ERROR_IF(keys->get_nelement() != values->get_nelement(),
              "CUDA toolkit bucket builder keys and values sizes differ.");
  TI_ERROR_IF(
      offsets->get_nelement() < 2,
      "CUDA toolkit bucket builder offsets must contain num_bins + 1 items.");
  const std::size_t num_bins = offsets->get_nelement() - 1;
  TI_ERROR_IF(cursor->get_nelement() < num_bins,
              "CUDA toolkit bucket builder cursor is smaller than num_bins.");
  TI_ERROR_IF(
      output->get_nelement() < values->get_nelement(),
      "CUDA toolkit bucket builder output is smaller than input values.");
  const std::size_t expected_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(
      expected_size == 0,
      "CUDA toolkit bucket builder received an unsupported value type.");
  const std::size_t item_bytes = values->get_element_size();
  TI_ERROR_IF(
      keys->get_element_size() != sizeof(int32_t) ||
          offsets->get_element_size() != sizeof(int32_t) || item_bytes == 0 ||
          item_bytes % sizeof(uint32_t) != 0 ||
          output->get_element_size() != item_bytes ||
          cursor->get_element_size() != sizeof(int32_t),
      "CUDA toolkit bucket builder dtype does not match value type or "
      "keys/offsets/cursor are not i32, or payload is not 4-byte aligned.");
  TI_ERROR_IF(
      keys->get_nelement() >
              static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
          num_bins > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
          item_bytes / sizeof(uint32_t) >
              static_cast<std::size_t>(std::numeric_limits<int>::max()),
      "CUDA bucket builder exceeds its i32 count or payload-width ABI.");
  const int item_words = static_cast<int>(item_bytes / sizeof(uint32_t));
  // The scatter kernel indexes items, not flattened payload words. Its byte
  // addressing is 64-bit, so n * item_words need not fit in an int.
#ifdef TI_WITH_CUDA
  void *stream = nullptr;
  return cuda::driver_bucket_builder_strided(
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(keys)),
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(values)),
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(offsets)),
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(output)),
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(cursor)),
      static_cast<int>(keys->get_nelement()), static_cast<int>(num_bins),
      item_words, 0, sizeof(std::int32_t), 0, item_bytes, 0,
      sizeof(std::int32_t), 0, item_bytes, stream, &primitive_workspace_arena_);
#else
  TI_ERROR(
      "CUDA bucket builder requires building Taichi with TI_WITH_CUDA=ON and "
      "TI_WITH_CUDA_TOOLKIT=ON.");
#endif
}

std::size_t Program::cuda_device_bucket_builder_dense_field(
    SNode *keys,
    SNode *values,
    SNode *offsets,
    SNode *output,
    Ndarray *cursor,
    int value_type,
    std::size_t n,
    std::size_t num_bins) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA toolkit dense field bucket builder is only available on "
              "CUDA.");
  TI_ERROR_IF(!keys || !values || !offsets || !output || !cursor,
              "CUDA toolkit dense field bucket builder received a null input.");
  TI_ERROR_IF(num_bins == 0,
              "CUDA toolkit dense field bucket builder expects at least one "
              "bucket.");
  TI_ERROR_IF(cursor->shape.size() != 1 || cursor->get_nelement() < num_bins ||
                  cursor->get_element_size() != sizeof(int32_t),
              "CUDA toolkit dense field bucket builder cursor must be a 1D "
              "i32 ndarray with at least num_bins items.");
  const std::size_t item_bytes = primitive_value_type_size(value_type);
  TI_ERROR_IF(item_bytes == 0 || item_bytes % sizeof(uint32_t) != 0,
              "CUDA toolkit dense field bucket builder received an unsupported "
              "value type.");
  const std::size_t keys_stride = get_dense_field_stride(keys, sizeof(int32_t));
  const std::size_t values_stride = get_dense_field_stride(values, item_bytes);
  const std::size_t offsets_stride =
      get_dense_field_stride(offsets, sizeof(int32_t));
  const std::size_t output_stride = get_dense_field_stride(output, item_bytes);
  TI_ERROR_IF(keys_stride != sizeof(int32_t) || values_stride != item_bytes ||
                  offsets_stride != sizeof(int32_t) ||
                  output_stride != item_bytes,
              "CUDA toolkit dense field bucket builder requires contiguous "
              "keys, values, offsets, and output fields.");
  TI_ERROR_IF(
      n > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
          num_bins > static_cast<std::size_t>(std::numeric_limits<int>::max()),
      "CUDA dense field bucket builder input is too large for int "
      "launch parameters.");
  const int item_words = static_cast<int>(item_bytes / sizeof(uint32_t));
#ifdef TI_WITH_CUDA
  auto raw_ptr = [this](DevicePtr ptr, const char *op_name) {
    TI_ERROR_IF(!ptr.device, "{} received a null dense field device.", op_name);
    DeviceAllocation alloc{ptr.device, ptr.alloc_id};
    auto *base = program_impl_->get_device_alloc_info_ptr(alloc);
    TI_ERROR_IF(!base, "{} received a null dense field data pointer.", op_name);
    return static_cast<void *>(reinterpret_cast<uint8_t *>(base) + ptr.offset);
  };
  void *keys_ptr = raw_ptr(get_dense_field_device_ptr(keys),
                           "CUDA toolkit dense field bucket builder");
  void *values_ptr = raw_ptr(get_dense_field_device_ptr(values),
                             "CUDA toolkit dense field bucket builder");
  void *offsets_ptr = raw_ptr(get_dense_field_device_ptr(offsets),
                              "CUDA toolkit dense field bucket builder");
  void *output_ptr = raw_ptr(get_dense_field_device_ptr(output),
                             "CUDA toolkit dense field bucket builder");
  void *cursor_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(cursor));
  void *stream = nullptr;
  return cuda::driver_bucket_builder_strided(
      keys_ptr, values_ptr, offsets_ptr, output_ptr, cursor_ptr,
      static_cast<int>(n), static_cast<int>(num_bins), item_words, 0,
      keys_stride, 0, values_stride, 0, offsets_stride, 0, output_stride,
      stream, &primitive_workspace_arena_);
#else
  TI_ERROR(
      "CUDA dense field bucket builder requires building Taichi with "
      "TI_WITH_CUDA=ON and TI_WITH_CUDA_TOOLKIT=ON.");
#endif
}

bool Program::cuda_device_grouped_reduce_available() const {
#ifdef TI_WITH_CUDA
  return compile_config().arch == Arch::cuda &&
         cuda::driver_hierarchical_available();
#else
  return false;
#endif
}

std::size_t Program::cuda_device_grouped_reduce_i32_atomic_ndarray(
    Ndarray *keys,
    Ndarray *values,
    Ndarray *output,
    int op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  return cuda_device_grouped_reduce_atomic_ndarray(keys, values, output, 0, op);
}

std::size_t Program::cuda_device_grouped_reduce_atomic_ndarray(Ndarray *keys,
                                                               Ndarray *values,
                                                               Ndarray *output,
                                                               int value_type,
                                                               int op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA grouped reduce is only available on CUDA.");
  TI_ERROR_IF(!keys || !values || !output,
              "CUDA grouped reduce received a null ndarray.");
  TI_ERROR_IF(keys->shape.size() != 1 || values->shape.size() != 1 ||
                  output->shape.size() != 1,
              "CUDA grouped reduce expects 1D ndarrays.");
  TI_ERROR_IF(keys->get_nelement() != values->get_nelement(),
              "CUDA grouped reduce keys and values sizes differ.");
  TI_ERROR_IF(output->get_nelement() == 0,
              "CUDA grouped reduce output must contain at least one group.");
  const std::size_t num_groups = output->get_nelement();
  const std::size_t expected_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(expected_size == 0,
              "CUDA grouped reduce received an unsupported value type.");
  TI_ERROR_IF(keys->get_element_size() != sizeof(int32_t) ||
                  values->get_element_size() != expected_size ||
                  output->get_element_size() != expected_size,
              "CUDA grouped reduce value type or i32 key size mismatch.");
  TI_ERROR_IF(op != 0, "CUDA grouped reduce currently supports only sum.");
  TI_ERROR_IF(
      keys->get_nelement() >
              static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
          num_groups >
              static_cast<std::size_t>(std::numeric_limits<int>::max()),
      "CUDA grouped reduce input is too large for int launch parameters.");
#ifdef TI_WITH_CUDA
  void *stream = nullptr;
  return cuda::driver_grouped_reduce_strided(
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(keys)),
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(values)),
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(output)),
      static_cast<int>(keys->get_nelement()), static_cast<int>(num_groups),
      static_cast<cuda::CudaTransformValueType>(value_type), 0,
      sizeof(std::int32_t), 0, expected_size, 0, expected_size, stream);
#else
  TI_ERROR(
      "CUDA grouped reduce requires building Taichi with TI_WITH_CUDA=ON and "
      "TI_WITH_CUDA_TOOLKIT=ON.");
#endif
}

std::size_t Program::cuda_device_grouped_reduce_atomic_dense_field(
    SNode *keys,
    SNode *values,
    SNode *output,
    int value_type,
    std::size_t n,
    std::size_t num_groups,
    int op) {
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA dense field grouped reduce is only available on CUDA.");
  TI_ERROR_IF(!keys || !values || !output,
              "CUDA dense field grouped reduce received a null field.");
  TI_ERROR_IF(num_groups == 0,
              "CUDA dense field grouped reduce output must contain at least "
              "one group.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CUDA dense field grouped reduce received an unsupported value "
              "type.");
  const std::size_t keys_stride = get_dense_field_stride(keys, sizeof(int32_t));
  const std::size_t values_stride = get_dense_field_stride(values, value_size);
  const std::size_t output_stride = get_dense_field_stride(output, value_size);
  TI_ERROR_IF(keys_stride < sizeof(int32_t) || values_stride < value_size ||
                  output_stride < value_size,
              "CUDA dense field grouped reduce received an invalid stride.");
  TI_ERROR_IF(op != 0, "CUDA dense field grouped reduce supports only sum.");
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
                  num_groups >
                      static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA dense field grouped reduce input is too large for int "
              "launch parameters.");
#ifdef TI_WITH_CUDA
  auto raw_ptr = [this](DevicePtr ptr, const char *op_name) {
    TI_ERROR_IF(!ptr.device, "{} received a null dense field device.", op_name);
    DeviceAllocation alloc{ptr.device, ptr.alloc_id};
    auto *base = program_impl_->get_device_alloc_info_ptr(alloc);
    TI_ERROR_IF(!base, "{} received a null dense field data pointer.", op_name);
    return static_cast<void *>(reinterpret_cast<uint8_t *>(base) + ptr.offset);
  };
  void *keys_ptr = raw_ptr(get_dense_field_device_ptr(keys),
                           "CUDA dense field grouped reduce");
  void *values_ptr = raw_ptr(get_dense_field_device_ptr(values),
                             "CUDA dense field grouped reduce");
  void *output_ptr = raw_ptr(get_dense_field_device_ptr(output),
                             "CUDA dense field grouped reduce");
  void *stream = nullptr;
  return cuda::driver_grouped_reduce_strided(
      keys_ptr, values_ptr, output_ptr, static_cast<int>(n),
      static_cast<int>(num_groups),
      static_cast<cuda::CudaTransformValueType>(value_type), 0, keys_stride, 0,
      values_stride, 0, output_stride, stream);
#else
  TI_ERROR(
      "CUDA dense field grouped reduce requires building Taichi with "
      "TI_WITH_CUDA=ON and TI_WITH_CUDA_TOOLKIT=ON.");
#endif
}

std::size_t Program::cuda_device_grouped_reduce_atomic_member_ndarray(
    Ndarray *keys,
    Ndarray *values,
    Ndarray *output,
    int value_type,
    std::size_t offset,
    std::size_t stride,
    int op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA strided grouped reduce is only available on CUDA.");
  check_grouped_reduce_member_request("CUDA", keys, values, output, value_type,
                                      offset, stride, op);
  const std::size_t num_groups = output->get_nelement();
  TI_ERROR_IF(keys->get_nelement() > static_cast<std::size_t>(
                                         std::numeric_limits<int>::max()) ||
                  num_groups >
                      static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA strided grouped reduce input is too large for int launch "
              "parameters.");
#ifdef TI_WITH_CUDA
  void *stream = nullptr;
  return cuda::driver_grouped_reduce_strided(
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(keys)),
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(values)),
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(output)),
      static_cast<int>(keys->get_nelement()), static_cast<int>(num_groups),
      static_cast<cuda::CudaTransformValueType>(value_type), 0,
      sizeof(std::int32_t), offset, stride, offset, stride, stream);
#else
  TI_ERROR(
      "CUDA strided grouped reduce requires building Taichi with "
      "TI_WITH_CUDA=ON and TI_WITH_CUDA_TOOLKIT=ON.");
#endif
}

std::size_t Program::cuda_device_grouped_reduce_atomic_strided_ndarray(
    Ndarray *keys,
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
  return cuda_device_grouped_reduce_atomic_strided_keys_ndarray(
      keys, values, output, value_type, 0, sizeof(int32_t), values_offset,
      values_stride, output_offset, output_stride, op);
}

std::size_t Program::cuda_device_grouped_reduce_atomic_strided_keys_ndarray(
    Ndarray *keys,
    Ndarray *values,
    Ndarray *output,
    int value_type,
    std::size_t keys_offset,
    std::size_t keys_stride,
    std::size_t values_offset,
    std::size_t values_stride,
    std::size_t output_offset,
    std::size_t output_stride,
    int op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA strided grouped reduce is only available on CUDA.");
  check_grouped_reduce_strided_keys_request(
      "CUDA", keys, values, output, value_type, keys_offset, keys_stride,
      values_offset, values_stride, output_offset, output_stride, op);
  const std::size_t num_groups = output->get_nelement();
  TI_ERROR_IF(keys->get_nelement() > static_cast<std::size_t>(
                                         std::numeric_limits<int>::max()) ||
                  num_groups >
                      static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA strided grouped reduce input is too large for int launch "
              "parameters.");
#ifdef TI_WITH_CUDA
  void *stream = nullptr;
  return cuda::driver_grouped_reduce_strided(
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(keys)),
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(values)),
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(output)),
      static_cast<int>(keys->get_nelement()), static_cast<int>(num_groups),
      static_cast<cuda::CudaTransformValueType>(value_type), keys_offset,
      keys_stride, values_offset, values_stride, output_offset, output_stride,
      stream);
#else
  TI_ERROR(
      "CUDA strided grouped reduce requires building Taichi with "
      "TI_WITH_CUDA=ON and TI_WITH_CUDA_TOOLKIT=ON.");
#endif
}

std::size_t Program::cuda_device_grouped_reduce_i32_ndarray(Ndarray *keys,
                                                            Ndarray *values,
                                                            Ndarray *output,
                                                            Ndarray *offsets,
                                                            Ndarray *scratch,
                                                            Ndarray *cursor,
                                                            int op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  return cuda_device_grouped_reduce_ndarray(keys, values, output, offsets,
                                            scratch, cursor, 0, op);
}

std::size_t Program::cuda_device_grouped_reduce_ndarray(Ndarray *keys,
                                                        Ndarray *values,
                                                        Ndarray *output,
                                                        Ndarray *offsets,
                                                        Ndarray *scratch,
                                                        Ndarray *cursor,
                                                        int value_type,
                                                        int op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA grouped reduce is only available on CUDA.");
  TI_ERROR_IF(!keys || !values || !output || !offsets || !scratch || !cursor,
              "CUDA grouped reduce received a null ndarray.");
  TI_ERROR_IF(keys->shape.size() != 1 || values->shape.size() != 1 ||
                  output->shape.size() != 1 || offsets->shape.size() != 1 ||
                  scratch->shape.size() != 1 || cursor->shape.size() != 1,
              "CUDA grouped reduce expects 1D ndarrays.");
  TI_ERROR_IF(keys->get_nelement() != values->get_nelement(),
              "CUDA grouped reduce keys and values sizes differ.");
  TI_ERROR_IF(output->get_nelement() == 0,
              "CUDA grouped reduce output must contain at least one group.");
  const std::size_t num_groups = output->get_nelement();
  TI_ERROR_IF(offsets->get_nelement() < num_groups + 1,
              "CUDA grouped reduce offsets must contain num_groups + 1 items.");
  TI_ERROR_IF(scratch->get_nelement() < values->get_nelement(),
              "CUDA grouped reduce scratch is smaller than input values.");
  TI_ERROR_IF(cursor->get_nelement() < num_groups,
              "CUDA grouped reduce cursor is smaller than num_groups.");
  const std::size_t expected_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(expected_size == 0,
              "CUDA grouped reduce received an unsupported value type.");
  TI_ERROR_IF(keys->get_element_size() != sizeof(int32_t) ||
                  values->get_element_size() != expected_size ||
                  output->get_element_size() != expected_size ||
                  offsets->get_element_size() != sizeof(int32_t) ||
                  scratch->get_element_size() != expected_size ||
                  cursor->get_element_size() != sizeof(int32_t),
              "CUDA grouped reduce value type or i32 metadata size mismatch.");
  TI_ERROR_IF(op != 0, "CUDA grouped reduce currently supports only sum.");
  TI_ERROR_IF(
      keys->get_nelement() >
              static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
          num_groups >
              static_cast<std::size_t>(std::numeric_limits<int>::max()),
      "CUDA grouped reduce input is too large for int launch parameters.");
#ifdef TI_WITH_CUDA
  void *stream = nullptr;
  return cuda::driver_grouped_reduce_strided(
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(keys)),
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(values)),
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(output)),
      static_cast<int>(keys->get_nelement()), static_cast<int>(num_groups),
      static_cast<cuda::CudaTransformValueType>(value_type), 0,
      sizeof(std::int32_t), 0, expected_size, 0, expected_size, stream);
#else
  TI_ERROR(
      "CUDA grouped reduce requires building Taichi with TI_WITH_CUDA=ON and "
      "TI_WITH_CUDA_TOOLKIT=ON.");
#endif
}

std::size_t Program::cuda_device_grouped_reduce_segmented_strided_keys_ndarray(
    Ndarray *keys,
    Ndarray *values,
    Ndarray *output,
    Ndarray *offsets,
    Ndarray *scratch,
    Ndarray *cursor,
    int value_type,
    std::size_t keys_offset,
    std::size_t keys_stride,
    std::size_t values_offset,
    std::size_t values_stride,
    std::size_t output_offset,
    std::size_t output_stride,
    int op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA strided segmented grouped reduce is only available on "
              "CUDA.");
  TI_ERROR_IF(!offsets || !scratch || !cursor,
              "CUDA strided segmented grouped reduce received a null "
              "workspace ndarray.");
  check_grouped_reduce_strided_keys_request(
      "CUDA", keys, values, output, value_type, keys_offset, keys_stride,
      values_offset, values_stride, output_offset, output_stride, op);
  const std::size_t n = keys->get_nelement();
  const std::size_t num_groups = output->get_nelement();
  TI_ERROR_IF(offsets->shape.size() != 1 || scratch->shape.size() != 1 ||
                  cursor->shape.size() != 1,
              "CUDA strided segmented grouped reduce workspace expects 1D "
              "ndarrays.");
  TI_ERROR_IF(offsets->get_nelement() < num_groups + 1,
              "CUDA strided segmented grouped reduce offsets must contain "
              "num_groups + 1 items.");
  TI_ERROR_IF(scratch->get_nelement() < n,
              "CUDA strided segmented grouped reduce scratch is smaller than "
              "input values.");
  TI_ERROR_IF(cursor->get_nelement() < num_groups,
              "CUDA strided segmented grouped reduce cursor is smaller than "
              "num_groups.");
  const std::size_t expected_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(
      offsets->get_element_size() != sizeof(int32_t) ||
          scratch->get_element_size() != expected_size ||
          cursor->get_element_size() != sizeof(int32_t),
      "CUDA strided segmented grouped reduce workspace dtype mismatch.");
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
                  num_groups >
                      static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA strided segmented grouped reduce input is too large for "
              "int launch parameters.");
#ifdef TI_WITH_CUDA
  void *stream = nullptr;
  return cuda::driver_grouped_reduce_strided(
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(keys)),
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(values)),
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(output)),
      static_cast<int>(n), static_cast<int>(num_groups),
      static_cast<cuda::CudaTransformValueType>(value_type), keys_offset,
      keys_stride, values_offset, values_stride, output_offset, output_stride,
      stream);
#else
  TI_ERROR(
      "CUDA strided segmented grouped reduce requires building Taichi with "
      "TI_WITH_CUDA=ON and TI_WITH_CUDA_TOOLKIT=ON.");
#endif
}

bool Program::cuda_sparse_assembly_available() const {
#ifdef TI_WITH_CUDA
  return compile_config().arch == Arch::cuda &&
         cuda::driver_hierarchical_available();
#else
  return false;
#endif
}

CudaSparseAssemblyDispatchInfo Program::cuda_sparse_assemble_csr(
    Ndarray *packed_triplets,
    Ndarray *triplet_rows,
    Ndarray *triplet_columns,
    Ndarray *triplet_values,
    Ndarray *sorted_keys,
    Ndarray *sorted_values,
    Ndarray *segment_ids,
    Ndarray *unique_keys,
    Ndarray *segment_offsets,
    Ndarray *unique_values,
    Ndarray *row_offsets,
    Ndarray *column_indices,
    Ndarray *active_count,
    Ndarray *control,
    std::size_t capacity,
    std::size_t rows,
    std::size_t cols) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(!cuda_sparse_assembly_available(),
              "CUDA sparse assembly requires the Driver hierarchical "
              "primitive provider.");
  TI_ERROR_IF(capacity == 0 ||
                  capacity >=
                      static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA sparse assembly capacity must be in [1, INT_MAX).");
  TI_ERROR_IF(rows == 0 || cols == 0 ||
                  rows >=
                      static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
                  cols >
                      static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA sparse assembly rows must be in [1, INT_MAX), and "
              "columns in [1, INT_MAX].");
  const bool packed_input = packed_triplets != nullptr;
  TI_ERROR_IF(
      packed_input
          ? (triplet_rows || triplet_columns || triplet_values)
          : (!triplet_rows || !triplet_columns || !triplet_values),
      "CUDA sparse assembly requires exactly one input layout: packed "
      "builder storage or three separate triplet arrays.");
  std::vector<Ndarray *> arrays{
      sorted_keys,     sorted_values,  segment_ids, unique_keys,
      segment_offsets, unique_values,  row_offsets, column_indices,
      active_count,    control};
  if (packed_input) {
    arrays.push_back(packed_triplets);
  } else {
    arrays.push_back(triplet_rows);
    arrays.push_back(triplet_columns);
    arrays.push_back(triplet_values);
  }
  for (Ndarray *array : arrays) {
    TI_ERROR_IF(!array, "CUDA sparse assembly received a null ndarray.");
    TI_ERROR_IF(array->shape.size() != 1 ||
                    !array->get_element_shape().empty(),
                "CUDA sparse assembly expects scalar 1D ndarrays.");
  }
  auto check_array = [](const char *name, Ndarray *array, DataType dtype,
                        std::size_t count, std::size_t item_bytes) {
    TI_ERROR_IF(array->get_element_data_type() != dtype ||
                    array->get_nelement() != count ||
                    array->get_element_size() != item_bytes,
                "CUDA sparse assembly {} has an unexpected dtype, shape, or "
                "byte width; expected exactly {} scalar entries.",
                name, count);
  };
  if (packed_input) {
    check_array("packed triplets", packed_triplets, PrimitiveType::f32,
                capacity * 3 + 2, sizeof(float32));
  } else {
    check_array("triplet rows", triplet_rows, PrimitiveType::i32, capacity,
                sizeof(int32_t));
    check_array("triplet columns", triplet_columns, PrimitiveType::i32,
                capacity, sizeof(int32_t));
    check_array("triplet values", triplet_values, PrimitiveType::f32,
                capacity, sizeof(float32));
  }
  check_array("sorted keys", sorted_keys, PrimitiveType::u64, capacity,
              sizeof(uint64_t));
  check_array("sorted values", sorted_values, PrimitiveType::f32, capacity,
              sizeof(float32));
  check_array("segment ids", segment_ids, PrimitiveType::i32, capacity,
              sizeof(int32_t));
  check_array("unique keys", unique_keys, PrimitiveType::u64, capacity,
              sizeof(uint64_t));
  check_array("segment offsets", segment_offsets, PrimitiveType::i32,
              capacity + 1, sizeof(int32_t));
  check_array("unique values", unique_values, PrimitiveType::f32, capacity,
              sizeof(float32));
  check_array("row offsets", row_offsets, PrimitiveType::i32, rows + 1,
              sizeof(int32_t));
  check_array("column indices", column_indices, PrimitiveType::i32, capacity,
              sizeof(int32_t));
  check_array("active count", active_count, PrimitiveType::i32, 1,
              sizeof(int32_t));
  check_array("control", control, PrimitiveType::i32, 2, sizeof(int32_t));

  std::vector<DeviceAllocation> allocs(arrays.size());
  for (std::size_t i = 0; i < arrays.size(); ++i) {
    allocs[i] = arrays[i]->get_device_allocation();
    for (std::size_t j = 0; j < i; ++j) {
      TI_ERROR_IF(allocs[i] == allocs[j],
                  "CUDA sparse assembly buffers must not alias.");
    }
  }

#ifdef TI_WITH_CUDA
  auto ptr = [this](Ndarray *array) {
    return reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(array));
  };
  constexpr auto i32_type = cuda::CudaTransformValueType::i32;
  constexpr auto u64_key_type = cuda::CudaDriverSortKeyType::u64;
  void *stream = nullptr;
  const int capacity_i = static_cast<int>(capacity);
  const int rows_i = static_cast<int>(rows);
  const int cols_i = static_cast<int>(cols);

  cuda::driver_zero_strided(ptr(control), 2, i32_type, 0, sizeof(int32_t),
                            stream);
  if (packed_input) {
    cuda::driver_sparse_assembly_pack_packed_validate(
        ptr(packed_triplets), ptr(sorted_keys), ptr(sorted_values),
        ptr(active_count), ptr(control), capacity_i, rows_i, cols_i, stream);
  } else {
    cuda::driver_sparse_assembly_pack_validate(
        ptr(triplet_rows), ptr(triplet_columns), ptr(triplet_values),
        ptr(sorted_keys), ptr(sorted_values), ptr(active_count), ptr(control),
        capacity_i, rows_i, cols_i, stream);
  }

  CudaSparseAssemblyDispatchInfo result;
  result.radix_sort_workspace_bytes =
      cuda::driver_stable_radix_sort_strided(
          ptr(sorted_keys), ptr(sorted_values), capacity_i, u64_key_type, 1, 0,
          sizeof(uint64_t), 0, sizeof(float32), true, 0, stream,
          &primitive_workspace_arena_);

  cuda::driver_sparse_assembly_mark_segments(
      ptr(sorted_keys), ptr(segment_ids), ptr(active_count), ptr(control),
      capacity_i, stream);
  result.scan_workspace_bytes = cuda::driver_inclusive_scan_strided(
      ptr(segment_ids), capacity_i, i32_type, 0, sizeof(int32_t), false,
      stream, &primitive_workspace_arena_);
  cuda::driver_sparse_assembly_scatter_segments(
      ptr(sorted_keys), ptr(segment_ids), ptr(unique_keys),
      ptr(segment_offsets), ptr(active_count), ptr(control), capacity_i,
      stream);
  cuda::driver_sparse_assembly_reduce_segments(
      ptr(sorted_values), ptr(segment_offsets), ptr(unique_values),
      ptr(active_count), ptr(control), capacity_i, stream);

  cuda::driver_zero_strided(ptr(row_offsets), rows_i + 1, i32_type, 0,
                            sizeof(int32_t), stream);
  cuda::driver_sparse_assembly_emit_csr(
      ptr(unique_keys), ptr(row_offsets), ptr(column_indices),
      ptr(active_count), ptr(control), capacity_i, rows_i, cols_i, stream);
  result.scan_workspace_bytes = cuda::driver_inclusive_scan_strided(
      ptr(row_offsets), rows_i + 1, i32_type, 0, sizeof(int32_t), false,
      stream, &primitive_workspace_arena_);
  cuda::driver_sparse_assembly_finalize_control(
      ptr(active_count), ptr(control), capacity_i, stream);
  // Driver workspaces retain every replaced generation until Program
  // teardown. Growth therefore does not require an assembly-local sync.
  result.workspace_growth_synchronized = false;
  return result;
#else
  TI_NOT_IMPLEMENTED;
#endif
}

}  // namespace taichi::lang
