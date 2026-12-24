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

bool Program::cuda_device_indexed_copy_available() const {
#ifdef TI_WITH_CUDA
  return compile_config().arch == Arch::cuda &&
         cuda::driver_indexed_copy_available();
#else
  return false;
#endif
}

bool Program::cuda_device_indexed_copy_payload_available(
    std::size_t item_bytes) const {
#ifdef TI_WITH_CUDA
  return compile_config().arch == Arch::cuda && item_bytes != 0 &&
         item_bytes % sizeof(uint32_t) == 0 &&
         cuda::driver_indexed_copy_available();
#else
  return false;
#endif
}

std::size_t Program::cuda_device_gather_ndarray(Ndarray *src,
                                                Ndarray *indices,
                                                Ndarray *dst) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA device gather is only available on CUDA.");
  TI_ERROR_IF(!src || !indices || !dst,
              "CUDA device gather received a null ndarray.");
  TI_ERROR_IF(src->shape.size() != 1 || indices->shape.size() != 1 ||
                  dst->shape.size() != 1,
              "CUDA device gather currently expects 1D ndarrays.");
  TI_ERROR_IF(indices->get_nelement() != dst->get_nelement(),
              "CUDA device gather expects indices and destination sizes to "
              "match.");
  TI_ERROR_IF(src->get_element_size() != dst->get_element_size(),
              "CUDA device gather source and destination dtypes differ.");
  const std::size_t item_bytes = src->get_element_size();
  TI_ERROR_IF(item_bytes == 0 || item_bytes % sizeof(uint32_t) != 0 ||
                  indices->get_element_size() != sizeof(int32_t),
              "CUDA device gather currently expects 4-byte aligned values and "
              "i32 indices.");
  TI_ERROR_IF(indices->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA device gather currently supports at most INT_MAX items.");
  TI_ERROR_IF(src->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA device gather currently supports source sizes up to "
              "INT_MAX items.");
#ifdef TI_WITH_CUDA
  auto *src_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(src));
  auto *indices_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(indices));
  auto *dst_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(dst));
  const int item_words = static_cast<int>(item_bytes / sizeof(uint32_t));
  TI_ERROR_IF(indices->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max() /
                                           item_words),
              "CUDA device gather word count exceeds INT_MAX.");
  return cuda::driver_indexed_copy(
      src_ptr, indices_ptr, dst_ptr,
      static_cast<int>(indices->get_nelement()),
      static_cast<int>(src->get_nelement()), item_words,
      cuda::CudaIndexedCopyOp::gather, nullptr);
#else
  TI_ERROR("CUDA device gather requires TI_WITH_CUDA=ON.");
#endif
}

std::size_t Program::cuda_device_gather_strided_ndarray(
    Ndarray *src,
    Ndarray *indices,
    Ndarray *dst,
    std::size_t item_bytes,
    std::size_t src_offset,
    std::size_t src_stride,
    std::size_t dst_offset,
    std::size_t dst_stride) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA device strided gather is only available on CUDA.");
  check_indexed_copy_strided_request("CUDA", src, indices, dst, item_bytes,
                                     src_offset, src_stride, dst_offset,
                                     dst_stride, false);
  TI_ERROR_IF(indices->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA device strided gather currently supports at most INT_MAX "
              "items.");
  TI_ERROR_IF(src->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA device strided gather currently supports source sizes up "
              "to INT_MAX items.");
#ifdef TI_WITH_CUDA
  TI_ERROR_IF(!cuda::driver_indexed_copy_available(),
              "CUDA Driver indexed-copy provider is unavailable.");
  auto *src_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(src));
  auto *indices_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(indices));
  auto *dst_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(dst));
  const int item_words = static_cast<int>(item_bytes / sizeof(uint32_t));
  TI_ERROR_IF(indices->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max() /
                                           item_words),
              "CUDA device strided gather word count exceeds INT_MAX.");
  return cuda::driver_indexed_copy_strided(
      src_ptr, indices_ptr, dst_ptr, static_cast<int>(indices->get_nelement()),
      static_cast<int>(src->get_nelement()), item_words,
      src_offset / sizeof(uint32_t), src_stride / sizeof(uint32_t),
      dst_offset / sizeof(uint32_t), dst_stride / sizeof(uint32_t),
      cuda::CudaIndexedCopyOp::gather, nullptr);
#else
  TI_ERROR("CUDA device strided gather requires TI_WITH_CUDA=ON.");
#endif
}

std::size_t Program::cuda_device_gather_dense_field(SNode *src,
                                                    Ndarray *indices,
                                                    SNode *dst,
                                                    int value_type,
                                                    std::size_t src_n,
                                                    std::size_t dst_n) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA device dense field gather is only available on CUDA.");
  check_indexed_copy_dense_field_request(this, "CUDA", src, indices, dst,
                                         value_type, src_n, dst_n, false);
  const std::size_t n = indices->get_nelement();
  if (n == 0) {
    return 0;
  }
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA device dense field gather currently supports at most "
              "INT_MAX items.");
  TI_ERROR_IF(src_n >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA device dense field gather supports source sizes up to "
              "INT_MAX items.");
  const std::size_t item_bytes = primitive_value_type_size(value_type);
  const std::size_t src_stride = get_dense_field_stride(src, item_bytes);
  const std::size_t dst_stride = get_dense_field_stride(dst, item_bytes);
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
  void *src_ptr =
      raw_ptr(get_dense_field_device_ptr(src), "CUDA dense field gather");
  auto *indices_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(indices));
  void *dst_ptr =
      raw_ptr(get_dense_field_device_ptr(dst), "CUDA dense field gather");
  const int item_words = static_cast<int>(item_bytes / sizeof(uint32_t));
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max() /
                                           item_words),
              "CUDA device dense field gather word count exceeds INT_MAX.");
  if (src_stride == item_bytes && dst_stride == item_bytes) {
    return cuda::driver_indexed_copy(
        src_ptr, indices_ptr, dst_ptr, static_cast<int>(n),
        static_cast<int>(src_n), item_words,
        cuda::CudaIndexedCopyOp::gather, nullptr);
  }
  TI_ERROR_IF(!cuda::driver_indexed_copy_available(),
              "CUDA Driver indexed-copy provider is unavailable.");
  return cuda::driver_indexed_copy_strided(
      src_ptr, indices_ptr, dst_ptr, static_cast<int>(n),
      static_cast<int>(src_n), item_words, 0, src_stride / sizeof(uint32_t), 0,
      dst_stride / sizeof(uint32_t), cuda::CudaIndexedCopyOp::gather, nullptr);
#else
  TI_ERROR("CUDA device dense field gather requires TI_WITH_CUDA=ON.");
#endif
}

std::size_t Program::cuda_device_gather_dense_field_packed(SNode *src,
                                                           Ndarray *indices,
                                                           SNode *dst,
                                                           int value_type,
                                                           std::size_t src_n,
                                                           std::size_t dst_n,
                                                           int lane_count) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA device packed dense field gather is only available on "
              "CUDA.");
  TI_ERROR_IF(!indices || indices->shape.size() != 1 ||
                  indices->get_nelement() != dst_n ||
                  indices->get_element_size() != sizeof(int32_t),
              "CUDA device packed dense field gather expects 1D i32 indices "
              "matching destination size.");
  const std::size_t n = indices->get_nelement();
  if (n == 0) {
    return 0;
  }
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
                  src_n >
                      static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA device packed dense field gather currently supports up to "
              "INT_MAX items.");
  const std::size_t item_bytes =
      dense_field_packed_bytes(value_type, 1, lane_count,
                               "CUDA packed dense field gather");
  check_dense_field_packed_stride(this, src, value_type, lane_count,
                                  "CUDA packed dense field gather");
  check_dense_field_packed_stride(this, dst, value_type, lane_count,
                                  "CUDA packed dense field gather");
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
  void *src_ptr = raw_ptr(get_dense_field_device_ptr(src),
                          "CUDA packed dense field gather");
  auto *indices_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(indices));
  void *dst_ptr = raw_ptr(get_dense_field_device_ptr(dst),
                          "CUDA packed dense field gather");
  const int item_words = static_cast<int>(item_bytes / sizeof(uint32_t));
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max() /
                                           item_words),
              "CUDA device packed dense field gather word count exceeds "
              "INT_MAX.");
  TI_ERROR_IF(!cuda::driver_indexed_copy_available(),
              "CUDA Driver indexed-copy provider is unavailable.");
  return cuda::driver_indexed_copy(
      src_ptr, indices_ptr, dst_ptr, static_cast<int>(n),
      static_cast<int>(src_n), item_words, cuda::CudaIndexedCopyOp::gather,
      nullptr);
#else
  TI_ERROR("CUDA device packed dense field gather requires TI_WITH_CUDA=ON.");
#endif
}

std::size_t Program::cuda_device_gather_dense_field_packed_indices_field(
    SNode *src,
    SNode *indices,
    SNode *dst,
    int value_type,
    std::size_t src_n,
    std::size_t indices_n,
    std::size_t dst_n,
    int lane_count) {
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA device packed dense field gather is only available on "
              "CUDA.");
  TI_ERROR_IF(indices_n != dst_n,
              "CUDA device packed dense field gather expects field indices "
              "matching destination size.");
  const std::size_t n = indices_n;
  if (n == 0) {
    return 0;
  }
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
                  src_n >
                      static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA device packed dense field gather currently supports up to "
              "INT_MAX items.");
  const std::size_t item_bytes =
      dense_field_packed_bytes(value_type, 1, lane_count,
                               "CUDA packed dense field gather");
  check_dense_field_packed_stride(this, src, value_type, lane_count,
                                  "CUDA packed dense field gather");
  check_dense_field_packed_stride(this, dst, value_type, lane_count,
                                  "CUDA packed dense field gather");
  TI_ERROR_IF(get_dense_field_stride(indices, sizeof(int32_t)) !=
                  sizeof(int32_t),
              "CUDA packed dense field gather requires contiguous i32 field "
              "indices.");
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
  void *src_ptr = raw_ptr(get_dense_field_device_ptr(src),
                          "CUDA packed dense field gather");
  void *indices_ptr = raw_ptr(get_dense_field_device_ptr(indices),
                              "CUDA packed dense field gather");
  void *dst_ptr = raw_ptr(get_dense_field_device_ptr(dst),
                          "CUDA packed dense field gather");
  const int item_words = static_cast<int>(item_bytes / sizeof(uint32_t));
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max() /
                                           item_words),
              "CUDA device packed dense field gather word count exceeds "
              "INT_MAX.");
  TI_ERROR_IF(!cuda::driver_indexed_copy_available(),
              "CUDA Driver indexed-copy provider is unavailable.");
  return cuda::driver_indexed_copy(
      src_ptr, indices_ptr, dst_ptr, static_cast<int>(n),
      static_cast<int>(src_n), item_words, cuda::CudaIndexedCopyOp::gather,
      nullptr);
#else
  TI_ERROR("CUDA device packed dense field gather requires TI_WITH_CUDA=ON.");
#endif
}

std::size_t Program::cuda_device_gather_dense_field_indices_field(
    SNode *src,
    SNode *indices,
    SNode *dst,
    int value_type,
    std::size_t src_n,
    std::size_t indices_n,
    std::size_t dst_n) {
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA device dense field gather is only available on CUDA.");
  check_indexed_copy_dense_field_indices_field_request(
      this, "CUDA", src, indices, dst, value_type, src_n, indices_n, dst_n,
      false);
  const std::size_t n = indices_n;
  if (n == 0) {
    return 0;
  }
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA device dense field gather currently supports at most "
              "INT_MAX items.");
  TI_ERROR_IF(src_n >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA device dense field gather supports source sizes up to "
              "INT_MAX items.");
  const std::size_t item_bytes = primitive_value_type_size(value_type);
  const std::size_t src_stride = get_dense_field_stride(src, item_bytes);
  const std::size_t dst_stride = get_dense_field_stride(dst, item_bytes);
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
  void *src_ptr =
      raw_ptr(get_dense_field_device_ptr(src), "CUDA dense field gather");
  void *indices_ptr =
      raw_ptr(get_dense_field_device_ptr(indices), "CUDA dense field gather");
  void *dst_ptr =
      raw_ptr(get_dense_field_device_ptr(dst), "CUDA dense field gather");
  const int item_words = static_cast<int>(item_bytes / sizeof(uint32_t));
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max() /
                                           item_words),
              "CUDA device dense field gather word count exceeds INT_MAX.");
  if (src_stride == item_bytes && dst_stride == item_bytes) {
    return cuda::driver_indexed_copy(
        src_ptr, indices_ptr, dst_ptr, static_cast<int>(n),
        static_cast<int>(src_n), item_words,
        cuda::CudaIndexedCopyOp::gather, nullptr);
  }
  TI_ERROR_IF(!cuda::driver_indexed_copy_available(),
              "CUDA Driver indexed-copy provider is unavailable.");
  return cuda::driver_indexed_copy_strided(
      src_ptr, indices_ptr, dst_ptr, static_cast<int>(n),
      static_cast<int>(src_n), item_words, 0, src_stride / sizeof(uint32_t), 0,
      dst_stride / sizeof(uint32_t), cuda::CudaIndexedCopyOp::gather, nullptr);
#else
  TI_ERROR("CUDA device dense field gather requires TI_WITH_CUDA=ON.");
#endif
}

std::size_t Program::cuda_device_gather_add_ndarray(Ndarray *src,
                                                    Ndarray *indices,
                                                    Ndarray *dst,
                                                    int value_type) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA gather-add is only available on CUDA.");
  TI_ERROR_IF(!src || !indices || !dst,
              "CUDA gather-add received a null ndarray.");
  TI_ERROR_IF(src->shape.size() != 1 || indices->shape.size() != 1 ||
                  dst->shape.size() != 1 ||
                  indices->get_nelement() != dst->get_nelement(),
              "CUDA gather-add expects 1D src/indices/dst and destination "
              "size matching indices size.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CUDA gather-add received an unsupported value type.");
  TI_ERROR_IF(src->get_element_size() != value_size ||
                  dst->get_element_size() != value_size ||
                  indices->get_element_size() != sizeof(int32_t),
              "CUDA gather-add dtype does not match value type or i32 index "
              "size.");
  TI_ERROR_IF(value_type != 1 && value_type != 5,
              "CUDA gather-add is supported only for f32/f64 gradients.");
  if (indices->get_nelement() == 0 || src->get_nelement() == 0) {
    return 0;
  }
  TI_ERROR_IF(indices->get_nelement() > static_cast<std::size_t>(
                                            std::numeric_limits<int>::max()) ||
                  src->get_nelement() >
                      static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA gather-add currently supports at most INT_MAX items.");
#ifdef TI_WITH_CUDA
  void *stream = nullptr;
  return cuda::driver_gather_add_strided(
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(src)),
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(indices)),
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(dst)),
      static_cast<int>(indices->get_nelement()),
      static_cast<int>(src->get_nelement()),
      static_cast<cuda::CudaTransformValueType>(value_type), 0, value_size, 0,
      sizeof(std::int32_t), 0, value_size, stream);
#else
  TI_ERROR("CUDA gather-add requires TI_WITH_CUDA=ON.");
#endif
}

std::size_t Program::cuda_device_gather_add_dense_field(SNode *src,
                                                        Ndarray *indices,
                                                        SNode *dst,
                                                        int value_type,
                                                        std::size_t src_n,
                                                        std::size_t dst_n) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA dense field gather-add is only available on CUDA.");
  check_indexed_copy_dense_field_request(this, "CUDA", src, indices, dst,
                                         value_type, src_n, dst_n, false);
  TI_ERROR_IF(indices->get_nelement() != dst_n,
              "CUDA dense field gather-add expects destination size to match "
              "indices size.");
  TI_ERROR_IF(value_type != 1 && value_type != 5,
              "CUDA dense field gather-add is supported only for f32/f64 "
              "gradients.");
  const std::size_t n = indices->get_nelement();
  if (n == 0 || src_n == 0) {
    return 0;
  }
  TI_ERROR_IF(
      n > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
          src_n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
      "CUDA dense field gather-add currently supports at most "
      "INT_MAX items.");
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
  void *src_ptr =
      raw_ptr(get_dense_field_device_ptr(src), "CUDA dense field gather-add");
  void *indices_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(indices));
  void *dst_ptr =
      raw_ptr(get_dense_field_device_ptr(dst), "CUDA dense field gather-add");
  void *stream = nullptr;
  return cuda::driver_gather_add_strided(
      src_ptr, indices_ptr, dst_ptr, static_cast<int>(n),
      static_cast<int>(src_n),
      static_cast<cuda::CudaTransformValueType>(value_type), 0, src_stride, 0,
      sizeof(std::int32_t), 0, dst_stride, stream);
#else
  TI_ERROR("CUDA dense field gather-add requires TI_WITH_CUDA=ON.");
#endif
}

std::size_t Program::cuda_device_gather_add_dense_field_indices_field(
    SNode *src,
    SNode *indices,
    SNode *dst,
    int value_type,
    std::size_t src_n,
    std::size_t indices_n,
    std::size_t dst_n) {
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA dense field gather-add is only available on CUDA.");
  check_indexed_copy_dense_field_indices_field_request(
      this, "CUDA", src, indices, dst, value_type, src_n, indices_n, dst_n,
      false);
  TI_ERROR_IF(indices_n != dst_n,
              "CUDA dense field gather-add expects destination size to match "
              "indices size.");
  TI_ERROR_IF(value_type != 1 && value_type != 5,
              "CUDA dense field gather-add is supported only for f32/f64 "
              "gradients.");
  if (indices_n == 0 || src_n == 0) {
    return 0;
  }
  TI_ERROR_IF(
      indices_n > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
          src_n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
      "CUDA dense field gather-add currently supports at most "
      "INT_MAX items.");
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
  void *src_ptr =
      raw_ptr(get_dense_field_device_ptr(src), "CUDA dense field gather-add");
  void *indices_ptr = raw_ptr(get_dense_field_device_ptr(indices),
                              "CUDA dense field gather-add");
  void *dst_ptr =
      raw_ptr(get_dense_field_device_ptr(dst), "CUDA dense field gather-add");
  void *stream = nullptr;
  return cuda::driver_gather_add_strided(
      src_ptr, indices_ptr, dst_ptr, static_cast<int>(indices_n),
      static_cast<int>(src_n),
      static_cast<cuda::CudaTransformValueType>(value_type), 0, src_stride, 0,
      indices_stride, 0, dst_stride, stream);
#else
  TI_ERROR("CUDA dense field gather-add requires TI_WITH_CUDA=ON.");
#endif
}

std::size_t Program::cuda_device_scatter_ndarray(Ndarray *src,
                                                 Ndarray *indices,
                                                 Ndarray *dst) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA device scatter is only available on CUDA.");
  TI_ERROR_IF(!src || !indices || !dst,
              "CUDA device scatter received a null ndarray.");
  TI_ERROR_IF(src->shape.size() != 1 || indices->shape.size() != 1 ||
                  dst->shape.size() != 1,
              "CUDA device scatter currently expects 1D ndarrays.");
  TI_ERROR_IF(src->get_nelement() != indices->get_nelement(),
              "CUDA device scatter expects source and indices sizes to match.");
  TI_ERROR_IF(src->get_element_size() != dst->get_element_size(),
              "CUDA device scatter source and destination dtypes differ.");
  const std::size_t item_bytes = src->get_element_size();
  TI_ERROR_IF(item_bytes == 0 || item_bytes % sizeof(uint32_t) != 0 ||
                  indices->get_element_size() != sizeof(int32_t),
              "CUDA device scatter currently expects 4-byte aligned values and "
              "i32 indices.");
  TI_ERROR_IF(indices->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA device scatter currently supports at most INT_MAX items.");
  TI_ERROR_IF(dst->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA device scatter currently supports destination sizes up to "
              "INT_MAX items.");
#ifdef TI_WITH_CUDA
  auto *src_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(src));
  auto *indices_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(indices));
  auto *dst_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(dst));
  const int item_words = static_cast<int>(item_bytes / sizeof(uint32_t));
  TI_ERROR_IF(indices->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max() /
                                           item_words),
              "CUDA device scatter word count exceeds INT_MAX.");
  return cuda::driver_indexed_copy(
      src_ptr, indices_ptr, dst_ptr,
      static_cast<int>(indices->get_nelement()),
      static_cast<int>(dst->get_nelement()), item_words,
      cuda::CudaIndexedCopyOp::scatter, nullptr);
#else
  TI_ERROR("CUDA device scatter requires TI_WITH_CUDA=ON.");
#endif
}

std::size_t Program::cuda_device_scatter_strided_ndarray(
    Ndarray *src,
    Ndarray *indices,
    Ndarray *dst,
    std::size_t item_bytes,
    std::size_t src_offset,
    std::size_t src_stride,
    std::size_t dst_offset,
    std::size_t dst_stride) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA device strided scatter is only available on CUDA.");
  check_indexed_copy_strided_request("CUDA", src, indices, dst, item_bytes,
                                     src_offset, src_stride, dst_offset,
                                     dst_stride, true);
  TI_ERROR_IF(indices->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA device strided scatter currently supports at most INT_MAX "
              "items.");
  TI_ERROR_IF(dst->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA device strided scatter currently supports destination "
              "sizes up to INT_MAX items.");
#ifdef TI_WITH_CUDA
  TI_ERROR_IF(!cuda::driver_indexed_copy_available(),
              "CUDA Driver indexed-copy provider is unavailable.");
  auto *src_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(src));
  auto *indices_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(indices));
  auto *dst_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(dst));
  const int item_words = static_cast<int>(item_bytes / sizeof(uint32_t));
  TI_ERROR_IF(indices->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max() /
                                           item_words),
              "CUDA device strided scatter word count exceeds INT_MAX.");
  return cuda::driver_indexed_copy_strided(
      src_ptr, indices_ptr, dst_ptr, static_cast<int>(indices->get_nelement()),
      static_cast<int>(dst->get_nelement()), item_words,
      src_offset / sizeof(uint32_t), src_stride / sizeof(uint32_t),
      dst_offset / sizeof(uint32_t), dst_stride / sizeof(uint32_t),
      cuda::CudaIndexedCopyOp::scatter, nullptr);
#else
  TI_ERROR("CUDA device strided scatter requires TI_WITH_CUDA=ON.");
#endif
}

std::size_t Program::cuda_device_scatter_dense_field(SNode *src,
                                                     Ndarray *indices,
                                                     SNode *dst,
                                                     int value_type,
                                                     std::size_t src_n,
                                                     std::size_t dst_n) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA device dense field scatter is only available on CUDA.");
  check_indexed_copy_dense_field_request(this, "CUDA", src, indices, dst,
                                         value_type, src_n, dst_n, true);
  const std::size_t n = indices->get_nelement();
  if (n == 0) {
    return 0;
  }
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA device dense field scatter currently supports at most "
              "INT_MAX items.");
  TI_ERROR_IF(dst_n >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA device dense field scatter supports destination sizes up "
              "to INT_MAX items.");
  const std::size_t item_bytes = primitive_value_type_size(value_type);
  const std::size_t src_stride = get_dense_field_stride(src, item_bytes);
  const std::size_t dst_stride = get_dense_field_stride(dst, item_bytes);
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
  void *src_ptr =
      raw_ptr(get_dense_field_device_ptr(src), "CUDA dense field scatter");
  auto *indices_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(indices));
  void *dst_ptr =
      raw_ptr(get_dense_field_device_ptr(dst), "CUDA dense field scatter");
  const int item_words = static_cast<int>(item_bytes / sizeof(uint32_t));
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max() /
                                           item_words),
              "CUDA device dense field scatter word count exceeds INT_MAX.");
  if (src_stride == item_bytes && dst_stride == item_bytes) {
    return cuda::driver_indexed_copy(
        src_ptr, indices_ptr, dst_ptr, static_cast<int>(n),
        static_cast<int>(dst_n), item_words,
        cuda::CudaIndexedCopyOp::scatter, nullptr);
  }
  TI_ERROR_IF(!cuda::driver_indexed_copy_available(),
              "CUDA Driver indexed-copy provider is unavailable.");
  return cuda::driver_indexed_copy_strided(
      src_ptr, indices_ptr, dst_ptr, static_cast<int>(n),
      static_cast<int>(dst_n), item_words, 0, src_stride / sizeof(uint32_t), 0,
      dst_stride / sizeof(uint32_t), cuda::CudaIndexedCopyOp::scatter, nullptr);
#else
  TI_ERROR("CUDA device dense field scatter requires TI_WITH_CUDA=ON.");
#endif
}

std::size_t Program::cuda_device_scatter_dense_field_packed(SNode *src,
                                                            Ndarray *indices,
                                                            SNode *dst,
                                                            int value_type,
                                                            std::size_t src_n,
                                                            std::size_t dst_n,
                                                            int lane_count) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA device packed dense field scatter is only available on "
              "CUDA.");
  TI_ERROR_IF(!indices || indices->shape.size() != 1 ||
                  indices->get_nelement() != src_n ||
                  indices->get_element_size() != sizeof(int32_t),
              "CUDA device packed dense field scatter expects 1D i32 indices "
              "matching source size.");
  const std::size_t n = indices->get_nelement();
  if (n == 0) {
    return 0;
  }
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
                  dst_n >
                      static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA device packed dense field scatter currently supports up "
              "to INT_MAX items.");
  const std::size_t item_bytes =
      dense_field_packed_bytes(value_type, 1, lane_count,
                               "CUDA packed dense field scatter");
  check_dense_field_packed_stride(this, src, value_type, lane_count,
                                  "CUDA packed dense field scatter");
  check_dense_field_packed_stride(this, dst, value_type, lane_count,
                                  "CUDA packed dense field scatter");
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
  void *src_ptr = raw_ptr(get_dense_field_device_ptr(src),
                          "CUDA packed dense field scatter");
  auto *indices_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(indices));
  void *dst_ptr = raw_ptr(get_dense_field_device_ptr(dst),
                          "CUDA packed dense field scatter");
  const int item_words = static_cast<int>(item_bytes / sizeof(uint32_t));
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max() /
                                           item_words),
              "CUDA device packed dense field scatter word count exceeds "
              "INT_MAX.");
  TI_ERROR_IF(!cuda::driver_indexed_copy_available(),
              "CUDA Driver indexed-copy provider is unavailable.");
  return cuda::driver_indexed_copy(
      src_ptr, indices_ptr, dst_ptr, static_cast<int>(n),
      static_cast<int>(dst_n), item_words, cuda::CudaIndexedCopyOp::scatter,
      nullptr);
#else
  TI_ERROR("CUDA device packed dense field scatter requires TI_WITH_CUDA=ON.");
#endif
}

std::size_t Program::cuda_device_scatter_dense_field_packed_indices_field(
    SNode *src,
    SNode *indices,
    SNode *dst,
    int value_type,
    std::size_t src_n,
    std::size_t indices_n,
    std::size_t dst_n,
    int lane_count) {
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA device packed dense field scatter is only available on "
              "CUDA.");
  TI_ERROR_IF(src_n != indices_n,
              "CUDA device packed dense field scatter expects field indices "
              "matching source size.");
  const std::size_t n = indices_n;
  if (n == 0) {
    return 0;
  }
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
                  dst_n >
                      static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA device packed dense field scatter currently supports up "
              "to INT_MAX items.");
  const std::size_t item_bytes =
      dense_field_packed_bytes(value_type, 1, lane_count,
                               "CUDA packed dense field scatter");
  check_dense_field_packed_stride(this, src, value_type, lane_count,
                                  "CUDA packed dense field scatter");
  check_dense_field_packed_stride(this, dst, value_type, lane_count,
                                  "CUDA packed dense field scatter");
  TI_ERROR_IF(get_dense_field_stride(indices, sizeof(int32_t)) !=
                  sizeof(int32_t),
              "CUDA packed dense field scatter requires contiguous i32 field "
              "indices.");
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
  void *src_ptr = raw_ptr(get_dense_field_device_ptr(src),
                          "CUDA packed dense field scatter");
  void *indices_ptr = raw_ptr(get_dense_field_device_ptr(indices),
                              "CUDA packed dense field scatter");
  void *dst_ptr = raw_ptr(get_dense_field_device_ptr(dst),
                          "CUDA packed dense field scatter");
  const int item_words = static_cast<int>(item_bytes / sizeof(uint32_t));
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max() /
                                           item_words),
              "CUDA device packed dense field scatter word count exceeds "
              "INT_MAX.");
  TI_ERROR_IF(!cuda::driver_indexed_copy_available(),
              "CUDA Driver indexed-copy provider is unavailable.");
  return cuda::driver_indexed_copy(
      src_ptr, indices_ptr, dst_ptr, static_cast<int>(n),
      static_cast<int>(dst_n), item_words, cuda::CudaIndexedCopyOp::scatter,
      nullptr);
#else
  TI_ERROR("CUDA device packed dense field scatter requires TI_WITH_CUDA=ON.");
#endif
}

std::size_t Program::cuda_device_scatter_dense_field_indices_field(
    SNode *src,
    SNode *indices,
    SNode *dst,
    int value_type,
    std::size_t src_n,
    std::size_t indices_n,
    std::size_t dst_n) {
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA device dense field scatter is only available on CUDA.");
  check_indexed_copy_dense_field_indices_field_request(
      this, "CUDA", src, indices, dst, value_type, src_n, indices_n, dst_n,
      true);
  const std::size_t n = indices_n;
  if (n == 0) {
    return 0;
  }
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA device dense field scatter currently supports at most "
              "INT_MAX items.");
  TI_ERROR_IF(dst_n >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA device dense field scatter supports destination sizes up "
              "to INT_MAX items.");
  const std::size_t item_bytes = primitive_value_type_size(value_type);
  const std::size_t src_stride = get_dense_field_stride(src, item_bytes);
  const std::size_t dst_stride = get_dense_field_stride(dst, item_bytes);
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
  void *src_ptr =
      raw_ptr(get_dense_field_device_ptr(src), "CUDA dense field scatter");
  void *indices_ptr =
      raw_ptr(get_dense_field_device_ptr(indices), "CUDA dense field scatter");
  void *dst_ptr =
      raw_ptr(get_dense_field_device_ptr(dst), "CUDA dense field scatter");
  const int item_words = static_cast<int>(item_bytes / sizeof(uint32_t));
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max() /
                                           item_words),
              "CUDA device dense field scatter word count exceeds INT_MAX.");
  if (src_stride == item_bytes && dst_stride == item_bytes) {
    return cuda::driver_indexed_copy(
        src_ptr, indices_ptr, dst_ptr, static_cast<int>(n),
        static_cast<int>(dst_n), item_words,
        cuda::CudaIndexedCopyOp::scatter, nullptr);
  }
  TI_ERROR_IF(!cuda::driver_indexed_copy_available(),
              "CUDA Driver indexed-copy provider is unavailable.");
  return cuda::driver_indexed_copy_strided(
      src_ptr, indices_ptr, dst_ptr, static_cast<int>(n),
      static_cast<int>(dst_n), item_words, 0, src_stride / sizeof(uint32_t), 0,
      dst_stride / sizeof(uint32_t), cuda::CudaIndexedCopyOp::scatter, nullptr);
#else
  TI_ERROR("CUDA device dense field scatter requires TI_WITH_CUDA=ON.");
#endif
}

}  // namespace taichi::lang
