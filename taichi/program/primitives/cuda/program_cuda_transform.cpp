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

bool Program::cuda_matrix_mma_f16_f32_available() const {
#ifdef TI_WITH_CUDA
  return compile_config().arch == Arch::cuda &&
         cuda::driver_matrix_mma_f16_f32_available();
#else
  return false;
#endif
}

bool Program::cuda_async_tile_available() const {
#ifdef TI_WITH_CUDA
  if (compile_config().arch != Arch::cuda) {
    return false;
  }
  auto &context = CUDAContext::get_instance();
  return cuda::detail::cuda_async_tile_copy_admitted(
      context.get_compute_capability(), context.get_ptx_version(),
      cuda::detail::kCudaAsyncTileMinBlsBytes, /*copy_bytes=*/4,
      /*direct_global_to_bls_copy=*/true, /*read_only_bls=*/true);
#else
  return false;
#endif
}

void Program::record_cuda_async_tile_lowering(
    std::size_t copy_sites) noexcept {
  if (copy_sites == 0) {
    return;
  }
  cuda_async_tile_lowered_specializations_.fetch_add(
      1, std::memory_order_relaxed);
  cuda_async_tile_copy_sites_.fetch_add(copy_sites,
                                        std::memory_order_relaxed);
}

void Program::record_cuda_async_tile_candidate(
    cuda::detail::CudaAsyncTileAdmissionReason reason) noexcept {
  using Reason = cuda::detail::CudaAsyncTileAdmissionReason;
  cuda_async_tile_candidates_.fetch_add(1, std::memory_order_relaxed);
  if (reason == Reason::kAdmitted) {
    cuda_async_tile_admitted_.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  cuda_async_tile_rejected_.fetch_add(1, std::memory_order_relaxed);
  std::size_t index = 0;
  switch (reason) {
    case Reason::kBelowSize:
      index = 0;
      break;
    case Reason::kReadWriteBls:
      index = 1;
      break;
    case Reason::kUnsupportedWidth:
      index = 2;
      break;
    case Reason::kNonDirectAddress:
      index = 3;
      break;
    case Reason::kAliasUnknown:
      index = 4;
      break;
    case Reason::kSharedMemoryPressure:
      index = 5;
      break;
    case Reason::kTargetCapability:
      index = 6;
      break;
    case Reason::kCostGate:
      index = 7;
      break;
    case Reason::kAdmitted:
      TI_UNREACHABLE;
  }
  cuda_async_tile_rejection_reasons_[index].fetch_add(
      1, std::memory_order_relaxed);
}

std::unordered_map<std::string, std::uint64_t>
Program::cuda_async_tile_statistics() const {
  return {
      {"candidates",
       cuda_async_tile_candidates_.load(std::memory_order_relaxed)},
      {"admitted",
       cuda_async_tile_admitted_.load(std::memory_order_relaxed)},
      {"lowered", cuda_async_tile_copy_sites_.load(std::memory_order_relaxed)},
      {"fallback",
       cuda_async_tile_rejected_.load(std::memory_order_relaxed)},
      {"rejected",
       cuda_async_tile_rejected_.load(std::memory_order_relaxed)},
      {"below_size",
       cuda_async_tile_rejection_reasons_[0].load(
           std::memory_order_relaxed)},
      {"read_write_bls",
       cuda_async_tile_rejection_reasons_[1].load(
           std::memory_order_relaxed)},
      {"unsupported_width",
       cuda_async_tile_rejection_reasons_[2].load(
           std::memory_order_relaxed)},
      {"non_direct_address",
       cuda_async_tile_rejection_reasons_[3].load(
           std::memory_order_relaxed)},
      {"alias_unknown",
       cuda_async_tile_rejection_reasons_[4].load(
           std::memory_order_relaxed)},
      {"shared_memory_pressure",
       cuda_async_tile_rejection_reasons_[5].load(
           std::memory_order_relaxed)},
      {"target_capability",
       cuda_async_tile_rejection_reasons_[6].load(
           std::memory_order_relaxed)},
      {"cost_gate",
       cuda_async_tile_rejection_reasons_[7].load(
           std::memory_order_relaxed)},
      {"lowered_specializations",
       cuda_async_tile_lowered_specializations_.load(
           std::memory_order_relaxed)},
      {"copy_sites",
       cuda_async_tile_copy_sites_.load(std::memory_order_relaxed)},
  };
}

std::size_t Program::cuda_matrix_mma_f16_f32(Ndarray *a,
                                              Ndarray *b,
                                              Ndarray *output,
                                              std::size_t batch_count) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA matrix MMA is only available on CUDA.");
  TI_ERROR_IF(!a || !b || !output,
              "CUDA matrix MMA received a null ndarray.");
  TI_ERROR_IF(batch_count == 0 ||
                  batch_count > static_cast<std::size_t>(
                                    std::numeric_limits<int>::max()),
              "CUDA matrix MMA batch count must be in [1, INT_MAX].");
  TI_ERROR_IF(batch_count >
                  std::numeric_limits<std::size_t>::max() / 256,
              "CUDA matrix MMA batch size overflow.");
  const std::size_t scalar_count = batch_count * 256;
  auto check_array = [scalar_count](const char *name, Ndarray *array,
                                    DataType dtype, std::size_t item_bytes) {
    TI_ERROR_IF(!array->get_element_shape().empty() ||
                    array->get_element_data_type() != dtype ||
                    array->get_nelement() != scalar_count ||
                    array->get_element_size() != item_bytes,
                "CUDA matrix MMA {} must be a compact scalar ndarray with "
                "exactly batch_count * 256 entries.",
                name);
  };
  check_array("A", a, PrimitiveType::f16, sizeof(std::uint16_t));
  check_array("B", b, PrimitiveType::f16, sizeof(std::uint16_t));
  check_array("output", output, PrimitiveType::f32, sizeof(float32));
  TI_ERROR_IF(output->get_device_allocation() == a->get_device_allocation() ||
                  output->get_device_allocation() ==
                      b->get_device_allocation(),
              "CUDA matrix MMA output must not alias an input allocation.");
#ifdef TI_WITH_CUDA
  TI_ERROR_IF(!cuda::driver_matrix_mma_f16_f32_available(),
              "CUDA matrix MMA requires NVIDIA compute capability 7.0 or "
              "newer.");
  auto *a_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(a));
  auto *b_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(b));
  auto *output_ptr =
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(output));
  return cuda::driver_matrix_mma_f16_f32(
      a_ptr, b_ptr, output_ptr, static_cast<int>(batch_count));
#else
  TI_ERROR("CUDA matrix MMA requires TI_WITH_CUDA=ON.");
#endif
}

bool Program::cuda_device_transform_available() const {
#ifdef TI_WITH_CUDA
  return compile_config().arch == Arch::cuda &&
         cuda::driver_transform_available();
#else
  return false;
#endif
}

bool Program::cuda_toolkit_transform_available() const {
#ifdef TI_WITH_CUDA
  return compile_config().arch == Arch::cuda &&
         cuda::cub_transform_available();
#else
  return false;
#endif
}

std::size_t Program::cuda_device_transform_affine_ndarray(Ndarray *src,
                                                          Ndarray *dst,
                                                          int value_type,
                                                          double scale,
                                                          double bias) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA device transform is only available on CUDA.");
  TI_ERROR_IF(!src || !dst, "CUDA device transform received a null ndarray.");
  TI_ERROR_IF(src->get_nelement() != dst->get_nelement(),
              "CUDA device transform source and destination sizes differ.");
  TI_ERROR_IF(src->get_element_size() != dst->get_element_size(),
              "CUDA device transform source and destination dtypes differ.");
  TI_ERROR_IF(value_type < 0 || value_type > 5,
              "CUDA device transform received an unsupported value type.");
  const std::size_t expected_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(src->get_element_size() != expected_size,
              "CUDA device transform dtype does not match value type.");
  TI_ERROR_IF(src->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA device transform currently supports at most INT_MAX items.");
#ifdef TI_WITH_CUDA
  const auto cuda_value_type =
      static_cast<cuda::CudaTransformValueType>(value_type);
  auto *src_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(src));
  auto *dst_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(dst));
  TI_ERROR_IF(!cuda::driver_transform_available(),
              "CUDA device transform requires CUDA driver API support.");
  return cuda::driver_transform_affine(
      src_ptr, dst_ptr, static_cast<int>(src->get_nelement()), cuda_value_type,
      scale, bias);
#else
  TI_ERROR("CUDA device transform requires TI_WITH_CUDA=ON.");
#endif
}

std::size_t Program::cuda_device_transform_affine_member_ndarray(
    Ndarray *src,
    Ndarray *dst,
    int value_type,
    std::size_t offset,
    std::size_t stride,
    double scale,
    double bias) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA strided transform is only available on CUDA.");
  check_transform_member_request("CUDA", src, dst, value_type, offset, stride);
  TI_ERROR_IF(src->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA strided transform currently supports at most INT_MAX "
              "items.");
#ifdef TI_WITH_CUDA
  TI_ERROR_IF(!cuda::driver_transform_available(),
              "CUDA strided transform requires CUDA driver API support.");
  auto *src_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(src));
  auto *dst_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(dst));
  return cuda::driver_transform_affine_strided(
      src_ptr, dst_ptr, static_cast<int>(src->get_nelement()),
      static_cast<cuda::CudaTransformValueType>(value_type), offset, stride,
      offset, stride, scale, bias);
#else
  TI_ERROR("CUDA strided transform requires TI_WITH_CUDA=ON.");
#endif
}

std::size_t Program::cuda_device_transform_affine_strided_ndarray(
    Ndarray *src,
    Ndarray *dst,
    int value_type,
    std::size_t src_offset,
    std::size_t src_stride,
    std::size_t dst_offset,
    std::size_t dst_stride,
    double scale,
    double bias) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA strided transform is only available on CUDA.");
  check_transform_strided_request("CUDA", src, dst, value_type, src_offset,
                                  src_stride, dst_offset, dst_stride);
  TI_ERROR_IF(src->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA strided transform currently supports at most INT_MAX "
              "items.");
#ifdef TI_WITH_CUDA
  TI_ERROR_IF(!cuda::driver_transform_available(),
              "CUDA strided transform requires CUDA driver API support.");
  auto *src_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(src));
  auto *dst_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(dst));
  return cuda::driver_transform_affine_strided(
      src_ptr, dst_ptr, static_cast<int>(src->get_nelement()),
      static_cast<cuda::CudaTransformValueType>(value_type), src_offset,
      src_stride, dst_offset, dst_stride, scale, bias);
#else
  TI_ERROR("CUDA strided transform requires TI_WITH_CUDA=ON.");
#endif
}

std::size_t Program::cuda_device_transform_affine_packed_strided_ndarray(
    Ndarray *src,
    Ndarray *dst,
    int value_type,
    int lane_count,
    std::size_t src_offset,
    std::size_t src_stride,
    std::size_t dst_offset,
    std::size_t dst_stride,
    double scale,
    double bias) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA packed strided transform is only available on CUDA.");
  check_transform_packed_strided_request("CUDA", src, dst, value_type,
                                         lane_count, src_offset, src_stride,
                                         dst_offset, dst_stride);
  TI_ERROR_IF(src->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA packed strided transform currently supports at most "
              "INT_MAX items.");
#ifdef TI_WITH_CUDA
  TI_ERROR_IF(!cuda::driver_transform_available(),
              "CUDA packed strided transform requires CUDA driver API "
              "support.");
  auto *src_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(src));
  auto *dst_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(dst));
  return cuda::driver_transform_affine_packed_strided(
      src_ptr, dst_ptr, static_cast<int>(src->get_nelement()), lane_count,
      static_cast<cuda::CudaTransformValueType>(value_type), src_offset,
      src_stride, dst_offset, dst_stride, scale, bias);
#else
  TI_ERROR("CUDA packed strided transform requires TI_WITH_CUDA=ON.");
#endif
}

std::size_t Program::cuda_device_transform_affine_dense_field(SNode *src,
                                                              SNode *dst,
                                                              int value_type,
                                                              std::size_t n,
                                                              double scale,
                                                              double bias) {
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA dense field transform is only available on CUDA.");
  TI_ERROR_IF(!src || !dst,
              "CUDA dense field transform received a null field.");
  TI_ERROR_IF(value_type < 0 || value_type > 5,
              "CUDA dense field transform received an unsupported value type.");
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA dense field transform currently supports at most INT_MAX "
              "items.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CUDA dense field transform received an unsupported value type.");
  const std::size_t src_stride = get_dense_field_stride(src, value_size);
  const std::size_t dst_stride = get_dense_field_stride(dst, value_size);
  TI_ERROR_IF(src_stride < value_size || dst_stride < value_size,
              "CUDA dense field transform received an invalid field stride.");
  if (n == 0) {
    return 0;
  }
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
      raw_ptr(get_dense_field_device_ptr(src), "CUDA dense field transform");
  void *dst_ptr =
      raw_ptr(get_dense_field_device_ptr(dst), "CUDA dense field transform");
  const auto cuda_value_type =
      static_cast<cuda::CudaTransformValueType>(value_type);
  if (src_stride == value_size && dst_stride == value_size) {
    if (cuda::driver_transform_available()) {
      return cuda::driver_transform_affine(
          src_ptr, dst_ptr, static_cast<int>(n), cuda_value_type, scale, bias);
    }
  }
  TI_ERROR_IF(!cuda::driver_transform_available(),
              "CUDA dense field strided transform requires CUDA driver API "
              "support.");
  return cuda::driver_transform_affine_strided(
      src_ptr, dst_ptr, static_cast<int>(n), cuda_value_type, 0, src_stride, 0,
      dst_stride, scale, bias);
#else
  TI_ERROR("CUDA dense field transform requires TI_WITH_CUDA=ON.");
#endif
}

std::size_t Program::cuda_device_zero_dense_field(SNode *dst,
                                                  int value_type,
                                                  std::size_t n) {
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA dense field zero-fill is only available on CUDA.");
  TI_ERROR_IF(!dst, "CUDA dense field zero-fill received a null field.");
  TI_ERROR_IF(value_type < 0 || value_type > 5,
              "CUDA dense field zero-fill received an unsupported value type.");
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA dense field zero-fill currently supports at most INT_MAX "
              "items.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CUDA dense field zero-fill received an unsupported value type.");
  if (n == 0) {
    return 0;
  }
  const std::size_t dst_stride = get_dense_field_stride(dst, value_size);
  TI_ERROR_IF(dst_stride < value_size,
              "CUDA dense field zero-fill received an invalid field stride.");
#ifdef TI_WITH_CUDA
  DevicePtr dst_device_ptr = get_dense_field_device_ptr(dst);
  TI_ERROR_IF(!dst_device_ptr.device,
              "CUDA dense field zero-fill received a null dense field device.");
  DeviceAllocation alloc{dst_device_ptr.device, dst_device_ptr.alloc_id};
  auto *base = program_impl_->get_device_alloc_info_ptr(alloc);
  TI_ERROR_IF(!base,
              "CUDA dense field zero-fill received a null dense field data "
              "pointer.");
  void *dst_raw =
      static_cast<void *>(reinterpret_cast<uint8_t *>(base) + dst_device_ptr.offset);
  if (dst_stride == value_size) {
    auto context_guard = CUDAContext::get_instance().get_guard();
    CUDADriver::get_instance().memset(dst_raw, 0, n * value_size);
    return 0;
  }
  TI_ERROR_IF(!cuda::driver_transform_available(),
              "CUDA strided dense field zero-fill requires CUDA driver API "
              "support.");
  return cuda::driver_transform_affine_strided(
      dst_raw, dst_raw, static_cast<int>(n),
      static_cast<cuda::CudaTransformValueType>(value_type), 0, dst_stride, 0,
      dst_stride, 0.0, 0.0);
#else
  TI_ERROR("CUDA dense field zero-fill requires TI_WITH_CUDA=ON.");
#endif
}

bool Program::cuda_device_add_merge_available() const {
#ifdef TI_WITH_CUDA
  return compile_config().arch == Arch::cuda &&
         cuda::driver_hierarchical_available();
#else
  return false;
#endif
}

std::size_t Program::cuda_device_add_merge_ndarray(Ndarray *src,
                                                   Ndarray *dst,
                                                   int value_type) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA add-merge is only available on CUDA.");
  TI_ERROR_IF(!src || !dst, "CUDA add-merge received a null ndarray.");
  TI_ERROR_IF(src->get_nelement() != dst->get_nelement(),
              "CUDA add-merge source and destination sizes differ.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CUDA add-merge received an unsupported value type.");
  const std::size_t src_element_size = src->get_element_size();
  const std::size_t dst_element_size = dst->get_element_size();
  TI_ERROR_IF(src_element_size != dst_element_size ||
                  src_element_size < value_size ||
                  src_element_size % value_size != 0,
              "CUDA add-merge payload does not match value type.");
  const std::size_t lanes = src_element_size / value_size;
  if (src->get_nelement() == 0 || lanes == 0) {
    return 0;
  }
  TI_ERROR_IF(
      src->get_nelement() >
          static_cast<std::size_t>(std::numeric_limits<int>::max()) / lanes,
      "CUDA add-merge currently supports at most INT_MAX items.");
  const std::size_t scalar_items = src->get_nelement() * lanes;
#ifdef TI_WITH_CUDA
  void *stream = nullptr;
  return cuda::driver_add_strided(
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(src)),
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(dst)),
      static_cast<int>(scalar_items),
      static_cast<cuda::CudaTransformValueType>(value_type), 0, value_size, 0,
      value_size, stream);
#else
  TI_ERROR("CUDA add-merge requires TI_WITH_CUDA=ON.");
#endif
}

std::size_t Program::cuda_device_add_scaled_ndarray(Ndarray *src,
                                                    Ndarray *dst,
                                                    int value_type,
                                                    double scale) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA scaled-add is only available on CUDA.");
  TI_ERROR_IF(!src || !dst, "CUDA scaled-add received a null ndarray.");
  TI_ERROR_IF(src->shape.size() != 1 || dst->shape.size() != 1 ||
                  src->get_nelement() != dst->get_nelement(),
              "CUDA scaled-add expects matching 1D ndarrays.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CUDA scaled-add received an unsupported value type.");
  const std::size_t src_element_size = src->get_element_size();
  const std::size_t dst_element_size = dst->get_element_size();
  TI_ERROR_IF(src_element_size != dst_element_size ||
                  src_element_size < value_size ||
                  src_element_size % value_size != 0,
              "CUDA scaled-add payload does not match value type.");
  TI_ERROR_IF(value_type != 1 && value_type != 5,
              "CUDA scaled-add is supported only for f32/f64 gradients.");
  const std::size_t lanes = src_element_size / value_size;
  if (src->get_nelement() == 0 || lanes == 0) {
    return 0;
  }
  TI_ERROR_IF(
      src->get_nelement() >
          static_cast<std::size_t>(std::numeric_limits<int>::max()) / lanes,
      "CUDA scaled-add currently supports at most INT_MAX items.");
  const std::size_t scalar_items = src->get_nelement() * lanes;
#ifdef TI_WITH_CUDA
  void *stream = nullptr;
  return cuda::driver_add_scaled_strided(
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(src)),
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(dst)),
      static_cast<int>(scalar_items),
      static_cast<cuda::CudaTransformValueType>(value_type), 0, value_size, 0,
      value_size, scale, stream);
#else
  TI_ERROR("CUDA scaled-add requires TI_WITH_CUDA=ON.");
#endif
}

std::size_t Program::cuda_device_add_scalar_ndarray_to_ndarray(Ndarray *src,
                                                               Ndarray *dst,
                                                               int value_type,
                                                               double scale) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA scalar-to-ndarray add is only available on CUDA.");
  TI_ERROR_IF(!src || !dst,
              "CUDA scalar-to-ndarray add received a null ndarray.");
  TI_ERROR_IF(src->shape.size() != 1 || dst->shape.size() != 1 ||
                  src->get_nelement() < 1,
              "CUDA scalar-to-ndarray add expects 1D source and destination "
              "ndarrays with at least one source element.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CUDA scalar-to-ndarray add received an unsupported value type.");
  TI_ERROR_IF(src->get_element_size() != value_size ||
                  dst->get_element_size() != value_size,
              "CUDA scalar-to-ndarray add dtype does not match value type.");
  TI_ERROR_IF(value_type != 1 && value_type != 5,
              "CUDA scalar-to-ndarray add is supported only for f32/f64 "
              "gradients.");
  if (dst->get_nelement() == 0) {
    return 0;
  }
  TI_ERROR_IF(dst->get_nelement() >
                  static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA scalar-to-ndarray add currently supports at most INT_MAX "
              "items.");
#ifdef TI_WITH_CUDA
  void *stream = nullptr;
  return cuda::driver_add_scaled_strided(
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(src)),
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(dst)),
      static_cast<int>(dst->get_nelement()),
      static_cast<cuda::CudaTransformValueType>(value_type), 0, 0, 0,
      value_size, scale, stream);
#else
  TI_ERROR("CUDA scalar-to-ndarray add requires TI_WITH_CUDA=ON.");
#endif
}

std::size_t Program::cuda_device_add_merge_strided_ndarray(
    Ndarray *src,
    Ndarray *dst,
    int value_type,
    std::size_t src_offset,
    std::size_t src_stride,
    std::size_t dst_offset,
    std::size_t dst_stride) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA strided add-merge is only available on CUDA.");
  check_add_merge_strided_request("CUDA", src, dst, value_type, src_offset,
                                  src_stride, dst_offset, dst_stride);
  const std::size_t n = src->get_nelement();
  if (n == 0) {
    return 0;
  }
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA strided add-merge currently supports at most INT_MAX "
              "items.");
#ifdef TI_WITH_CUDA
  void *stream = nullptr;
  return cuda::driver_add_strided(
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(src)),
      reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(dst)),
      static_cast<int>(n),
      static_cast<cuda::CudaTransformValueType>(value_type), src_offset,
      src_stride, dst_offset, dst_stride, stream);
#else
  TI_ERROR("CUDA strided add-merge requires TI_WITH_CUDA=ON.");
#endif
}

std::size_t Program::cuda_device_add_merge_dense_field(Ndarray *src,
                                                       SNode *dst,
                                                       int value_type,
                                                       std::size_t n) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA dense field add-merge is only available on CUDA.");
  TI_ERROR_IF(!src || !dst,
              "CUDA dense field add-merge received a null input.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CUDA dense field add-merge received an unsupported value type.");
  TI_ERROR_IF(src->shape.size() != 1 || src->get_nelement() != n ||
                  src->get_element_size() != value_size,
              "CUDA dense field add-merge source shape or dtype mismatch.");
  if (n == 0) {
    return 0;
  }
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA dense field add-merge currently supports at most INT_MAX "
              "items.");
  const std::size_t dst_stride = get_dense_field_stride(dst, value_size);
  TI_ERROR_IF(dst_stride < value_size,
              "CUDA dense field add-merge received an invalid field stride.");
#ifdef TI_WITH_CUDA
  auto raw_ptr = [this](DevicePtr ptr, const char *op_name) {
    TI_ERROR_IF(!ptr.device, "{} received a null dense field device.", op_name);
    DeviceAllocation alloc{ptr.device, ptr.alloc_id};
    auto *base = program_impl_->get_device_alloc_info_ptr(alloc);
    TI_ERROR_IF(!base, "{} received a null dense field data pointer.", op_name);
    return static_cast<void *>(reinterpret_cast<uint8_t *>(base) + ptr.offset);
  };
  void *src_ptr = reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(src));
  DevicePtr dst_ptr = get_dense_field_device_ptr(dst);
  void *dst_raw = raw_ptr(dst_ptr, "CUDA dense field add-merge");
  void *stream = nullptr;
  return cuda::driver_add_strided(
      src_ptr, dst_raw, static_cast<int>(n),
      static_cast<cuda::CudaTransformValueType>(value_type), 0, value_size, 0,
      dst_stride, stream);
#else
  TI_ERROR("CUDA dense field add-merge requires TI_WITH_CUDA=ON.");
#endif
}

std::size_t Program::cuda_device_add_scaled_dense_field(SNode *src,
                                                        SNode *dst,
                                                        int value_type,
                                                        std::size_t n,
                                                        double scale) {
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA dense field scaled-add is only available on CUDA.");
  TI_ERROR_IF(!src || !dst,
              "CUDA dense field scaled-add received a null field.");
  TI_ERROR_IF(value_type != 1 && value_type != 5,
              "CUDA dense field scaled-add is supported only for f32/f64 "
              "gradients.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CUDA dense field scaled-add received an unsupported value "
              "type.");
  if (n == 0) {
    return 0;
  }
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA dense field scaled-add currently supports at most INT_MAX "
              "items.");
  const std::size_t src_stride = get_dense_field_stride(src, value_size);
  const std::size_t dst_stride = get_dense_field_stride(dst, value_size);
  TI_ERROR_IF(src_stride < value_size || dst_stride < value_size,
              "CUDA dense field scaled-add received an invalid field stride.");
#ifdef TI_WITH_CUDA
  auto raw_ptr = [this](DevicePtr ptr, const char *op_name) {
    TI_ERROR_IF(!ptr.device, "{} received a null dense field device.", op_name);
    DeviceAllocation alloc{ptr.device, ptr.alloc_id};
    auto *base = program_impl_->get_device_alloc_info_ptr(alloc);
    TI_ERROR_IF(!base, "{} received a null dense field data pointer.", op_name);
    return static_cast<void *>(reinterpret_cast<uint8_t *>(base) + ptr.offset);
  };
  void *src_raw =
      raw_ptr(get_dense_field_device_ptr(src), "CUDA dense field scaled-add");
  void *dst_raw =
      raw_ptr(get_dense_field_device_ptr(dst), "CUDA dense field scaled-add");
  void *stream = nullptr;
  return cuda::driver_add_scaled_strided(
      src_raw, dst_raw, static_cast<int>(n),
      static_cast<cuda::CudaTransformValueType>(value_type), 0, src_stride, 0,
      dst_stride, scale, stream);
#else
  TI_ERROR("CUDA dense field scaled-add requires TI_WITH_CUDA=ON.");
#endif
}

std::size_t Program::cuda_device_add_scalar_field_to_dense_field(
    SNode *src,
    SNode *dst,
    int value_type,
    std::size_t n) {
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA scalar-to-dense add is only available on CUDA.");
  TI_ERROR_IF(!src || !dst, "CUDA scalar-to-dense add received a null field.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CUDA scalar-to-dense add received an unsupported value type.");
  if (n == 0) {
    return 0;
  }
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "CUDA scalar-to-dense add currently supports at most INT_MAX "
              "items.");
  const std::size_t dst_stride = get_dense_field_stride(dst, value_size);
  TI_ERROR_IF(dst_stride < value_size,
              "CUDA scalar-to-dense add received an invalid field stride.");
#ifdef TI_WITH_CUDA
  auto raw_ptr = [this](DevicePtr ptr, const char *op_name) {
    TI_ERROR_IF(!ptr.device, "{} received a null dense field device.", op_name);
    DeviceAllocation alloc{ptr.device, ptr.alloc_id};
    auto *base = program_impl_->get_device_alloc_info_ptr(alloc);
    TI_ERROR_IF(!base, "{} received a null dense field data pointer.", op_name);
    return static_cast<void *>(reinterpret_cast<uint8_t *>(base) + ptr.offset);
  };
  void *src_raw =
      raw_ptr(get_dense_field_device_ptr(src), "CUDA scalar-to-dense add");
  void *dst_raw =
      raw_ptr(get_dense_field_device_ptr(dst), "CUDA scalar-to-dense add");
  void *stream = nullptr;
  return cuda::driver_add_strided(
      src_raw, dst_raw, static_cast<int>(n),
      static_cast<cuda::CudaTransformValueType>(value_type), 0, 0, 0,
      dst_stride, stream);
#else
  TI_ERROR("CUDA scalar-to-dense add requires TI_WITH_CUDA=ON.");
#endif
}

}  // namespace taichi::lang
