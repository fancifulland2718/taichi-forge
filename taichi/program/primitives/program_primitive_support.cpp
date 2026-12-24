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

namespace taichi::lang::primitive_detail {

thread_local Program *active_cpu_primitive_program = nullptr;

std::uint64_t cpu_primitive_execution_domain() {
  // Keep retained scratch proportional to supported concurrent callers, not
  // to every short-lived Python thread that has ever touched this Program.
  // PrimitiveWorkspaceArena already serializes callers that hash to one slot.
  thread_local const std::uint64_t domain =
      1 + std::hash<std::thread::id>{}(std::this_thread::get_id()) %
              kCpuPrimitiveExecutionDomainSlots;
  return domain;
}

std::size_t cpu_primitive_workspace_bytes(
    const Program *program,
    PrimitiveWorkspaceFamily family) {
  return static_cast<std::size_t>(
      program->primitive_workspace_arena()
          .snapshot(PrimitiveWorkspaceBackend::cpu, family)
          .reserved_bytes);
}

std::size_t sort_key_type_size(int key_type) {
  switch (key_type) {
    case 0:
    case 1:
    case 2:
      return sizeof(uint32_t);
    case 3:
    case 4:
    case 5:
      return sizeof(uint64_t);
    default:
      return 0;
  }
}

ThreadPool *get_cpu_primitive_thread_pool(int max_threads) {
  TI_ERROR_IF(active_cpu_primitive_program == nullptr,
              "CPU native primitive scheduler was used outside a Program "
              "submission scope.");
  auto *const pool = active_cpu_primitive_program->get_cpu_thread_pool();
  TI_ASSERT(pool != nullptr);
  (void)max_threads;
  return pool;
}

bool cpu_use_parallel_simple_loop(std::size_t n, int target_threads) {
  return cpu::use_parallel_simple_loop(n, target_threads);
}

bool cpu_use_parallel_aggregation(std::size_t n, int target_threads) {
  return cpu::use_parallel_aggregation(n, target_threads);
}

int cpu_indexed_copy_target_threads(std::size_t n,
                                    int max_threads,
                                    bool scatter) {
  return cpu::indexed_copy_target_threads(n, max_threads, scatter);
}

void validate_cpu_plain_scatter_indices(const int32_t *indices,
                                        std::size_t n,
                                        std::size_t dst_items) {
  // Plain scatter has a unique-target contract. In particular, allowing two
  // worker tasks to memcpy to one destination is a host data race, not a
  // permissible last-writer-wins implementation. Check before either the
  // parallel or serial write path so an invalid request leaves dst untouched.
  // Invalid indices remain ignored, matching the established indexed-copy
  // contract; only in-range targets participate in uniqueness validation.
  if (n == 0 || dst_items == 0) {
    return;
  }

  try {
    cpu::PlainScatterIndexValidator validator(n, dst_items);
    TI_ERROR_IF(!validator.unique(indices),
                "CPU native plain scatter requires unique destination "
                "indices; use experimental_scatter_add() for duplicate "
                "targets.");
  } catch (const std::bad_alloc &) {
    TI_ERROR("CPU native plain scatter could not allocate uniqueness "
             "validation storage; use experimental_scatter_add() for "
             "duplicate targets or reduce the request size.");
  }
}

int cpu_aggregation_target_threads(std::size_t n,
                                   std::size_t groups,
                                   int max_threads) {
  return cpu::aggregation_target_threads(n, groups, max_threads);
}

std::size_t transform_value_size(int value_type) {
  TI_ERROR_IF(value_type < 0 || value_type > 5,
              "transform received an unsupported value type.");
  return (value_type == 3 || value_type == 4 || value_type == 5)
             ? sizeof(uint64_t)
             : sizeof(uint32_t);
}

void check_transform_member_request(const char *backend,
                                    Ndarray *src,
                                    Ndarray *dst,
                                    int value_type,
                                    std::size_t offset,
                                    std::size_t stride) {
  TI_ERROR_IF(!src || !dst, "{} strided transform received a null ndarray.",
              backend);
  TI_ERROR_IF(src->get_nelement() != dst->get_nelement(),
              "{} strided transform source and destination sizes differ.",
              backend);
  const std::size_t value_size = transform_value_size(value_type);
  TI_ERROR_IF(dst->get_element_size() != value_size,
              "{} strided transform destination dtype does not match value "
              "type.",
              backend);
  TI_ERROR_IF(stride < value_size,
              "{} strided transform source stride is smaller than value size.",
              backend);
  TI_ERROR_IF(offset % value_size != 0 || stride % value_size != 0,
              "{} strided transform source offset/stride must align to value "
              "size.",
              backend);
  const std::size_t n = src->get_nelement();
  if (n == 0) {
    return;
  }
  const std::size_t src_bytes = n * src->get_element_size();
  TI_ERROR_IF(src_bytes < value_size,
              "{} strided transform source buffer is smaller than value size.",
              backend);
  TI_ERROR_IF(offset > src_bytes - value_size,
              "{} strided transform source offset is out of bounds.", backend);
  const std::size_t last = offset + (n - 1) * stride + value_size;
  TI_ERROR_IF(last > src_bytes,
              "{} strided transform source range is out of bounds.", backend);
}

void check_transform_strided_range(const char *backend,
                                   const char *role,
                                   Ndarray *arr,
                                   std::size_t logical_items,
                                   std::size_t value_size,
                                   std::size_t offset,
                                   std::size_t stride) {
  TI_ERROR_IF(stride < value_size,
              "{} strided transform {} stride is smaller than value size.",
              backend, role);
  TI_ERROR_IF(offset % value_size != 0 || stride % value_size != 0,
              "{} strided transform {} offset/stride must align to value "
              "size.",
              backend, role);
  if (logical_items == 0) {
    return;
  }
  const std::size_t bytes = arr->get_nelement() * arr->get_element_size();
  TI_ERROR_IF(bytes < value_size,
              "{} strided transform {} buffer is smaller than value size.",
              backend, role);
  TI_ERROR_IF(offset > bytes - value_size,
              "{} strided transform {} offset is out of bounds.", backend,
              role);
  const std::size_t last = offset + (logical_items - 1) * stride + value_size;
  TI_ERROR_IF(last > bytes,
              "{} strided transform {} range is out of bounds.", backend,
              role);
}

void check_transform_strided_request(const char *backend,
                                     Ndarray *src,
                                     Ndarray *dst,
                                     int value_type,
                                     std::size_t src_offset,
                                     std::size_t src_stride,
                                     std::size_t dst_offset,
                                     std::size_t dst_stride) {
  TI_ERROR_IF(!src || !dst, "{} strided transform received a null ndarray.",
              backend);
  TI_ERROR_IF(src->get_nelement() != dst->get_nelement(),
              "{} strided transform source and destination sizes differ.",
              backend);
  const std::size_t value_size = transform_value_size(value_type);
  const std::size_t n = src->get_nelement();
  check_transform_strided_range(backend, "source", src, n, value_size,
                                src_offset, src_stride);
  check_transform_strided_range(backend, "destination", dst, n, value_size,
                                dst_offset, dst_stride);
}

void check_add_merge_strided_request(const char *backend,
                                     Ndarray *src,
                                     Ndarray *dst,
                                     int value_type,
                                     std::size_t src_offset,
                                     std::size_t src_stride,
                                     std::size_t dst_offset,
                                     std::size_t dst_stride) {
  TI_ERROR_IF(!src || !dst, "{} strided add-merge received a null ndarray.",
              backend);
  TI_ERROR_IF(src->shape.size() != 1 || dst->shape.size() != 1,
              "{} strided add-merge expects 1D ndarrays.", backend);
  TI_ERROR_IF(src->get_nelement() != dst->get_nelement(),
              "{} strided add-merge source and destination sizes differ.",
              backend);
  const std::size_t value_size = transform_value_size(value_type);
  const std::size_t n = src->get_nelement();
  check_transform_strided_range(backend, "add-merge source", src, n,
                                value_size, src_offset, src_stride);
  check_transform_strided_range(backend, "add-merge destination", dst, n,
                                value_size, dst_offset, dst_stride);
}

void check_transform_packed_strided_range(const char *backend,
                                          const char *role,
                                          Ndarray *arr,
                                          std::size_t logical_items,
                                          std::size_t value_size,
                                          int lane_count,
                                          std::size_t offset,
                                          std::size_t stride) {
  TI_ERROR_IF(lane_count <= 0,
              "{} packed strided transform lane count must be positive.",
              backend);
  const std::size_t payload_bytes =
      static_cast<std::size_t>(lane_count) * value_size;
  TI_ERROR_IF(stride < payload_bytes,
              "{} packed strided transform {} stride is smaller than payload.",
              backend, role);
  TI_ERROR_IF(offset % value_size != 0 || stride % value_size != 0,
              "{} packed strided transform {} offset/stride must align to "
              "value size.",
              backend, role);
  if (logical_items == 0) {
    return;
  }
  const std::size_t bytes = arr->get_nelement() * arr->get_element_size();
  TI_ERROR_IF(bytes < payload_bytes,
              "{} packed strided transform {} buffer is smaller than payload.",
              backend, role);
  TI_ERROR_IF(offset > bytes - payload_bytes,
              "{} packed strided transform {} offset is out of bounds.",
              backend, role);
  const std::size_t last =
      offset + (logical_items - 1) * stride + payload_bytes;
  TI_ERROR_IF(last > bytes,
              "{} packed strided transform {} range is out of bounds.",
              backend, role);
}

void check_transform_packed_strided_request(const char *backend,
                                            Ndarray *src,
                                            Ndarray *dst,
                                            int value_type,
                                            int lane_count,
                                            std::size_t src_offset,
                                            std::size_t src_stride,
                                            std::size_t dst_offset,
                                            std::size_t dst_stride) {
  TI_ERROR_IF(!src || !dst,
              "{} packed strided transform received a null ndarray.", backend);
  TI_ERROR_IF(src->get_nelement() != dst->get_nelement(),
              "{} packed strided transform source and destination sizes "
              "differ.",
              backend);
  const std::size_t value_size = transform_value_size(value_type);
  const std::size_t n = src->get_nelement();
  check_transform_packed_strided_range(
      backend, "source", src, n, value_size, lane_count, src_offset,
      src_stride);
  check_transform_packed_strided_range(
      backend, "destination", dst, n, value_size, lane_count, dst_offset,
      dst_stride);
}

void check_indexed_copy_strided_request(const char *backend,
                                        Ndarray *src,
                                        Ndarray *indices,
                                        Ndarray *dst,
                                        std::size_t item_bytes,
                                        std::size_t src_offset,
                                        std::size_t src_stride,
                                        std::size_t dst_offset,
                                        std::size_t dst_stride,
                                        bool scatter) {
  TI_ERROR_IF(!src || !indices || !dst,
              "{} strided indexed-copy received a null ndarray.", backend);
  TI_ERROR_IF(src->shape.size() != 1 || indices->shape.size() != 1 ||
                  dst->shape.size() != 1,
              "{} strided indexed-copy expects 1D ndarrays.", backend);
  TI_ERROR_IF(indices->get_element_size() != sizeof(int32_t),
              "{} strided indexed-copy expects i32 indices.", backend);
  TI_ERROR_IF(item_bytes == 0 || item_bytes % sizeof(uint32_t) != 0,
              "{} strided indexed-copy item size must be a positive "
              "uint32-word multiple.",
              backend);
  if (scatter) {
    TI_ERROR_IF(src->get_nelement() != indices->get_nelement(),
                "{} strided scatter expects source and indices sizes to "
                "match.",
                backend);
  } else {
    TI_ERROR_IF(indices->get_nelement() != dst->get_nelement(),
                "{} strided gather expects indices and destination sizes to "
                "match.",
                backend);
  }
  auto check_range = [&](const char *role, Ndarray *arr,
                         std::size_t logical_items, std::size_t offset,
                         std::size_t stride) {
    TI_ERROR_IF(stride < item_bytes,
                "{} strided indexed-copy {} stride is smaller than item "
                "size.",
                backend, role);
    TI_ERROR_IF(offset % sizeof(uint32_t) != 0 ||
                    stride % sizeof(uint32_t) != 0,
                "{} strided indexed-copy {} offset/stride must be "
                "uint32-word aligned.",
                backend, role);
    if (logical_items == 0) {
      return;
    }
    const std::size_t bytes = arr->get_nelement() * arr->get_element_size();
    TI_ERROR_IF(bytes < item_bytes,
                "{} strided indexed-copy {} buffer is smaller than item "
                "size.",
                backend, role);
    TI_ERROR_IF(offset > bytes - item_bytes,
                "{} strided indexed-copy {} offset is out of bounds.",
                backend, role);
    const std::size_t last = offset + (logical_items - 1) * stride + item_bytes;
    TI_ERROR_IF(last > bytes,
                "{} strided indexed-copy {} range is out of bounds.",
                backend, role);
  };
  check_range("source", src, src->get_nelement(), src_offset, src_stride);
  check_range("destination", dst, dst->get_nelement(), dst_offset,
              dst_stride);
}

std::size_t primitive_value_type_size(int value_type) {
  if (value_type >= 0 && value_type <= 2) {
    return sizeof(uint32_t);
  }
  if (value_type >= 3 && value_type <= 5) {
    return sizeof(uint64_t);
  }
  return 0;
}

void check_indexed_copy_dense_field_request(Program *program,
                                            const char *backend,
                                            SNode *src,
                                            Ndarray *indices,
                                            SNode *dst,
                                            int value_type,
                                            std::size_t src_n,
                                            std::size_t dst_n,
                                            bool scatter) {
  TI_ERROR_IF(!program || !src || !indices || !dst,
              "{} dense field indexed-copy received a null argument.",
              backend);
  TI_ERROR_IF(indices->shape.size() != 1,
              "{} dense field indexed-copy expects 1D indices.", backend);
  TI_ERROR_IF(indices->get_element_size() != sizeof(int32_t),
              "{} dense field indexed-copy expects i32 indices.", backend);
  const std::size_t item_bytes = primitive_value_type_size(value_type);
  TI_ERROR_IF(item_bytes == 0 || item_bytes % sizeof(uint32_t) != 0,
              "{} dense field indexed-copy item size must be a positive "
              "uint32-word multiple.",
              backend);
  if (scatter) {
    TI_ERROR_IF(src_n != indices->get_nelement(),
                "{} dense field scatter expects source and indices sizes to "
                "match.",
                backend);
  } else {
    TI_ERROR_IF(indices->get_nelement() != dst_n,
                "{} dense field gather expects indices and destination sizes "
                "to match.",
                backend);
  }
  const std::size_t src_stride = program->get_dense_field_stride(src, item_bytes);
  const std::size_t dst_stride = program->get_dense_field_stride(dst, item_bytes);
  TI_ERROR_IF(src_stride < item_bytes || dst_stride < item_bytes,
              "{} dense field indexed-copy received an invalid field stride.",
              backend);
  TI_ERROR_IF(src_stride % sizeof(uint32_t) != 0 ||
                  dst_stride % sizeof(uint32_t) != 0,
              "{} dense field indexed-copy stride must be uint32-word aligned.",
              backend);
}

void check_indexed_copy_dense_field_indices_field_request(Program *program,
                                                          const char *backend,
                                                          SNode *src,
                                                          SNode *indices,
                                                          SNode *dst,
                                                          int value_type,
                                                          std::size_t src_n,
                                                          std::size_t indices_n,
                                                          std::size_t dst_n,
                                                          bool scatter) {
  TI_ERROR_IF(!program || !src || !indices || !dst,
              "{} dense field indexed-copy received a null argument.",
              backend);
  const std::size_t item_bytes = primitive_value_type_size(value_type);
  TI_ERROR_IF(item_bytes == 0 || item_bytes % sizeof(uint32_t) != 0,
              "{} dense field indexed-copy item size must be a positive "
              "uint32-word multiple.",
              backend);
  if (scatter) {
    TI_ERROR_IF(src_n != indices_n,
                "{} dense field scatter expects source and indices sizes to "
                "match.",
                backend);
  } else {
    TI_ERROR_IF(indices_n != dst_n,
                "{} dense field gather expects indices and destination sizes "
                "to match.",
                backend);
  }
  const std::size_t src_stride = program->get_dense_field_stride(src, item_bytes);
  const std::size_t index_stride =
      program->get_dense_field_stride(indices, sizeof(int32_t));
  const std::size_t dst_stride = program->get_dense_field_stride(dst, item_bytes);
  TI_ERROR_IF(src_stride < item_bytes || dst_stride < item_bytes ||
                  index_stride < sizeof(int32_t),
              "{} dense field indexed-copy received an invalid field stride.",
              backend);
  TI_ERROR_IF(index_stride != sizeof(int32_t),
              "{} dense field indexed-copy currently requires contiguous i32 "
              "indices when indices are stored in a field.",
              backend);
  TI_ERROR_IF(src_stride % sizeof(uint32_t) != 0 ||
                  dst_stride % sizeof(uint32_t) != 0,
              "{} dense field indexed-copy stride must be uint32-word aligned.",
              backend);
}

void check_reduce_member_request(const char *backend,
                                 Ndarray *values,
                                 Ndarray *output,
                                 int value_type,
                                 std::size_t offset,
                                 std::size_t stride,
                                 int op) {
  TI_ERROR_IF(!values || !output,
              "{} strided reduce received a null ndarray.", backend);
  TI_ERROR_IF(values->shape.size() != 1 || output->shape.size() != 1,
              "{} strided reduce expects 1D ndarrays.", backend);
  TI_ERROR_IF(values->get_nelement() == 0,
              "{} strided reduce expects at least one input item.", backend);
  TI_ERROR_IF(output->get_nelement() < 1,
              "{} strided reduce output must contain at least one item.",
              backend);
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "{} strided reduce received an unsupported value type.",
              backend);
  TI_ERROR_IF(output->get_element_size() != value_size,
              "{} strided reduce output dtype does not match value type.",
              backend);
  TI_ERROR_IF(op < 0 || op > 2,
              "{} strided reduce supports only sum/min/max operations.",
              backend);
  TI_ERROR_IF(stride < value_size,
              "{} strided reduce source stride is smaller than value size.",
              backend);
  TI_ERROR_IF(offset % value_size != 0 || stride % value_size != 0,
              "{} strided reduce source offset/stride must align to value "
              "size.",
              backend);
  const std::size_t n = values->get_nelement();
  const std::size_t src_bytes = n * values->get_element_size();
  TI_ERROR_IF(src_bytes < value_size,
              "{} strided reduce source buffer is smaller than value size.",
              backend);
  TI_ERROR_IF(offset > src_bytes - value_size,
              "{} strided reduce source offset is out of bounds.", backend);
  const std::size_t last = offset + (n - 1) * stride + value_size;
  TI_ERROR_IF(last > src_bytes,
              "{} strided reduce source range is out of bounds.", backend);
}

void check_reduce_strided_request(const char *backend,
                                  Ndarray *values,
                                  Ndarray *output,
                                  int value_type,
                                  std::size_t values_offset,
                                  std::size_t values_stride,
                                  std::size_t output_offset,
                                  std::size_t output_stride,
                                  int op) {
  TI_ERROR_IF(!values || !output,
              "{} strided reduce received a null ndarray.", backend);
  TI_ERROR_IF(values->shape.size() != 1 || output->shape.size() != 1,
              "{} strided reduce expects 1D ndarrays.", backend);
  TI_ERROR_IF(values->get_nelement() == 0,
              "{} strided reduce expects at least one input item.", backend);
  TI_ERROR_IF(output->get_nelement() < 1,
              "{} strided reduce output must contain at least one item.",
              backend);
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "{} strided reduce received an unsupported value type.",
              backend);
  TI_ERROR_IF(op < 0 || op > 2,
              "{} strided reduce supports only sum/min/max operations.",
              backend);
  auto check_range = [&](const char *role, Ndarray *arr,
                         std::size_t logical_items, std::size_t offset,
                         std::size_t stride) {
    TI_ERROR_IF(stride < value_size,
                "{} strided reduce {} stride is smaller than value size.",
                backend, role);
    TI_ERROR_IF(offset % value_size != 0 || stride % value_size != 0,
                "{} strided reduce {} offset/stride must align to value "
                "size.",
                backend, role);
    const std::size_t bytes = arr->get_nelement() * arr->get_element_size();
    TI_ERROR_IF(bytes < value_size,
                "{} strided reduce {} buffer is smaller than value size.",
                backend, role);
    TI_ERROR_IF(offset > bytes - value_size,
                "{} strided reduce {} offset is out of bounds.", backend,
                role);
    const std::size_t last =
        offset + (logical_items - 1) * stride + value_size;
    TI_ERROR_IF(last > bytes,
                "{} strided reduce {} range is out of bounds.", backend,
                role);
  };
  check_range("source", values, values->get_nelement(), values_offset,
              values_stride);
  check_range("destination", output, 1, output_offset, output_stride);
}

void check_scan_member_request(const char *backend,
                               Ndarray *data,
                               int value_type,
                               std::size_t offset,
                               std::size_t stride) {
  TI_ERROR_IF(!data, "{} strided scan received a null ndarray.", backend);
  TI_ERROR_IF(data->shape.size() != 1, "{} strided scan expects a 1D ndarray.",
              backend);
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "{} strided scan received an unsupported value type.", backend);
  TI_ERROR_IF(stride < value_size,
              "{} strided scan source stride is smaller than value size.",
              backend);
  TI_ERROR_IF(offset % value_size != 0 || stride % value_size != 0,
              "{} strided scan source offset/stride must align to value size.",
              backend);
  const std::size_t n = data->get_nelement();
  if (n == 0) {
    return;
  }
  const std::size_t src_bytes = n * data->get_element_size();
  TI_ERROR_IF(src_bytes < value_size,
              "{} strided scan source buffer is smaller than value size.",
              backend);
  TI_ERROR_IF(offset > src_bytes - value_size,
              "{} strided scan source offset is out of bounds.", backend);
  const std::size_t last = offset + (n - 1) * stride + value_size;
  TI_ERROR_IF(last > src_bytes,
              "{} strided scan source range is out of bounds.", backend);
}

void check_scatter_add_member_request(const char *backend,
                                      Ndarray *src,
                                      Ndarray *indices,
                                      Ndarray *dst,
                                      int value_type,
                                      std::size_t offset,
                                      std::size_t stride) {
  TI_ERROR_IF(!src || !indices || !dst,
              "{} strided scatter-add received a null ndarray.", backend);
  TI_ERROR_IF(src->shape.size() != 1 || indices->shape.size() != 1 ||
                  dst->shape.size() != 1,
              "{} strided scatter-add expects 1D ndarrays.", backend);
  TI_ERROR_IF(src->get_nelement() != indices->get_nelement(),
              "{} strided scatter-add source and indices sizes differ.",
              backend);
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "{} strided scatter-add received an unsupported value type.",
              backend);
  TI_ERROR_IF(dst->get_element_size() != value_size ||
                  indices->get_element_size() != sizeof(int32_t),
              "{} strided scatter-add destination dtype or i32 index size "
              "mismatch.",
              backend);
  TI_ERROR_IF(stride < value_size,
              "{} strided scatter-add source stride is smaller than value "
              "size.",
              backend);
  TI_ERROR_IF(offset % value_size != 0 || stride % value_size != 0,
              "{} strided scatter-add source offset/stride must align to "
              "value size.",
              backend);
  const std::size_t n = src->get_nelement();
  if (n == 0) {
    return;
  }
  const std::size_t src_bytes = n * src->get_element_size();
  TI_ERROR_IF(src_bytes < value_size,
              "{} strided scatter-add source buffer is smaller than value "
              "size.",
              backend);
  TI_ERROR_IF(offset > src_bytes - value_size,
              "{} strided scatter-add source offset is out of bounds.",
              backend);
  const std::size_t last = offset + (n - 1) * stride + value_size;
  TI_ERROR_IF(last > src_bytes,
              "{} strided scatter-add source range is out of bounds.",
              backend);
}

void check_grouped_reduce_member_request(const char *backend,
                                         Ndarray *keys,
                                         Ndarray *values,
                                         Ndarray *output,
                                         int value_type,
                                         std::size_t offset,
                                         std::size_t stride,
                                         int op) {
  TI_ERROR_IF(!keys || !values || !output,
              "{} strided grouped reduce received a null ndarray.", backend);
  TI_ERROR_IF(keys->shape.size() != 1 || values->shape.size() != 1 ||
                  output->shape.size() != 1,
              "{} strided grouped reduce expects 1D ndarrays.", backend);
  TI_ERROR_IF(keys->get_nelement() != values->get_nelement(),
              "{} strided grouped reduce keys and values sizes differ.",
              backend);
  TI_ERROR_IF(output->get_nelement() == 0,
              "{} strided grouped reduce output must contain at least one "
              "group.",
              backend);
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "{} strided grouped reduce received an unsupported value type.",
              backend);
  TI_ERROR_IF(keys->get_element_size() != sizeof(int32_t) ||
                  output->get_element_size() != value_size,
              "{} strided grouped reduce output dtype or i32 key size "
              "mismatch.",
              backend);
  TI_ERROR_IF(op != 0,
              "{} strided grouped reduce currently supports only sum.",
              backend);
  TI_ERROR_IF(stride < value_size,
              "{} strided grouped reduce source stride is smaller than value "
              "size.",
              backend);
  TI_ERROR_IF(offset % value_size != 0 || stride % value_size != 0,
              "{} strided grouped reduce source offset/stride must align to "
              "value size.",
              backend);
  const std::size_t n = values->get_nelement();
  if (n == 0) {
    return;
  }
  const std::size_t values_bytes = n * values->get_element_size();
  TI_ERROR_IF(values_bytes < value_size,
              "{} strided grouped reduce source buffer is smaller than value "
              "size.",
              backend);
  TI_ERROR_IF(offset > values_bytes - value_size,
              "{} strided grouped reduce source offset is out of bounds.",
              backend);
  const std::size_t last = offset + (n - 1) * stride + value_size;
  TI_ERROR_IF(last > values_bytes,
              "{} strided grouped reduce source range is out of bounds.",
              backend);
}

void check_strided_range(const char *backend,
                         const char *role,
                         Ndarray *arr,
                         std::size_t logical_items,
                         std::size_t value_size,
                         std::size_t offset,
                         std::size_t stride) {
  TI_ERROR_IF(stride < value_size,
              "{} strided {} stride is smaller than value size.", backend,
              role);
  TI_ERROR_IF(offset % value_size != 0 || stride % value_size != 0,
              "{} strided {} offset/stride must align to value size.", backend,
              role);
  if (logical_items == 0) {
    return;
  }
  const std::size_t bytes = arr->get_nelement() * arr->get_element_size();
  TI_ERROR_IF(bytes < value_size,
              "{} strided {} buffer is smaller than value size.", backend,
              role);
  TI_ERROR_IF(offset > bytes - value_size,
              "{} strided {} offset is out of bounds.", backend, role);
  const std::size_t last = offset + (logical_items - 1) * stride + value_size;
  TI_ERROR_IF(last > bytes, "{} strided {} range is out of bounds.", backend,
              role);
}

void check_scatter_add_strided_request(const char *backend,
                                       Ndarray *src,
                                       Ndarray *indices,
                                       Ndarray *dst,
                                       int value_type,
                                       std::size_t src_offset,
                                       std::size_t src_stride,
                                       std::size_t dst_offset,
                                       std::size_t dst_stride) {
  TI_ERROR_IF(!src || !indices || !dst,
              "{} strided scatter-add received a null ndarray.", backend);
  TI_ERROR_IF(src->shape.size() != 1 || indices->shape.size() != 1 ||
                  dst->shape.size() != 1,
              "{} strided scatter-add expects 1D ndarrays.", backend);
  TI_ERROR_IF(src->get_nelement() != indices->get_nelement(),
              "{} strided scatter-add source and indices sizes differ.",
              backend);
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "{} strided scatter-add received an unsupported value type.",
              backend);
  TI_ERROR_IF(indices->get_element_size() != sizeof(int32_t),
              "{} strided scatter-add expects i32 indices.", backend);
  const std::size_t n = src->get_nelement();
  const std::size_t dst_items = dst->get_nelement();
  check_strided_range(backend, "scatter-add source", src, n, value_size,
                      src_offset, src_stride);
  check_strided_range(backend, "scatter-add destination", dst, dst_items,
                      value_size, dst_offset, dst_stride);
}

void check_grouped_reduce_strided_keys_request(const char *backend,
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
  TI_ERROR_IF(!keys || !values || !output,
              "{} strided grouped reduce received a null ndarray.", backend);
  TI_ERROR_IF(keys->shape.size() != 1 || values->shape.size() != 1 ||
                  output->shape.size() != 1,
              "{} strided grouped reduce expects 1D ndarrays.", backend);
  TI_ERROR_IF(keys->get_nelement() != values->get_nelement(),
              "{} strided grouped reduce keys and values sizes differ.",
              backend);
  TI_ERROR_IF(output->get_nelement() == 0,
              "{} strided grouped reduce output must contain at least one "
              "group.",
              backend);
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "{} strided grouped reduce received an unsupported value type.",
              backend);
  TI_ERROR_IF(op != 0,
              "{} strided grouped reduce currently supports only sum.",
              backend);
  check_strided_range(backend, "grouped reduce keys", keys,
                      keys->get_nelement(), sizeof(int32_t), keys_offset,
                      keys_stride);
  check_strided_range(backend, "grouped reduce source", values,
                      values->get_nelement(), value_size, values_offset,
                      values_stride);
  check_strided_range(backend, "grouped reduce output", output,
                      output->get_nelement(), value_size, output_offset,
                      output_stride);
}


std::size_t histogram_bin_type_size(int bin_type) {
  if (bin_type == 0) {
    return sizeof(int32_t);
  }
  if (bin_type == 4) {
    return sizeof(int64_t);
  }
  return 0;
}

bool native_dense_linear_root_child_supported(SNode *root_child) {
  return root_child &&
         (root_child->type == SNodeType::place ||
          root_child->type == SNodeType::dense);
}

std::size_t root_child_offset(SNode *root_child) {
  if (!root_child || !root_child->parent ||
      root_child->parent->type != SNodeType::root) {
    throw std::runtime_error(
        "Native dense field path expects a root child SNode.");
  }
  if (!native_dense_linear_root_child_supported(root_child)) {
    throw std::runtime_error(kNativeDenseSimpleLayoutMessage);
  }
  SNode *root = root_child->parent;
  const int child_id = root->child_id(root_child);
  for (int i = 0; i < child_id; ++i) {
    SNode *child = root->ch[i].get();
    if (!native_dense_linear_root_child_supported(child)) {
      throw std::runtime_error(kNativeDenseSimpleLayoutMessage);
    }
  }
  // The struct compiler may insert alignment padding between root children,
  // especially when 32-bit and 64-bit fields share a tree.  Summing the
  // preceding payload sizes therefore points before the real child storage.
  // The compiled SNode layout is the single source of truth for both kernel
  // addressing and native bulk operations.
  return root_child->offset_bytes_in_parent_cell;
}

uint8_t *map_cpu_dense_field(Program *program,
                             SNode *snode,
                             int value_type,
                             std::size_t n,
                             const char *op_name,
                             std::size_t *stride) {
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "{} received an unsupported dense field value type.", op_name);
  DevicePtr ptr = program->get_dense_field_device_ptr(snode);
  const std::size_t field_stride =
      program->get_dense_field_stride(snode, value_size);
  TI_ERROR_IF(field_stride < value_size,
              "{} received an invalid dense field stride.", op_name);
  if (stride) {
    *stride = field_stride;
  }
  const std::size_t span = n == 0 ? value_size : (n - 1) * field_stride + value_size;
  void *mapped = nullptr;
#ifdef TI_WITH_LLVM
  auto *cpu_device = dynamic_cast<cpu::CpuDevice *>(ptr.device);
  TI_ERROR_IF(!cpu_device, "{} expected CPU field storage.", op_name);
  RhiResult res = cpu_device->map_range_for_cpu_native(ptr, span, &mapped);
#else
  RhiResult res = RhiResult::invalid_usage;
#endif
  TI_ERROR_IF(res != RhiResult::success || !mapped,
              "{} failed to map CPU dense field storage.", op_name);
  return reinterpret_cast<uint8_t *>(mapped);
}

std::size_t dense_field_packed_scalar_items(std::size_t n,
                                            int lane_count,
                                            const char *op_name) {
  TI_ERROR_IF(lane_count <= 0,
              "{} received an invalid packed dense field lane count.",
              op_name);
  const auto lanes = static_cast<std::size_t>(lane_count);
  TI_ERROR_IF(n > std::numeric_limits<std::size_t>::max() / lanes,
              "{} received an oversized packed dense field request.",
              op_name);
  return n * lanes;
}

std::size_t dense_field_packed_bytes(int value_type,
                                     std::size_t n,
                                     int lane_count,
                                     const char *op_name) {
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "{} received an unsupported packed dense field value type.",
              op_name);
  const std::size_t scalar_items =
      dense_field_packed_scalar_items(n, lane_count, op_name);
  TI_ERROR_IF(scalar_items >
                  std::numeric_limits<std::size_t>::max() / value_size,
              "{} received an oversized packed dense field byte range.",
              op_name);
  return scalar_items * value_size;
}

std::size_t check_dense_field_packed_stride(Program *program,
                                            SNode *snode,
                                            int value_type,
                                            int lane_count,
                                            const char *op_name) {
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "{} received an unsupported packed dense field value type.",
              op_name);
  const std::size_t expected_stride =
      dense_field_packed_scalar_items(1, lane_count, op_name) * value_size;
  const std::size_t stride = program->get_dense_field_stride(snode, value_size);
  TI_ERROR_IF(stride != expected_stride,
              "{} expects a packed contiguous dense MatrixField layout.",
              op_name);
  return stride;
}

uint8_t *map_cpu_dense_field_packed(Program *program,
                                    SNode *snode,
                                    int value_type,
                                    std::size_t n,
                                    int lane_count,
                                    const char *op_name) {
  const std::size_t bytes =
      dense_field_packed_bytes(value_type, n, lane_count, op_name);
  check_dense_field_packed_stride(program, snode, value_type, lane_count,
                                  op_name);
  DevicePtr ptr = program->get_dense_field_device_ptr(snode);
  void *mapped = nullptr;
#ifdef TI_WITH_LLVM
  auto *cpu_device = dynamic_cast<cpu::CpuDevice *>(ptr.device);
  TI_ERROR_IF(!cpu_device, "{} expected CPU field storage.", op_name);
  RhiResult res = cpu_device->map_range_for_cpu_native(ptr, bytes, &mapped);
#else
  RhiResult res = RhiResult::invalid_usage;
#endif
  TI_ERROR_IF(res != RhiResult::success || !mapped,
              "{} failed to map CPU packed dense field storage.", op_name);
  return reinterpret_cast<uint8_t *>(mapped);
}

}  // namespace taichi::lang::primitive_detail

namespace taichi::lang {
using namespace primitive_detail;

DevicePtr Program::get_dense_field_device_ptr(SNode *snode) {
  TI_ERROR_IF(!snode, "Native dense field path received a null field.");
  TI_ERROR_IF(snode->type != SNodeType::place,
              "Native dense field path expects a place SNode.");
  SNode *parent = snode->parent;
  TI_ERROR_IF(!parent, "Native dense field path expects a placed field.");
  SNode *root_child = nullptr;
  std::size_t leaf_offset = 0;
  if (parent->type == SNodeType::root) {
    root_child = snode;
  } else {
    if (parent->type != SNodeType::dense || !parent->parent ||
        parent->parent->type != SNodeType::root) {
      throw std::runtime_error(kNativeDenseSimpleLayoutMessage);
    }
    root_child = parent;
    leaf_offset = snode->offset_bytes_in_parent_cell;
  }
  const int tree_id = root_child->parent->get_snode_tree_id();
  DevicePtr root_ptr = get_snode_tree_device_ptr(tree_id);
  const std::size_t root_offset =
      compile_config().arch == Arch::vulkan
          ? get_field_in_tree_offset(tree_id, root_child)
          : root_child_offset(root_child);
  return root_ptr.get_ptr(root_offset + leaf_offset);
}

std::size_t Program::get_dense_field_stride(SNode *snode,
                                            std::size_t value_size) {
  TI_ERROR_IF(!snode || !snode->parent,
              "Native dense field path received a null field.");
  if (snode->parent->type == SNodeType::dense) {
    return snode->parent->cell_size_bytes;
  }
  return value_size;
}

bool native_dense_field_bulk_arch(Arch arch) {
  return arch_is_cpu(arch) || arch == Arch::cuda || arch == Arch::vulkan;
}

}  // namespace taichi::lang
