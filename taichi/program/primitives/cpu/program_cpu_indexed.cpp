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
struct CpuStridedIndexedCopyTaskContext {
  const uint8_t *src{nullptr};
  const int32_t *indices{nullptr};
  uint8_t *dst{nullptr};
  std::size_t n{0};
  std::size_t index_bound{0};
  std::size_t item_bytes{0};
  std::size_t src_offset{0};
  std::size_t src_stride{0};
  std::size_t dst_offset{0};
  std::size_t dst_stride{0};
  bool scatter{false};
  int num_threads{1};
};

template <typename T>
struct CpuStridedGatherAddTaskContext {
  const uint8_t *src{nullptr};
  const int32_t *indices{nullptr};
  uint8_t *dst{nullptr};
  std::size_t n{0};
  std::size_t index_bound{0};
  std::size_t src_offset{0};
  std::size_t src_stride{sizeof(T)};
  std::size_t dst_offset{0};
  std::size_t dst_stride{sizeof(T)};
  int num_threads{1};
};

template <typename T>
void cpu_strided_gather_add_task(void *raw_ctx,
                                 int /*thread_id*/,
                                 int task_id) {
  auto *ctx = static_cast<CpuStridedGatherAddTaskContext<T> *>(raw_ctx);
  const int tid = task_id;
  const std::size_t begin =
      ctx->n * static_cast<std::size_t>(tid) /
      static_cast<std::size_t>(ctx->num_threads);
  const std::size_t end =
      ctx->n * static_cast<std::size_t>(tid + 1) /
      static_cast<std::size_t>(ctx->num_threads);
  for (std::size_t i = begin; i < end; ++i) {
    const auto index = static_cast<std::size_t>(ctx->indices[i]);
    if (index < ctx->index_bound) {
      const auto *value = reinterpret_cast<const T *>(
          ctx->src + ctx->src_offset + index * ctx->src_stride);
      auto *out = reinterpret_cast<T *>(
          ctx->dst + ctx->dst_offset + i * ctx->dst_stride);
      *out += *value;
    }
  }
}

template <typename T>
void cpu_gather_add_run_strided_to_strided_typed(
    const uint8_t *src_ptr,
    const int32_t *indices_ptr,
    uint8_t *dst_ptr,
    std::size_t n,
    std::size_t index_bound,
    std::size_t src_offset,
    std::size_t src_stride,
    std::size_t dst_offset,
    std::size_t dst_stride,
    bool use_parallel,
    int target_threads,
    int max_threads) {
  if (use_parallel) {
    CpuStridedGatherAddTaskContext<T> ctx;
    ctx.src = src_ptr;
    ctx.indices = indices_ptr;
    ctx.dst = dst_ptr;
    ctx.n = n;
    ctx.index_bound = index_bound;
    ctx.src_offset = src_offset;
    ctx.src_stride = src_stride;
    ctx.dst_offset = dst_offset;
    ctx.dst_stride = dst_stride;
    ctx.num_threads = target_threads;
    auto pool = get_cpu_primitive_thread_pool(max_threads);
    pool->run(target_threads, target_threads, &ctx,
             cpu_strided_gather_add_task<T>);
    return;
  }
  for (std::size_t i = 0; i < n; ++i) {
    const auto index = static_cast<std::size_t>(indices_ptr[i]);
    if (index < index_bound) {
      const auto *value =
          reinterpret_cast<const T *>(src_ptr + src_offset +
                                      index * src_stride);
      auto *out =
          reinterpret_cast<T *>(dst_ptr + dst_offset + i * dst_stride);
      *out += *value;
    }
  }
}

using cpu::copy_indexed_payload;
using cpu::zero_indexed_payload;

void cpu_strided_indexed_copy_task(void *raw_ctx,
                                   int /*thread_id*/,
                                   int task_id) {
  auto *ctx = static_cast<CpuStridedIndexedCopyTaskContext *>(raw_ctx);
  const int tid = task_id;
  const std::size_t begin =
      ctx->n * static_cast<std::size_t>(tid) /
      static_cast<std::size_t>(ctx->num_threads);
  const std::size_t end =
      ctx->n * static_cast<std::size_t>(tid + 1) /
      static_cast<std::size_t>(ctx->num_threads);
  if (ctx->scatter) {
    for (std::size_t i = begin; i < end; ++i) {
      const auto index = static_cast<std::size_t>(ctx->indices[i]);
      if (index < ctx->index_bound) {
        copy_indexed_payload(
            ctx->dst + ctx->dst_offset + index * ctx->dst_stride,
            ctx->src + ctx->src_offset + i * ctx->src_stride,
            ctx->item_bytes);
      }
    }
  } else {
    for (std::size_t i = begin; i < end; ++i) {
      const auto index = static_cast<std::size_t>(ctx->indices[i]);
      if (index < ctx->index_bound) {
        copy_indexed_payload(
            ctx->dst + ctx->dst_offset + i * ctx->dst_stride,
            ctx->src + ctx->src_offset + index * ctx->src_stride,
            ctx->item_bytes);
      } else {
        zero_indexed_payload(
            ctx->dst + ctx->dst_offset + i * ctx->dst_stride,
            ctx->item_bytes);
      }
    }
  }
}
}  // namespace

bool Program::cpu_indexed_copy_available() const {
  return arch_is_cpu(compile_config().arch);
}

std::size_t Program::cpu_gather_ndarray(Ndarray *src,
                                        Ndarray *indices,
                                        Ndarray *dst) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native gather is only available on CPU backends.");
  TI_ERROR_IF(!src || !indices || !dst,
              "CPU native gather received a null ndarray.");
  TI_ERROR_IF(src->shape.size() != 1 || indices->shape.size() != 1 ||
                  dst->shape.size() != 1,
              "CPU native gather currently expects 1D ndarrays.");
  TI_ERROR_IF(indices->get_nelement() != dst->get_nelement(),
              "CPU native gather expects indices and destination sizes to "
              "match.");
  TI_ERROR_IF(src->get_element_size() != dst->get_element_size(),
              "CPU native gather source and destination dtypes differ.");
  const std::size_t item_bytes = src->get_element_size();
  TI_ERROR_IF(item_bytes == 0 || item_bytes % sizeof(uint32_t) != 0 ||
                  indices->get_element_size() != sizeof(int32_t),
              "CPU native gather currently expects 4-byte aligned values and "
              "i32 indices.");
  const std::size_t n = indices->get_nelement();
  const std::size_t src_items = src->get_nelement();
  if (n == 0) {
    return 0;
  }
  auto *src_ptr =
      reinterpret_cast<const uint8_t *>(get_ndarray_data_ptr_as_int(src));
  auto *indices_ptr =
      reinterpret_cast<const int32_t *>(get_ndarray_data_ptr_as_int(indices));
  auto *dst_ptr = reinterpret_cast<uint8_t *>(get_ndarray_data_ptr_as_int(dst));
  TI_ERROR_IF(!src_ptr || !indices_ptr || !dst_ptr,
              "CPU native gather received a null data pointer.");
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int partitions = cpu::indexed_copy_partitions(n, max_threads, false);
  auto *pool = partitions > 1 ? get_cpu_primitive_thread_pool(max_threads) : nullptr;
  cpu::indexed_copy(src_ptr, indices_ptr, dst_ptr, n, src_items, item_bytes,
                    false, partitions, pool);
  return 0;
}

std::size_t Program::cpu_gather_strided_ndarray(Ndarray *src,
                                                Ndarray *indices,
                                                Ndarray *dst,
                                                std::size_t item_bytes,
                                                std::size_t src_offset,
                                                std::size_t src_stride,
                                                std::size_t dst_offset,
                                                std::size_t dst_stride) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native strided gather is only available on CPU backends.");
  check_indexed_copy_strided_request("CPU native", src, indices, dst,
                                     item_bytes, src_offset, src_stride,
                                     dst_offset, dst_stride, false);
  const std::size_t n = indices->get_nelement();
  const std::size_t src_items = src->get_nelement();
  if (n == 0) {
    return 0;
  }
  auto *src_ptr =
      reinterpret_cast<const uint8_t *>(get_ndarray_data_ptr_as_int(src));
  auto *indices_ptr =
      reinterpret_cast<const int32_t *>(get_ndarray_data_ptr_as_int(indices));
  auto *dst_ptr = reinterpret_cast<uint8_t *>(get_ndarray_data_ptr_as_int(dst));
  TI_ERROR_IF(!src_ptr || !indices_ptr || !dst_ptr,
              "CPU native strided gather received a null data pointer.");
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int chunk_items = 32768;
  const int target_threads = static_cast<int>(
      std::min<std::size_t>((n + chunk_items - 1) / chunk_items,
                            static_cast<std::size_t>(max_threads)));
  if (n >= 65536 && target_threads > 1) {
    CpuStridedIndexedCopyTaskContext ctx;
    ctx.src = src_ptr;
    ctx.indices = indices_ptr;
    ctx.dst = dst_ptr;
    ctx.n = n;
    ctx.index_bound = src_items;
    ctx.item_bytes = item_bytes;
    ctx.src_offset = src_offset;
    ctx.src_stride = src_stride;
    ctx.dst_offset = dst_offset;
    ctx.dst_stride = dst_stride;
    ctx.scatter = false;
    ctx.num_threads = target_threads;
    auto pool = get_cpu_primitive_thread_pool(max_threads);
    pool->run(target_threads, target_threads, &ctx,
             cpu_strided_indexed_copy_task);
    return 0;
  }
  for (std::size_t i = 0; i < n; ++i) {
    const auto index = static_cast<std::size_t>(indices_ptr[i]);
    if (index < src_items) {
      std::memcpy(dst_ptr + dst_offset + i * dst_stride,
                  src_ptr + src_offset + index * src_stride, item_bytes);
    } else {
      std::memset(dst_ptr + dst_offset + i * dst_stride, 0, item_bytes);
    }
  }
  return 0;
}

std::size_t Program::cpu_gather_dense_field(SNode *src,
                                            Ndarray *indices,
                                            SNode *dst,
                                            int value_type,
                                            std::size_t src_n,
                                            std::size_t dst_n) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native dense field gather is only available on CPU "
              "backends.");
  check_indexed_copy_dense_field_request(this, "CPU native", src, indices, dst,
                                         value_type, src_n, dst_n, false);
  const std::size_t n = indices->get_nelement();
  if (n == 0) {
    return 0;
  }
  const std::size_t item_bytes = primitive_value_type_size(value_type);
  std::size_t src_stride = 0;
  std::size_t dst_stride = 0;
  const auto *src_ptr = map_cpu_dense_field(
      this, src, value_type, src_n, "CPU native dense field gather",
      &src_stride);
  auto *dst_ptr = map_cpu_dense_field(
      this, dst, value_type, dst_n, "CPU native dense field gather",
      &dst_stride);
  auto *indices_ptr =
      reinterpret_cast<const int32_t *>(get_ndarray_data_ptr_as_int(indices));
  TI_ERROR_IF(!src_ptr || !indices_ptr || !dst_ptr,
              "CPU native dense field gather received a null data pointer.");
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int chunk_items = 32768;
  const int target_threads = static_cast<int>(
      std::min<std::size_t>((n + chunk_items - 1) / chunk_items,
                            static_cast<std::size_t>(max_threads)));
  if (n >= 65536 && target_threads > 1) {
    CpuStridedIndexedCopyTaskContext ctx;
    ctx.src = src_ptr;
    ctx.indices = indices_ptr;
    ctx.dst = dst_ptr;
    ctx.n = n;
    ctx.index_bound = src_n;
    ctx.item_bytes = item_bytes;
    ctx.src_offset = 0;
    ctx.src_stride = src_stride;
    ctx.dst_offset = 0;
    ctx.dst_stride = dst_stride;
    ctx.scatter = false;
    ctx.num_threads = target_threads;
    auto pool = get_cpu_primitive_thread_pool(max_threads);
    pool->run(target_threads, target_threads, &ctx,
             cpu_strided_indexed_copy_task);
    return 0;
  }
  for (std::size_t i = 0; i < n; ++i) {
    const auto index = static_cast<std::size_t>(indices_ptr[i]);
    if (index < src_n) {
      std::memcpy(dst_ptr + i * dst_stride, src_ptr + index * src_stride,
                  item_bytes);
    } else {
      std::memset(dst_ptr + i * dst_stride, 0, item_bytes);
    }
  }
  return 0;
}

std::size_t Program::cpu_gather_dense_field_packed(SNode *src,
                                                   Ndarray *indices,
                                                   SNode *dst,
                                                   int value_type,
                                                   std::size_t src_n,
                                                   std::size_t dst_n,
                                                   int lane_count) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native packed dense field gather is only available on CPU "
              "backends.");
  TI_ERROR_IF(!indices || indices->shape.size() != 1 ||
                  indices->get_nelement() != dst_n ||
                  indices->get_element_size() != sizeof(int32_t),
              "CPU native packed dense field gather expects 1D i32 indices "
              "matching destination size.");
  const std::size_t n = indices->get_nelement();
  if (n == 0) {
    return 0;
  }
  const std::size_t item_bytes =
      dense_field_packed_bytes(value_type, 1, lane_count,
                               "CPU packed dense field gather");
  const auto *src_ptr = map_cpu_dense_field_packed(
      this, src, value_type, src_n, lane_count,
      "CPU packed dense field gather");
  auto *dst_ptr = map_cpu_dense_field_packed(
      this, dst, value_type, dst_n, lane_count,
      "CPU packed dense field gather");
  auto *indices_ptr =
      reinterpret_cast<const int32_t *>(get_ndarray_data_ptr_as_int(indices));
  TI_ERROR_IF(!src_ptr || !indices_ptr || !dst_ptr,
              "CPU native packed dense field gather received a null data "
              "pointer.");
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int chunk_items = 32768;
  const int target_threads = static_cast<int>(
      std::min<std::size_t>((n + chunk_items - 1) / chunk_items,
                            static_cast<std::size_t>(max_threads)));
  if (n >= 65536 && target_threads > 1) {
    CpuStridedIndexedCopyTaskContext ctx;
    ctx.src = src_ptr;
    ctx.indices = indices_ptr;
    ctx.dst = dst_ptr;
    ctx.n = n;
    ctx.index_bound = src_n;
    ctx.item_bytes = item_bytes;
    ctx.src_offset = 0;
    ctx.src_stride = item_bytes;
    ctx.dst_offset = 0;
    ctx.dst_stride = item_bytes;
    ctx.scatter = false;
    ctx.num_threads = target_threads;
    auto pool = get_cpu_primitive_thread_pool(max_threads);
    pool->run(target_threads, target_threads, &ctx,
             cpu_strided_indexed_copy_task);
    return 0;
  }
  for (std::size_t i = 0; i < n; ++i) {
    const auto index = static_cast<std::size_t>(indices_ptr[i]);
    if (index < src_n) {
      std::memcpy(dst_ptr + i * item_bytes, src_ptr + index * item_bytes,
                  item_bytes);
    } else {
      std::memset(dst_ptr + i * item_bytes, 0, item_bytes);
    }
  }
  return 0;
}

std::size_t Program::cpu_gather_dense_field_packed_indices_field(
    SNode *src,
    SNode *indices,
    SNode *dst,
    int value_type,
    std::size_t src_n,
    std::size_t indices_n,
    std::size_t dst_n,
    int lane_count) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native packed dense field gather is only available on CPU "
              "backends.");
  TI_ERROR_IF(indices_n != dst_n,
              "CPU native packed dense field gather expects field indices "
              "matching destination size.");
  const std::size_t n = indices_n;
  if (n == 0) {
    return 0;
  }
  const std::size_t item_bytes =
      dense_field_packed_bytes(value_type, 1, lane_count,
                               "CPU packed dense field gather");
  const auto *src_ptr = map_cpu_dense_field_packed(
      this, src, value_type, src_n, lane_count,
      "CPU packed dense field gather");
  std::size_t indices_stride = 0;
  const auto *indices_ptr_bytes = map_cpu_dense_field(
      this, indices, 0, indices_n, "CPU packed dense field gather",
      &indices_stride);
  auto *dst_ptr = map_cpu_dense_field_packed(
      this, dst, value_type, dst_n, lane_count,
      "CPU packed dense field gather");
  TI_ERROR_IF(indices_stride != sizeof(int32_t),
              "CPU packed dense field gather requires contiguous i32 field "
              "indices.");
  const auto *indices_ptr =
      reinterpret_cast<const int32_t *>(indices_ptr_bytes);
  TI_ERROR_IF(!src_ptr || !indices_ptr || !dst_ptr,
              "CPU native packed dense field gather received a null data "
              "pointer.");
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int chunk_items = 32768;
  const int target_threads = static_cast<int>(
      std::min<std::size_t>((n + chunk_items - 1) / chunk_items,
                            static_cast<std::size_t>(max_threads)));
  if (n >= 65536 && target_threads > 1) {
    CpuStridedIndexedCopyTaskContext ctx;
    ctx.src = src_ptr;
    ctx.indices = indices_ptr;
    ctx.dst = dst_ptr;
    ctx.n = n;
    ctx.index_bound = src_n;
    ctx.item_bytes = item_bytes;
    ctx.src_offset = 0;
    ctx.src_stride = item_bytes;
    ctx.dst_offset = 0;
    ctx.dst_stride = item_bytes;
    ctx.scatter = false;
    ctx.num_threads = target_threads;
    auto pool = get_cpu_primitive_thread_pool(max_threads);
    pool->run(target_threads, target_threads, &ctx,
             cpu_strided_indexed_copy_task);
    return 0;
  }
  for (std::size_t i = 0; i < n; ++i) {
    const auto index = static_cast<std::size_t>(indices_ptr[i]);
    if (index < src_n) {
      std::memcpy(dst_ptr + i * item_bytes, src_ptr + index * item_bytes,
                  item_bytes);
    } else {
      std::memset(dst_ptr + i * item_bytes, 0, item_bytes);
    }
  }
  return 0;
}

std::size_t Program::cpu_gather_dense_field_indices_field(
    SNode *src,
    SNode *indices,
    SNode *dst,
    int value_type,
    std::size_t src_n,
    std::size_t indices_n,
    std::size_t dst_n) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native dense field gather is only available on CPU "
              "backends.");
  check_indexed_copy_dense_field_indices_field_request(
      this, "CPU native", src, indices, dst, value_type, src_n, indices_n,
      dst_n, false);
  const std::size_t n = indices_n;
  if (n == 0) {
    return 0;
  }
  const std::size_t item_bytes = primitive_value_type_size(value_type);
  std::size_t src_stride = 0;
  std::size_t indices_stride = 0;
  std::size_t dst_stride = 0;
  const auto *src_ptr = map_cpu_dense_field(
      this, src, value_type, src_n, "CPU native dense field gather",
      &src_stride);
  const auto *indices_ptr_bytes = map_cpu_dense_field(
      this, indices, 0, indices_n, "CPU native dense field gather",
      &indices_stride);
  auto *dst_ptr = map_cpu_dense_field(
      this, dst, value_type, dst_n, "CPU native dense field gather",
      &dst_stride);
  TI_ERROR_IF(indices_stride != sizeof(int32_t),
              "CPU native dense field gather requires contiguous i32 field "
              "indices.");
  const auto *indices_ptr =
      reinterpret_cast<const int32_t *>(indices_ptr_bytes);
  TI_ERROR_IF(!src_ptr || !indices_ptr || !dst_ptr,
              "CPU native dense field gather received a null data pointer.");
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int chunk_items = 32768;
  const int target_threads = static_cast<int>(
      std::min<std::size_t>((n + chunk_items - 1) / chunk_items,
                            static_cast<std::size_t>(max_threads)));
  if (n >= 65536 && target_threads > 1) {
    CpuStridedIndexedCopyTaskContext ctx;
    ctx.src = src_ptr;
    ctx.indices = indices_ptr;
    ctx.dst = dst_ptr;
    ctx.n = n;
    ctx.index_bound = src_n;
    ctx.item_bytes = item_bytes;
    ctx.src_offset = 0;
    ctx.src_stride = src_stride;
    ctx.dst_offset = 0;
    ctx.dst_stride = dst_stride;
    ctx.scatter = false;
    ctx.num_threads = target_threads;
    auto pool = get_cpu_primitive_thread_pool(max_threads);
    pool->run(target_threads, target_threads, &ctx,
             cpu_strided_indexed_copy_task);
    return 0;
  }
  for (std::size_t i = 0; i < n; ++i) {
    const auto index = static_cast<std::size_t>(indices_ptr[i]);
    if (index < src_n) {
      std::memcpy(dst_ptr + i * dst_stride, src_ptr + index * src_stride,
                  item_bytes);
    } else {
      std::memset(dst_ptr + i * dst_stride, 0, item_bytes);
    }
  }
  return 0;
}

std::size_t Program::cpu_gather_add_ndarray(Ndarray *src,
                                            Ndarray *indices,
                                            Ndarray *dst,
                                            int value_type) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native gather-add is only available on CPU backends.");
  TI_ERROR_IF(!src || !indices || !dst,
              "CPU native gather-add received a null ndarray.");
  TI_ERROR_IF(src->shape.size() != 1 || indices->shape.size() != 1 ||
                  dst->shape.size() != 1,
              "CPU native gather-add expects 1D ndarrays.");
  TI_ERROR_IF(indices->get_nelement() != dst->get_nelement(),
              "CPU native gather-add expects indices and destination sizes to "
              "match.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CPU native gather-add received an unsupported value type.");
  TI_ERROR_IF(src->get_element_size() != value_size ||
                  dst->get_element_size() != value_size ||
                  indices->get_element_size() != sizeof(int32_t),
              "CPU native gather-add dtype does not match value type or i32 "
              "index size.");
  const std::size_t n = indices->get_nelement();
  if (n == 0) {
    return 0;
  }
  const auto *src_ptr =
      reinterpret_cast<const uint8_t *>(get_ndarray_data_ptr_as_int(src));
  const auto *indices_ptr =
      reinterpret_cast<const int32_t *>(get_ndarray_data_ptr_as_int(indices));
  auto *dst_ptr = reinterpret_cast<uint8_t *>(get_ndarray_data_ptr_as_int(dst));
  TI_ERROR_IF(!src_ptr || !indices_ptr || !dst_ptr,
              "CPU native gather-add received a null data pointer.");
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int chunk_items = 32768;
  const int target_threads = static_cast<int>(
      std::min<std::size_t>((n + chunk_items - 1) / chunk_items,
                            static_cast<std::size_t>(max_threads)));
  const bool use_parallel = cpu_use_parallel_simple_loop(n, target_threads);
  switch (value_type) {
    case 1:
      cpu_gather_add_run_strided_to_strided_typed<float>(
          src_ptr, indices_ptr, dst_ptr, n, src->get_nelement(), 0,
          value_size, 0, value_size, use_parallel, target_threads,
          max_threads);
      return 0;
    case 5:
      cpu_gather_add_run_strided_to_strided_typed<double>(
          src_ptr, indices_ptr, dst_ptr, n, src->get_nelement(), 0,
          value_size, 0, value_size, use_parallel, target_threads,
          max_threads);
      return 0;
    default:
      TI_ERROR("CPU native gather-add is supported only for f32/f64 "
               "gradients.");
  }
  return 0;
}

std::size_t Program::cpu_gather_add_dense_field(SNode *src,
                                                Ndarray *indices,
                                                SNode *dst,
                                                int value_type,
                                                std::size_t src_n,
                                                std::size_t dst_n) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native dense field gather-add is only available on CPU "
              "backends.");
  check_indexed_copy_dense_field_request(this, "CPU native", src, indices, dst,
                                         value_type, src_n, dst_n, false);
  const std::size_t n = indices->get_nelement();
  TI_ERROR_IF(n != dst_n,
              "CPU native dense field gather-add expects destination size to "
              "match indices size.");
  if (n == 0) {
    return 0;
  }
  std::size_t src_stride = 0;
  std::size_t dst_stride = 0;
  const auto *src_ptr = map_cpu_dense_field(
      this, src, value_type, src_n, "CPU native dense field gather-add",
      &src_stride);
  auto *dst_ptr = map_cpu_dense_field(
      this, dst, value_type, dst_n, "CPU native dense field gather-add",
      &dst_stride);
  const auto *indices_ptr =
      reinterpret_cast<const int32_t *>(get_ndarray_data_ptr_as_int(indices));
  TI_ERROR_IF(!src_ptr || !indices_ptr || !dst_ptr,
              "CPU native dense field gather-add received a null data "
              "pointer.");
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int chunk_items = 32768;
  const int target_threads = static_cast<int>(
      std::min<std::size_t>((n + chunk_items - 1) / chunk_items,
                            static_cast<std::size_t>(max_threads)));
  const bool use_parallel = cpu_use_parallel_simple_loop(n, target_threads);
  switch (value_type) {
    case 1:
      cpu_gather_add_run_strided_to_strided_typed<float>(
          src_ptr, indices_ptr, dst_ptr, n, src_n, 0, src_stride, 0,
          dst_stride, use_parallel, target_threads, max_threads);
      return 0;
    case 5:
      cpu_gather_add_run_strided_to_strided_typed<double>(
          src_ptr, indices_ptr, dst_ptr, n, src_n, 0, src_stride, 0,
          dst_stride, use_parallel, target_threads, max_threads);
      return 0;
    default:
      TI_ERROR("CPU native dense field gather-add is supported only for "
               "f32/f64 gradients.");
  }
  return 0;
}

std::size_t Program::cpu_gather_add_dense_field_indices_field(
    SNode *src,
    SNode *indices,
    SNode *dst,
    int value_type,
    std::size_t src_n,
    std::size_t indices_n,
    std::size_t dst_n) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native dense field gather-add is only available on CPU "
              "backends.");
  check_indexed_copy_dense_field_indices_field_request(
      this, "CPU native", src, indices, dst, value_type, src_n, indices_n,
      dst_n, false);
  TI_ERROR_IF(indices_n != dst_n,
              "CPU native dense field gather-add expects destination size to "
              "match indices size.");
  if (indices_n == 0) {
    return 0;
  }
  std::size_t src_stride = 0;
  std::size_t indices_stride = 0;
  std::size_t dst_stride = 0;
  const auto *src_ptr = map_cpu_dense_field(
      this, src, value_type, src_n, "CPU native dense field gather-add",
      &src_stride);
  const auto *indices_ptr_bytes = map_cpu_dense_field(
      this, indices, 0, indices_n, "CPU native dense field gather-add",
      &indices_stride);
  auto *dst_ptr = map_cpu_dense_field(
      this, dst, value_type, dst_n, "CPU native dense field gather-add",
      &dst_stride);
  TI_ERROR_IF(indices_stride != sizeof(int32_t),
              "CPU native dense field gather-add requires contiguous i32 "
              "field indices.");
  const auto *indices_ptr =
      reinterpret_cast<const int32_t *>(indices_ptr_bytes);
  TI_ERROR_IF(!src_ptr || !indices_ptr || !dst_ptr,
              "CPU native dense field gather-add received a null data "
              "pointer.");
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int chunk_items = 32768;
  const int target_threads = static_cast<int>(
      std::min<std::size_t>((indices_n + chunk_items - 1) / chunk_items,
                            static_cast<std::size_t>(max_threads)));
  const bool use_parallel =
      cpu_use_parallel_simple_loop(indices_n, target_threads);
  switch (value_type) {
    case 1:
      cpu_gather_add_run_strided_to_strided_typed<float>(
          src_ptr, indices_ptr, dst_ptr, indices_n, src_n, 0, src_stride, 0,
          dst_stride, use_parallel, target_threads, max_threads);
      return 0;
    case 5:
      cpu_gather_add_run_strided_to_strided_typed<double>(
          src_ptr, indices_ptr, dst_ptr, indices_n, src_n, 0, src_stride, 0,
          dst_stride, use_parallel, target_threads, max_threads);
      return 0;
    default:
      TI_ERROR("CPU native dense field gather-add is supported only for "
               "f32/f64 gradients.");
  }
  return 0;
}

std::size_t Program::cpu_scatter_ndarray(Ndarray *src,
                                         Ndarray *indices,
                                         Ndarray *dst) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native scatter is only available on CPU backends.");
  TI_ERROR_IF(!src || !indices || !dst,
              "CPU native scatter received a null ndarray.");
  TI_ERROR_IF(src->shape.size() != 1 || indices->shape.size() != 1 ||
                  dst->shape.size() != 1,
              "CPU native scatter currently expects 1D ndarrays.");
  TI_ERROR_IF(src->get_nelement() != indices->get_nelement(),
              "CPU native scatter expects source and indices sizes to match.");
  TI_ERROR_IF(src->get_element_size() != dst->get_element_size(),
              "CPU native scatter source and destination dtypes differ.");
  const std::size_t item_bytes = src->get_element_size();
  TI_ERROR_IF(item_bytes == 0 || item_bytes % sizeof(uint32_t) != 0 ||
                  indices->get_element_size() != sizeof(int32_t),
              "CPU native scatter currently expects 4-byte aligned values and "
              "i32 indices.");
  const std::size_t n = indices->get_nelement();
  const std::size_t dst_items = dst->get_nelement();
  if (n == 0) {
    return 0;
  }
  auto *src_ptr =
      reinterpret_cast<const uint8_t *>(get_ndarray_data_ptr_as_int(src));
  auto *indices_ptr =
      reinterpret_cast<const int32_t *>(get_ndarray_data_ptr_as_int(indices));
  auto *dst_ptr = reinterpret_cast<uint8_t *>(get_ndarray_data_ptr_as_int(dst));
  TI_ERROR_IF(!src_ptr || !indices_ptr || !dst_ptr,
              "CPU native scatter received a null data pointer.");
  validate_cpu_plain_scatter_indices(indices_ptr, n, dst_items);
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int partitions = cpu::indexed_copy_partitions(n, max_threads, true);
  auto *pool = partitions > 1 ? get_cpu_primitive_thread_pool(max_threads) : nullptr;
  cpu::indexed_copy(src_ptr, indices_ptr, dst_ptr, n, dst_items, item_bytes,
                    true, partitions, pool);
  return 0;
}

std::size_t Program::cpu_scatter_strided_ndarray(Ndarray *src,
                                                 Ndarray *indices,
                                                 Ndarray *dst,
                                                 std::size_t item_bytes,
                                                 std::size_t src_offset,
                                                 std::size_t src_stride,
                                                 std::size_t dst_offset,
                                                 std::size_t dst_stride) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native strided scatter is only available on CPU backends.");
  check_indexed_copy_strided_request("CPU native", src, indices, dst,
                                     item_bytes, src_offset, src_stride,
                                     dst_offset, dst_stride, true);
  const std::size_t n = indices->get_nelement();
  const std::size_t dst_items = dst->get_nelement();
  if (n == 0) {
    return 0;
  }
  auto *src_ptr =
      reinterpret_cast<const uint8_t *>(get_ndarray_data_ptr_as_int(src));
  auto *indices_ptr =
      reinterpret_cast<const int32_t *>(get_ndarray_data_ptr_as_int(indices));
  auto *dst_ptr = reinterpret_cast<uint8_t *>(get_ndarray_data_ptr_as_int(dst));
  TI_ERROR_IF(!src_ptr || !indices_ptr || !dst_ptr,
              "CPU native strided scatter received a null data pointer.");
  validate_cpu_plain_scatter_indices(indices_ptr, n, dst_items);
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int target_threads =
      cpu_indexed_copy_target_threads(n, max_threads, true);
  if (n >= 65536 && target_threads > 1) {
    CpuStridedIndexedCopyTaskContext ctx;
    ctx.src = src_ptr;
    ctx.indices = indices_ptr;
    ctx.dst = dst_ptr;
    ctx.n = n;
    ctx.index_bound = dst_items;
    ctx.item_bytes = item_bytes;
    ctx.src_offset = src_offset;
    ctx.src_stride = src_stride;
    ctx.dst_offset = dst_offset;
    ctx.dst_stride = dst_stride;
    ctx.scatter = true;
    ctx.num_threads = target_threads;
    auto pool = get_cpu_primitive_thread_pool(max_threads);
    pool->run(target_threads, target_threads, &ctx,
             cpu_strided_indexed_copy_task);
    return 0;
  }
  for (std::size_t i = 0; i < n; ++i) {
    const auto index = static_cast<std::size_t>(indices_ptr[i]);
    if (index < dst_items) {
      std::memcpy(dst_ptr + dst_offset + index * dst_stride,
                  src_ptr + src_offset + i * src_stride, item_bytes);
    }
  }
  return 0;
}

std::size_t Program::cpu_scatter_dense_field(SNode *src,
                                             Ndarray *indices,
                                             SNode *dst,
                                             int value_type,
                                             std::size_t src_n,
                                             std::size_t dst_n) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native dense field scatter is only available on CPU "
              "backends.");
  check_indexed_copy_dense_field_request(this, "CPU native", src, indices, dst,
                                         value_type, src_n, dst_n, true);
  const std::size_t n = indices->get_nelement();
  if (n == 0) {
    return 0;
  }
  const std::size_t item_bytes = primitive_value_type_size(value_type);
  std::size_t src_stride = 0;
  std::size_t dst_stride = 0;
  const auto *src_ptr = map_cpu_dense_field(
      this, src, value_type, src_n, "CPU native dense field scatter",
      &src_stride);
  auto *dst_ptr = map_cpu_dense_field(
      this, dst, value_type, dst_n, "CPU native dense field scatter",
      &dst_stride);
  auto *indices_ptr =
      reinterpret_cast<const int32_t *>(get_ndarray_data_ptr_as_int(indices));
  TI_ERROR_IF(!src_ptr || !indices_ptr || !dst_ptr,
              "CPU native dense field scatter received a null data pointer.");
  validate_cpu_plain_scatter_indices(indices_ptr, n, dst_n);
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int chunk_items = 32768;
  const int target_threads = static_cast<int>(
      std::min<std::size_t>((n + chunk_items - 1) / chunk_items,
                            static_cast<std::size_t>(max_threads)));
  if (n >= 65536 && target_threads > 1) {
    CpuStridedIndexedCopyTaskContext ctx;
    ctx.src = src_ptr;
    ctx.indices = indices_ptr;
    ctx.dst = dst_ptr;
    ctx.n = n;
    ctx.index_bound = dst_n;
    ctx.item_bytes = item_bytes;
    ctx.src_offset = 0;
    ctx.src_stride = src_stride;
    ctx.dst_offset = 0;
    ctx.dst_stride = dst_stride;
    ctx.scatter = true;
    ctx.num_threads = target_threads;
    auto pool = get_cpu_primitive_thread_pool(max_threads);
    pool->run(target_threads, target_threads, &ctx,
             cpu_strided_indexed_copy_task);
    return 0;
  }
  for (std::size_t i = 0; i < n; ++i) {
    const auto index = static_cast<std::size_t>(indices_ptr[i]);
    if (index < dst_n) {
      std::memcpy(dst_ptr + index * dst_stride, src_ptr + i * src_stride,
                  item_bytes);
    }
  }
  return 0;
}

std::size_t Program::cpu_scatter_dense_field_packed(SNode *src,
                                                    Ndarray *indices,
                                                    SNode *dst,
                                                    int value_type,
                                                    std::size_t src_n,
                                                    std::size_t dst_n,
                                                    int lane_count) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native packed dense field scatter is only available on CPU "
              "backends.");
  TI_ERROR_IF(!indices || indices->shape.size() != 1 ||
                  indices->get_nelement() != src_n ||
                  indices->get_element_size() != sizeof(int32_t),
              "CPU native packed dense field scatter expects 1D i32 indices "
              "matching source size.");
  const std::size_t n = indices->get_nelement();
  if (n == 0) {
    return 0;
  }
  const std::size_t item_bytes =
      dense_field_packed_bytes(value_type, 1, lane_count,
                               "CPU packed dense field scatter");
  const auto *src_ptr = map_cpu_dense_field_packed(
      this, src, value_type, src_n, lane_count,
      "CPU packed dense field scatter");
  auto *dst_ptr = map_cpu_dense_field_packed(
      this, dst, value_type, dst_n, lane_count,
      "CPU packed dense field scatter");
  auto *indices_ptr =
      reinterpret_cast<const int32_t *>(get_ndarray_data_ptr_as_int(indices));
  TI_ERROR_IF(!src_ptr || !indices_ptr || !dst_ptr,
              "CPU native packed dense field scatter received a null data "
              "pointer.");
  validate_cpu_plain_scatter_indices(indices_ptr, n, dst_n);
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int chunk_items = 32768;
  const int target_threads = static_cast<int>(
      std::min<std::size_t>((n + chunk_items - 1) / chunk_items,
                            static_cast<std::size_t>(max_threads)));
  if (n >= 65536 && target_threads > 1) {
    CpuStridedIndexedCopyTaskContext ctx;
    ctx.src = src_ptr;
    ctx.indices = indices_ptr;
    ctx.dst = dst_ptr;
    ctx.n = n;
    ctx.index_bound = dst_n;
    ctx.item_bytes = item_bytes;
    ctx.src_offset = 0;
    ctx.src_stride = item_bytes;
    ctx.dst_offset = 0;
    ctx.dst_stride = item_bytes;
    ctx.scatter = true;
    ctx.num_threads = target_threads;
    auto pool = get_cpu_primitive_thread_pool(max_threads);
    pool->run(target_threads, target_threads, &ctx,
             cpu_strided_indexed_copy_task);
    return 0;
  }
  for (std::size_t i = 0; i < n; ++i) {
    const auto index = static_cast<std::size_t>(indices_ptr[i]);
    if (index < dst_n) {
      std::memcpy(dst_ptr + index * item_bytes, src_ptr + i * item_bytes,
                  item_bytes);
    }
  }
  return 0;
}

std::size_t Program::cpu_scatter_dense_field_packed_indices_field(
    SNode *src,
    SNode *indices,
    SNode *dst,
    int value_type,
    std::size_t src_n,
    std::size_t indices_n,
    std::size_t dst_n,
    int lane_count) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native packed dense field scatter is only available on CPU "
              "backends.");
  TI_ERROR_IF(src_n != indices_n,
              "CPU native packed dense field scatter expects field indices "
              "matching source size.");
  const std::size_t n = indices_n;
  if (n == 0) {
    return 0;
  }
  const std::size_t item_bytes =
      dense_field_packed_bytes(value_type, 1, lane_count,
                               "CPU packed dense field scatter");
  const auto *src_ptr = map_cpu_dense_field_packed(
      this, src, value_type, src_n, lane_count,
      "CPU packed dense field scatter");
  std::size_t indices_stride = 0;
  const auto *indices_ptr_bytes = map_cpu_dense_field(
      this, indices, 0, indices_n, "CPU packed dense field scatter",
      &indices_stride);
  auto *dst_ptr = map_cpu_dense_field_packed(
      this, dst, value_type, dst_n, lane_count,
      "CPU packed dense field scatter");
  TI_ERROR_IF(indices_stride != sizeof(int32_t),
              "CPU packed dense field scatter requires contiguous i32 field "
              "indices.");
  const auto *indices_ptr =
      reinterpret_cast<const int32_t *>(indices_ptr_bytes);
  TI_ERROR_IF(!src_ptr || !indices_ptr || !dst_ptr,
              "CPU native packed dense field scatter received a null data "
              "pointer.");
  validate_cpu_plain_scatter_indices(indices_ptr, n, dst_n);
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int chunk_items = 32768;
  const int target_threads = static_cast<int>(
      std::min<std::size_t>((n + chunk_items - 1) / chunk_items,
                            static_cast<std::size_t>(max_threads)));
  if (n >= 65536 && target_threads > 1) {
    CpuStridedIndexedCopyTaskContext ctx;
    ctx.src = src_ptr;
    ctx.indices = indices_ptr;
    ctx.dst = dst_ptr;
    ctx.n = n;
    ctx.index_bound = dst_n;
    ctx.item_bytes = item_bytes;
    ctx.src_offset = 0;
    ctx.src_stride = item_bytes;
    ctx.dst_offset = 0;
    ctx.dst_stride = item_bytes;
    ctx.scatter = true;
    ctx.num_threads = target_threads;
    auto pool = get_cpu_primitive_thread_pool(max_threads);
    pool->run(target_threads, target_threads, &ctx,
             cpu_strided_indexed_copy_task);
    return 0;
  }
  for (std::size_t i = 0; i < n; ++i) {
    const auto index = static_cast<std::size_t>(indices_ptr[i]);
    if (index < dst_n) {
      std::memcpy(dst_ptr + index * item_bytes, src_ptr + i * item_bytes,
                  item_bytes);
    }
  }
  return 0;
}

std::size_t Program::cpu_scatter_dense_field_indices_field(
    SNode *src,
    SNode *indices,
    SNode *dst,
    int value_type,
    std::size_t src_n,
    std::size_t indices_n,
    std::size_t dst_n) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native dense field scatter is only available on CPU "
              "backends.");
  check_indexed_copy_dense_field_indices_field_request(
      this, "CPU native", src, indices, dst, value_type, src_n, indices_n,
      dst_n, true);
  const std::size_t n = indices_n;
  if (n == 0) {
    return 0;
  }
  const std::size_t item_bytes = primitive_value_type_size(value_type);
  std::size_t src_stride = 0;
  std::size_t indices_stride = 0;
  std::size_t dst_stride = 0;
  const auto *src_ptr = map_cpu_dense_field(
      this, src, value_type, src_n, "CPU native dense field scatter",
      &src_stride);
  const auto *indices_ptr_bytes = map_cpu_dense_field(
      this, indices, 0, indices_n, "CPU native dense field scatter",
      &indices_stride);
  auto *dst_ptr = map_cpu_dense_field(
      this, dst, value_type, dst_n, "CPU native dense field scatter",
      &dst_stride);
  TI_ERROR_IF(indices_stride != sizeof(int32_t),
              "CPU native dense field scatter requires contiguous i32 field "
              "indices.");
  const auto *indices_ptr =
      reinterpret_cast<const int32_t *>(indices_ptr_bytes);
  TI_ERROR_IF(!src_ptr || !indices_ptr || !dst_ptr,
              "CPU native dense field scatter received a null data pointer.");
  validate_cpu_plain_scatter_indices(indices_ptr, n, dst_n);
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int chunk_items = 32768;
  const int target_threads = static_cast<int>(
      std::min<std::size_t>((n + chunk_items - 1) / chunk_items,
                            static_cast<std::size_t>(max_threads)));
  if (n >= 65536 && target_threads > 1) {
    CpuStridedIndexedCopyTaskContext ctx;
    ctx.src = src_ptr;
    ctx.indices = indices_ptr;
    ctx.dst = dst_ptr;
    ctx.n = n;
    ctx.index_bound = dst_n;
    ctx.item_bytes = item_bytes;
    ctx.src_offset = 0;
    ctx.src_stride = src_stride;
    ctx.dst_offset = 0;
    ctx.dst_stride = dst_stride;
    ctx.scatter = true;
    ctx.num_threads = target_threads;
    auto pool = get_cpu_primitive_thread_pool(max_threads);
    pool->run(target_threads, target_threads, &ctx,
             cpu_strided_indexed_copy_task);
    return 0;
  }
  for (std::size_t i = 0; i < n; ++i) {
    const auto index = static_cast<std::size_t>(indices_ptr[i]);
    if (index < dst_n) {
      std::memcpy(dst_ptr + index * dst_stride, src_ptr + i * src_stride,
                  item_bytes);
    }
  }
  return 0;
}

std::size_t Program::cpu_indexed_copy_workspace_bytes() const {
  return 0;
}

}  // namespace taichi::lang
