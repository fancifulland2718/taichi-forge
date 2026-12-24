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
struct CpuStridedScatterAddTaskContext {
  const uint8_t *src{nullptr};
  const int32_t *indices{nullptr};
  T *partial{nullptr};
  T *dst{nullptr};
  std::size_t n{0};
  std::size_t dst_items{0};
  std::size_t offset{0};
  std::size_t stride{0};
  int num_threads{1};
};

template <typename T>
struct CpuStridedScatterAddIoTaskContext {
  const uint8_t *src{nullptr};
  const int32_t *indices{nullptr};
  T *partial{nullptr};
  uint8_t *dst{nullptr};
  std::size_t n{0};
  std::size_t dst_items{0};
  std::size_t src_offset{0};
  std::size_t src_stride{0};
  std::size_t dst_offset{0};
  std::size_t dst_stride{0};
  int num_threads{1};
};

template <typename T>
struct CpuStridedGroupedReduceTaskContext {
  const int32_t *keys{nullptr};
  const uint8_t *values{nullptr};
  T *partial{nullptr};
  T *output{nullptr};
  std::size_t n{0};
  std::size_t num_groups{0};
  std::size_t offset{0};
  std::size_t stride{0};
  int num_threads{1};
};

template <typename T>
struct CpuStridedGroupedReduceIoTaskContext {
  const uint8_t *keys{nullptr};
  const uint8_t *values{nullptr};
  T *partial{nullptr};
  uint8_t *output{nullptr};
  std::size_t n{0};
  std::size_t num_groups{0};
  std::size_t keys_offset{0};
  std::size_t keys_stride{sizeof(int32_t)};
  std::size_t values_offset{0};
  std::size_t values_stride{0};
  std::size_t output_offset{0};
  std::size_t output_stride{0};
  int num_threads{1};
};

template <typename T>
void cpu_strided_scatter_add_count_task(void *raw_ctx,
                                        int /*thread_id*/,
                                        int task_id) {
  auto *ctx = static_cast<CpuStridedScatterAddTaskContext<T> *>(raw_ctx);
  const int tid = task_id;
  T *local = ctx->partial + ctx->dst_items * static_cast<std::size_t>(tid);
  const std::size_t begin =
      ctx->n * static_cast<std::size_t>(tid) /
      static_cast<std::size_t>(ctx->num_threads);
  const std::size_t end =
      ctx->n * static_cast<std::size_t>(tid + 1) /
      static_cast<std::size_t>(ctx->num_threads);
  for (std::size_t i = begin; i < end; ++i) {
    const auto index = static_cast<std::size_t>(ctx->indices[i]);
    if (index < ctx->dst_items) {
      const auto *value =
          reinterpret_cast<const T *>(ctx->src + ctx->offset + i * ctx->stride);
      local[index] = cpu_reduce_combine(local[index], *value, 0);
    }
  }
}

template <typename T>
void cpu_strided_scatter_add_merge_task(void *raw_ctx,
                                        int /*thread_id*/,
                                        int task_id) {
  auto *ctx = static_cast<CpuStridedScatterAddTaskContext<T> *>(raw_ctx);
  const int tid = task_id;
  const std::size_t begin =
      ctx->dst_items * static_cast<std::size_t>(tid) /
      static_cast<std::size_t>(ctx->num_threads);
  const std::size_t end =
      ctx->dst_items * static_cast<std::size_t>(tid + 1) /
      static_cast<std::size_t>(ctx->num_threads);
  for (std::size_t i = begin; i < end; ++i) {
    T value{};
    for (int t = 0; t < ctx->num_threads; ++t) {
      value = cpu_reduce_combine(
          value,
          ctx->partial[ctx->dst_items * static_cast<std::size_t>(t) + i], 0);
    }
    ctx->dst[i] = cpu_reduce_combine(ctx->dst[i], value, 0);
  }
}

template <typename T>
void cpu_strided_scatter_add_io_count_task(void *raw_ctx,
                                           int /*thread_id*/,
                                           int task_id) {
  auto *ctx = static_cast<CpuStridedScatterAddIoTaskContext<T> *>(raw_ctx);
  const int tid = task_id;
  T *local = ctx->partial + ctx->dst_items * static_cast<std::size_t>(tid);
  const std::size_t begin =
      ctx->n * static_cast<std::size_t>(tid) /
      static_cast<std::size_t>(ctx->num_threads);
  const std::size_t end =
      ctx->n * static_cast<std::size_t>(tid + 1) /
      static_cast<std::size_t>(ctx->num_threads);
  for (std::size_t i = begin; i < end; ++i) {
    const auto index = static_cast<std::size_t>(ctx->indices[i]);
    if (index < ctx->dst_items) {
      const auto *value = reinterpret_cast<const T *>(
          ctx->src + ctx->src_offset + i * ctx->src_stride);
      local[index] = cpu_reduce_combine(local[index], *value, 0);
    }
  }
}

template <typename T>
void cpu_strided_scatter_add_io_merge_task(void *raw_ctx,
                                           int /*thread_id*/,
                                           int task_id) {
  auto *ctx = static_cast<CpuStridedScatterAddIoTaskContext<T> *>(raw_ctx);
  const int tid = task_id;
  const std::size_t begin =
      ctx->dst_items * static_cast<std::size_t>(tid) /
      static_cast<std::size_t>(ctx->num_threads);
  const std::size_t end =
      ctx->dst_items * static_cast<std::size_t>(tid + 1) /
      static_cast<std::size_t>(ctx->num_threads);
  for (std::size_t i = begin; i < end; ++i) {
    T value{};
    for (int t = 0; t < ctx->num_threads; ++t) {
      value = cpu_reduce_combine(
          value,
          ctx->partial[ctx->dst_items * static_cast<std::size_t>(t) + i], 0);
    }
    auto *dst_value =
        reinterpret_cast<T *>(ctx->dst + ctx->dst_offset + i * ctx->dst_stride);
    *dst_value = cpu_reduce_combine(*dst_value, value, 0);
  }
}

template <typename T>
std::size_t cpu_scatter_add_typed(const T *src_ptr,
                                  const int32_t *indices_ptr,
                                  T *dst_ptr,
                                  std::size_t n,
                                  std::size_t dst_items,
                                  int max_threads,
                                  int target_threads) {
  target_threads =
      cpu::scatter_add_workspace_partitions<T>(dst_items, target_threads);
  const auto workspace_bytes =
      cpu::scatter_add_workspace_bytes<T>(dst_items, target_threads);
  if (target_threads > 1 &&
      workspace_bytes <= kCpuPrimitiveMaxLocalWorkspaceBytes) {
    CpuPrimitiveScratchBuffer<T> partial(PrimitiveWorkspaceFamily::scatter_add,
                                         workspace_bytes / sizeof(T));
    auto pool = get_cpu_primitive_thread_pool(max_threads);
    cpu::scatter_add(src_ptr, indices_ptr, dst_ptr, n, dst_items,
                     target_threads, partial.data(), pool);
    return workspace_bytes;
  }
  cpu::scatter_add(src_ptr, indices_ptr, dst_ptr, n, dst_items, 1,
                   static_cast<T *>(nullptr), nullptr);
  return 0;
}

template <typename T>
std::size_t cpu_scatter_add_strided_typed(const uint8_t *src_ptr,
                                          std::size_t offset,
                                          std::size_t stride,
                                          const int32_t *indices_ptr,
                                          T *dst_ptr,
                                          std::size_t n,
                                          std::size_t dst_items,
                                          int max_threads,
                                          int target_threads) {
  TI_ERROR_IF(!src_ptr || !dst_ptr,
              "CPU native strided scatter-add received a null data pointer.");
  const std::size_t workspace_bytes =
      static_cast<std::size_t>(target_threads) * dst_items * sizeof(T);
  if (target_threads > 1 &&
      workspace_bytes <= kCpuPrimitiveMaxLocalWorkspaceBytes) {
    CpuPrimitiveScratchBuffer<T> partial(
        PrimitiveWorkspaceFamily::scatter_add,
        static_cast<std::size_t>(target_threads) * dst_items);
    CpuStridedScatterAddTaskContext<T> ctx;
    ctx.src = src_ptr;
    ctx.indices = indices_ptr;
    ctx.partial = partial.data();
    ctx.dst = dst_ptr;
    ctx.n = n;
    ctx.dst_items = dst_items;
    ctx.offset = offset;
    ctx.stride = stride;
    ctx.num_threads = target_threads;
    auto pool = get_cpu_primitive_thread_pool(max_threads);
    pool->run(target_threads, target_threads, &ctx,
             cpu_strided_scatter_add_count_task<T>);
    pool->run(target_threads, target_threads, &ctx,
             cpu_strided_scatter_add_merge_task<T>);
    return workspace_bytes;
  }
  for (std::size_t i = 0; i < n; ++i) {
    const auto index = static_cast<std::size_t>(indices_ptr[i]);
    if (index < dst_items) {
      const auto *value =
          reinterpret_cast<const T *>(src_ptr + offset + i * stride);
      dst_ptr[index] = cpu_reduce_combine(dst_ptr[index], *value, 0);
    }
  }
  return 0;
}

template <typename T>
std::size_t cpu_scatter_add_strided_io_typed(const uint8_t *src_ptr,
                                             std::size_t src_offset,
                                             std::size_t src_stride,
                                             const int32_t *indices_ptr,
                                             uint8_t *dst_ptr,
                                             std::size_t dst_offset,
                                             std::size_t dst_stride,
                                             std::size_t n,
                                             std::size_t dst_items,
                                             int max_threads,
                                             int target_threads) {
  TI_ERROR_IF(!src_ptr || !dst_ptr,
              "CPU native strided scatter-add received a null data pointer.");
  const std::size_t workspace_bytes =
      static_cast<std::size_t>(target_threads) * dst_items * sizeof(T);
  if (target_threads > 1 &&
      workspace_bytes <= kCpuPrimitiveMaxLocalWorkspaceBytes) {
    CpuPrimitiveScratchBuffer<T> partial(
        PrimitiveWorkspaceFamily::scatter_add,
        static_cast<std::size_t>(target_threads) * dst_items);
    CpuStridedScatterAddIoTaskContext<T> ctx;
    ctx.src = src_ptr;
    ctx.indices = indices_ptr;
    ctx.partial = partial.data();
    ctx.dst = dst_ptr;
    ctx.n = n;
    ctx.dst_items = dst_items;
    ctx.src_offset = src_offset;
    ctx.src_stride = src_stride;
    ctx.dst_offset = dst_offset;
    ctx.dst_stride = dst_stride;
    ctx.num_threads = target_threads;
    auto pool = get_cpu_primitive_thread_pool(max_threads);
    pool->run(target_threads, target_threads, &ctx,
             cpu_strided_scatter_add_io_count_task<T>);
    pool->run(target_threads, target_threads, &ctx,
             cpu_strided_scatter_add_io_merge_task<T>);
    return workspace_bytes;
  }
  for (std::size_t i = 0; i < n; ++i) {
    const auto index = static_cast<std::size_t>(indices_ptr[i]);
    if (index < dst_items) {
      const auto *value =
          reinterpret_cast<const T *>(src_ptr + src_offset + i * src_stride);
      auto *dst_value = reinterpret_cast<T *>(dst_ptr + dst_offset +
                                              index * dst_stride);
      *dst_value = cpu_reduce_combine(*dst_value, *value, 0);
    }
  }
  return 0;
}

template <typename T>
std::size_t cpu_scatter_add_packed_strided_io_typed(
    const uint8_t *src_ptr,
    std::size_t src_offset,
    std::size_t src_stride,
    const int32_t *indices_ptr,
    uint8_t *dst_ptr,
    std::size_t dst_offset,
    std::size_t dst_stride,
    std::size_t n,
    std::size_t dst_items,
    int lane_count,
    int max_threads,
    int target_threads) {
  TI_ERROR_IF(lane_count <= 0,
              "CPU native packed scatter-add received an invalid lane count.");
  const auto lanes = static_cast<std::size_t>(lane_count);
  const auto scalars = cpu::packed_scatter_add_scalars(dst_items, lanes);
  const auto partitions =
      cpu::scatter_add_workspace_partitions<T>(scalars, target_threads);
  const auto bytes = cpu::scatter_add_workspace_bytes<T>(scalars, partitions);
  if (partitions == 1) {
    cpu::packed_scatter_add(
        src_ptr, src_offset, src_stride, indices_ptr, dst_ptr, dst_offset,
        dst_stride, n, dst_items, lanes, 1, static_cast<T *>(nullptr), nullptr);
    return 0;
  }
  CpuPrimitiveScratchBuffer<T> partial(PrimitiveWorkspaceFamily::scatter_add,
                                       bytes / sizeof(T));
  cpu::packed_scatter_add(
      src_ptr, src_offset, src_stride, indices_ptr, dst_ptr, dst_offset,
      dst_stride, n, dst_items, lanes, partitions, partial.data(),
      get_cpu_primitive_thread_pool(max_threads));
  return bytes;
}

template <typename Invoke>
std::size_t cpu_bucket_builder_with_scratch(std::size_t n,
                                           std::size_t num_bins,
                                           int max_threads,
                                           std::size_t chunk_items,
                                           Invoke invoke) {
  if (!n) {
    invoke(1, nullptr, nullptr);
    return 0;
  }
  const int partitions = cpu::bucket_builder_partitions(
      n, num_bins, max_threads, chunk_items);
  const auto bytes = cpu::bucket_builder_workspace_bytes(num_bins, partitions);
  CpuPrimitiveScratchBuffer<int32_t> scratch(PrimitiveWorkspaceFamily::bucket,
                                            bytes / sizeof(int32_t));
  invoke(partitions, scratch.data(),
         partitions > 1 ? get_cpu_primitive_thread_pool(max_threads) : nullptr);
  return bytes;
}

template <typename T>
std::size_t cpu_bucket_builder_typed(const int32_t *keys_ptr,
                                     const T *values_ptr,
                                     int32_t *offsets_ptr,
                                     T *output_ptr,
                                     std::size_t n,
                                     std::size_t num_bins,
                                     int max_threads) {
  TI_ERROR_IF(!keys_ptr || !values_ptr || !offsets_ptr || !output_ptr,
              "CPU native bucket builder received a null data pointer.");
  return cpu_bucket_builder_with_scratch(
      n, num_bins, max_threads, 32768,
      [&](int partitions, int32_t *scratch, ThreadPool *pool) {
        cpu::bucket_builder(keys_ptr, values_ptr, offsets_ptr, output_ptr, n,
                            num_bins, partitions, scratch, pool);
      });
}

std::size_t cpu_bucket_builder_raw(const int32_t *keys_ptr,
                                   const uint8_t *values_ptr,
                                   int32_t *offsets_ptr,
                                   uint8_t *output_ptr,
                                   std::size_t n,
                                   std::size_t num_bins,
                                   std::size_t item_bytes,
                                   int max_threads) {
  TI_ERROR_IF(!keys_ptr || !values_ptr || !offsets_ptr || !output_ptr,
              "CPU native bucket builder received a null data pointer.");
  TI_ERROR_IF(item_bytes == 0,
              "CPU native bucket builder received empty payload items.");
  return cpu_bucket_builder_with_scratch(
      n, num_bins, max_threads, 65536,
      [&](int partitions, int32_t *scratch, ThreadPool *pool) {
        cpu::bucket_builder_bytes(keys_ptr, values_ptr, offsets_ptr, output_ptr,
                                  n, num_bins, item_bytes, partitions, scratch,
                                  pool);
      });
}

template <typename T>
void cpu_strided_grouped_reduce_count_task(void *raw_ctx,
                                           int /*thread_id*/,
                                           int task_id) {
  auto *ctx = static_cast<CpuStridedGroupedReduceTaskContext<T> *>(raw_ctx);
  const int tid = task_id;
  T *local =
      ctx->partial + ctx->num_groups * static_cast<std::size_t>(tid);
  const std::size_t begin =
      ctx->n * static_cast<std::size_t>(tid) /
      static_cast<std::size_t>(ctx->num_threads);
  const std::size_t end =
      ctx->n * static_cast<std::size_t>(tid + 1) /
      static_cast<std::size_t>(ctx->num_threads);
  for (std::size_t i = begin; i < end; ++i) {
    int32_t key = ctx->keys[i];
    if (key >= 0 && static_cast<std::size_t>(key) < ctx->num_groups) {
      const auto *value =
          reinterpret_cast<const T *>(ctx->values + ctx->offset +
                                      i * ctx->stride);
      local[key] = cpu_reduce_combine(local[key], *value, 0);
    }
  }
}

template <typename T>
void cpu_strided_grouped_reduce_merge_task(void *raw_ctx,
                                           int /*thread_id*/,
                                           int task_id) {
  auto *ctx = static_cast<CpuStridedGroupedReduceTaskContext<T> *>(raw_ctx);
  const int tid = task_id;
  const std::size_t begin =
      ctx->num_groups * static_cast<std::size_t>(tid) /
      static_cast<std::size_t>(ctx->num_threads);
  const std::size_t end =
      ctx->num_groups * static_cast<std::size_t>(tid + 1) /
      static_cast<std::size_t>(ctx->num_threads);
  for (std::size_t group = begin; group < end; ++group) {
    T value{};
    for (int t = 0; t < ctx->num_threads; ++t) {
      value = cpu_reduce_combine(
          value,
          ctx->partial[ctx->num_groups * static_cast<std::size_t>(t) + group],
          0);
    }
    ctx->output[group] = value;
  }
}

template <typename T>
void cpu_strided_grouped_reduce_io_count_task(void *raw_ctx,
                                              int /*thread_id*/,
                                              int task_id) {
  auto *ctx = static_cast<CpuStridedGroupedReduceIoTaskContext<T> *>(raw_ctx);
  const int tid = task_id;
  T *local =
      ctx->partial + ctx->num_groups * static_cast<std::size_t>(tid);
  const std::size_t begin =
      ctx->n * static_cast<std::size_t>(tid) /
      static_cast<std::size_t>(ctx->num_threads);
  const std::size_t end =
      ctx->n * static_cast<std::size_t>(tid + 1) /
      static_cast<std::size_t>(ctx->num_threads);
  for (std::size_t i = begin; i < end; ++i) {
    const int32_t key = *reinterpret_cast<const int32_t *>(
        ctx->keys + ctx->keys_offset + i * ctx->keys_stride);
    if (key >= 0 && static_cast<std::size_t>(key) < ctx->num_groups) {
      const auto *value = reinterpret_cast<const T *>(
          ctx->values + ctx->values_offset + i * ctx->values_stride);
      local[key] = cpu_reduce_combine(local[key], *value, 0);
    }
  }
}

template <typename T>
void cpu_strided_grouped_reduce_io_merge_task(void *raw_ctx,
                                              int /*thread_id*/,
                                              int task_id) {
  auto *ctx = static_cast<CpuStridedGroupedReduceIoTaskContext<T> *>(raw_ctx);
  const int tid = task_id;
  const std::size_t begin =
      ctx->num_groups * static_cast<std::size_t>(tid) /
      static_cast<std::size_t>(ctx->num_threads);
  const std::size_t end =
      ctx->num_groups * static_cast<std::size_t>(tid + 1) /
      static_cast<std::size_t>(ctx->num_threads);
  for (std::size_t group = begin; group < end; ++group) {
    T value{};
    for (int t = 0; t < ctx->num_threads; ++t) {
      value = cpu_reduce_combine(
          value,
          ctx->partial[ctx->num_groups * static_cast<std::size_t>(t) + group],
          0);
    }
    auto *out_value = reinterpret_cast<T *>(
        ctx->output + ctx->output_offset + group * ctx->output_stride);
    *out_value = value;
  }
}

template <typename T>
std::size_t cpu_grouped_reduce_typed(const int32_t *keys_ptr,
                                     const T *values_ptr,
                                     T *output_ptr,
                                     std::size_t n,
                                     std::size_t num_groups,
                                     int max_threads,
                                     int target_threads) {
  TI_ERROR_IF(!keys_ptr || !values_ptr || !output_ptr,
              "CPU native grouped reduce received a null data pointer.");
  const int partitions =
      cpu::scatter_add_workspace_partitions<T>(num_groups, target_threads);
  const std::size_t workspace_bytes =
      cpu::aggregation_workspace_bytes<T>(num_groups, partitions);
  if (n && partitions > 1) {
    CpuPrimitiveScratchBuffer<T> partial(
        PrimitiveWorkspaceFamily::grouped, workspace_bytes / sizeof(T));
    cpu::grouped_reduce(keys_ptr, values_ptr, output_ptr, n, num_groups,
                        partitions, partial.data(),
                        get_cpu_primitive_thread_pool(max_threads));
    return workspace_bytes;
  }
  cpu::grouped_reduce(keys_ptr, values_ptr, output_ptr, n, num_groups, 1,
                      static_cast<T *>(nullptr), nullptr);
  return 0;
}

template <typename T>
std::size_t cpu_grouped_reduce_strided_typed(const int32_t *keys_ptr,
                                             const uint8_t *values_ptr,
                                             std::size_t offset,
                                             std::size_t stride,
                                             T *output_ptr,
                                             std::size_t n,
                                             std::size_t num_groups,
                                             int max_threads,
                                             int target_threads) {
  TI_ERROR_IF(!keys_ptr || !values_ptr || !output_ptr,
              "CPU native strided grouped reduce received a null data pointer.");
  std::fill(output_ptr, output_ptr + num_groups, T{});
  if (n == 0) {
    return 0;
  }
  const std::size_t workspace_bytes =
      static_cast<std::size_t>(target_threads) * num_groups * sizeof(T);
  if (target_threads > 1 &&
      workspace_bytes <= kCpuPrimitiveMaxLocalWorkspaceBytes) {
    CpuPrimitiveScratchBuffer<T> partial(
        PrimitiveWorkspaceFamily::grouped,
        static_cast<std::size_t>(target_threads) * num_groups);
    CpuStridedGroupedReduceTaskContext<T> ctx;
    ctx.keys = keys_ptr;
    ctx.values = values_ptr;
    ctx.partial = partial.data();
    ctx.output = output_ptr;
    ctx.n = n;
    ctx.num_groups = num_groups;
    ctx.offset = offset;
    ctx.stride = stride;
    ctx.num_threads = target_threads;
    auto pool = get_cpu_primitive_thread_pool(max_threads);
    pool->run(target_threads, target_threads, &ctx,
             cpu_strided_grouped_reduce_count_task<T>);
    pool->run(target_threads, target_threads, &ctx,
             cpu_strided_grouped_reduce_merge_task<T>);
    return workspace_bytes;
  }

  for (std::size_t i = 0; i < n; ++i) {
    int32_t key = keys_ptr[i];
    if (key >= 0 && static_cast<std::size_t>(key) < num_groups) {
      const auto *value =
          reinterpret_cast<const T *>(values_ptr + offset + i * stride);
      output_ptr[key] = cpu_reduce_combine(output_ptr[key], *value, 0);
    }
  }
  return 0;
}

template <typename T>
std::size_t cpu_grouped_reduce_strided_io_typed(const uint8_t *keys_ptr,
                                                std::size_t keys_offset,
                                                std::size_t keys_stride,
                                                const uint8_t *values_ptr,
                                                std::size_t values_offset,
                                                std::size_t values_stride,
                                                uint8_t *output_ptr,
                                                std::size_t output_offset,
                                                std::size_t output_stride,
                                                std::size_t n,
                                                std::size_t num_groups,
                                                int max_threads,
                                                int target_threads) {
  TI_ERROR_IF(!keys_ptr || !values_ptr || !output_ptr,
              "CPU native strided grouped reduce received a null data pointer.");
  for (std::size_t group = 0; group < num_groups; ++group) {
    auto *out_value = reinterpret_cast<T *>(
        output_ptr + output_offset + group * output_stride);
    *out_value = T{};
  }
  if (n == 0) {
    return 0;
  }
  const std::size_t workspace_bytes =
      static_cast<std::size_t>(target_threads) * num_groups * sizeof(T);
  if (target_threads > 1 &&
      workspace_bytes <= kCpuPrimitiveMaxLocalWorkspaceBytes) {
    CpuPrimitiveScratchBuffer<T> partial(
        PrimitiveWorkspaceFamily::grouped,
        static_cast<std::size_t>(target_threads) * num_groups);
    CpuStridedGroupedReduceIoTaskContext<T> ctx;
    ctx.keys = keys_ptr;
    ctx.values = values_ptr;
    ctx.partial = partial.data();
    ctx.output = output_ptr;
    ctx.n = n;
    ctx.num_groups = num_groups;
    ctx.keys_offset = keys_offset;
    ctx.keys_stride = keys_stride;
    ctx.values_offset = values_offset;
    ctx.values_stride = values_stride;
    ctx.output_offset = output_offset;
    ctx.output_stride = output_stride;
    ctx.num_threads = target_threads;
    auto pool = get_cpu_primitive_thread_pool(max_threads);
    pool->run(target_threads, target_threads, &ctx,
             cpu_strided_grouped_reduce_io_count_task<T>);
    pool->run(target_threads, target_threads, &ctx,
             cpu_strided_grouped_reduce_io_merge_task<T>);
    return workspace_bytes;
  }

  for (std::size_t i = 0; i < n; ++i) {
    const int32_t key = *reinterpret_cast<const int32_t *>(
        keys_ptr + keys_offset + i * keys_stride);
    if (key >= 0 && static_cast<std::size_t>(key) < num_groups) {
      const auto *value = reinterpret_cast<const T *>(
          values_ptr + values_offset + i * values_stride);
      auto *out_value = reinterpret_cast<T *>(
          output_ptr + output_offset + static_cast<std::size_t>(key) *
                                         output_stride);
      *out_value = cpu_reduce_combine(*out_value, *value, 0);
    }
  }
  return 0;
}
}  // namespace

std::size_t Program::scatter_add_dense_field_packed(SNode *src,
                                                    Ndarray *indices,
                                                    SNode *dst,
                                                    int value_type,
                                                    std::size_t src_n,
                                                    std::size_t dst_n,
                                                    int lane_count) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  const Arch arch = compile_config().arch;
  TI_ERROR_IF(!native_dense_field_bulk_arch(arch),
              "Native packed dense field scatter-add is only available on "
              "CPU, CUDA, and Vulkan backends.");
  TI_ERROR_IF(!src || !indices || !dst,
              "Native packed dense field scatter-add received a null "
              "argument.");
  TI_ERROR_IF(!indices || indices->shape.size() != 1 ||
                  indices->get_nelement() != src_n ||
                  indices->get_element_size() != sizeof(int32_t),
              "Native packed dense field scatter-add expects 1D i32 indices "
              "matching source size.");
  const std::size_t n = indices->get_nelement();
  if (n == 0 || dst_n == 0) {
    return 0;
  }
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "Native packed dense field scatter-add received an unsupported "
              "value type.");
  const std::size_t item_bytes = dense_field_packed_bytes(
      value_type, 1, lane_count, "Native packed dense field scatter-add");
  check_dense_field_packed_stride(this, src, value_type, lane_count,
                                  "Native packed dense field scatter-add");
  check_dense_field_packed_stride(this, dst, value_type, lane_count,
                                  "Native packed dense field scatter-add");

  if (arch == Arch::vulkan) {
    return vulkan_scatter_add_dense_field_packed(src, indices, dst, value_type,
                                                 src_n, dst_n, lane_count);
  }

  if (arch == Arch::cuda) {
#ifdef TI_WITH_CUDA
    TI_ERROR_IF(
        n > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
            dst_n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
        "CUDA packed dense field scatter-add currently supports up "
        "to INT_MAX items.");
    TI_ERROR_IF(static_cast<std::size_t>(lane_count) >
                    static_cast<std::size_t>(std::numeric_limits<int>::max()),
                "CUDA packed dense field scatter-add received an invalid "
                "lane count.");
    auto raw_ptr = [this](DevicePtr ptr, const char *op_name) {
      TI_ERROR_IF(!ptr.device, "{} received a null dense field device.",
                  op_name);
      DeviceAllocation alloc{ptr.device, ptr.alloc_id};
      auto *base = program_impl_->get_device_alloc_info_ptr(alloc);
      TI_ERROR_IF(!base, "{} received a null dense field data pointer.",
                  op_name);
      return static_cast<void *>(reinterpret_cast<uint8_t *>(base) +
                                 ptr.offset);
    };
    void *src_raw = raw_ptr(get_dense_field_device_ptr(src),
                            "CUDA packed dense field scatter-add");
    auto *indices_ptr =
        reinterpret_cast<void *>(get_ndarray_data_ptr_as_int(indices));
    void *dst_raw = raw_ptr(get_dense_field_device_ptr(dst),
                            "CUDA packed dense field scatter-add");
    void *stream = nullptr;
    for (int lane = 0; lane < lane_count; ++lane) {
      const std::size_t lane_offset =
          static_cast<std::size_t>(lane) * value_size;
      cuda::driver_scatter_add_strided(
          src_raw, indices_ptr, dst_raw, static_cast<int>(n),
          static_cast<int>(dst_n),
          static_cast<cuda::CudaTransformValueType>(value_type), lane_offset,
          item_bytes, 0, sizeof(std::int32_t), lane_offset, item_bytes, stream);
    }
    return 0;
#else
    TI_ERROR("CUDA packed dense field scatter-add requires TI_WITH_CUDA=ON.");
#endif
  }

  const auto *src_ptr =
      map_cpu_dense_field_packed(this, src, value_type, src_n, lane_count,
                                 "CPU native packed dense field scatter-add");
  auto *dst_ptr =
      map_cpu_dense_field_packed(this, dst, value_type, dst_n, lane_count,
                                 "CPU native packed dense field scatter-add");
  auto *indices_ptr =
      reinterpret_cast<const int32_t *>(get_ndarray_data_ptr_as_int(indices));
  const int max_threads = std::max(1, compile_config().cpu_max_num_threads);
  const int target_threads =
      cpu_aggregation_target_threads(n, dst_n, max_threads);
  switch (value_type) {
    case 0:
      return cpu_scatter_add_packed_strided_io_typed<int32_t>(
          src_ptr, 0, item_bytes, indices_ptr, dst_ptr, 0, item_bytes, n, dst_n,
          lane_count, max_threads, target_threads);
    case 1:
      return cpu_scatter_add_packed_strided_io_typed<float>(
          src_ptr, 0, item_bytes, indices_ptr, dst_ptr, 0, item_bytes, n, dst_n,
          lane_count, max_threads, target_threads);
    case 2:
      return cpu_scatter_add_packed_strided_io_typed<uint32_t>(
          src_ptr, 0, item_bytes, indices_ptr, dst_ptr, 0, item_bytes, n, dst_n,
          lane_count, max_threads, target_threads);
    case 3:
      return cpu_scatter_add_packed_strided_io_typed<uint64_t>(
          src_ptr, 0, item_bytes, indices_ptr, dst_ptr, 0, item_bytes, n, dst_n,
          lane_count, max_threads, target_threads);
    case 4:
      return cpu_scatter_add_packed_strided_io_typed<int64_t>(
          src_ptr, 0, item_bytes, indices_ptr, dst_ptr, 0, item_bytes, n, dst_n,
          lane_count, max_threads, target_threads);
    case 5:
      return cpu_scatter_add_packed_strided_io_typed<double>(
          src_ptr, 0, item_bytes, indices_ptr, dst_ptr, 0, item_bytes, n, dst_n,
          lane_count, max_threads, target_threads);
    default:
      TI_ERROR(
          "Native packed dense field scatter-add received an unsupported "
          "value type.");
  }
  return 0;
}

std::size_t Program::scatter_add_dense_field_packed_indices_field(
    SNode *src,
    SNode *indices,
    SNode *dst,
    int value_type,
    std::size_t src_n,
    std::size_t indices_n,
    std::size_t dst_n,
    int lane_count) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  const Arch arch = compile_config().arch;
  TI_ERROR_IF(!native_dense_field_bulk_arch(arch),
              "Native packed dense field scatter-add is only available on "
              "CPU, CUDA, and Vulkan backends.");
  TI_ERROR_IF(!src || !indices || !dst,
              "Native packed dense field scatter-add received a null "
              "argument.");
  TI_ERROR_IF(src_n != indices_n,
              "Native packed dense field scatter-add expects source and "
              "field-index sizes to match.");
  const std::size_t n = indices_n;
  if (n == 0 || dst_n == 0) {
    return 0;
  }
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "Native packed dense field scatter-add received an unsupported "
              "value type.");
  const std::size_t item_bytes = dense_field_packed_bytes(
      value_type, 1, lane_count, "Native packed dense field scatter-add");
  check_dense_field_packed_stride(this, src, value_type, lane_count,
                                  "Native packed dense field scatter-add");
  check_dense_field_packed_stride(this, dst, value_type, lane_count,
                                  "Native packed dense field scatter-add");
  TI_ERROR_IF(
      get_dense_field_stride(indices, sizeof(int32_t)) != sizeof(int32_t),
      "Native packed dense field scatter-add requires contiguous i32 "
      "field indices.");

  if (arch == Arch::vulkan) {
    return vulkan_scatter_add_dense_field_packed_indices_field(
        src, indices, dst, value_type, src_n, indices_n, dst_n, lane_count);
  }

  if (arch == Arch::cuda) {
#ifdef TI_WITH_CUDA
    TI_ERROR_IF(
        n > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
            dst_n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
        "CUDA packed dense field scatter-add currently supports up "
        "to INT_MAX items.");
    TI_ERROR_IF(static_cast<std::size_t>(lane_count) >
                    static_cast<std::size_t>(std::numeric_limits<int>::max()),
                "CUDA packed dense field scatter-add received an invalid "
                "lane count.");
    auto raw_ptr = [this](DevicePtr ptr, const char *op_name) {
      TI_ERROR_IF(!ptr.device, "{} received a null dense field device.",
                  op_name);
      DeviceAllocation alloc{ptr.device, ptr.alloc_id};
      auto *base = program_impl_->get_device_alloc_info_ptr(alloc);
      TI_ERROR_IF(!base, "{} received a null dense field data pointer.",
                  op_name);
      return static_cast<void *>(reinterpret_cast<uint8_t *>(base) +
                                 ptr.offset);
    };
    void *src_raw = raw_ptr(get_dense_field_device_ptr(src),
                            "CUDA packed dense field scatter-add");
    void *indices_raw = raw_ptr(get_dense_field_device_ptr(indices),
                                "CUDA packed dense field scatter-add");
    void *dst_raw = raw_ptr(get_dense_field_device_ptr(dst),
                            "CUDA packed dense field scatter-add");
    void *stream = nullptr;
    for (int lane = 0; lane < lane_count; ++lane) {
      const std::size_t lane_offset =
          static_cast<std::size_t>(lane) * value_size;
      cuda::driver_scatter_add_strided(
          src_raw, indices_raw, dst_raw, static_cast<int>(n),
          static_cast<int>(dst_n),
          static_cast<cuda::CudaTransformValueType>(value_type), lane_offset,
          item_bytes, 0, sizeof(std::int32_t), lane_offset, item_bytes, stream);
    }
    return 0;
#else
    TI_ERROR("CUDA packed dense field scatter-add requires TI_WITH_CUDA=ON.");
#endif
  }

  const auto *src_ptr =
      map_cpu_dense_field_packed(this, src, value_type, src_n, lane_count,
                                 "CPU native packed dense field scatter-add");
  const auto *indices_ptr_bytes =
      map_cpu_dense_field(this, indices, 0, indices_n,
                          "CPU native packed dense field scatter-add", nullptr);
  auto *dst_ptr =
      map_cpu_dense_field_packed(this, dst, value_type, dst_n, lane_count,
                                 "CPU native packed dense field scatter-add");
  const auto *indices_ptr =
      reinterpret_cast<const int32_t *>(indices_ptr_bytes);
  const int max_threads = std::max(1, compile_config().cpu_max_num_threads);
  const int target_threads =
      cpu_aggregation_target_threads(n, dst_n, max_threads);
  switch (value_type) {
    case 0:
      return cpu_scatter_add_packed_strided_io_typed<int32_t>(
          src_ptr, 0, item_bytes, indices_ptr, dst_ptr, 0, item_bytes, n, dst_n,
          lane_count, max_threads, target_threads);
    case 1:
      return cpu_scatter_add_packed_strided_io_typed<float>(
          src_ptr, 0, item_bytes, indices_ptr, dst_ptr, 0, item_bytes, n, dst_n,
          lane_count, max_threads, target_threads);
    case 2:
      return cpu_scatter_add_packed_strided_io_typed<uint32_t>(
          src_ptr, 0, item_bytes, indices_ptr, dst_ptr, 0, item_bytes, n, dst_n,
          lane_count, max_threads, target_threads);
    case 3:
      return cpu_scatter_add_packed_strided_io_typed<uint64_t>(
          src_ptr, 0, item_bytes, indices_ptr, dst_ptr, 0, item_bytes, n, dst_n,
          lane_count, max_threads, target_threads);
    case 4:
      return cpu_scatter_add_packed_strided_io_typed<int64_t>(
          src_ptr, 0, item_bytes, indices_ptr, dst_ptr, 0, item_bytes, n, dst_n,
          lane_count, max_threads, target_threads);
    case 5:
      return cpu_scatter_add_packed_strided_io_typed<double>(
          src_ptr, 0, item_bytes, indices_ptr, dst_ptr, 0, item_bytes, n, dst_n,
          lane_count, max_threads, target_threads);
    default:
      TI_ERROR(
          "Native packed dense field scatter-add received an unsupported "
          "value type.");
  }
  return 0;
}

bool Program::cpu_scatter_add_available() const {
  return arch_is_cpu(compile_config().arch);
}

std::size_t Program::cpu_scatter_add_ndarray(Ndarray *src,
                                             Ndarray *indices,
                                             Ndarray *dst,
                                             int value_type) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native scatter-add is only available on CPU backends.");
  TI_ERROR_IF(!src || !indices || !dst,
              "CPU native scatter-add received a null ndarray.");
  TI_ERROR_IF(src->shape.size() != 1 || indices->shape.size() != 1 ||
                  dst->shape.size() != 1,
              "CPU native scatter-add currently expects 1D ndarrays.");
  TI_ERROR_IF(src->get_nelement() != indices->get_nelement(),
              "CPU native scatter-add expects source and indices sizes to "
              "match.");
  TI_ERROR_IF(src->get_element_size() != dst->get_element_size(),
              "CPU native scatter-add source and destination dtypes differ.");
  const std::size_t expected_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(expected_size == 0,
              "CPU native scatter-add received an unsupported value type.");
  TI_ERROR_IF(src->get_element_size() != expected_size ||
                  indices->get_element_size() != sizeof(int32_t),
              "CPU native scatter-add value type or i32 index size mismatch.");
  const std::size_t n = indices->get_nelement();
  const std::size_t dst_items = dst->get_nelement();
  if (n == 0 || dst_items == 0) {
    return 0;
  }
  auto *indices_ptr =
      reinterpret_cast<const int32_t *>(get_ndarray_data_ptr_as_int(indices));
  TI_ERROR_IF(!indices_ptr,
              "CPU native scatter-add received a null index pointer.");
  const int max_threads = std::max(1, compile_config().cpu_max_num_threads);
  const int target_threads = cpu_aggregation_target_threads(n, dst_items, max_threads);
  switch (value_type) {
    case 0:
      return cpu_scatter_add_typed(
          reinterpret_cast<const int32_t *>(get_ndarray_data_ptr_as_int(src)),
          indices_ptr,
          reinterpret_cast<int32_t *>(get_ndarray_data_ptr_as_int(dst)), n,
          dst_items, max_threads, target_threads);
    case 1:
      return cpu_scatter_add_typed(
          reinterpret_cast<const float *>(get_ndarray_data_ptr_as_int(src)),
          indices_ptr, reinterpret_cast<float *>(get_ndarray_data_ptr_as_int(dst)),
          n, dst_items, max_threads, target_threads);
    case 2:
      return cpu_scatter_add_typed(
          reinterpret_cast<const uint32_t *>(get_ndarray_data_ptr_as_int(src)),
          indices_ptr,
          reinterpret_cast<uint32_t *>(get_ndarray_data_ptr_as_int(dst)), n,
          dst_items, max_threads, target_threads);
    case 3:
      return cpu_scatter_add_typed(
          reinterpret_cast<const uint64_t *>(get_ndarray_data_ptr_as_int(src)),
          indices_ptr,
          reinterpret_cast<uint64_t *>(get_ndarray_data_ptr_as_int(dst)), n,
          dst_items, max_threads, target_threads);
    case 4:
      return cpu_scatter_add_typed(
          reinterpret_cast<const int64_t *>(get_ndarray_data_ptr_as_int(src)),
          indices_ptr,
          reinterpret_cast<int64_t *>(get_ndarray_data_ptr_as_int(dst)), n,
          dst_items, max_threads, target_threads);
    case 5:
      return cpu_scatter_add_typed(
          reinterpret_cast<const double *>(get_ndarray_data_ptr_as_int(src)),
          indices_ptr,
          reinterpret_cast<double *>(get_ndarray_data_ptr_as_int(dst)), n,
          dst_items, max_threads, target_threads);
    default:
      TI_ERROR("CPU native scatter-add received an unsupported value type.");
  }
  return 0;
}

std::size_t Program::cpu_scatter_add_member_ndarray(Ndarray *src,
                                                    Ndarray *indices,
                                                    Ndarray *dst,
                                                    int value_type,
                                                    std::size_t offset,
                                                    std::size_t stride) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native strided scatter-add is only available on CPU "
              "backends.");
  check_scatter_add_member_request("CPU native", src, indices, dst, value_type,
                                   offset, stride);
  const std::size_t n = indices->get_nelement();
  const std::size_t dst_items = dst->get_nelement();
  if (n == 0 || dst_items == 0) {
    return 0;
  }
  auto *src_ptr =
      reinterpret_cast<const uint8_t *>(get_ndarray_data_ptr_as_int(src));
  auto *indices_ptr =
      reinterpret_cast<const int32_t *>(get_ndarray_data_ptr_as_int(indices));
  TI_ERROR_IF(!src_ptr || !indices_ptr,
              "CPU native strided scatter-add received a null data pointer.");
  const int max_threads = std::max(1, compile_config().cpu_max_num_threads);
  const int target_threads = cpu_aggregation_target_threads(n, dst_items, max_threads);
  switch (value_type) {
    case 0:
      return cpu_scatter_add_strided_typed<int32_t>(
          src_ptr, offset, stride, indices_ptr,
          reinterpret_cast<int32_t *>(get_ndarray_data_ptr_as_int(dst)), n,
          dst_items, max_threads, target_threads);
    case 1:
      return cpu_scatter_add_strided_typed<float>(
          src_ptr, offset, stride, indices_ptr,
          reinterpret_cast<float *>(get_ndarray_data_ptr_as_int(dst)), n,
          dst_items, max_threads, target_threads);
    case 2:
      return cpu_scatter_add_strided_typed<uint32_t>(
          src_ptr, offset, stride, indices_ptr,
          reinterpret_cast<uint32_t *>(get_ndarray_data_ptr_as_int(dst)), n,
          dst_items, max_threads, target_threads);
    case 3:
      return cpu_scatter_add_strided_typed<uint64_t>(
          src_ptr, offset, stride, indices_ptr,
          reinterpret_cast<uint64_t *>(get_ndarray_data_ptr_as_int(dst)), n,
          dst_items, max_threads, target_threads);
    case 4:
      return cpu_scatter_add_strided_typed<int64_t>(
          src_ptr, offset, stride, indices_ptr,
          reinterpret_cast<int64_t *>(get_ndarray_data_ptr_as_int(dst)), n,
          dst_items, max_threads, target_threads);
    case 5:
      return cpu_scatter_add_strided_typed<double>(
          src_ptr, offset, stride, indices_ptr,
          reinterpret_cast<double *>(get_ndarray_data_ptr_as_int(dst)), n,
          dst_items, max_threads, target_threads);
    default:
      TI_ERROR(
          "CPU native strided scatter-add received an unsupported value type.");
  }
  return 0;
}

std::size_t Program::cpu_scatter_add_strided_ndarray(
    Ndarray *src,
    Ndarray *indices,
    Ndarray *dst,
    int value_type,
    std::size_t src_offset,
    std::size_t src_stride,
    std::size_t dst_offset,
    std::size_t dst_stride) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native strided scatter-add is only available on CPU "
              "backends.");
  check_scatter_add_strided_request("CPU native", src, indices, dst,
                                    value_type, src_offset, src_stride,
                                    dst_offset, dst_stride);
  const std::size_t n = indices->get_nelement();
  const std::size_t dst_items = dst->get_nelement();
  if (n == 0 || dst_items == 0) {
    return 0;
  }
  auto *src_ptr =
      reinterpret_cast<const uint8_t *>(get_ndarray_data_ptr_as_int(src));
  auto *indices_ptr =
      reinterpret_cast<const int32_t *>(get_ndarray_data_ptr_as_int(indices));
  auto *dst_ptr = reinterpret_cast<uint8_t *>(get_ndarray_data_ptr_as_int(dst));
  TI_ERROR_IF(!src_ptr || !indices_ptr || !dst_ptr,
              "CPU native strided scatter-add received a null data pointer.");
  const int max_threads = std::max(1, compile_config().cpu_max_num_threads);
  const int target_threads = cpu_aggregation_target_threads(n, dst_items, max_threads);
  switch (value_type) {
    case 0:
      return cpu_scatter_add_strided_io_typed<int32_t>(
          src_ptr, src_offset, src_stride, indices_ptr, dst_ptr, dst_offset,
          dst_stride, n, dst_items, max_threads, target_threads);
    case 1:
      return cpu_scatter_add_strided_io_typed<float>(
          src_ptr, src_offset, src_stride, indices_ptr, dst_ptr, dst_offset,
          dst_stride, n, dst_items, max_threads, target_threads);
    case 2:
      return cpu_scatter_add_strided_io_typed<uint32_t>(
          src_ptr, src_offset, src_stride, indices_ptr, dst_ptr, dst_offset,
          dst_stride, n, dst_items, max_threads, target_threads);
    case 3:
      return cpu_scatter_add_strided_io_typed<uint64_t>(
          src_ptr, src_offset, src_stride, indices_ptr, dst_ptr, dst_offset,
          dst_stride, n, dst_items, max_threads, target_threads);
    case 4:
      return cpu_scatter_add_strided_io_typed<int64_t>(
          src_ptr, src_offset, src_stride, indices_ptr, dst_ptr, dst_offset,
          dst_stride, n, dst_items, max_threads, target_threads);
    case 5:
      return cpu_scatter_add_strided_io_typed<double>(
          src_ptr, src_offset, src_stride, indices_ptr, dst_ptr, dst_offset,
          dst_stride, n, dst_items, max_threads, target_threads);
    default:
      TI_ERROR(
          "CPU native strided scatter-add received an unsupported value type.");
  }
  return 0;
}

std::size_t Program::cpu_scatter_add_dense_field(SNode *src,
                                                 Ndarray *indices,
                                                 SNode *dst,
                                                 int value_type,
                                                 std::size_t src_n,
                                                 std::size_t dst_n) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native dense field scatter-add is only available on CPU "
              "backends.");
  check_indexed_copy_dense_field_request(this, "CPU native", src, indices, dst,
                                         value_type, src_n, dst_n, true);
  const std::size_t n = indices->get_nelement();
  if (n == 0 || dst_n == 0) {
    return 0;
  }
  std::size_t src_stride = 0;
  std::size_t dst_stride = 0;
  const auto *src_ptr = map_cpu_dense_field(
      this, src, value_type, src_n, "CPU native dense field scatter-add",
      &src_stride);
  auto *dst_ptr = map_cpu_dense_field(
      this, dst, value_type, dst_n, "CPU native dense field scatter-add",
      &dst_stride);
  auto *indices_ptr =
      reinterpret_cast<const int32_t *>(get_ndarray_data_ptr_as_int(indices));
  TI_ERROR_IF(!src_ptr || !indices_ptr || !dst_ptr,
              "CPU native dense field scatter-add received a null data "
              "pointer.");
  const int max_threads = std::max(1, compile_config().cpu_max_num_threads);
  const int target_threads = cpu_aggregation_target_threads(n, dst_n, max_threads);
  switch (value_type) {
    case 0:
      return cpu_scatter_add_strided_io_typed<int32_t>(
          src_ptr, 0, src_stride, indices_ptr, dst_ptr, 0, dst_stride, n,
          dst_n, max_threads, target_threads);
    case 1:
      return cpu_scatter_add_strided_io_typed<float>(
          src_ptr, 0, src_stride, indices_ptr, dst_ptr, 0, dst_stride, n,
          dst_n, max_threads, target_threads);
    case 2:
      return cpu_scatter_add_strided_io_typed<uint32_t>(
          src_ptr, 0, src_stride, indices_ptr, dst_ptr, 0, dst_stride, n,
          dst_n, max_threads, target_threads);
    case 3:
      return cpu_scatter_add_strided_io_typed<uint64_t>(
          src_ptr, 0, src_stride, indices_ptr, dst_ptr, 0, dst_stride, n,
          dst_n, max_threads, target_threads);
    case 4:
      return cpu_scatter_add_strided_io_typed<int64_t>(
          src_ptr, 0, src_stride, indices_ptr, dst_ptr, 0, dst_stride, n,
          dst_n, max_threads, target_threads);
    case 5:
      return cpu_scatter_add_strided_io_typed<double>(
          src_ptr, 0, src_stride, indices_ptr, dst_ptr, 0, dst_stride, n,
          dst_n, max_threads, target_threads);
    default:
      TI_ERROR(
          "CPU native dense field scatter-add received an unsupported value "
          "type.");
  }
  return 0;
}

std::size_t Program::cpu_scatter_add_dense_field_indices_field(
    SNode *src,
    SNode *indices,
    SNode *dst,
    int value_type,
    std::size_t src_n,
    std::size_t indices_n,
    std::size_t dst_n) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native dense field scatter-add is only available on CPU "
              "backends.");
  check_indexed_copy_dense_field_indices_field_request(
      this, "CPU native", src, indices, dst, value_type, src_n, indices_n,
      dst_n, true);
  const std::size_t n = indices_n;
  if (n == 0 || dst_n == 0) {
    return 0;
  }
  std::size_t src_stride = 0;
  std::size_t indices_stride = 0;
  std::size_t dst_stride = 0;
  const auto *src_ptr = map_cpu_dense_field(
      this, src, value_type, src_n, "CPU native dense field scatter-add",
      &src_stride);
  const auto *indices_ptr_bytes = map_cpu_dense_field(
      this, indices, 0, indices_n, "CPU native dense field scatter-add",
      &indices_stride);
  auto *dst_ptr = map_cpu_dense_field(
      this, dst, value_type, dst_n, "CPU native dense field scatter-add",
      &dst_stride);
  TI_ERROR_IF(indices_stride != sizeof(int32_t),
              "CPU native dense field scatter-add requires contiguous i32 "
              "field indices.");
  const auto *indices_ptr =
      reinterpret_cast<const int32_t *>(indices_ptr_bytes);
  TI_ERROR_IF(!src_ptr || !indices_ptr || !dst_ptr,
              "CPU native dense field scatter-add received a null data "
              "pointer.");
  const int max_threads = std::max(1, compile_config().cpu_max_num_threads);
  const int target_threads = cpu_aggregation_target_threads(n, dst_n, max_threads);
  switch (value_type) {
    case 0:
      return cpu_scatter_add_strided_io_typed<int32_t>(
          src_ptr, 0, src_stride, indices_ptr, dst_ptr, 0, dst_stride, n,
          dst_n, max_threads, target_threads);
    case 1:
      return cpu_scatter_add_strided_io_typed<float>(
          src_ptr, 0, src_stride, indices_ptr, dst_ptr, 0, dst_stride, n,
          dst_n, max_threads, target_threads);
    case 2:
      return cpu_scatter_add_strided_io_typed<uint32_t>(
          src_ptr, 0, src_stride, indices_ptr, dst_ptr, 0, dst_stride, n,
          dst_n, max_threads, target_threads);
    case 3:
      return cpu_scatter_add_strided_io_typed<uint64_t>(
          src_ptr, 0, src_stride, indices_ptr, dst_ptr, 0, dst_stride, n,
          dst_n, max_threads, target_threads);
    case 4:
      return cpu_scatter_add_strided_io_typed<int64_t>(
          src_ptr, 0, src_stride, indices_ptr, dst_ptr, 0, dst_stride, n,
          dst_n, max_threads, target_threads);
    case 5:
      return cpu_scatter_add_strided_io_typed<double>(
          src_ptr, 0, src_stride, indices_ptr, dst_ptr, 0, dst_stride, n,
          dst_n, max_threads, target_threads);
    default:
      TI_ERROR(
          "CPU native dense field scatter-add received an unsupported value "
          "type.");
  }
  return 0;
}

std::size_t Program::cpu_scatter_add_workspace_bytes() const {
  return cpu_primitive_workspace_bytes(
      this, PrimitiveWorkspaceFamily::scatter_add);
}

void Program::cpu_scatter_add_clear_workspace() {
  primitive_workspace_arena_.clear(PrimitiveWorkspaceBackend::cpu,
                                   PrimitiveWorkspaceFamily::scatter_add);
}

bool Program::cpu_bucket_builder_available() const {
  return arch_is_cpu(compile_config().arch);
}

std::size_t Program::cpu_bucket_builder_i32_ndarray(Ndarray *keys,
                                                    Ndarray *values,
                                                    Ndarray *offsets,
                                                    Ndarray *output) {
  return cpu_bucket_builder_ndarray(keys, values, offsets, output, 0);
}

std::size_t Program::cpu_bucket_builder_ndarray(Ndarray *keys,
                                                Ndarray *values,
                                                Ndarray *offsets,
                                                Ndarray *output,
                                                int value_type) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native bucket builder is only available on CPU backends.");
  TI_ERROR_IF(!keys || !values || !offsets || !output,
              "CPU native bucket builder received a null ndarray.");
  TI_ERROR_IF(keys->shape.size() != 1 || values->shape.size() != 1 ||
                  offsets->shape.size() != 1 || output->shape.size() != 1,
              "CPU native bucket builder expects 1D ndarrays.");
  TI_ERROR_IF(keys->get_nelement() != values->get_nelement(),
              "CPU native bucket builder keys and values sizes differ.");
  TI_ERROR_IF(offsets->get_nelement() < 2,
              "CPU native bucket builder offsets must contain num_bins + 1 items.");
  const std::size_t n = keys->get_nelement();
  const std::size_t num_bins = offsets->get_nelement() - 1;
  TI_ERROR_IF(output->get_nelement() < n,
              "CPU native bucket builder output is smaller than input values.");
  const std::size_t expected_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(expected_size == 0,
              "CPU native bucket builder received an unsupported value type.");
  const std::size_t item_bytes = values->get_element_size();
  TI_ERROR_IF(keys->get_element_size() != sizeof(int32_t) ||
                  offsets->get_element_size() != sizeof(int32_t) ||
                  item_bytes == 0 ||
                  item_bytes % sizeof(uint32_t) != 0 ||
                  output->get_element_size() != item_bytes,
              "CPU native bucket builder dtype does not match value type, "
              "keys/offsets are not i32, or payload is not 4-byte aligned.");
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int32_t>::max()),
              "CPU native bucket builder input count exceeds i32 range.");

  auto *keys_ptr =
      reinterpret_cast<int32_t *>(get_ndarray_data_ptr_as_int(keys));
  auto *offsets_ptr =
      reinterpret_cast<int32_t *>(get_ndarray_data_ptr_as_int(offsets));
  TI_ERROR_IF(!keys_ptr || !offsets_ptr,
              "CPU native bucket builder received a null data pointer.");

  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  if (item_bytes != expected_size) {
    return cpu_bucket_builder_raw(
        keys_ptr,
        reinterpret_cast<const uint8_t *>(get_ndarray_data_ptr_as_int(values)),
        offsets_ptr,
        reinterpret_cast<uint8_t *>(get_ndarray_data_ptr_as_int(output)), n,
        num_bins, item_bytes, max_threads);
  }
  switch (value_type) {
    case 0:
      return cpu_bucket_builder_typed(
          keys_ptr,
          reinterpret_cast<const int32_t *>(get_ndarray_data_ptr_as_int(values)),
          offsets_ptr,
          reinterpret_cast<int32_t *>(get_ndarray_data_ptr_as_int(output)), n,
          num_bins, max_threads);
    case 1:
      return cpu_bucket_builder_typed(
          keys_ptr,
          reinterpret_cast<const float *>(get_ndarray_data_ptr_as_int(values)),
          offsets_ptr,
          reinterpret_cast<float *>(get_ndarray_data_ptr_as_int(output)), n,
          num_bins, max_threads);
    case 2:
      return cpu_bucket_builder_typed(
          keys_ptr,
          reinterpret_cast<const uint32_t *>(get_ndarray_data_ptr_as_int(values)),
          offsets_ptr,
          reinterpret_cast<uint32_t *>(get_ndarray_data_ptr_as_int(output)), n,
          num_bins, max_threads);
    case 3:
      return cpu_bucket_builder_typed(
          keys_ptr,
          reinterpret_cast<const uint64_t *>(get_ndarray_data_ptr_as_int(values)),
          offsets_ptr,
          reinterpret_cast<uint64_t *>(get_ndarray_data_ptr_as_int(output)), n,
          num_bins, max_threads);
    case 4:
      return cpu_bucket_builder_typed(
          keys_ptr,
          reinterpret_cast<const int64_t *>(get_ndarray_data_ptr_as_int(values)),
          offsets_ptr,
          reinterpret_cast<int64_t *>(get_ndarray_data_ptr_as_int(output)), n,
          num_bins, max_threads);
    case 5:
      return cpu_bucket_builder_typed(
          keys_ptr,
          reinterpret_cast<const double *>(get_ndarray_data_ptr_as_int(values)),
          offsets_ptr,
          reinterpret_cast<double *>(get_ndarray_data_ptr_as_int(output)), n,
          num_bins, max_threads);
    default:
      TI_ERROR("CPU native bucket builder received an unsupported value type.");
  }
  return 0;
}

std::size_t Program::cpu_bucket_builder_dense_field(SNode *keys,
                                                    SNode *values,
                                                    SNode *offsets,
                                                    SNode *output,
                                                    int value_type,
                                                    std::size_t n,
                                                    std::size_t num_bins) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native dense field bucket builder is only available on CPU "
              "backends.");
  TI_ERROR_IF(!keys || !values || !offsets || !output,
              "CPU native dense field bucket builder received a null field.");
  TI_ERROR_IF(num_bins == 0,
              "CPU native dense field bucket builder expects at least one "
              "bucket.");
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int32_t>::max()),
              "CPU native dense field bucket builder input count exceeds i32 "
              "range.");
  const std::size_t item_bytes = primitive_value_type_size(value_type);
  TI_ERROR_IF(item_bytes == 0,
              "CPU native dense field bucket builder received an unsupported "
              "value type.");
  std::size_t keys_stride = 0;
  std::size_t values_stride = 0;
  std::size_t offsets_stride = 0;
  std::size_t output_stride = 0;
  const auto *keys_ptr = map_cpu_dense_field(
      this, keys, 0, n, "CPU native dense field bucket builder keys",
      &keys_stride);
  const auto *values_ptr = map_cpu_dense_field(
      this, values, value_type, n,
      "CPU native dense field bucket builder values", &values_stride);
  auto *offsets_ptr = map_cpu_dense_field(
      this, offsets, 0, num_bins + 1,
      "CPU native dense field bucket builder offsets", &offsets_stride);
  auto *output_ptr = map_cpu_dense_field(
      this, output, value_type, n,
      "CPU native dense field bucket builder output", &output_stride);
  TI_ERROR_IF(keys_stride != sizeof(int32_t) || values_stride != item_bytes ||
                  offsets_stride != sizeof(int32_t) ||
                  output_stride != item_bytes,
              "CPU native dense field bucket builder requires contiguous "
              "keys, values, offsets, and output fields.");
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  switch (value_type) {
    case 0:
      return cpu_bucket_builder_typed(
          reinterpret_cast<const int32_t *>(keys_ptr),
          reinterpret_cast<const int32_t *>(values_ptr),
          reinterpret_cast<int32_t *>(offsets_ptr),
          reinterpret_cast<int32_t *>(output_ptr), n, num_bins, max_threads);
    case 1:
      return cpu_bucket_builder_typed(
          reinterpret_cast<const int32_t *>(keys_ptr),
          reinterpret_cast<const float *>(values_ptr),
          reinterpret_cast<int32_t *>(offsets_ptr),
          reinterpret_cast<float *>(output_ptr), n, num_bins, max_threads);
    case 2:
      return cpu_bucket_builder_typed(
          reinterpret_cast<const int32_t *>(keys_ptr),
          reinterpret_cast<const uint32_t *>(values_ptr),
          reinterpret_cast<int32_t *>(offsets_ptr),
          reinterpret_cast<uint32_t *>(output_ptr), n, num_bins, max_threads);
    case 3:
      return cpu_bucket_builder_typed(
          reinterpret_cast<const int32_t *>(keys_ptr),
          reinterpret_cast<const uint64_t *>(values_ptr),
          reinterpret_cast<int32_t *>(offsets_ptr),
          reinterpret_cast<uint64_t *>(output_ptr), n, num_bins, max_threads);
    case 4:
      return cpu_bucket_builder_typed(
          reinterpret_cast<const int32_t *>(keys_ptr),
          reinterpret_cast<const int64_t *>(values_ptr),
          reinterpret_cast<int32_t *>(offsets_ptr),
          reinterpret_cast<int64_t *>(output_ptr), n, num_bins, max_threads);
    case 5:
      return cpu_bucket_builder_typed(
          reinterpret_cast<const int32_t *>(keys_ptr),
          reinterpret_cast<const double *>(values_ptr),
          reinterpret_cast<int32_t *>(offsets_ptr),
          reinterpret_cast<double *>(output_ptr), n, num_bins, max_threads);
    default:
      TI_ERROR("CPU native dense field bucket builder received an unsupported "
               "value type.");
  }
  return 0;
}

std::size_t Program::cpu_bucket_builder_workspace_bytes() const {
  return cpu_primitive_workspace_bytes(this, PrimitiveWorkspaceFamily::bucket);
}

bool Program::cpu_grouped_reduce_available() const {
  return arch_is_cpu(compile_config().arch);
}

std::size_t Program::cpu_grouped_reduce_i32_ndarray(Ndarray *keys,
                                                    Ndarray *values,
                                                    Ndarray *output,
                                                    int op) {
  return cpu_grouped_reduce_ndarray(keys, values, output, 0, op);
}

std::size_t Program::cpu_grouped_reduce_ndarray(Ndarray *keys,
                                                Ndarray *values,
                                                Ndarray *output,
                                                int value_type,
                                                int op) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native grouped reduce is only available on CPU backends.");
  TI_ERROR_IF(!keys || !values || !output,
              "CPU native grouped reduce received a null ndarray.");
  TI_ERROR_IF(keys->shape.size() != 1 || values->shape.size() != 1 ||
                  output->shape.size() != 1,
              "CPU native grouped reduce expects 1D ndarrays.");
  TI_ERROR_IF(keys->get_nelement() != values->get_nelement(),
              "CPU native grouped reduce keys and values sizes differ.");
  TI_ERROR_IF(output->get_nelement() == 0,
              "CPU native grouped reduce output must contain at least one group.");
  const std::size_t expected_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(expected_size == 0,
              "CPU native grouped reduce received an unsupported value type.");
  TI_ERROR_IF(keys->get_element_size() != sizeof(int32_t) ||
                  values->get_element_size() != expected_size ||
                  output->get_element_size() != expected_size,
              "CPU native grouped reduce value type or i32 key size mismatch.");
  TI_ERROR_IF(op != 0, "CPU native grouped reduce currently supports only sum.");
  const std::size_t n = keys->get_nelement();
  const std::size_t num_groups = output->get_nelement();
  auto *keys_ptr =
      reinterpret_cast<const int32_t *>(get_ndarray_data_ptr_as_int(keys));
  const int max_threads = std::max(1, compile_config().cpu_max_num_threads);
  const int target_threads = cpu_aggregation_target_threads(n, num_groups, max_threads);
  switch (value_type) {
    case 0:
      return cpu_grouped_reduce_typed(
          keys_ptr,
          reinterpret_cast<const int32_t *>(get_ndarray_data_ptr_as_int(values)),
          reinterpret_cast<int32_t *>(get_ndarray_data_ptr_as_int(output)), n,
          num_groups, max_threads, target_threads);
    case 1:
      return cpu_grouped_reduce_typed(
          keys_ptr,
          reinterpret_cast<const float *>(get_ndarray_data_ptr_as_int(values)),
          reinterpret_cast<float *>(get_ndarray_data_ptr_as_int(output)), n,
          num_groups, max_threads, target_threads);
    case 2:
      return cpu_grouped_reduce_typed(
          keys_ptr,
          reinterpret_cast<const uint32_t *>(get_ndarray_data_ptr_as_int(values)),
          reinterpret_cast<uint32_t *>(get_ndarray_data_ptr_as_int(output)), n,
          num_groups, max_threads, target_threads);
    case 3:
      return cpu_grouped_reduce_typed(
          keys_ptr,
          reinterpret_cast<const uint64_t *>(get_ndarray_data_ptr_as_int(values)),
          reinterpret_cast<uint64_t *>(get_ndarray_data_ptr_as_int(output)), n,
          num_groups, max_threads, target_threads);
    case 4:
      return cpu_grouped_reduce_typed(
          keys_ptr,
          reinterpret_cast<const int64_t *>(get_ndarray_data_ptr_as_int(values)),
          reinterpret_cast<int64_t *>(get_ndarray_data_ptr_as_int(output)), n,
          num_groups, max_threads, target_threads);
    case 5:
      return cpu_grouped_reduce_typed(
          keys_ptr,
          reinterpret_cast<const double *>(get_ndarray_data_ptr_as_int(values)),
          reinterpret_cast<double *>(get_ndarray_data_ptr_as_int(output)), n,
          num_groups, max_threads, target_threads);
    default:
      TI_ERROR("CPU native grouped reduce received an unsupported value type.");
  }
  return 0;
}

std::size_t Program::cpu_grouped_reduce_dense_field(SNode *keys,
                                                    SNode *values,
                                                    SNode *output,
                                                    int value_type,
                                                    std::size_t n,
                                                    std::size_t num_groups,
                                                    int op) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native dense field grouped reduce is only available on CPU "
              "backends.");
  TI_ERROR_IF(!keys || !values || !output,
              "CPU native dense field grouped reduce received a null field.");
  TI_ERROR_IF(num_groups == 0,
              "CPU native dense field grouped reduce output must contain at "
              "least one group.");
  TI_ERROR_IF(op != 0,
              "CPU native dense field grouped reduce currently supports only "
              "sum.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CPU native dense field grouped reduce received an unsupported "
              "value type.");
  std::size_t keys_stride = 0;
  std::size_t values_stride = 0;
  std::size_t output_stride = 0;
  const auto *keys_ptr = map_cpu_dense_field(
      this, keys, 0, n, "CPU native dense field grouped reduce keys",
      &keys_stride);
  const auto *values_ptr = map_cpu_dense_field(
      this, values, value_type, n,
      "CPU native dense field grouped reduce values", &values_stride);
  auto *output_ptr = map_cpu_dense_field(
      this, output, value_type, num_groups,
      "CPU native dense field grouped reduce output", &output_stride);
  TI_ERROR_IF(keys_stride != sizeof(int32_t) || values_stride != value_size ||
                  output_stride != value_size,
              "CPU native dense field grouped reduce requires contiguous keys, "
              "values, and output fields.");
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int target_threads = cpu_aggregation_target_threads(n, num_groups, max_threads);
  switch (value_type) {
    case 0:
      return cpu_grouped_reduce_typed(
          reinterpret_cast<const int32_t *>(keys_ptr),
          reinterpret_cast<const int32_t *>(values_ptr),
          reinterpret_cast<int32_t *>(output_ptr), n, num_groups, max_threads,
          target_threads);
    case 1:
      return cpu_grouped_reduce_typed(
          reinterpret_cast<const int32_t *>(keys_ptr),
          reinterpret_cast<const float *>(values_ptr),
          reinterpret_cast<float *>(output_ptr), n, num_groups, max_threads,
          target_threads);
    case 2:
      return cpu_grouped_reduce_typed(
          reinterpret_cast<const int32_t *>(keys_ptr),
          reinterpret_cast<const uint32_t *>(values_ptr),
          reinterpret_cast<uint32_t *>(output_ptr), n, num_groups, max_threads,
          target_threads);
    case 3:
      return cpu_grouped_reduce_typed(
          reinterpret_cast<const int32_t *>(keys_ptr),
          reinterpret_cast<const uint64_t *>(values_ptr),
          reinterpret_cast<uint64_t *>(output_ptr), n, num_groups, max_threads,
          target_threads);
    case 4:
      return cpu_grouped_reduce_typed(
          reinterpret_cast<const int32_t *>(keys_ptr),
          reinterpret_cast<const int64_t *>(values_ptr),
          reinterpret_cast<int64_t *>(output_ptr), n, num_groups, max_threads,
          target_threads);
    case 5:
      return cpu_grouped_reduce_typed(
          reinterpret_cast<const int32_t *>(keys_ptr),
          reinterpret_cast<const double *>(values_ptr),
          reinterpret_cast<double *>(output_ptr), n, num_groups, max_threads,
          target_threads);
    default:
      TI_ERROR("CPU native dense field grouped reduce received an unsupported "
               "value type.");
  }
  return 0;
}

std::size_t Program::cpu_grouped_reduce_member_ndarray(Ndarray *keys,
                                                       Ndarray *values,
                                                       Ndarray *output,
                                                       int value_type,
                                                       std::size_t offset,
                                                       std::size_t stride,
                                                       int op) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native strided grouped reduce is only available on CPU "
              "backends.");
  check_grouped_reduce_member_request("CPU native", keys, values, output,
                                      value_type, offset, stride, op);
  const std::size_t n = keys->get_nelement();
  const std::size_t num_groups = output->get_nelement();
  auto *keys_ptr =
      reinterpret_cast<const int32_t *>(get_ndarray_data_ptr_as_int(keys));
  auto *values_ptr =
      reinterpret_cast<const uint8_t *>(get_ndarray_data_ptr_as_int(values));
  TI_ERROR_IF(!keys_ptr || !values_ptr,
              "CPU native strided grouped reduce received a null data pointer.");
  const int max_threads = std::max(1, compile_config().cpu_max_num_threads);
  const int target_threads = cpu_aggregation_target_threads(n, num_groups, max_threads);
  switch (value_type) {
    case 0:
      return cpu_grouped_reduce_strided_typed<int32_t>(
          keys_ptr, values_ptr, offset, stride,
          reinterpret_cast<int32_t *>(get_ndarray_data_ptr_as_int(output)), n,
          num_groups, max_threads, target_threads);
    case 1:
      return cpu_grouped_reduce_strided_typed<float>(
          keys_ptr, values_ptr, offset, stride,
          reinterpret_cast<float *>(get_ndarray_data_ptr_as_int(output)), n,
          num_groups, max_threads, target_threads);
    case 2:
      return cpu_grouped_reduce_strided_typed<uint32_t>(
          keys_ptr, values_ptr, offset, stride,
          reinterpret_cast<uint32_t *>(get_ndarray_data_ptr_as_int(output)), n,
          num_groups, max_threads, target_threads);
    case 3:
      return cpu_grouped_reduce_strided_typed<uint64_t>(
          keys_ptr, values_ptr, offset, stride,
          reinterpret_cast<uint64_t *>(get_ndarray_data_ptr_as_int(output)), n,
          num_groups, max_threads, target_threads);
    case 4:
      return cpu_grouped_reduce_strided_typed<int64_t>(
          keys_ptr, values_ptr, offset, stride,
          reinterpret_cast<int64_t *>(get_ndarray_data_ptr_as_int(output)), n,
          num_groups, max_threads, target_threads);
    case 5:
      return cpu_grouped_reduce_strided_typed<double>(
          keys_ptr, values_ptr, offset, stride,
          reinterpret_cast<double *>(get_ndarray_data_ptr_as_int(output)), n,
          num_groups, max_threads, target_threads);
    default:
      TI_ERROR("CPU native strided grouped reduce received an unsupported "
               "value type.");
  }
  return 0;
}

std::size_t Program::cpu_grouped_reduce_strided_ndarray(
    Ndarray *keys,
    Ndarray *values,
    Ndarray *output,
    int value_type,
    std::size_t values_offset,
    std::size_t values_stride,
    std::size_t output_offset,
    std::size_t output_stride,
    int op) {
  return cpu_grouped_reduce_strided_keys_ndarray(
      keys, values, output, value_type, 0, sizeof(int32_t), values_offset,
      values_stride, output_offset, output_stride, op);
}

std::size_t Program::cpu_grouped_reduce_strided_keys_ndarray(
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
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native strided grouped reduce is only available on CPU "
              "backends.");
  check_grouped_reduce_strided_keys_request(
      "CPU native", keys, values, output, value_type, keys_offset, keys_stride,
      values_offset, values_stride, output_offset, output_stride, op);
  const std::size_t n = keys->get_nelement();
  const std::size_t num_groups = output->get_nelement();
  auto *keys_ptr =
      reinterpret_cast<const uint8_t *>(get_ndarray_data_ptr_as_int(keys));
  auto *values_ptr =
      reinterpret_cast<const uint8_t *>(get_ndarray_data_ptr_as_int(values));
  auto *output_ptr =
      reinterpret_cast<uint8_t *>(get_ndarray_data_ptr_as_int(output));
  TI_ERROR_IF(!keys_ptr || !values_ptr || !output_ptr,
              "CPU native strided grouped reduce received a null data pointer.");
  const int max_threads = std::max(1, compile_config().cpu_max_num_threads);
  const int target_threads = cpu_aggregation_target_threads(n, num_groups, max_threads);
  switch (value_type) {
    case 0:
      return cpu_grouped_reduce_strided_io_typed<int32_t>(
          keys_ptr, keys_offset, keys_stride, values_ptr, values_offset,
          values_stride, output_ptr, output_offset, output_stride, n,
          num_groups, max_threads, target_threads);
    case 1:
      return cpu_grouped_reduce_strided_io_typed<float>(
          keys_ptr, keys_offset, keys_stride, values_ptr, values_offset,
          values_stride, output_ptr, output_offset, output_stride, n,
          num_groups, max_threads, target_threads);
    case 2:
      return cpu_grouped_reduce_strided_io_typed<uint32_t>(
          keys_ptr, keys_offset, keys_stride, values_ptr, values_offset,
          values_stride, output_ptr, output_offset, output_stride, n,
          num_groups, max_threads, target_threads);
    case 3:
      return cpu_grouped_reduce_strided_io_typed<uint64_t>(
          keys_ptr, keys_offset, keys_stride, values_ptr, values_offset,
          values_stride, output_ptr, output_offset, output_stride, n,
          num_groups, max_threads, target_threads);
    case 4:
      return cpu_grouped_reduce_strided_io_typed<int64_t>(
          keys_ptr, keys_offset, keys_stride, values_ptr, values_offset,
          values_stride, output_ptr, output_offset, output_stride, n,
          num_groups, max_threads, target_threads);
    case 5:
      return cpu_grouped_reduce_strided_io_typed<double>(
          keys_ptr, keys_offset, keys_stride, values_ptr, values_offset,
          values_stride, output_ptr, output_offset, output_stride, n,
          num_groups, max_threads, target_threads);
    default:
      TI_ERROR(
          "CPU native strided grouped reduce received an unsupported value "
          "type.");
  }
  return 0;
}

std::size_t Program::cpu_grouped_reduce_workspace_bytes() const {
  return cpu_primitive_workspace_bytes(this,
                                       PrimitiveWorkspaceFamily::grouped);
}

void Program::cpu_grouped_reduce_clear_workspace() {
  primitive_workspace_arena_.clear(PrimitiveWorkspaceBackend::cpu,
                                   PrimitiveWorkspaceFamily::grouped);
}

}  // namespace taichi::lang
