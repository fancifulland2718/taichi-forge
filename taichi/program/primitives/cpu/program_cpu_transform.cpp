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
using CpuTransformTaskContext = cpu::TransformTaskContext<T>;

template <typename T>
struct CpuStridedToStridedTransformTaskContext {
  const uint8_t *src{nullptr};
  uint8_t *dst{nullptr};
  std::size_t n{0};
  std::size_t src_offset{0};
  std::size_t src_stride{0};
  std::size_t dst_offset{0};
  std::size_t dst_stride{0};
  T scale{};
  T bias{};
  int num_threads{1};
};

template <typename T>
struct CpuPackedStridedToStridedTransformTaskContext {
  const uint8_t *src{nullptr};
  uint8_t *dst{nullptr};
  std::size_t n{0};
  int lane_count{1};
  std::size_t src_offset{0};
  std::size_t src_stride{0};
  std::size_t dst_offset{0};
  std::size_t dst_stride{0};
  T scale{};
  T bias{};
  int num_threads{1};
};

template <typename T>
void cpu_packed_strided_to_strided_transform_task(void *raw_ctx,
                                                  int /*thread_id*/,
                                                  int task_id) {
  auto *ctx =
      static_cast<CpuPackedStridedToStridedTransformTaskContext<T> *>(raw_ctx);
  const int tid = task_id;
  const std::size_t total =
      ctx->n * static_cast<std::size_t>(ctx->lane_count);
  const std::size_t begin =
      total * static_cast<std::size_t>(tid) /
      static_cast<std::size_t>(ctx->num_threads);
  const std::size_t end =
      total * static_cast<std::size_t>(tid + 1) /
      static_cast<std::size_t>(ctx->num_threads);
  for (std::size_t scalar_i = begin; scalar_i < end; ++scalar_i) {
    const std::size_t item =
        scalar_i / static_cast<std::size_t>(ctx->lane_count);
    const std::size_t lane =
        scalar_i - item * static_cast<std::size_t>(ctx->lane_count);
    const std::size_t lane_offset = lane * sizeof(T);
    const auto *value = reinterpret_cast<const T *>(
        ctx->src + ctx->src_offset + item * ctx->src_stride + lane_offset);
    auto *out = reinterpret_cast<T *>(
        ctx->dst + ctx->dst_offset + item * ctx->dst_stride + lane_offset);
    *out = (*value) * ctx->scale + ctx->bias;
  }
}

template <typename T>
void cpu_transform_run_strided_typed(const uint8_t *src_ptr,
                                     T *dst_ptr,
                                     std::size_t n,
                                     std::size_t offset,
                                     std::size_t stride,
                                     T scale,
                                     T bias,
                                     bool use_parallel,
                                     int target_threads,
                                     int max_threads) {
  cpu::transform_strided(src_ptr, reinterpret_cast<std::uint8_t *>(dst_ptr),
                         n, offset, stride, 0, sizeof(T), scale, bias,
                         use_parallel ? target_threads : 1,
                         use_parallel ? get_cpu_primitive_thread_pool(max_threads)
                                      : nullptr);
}

template <typename T>
void cpu_transform_run_strided_to_strided_typed(const uint8_t *src_ptr,
                                                uint8_t *dst_ptr,
                                                std::size_t n,
                                                std::size_t src_offset,
                                                std::size_t src_stride,
                                                std::size_t dst_offset,
                                                std::size_t dst_stride,
                                                T scale,
                                                T bias,
                                                bool use_parallel,
                                                int target_threads,
                                                int max_threads) {
  cpu::transform_strided(src_ptr, dst_ptr, n, src_offset, src_stride,
                         dst_offset, dst_stride, scale, bias,
                         use_parallel ? target_threads : 1,
                         use_parallel ? get_cpu_primitive_thread_pool(max_threads)
                                      : nullptr);
}

template <typename T>
void cpu_transform_run_packed_strided_to_strided_typed(
    const uint8_t *src_ptr,
    uint8_t *dst_ptr,
    std::size_t n,
    int lane_count,
    std::size_t src_offset,
    std::size_t src_stride,
    std::size_t dst_offset,
    std::size_t dst_stride,
    T scale,
    T bias,
    bool use_parallel,
    int target_threads,
    int max_threads) {
  if (use_parallel) {
    CpuPackedStridedToStridedTransformTaskContext<T> ctx;
    ctx.src = src_ptr;
    ctx.dst = dst_ptr;
    ctx.n = n;
    ctx.lane_count = lane_count;
    ctx.src_offset = src_offset;
    ctx.src_stride = src_stride;
    ctx.dst_offset = dst_offset;
    ctx.dst_stride = dst_stride;
    ctx.scale = scale;
    ctx.bias = bias;
    ctx.num_threads = target_threads;
    auto pool = get_cpu_primitive_thread_pool(max_threads);
    pool->run(target_threads, target_threads, &ctx,
             cpu_packed_strided_to_strided_transform_task<T>);
    return;
  }
  const std::size_t total = n * static_cast<std::size_t>(lane_count);
  for (std::size_t scalar_i = 0; scalar_i < total; ++scalar_i) {
    const std::size_t item =
        scalar_i / static_cast<std::size_t>(lane_count);
    const std::size_t lane =
        scalar_i - item * static_cast<std::size_t>(lane_count);
    const std::size_t lane_offset = lane * sizeof(T);
    const auto *value = reinterpret_cast<const T *>(
        src_ptr + src_offset + item * src_stride + lane_offset);
    auto *out = reinterpret_cast<T *>(
        dst_ptr + dst_offset + item * dst_stride + lane_offset);
    *out = (*value) * scale + bias;
  }
}

template <typename T>
void cpu_add_merge_task(void *raw_ctx, int /*thread_id*/, int task_id) {
  auto *ctx = static_cast<CpuTransformTaskContext<T> *>(raw_ctx);
  const int tid = task_id;
  const std::size_t begin =
      ctx->n * static_cast<std::size_t>(tid) /
      static_cast<std::size_t>(ctx->num_threads);
  const std::size_t end =
      ctx->n * static_cast<std::size_t>(tid + 1) /
      static_cast<std::size_t>(ctx->num_threads);
  for (std::size_t i = begin; i < end; ++i) {
    ctx->dst[i] += ctx->src[i];
  }
}

template <typename T>
void cpu_strided_to_strided_add_merge_task(void *raw_ctx,
                                           int /*thread_id*/,
                                           int task_id) {
  auto *ctx = static_cast<CpuStridedToStridedTransformTaskContext<T> *>(raw_ctx);
  const int tid = task_id;
  const std::size_t begin =
      ctx->n * static_cast<std::size_t>(tid) /
      static_cast<std::size_t>(ctx->num_threads);
  const std::size_t end =
      ctx->n * static_cast<std::size_t>(tid + 1) /
      static_cast<std::size_t>(ctx->num_threads);
  for (std::size_t i = begin; i < end; ++i) {
    const auto *value =
        reinterpret_cast<const T *>(ctx->src + ctx->src_offset +
                                    i * ctx->src_stride);
    auto *out =
        reinterpret_cast<T *>(ctx->dst + ctx->dst_offset +
                              i * ctx->dst_stride);
    *out += *value;
  }
}

template <typename T>
void cpu_add_scaled_task(void *raw_ctx, int /*thread_id*/, int task_id) {
  auto *ctx = static_cast<CpuTransformTaskContext<T> *>(raw_ctx);
  const int tid = task_id;
  const std::size_t begin =
      ctx->n * static_cast<std::size_t>(tid) /
      static_cast<std::size_t>(ctx->num_threads);
  const std::size_t end =
      ctx->n * static_cast<std::size_t>(tid + 1) /
      static_cast<std::size_t>(ctx->num_threads);
  for (std::size_t i = begin; i < end; ++i) {
    ctx->dst[i] += ctx->src[i] * ctx->scale;
  }
}

template <typename T>
void cpu_strided_to_strided_add_scaled_task(void *raw_ctx,
                                            int /*thread_id*/,
                                            int task_id) {
  auto *ctx = static_cast<CpuStridedToStridedTransformTaskContext<T> *>(raw_ctx);
  const int tid = task_id;
  const std::size_t begin =
      ctx->n * static_cast<std::size_t>(tid) /
      static_cast<std::size_t>(ctx->num_threads);
  const std::size_t end =
      ctx->n * static_cast<std::size_t>(tid + 1) /
      static_cast<std::size_t>(ctx->num_threads);
  for (std::size_t i = begin; i < end; ++i) {
    const auto *value =
        reinterpret_cast<const T *>(ctx->src + ctx->src_offset +
                                    i * ctx->src_stride);
    auto *out =
        reinterpret_cast<T *>(ctx->dst + ctx->dst_offset +
                              i * ctx->dst_stride);
    *out += (*value) * ctx->scale;
  }
}

template <typename T>
void cpu_add_merge_run_typed(const T *src_ptr,
                             T *dst_ptr,
                             std::size_t n,
                             bool use_parallel,
                             int target_threads,
                             int max_threads) {
  if (use_parallel) {
    CpuTransformTaskContext<T> ctx;
    ctx.src = src_ptr;
    ctx.dst = dst_ptr;
    ctx.n = n;
    ctx.scale = T{};
    ctx.bias = T{};
    ctx.num_threads = target_threads;
    auto pool = get_cpu_primitive_thread_pool(max_threads);
    pool->run(target_threads, target_threads, &ctx, cpu_add_merge_task<T>);
    return;
  }
  for (std::size_t i = 0; i < n; ++i) {
    dst_ptr[i] += src_ptr[i];
  }
}

template <typename T>
void cpu_add_scaled_run_typed(const T *src_ptr,
                              T *dst_ptr,
                              std::size_t n,
                              T scale,
                              bool use_parallel,
                              int target_threads,
                              int max_threads) {
  if (use_parallel) {
    CpuTransformTaskContext<T> ctx;
    ctx.src = src_ptr;
    ctx.dst = dst_ptr;
    ctx.n = n;
    ctx.scale = scale;
    ctx.bias = T{};
    ctx.num_threads = target_threads;
    auto pool = get_cpu_primitive_thread_pool(max_threads);
    pool->run(target_threads, target_threads, &ctx, cpu_add_scaled_task<T>);
    return;
  }
  for (std::size_t i = 0; i < n; ++i) {
    dst_ptr[i] += src_ptr[i] * scale;
  }
}

template <typename T>
void cpu_add_scaled_run_strided_to_strided_typed(
    const uint8_t *src_ptr,
    uint8_t *dst_ptr,
    std::size_t n,
    std::size_t src_offset,
    std::size_t src_stride,
    std::size_t dst_offset,
    std::size_t dst_stride,
    T scale,
    bool use_parallel,
    int target_threads,
    int max_threads) {
  if (use_parallel) {
    CpuStridedToStridedTransformTaskContext<T> ctx;
    ctx.src = src_ptr;
    ctx.dst = dst_ptr;
    ctx.n = n;
    ctx.src_offset = src_offset;
    ctx.src_stride = src_stride;
    ctx.dst_offset = dst_offset;
    ctx.dst_stride = dst_stride;
    ctx.scale = scale;
    ctx.bias = T{};
    ctx.num_threads = target_threads;
    auto pool = get_cpu_primitive_thread_pool(max_threads);
    pool->run(target_threads, target_threads, &ctx,
             cpu_strided_to_strided_add_scaled_task<T>);
    return;
  }
  for (std::size_t i = 0; i < n; ++i) {
    const auto *value =
        reinterpret_cast<const T *>(src_ptr + src_offset + i * src_stride);
    auto *out =
        reinterpret_cast<T *>(dst_ptr + dst_offset + i * dst_stride);
    *out += (*value) * scale;
  }
}

template <typename T>
void cpu_add_merge_run_strided_to_strided_typed(const uint8_t *src_ptr,
                                                uint8_t *dst_ptr,
                                                std::size_t n,
                                                std::size_t src_offset,
                                                std::size_t src_stride,
                                                std::size_t dst_offset,
                                                std::size_t dst_stride,
                                                bool use_parallel,
                                                int target_threads,
                                                int max_threads) {
  if (use_parallel) {
    CpuStridedToStridedTransformTaskContext<T> ctx;
    ctx.src = src_ptr;
    ctx.dst = dst_ptr;
    ctx.n = n;
    ctx.src_offset = src_offset;
    ctx.src_stride = src_stride;
    ctx.dst_offset = dst_offset;
    ctx.dst_stride = dst_stride;
    ctx.scale = T{};
    ctx.bias = T{};
    ctx.num_threads = target_threads;
    auto pool = get_cpu_primitive_thread_pool(max_threads);
    pool->run(target_threads, target_threads, &ctx,
             cpu_strided_to_strided_add_merge_task<T>);
    return;
  }
  for (std::size_t i = 0; i < n; ++i) {
    const auto *value =
        reinterpret_cast<const T *>(src_ptr + src_offset + i * src_stride);
    auto *out =
        reinterpret_cast<T *>(dst_ptr + dst_offset + i * dst_stride);
    *out += *value;
  }
}
}  // namespace

bool Program::cpu_transform_available() const {
  return arch_is_cpu(compile_config().arch);
}

std::size_t Program::cpu_transform_affine_ndarray(Ndarray *src,
                                                  Ndarray *dst,
                                                  int value_type,
                                                  double scale,
                                                  double bias) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native transform is only available on CPU backends.");
  TI_ERROR_IF(!src || !dst, "CPU native transform received a null ndarray.");
  TI_ERROR_IF(src->get_nelement() != dst->get_nelement(),
              "CPU native transform source and destination sizes differ.");
  TI_ERROR_IF(src->get_element_size() != dst->get_element_size(),
              "CPU native transform source and destination dtypes differ.");
  TI_ERROR_IF(value_type < 0 || value_type > 5,
              "CPU native transform received an unsupported value type.");
  const bool is_64bit = value_type == 3 || value_type == 4 || value_type == 5;
  TI_ERROR_IF(src->get_element_size() !=
                  (is_64bit ? sizeof(uint64_t) : sizeof(uint32_t)),
              "CPU native transform dtype does not match value type.");

  const std::size_t n = src->get_nelement();
  if (n == 0) {
    return 0;
  }
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int chunk_items = 32768;
  const int target_threads = static_cast<int>(
      std::min<std::size_t>((n + chunk_items - 1) / chunk_items,
                            static_cast<std::size_t>(max_threads)));
  const bool use_parallel = cpu_use_parallel_simple_loop(n, target_threads);

  const auto src_addr = get_ndarray_data_ptr_as_int(src);
  const auto dst_addr = get_ndarray_data_ptr_as_int(dst);
  TI_ERROR_IF(!src_addr || !dst_addr,
              "CPU native transform received a null data pointer.");
  switch (value_type) {
    case 0:
      cpu_transform_run_typed<uint32_t>(
          reinterpret_cast<const uint32_t *>(src_addr),
          reinterpret_cast<uint32_t *>(dst_addr), n,
          static_cast<uint32_t>(static_cast<int32_t>(scale)),
          static_cast<uint32_t>(static_cast<int32_t>(bias)), use_parallel,
          target_threads, max_threads);
      return 0;
    case 2:
      cpu_transform_run_typed<uint32_t>(
          reinterpret_cast<const uint32_t *>(src_addr),
          reinterpret_cast<uint32_t *>(dst_addr), n,
          static_cast<uint32_t>(scale), static_cast<uint32_t>(bias),
          use_parallel, target_threads, max_threads);
      return 0;
    case 1:
      cpu_transform_run_typed<float>(
          reinterpret_cast<const float *>(src_addr),
          reinterpret_cast<float *>(dst_addr), n, static_cast<float>(scale),
          static_cast<float>(bias), use_parallel, target_threads, max_threads);
      return 0;
    case 3:
      cpu_transform_run_typed<uint64_t>(
          reinterpret_cast<const uint64_t *>(src_addr),
          reinterpret_cast<uint64_t *>(dst_addr), n,
          static_cast<uint64_t>(scale), static_cast<uint64_t>(bias),
          use_parallel, target_threads, max_threads);
      return 0;
    case 4:
      cpu_transform_run_typed<uint64_t>(
          reinterpret_cast<const uint64_t *>(src_addr),
          reinterpret_cast<uint64_t *>(dst_addr), n,
          static_cast<uint64_t>(static_cast<int64_t>(scale)),
          static_cast<uint64_t>(static_cast<int64_t>(bias)), use_parallel,
          target_threads, max_threads);
      return 0;
    case 5:
      cpu_transform_run_typed<double>(
          reinterpret_cast<const double *>(src_addr),
          reinterpret_cast<double *>(dst_addr), n, scale, bias, use_parallel,
          target_threads, max_threads);
      return 0;
    default:
      TI_ERROR("CPU native transform received an unsupported value type.");
  }
  return 0;
}

std::size_t Program::cpu_transform_affine_member_ndarray(Ndarray *src,
                                                         Ndarray *dst,
                                                         int value_type,
                                                         std::size_t offset,
                                                         std::size_t stride,
                                                         double scale,
                                                         double bias) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native strided transform is only available on CPU "
              "backends.");
  check_transform_member_request("CPU native", src, dst, value_type, offset,
                                 stride);
  const std::size_t n = src->get_nelement();
  if (n == 0) {
    return 0;
  }
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int chunk_items = 32768;
  const int target_threads = static_cast<int>(
      std::min<std::size_t>((n + chunk_items - 1) / chunk_items,
                            static_cast<std::size_t>(max_threads)));
  const bool use_parallel = cpu_use_parallel_simple_loop(n, target_threads);

  const auto src_addr = get_ndarray_data_ptr_as_int(src);
  const auto dst_addr = get_ndarray_data_ptr_as_int(dst);
  TI_ERROR_IF(!src_addr || !dst_addr,
              "CPU native strided transform received a null data pointer.");
  const auto *src_bytes = reinterpret_cast<const uint8_t *>(src_addr);
  switch (value_type) {
    case 0:
      cpu_transform_run_strided_typed<uint32_t>(
          src_bytes, reinterpret_cast<uint32_t *>(dst_addr), n, offset, stride,
          static_cast<uint32_t>(static_cast<int32_t>(scale)),
          static_cast<uint32_t>(static_cast<int32_t>(bias)), use_parallel,
          target_threads, max_threads);
      return 0;
    case 2:
      cpu_transform_run_strided_typed<uint32_t>(
          src_bytes, reinterpret_cast<uint32_t *>(dst_addr), n, offset, stride,
          static_cast<uint32_t>(scale), static_cast<uint32_t>(bias),
          use_parallel, target_threads, max_threads);
      return 0;
    case 1:
      cpu_transform_run_strided_typed<float>(
          src_bytes, reinterpret_cast<float *>(dst_addr), n, offset, stride,
          static_cast<float>(scale), static_cast<float>(bias), use_parallel,
          target_threads, max_threads);
      return 0;
    case 3:
      cpu_transform_run_strided_typed<uint64_t>(
          src_bytes, reinterpret_cast<uint64_t *>(dst_addr), n, offset, stride,
          static_cast<uint64_t>(scale), static_cast<uint64_t>(bias),
          use_parallel, target_threads, max_threads);
      return 0;
    case 4:
      cpu_transform_run_strided_typed<uint64_t>(
          src_bytes, reinterpret_cast<uint64_t *>(dst_addr), n, offset, stride,
          static_cast<uint64_t>(static_cast<int64_t>(scale)),
          static_cast<uint64_t>(static_cast<int64_t>(bias)), use_parallel,
          target_threads, max_threads);
      return 0;
    case 5:
      cpu_transform_run_strided_typed<double>(
          src_bytes, reinterpret_cast<double *>(dst_addr), n, offset, stride,
          scale, bias, use_parallel, target_threads, max_threads);
      return 0;
    default:
      TI_ERROR("CPU native strided transform received an unsupported value "
               "type.");
  }
  return 0;
}

std::size_t Program::cpu_transform_affine_strided_ndarray(
    Ndarray *src,
    Ndarray *dst,
    int value_type,
    std::size_t src_offset,
    std::size_t src_stride,
    std::size_t dst_offset,
    std::size_t dst_stride,
    double scale,
    double bias) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native strided transform is only available on CPU "
              "backends.");
  check_transform_strided_request("CPU native", src, dst, value_type,
                                  src_offset, src_stride, dst_offset,
                                  dst_stride);
  const std::size_t n = src->get_nelement();
  if (n == 0) {
    return 0;
  }
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int chunk_items = 32768;
  const int target_threads = static_cast<int>(
      std::min<std::size_t>((n + chunk_items - 1) / chunk_items,
                            static_cast<std::size_t>(max_threads)));
  const bool use_parallel = cpu_use_parallel_simple_loop(n, target_threads);

  const auto src_addr = get_ndarray_data_ptr_as_int(src);
  const auto dst_addr = get_ndarray_data_ptr_as_int(dst);
  TI_ERROR_IF(!src_addr || !dst_addr,
              "CPU native strided transform received a null data pointer.");
  const auto *src_bytes = reinterpret_cast<const uint8_t *>(src_addr);
  auto *dst_bytes = reinterpret_cast<uint8_t *>(dst_addr);
  switch (value_type) {
    case 0:
      cpu_transform_run_strided_to_strided_typed<uint32_t>(
          src_bytes, dst_bytes, n, src_offset, src_stride, dst_offset,
          dst_stride, static_cast<uint32_t>(static_cast<int32_t>(scale)),
          static_cast<uint32_t>(static_cast<int32_t>(bias)), use_parallel,
          target_threads, max_threads);
      return 0;
    case 2:
      cpu_transform_run_strided_to_strided_typed<uint32_t>(
          src_bytes, dst_bytes, n, src_offset, src_stride, dst_offset,
          dst_stride, static_cast<uint32_t>(scale), static_cast<uint32_t>(bias),
          use_parallel, target_threads, max_threads);
      return 0;
    case 1:
      cpu_transform_run_strided_to_strided_typed<float>(
          src_bytes, dst_bytes, n, src_offset, src_stride, dst_offset,
          dst_stride, static_cast<float>(scale), static_cast<float>(bias),
          use_parallel, target_threads, max_threads);
      return 0;
    case 3:
      cpu_transform_run_strided_to_strided_typed<uint64_t>(
          src_bytes, dst_bytes, n, src_offset, src_stride, dst_offset,
          dst_stride, static_cast<uint64_t>(scale), static_cast<uint64_t>(bias),
          use_parallel, target_threads, max_threads);
      return 0;
    case 4:
      cpu_transform_run_strided_to_strided_typed<uint64_t>(
          src_bytes, dst_bytes, n, src_offset, src_stride, dst_offset,
          dst_stride, static_cast<uint64_t>(static_cast<int64_t>(scale)),
          static_cast<uint64_t>(static_cast<int64_t>(bias)), use_parallel,
          target_threads, max_threads);
      return 0;
    case 5:
      cpu_transform_run_strided_to_strided_typed<double>(
          src_bytes, dst_bytes, n, src_offset, src_stride, dst_offset,
          dst_stride, scale, bias, use_parallel, target_threads, max_threads);
      return 0;
    default:
      TI_ERROR("CPU native strided transform received an unsupported value "
               "type.");
  }
  return 0;
}

std::size_t Program::cpu_transform_affine_packed_strided_ndarray(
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
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native packed strided transform is only available on CPU "
              "backends.");
  check_transform_packed_strided_request("CPU native", src, dst, value_type,
                                         lane_count, src_offset, src_stride,
                                         dst_offset, dst_stride);
  const std::size_t n = src->get_nelement();
  if (n == 0) {
    return 0;
  }
  const std::size_t total =
      n * static_cast<std::size_t>(std::max(1, lane_count));
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int target_threads = cpu::transform_partitions(total, max_threads, true);
  const bool use_parallel = target_threads > 1;

  const auto src_addr = get_ndarray_data_ptr_as_int(src);
  const auto dst_addr = get_ndarray_data_ptr_as_int(dst);
  TI_ERROR_IF(!src_addr || !dst_addr,
              "CPU native packed strided transform received a null data "
              "pointer.");
  const auto *src_bytes = reinterpret_cast<const uint8_t *>(src_addr);
  auto *dst_bytes = reinterpret_cast<uint8_t *>(dst_addr);
  switch (value_type) {
    case 0:
      cpu_transform_run_packed_strided_to_strided_typed<uint32_t>(
          src_bytes, dst_bytes, n, lane_count, src_offset, src_stride,
          dst_offset, dst_stride,
          static_cast<uint32_t>(static_cast<int32_t>(scale)),
          static_cast<uint32_t>(static_cast<int32_t>(bias)), use_parallel,
          target_threads, max_threads);
      return 0;
    case 2:
      cpu_transform_run_packed_strided_to_strided_typed<uint32_t>(
          src_bytes, dst_bytes, n, lane_count, src_offset, src_stride,
          dst_offset, dst_stride, static_cast<uint32_t>(scale),
          static_cast<uint32_t>(bias), use_parallel, target_threads,
          max_threads);
      return 0;
    case 1:
      cpu_transform_run_packed_strided_to_strided_typed<float>(
          src_bytes, dst_bytes, n, lane_count, src_offset, src_stride,
          dst_offset, dst_stride, static_cast<float>(scale),
          static_cast<float>(bias), use_parallel, target_threads, max_threads);
      return 0;
    case 3:
      cpu_transform_run_packed_strided_to_strided_typed<uint64_t>(
          src_bytes, dst_bytes, n, lane_count, src_offset, src_stride,
          dst_offset, dst_stride, static_cast<uint64_t>(scale),
          static_cast<uint64_t>(bias), use_parallel, target_threads,
          max_threads);
      return 0;
    case 4:
      cpu_transform_run_packed_strided_to_strided_typed<uint64_t>(
          src_bytes, dst_bytes, n, lane_count, src_offset, src_stride,
          dst_offset, dst_stride,
          static_cast<uint64_t>(static_cast<int64_t>(scale)),
          static_cast<uint64_t>(static_cast<int64_t>(bias)), use_parallel,
          target_threads, max_threads);
      return 0;
    case 5:
      cpu_transform_run_packed_strided_to_strided_typed<double>(
          src_bytes, dst_bytes, n, lane_count, src_offset, src_stride,
          dst_offset, dst_stride, scale, bias, use_parallel, target_threads,
          max_threads);
      return 0;
    default:
      TI_ERROR("CPU native packed strided transform received an unsupported "
               "value type.");
  }
  return 0;
}

std::size_t Program::cpu_transform_affine_dense_field(SNode *src,
                                                      SNode *dst,
                                                      int value_type,
                                                      std::size_t n,
                                                      double scale,
                                                      double bias) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native dense field transform is only available on CPU "
              "backends.");
  if (n == 0) {
    return 0;
  }
  std::size_t src_stride = 0;
  std::size_t dst_stride = 0;
  const auto *src_ptr = map_cpu_dense_field(
      this, src, value_type, n, "CPU native dense field transform",
      &src_stride);
  auto *dst_ptr = map_cpu_dense_field(
      this, dst, value_type, n, "CPU native dense field transform",
      &dst_stride);
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int chunk_items = 32768;
  const int target_threads = static_cast<int>(
      std::min<std::size_t>((n + chunk_items - 1) / chunk_items,
                            static_cast<std::size_t>(max_threads)));
  const bool use_parallel = cpu_use_parallel_simple_loop(n, target_threads);
  switch (value_type) {
    case 0:
      if (src_stride == sizeof(uint32_t) && dst_stride == sizeof(uint32_t)) {
        cpu_transform_run_typed<uint32_t>(
            reinterpret_cast<const uint32_t *>(src_ptr),
            reinterpret_cast<uint32_t *>(dst_ptr), n,
            static_cast<uint32_t>(static_cast<int32_t>(scale)),
            static_cast<uint32_t>(static_cast<int32_t>(bias)), use_parallel,
            target_threads, max_threads);
        return 0;
      }
      cpu_transform_run_strided_to_strided_typed<uint32_t>(
          src_ptr, dst_ptr, n, 0, src_stride, 0, dst_stride,
          static_cast<uint32_t>(static_cast<int32_t>(scale)),
          static_cast<uint32_t>(static_cast<int32_t>(bias)), use_parallel,
          target_threads, max_threads);
      return 0;
    case 2:
      if (src_stride == sizeof(uint32_t) && dst_stride == sizeof(uint32_t)) {
        cpu_transform_run_typed<uint32_t>(
            reinterpret_cast<const uint32_t *>(src_ptr),
            reinterpret_cast<uint32_t *>(dst_ptr), n,
            static_cast<uint32_t>(scale), static_cast<uint32_t>(bias),
            use_parallel, target_threads, max_threads);
        return 0;
      }
      cpu_transform_run_strided_to_strided_typed<uint32_t>(
          src_ptr, dst_ptr, n, 0, src_stride, 0, dst_stride,
          static_cast<uint32_t>(scale), static_cast<uint32_t>(bias),
          use_parallel, target_threads, max_threads);
      return 0;
    case 1:
      if (src_stride == sizeof(float) && dst_stride == sizeof(float)) {
        cpu_transform_run_typed<float>(
            reinterpret_cast<const float *>(src_ptr),
            reinterpret_cast<float *>(dst_ptr), n, static_cast<float>(scale),
            static_cast<float>(bias), use_parallel, target_threads,
            max_threads);
        return 0;
      }
      cpu_transform_run_strided_to_strided_typed<float>(
          src_ptr, dst_ptr, n, 0, src_stride, 0, dst_stride,
          static_cast<float>(scale), static_cast<float>(bias), use_parallel,
          target_threads, max_threads);
      return 0;
    case 3:
      if (src_stride == sizeof(uint64_t) && dst_stride == sizeof(uint64_t)) {
        cpu_transform_run_typed<uint64_t>(
            reinterpret_cast<const uint64_t *>(src_ptr),
            reinterpret_cast<uint64_t *>(dst_ptr), n,
            static_cast<uint64_t>(scale), static_cast<uint64_t>(bias),
            use_parallel, target_threads, max_threads);
        return 0;
      }
      cpu_transform_run_strided_to_strided_typed<uint64_t>(
          src_ptr, dst_ptr, n, 0, src_stride, 0, dst_stride,
          static_cast<uint64_t>(scale), static_cast<uint64_t>(bias),
          use_parallel, target_threads, max_threads);
      return 0;
    case 4:
      if (src_stride == sizeof(uint64_t) && dst_stride == sizeof(uint64_t)) {
        cpu_transform_run_typed<uint64_t>(
            reinterpret_cast<const uint64_t *>(src_ptr),
            reinterpret_cast<uint64_t *>(dst_ptr), n,
            static_cast<uint64_t>(static_cast<int64_t>(scale)),
            static_cast<uint64_t>(static_cast<int64_t>(bias)), use_parallel,
            target_threads, max_threads);
        return 0;
      }
      cpu_transform_run_strided_to_strided_typed<uint64_t>(
          src_ptr, dst_ptr, n, 0, src_stride, 0, dst_stride,
          static_cast<uint64_t>(static_cast<int64_t>(scale)),
          static_cast<uint64_t>(static_cast<int64_t>(bias)), use_parallel,
          target_threads, max_threads);
      return 0;
    case 5:
      if (src_stride == sizeof(double) && dst_stride == sizeof(double)) {
        cpu_transform_run_typed<double>(
            reinterpret_cast<const double *>(src_ptr),
            reinterpret_cast<double *>(dst_ptr), n, scale, bias, use_parallel,
            target_threads, max_threads);
        return 0;
      }
      cpu_transform_run_strided_to_strided_typed<double>(
          src_ptr, dst_ptr, n, 0, src_stride, 0, dst_stride, scale, bias,
          use_parallel, target_threads, max_threads);
      return 0;
    default:
      TI_ERROR("CPU native dense field transform received an unsupported "
               "value type.");
  }
  return 0;
}

std::size_t Program::cpu_transform_workspace_bytes() const {
  return 0;
}

bool Program::cpu_add_merge_available() const {
  return arch_is_cpu(compile_config().arch);
}

std::size_t Program::cpu_add_merge_ndarray(Ndarray *src,
                                           Ndarray *dst,
                                           int value_type) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native add-merge is only available on CPU backends.");
  TI_ERROR_IF(!src || !dst, "CPU add-merge received a null ndarray.");
  TI_ERROR_IF(src->get_nelement() != dst->get_nelement(),
              "CPU add-merge source and destination sizes differ.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CPU add-merge received an unsupported value type.");
  const std::size_t src_element_size = src->get_element_size();
  const std::size_t dst_element_size = dst->get_element_size();
  TI_ERROR_IF(src_element_size != dst_element_size ||
                  src_element_size < value_size ||
                  src_element_size % value_size != 0,
              "CPU add-merge payload does not match value type.");
  const std::size_t n = src->get_nelement() * (src_element_size / value_size);
  if (n == 0) {
    return 0;
  }
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int chunk_items = 32768;
  const int target_threads = static_cast<int>(
      std::min<std::size_t>((n + chunk_items - 1) / chunk_items,
                            static_cast<std::size_t>(max_threads)));
  const bool use_parallel = cpu_use_parallel_simple_loop(n, target_threads);
  const auto src_addr = get_ndarray_data_ptr_as_int(src);
  const auto dst_addr = get_ndarray_data_ptr_as_int(dst);
  TI_ERROR_IF(!src_addr || !dst_addr,
              "CPU add-merge received a null data pointer.");
  switch (value_type) {
    case 0:
      cpu_add_merge_run_typed(
          reinterpret_cast<const int32_t *>(src_addr),
          reinterpret_cast<int32_t *>(dst_addr), n, use_parallel,
          target_threads, max_threads);
      return 0;
    case 1:
      cpu_add_merge_run_typed(reinterpret_cast<const float *>(src_addr),
                              reinterpret_cast<float *>(dst_addr), n,
                              use_parallel, target_threads, max_threads);
      return 0;
    case 2:
      cpu_add_merge_run_typed(
          reinterpret_cast<const uint32_t *>(src_addr),
          reinterpret_cast<uint32_t *>(dst_addr), n, use_parallel,
          target_threads, max_threads);
      return 0;
    case 3:
      cpu_add_merge_run_typed(
          reinterpret_cast<const uint64_t *>(src_addr),
          reinterpret_cast<uint64_t *>(dst_addr), n, use_parallel,
          target_threads, max_threads);
      return 0;
    case 4:
      cpu_add_merge_run_typed(
          reinterpret_cast<const int64_t *>(src_addr),
          reinterpret_cast<int64_t *>(dst_addr), n, use_parallel,
          target_threads, max_threads);
      return 0;
    case 5:
      cpu_add_merge_run_typed(reinterpret_cast<const double *>(src_addr),
                              reinterpret_cast<double *>(dst_addr), n,
                              use_parallel, target_threads, max_threads);
      return 0;
    default:
      TI_ERROR("CPU add-merge received an unsupported value type.");
  }
  return 0;
}

std::size_t Program::cpu_add_scaled_ndarray(Ndarray *src,
                                            Ndarray *dst,
                                            int value_type,
                                            double scale) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native scaled-add is only available on CPU backends.");
  TI_ERROR_IF(!src || !dst, "CPU scaled-add received a null ndarray.");
  TI_ERROR_IF(src->shape.size() != 1 || dst->shape.size() != 1 ||
                  src->get_nelement() != dst->get_nelement(),
              "CPU scaled-add expects matching 1D ndarrays.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CPU scaled-add received an unsupported value type.");
  const std::size_t src_element_size = src->get_element_size();
  const std::size_t dst_element_size = dst->get_element_size();
  TI_ERROR_IF(src_element_size != dst_element_size ||
                  src_element_size < value_size ||
                  src_element_size % value_size != 0,
              "CPU scaled-add payload does not match value type.");
  const std::size_t n = src->get_nelement() * (src_element_size / value_size);
  if (n == 0) {
    return 0;
  }
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int chunk_items = 32768;
  const int target_threads = static_cast<int>(
      std::min<std::size_t>((n + chunk_items - 1) / chunk_items,
                            static_cast<std::size_t>(max_threads)));
  const bool use_parallel = cpu_use_parallel_simple_loop(n, target_threads);
  const auto src_addr = get_ndarray_data_ptr_as_int(src);
  const auto dst_addr = get_ndarray_data_ptr_as_int(dst);
  TI_ERROR_IF(!src_addr || !dst_addr,
              "CPU scaled-add received a null data pointer.");
  switch (value_type) {
    case 1:
      cpu_add_scaled_run_typed(reinterpret_cast<const float *>(src_addr),
                               reinterpret_cast<float *>(dst_addr), n,
                               static_cast<float>(scale), use_parallel,
                               target_threads, max_threads);
      return 0;
    case 5:
      cpu_add_scaled_run_typed(reinterpret_cast<const double *>(src_addr),
                               reinterpret_cast<double *>(dst_addr), n, scale,
                               use_parallel, target_threads, max_threads);
      return 0;
    default:
      TI_ERROR("CPU scaled-add is supported only for f32/f64 gradients.");
  }
  return 0;
}

std::size_t Program::cpu_add_scalar_ndarray_to_ndarray(Ndarray *src,
                                                       Ndarray *dst,
                                                       int value_type,
                                                       double scale) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native scalar-to-ndarray add is only available on CPU "
              "backends.");
  TI_ERROR_IF(!src || !dst,
              "CPU scalar-to-ndarray add received a null ndarray.");
  TI_ERROR_IF(src->shape.size() != 1 || dst->shape.size() != 1 ||
                  src->get_nelement() < 1,
              "CPU scalar-to-ndarray add expects 1D source and destination "
              "ndarrays with at least one source element.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CPU scalar-to-ndarray add received an unsupported value type.");
  TI_ERROR_IF(src->get_element_size() != value_size ||
                  dst->get_element_size() != value_size,
              "CPU scalar-to-ndarray add dtype does not match value type.");
  const std::size_t n = dst->get_nelement();
  if (n == 0) {
    return 0;
  }
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int chunk_items = 32768;
  const int target_threads = static_cast<int>(
      std::min<std::size_t>((n + chunk_items - 1) / chunk_items,
                            static_cast<std::size_t>(max_threads)));
  const bool use_parallel = cpu_use_parallel_simple_loop(n, target_threads);
  const auto src_addr = get_ndarray_data_ptr_as_int(src);
  const auto dst_addr = get_ndarray_data_ptr_as_int(dst);
  TI_ERROR_IF(!src_addr || !dst_addr,
              "CPU scalar-to-ndarray add received a null data pointer.");
  const auto *src_ptr = reinterpret_cast<const uint8_t *>(src_addr);
  auto *dst_ptr = reinterpret_cast<uint8_t *>(dst_addr);
  switch (value_type) {
    case 1:
      cpu_add_scaled_run_strided_to_strided_typed<float>(
          src_ptr, dst_ptr, n, 0, 0, 0, value_size,
          static_cast<float>(scale), use_parallel, target_threads,
          max_threads);
      return 0;
    case 5:
      cpu_add_scaled_run_strided_to_strided_typed<double>(
          src_ptr, dst_ptr, n, 0, 0, 0, value_size, scale, use_parallel,
          target_threads, max_threads);
      return 0;
    default:
      TI_ERROR(
          "CPU scalar-to-ndarray add is supported only for f32/f64 gradients.");
  }
  return 0;
}

std::size_t Program::cpu_add_merge_strided_ndarray(Ndarray *src,
                                                   Ndarray *dst,
                                                   int value_type,
                                                   std::size_t src_offset,
                                                   std::size_t src_stride,
                                                   std::size_t dst_offset,
                                                   std::size_t dst_stride) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native strided add-merge is only available on CPU "
              "backends.");
  check_add_merge_strided_request("CPU native", src, dst, value_type,
                                  src_offset, src_stride, dst_offset,
                                  dst_stride);
  const std::size_t n = src->get_nelement();
  if (n == 0) {
    return 0;
  }
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int chunk_items = 32768;
  const int target_threads = static_cast<int>(
      std::min<std::size_t>((n + chunk_items - 1) / chunk_items,
                            static_cast<std::size_t>(max_threads)));
  const bool use_parallel = cpu_use_parallel_simple_loop(n, target_threads);
  const auto src_addr = get_ndarray_data_ptr_as_int(src);
  const auto dst_addr = get_ndarray_data_ptr_as_int(dst);
  TI_ERROR_IF(!src_addr || !dst_addr,
              "CPU strided add-merge received a null data pointer.");
  const auto *src_ptr = reinterpret_cast<const uint8_t *>(src_addr);
  auto *dst_ptr = reinterpret_cast<uint8_t *>(dst_addr);
  switch (value_type) {
    case 0:
      cpu_add_merge_run_strided_to_strided_typed<int32_t>(
          src_ptr, dst_ptr, n, src_offset, src_stride, dst_offset, dst_stride,
          use_parallel, target_threads, max_threads);
      return 0;
    case 1:
      cpu_add_merge_run_strided_to_strided_typed<float>(
          src_ptr, dst_ptr, n, src_offset, src_stride, dst_offset, dst_stride,
          use_parallel, target_threads, max_threads);
      return 0;
    case 2:
      cpu_add_merge_run_strided_to_strided_typed<uint32_t>(
          src_ptr, dst_ptr, n, src_offset, src_stride, dst_offset, dst_stride,
          use_parallel, target_threads, max_threads);
      return 0;
    case 3:
      cpu_add_merge_run_strided_to_strided_typed<uint64_t>(
          src_ptr, dst_ptr, n, src_offset, src_stride, dst_offset, dst_stride,
          use_parallel, target_threads, max_threads);
      return 0;
    case 4:
      cpu_add_merge_run_strided_to_strided_typed<int64_t>(
          src_ptr, dst_ptr, n, src_offset, src_stride, dst_offset, dst_stride,
          use_parallel, target_threads, max_threads);
      return 0;
    case 5:
      cpu_add_merge_run_strided_to_strided_typed<double>(
          src_ptr, dst_ptr, n, src_offset, src_stride, dst_offset, dst_stride,
          use_parallel, target_threads, max_threads);
      return 0;
    default:
      TI_ERROR("CPU strided add-merge received an unsupported value type.");
  }
  return 0;
}

std::size_t Program::cpu_add_merge_dense_field(Ndarray *src,
                                               SNode *dst,
                                               int value_type,
                                               std::size_t n) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native dense field add-merge is only available on CPU "
              "backends.");
  TI_ERROR_IF(!src || !dst,
              "CPU dense field add-merge received a null input.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CPU dense field add-merge received an unsupported value type.");
  TI_ERROR_IF(src->shape.size() != 1 || src->get_nelement() != n ||
                  src->get_element_size() != value_size,
              "CPU dense field add-merge source shape or dtype mismatch.");
  if (n == 0) {
    return 0;
  }
  std::size_t dst_stride = 0;
  auto *dst_ptr = map_cpu_dense_field(this, dst, value_type, n,
                                      "CPU native dense field add-merge",
                                      &dst_stride);
  const auto src_addr = get_ndarray_data_ptr_as_int(src);
  TI_ERROR_IF(!src_addr,
              "CPU dense field add-merge received a null source pointer.");
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int chunk_items = 32768;
  const int target_threads = static_cast<int>(
      std::min<std::size_t>((n + chunk_items - 1) / chunk_items,
                            static_cast<std::size_t>(max_threads)));
  const bool use_parallel = cpu_use_parallel_simple_loop(n, target_threads);
  const auto *src_ptr = reinterpret_cast<const uint8_t *>(src_addr);
  switch (value_type) {
    case 0:
      cpu_add_merge_run_strided_to_strided_typed<int32_t>(
          src_ptr, dst_ptr, n, 0, value_size, 0, dst_stride, use_parallel,
          target_threads, max_threads);
      return 0;
    case 1:
      cpu_add_merge_run_strided_to_strided_typed<float>(
          src_ptr, dst_ptr, n, 0, value_size, 0, dst_stride, use_parallel,
          target_threads, max_threads);
      return 0;
    case 2:
      cpu_add_merge_run_strided_to_strided_typed<uint32_t>(
          src_ptr, dst_ptr, n, 0, value_size, 0, dst_stride, use_parallel,
          target_threads, max_threads);
      return 0;
    case 3:
      cpu_add_merge_run_strided_to_strided_typed<uint64_t>(
          src_ptr, dst_ptr, n, 0, value_size, 0, dst_stride, use_parallel,
          target_threads, max_threads);
      return 0;
    case 4:
      cpu_add_merge_run_strided_to_strided_typed<int64_t>(
          src_ptr, dst_ptr, n, 0, value_size, 0, dst_stride, use_parallel,
          target_threads, max_threads);
      return 0;
    case 5:
      cpu_add_merge_run_strided_to_strided_typed<double>(
          src_ptr, dst_ptr, n, 0, value_size, 0, dst_stride, use_parallel,
          target_threads, max_threads);
      return 0;
    default:
      TI_ERROR("CPU dense field add-merge received an unsupported value type.");
  }
  return 0;
}

std::size_t Program::add_merge_dense_field_packed(SNode *src,
                                                  SNode *dst,
                                                  int value_type,
                                                  std::size_t n,
                                                  int lane_count) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  const Arch arch = compile_config().arch;
  TI_ERROR_IF(!native_dense_field_bulk_arch(arch),
              "Native packed dense field add-merge is only available on CPU, "
              "CUDA, and Vulkan backends.");
  TI_ERROR_IF(!src || !dst,
              "Native packed dense field add-merge received a null field.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "Native packed dense field add-merge received an unsupported "
              "value type.");
  const std::size_t scalar_items = dense_field_packed_scalar_items(
      n, lane_count, "Native packed dense field add-merge");
  if (n == 0) {
    return 0;
  }
  check_dense_field_packed_stride(this, src, value_type, lane_count,
                                  "Native packed dense field add-merge");
  check_dense_field_packed_stride(this, dst, value_type, lane_count,
                                  "Native packed dense field add-merge");

  if (arch == Arch::vulkan) {
    return vulkan_add_merge_dense_field_packed(src, dst, value_type, n,
                                               lane_count);
  }

  if (arch == Arch::cuda) {
#ifdef TI_WITH_CUDA
    TI_ERROR_IF(
        scalar_items >
            static_cast<std::size_t>(std::numeric_limits<int>::max()),
        "CUDA packed dense field add-merge currently supports at most INT_MAX "
        "scalar items.");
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
                            "CUDA packed dense field add-merge");
    void *dst_raw = raw_ptr(get_dense_field_device_ptr(dst),
                            "CUDA packed dense field add-merge");
    void *stream = nullptr;
    return cuda::driver_add_strided(
        src_raw, dst_raw, static_cast<int>(scalar_items),
        static_cast<cuda::CudaTransformValueType>(value_type), 0, value_size, 0,
        value_size, stream);
#else
    TI_ERROR("CUDA packed dense field add-merge requires TI_WITH_CUDA=ON.");
#endif
  }

  const auto *src_ptr =
      map_cpu_dense_field_packed(this, src, value_type, n, lane_count,
                                 "CPU native packed dense field add-merge");
  auto *dst_ptr =
      map_cpu_dense_field_packed(this, dst, value_type, n, lane_count,
                                 "CPU native packed dense field add-merge");
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int chunk_items = 32768;
  const int target_threads = static_cast<int>(
      std::min<std::size_t>((scalar_items + chunk_items - 1) / chunk_items,
                            static_cast<std::size_t>(max_threads)));
  const bool use_parallel =
      cpu_use_parallel_simple_loop(scalar_items, target_threads);
  switch (value_type) {
    case 0:
      cpu_add_merge_run_strided_to_strided_typed<int32_t>(
          src_ptr, dst_ptr, scalar_items, 0, value_size, 0, value_size,
          use_parallel, target_threads, max_threads);
      return 0;
    case 1:
      cpu_add_merge_run_strided_to_strided_typed<float>(
          src_ptr, dst_ptr, scalar_items, 0, value_size, 0, value_size,
          use_parallel, target_threads, max_threads);
      return 0;
    case 2:
      cpu_add_merge_run_strided_to_strided_typed<uint32_t>(
          src_ptr, dst_ptr, scalar_items, 0, value_size, 0, value_size,
          use_parallel, target_threads, max_threads);
      return 0;
    case 3:
      cpu_add_merge_run_strided_to_strided_typed<uint64_t>(
          src_ptr, dst_ptr, scalar_items, 0, value_size, 0, value_size,
          use_parallel, target_threads, max_threads);
      return 0;
    case 4:
      cpu_add_merge_run_strided_to_strided_typed<int64_t>(
          src_ptr, dst_ptr, scalar_items, 0, value_size, 0, value_size,
          use_parallel, target_threads, max_threads);
      return 0;
    case 5:
      cpu_add_merge_run_strided_to_strided_typed<double>(
          src_ptr, dst_ptr, scalar_items, 0, value_size, 0, value_size,
          use_parallel, target_threads, max_threads);
      return 0;
    default:
      TI_ERROR(
          "CPU packed dense field add-merge received an unsupported value "
          "type.");
  }
  return 0;
}

std::size_t Program::cpu_add_scaled_dense_field(SNode *src,
                                                SNode *dst,
                                                int value_type,
                                                std::size_t n,
                                                double scale) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native dense field scaled-add is only available on CPU "
              "backends.");
  TI_ERROR_IF(!src || !dst,
              "CPU dense field scaled-add received a null field.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CPU dense field scaled-add received an unsupported value type.");
  if (n == 0) {
    return 0;
  }
  std::size_t src_stride = 0;
  std::size_t dst_stride = 0;
  const auto *src_ptr = map_cpu_dense_field(
      this, src, value_type, n, "CPU native dense field scaled-add",
      &src_stride);
  auto *dst_ptr = map_cpu_dense_field(
      this, dst, value_type, n, "CPU native dense field scaled-add",
      &dst_stride);
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int chunk_items = 32768;
  const int target_threads = static_cast<int>(
      std::min<std::size_t>((n + chunk_items - 1) / chunk_items,
                            static_cast<std::size_t>(max_threads)));
  const bool use_parallel = cpu_use_parallel_simple_loop(n, target_threads);
  switch (value_type) {
    case 1:
      cpu_add_scaled_run_strided_to_strided_typed<float>(
          src_ptr, dst_ptr, n, 0, src_stride, 0, dst_stride,
          static_cast<float>(scale), use_parallel, target_threads,
          max_threads);
      return 0;
    case 5:
      cpu_add_scaled_run_strided_to_strided_typed<double>(
          src_ptr, dst_ptr, n, 0, src_stride, 0, dst_stride, scale,
          use_parallel, target_threads, max_threads);
      return 0;
    default:
      TI_ERROR(
          "CPU dense field scaled-add is supported only for f32/f64 gradients.");
  }
  return 0;
}

std::size_t Program::cpu_add_scalar_field_to_dense_field(SNode *src,
                                                         SNode *dst,
                                                         int value_type,
                                                         std::size_t n) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native scalar-to-dense add is only available on CPU "
              "backends.");
  TI_ERROR_IF(!src || !dst,
              "CPU scalar-to-dense add received a null field.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "CPU scalar-to-dense add received an unsupported value type.");
  if (n == 0) {
    return 0;
  }
  auto *src_ptr = map_cpu_dense_field(this, src, value_type, 1,
                                      "CPU native scalar-to-dense add", nullptr);
  std::size_t dst_stride = 0;
  auto *dst_ptr = map_cpu_dense_field(this, dst, value_type, n,
                                      "CPU native scalar-to-dense add",
                                      &dst_stride);
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int chunk_items = 32768;
  const int target_threads = static_cast<int>(
      std::min<std::size_t>((n + chunk_items - 1) / chunk_items,
                            static_cast<std::size_t>(max_threads)));
  const bool use_parallel = cpu_use_parallel_simple_loop(n, target_threads);
  switch (value_type) {
    case 0:
      cpu_add_merge_run_strided_to_strided_typed<int32_t>(
          src_ptr, dst_ptr, n, 0, 0, 0, dst_stride, use_parallel,
          target_threads, max_threads);
      return 0;
    case 1:
      cpu_add_merge_run_strided_to_strided_typed<float>(
          src_ptr, dst_ptr, n, 0, 0, 0, dst_stride, use_parallel,
          target_threads, max_threads);
      return 0;
    case 2:
      cpu_add_merge_run_strided_to_strided_typed<uint32_t>(
          src_ptr, dst_ptr, n, 0, 0, 0, dst_stride, use_parallel,
          target_threads, max_threads);
      return 0;
    case 3:
      cpu_add_merge_run_strided_to_strided_typed<uint64_t>(
          src_ptr, dst_ptr, n, 0, 0, 0, dst_stride, use_parallel,
          target_threads, max_threads);
      return 0;
    case 4:
      cpu_add_merge_run_strided_to_strided_typed<int64_t>(
          src_ptr, dst_ptr, n, 0, 0, 0, dst_stride, use_parallel,
          target_threads, max_threads);
      return 0;
    case 5:
      cpu_add_merge_run_strided_to_strided_typed<double>(
          src_ptr, dst_ptr, n, 0, 0, 0, dst_stride, use_parallel,
          target_threads, max_threads);
      return 0;
    default:
      TI_ERROR("CPU scalar-to-dense add received an unsupported value type.");
  }
  return 0;
}

}  // namespace taichi::lang
