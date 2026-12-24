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
struct CpuCompactCountTaskContext {
  const uint8_t *flags{nullptr};
  std::size_t flags_stride{sizeof(int32_t)};
  std::size_t *counts{nullptr};
  std::size_t n{0};
  int num_threads{1};
};

template <typename T>
struct CpuCompactScatterTaskContext {
  const uint8_t *values{nullptr};
  std::size_t values_stride{sizeof(T)};
  const uint8_t *flags{nullptr};
  std::size_t flags_stride{sizeof(int32_t)};
  uint8_t *output{nullptr};
  std::size_t output_stride{sizeof(T)};
  const std::size_t *offsets{nullptr};
  std::size_t n{0};
  int num_threads{1};
};

void cpu_compact_count_task(void *raw_ctx, int /*thread_id*/, int task_id) {
  auto *ctx = static_cast<CpuCompactCountTaskContext *>(raw_ctx);
  const int tid = task_id;
  const std::size_t begin =
      ctx->n * static_cast<std::size_t>(tid) /
      static_cast<std::size_t>(ctx->num_threads);
  const std::size_t end =
      ctx->n * static_cast<std::size_t>(tid + 1) /
      static_cast<std::size_t>(ctx->num_threads);
  std::size_t count = 0;
  for (std::size_t i = begin; i < end; ++i) {
    const int32_t flag =
        *reinterpret_cast<const int32_t *>(ctx->flags + i * ctx->flags_stride);
    count += flag != 0;
  }
  ctx->counts[tid] = count;
}

template <typename T>
void cpu_compact_scatter_task(void *raw_ctx, int /*thread_id*/, int task_id) {
  auto *ctx = static_cast<CpuCompactScatterTaskContext<T> *>(raw_ctx);
  const int tid = task_id;
  const std::size_t begin =
      ctx->n * static_cast<std::size_t>(tid) /
      static_cast<std::size_t>(ctx->num_threads);
  const std::size_t end =
      ctx->n * static_cast<std::size_t>(tid + 1) /
      static_cast<std::size_t>(ctx->num_threads);
  std::size_t written = ctx->offsets[tid];
  if (ctx->values_stride == sizeof(T) &&
      ctx->flags_stride == sizeof(int32_t) &&
      ctx->output_stride == sizeof(T)) {
    const auto *values = reinterpret_cast<const T *>(ctx->values);
    const auto *flags = reinterpret_cast<const int32_t *>(ctx->flags);
    auto *output = reinterpret_cast<T *>(ctx->output);
    for (std::size_t i = begin; i < end; ++i) {
      if (flags[i] != 0) {
        output[written++] = values[i];
      }
    }
    return;
  }
  for (std::size_t i = begin; i < end; ++i) {
    const int32_t flag =
        *reinterpret_cast<const int32_t *>(ctx->flags + i * ctx->flags_stride);
    if (flag != 0) {
      *reinterpret_cast<T *>(ctx->output + written * ctx->output_stride) =
          *reinterpret_cast<const T *>(ctx->values + i * ctx->values_stride);
      written++;
    }
  }
}

template <typename T>
std::size_t cpu_compact_dense_field_typed(const uint8_t *values_ptr,
                                          std::size_t values_stride,
                                          const uint8_t *flags_ptr,
                                          std::size_t flags_stride,
                                          uint8_t *output_ptr,
                                          std::size_t output_stride,
                                          std::size_t n,
                                          int max_threads,
                                          int target_threads,
                                          bool use_parallel,
                                          std::size_t *workspace_bytes) {
  if (workspace_bytes) {
    *workspace_bytes = 0;
  }
  if (use_parallel) {
    std::vector<std::size_t> offsets(
        static_cast<std::size_t>(target_threads) + 1, 0);
    CpuCompactCountTaskContext count_ctx;
    count_ctx.flags = flags_ptr;
    count_ctx.flags_stride = flags_stride;
    count_ctx.counts = offsets.data();
    count_ctx.n = n;
    count_ctx.num_threads = target_threads;
    auto pool = get_cpu_primitive_thread_pool(max_threads);
    pool->run(target_threads, target_threads, &count_ctx, cpu_compact_count_task);
    std::size_t running = 0;
    for (int tid = 0; tid < target_threads; ++tid) {
      const std::size_t count = offsets[tid];
      offsets[tid] = running;
      running += count;
    }
    offsets[target_threads] = running;
    CpuCompactScatterTaskContext<T> scatter_ctx;
    scatter_ctx.values = values_ptr;
    scatter_ctx.values_stride = values_stride;
    scatter_ctx.flags = flags_ptr;
    scatter_ctx.flags_stride = flags_stride;
    scatter_ctx.output = output_ptr;
    scatter_ctx.output_stride = output_stride;
    scatter_ctx.offsets = offsets.data();
    scatter_ctx.n = n;
    scatter_ctx.num_threads = target_threads;
    pool->run(target_threads, target_threads, &scatter_ctx,
             cpu_compact_scatter_task<T>);
    if (workspace_bytes) {
      *workspace_bytes = offsets.size() * sizeof(std::size_t);
    }
    return running;
  }

  std::size_t written = 0;
  if (values_stride == sizeof(T) && flags_stride == sizeof(int32_t) &&
      output_stride == sizeof(T)) {
    const auto *values = reinterpret_cast<const T *>(values_ptr);
    const auto *flags = reinterpret_cast<const int32_t *>(flags_ptr);
    auto *output = reinterpret_cast<T *>(output_ptr);
    for (std::size_t i = 0; i < n; ++i) {
      if (flags[i] != 0) {
        output[written++] = values[i];
      }
    }
    return written;
  }
  for (std::size_t i = 0; i < n; ++i) {
    const int32_t flag =
        *reinterpret_cast<const int32_t *>(flags_ptr + i * flags_stride);
    if (flag != 0) {
      *reinterpret_cast<T *>(output_ptr + written * output_stride) =
          *reinterpret_cast<const T *>(values_ptr + i * values_stride);
      written++;
    }
  }
  return written;
}
}  // namespace

bool Program::cpu_compact_available() const {
  return arch_is_cpu(compile_config().arch);
}

std::size_t Program::cpu_compact_ndarray(Ndarray *values,
                                         Ndarray *flags,
                                         Ndarray *output,
                                         Ndarray *count,
                                         int value_type) {
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native compact is only available on CPU backends.");
  TI_ERROR_IF(!values || !flags || !output || !count,
              "CPU native compact received a null ndarray.");
  TI_ERROR_IF(values->shape.size() != 1 || flags->shape.size() != 1 ||
                  output->shape.size() != 1 || count->shape.size() != 1,
              "CPU native compact expects 1D ndarrays.");
  TI_ERROR_IF(values->get_nelement() != flags->get_nelement(),
              "CPU native compact values and flags must have the same length.");
  TI_ERROR_IF(output->get_nelement() < values->get_nelement(),
              "CPU native compact output must have at least input length.");
  TI_ERROR_IF(count->get_nelement() < 1,
              "CPU native compact count must contain at least one item.");
  const std::size_t value_bytes =
      (value_type == 0 || value_type == 1 || value_type == 2)
          ? sizeof(uint32_t)
          : (value_type == 3 || value_type == 4 || value_type == 5)
                ? sizeof(uint64_t)
                : 0;
  TI_ERROR_IF(value_bytes == 0,
              "CPU native compact received an unsupported value type.");
  const std::size_t item_bytes = values->get_element_size();
  TI_ERROR_IF(item_bytes == 0 || item_bytes % sizeof(uint32_t) != 0 ||
                  output->get_element_size() != item_bytes ||
                  flags->get_element_size() != sizeof(int32_t) ||
                  count->get_element_size() != sizeof(int32_t),
              "CPU native compact received mismatched value/flag/count dtypes "
              "or a non-4-byte-aligned payload.");

  auto *values_ptr =
      reinterpret_cast<const uint8_t *>(get_ndarray_data_ptr_as_int(values));
  auto *flags_ptr =
      reinterpret_cast<int32_t *>(get_ndarray_data_ptr_as_int(flags));
  auto *output_ptr =
      reinterpret_cast<uint8_t *>(get_ndarray_data_ptr_as_int(output));
  auto *count_ptr =
      reinterpret_cast<int32_t *>(get_ndarray_data_ptr_as_int(count));
  TI_ERROR_IF(!values_ptr || !flags_ptr || !output_ptr || !count_ptr,
              "CPU native compact received a null data pointer.");

  std::size_t written = 0;
  const std::size_t n = values->get_nelement();
  for (std::size_t i = 0; i < n; ++i) {
    if (flags_ptr[i] != 0) {
      std::memcpy(output_ptr + written * item_bytes,
                  values_ptr + i * item_bytes, item_bytes);
      written++;
    }
  }
  TI_ERROR_IF(written > static_cast<std::size_t>(
                            std::numeric_limits<int32_t>::max()),
              "CPU native compact output count exceeds i32 range.");
  count_ptr[0] = static_cast<int32_t>(written);
  return 0;
}

std::size_t Program::cpu_compact_dense_field(SNode *values,
                                             SNode *flags,
                                             SNode *output,
                                             SNode *count,
                                             int value_type,
                                             std::size_t n) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native dense field compact is only available on CPU "
              "backends.");
  TI_ERROR_IF(!values || !flags || !output || !count,
              "CPU native dense field compact received a null field.");
  const std::size_t item_bytes = primitive_value_type_size(value_type);
  TI_ERROR_IF(item_bytes == 0 || item_bytes % sizeof(uint32_t) != 0,
              "CPU native dense field compact received an unsupported value "
              "type.");
  std::size_t values_stride = 0;
  std::size_t flags_stride = 0;
  std::size_t output_stride = 0;
  std::size_t count_stride = 0;
  const auto *values_ptr = map_cpu_dense_field(
      this, values, value_type, n, "CPU native dense field compact values",
      &values_stride);
  const auto *flags_ptr = map_cpu_dense_field(
      this, flags, 0, n, "CPU native dense field compact flags",
      &flags_stride);
  auto *output_ptr = map_cpu_dense_field(
      this, output, value_type, n, "CPU native dense field compact output",
      &output_stride);
  auto *count_ptr = map_cpu_dense_field(
      this, count, 0, 1, "CPU native dense field compact count", &count_stride);

  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int chunk_items = 131072;
  const int target_threads = static_cast<int>(
      std::min<std::size_t>((n + chunk_items - 1) / chunk_items,
                            static_cast<std::size_t>(max_threads)));
  const bool use_parallel = n >= 262144 && target_threads > 1;
  std::size_t workspace_bytes = 0;
  std::size_t written = 0;
  switch (value_type) {
    case 0:
      written = cpu_compact_dense_field_typed<int32_t>(
          values_ptr, values_stride, flags_ptr, flags_stride, output_ptr,
          output_stride, n, max_threads, target_threads, use_parallel,
          &workspace_bytes);
      break;
    case 1:
      written = cpu_compact_dense_field_typed<float>(
          values_ptr, values_stride, flags_ptr, flags_stride, output_ptr,
          output_stride, n, max_threads, target_threads, use_parallel,
          &workspace_bytes);
      break;
    case 2:
      written = cpu_compact_dense_field_typed<uint32_t>(
          values_ptr, values_stride, flags_ptr, flags_stride, output_ptr,
          output_stride, n, max_threads, target_threads, use_parallel,
          &workspace_bytes);
      break;
    case 3:
      written = cpu_compact_dense_field_typed<uint64_t>(
          values_ptr, values_stride, flags_ptr, flags_stride, output_ptr,
          output_stride, n, max_threads, target_threads, use_parallel,
          &workspace_bytes);
      break;
    case 4:
      written = cpu_compact_dense_field_typed<int64_t>(
          values_ptr, values_stride, flags_ptr, flags_stride, output_ptr,
          output_stride, n, max_threads, target_threads, use_parallel,
          &workspace_bytes);
      break;
    case 5:
      written = cpu_compact_dense_field_typed<double>(
          values_ptr, values_stride, flags_ptr, flags_stride, output_ptr,
          output_stride, n, max_threads, target_threads, use_parallel,
          &workspace_bytes);
      break;
    default:
      TI_ERROR("CPU native dense field compact received an unsupported value "
               "type.");
  }
  TI_ERROR_IF(written > static_cast<std::size_t>(
                            std::numeric_limits<int32_t>::max()),
              "CPU native dense field compact output count exceeds i32 range.");
  *reinterpret_cast<int32_t *>(count_ptr) = static_cast<int32_t>(written);
  return workspace_bytes;
}

std::size_t Program::cpu_compact_i32_ndarray(Ndarray *values,
                                             Ndarray *flags,
                                             Ndarray *output,
                                             Ndarray *count) {
  return cpu_compact_ndarray(values, flags, output, count, 0);
}

std::size_t Program::cpu_compact_workspace_bytes() const {
  return 0;
}

}  // namespace taichi::lang
