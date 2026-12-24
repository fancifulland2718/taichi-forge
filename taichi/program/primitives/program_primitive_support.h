#pragma once

#include "taichi/program/program.h"
#include "taichi/rhi/host_transfer.h"
#include "taichi/rhi/cpu/inclusive_scan.h"
#include "taichi/rhi/cpu/stable_sort.h"
#include "taichi/rhi/cpu/reduce.h"
#include "taichi/rhi/cpu/transform.h"
#include "taichi/rhi/cpu/indexed_copy.h"
#include "taichi/rhi/cpu/scatter_validation.h"
#include "taichi/rhi/cpu/scatter_add.h"
#include "taichi/rhi/cpu/aggregation.h"
#include "taichi/rhi/cpu/histogram.h"
#include "taichi/rhi/cpu/bucket_builder.h"
#include "taichi/rhi/cpu/diagnostic_reduce.h"
#include <exception>
#include <limits>

namespace taichi::lang::primitive_detail {

inline constexpr std::size_t kCpuPrimitiveMaxLocalWorkspaceBytes =
    cpu::max_local_aggregation_workspace_bytes;
inline constexpr std::size_t kCpuPrimitiveRetainedScratchBytes = 8ull << 20;
inline constexpr std::uint64_t kCpuPrimitiveExecutionDomainSlots = 16;

inline constexpr char kNativeDenseSimpleLayoutMessage[] =
    "Native dense field path currently supports only root.place "
    "and root.dense.place layouts.";

extern thread_local Program *active_cpu_primitive_program;

class ScopedCpuPrimitiveProgram {
 public:
  explicit ScopedCpuPrimitiveProgram(Program *program)
      : submission_guard_(
            program->acquire_runtime_resource_submission_guard()),
        previous_program_(active_cpu_primitive_program) {
    active_cpu_primitive_program = program;
  }

  ~ScopedCpuPrimitiveProgram() {
    active_cpu_primitive_program = previous_program_;
  }

 private:
  Program::RuntimeResourceSubmissionGuard submission_guard_;
  Program *previous_program_;
};

class ScopedRuntimeTransferStatistics {
 public:
  ScopedRuntimeTransferStatistics(Program *program,
                                  RuntimeTransferKind kind,
                                  std::size_t bytes) noexcept
      : program_(program),
        kind_(kind),
        bytes_(static_cast<std::uint64_t>(bytes)),
        trace_(&program->runtime_trace(), runtime_trace_kind(kind), bytes_),
        uncaught_exceptions_(std::uncaught_exceptions()) {
  }

  ~ScopedRuntimeTransferStatistics() {
    // Count logical payload only after the Program-level operation has
    // accepted/enqueued the copy. Backend-internal staging and retries are not
    // separate user-visible transfers.
    if (std::uncaught_exceptions() == uncaught_exceptions_) {
      program_->runtime_statistics().record_transfer(kind_, bytes_);
    } else {
      trace_.mark_failed();
    }
  }

  ScopedRuntimeTransferStatistics(const ScopedRuntimeTransferStatistics &) =
      delete;
  ScopedRuntimeTransferStatistics &operator=(
      const ScopedRuntimeTransferStatistics &) = delete;

 private:
  Program *program_;
  RuntimeTransferKind kind_;
  std::uint64_t bytes_;
  RuntimeTraceRecorder::Scope trace_;
  int uncaught_exceptions_;
};

std::uint64_t cpu_primitive_execution_domain();

struct CpuPrimitiveScratch {
  std::unique_ptr<std::max_align_t[]> storage;
  std::size_t capacity_words{0};

  std::size_t allocated_bytes() const noexcept {
    return capacity_words * sizeof(std::max_align_t);
  }

  template <typename T>
  T *zeroed(std::size_t items) {
    TI_ERROR_IF(items > std::numeric_limits<std::size_t>::max() / sizeof(T),
                "CPU primitive scratch size overflowed.");
    const std::size_t bytes = items * sizeof(T);
    const std::size_t words =
        (bytes + sizeof(std::max_align_t) - 1) / sizeof(std::max_align_t);
    if (words > capacity_words) {
      storage = std::make_unique<std::max_align_t[]>(words);
      capacity_words = words;
    }
    auto *result = reinterpret_cast<T *>(storage.get());
    std::fill_n(result, items, T{});
    return result;
  }
};

template <typename T>
class CpuPrimitiveScratchBuffer {
 public:
  CpuPrimitiveScratchBuffer(PrimitiveWorkspaceFamily family,
                            std::size_t items) {
    TI_ERROR_IF(items > std::numeric_limits<std::size_t>::max() / sizeof(T),
                "CPU primitive scratch size overflowed.");
    const std::size_t bytes = items * sizeof(T);
    if (bytes <= kCpuPrimitiveRetainedScratchBytes) {
      TI_ASSERT(active_cpu_primitive_program != nullptr);
      auto lease =
          active_cpu_primitive_program->primitive_workspace_arena()
              .acquire<CpuPrimitiveScratch>(
                  {PrimitiveWorkspaceBackend::cpu, family,
                   cpu_primitive_execution_domain(), 0},
                  [] { return std::make_shared<CpuPrimitiveScratch>(); });
      retained_ = std::make_unique<ScratchLease>(std::move(lease));
      data_ = retained_->operator->()->template zeroed<T>(items);
      return;
    }
    transient_.assign(items, T{});
    data_ = transient_.data();
  }

  T *data() const noexcept {
    return data_;
  }

 private:
  using ScratchLease =
      PrimitiveWorkspaceArena::Lease<CpuPrimitiveScratch>;
  std::unique_ptr<ScratchLease> retained_;
  std::vector<T> transient_;
  T *data_{nullptr};
};

using cpu::cpu_reduce_identity;
using cpu::cpu_reduce_combine;
using cpu::cpu_reduce_sum_contiguous_range;

std::size_t cpu_primitive_workspace_bytes(
    const Program *program,
    PrimitiveWorkspaceFamily family);
std::size_t sort_key_type_size(int key_type);
ThreadPool *get_cpu_primitive_thread_pool(int max_threads);
bool cpu_use_parallel_simple_loop(std::size_t n, int target_threads);
bool cpu_use_parallel_aggregation(std::size_t n, int target_threads);
int cpu_indexed_copy_target_threads(std::size_t n,
                                    int max_threads,
                                    bool scatter);
void validate_cpu_plain_scatter_indices(const int32_t *indices,
                                        std::size_t n,
                                        std::size_t dst_items);
int cpu_aggregation_target_threads(std::size_t n,
                                   std::size_t groups,
                                   int max_threads);
std::size_t transform_value_size(int value_type);
void check_transform_member_request(const char *backend,
                                    Ndarray *src,
                                    Ndarray *dst,
                                    int value_type,
                                    std::size_t offset,
                                    std::size_t stride);
void check_transform_strided_range(const char *backend,
                                   const char *role,
                                   Ndarray *arr,
                                   std::size_t logical_items,
                                   std::size_t value_size,
                                   std::size_t offset,
                                   std::size_t stride);
void check_transform_strided_request(const char *backend,
                                     Ndarray *src,
                                     Ndarray *dst,
                                     int value_type,
                                     std::size_t src_offset,
                                     std::size_t src_stride,
                                     std::size_t dst_offset,
                                     std::size_t dst_stride);
void check_add_merge_strided_request(const char *backend,
                                     Ndarray *src,
                                     Ndarray *dst,
                                     int value_type,
                                     std::size_t src_offset,
                                     std::size_t src_stride,
                                     std::size_t dst_offset,
                                     std::size_t dst_stride);
void check_transform_packed_strided_range(const char *backend,
                                          const char *role,
                                          Ndarray *arr,
                                          std::size_t logical_items,
                                          std::size_t value_size,
                                          int lane_count,
                                          std::size_t offset,
                                          std::size_t stride);
void check_transform_packed_strided_request(const char *backend,
                                            Ndarray *src,
                                            Ndarray *dst,
                                            int value_type,
                                            int lane_count,
                                            std::size_t src_offset,
                                            std::size_t src_stride,
                                            std::size_t dst_offset,
                                            std::size_t dst_stride);
void check_indexed_copy_strided_request(const char *backend,
                                        Ndarray *src,
                                        Ndarray *indices,
                                        Ndarray *dst,
                                        std::size_t item_bytes,
                                        std::size_t src_offset,
                                        std::size_t src_stride,
                                        std::size_t dst_offset,
                                        std::size_t dst_stride,
                                        bool scatter);
std::size_t primitive_value_type_size(int value_type);
void check_indexed_copy_dense_field_request(Program *program,
                                            const char *backend,
                                            SNode *src,
                                            Ndarray *indices,
                                            SNode *dst,
                                            int value_type,
                                            std::size_t src_n,
                                            std::size_t dst_n,
                                            bool scatter);
void check_indexed_copy_dense_field_indices_field_request(Program *program,
                                                          const char *backend,
                                                          SNode *src,
                                                          SNode *indices,
                                                          SNode *dst,
                                                          int value_type,
                                                          std::size_t src_n,
                                                          std::size_t indices_n,
                                                          std::size_t dst_n,
                                                          bool scatter);
void check_reduce_member_request(const char *backend,
                                 Ndarray *values,
                                 Ndarray *output,
                                 int value_type,
                                 std::size_t offset,
                                 std::size_t stride,
                                 int op);
void check_reduce_strided_request(const char *backend,
                                  Ndarray *values,
                                  Ndarray *output,
                                  int value_type,
                                  std::size_t values_offset,
                                  std::size_t values_stride,
                                  std::size_t output_offset,
                                  std::size_t output_stride,
                                  int op);
void check_scan_member_request(const char *backend,
                               Ndarray *data,
                               int value_type,
                               std::size_t offset,
                               std::size_t stride);
void check_scatter_add_member_request(const char *backend,
                                      Ndarray *src,
                                      Ndarray *indices,
                                      Ndarray *dst,
                                      int value_type,
                                      std::size_t offset,
                                      std::size_t stride);
void check_grouped_reduce_member_request(const char *backend,
                                         Ndarray *keys,
                                         Ndarray *values,
                                         Ndarray *output,
                                         int value_type,
                                         std::size_t offset,
                                         std::size_t stride,
                                         int op);
void check_strided_range(const char *backend,
                         const char *role,
                         Ndarray *arr,
                         std::size_t logical_items,
                         std::size_t value_size,
                         std::size_t offset,
                         std::size_t stride);
void check_scatter_add_strided_request(const char *backend,
                                       Ndarray *src,
                                       Ndarray *indices,
                                       Ndarray *dst,
                                       int value_type,
                                       std::size_t src_offset,
                                       std::size_t src_stride,
                                       std::size_t dst_offset,
                                       std::size_t dst_stride);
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
                                               int op);
std::size_t histogram_bin_type_size(int bin_type);
bool native_dense_linear_root_child_supported(SNode *root_child);
std::size_t root_child_offset(SNode *root_child);
uint8_t *map_cpu_dense_field(Program *program,
                             SNode *snode,
                             int value_type,
                             std::size_t n,
                             const char *op_name,
                             std::size_t *stride);
std::size_t dense_field_packed_scalar_items(std::size_t n,
                                            int lane_count,
                                            const char *op_name);
std::size_t dense_field_packed_bytes(int value_type,
                                     std::size_t n,
                                     int lane_count,
                                     const char *op_name);
std::size_t check_dense_field_packed_stride(Program *program,
                                            SNode *snode,
                                            int value_type,
                                            int lane_count,
                                            const char *op_name);
uint8_t *map_cpu_dense_field_packed(Program *program,
                                    SNode *snode,
                                    int value_type,
                                    std::size_t n,
                                    int lane_count,
                                    const char *op_name);

template <typename T>
void cpu_transform_run_typed(const T *src_ptr,
                             T *dst_ptr,
                             std::size_t n,
                             T scale,
                             T bias,
                             bool use_parallel,
                             int target_threads,
                             int max_threads) {
  cpu::transform(src_ptr, dst_ptr, n, scale, bias,
                 use_parallel ? target_threads : 1,
                 use_parallel ? get_cpu_primitive_thread_pool(max_threads)
                              : nullptr);
}

}  // namespace taichi::lang::primitive_detail

namespace taichi::lang {
bool native_dense_field_bulk_arch(Arch arch);
}  // namespace taichi::lang
