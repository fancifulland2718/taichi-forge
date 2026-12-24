#include "taichi/program/primitives/vulkan/vulkan_primitive_support.h"

#if defined(TI_WITH_VULKAN)

namespace taichi::lang {

void Program::vulkan_radix_sort_clear_workspace() {
  clear_primitive_workspaces_for(PrimitiveWorkspaceBackend::vulkan,
                                 PrimitiveWorkspaceFamily::ordering);
}

void Program::vulkan_scan_clear_workspace() {
  clear_primitive_workspaces_for(PrimitiveWorkspaceBackend::vulkan,
                                 PrimitiveWorkspaceFamily::scan);
}

void Program::vulkan_compact_clear_workspace() {
  clear_primitive_workspaces_for(PrimitiveWorkspaceBackend::vulkan,
                                 PrimitiveWorkspaceFamily::compact);
}

void Program::vulkan_histogram_clear_workspace() {
  clear_primitive_workspaces_for(PrimitiveWorkspaceBackend::vulkan,
                                 PrimitiveWorkspaceFamily::histogram);
}

void Program::vulkan_reduce_clear_workspace() {
  clear_primitive_workspaces_for(PrimitiveWorkspaceBackend::vulkan,
                                 PrimitiveWorkspaceFamily::reduce);
}

void Program::vulkan_check_count_clear_workspace() {
  clear_primitive_workspaces_for(PrimitiveWorkspaceBackend::vulkan,
                                 PrimitiveWorkspaceFamily::check);
}

void Program::vulkan_metric_reduce_clear_workspace() {
  clear_primitive_workspaces_for(PrimitiveWorkspaceBackend::vulkan,
                                 PrimitiveWorkspaceFamily::metric);
}

void Program::vulkan_sparse_algebra_clear_workspace() {
  clear_primitive_workspaces_for(PrimitiveWorkspaceBackend::vulkan,
                                 PrimitiveWorkspaceFamily::sparse_algebra);
}

void Program::vulkan_transform_clear_workspace() {
  clear_primitive_workspaces_for(PrimitiveWorkspaceBackend::vulkan,
                                 PrimitiveWorkspaceFamily::transform);
}

void Program::vulkan_add_merge_clear_workspace() {
  clear_primitive_workspaces_for(PrimitiveWorkspaceBackend::vulkan,
                                 PrimitiveWorkspaceFamily::scatter_add);
}

void Program::vulkan_indexed_copy_clear_workspace() {
  clear_primitive_workspaces_for(PrimitiveWorkspaceBackend::vulkan,
                                 PrimitiveWorkspaceFamily::indexed);
}

void Program::vulkan_scatter_add_clear_workspace() {
  vulkan_indexed_copy_clear_workspace();
}

void Program::vulkan_bucket_builder_clear_workspace() {
  clear_primitive_workspaces_for(PrimitiveWorkspaceBackend::vulkan,
                                 PrimitiveWorkspaceFamily::bucket);
}

void Program::vulkan_grouped_reduce_clear_workspace() {
  vulkan_bucket_builder_clear_workspace();
}

void Program::vulkan_clear_primitive_caches() {
  if (primitive_workspace_arena_
          .snapshot(PrimitiveWorkspaceBackend::vulkan)
          .entries == 0) {
    return;
  }
  // A fatal Vulkan error invalidates the wait/submission path. Cache entries
  // must still be erased while their Device owner exists; their RHI wrappers
  // can destroy handles without attempting to recover the lost device.
  if (!runtime_has_fatal_fault()) {
    synchronize();
  }
  primitive_workspace_arena_.clear(PrimitiveWorkspaceBackend::vulkan);
}

std::size_t Program::vulkan_radix_sort_workspace_bytes() const {
  return primitive_workspace_arena_
      .snapshot(PrimitiveWorkspaceBackend::vulkan,
                PrimitiveWorkspaceFamily::ordering)
      .reserved_bytes;
}

std::size_t Program::vulkan_scan_workspace_bytes() const {
  return primitive_workspace_arena_
      .snapshot(PrimitiveWorkspaceBackend::vulkan,
                PrimitiveWorkspaceFamily::scan)
      .reserved_bytes;
}

std::size_t Program::vulkan_compact_workspace_bytes() const {
  return primitive_workspace_arena_
      .snapshot(PrimitiveWorkspaceBackend::vulkan,
                PrimitiveWorkspaceFamily::compact)
      .reserved_bytes;
}

std::size_t Program::vulkan_histogram_workspace_bytes() const {
  return primitive_workspace_arena_
      .snapshot(PrimitiveWorkspaceBackend::vulkan,
                PrimitiveWorkspaceFamily::histogram)
      .reserved_bytes;
}

std::size_t Program::vulkan_reduce_workspace_bytes() const {
  return primitive_workspace_arena_
      .snapshot(PrimitiveWorkspaceBackend::vulkan,
                PrimitiveWorkspaceFamily::reduce)
      .reserved_bytes;
}

std::size_t Program::vulkan_check_count_workspace_bytes() const {
  return primitive_workspace_arena_
      .snapshot(PrimitiveWorkspaceBackend::vulkan,
                PrimitiveWorkspaceFamily::check)
      .reserved_bytes;
}

std::size_t Program::vulkan_metric_reduce_workspace_bytes() const {
  return primitive_workspace_arena_
      .snapshot(PrimitiveWorkspaceBackend::vulkan,
                PrimitiveWorkspaceFamily::metric)
      .reserved_bytes;
}

std::size_t Program::vulkan_sparse_algebra_workspace_bytes() const {
  return primitive_workspace_arena_
      .snapshot(PrimitiveWorkspaceBackend::vulkan,
                PrimitiveWorkspaceFamily::sparse_algebra)
      .reserved_bytes;
}

std::size_t Program::vulkan_transform_workspace_bytes() const {
  return primitive_workspace_arena_
      .snapshot(PrimitiveWorkspaceBackend::vulkan,
                PrimitiveWorkspaceFamily::transform)
      .reserved_bytes;
}

std::size_t Program::vulkan_add_merge_workspace_bytes() const {
  return primitive_workspace_arena_
      .snapshot(PrimitiveWorkspaceBackend::vulkan,
                PrimitiveWorkspaceFamily::scatter_add)
      .reserved_bytes;
}

std::size_t Program::vulkan_indexed_copy_workspace_bytes() const {
  return primitive_workspace_arena_
      .snapshot(PrimitiveWorkspaceBackend::vulkan,
                PrimitiveWorkspaceFamily::indexed)
      .reserved_bytes;
}

std::size_t Program::vulkan_scatter_add_workspace_bytes() const {
  return vulkan_indexed_copy_workspace_bytes();
}

std::size_t Program::vulkan_bucket_builder_workspace_bytes() const {
  return primitive_workspace_arena_
      .snapshot(PrimitiveWorkspaceBackend::vulkan,
                PrimitiveWorkspaceFamily::bucket)
      .reserved_bytes;
}

std::size_t Program::vulkan_grouped_reduce_workspace_bytes() const {
  return vulkan_bucket_builder_workspace_bytes();
}

}  // namespace taichi::lang

#else

namespace taichi::lang {

bool Program::vulkan_radix_sort_available() const {
  return false;
}

bool Program::vulkan_scan_available() const {
  return false;
}

bool Program::vulkan_scan_value_type_available(int value_type) const {
  return false;
}

bool Program::vulkan_compact_available() const {
  return false;
}

bool Program::vulkan_histogram_available() const {
  return false;
}

bool Program::vulkan_histogram_value_type_available(int value_type,
                                                    int bin_type) const {
  return false;
}

bool Program::vulkan_reduce_available() const {
  return false;
}

bool Program::vulkan_reduce_value_type_available(int value_type) const {
  return false;
}

bool Program::vulkan_check_count_available() const {
  return false;
}

bool Program::vulkan_check_count_value_type_available(int value_type) const {
  return false;
}

bool Program::vulkan_metric_reduce_available() const {
  return false;
}

bool Program::vulkan_metric_reduce_value_type_available(int value_type) const {
  return false;
}

bool Program::vulkan_sparse_algebra_available() const {
  return false;
}

bool Program::vulkan_sparse_assembly_available() const {
  return false;
}

VulkanSparseAssemblyDispatchInfo Program::vulkan_sparse_assemble_csr(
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
  TI_ERROR("Vulkan sparse assembly requires TI_WITH_VULKAN=ON.");
  return {};
}

void Program::vulkan_copy_ndarray_prefix(Ndarray *dst,
                                         Ndarray *src,
                                         std::size_t bytes) {
  TI_ERROR("Vulkan ndarray prefix copy requires TI_WITH_VULKAN=ON.");
}

std::size_t Program::vulkan_csr_spmv(Ndarray *row_offsets,
                                     Ndarray *column_indices,
                                     Ndarray *values,
                                     Ndarray *x,
                                     Ndarray *y,
                                     std::size_t rows,
                                     std::size_t cols,
                                     std::size_t nnz) {
  TI_NOT_IMPLEMENTED;
  return 0;
}

std::size_t Program::vulkan_bsr_spmv(Ndarray *row_offsets,
                                     Ndarray *column_indices,
                                     Ndarray *values,
                                     Ndarray *x,
                                     Ndarray *y,
                                     std::size_t block_rows,
                                     std::size_t block_cols,
                                     std::size_t block_nnz,
                                     std::size_t block_size) {
  TI_NOT_IMPLEMENTED;
  return 0;
}

std::size_t Program::vulkan_sparse_convergence(
    Ndarray *residual_squared,
    Ndarray *status,
    Ndarray *completed_iterations,
    Ndarray *rhs_squared,
    float absolute_tolerance,
    float relative_tolerance,
    std::uint32_t iteration) {
  TI_NOT_IMPLEMENTED;
  return 0;
}

std::size_t Program::vulkan_sparse_axpy(Ndarray *x,
                                        Ndarray *y,
                                        std::size_t n,
                                        float alpha) {
  TI_NOT_IMPLEMENTED;
  return 0;
}

std::size_t Program::vulkan_sparse_diagonal_refresh(
    Ndarray *values,
    Ndarray *diagonal_offsets,
    Ndarray *staging_inverse,
    Ndarray *status,
    std::size_t rows,
    std::size_t nnz) {
  TI_NOT_IMPLEMENTED;
  return 0;
}

std::size_t Program::vulkan_sparse_diagonal_apply(
    Ndarray *inverse_diagonal,
    Ndarray *input,
    Ndarray *output,
    std::size_t n) {
  TI_NOT_IMPLEMENTED;
  return 0;
}

std::size_t Program::vulkan_sparse_block_cholesky_refresh(
    Ndarray *values,
    Ndarray *diagonal_block_offsets,
    Ndarray *staging_factors,
    Ndarray *status,
    std::size_t block_rows,
    std::size_t block_nnz,
    std::size_t block_size) {
  TI_NOT_IMPLEMENTED;
  return 0;
}

std::size_t Program::vulkan_sparse_block_diagonal_apply(
    Ndarray *factor_blocks,
    Ndarray *input,
    Ndarray *output,
    std::size_t block_rows,
    std::size_t block_size) {
  TI_NOT_IMPLEMENTED;
  return 0;
}

std::size_t Program::vulkan_sparse_dot(Ndarray *x,
                                       Ndarray *y,
                                       Ndarray *output,
                                       std::size_t n) {
  TI_NOT_IMPLEMENTED;
  return 0;
}

std::size_t Program::vulkan_sparse_norm(Ndarray *x,
                                        Ndarray *output,
                                        std::size_t n) {
  TI_NOT_IMPLEMENTED;
  return 0;
}

std::size_t Program::vulkan_sparse_scalar_divide(Ndarray *numerator,
                                                 Ndarray *denominator,
                                                 Ndarray *quotient,
                                                 Ndarray *status) {
  TI_NOT_IMPLEMENTED;
  return 0;
}

std::size_t Program::vulkan_sparse_cg_update(Ndarray *direction,
                                             Ndarray *applied_direction,
                                             Ndarray *alpha,
                                             Ndarray *solution,
                                             Ndarray *residual,
                                             std::size_t n) {
  TI_NOT_IMPLEMENTED;
  return 0;
}

std::size_t Program::vulkan_sparse_cg_direction(Ndarray *residual,
                                                Ndarray *beta,
                                                Ndarray *direction,
                                                std::size_t n) {
  TI_NOT_IMPLEMENTED;
  return 0;
}

std::size_t Program::vulkan_sparse_minres_scalar(
    Ndarray *initial_residual_squared,
    Ndarray *rhs_squared,
    Ndarray *dot,
    Ndarray *state,
    float absolute_tolerance,
    float relative_tolerance,
    std::uint32_t stage,
    bool limit_reached,
    bool has_preconditioner,
    bool stop_on_estimate) {
  TI_NOT_IMPLEMENTED;
  return 0;
}

std::size_t Program::vulkan_sparse_minres_vector_state(
    Ndarray *source,
    Ndarray *destination,
    Ndarray *state,
    std::size_t n,
    std::uint32_t coefficient,
    bool add) {
  TI_NOT_IMPLEMENTED;
  return 0;
}

std::size_t Program::vulkan_sparse_minres_commit(
    Ndarray *v,
    Ndarray *r1,
    Ndarray *r2,
    Ndarray *lanczos_residual,
    Ndarray *w_older,
    Ndarray *w_old,
    Ndarray *w,
    Ndarray *solution,
    Ndarray *state,
    std::size_t n) {
  TI_NOT_IMPLEMENTED;
  return 0;
}

std::size_t Program::vulkan_sparse_bicgstab_scalar(
    Ndarray *initial_residual_squared,
    Ndarray *rhs_squared,
    Ndarray *dot0,
    Ndarray *dot1,
    Ndarray *state,
    float absolute_tolerance,
    float relative_tolerance,
    std::uint32_t stage,
    bool limit_reached) {
  TI_NOT_IMPLEMENTED;
  return 0;
}

std::size_t Program::vulkan_sparse_bicgstab_direction(
    Ndarray *residual,
    Ndarray *direction,
    Ndarray *operator_direction,
    Ndarray *state,
    std::size_t n) {
  TI_NOT_IMPLEMENTED;
  return 0;
}

std::size_t Program::vulkan_sparse_bicgstab_intermediate(
    Ndarray *residual,
    Ndarray *operator_direction,
    Ndarray *intermediate,
    Ndarray *state,
    std::size_t n) {
  TI_NOT_IMPLEMENTED;
  return 0;
}

std::size_t Program::vulkan_sparse_bicgstab_commit(
    Ndarray *solution_direction,
    Ndarray *solution_intermediate,
    Ndarray *intermediate,
    Ndarray *operator_intermediate,
    Ndarray *solution,
    Ndarray *residual,
    Ndarray *state,
    std::size_t n) {
  TI_NOT_IMPLEMENTED;
  return 0;
}

std::size_t Program::vulkan_sparse_bicgstab_reconcile(
    Ndarray *true_residual,
    Ndarray *residual,
    Ndarray *shadow_residual,
    Ndarray *direction,
    Ndarray *operator_direction,
    Ndarray *solution,
    Ndarray *state,
    std::size_t n) {
  TI_NOT_IMPLEMENTED;
  return 0;
}

std::size_t Program::vulkan_sparse_gmres_multi_dot(
    Ndarray *basis,
    Ndarray *work,
    Ndarray *partials,
    Ndarray *projection,
    Ndarray *state,
    std::size_t n,
    std::size_t basis_stride,
    std::size_t basis_count,
    std::size_t group_count) {
  TI_NOT_IMPLEMENTED;
  return 0;
}

std::size_t Program::vulkan_sparse_gmres_projection(
    Ndarray *basis,
    Ndarray *work,
    Ndarray *projection,
    Ndarray *hessenberg,
    Ndarray *state,
    std::size_t n,
    std::size_t basis_stride,
    std::size_t restart,
    std::size_t step,
    std::size_t pass) {
  TI_NOT_IMPLEMENTED;
  return 0;
}

std::size_t Program::vulkan_sparse_gmres_basis(
    Ndarray *source,
    Ndarray *basis,
    Ndarray *current,
    Ndarray *state,
    std::size_t n,
    std::size_t basis_stride,
    std::size_t row,
    std::size_t mode) {
  TI_NOT_IMPLEMENTED;
  return 0;
}

std::size_t Program::vulkan_sparse_gmres_combine(
    Ndarray *basis,
    Ndarray *coefficients,
    Ndarray *update,
    Ndarray *state,
    std::size_t n,
    std::size_t basis_stride) {
  TI_NOT_IMPLEMENTED;
  return 0;
}

std::size_t Program::vulkan_sparse_gmres_scalar(
    Ndarray *initial_residual_squared,
    Ndarray *rhs_squared,
    Ndarray *dot0,
    Ndarray *dot1,
    Ndarray *hessenberg,
    Ndarray *cosines,
    Ndarray *sines,
    Ndarray *g,
    Ndarray *coefficients,
    Ndarray *state,
    float absolute_tolerance,
    float relative_tolerance,
    std::size_t restart,
    std::size_t max_iterations,
    std::size_t stage,
    std::size_t step,
    bool limit_reached) {
  TI_NOT_IMPLEMENTED;
  return 0;
}

bool Program::vulkan_transform_available() const {
  return false;
}

bool Program::vulkan_transform_value_type_available(int value_type) const {
  return false;
}

bool Program::vulkan_add_merge_available() const {
  return false;
}

bool Program::vulkan_add_merge_value_type_available(int value_type) const {
  return false;
}

bool Program::vulkan_indexed_copy_available() const {
  return false;
}

bool Program::vulkan_scatter_add_available() const {
  return false;
}

bool Program::vulkan_scatter_add_value_type_available(int value_type) const {
  return false;
}

bool Program::vulkan_bucket_builder_available() const {
  return false;
}

bool Program::vulkan_bucket_builder_value_type_available(int value_type) const {
  return false;
}

bool Program::vulkan_grouped_reduce_available() const {
  return false;
}

bool Program::vulkan_grouped_reduce_value_type_available(int value_type) const {
  return false;
}

bool Program::vulkan_grouped_reduce_atomic_value_type_available(
    int value_type) const {
  return false;
}

std::size_t Program::vulkan_radix_sort_u32_ndarray(Ndarray *keys,
                                                   Ndarray *values,
                                                   int key_type,
                                                   int value_type,
                                                   std::size_t key_offset,
                                                   std::size_t value_offset,
                                                   int begin_bit, int end_bit) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native radix sort requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_radix_sort_u32_dense_field(SNode *keys,
                                                       SNode *values,
                                                       int key_type,
                                                       int value_type,
                                                       std::size_t n) {
  TI_ERROR("Vulkan native dense field radix sort requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_inclusive_scan_ndarray(Ndarray *data,
                                                   int value_type) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native scan requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_inclusive_reverse_scan_ndarray(Ndarray *data,
                                                           int value_type) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native reverse scan requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_inclusive_scan_member_ndarray(
    Ndarray *data,
    int value_type,
    std::size_t offset,
    std::size_t stride) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native strided scan requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_inclusive_reverse_scan_member_ndarray(
    Ndarray *data,
    int value_type,
    std::size_t offset,
    std::size_t stride) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native strided reverse scan requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_inclusive_scan_dense_field(SNode *data,
                                                       int value_type,
                                                       std::size_t n) {
  TI_ERROR("Vulkan native dense field scan requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_inclusive_reverse_scan_dense_field(SNode *data,
                                                               int value_type,
                                                               std::size_t n) {
  TI_ERROR("Vulkan native dense field reverse scan requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_inclusive_scan_dense_field_packed(SNode *data,
                                                              int value_type,
                                                              std::size_t n,
                                                              int lane_count) {
  TI_ERROR("Vulkan native packed dense field scan requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_inclusive_reverse_scan_dense_field_packed(
    SNode *data,
    int value_type,
    std::size_t n,
    int lane_count) {
  TI_ERROR(
      "Vulkan native packed dense field reverse scan requires "
      "TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_compact_ndarray(Ndarray *values,
                                            Ndarray *flags,
                                            Ndarray *output,
                                            Ndarray *count,
                                            int value_type) {
  return vulkan_compact_ndarray_bounded(values, flags, output, count,
                                        value_type, nullptr, 0);
}

std::size_t Program::vulkan_compact_ndarray_bounded(
    Ndarray *values,
    Ndarray *flags,
    Ndarray *output,
    Ndarray *count,
    int value_type,
    Ndarray *dispatch_packet,
    int block_dim) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native compact requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_compact_dense_field(SNode *values,
                                                SNode *flags,
                                                SNode *output,
                                                SNode *count,
                                                int value_type,
                                                std::size_t n) {
  TI_ERROR("Vulkan native dense field compact requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_compact_ranges(DevicePtr values,
                                         DevicePtr flags,
                                         DevicePtr output,
                                         DevicePtr count,
                                         std::size_t item_bytes,
                                         std::size_t n,
                                         bool reuse_prefix) {
  TI_ERROR("Vulkan native compact requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_compact_i32_ndarray(Ndarray *values,
                                                Ndarray *flags,
                                                Ndarray *output,
                                                Ndarray *count) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native compact requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_histogram_i32_ndarray(Ndarray *values,
                                                  Ndarray *bins) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native histogram requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_histogram_ndarray(Ndarray *values,
                                              Ndarray *bins,
                                              int value_type,
                                              int bin_type) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native histogram requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_histogram_dense_field(SNode *values,
                                                  SNode *bins,
                                                  int value_type,
                                                  int bin_type,
                                                  std::size_t n,
                                                  std::size_t num_bins) {
  TI_ERROR("Vulkan native dense field histogram requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_reduce_ndarray(Ndarray *values,
                                           Ndarray *output,
                                           int value_type,
                                           int op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native reduce requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_reduce_member_ndarray(Ndarray *values,
                                                  Ndarray *output,
                                                  int value_type,
                                                  std::size_t offset,
                                                  std::size_t stride,
                                                  int op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native strided reduce requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_reduce_strided_ndarray(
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
  TI_ERROR("Vulkan native strided reduce requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_reduce_i32_ndarray(Ndarray *values,
                                               Ndarray *output,
                                               int op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native reduce requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_check_count_ndarray(Ndarray *values,
                                                Ndarray *output,
                                                int value_type,
                                                int check_op,
                                                int lower,
                                                int upper) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native check_count requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_check_count_strided_ndarray(Ndarray *values,
                                                        Ndarray *output,
                                                        int value_type,
                                                        std::size_t offset,
                                                        std::size_t stride,
                                                        int check_op,
                                                        int lower,
                                                        int upper) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native strided check_count requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_check_count_dense_field(SNode *values,
                                                    Ndarray *output,
                                                    int value_type,
                                                    std::size_t n,
                                                    int check_op,
                                                    int lower,
                                                    int upper) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native dense field check_count requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_metric_reduce_ndarray(Ndarray *values,
                                                  Ndarray *other,
                                                  Ndarray *output,
                                                  int value_type,
                                                  int metric_op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native metric_reduce requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_metric_reduce_strided_ndarray(
    Ndarray *values,
    Ndarray *other,
    Ndarray *output,
    int value_type,
    std::size_t values_offset,
    std::size_t values_stride,
    std::size_t other_offset,
    std::size_t other_stride,
    int metric_op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native strided metric_reduce requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_metric_reduce_dense_field(SNode *values,
                                                      SNode *other,
                                                      Ndarray *output,
                                                      int value_type,
                                                      std::size_t n,
                                                      int metric_op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native dense field metric_reduce requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_metric_reduce_dense_field_strided_ndarray(
    SNode *field,
    Ndarray *array,
    Ndarray *output,
    int value_type,
    std::size_t n,
    std::size_t array_offset,
    std::size_t array_stride,
    bool field_is_values,
    int metric_op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native mixed metric_reduce requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_reduce_dense_field(SNode *values,
                                               SNode *output,
                                               int value_type,
                                               std::size_t n,
                                               int op) {
  TI_ERROR("Vulkan native dense field reduce requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_reduce_dense_field_packed(SNode *values,
                                                      SNode *output,
                                                      int value_type,
                                                      std::size_t n,
                                                      int lane_count,
                                                      int op) {
  TI_ERROR(
      "Vulkan native packed dense field reduce requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_transform_affine_ndarray(Ndarray *src,
                                                     Ndarray *dst,
                                                     int value_type,
                                                     double scale,
                                                     double bias) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native transform requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_transform_indexed_affine_ndarray(Ndarray *src,
                                                              Ndarray *transformed,
                                                              Ndarray *indices,
                                                              Ndarray *gathered,
                                                              Ndarray *dst,
                                                              int value_type,
                                                              double scale,
                                                              double bias) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native indexed transform requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_transform_affine_member_ndarray(Ndarray *src,
                                                            Ndarray *dst,
                                                            int value_type,
                                                            std::size_t offset,
                                                            std::size_t stride,
                                                            double scale,
                                                            double bias) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native strided transform requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_transform_affine_strided_ndarray(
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
  TI_ERROR("Vulkan native strided transform requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_transform_affine_packed_strided_ndarray(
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
  TI_ERROR("Vulkan native packed strided transform requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_transform_affine_dense_field(SNode *src,
                                                         SNode *dst,
                                                         int value_type,
                                                         std::size_t n,
                                                         double scale,
                                                         double bias) {
  TI_ERROR("Vulkan native dense field transform requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_transform_affine_dense_field_packed(
    SNode *src,
    SNode *dst,
    int value_type,
    std::size_t n,
    int lane_count,
    double scale,
    double bias) {
  TI_ERROR(
      "Vulkan native packed dense field transform requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_zero_dense_field(SNode *dst,
                                             int value_type,
                                             std::size_t n) {
  TI_ERROR("Vulkan native dense field zero-fill requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_zero_dense_fields(
    const std::vector<SNode *> &dsts,
    const std::vector<int> &value_types,
    const std::vector<std::size_t> &ns) {
  TI_ERROR("Vulkan native dense field zero-fill requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_add_merge_ndarray(Ndarray *src,
                                              Ndarray *dst,
                                              int value_type) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native add-merge requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_add_merge_strided_ndarray(
    Ndarray *src,
    Ndarray *dst,
    int value_type,
    std::size_t src_offset,
    std::size_t src_stride,
    std::size_t dst_offset,
    std::size_t dst_stride) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native strided add-merge requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_add_merge_dense_field(Ndarray *src,
                                                  SNode *dst,
                                                  int value_type,
                                                  std::size_t n) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native dense field add-merge requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_add_merge_dense_field_packed(SNode *src,
                                                         SNode *dst,
                                                         int value_type,
                                                         std::size_t n,
                                                         int lane_count) {
  TI_ERROR(
      "Vulkan native packed dense field add-merge requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_add_scalar_field_to_dense_field(SNode *src,
                                                            SNode *dst,
                                                            int value_type,
                                                            std::size_t n) {
  TI_ERROR("Vulkan native scalar-to-dense add requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_gather_ndarray(Ndarray *src,
                                           Ndarray *indices,
                                           Ndarray *dst) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native gather requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_gather_strided_ndarray(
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
  TI_ERROR("Vulkan native strided gather requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_gather_dense_field(SNode *src,
                                               Ndarray *indices,
                                               SNode *dst,
                                               int value_type,
                                               std::size_t src_n,
                                               std::size_t dst_n) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native dense field gather requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_gather_dense_field_packed(SNode *src,
                                                      Ndarray *indices,
                                                      SNode *dst,
                                                      int value_type,
                                                      std::size_t src_n,
                                                      std::size_t dst_n,
                                                      int lane_count) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR(
      "Vulkan native packed dense field gather requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_gather_dense_field_packed_indices_field(
    SNode *src,
    SNode *indices,
    SNode *dst,
    int value_type,
    std::size_t src_n,
    std::size_t indices_n,
    std::size_t dst_n,
    int lane_count) {
  TI_ERROR(
      "Vulkan native packed dense field gather requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_gather_dense_field_indices_field(
    SNode *src,
    SNode *indices,
    SNode *dst,
    int value_type,
    std::size_t src_n,
    std::size_t indices_n,
    std::size_t dst_n) {
  TI_ERROR("Vulkan native dense field gather requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_scatter_ndarray(Ndarray *src,
                                            Ndarray *indices,
                                            Ndarray *dst) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native scatter requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_scatter_strided_ndarray(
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
  TI_ERROR("Vulkan native strided scatter requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_scatter_dense_field(SNode *src,
                                                Ndarray *indices,
                                                SNode *dst,
                                                int value_type,
                                                std::size_t src_n,
                                                std::size_t dst_n) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native dense field scatter requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_scatter_dense_field_packed(SNode *src,
                                                       Ndarray *indices,
                                                       SNode *dst,
                                                       int value_type,
                                                       std::size_t src_n,
                                                       std::size_t dst_n,
                                                       int lane_count) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR(
      "Vulkan native packed dense field scatter requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_scatter_dense_field_packed_indices_field(
    SNode *src,
    SNode *indices,
    SNode *dst,
    int value_type,
    std::size_t src_n,
    std::size_t indices_n,
    std::size_t dst_n,
    int lane_count) {
  TI_ERROR(
      "Vulkan native packed dense field scatter requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_scatter_dense_field_indices_field(
    SNode *src,
    SNode *indices,
    SNode *dst,
    int value_type,
    std::size_t src_n,
    std::size_t indices_n,
    std::size_t dst_n) {
  TI_ERROR("Vulkan native dense field scatter requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_scatter_add_ndarray(Ndarray *src,
                                                Ndarray *indices,
                                                Ndarray *dst,
                                                int value_type) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native scatter-add requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_scatter_add_member_ndarray(Ndarray *src,
                                                       Ndarray *indices,
                                                       Ndarray *dst,
                                                       int value_type,
                                                       std::size_t offset,
                                                       std::size_t stride) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native strided scatter-add requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_scatter_add_strided_ndarray(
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
  TI_ERROR("Vulkan native strided scatter-add requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_scatter_add_dense_field(SNode *src,
                                                    Ndarray *indices,
                                                    SNode *dst,
                                                    int value_type,
                                                    std::size_t src_n,
                                                    std::size_t dst_n) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native dense field scatter-add requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_scatter_add_dense_field_packed(SNode *src,
                                                           Ndarray *indices,
                                                           SNode *dst,
                                                           int value_type,
                                                           std::size_t src_n,
                                                           std::size_t dst_n,
                                                           int lane_count) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR(
      "Vulkan native packed dense field scatter-add requires "
      "TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_scatter_add_dense_field_packed_indices_field(
    SNode *src,
    SNode *indices,
    SNode *dst,
    int value_type,
    std::size_t src_n,
    std::size_t indices_n,
    std::size_t dst_n,
    int lane_count) {
  TI_ERROR(
      "Vulkan native packed dense field scatter-add requires "
      "TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_scatter_add_dense_field_indices_field(
    SNode *src,
    SNode *indices,
    SNode *dst,
    int value_type,
    std::size_t src_n,
    std::size_t indices_n,
    std::size_t dst_n) {
  TI_ERROR("Vulkan native dense field scatter-add requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_bucket_builder_i32_ndarray(Ndarray *keys,
                                                       Ndarray *values,
                                                       Ndarray *offsets,
                                                       Ndarray *output,
                                                       Ndarray *cursor) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native bucket builder requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_bucket_builder_ndarray(Ndarray *keys,
                                                   Ndarray *values,
                                                   Ndarray *offsets,
                                                   Ndarray *output,
                                                   Ndarray *cursor,
                                                   int value_type) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native bucket builder requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_bucket_builder_dense_field(SNode *keys,
                                                       SNode *values,
                                                       SNode *offsets,
                                                       SNode *output,
                                                       Ndarray *cursor,
                                                       int value_type,
                                                       std::size_t n,
                                                       std::size_t num_bins) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native dense field bucket builder requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_grouped_reduce_i32_atomic_ndarray(Ndarray *keys,
                                                              Ndarray *values,
                                                              Ndarray *output,
                                                              int op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native grouped reduce requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_grouped_reduce_atomic_ndarray(Ndarray *keys,
                                                          Ndarray *values,
                                                          Ndarray *output,
                                                          int value_type,
                                                          int op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native grouped reduce requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_grouped_reduce_atomic_dense_field(
    SNode *keys,
    SNode *values,
    SNode *output,
    int value_type,
    std::size_t n,
    std::size_t num_groups,
    int op) {
  TI_ERROR("Vulkan native dense field grouped reduce requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_grouped_reduce_atomic_member_ndarray(
    Ndarray *keys,
    Ndarray *values,
    Ndarray *output,
    int value_type,
    std::size_t offset,
    std::size_t stride,
    int op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native strided grouped reduce requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_grouped_reduce_atomic_strided_ndarray(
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
  TI_ERROR("Vulkan native strided grouped reduce requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_grouped_reduce_atomic_strided_keys_ndarray(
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
  TI_ERROR("Vulkan native strided grouped reduce requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_grouped_reduce_i32_ndarray(Ndarray *keys,
                                                       Ndarray *values,
                                                       Ndarray *output,
                                                       Ndarray *offsets,
                                                       Ndarray *scratch,
                                                       Ndarray *cursor,
                                                       int op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native grouped reduce requires TI_WITH_VULKAN=ON.");
  return 0;
}

std::size_t Program::vulkan_grouped_reduce_ndarray(Ndarray *keys,
                                                   Ndarray *values,
                                                   Ndarray *output,
                                                   Ndarray *offsets,
                                                   Ndarray *scratch,
                                                   Ndarray *cursor,
                                                   int value_type,
                                                   int op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR("Vulkan native grouped reduce requires TI_WITH_VULKAN=ON.");
  return 0;
}

void Program::vulkan_radix_sort_clear_workspace() {
}

void Program::vulkan_scan_clear_workspace() {
}

void Program::vulkan_compact_clear_workspace() {
}

void Program::vulkan_histogram_clear_workspace() {
}

void Program::vulkan_reduce_clear_workspace() {
}

void Program::vulkan_check_count_clear_workspace() {
}

void Program::vulkan_metric_reduce_clear_workspace() {
}

void Program::vulkan_sparse_algebra_clear_workspace() {
}

void Program::vulkan_transform_clear_workspace() {
}

void Program::vulkan_add_merge_clear_workspace() {
}

void Program::vulkan_indexed_copy_clear_workspace() {
}

void Program::vulkan_scatter_add_clear_workspace() {
}

void Program::vulkan_bucket_builder_clear_workspace() {
}

void Program::vulkan_grouped_reduce_clear_workspace() {
}

void Program::vulkan_clear_primitive_caches() {
}

std::size_t Program::vulkan_radix_sort_workspace_bytes() const {
  return 0;
}

std::size_t Program::vulkan_scan_workspace_bytes() const {
  return 0;
}

std::size_t Program::vulkan_compact_workspace_bytes() const {
  return 0;
}

std::size_t Program::vulkan_histogram_workspace_bytes() const {
  return 0;
}

std::size_t Program::vulkan_reduce_workspace_bytes() const {
  return 0;
}

std::size_t Program::vulkan_check_count_workspace_bytes() const {
  return 0;
}

std::size_t Program::vulkan_metric_reduce_workspace_bytes() const {
  return 0;
}

std::size_t Program::vulkan_sparse_algebra_workspace_bytes() const {
  return 0;
}

std::uint64_t Program::vulkan_sparse_algebra_replay_generation() {
  return 0;
}

std::size_t Program::vulkan_transform_workspace_bytes() const {
  return 0;
}

std::size_t Program::vulkan_add_merge_workspace_bytes() const {
  return 0;
}

std::size_t Program::vulkan_indexed_copy_workspace_bytes() const {
  return 0;
}

std::size_t Program::vulkan_scatter_add_workspace_bytes() const {
  return 0;
}

std::size_t Program::vulkan_bucket_builder_workspace_bytes() const {
  return 0;
}

std::size_t Program::vulkan_grouped_reduce_workspace_bytes() const {
  return 0;
}

void Program::vulkan_radix_sort_cpu_profile_clear() {
}

std::string Program::vulkan_radix_sort_cpu_profile_report() const {
  return "{}";
}

// Preserve the bindings in CPU-only builds, using the same unavailable-backend
// behavior as their checked counterparts. These definitions are in !Vulkan.
std::size_t Program::vulkan_transform_affine_ndarray_trusted(
    Ndarray *src, Ndarray *dst, int value_type, double scale, double bias) {
  return vulkan_transform_affine_ndarray(src, dst, value_type, scale, bias);
}

std::size_t Program::vulkan_transform_affine_strided_ndarray_trusted(
    Ndarray *src, Ndarray *dst, int value_type, std::size_t src_offset,
    std::size_t src_stride, std::size_t dst_offset, std::size_t dst_stride,
    double scale, double bias) {
  return vulkan_transform_affine_strided_ndarray(
      src, dst, value_type, src_offset, src_stride, dst_offset, dst_stride,
      scale, bias);
}

std::size_t Program::vulkan_transform_affine_dense_field_trusted(
    SNode *src, SNode *dst, int value_type, std::size_t n,
    double scale, double bias) {
  return vulkan_transform_affine_dense_field(src, dst, value_type, n, scale, bias);
}

}  // namespace taichi::lang

#endif
