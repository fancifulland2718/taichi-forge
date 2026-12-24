#include "taichi/program/primitives/vulkan/vulkan_primitive_support.h"

#if defined(TI_WITH_VULKAN)

namespace taichi::lang {
using namespace vulkan_primitive_detail;

namespace {
static const uint32_t kSparseAxpyF32Spv[] =
#include "taichi/program/vulkan_sort_shaders/sparse_axpy_f32.comp.spv.h"
    ;
static const uint32_t kSparseDiagonalApplyF32Spv[] =
#include "taichi/program/vulkan_sort_shaders/sparse_diagonal_apply_f32.comp.spv.h"
    ;
static const uint32_t kSparseDiagonalRefreshF32Spv[] =
#include "taichi/program/vulkan_sort_shaders/sparse_diagonal_refresh_f32.comp.spv.h"
    ;
static const uint32_t kSparseBlockCholeskyRefreshF32Spv[] =
#include "taichi/program/vulkan_sort_shaders/sparse_block_cholesky_refresh_f32.comp.spv.h"
    ;
static const uint32_t kSparseBlockCholeskyApplyF32Spv[] =
#include "taichi/program/vulkan_sort_shaders/sparse_block_cholesky_apply_f32.comp.spv.h"
    ;
static const uint32_t kSparseDotPartialF32Spv[] =
#include "taichi/program/vulkan_sort_shaders/sparse_dot_partial_f32.comp.spv.h"
    ;
static const uint32_t kSparseSqrtScalarF32Spv[] =
#include "taichi/program/vulkan_sort_shaders/sparse_sqrt_scalar_f32.comp.spv.h"
    ;
static const uint32_t kSparseScalarDivideF32Spv[] =
#include "taichi/program/vulkan_sort_shaders/sparse_scalar_divide_f32.comp.spv.h"
    ;
static const uint32_t kSparseCgUpdateF32Spv[] =
#include "taichi/program/vulkan_sort_shaders/sparse_cg_update_f32.comp.spv.h"
    ;
static const uint32_t kSparseCgDirectionF32Spv[] =
#include "taichi/program/vulkan_sort_shaders/sparse_cg_direction_f32.comp.spv.h"
    ;
static const uint32_t kSparseConvergenceF32Spv[] =
#include "taichi/program/vulkan_sort_shaders/sparse_convergence_f32.comp.spv.h"
    ;
static const uint32_t kSparseMinresScalarF32Spv[] =
#include "taichi/program/vulkan_sort_shaders/sparse_minres_scalar_f32.comp.spv.h"
    ;
static const uint32_t kSparseMinresVectorStateF32Spv[] =
#include "taichi/program/vulkan_sort_shaders/sparse_minres_vector_state_f32.comp.spv.h"
    ;
static const uint32_t kSparseMinresCommitF32Spv[] =
#include "taichi/program/vulkan_sort_shaders/sparse_minres_commit_f32.comp.spv.h"
    ;
static const uint32_t kSparseBicgstabScalarF32Spv[] =
#include "taichi/program/vulkan_sort_shaders/sparse_bicgstab_scalar_f32.comp.spv.h"
    ;
static const uint32_t kSparseBicgstabDirectionF32Spv[] =
#include "taichi/program/vulkan_sort_shaders/sparse_bicgstab_direction_f32.comp.spv.h"
    ;
static const uint32_t kSparseBicgstabIntermediateF32Spv[] =
#include "taichi/program/vulkan_sort_shaders/sparse_bicgstab_intermediate_f32.comp.spv.h"
    ;
static const uint32_t kSparseBicgstabCommitF32Spv[] =
#include "taichi/program/vulkan_sort_shaders/sparse_bicgstab_commit_f32.comp.spv.h"
    ;
static const uint32_t kSparseBicgstabReconcileF32Spv[] =
#include "taichi/program/vulkan_sort_shaders/sparse_bicgstab_reconcile_f32.comp.spv.h"
    ;
static const uint32_t kSparseGmresMultiDotPartialF32Spv[] =
#include "taichi/program/vulkan_sort_shaders/sparse_gmres_multi_dot_partial_f32.comp.spv.h"
    ;
static const uint32_t kSparseGmresMultiDotFinalF32Spv[] =
#include "taichi/program/vulkan_sort_shaders/sparse_gmres_multi_dot_final_f32.comp.spv.h"
    ;
static const uint32_t kSparseGmresProjectionF32Spv[] =
#include "taichi/program/vulkan_sort_shaders/sparse_gmres_projection_f32.comp.spv.h"
    ;
static const uint32_t kSparseGmresBasisF32Spv[] =
#include "taichi/program/vulkan_sort_shaders/sparse_gmres_basis_f32.comp.spv.h"
    ;
static const uint32_t kSparseGmresCombineF32Spv[] =
#include "taichi/program/vulkan_sort_shaders/sparse_gmres_combine_f32.comp.spv.h"
    ;
static const uint32_t kSparseGmresScalarF32Spv[] =
#include "taichi/program/vulkan_sort_shaders/sparse_gmres_scalar_f32.comp.spv.h"
    ;
static const uint32_t kSparseTripletPackF32Spv[] =
#include "taichi/program/vulkan_sort_shaders/sparse_triplet_pack_f32.comp.spv.h"
    ;
static const uint32_t kSparseTripletPackPackedF32Spv[] =
#include "taichi/program/vulkan_sort_shaders/sparse_triplet_pack_packed_f32.comp.spv.h"
    ;
static const uint32_t kSparseSegmentFlagsU64Spv[] =
#include "taichi/program/vulkan_sort_shaders/sparse_segment_flags_u64.comp.spv.h"
    ;
static const uint32_t kSparseSegmentScatterU64Spv[] =
#include "taichi/program/vulkan_sort_shaders/sparse_segment_scatter_u64.comp.spv.h"
    ;
static const uint32_t kSparseSegmentReduceF32Spv[] =
#include "taichi/program/vulkan_sort_shaders/sparse_segment_reduce_f32.comp.spv.h"
    ;
static const uint32_t kSparseCsrFinalizeU64Spv[] =
#include "taichi/program/vulkan_sort_shaders/sparse_csr_finalize_u64.comp.spv.h"
    ;
static const uint32_t kSparseAssemblyFinalizeControlSpv[] =
#include "taichi/program/vulkan_sort_shaders/sparse_assembly_finalize_control.comp.spv.h"
    ;
static const uint32_t kCsrSpmvF32Spv[] =
#include "taichi/program/vulkan_sort_shaders/csr_spmv_f32.comp.spv.h"
    ;
static const uint32_t kBsrSpmvF32Spv[] =
#include "taichi/program/vulkan_sort_shaders/bsr_spmv_f32.comp.spv.h"
    ;

struct VulkanSparseAlgebraCache {
  Device *device{nullptr};
  std::uint64_t replay_generation{1};
  size_t partial_capacity{0};
  size_t cached_bytes{0};
  DeviceAllocation partial{kDeviceNullAllocation};
  std::unique_ptr<Pipeline> csr_spmv_f32;
  std::unique_ptr<Pipeline> bsr_spmv_f32;
  std::unique_ptr<Pipeline> sparse_axpy_f32;
  std::unique_ptr<Pipeline> sparse_diagonal_apply_f32;
  std::unique_ptr<Pipeline> sparse_diagonal_refresh_f32;
  std::unique_ptr<Pipeline> sparse_block_cholesky_refresh_f32;
  std::unique_ptr<Pipeline> sparse_block_cholesky_apply_f32;
  std::unique_ptr<Pipeline> sparse_dot_partial_f32;
  std::unique_ptr<Pipeline> sparse_sqrt_scalar_f32;
  std::unique_ptr<Pipeline> sparse_scalar_divide_f32;
  std::unique_ptr<Pipeline> sparse_cg_update_f32;
  std::unique_ptr<Pipeline> sparse_cg_direction_f32;
  std::unique_ptr<Pipeline> sparse_convergence_f32;
  std::unique_ptr<Pipeline> sparse_minres_scalar_f32;
  std::unique_ptr<Pipeline> sparse_minres_vector_state_f32;
  std::unique_ptr<Pipeline> sparse_minres_commit_f32;
  std::unique_ptr<Pipeline> sparse_bicgstab_scalar_f32;
  std::unique_ptr<Pipeline> sparse_bicgstab_direction_f32;
  std::unique_ptr<Pipeline> sparse_bicgstab_intermediate_f32;
  std::unique_ptr<Pipeline> sparse_bicgstab_commit_f32;
  std::unique_ptr<Pipeline> sparse_bicgstab_reconcile_f32;
  std::unique_ptr<Pipeline> sparse_gmres_multi_dot_partial_f32;
  std::unique_ptr<Pipeline> sparse_gmres_multi_dot_final_f32;
  std::unique_ptr<Pipeline> sparse_gmres_projection_f32;
  std::unique_ptr<Pipeline> sparse_gmres_basis_f32;
  std::unique_ptr<Pipeline> sparse_gmres_combine_f32;
  std::unique_ptr<Pipeline> sparse_gmres_scalar_f32;
  std::unique_ptr<Pipeline> sparse_triplet_pack_f32;
  std::unique_ptr<Pipeline> sparse_triplet_pack_packed_f32;
  std::unique_ptr<Pipeline> sparse_segment_flags_u64;
  std::unique_ptr<Pipeline> sparse_segment_scatter_u64;
  std::unique_ptr<Pipeline> sparse_segment_reduce_f32;
  std::unique_ptr<Pipeline> sparse_csr_finalize_u64;
  std::unique_ptr<Pipeline> sparse_assembly_finalize_control;
  VulkanResourceSetReplayRing<5> csr_spmv_bindings;
  VulkanResourceSetReplayRing<5> bsr_spmv_bindings;
  VulkanResourceSetReplayRing<2> sparse_axpy_bindings;
  VulkanResourceSetReplayRing<3> sparse_diagonal_apply_bindings;
  VulkanResourceSetReplayRing<4> sparse_diagonal_refresh_bindings;
  VulkanResourceSetReplayRing<4> sparse_block_cholesky_refresh_bindings;
  VulkanResourceSetReplayRing<3> sparse_block_cholesky_apply_bindings;
  VulkanResourceSetReplayRing<3> sparse_dot_partial_bindings;
  VulkanResourceSetReplayRing<1> sparse_sqrt_scalar_bindings;
  VulkanResourceSetReplayRing<4> sparse_scalar_divide_bindings;
  VulkanResourceSetReplayRing<5> sparse_cg_update_bindings;
  VulkanResourceSetReplayRing<3> sparse_cg_direction_bindings;
  VulkanResourceSetReplayRing<4> sparse_convergence_bindings;
  VulkanResourceSetReplayRing<4> sparse_minres_scalar_bindings;
  VulkanResourceSetReplayRing<3> sparse_minres_vector_state_bindings;
  VulkanResourceSetReplayRing<9> sparse_minres_commit_bindings;
  VulkanResourceSetReplayRing<7> sparse_triplet_pack_bindings;
  VulkanResourceSetReplayRing<5> sparse_bicgstab_scalar_bindings;
  VulkanResourceSetReplayRing<4> sparse_bicgstab_direction_bindings;
  VulkanResourceSetReplayRing<4> sparse_bicgstab_intermediate_bindings;
  VulkanResourceSetReplayRing<7> sparse_bicgstab_commit_bindings;
  VulkanResourceSetReplayRing<7> sparse_bicgstab_reconcile_bindings;
  VulkanResourceSetReplayRing<4> sparse_gmres_multi_dot_partial_bindings;
  VulkanResourceSetReplayRing<3> sparse_gmres_multi_dot_final_bindings;
  VulkanResourceSetReplayRing<5> sparse_gmres_projection_bindings;
  VulkanResourceSetReplayRing<4> sparse_gmres_basis_bindings;
  VulkanResourceSetReplayRing<4> sparse_gmres_combine_bindings;
  VulkanResourceSetReplayRing<10> sparse_gmres_scalar_bindings;
  VulkanResourceSetReplayRing<5> sparse_triplet_pack_packed_bindings;
  VulkanResourceSetReplayRing<4> sparse_segment_flags_bindings;
  VulkanResourceSetReplayRing<6> sparse_segment_scatter_bindings;
  VulkanResourceSetReplayRing<5> sparse_segment_reduce_bindings;
  VulkanResourceSetReplayRing<5> sparse_csr_finalize_bindings;
  VulkanResourceSetReplayRing<2> sparse_assembly_finalize_control_bindings;
  VulkanCommandReplayCache csr_spmv_command_replay;
  VulkanCommandReplayCache bsr_spmv_command_replay;
  VulkanCommandReplayCache sparse_axpy_command_replay;
  VulkanCommandReplayCache sparse_diagonal_apply_command_replay;
  VulkanCommandReplayCache sparse_diagonal_refresh_command_replay;
  VulkanCommandReplayCache sparse_block_cholesky_refresh_command_replay;
  VulkanCommandReplayCache sparse_block_cholesky_apply_command_replay;
  VulkanCommandReplayCache sparse_dot_partial_command_replay;
  VulkanCommandReplayCache sparse_sqrt_scalar_command_replay;
  VulkanCommandReplayCache sparse_scalar_divide_command_replay;
  VulkanCommandReplayCache sparse_cg_update_command_replay;
  VulkanCommandReplayCache sparse_cg_direction_command_replay;
  VulkanCommandReplayCache sparse_convergence_command_replay;
  VulkanCommandReplayCache sparse_minres_scalar_command_replay;
  VulkanCommandReplayCache sparse_minres_vector_state_command_replay;
  VulkanCommandReplayCache sparse_minres_commit_command_replay;
  VulkanCommandReplayCache sparse_triplet_pack_command_replay;
  VulkanCommandReplayCache sparse_bicgstab_scalar_command_replay;
  VulkanCommandReplayCache sparse_bicgstab_direction_command_replay;
  VulkanCommandReplayCache sparse_bicgstab_intermediate_command_replay;
  VulkanCommandReplayCache sparse_bicgstab_commit_command_replay;
  VulkanCommandReplayCache sparse_bicgstab_reconcile_command_replay;
  VulkanCommandReplayCache sparse_gmres_multi_dot_partial_command_replay;
  VulkanCommandReplayCache sparse_gmres_multi_dot_final_command_replay;
  VulkanCommandReplayCache sparse_gmres_projection_command_replay;
  VulkanCommandReplayCache sparse_gmres_basis_command_replay;
  VulkanCommandReplayCache sparse_gmres_combine_command_replay;
  VulkanCommandReplayCache sparse_gmres_scalar_command_replay;
  VulkanCommandReplayCache sparse_triplet_pack_packed_command_replay;
  VulkanCommandReplayCache sparse_segment_flags_command_replay;
  VulkanCommandReplayCache sparse_segment_scatter_command_replay;
  VulkanCommandReplayCache sparse_segment_reduce_command_replay;
  VulkanCommandReplayCache sparse_csr_finalize_command_replay;
  VulkanCommandReplayCache sparse_assembly_finalize_control_command_replay;

  void reset_resource_sets() {
    ++replay_generation;
    csr_spmv_bindings.reset();
    bsr_spmv_bindings.reset();
    sparse_axpy_bindings.reset();
    sparse_diagonal_apply_bindings.reset();
    sparse_diagonal_refresh_bindings.reset();
    sparse_block_cholesky_refresh_bindings.reset();
    sparse_block_cholesky_apply_bindings.reset();
    sparse_dot_partial_bindings.reset();
    sparse_sqrt_scalar_bindings.reset();
    sparse_scalar_divide_bindings.reset();
    sparse_cg_update_bindings.reset();
    sparse_cg_direction_bindings.reset();
    sparse_convergence_bindings.reset();
    sparse_minres_scalar_bindings.reset();
    sparse_minres_vector_state_bindings.reset();
    sparse_minres_commit_bindings.reset();
    sparse_triplet_pack_bindings.reset();
    sparse_bicgstab_scalar_bindings.reset();
    sparse_bicgstab_direction_bindings.reset();
    sparse_bicgstab_intermediate_bindings.reset();
    sparse_bicgstab_commit_bindings.reset();
    sparse_bicgstab_reconcile_bindings.reset();
    sparse_gmres_multi_dot_partial_bindings.reset();
    sparse_gmres_multi_dot_final_bindings.reset();
    sparse_gmres_projection_bindings.reset();
    sparse_gmres_basis_bindings.reset();
    sparse_gmres_combine_bindings.reset();
    sparse_gmres_scalar_bindings.reset();
    sparse_triplet_pack_packed_bindings.reset();
    sparse_segment_flags_bindings.reset();
    sparse_segment_scatter_bindings.reset();
    sparse_segment_reduce_bindings.reset();
    sparse_csr_finalize_bindings.reset();
    sparse_assembly_finalize_control_bindings.reset();
    csr_spmv_command_replay.reset();
    bsr_spmv_command_replay.reset();
    sparse_axpy_command_replay.reset();
    sparse_diagonal_apply_command_replay.reset();
    sparse_diagonal_refresh_command_replay.reset();
    sparse_block_cholesky_refresh_command_replay.reset();
    sparse_block_cholesky_apply_command_replay.reset();
    sparse_dot_partial_command_replay.reset();
    sparse_sqrt_scalar_command_replay.reset();
    sparse_scalar_divide_command_replay.reset();
    sparse_cg_update_command_replay.reset();
    sparse_cg_direction_command_replay.reset();
    sparse_convergence_command_replay.reset();
    sparse_minres_scalar_command_replay.reset();
    sparse_minres_vector_state_command_replay.reset();
    sparse_minres_commit_command_replay.reset();
    sparse_triplet_pack_command_replay.reset();
    sparse_bicgstab_scalar_command_replay.reset();
    sparse_bicgstab_direction_command_replay.reset();
    sparse_bicgstab_intermediate_command_replay.reset();
    sparse_bicgstab_commit_command_replay.reset();
    sparse_bicgstab_reconcile_command_replay.reset();
    sparse_gmres_multi_dot_partial_command_replay.reset();
    sparse_gmres_multi_dot_final_command_replay.reset();
    sparse_gmres_projection_command_replay.reset();
    sparse_gmres_basis_command_replay.reset();
    sparse_gmres_combine_command_replay.reset();
    sparse_gmres_scalar_command_replay.reset();
    sparse_triplet_pack_packed_command_replay.reset();
    sparse_segment_flags_command_replay.reset();
    sparse_segment_scatter_command_replay.reset();
    sparse_segment_reduce_command_replay.reset();
    sparse_csr_finalize_command_replay.reset();
    sparse_assembly_finalize_control_command_replay.reset();
  }

  void clear_allocs() {
    reset_resource_sets();
    if (device && partial != kDeviceNullAllocation) {
      device->dealloc_memory(partial);
    }
    partial = kDeviceNullAllocation;
    partial_capacity = 0;
    cached_bytes = 0;
  }

  ~VulkanSparseAlgebraCache() {
    clear_allocs();
  }

  size_t allocated_bytes() const noexcept {
    return cached_bytes;
  }

  void reset_pipelines() {
    csr_spmv_f32.reset();
    bsr_spmv_f32.reset();
    sparse_axpy_f32.reset();
    sparse_diagonal_apply_f32.reset();
    sparse_diagonal_refresh_f32.reset();
    sparse_block_cholesky_refresh_f32.reset();
    sparse_block_cholesky_apply_f32.reset();
    sparse_dot_partial_f32.reset();
    sparse_sqrt_scalar_f32.reset();
    sparse_scalar_divide_f32.reset();
    sparse_cg_update_f32.reset();
    sparse_cg_direction_f32.reset();
    sparse_convergence_f32.reset();
    sparse_minres_scalar_f32.reset();
    sparse_minres_vector_state_f32.reset();
    sparse_minres_commit_f32.reset();
    sparse_bicgstab_scalar_f32.reset();
    sparse_bicgstab_direction_f32.reset();
    sparse_bicgstab_intermediate_f32.reset();
    sparse_bicgstab_commit_f32.reset();
    sparse_bicgstab_reconcile_f32.reset();
    sparse_gmres_multi_dot_partial_f32.reset();
    sparse_gmres_multi_dot_final_f32.reset();
    sparse_gmres_projection_f32.reset();
    sparse_gmres_basis_f32.reset();
    sparse_gmres_combine_f32.reset();
    sparse_gmres_scalar_f32.reset();
    sparse_triplet_pack_f32.reset();
    sparse_triplet_pack_packed_f32.reset();
    sparse_segment_flags_u64.reset();
    sparse_segment_scatter_u64.reset();
    sparse_segment_reduce_f32.reset();
    sparse_csr_finalize_u64.reset();
    sparse_assembly_finalize_control.reset();
    clear_allocs();
  }

 void ensure_device(Device *dev) {
    if (device == dev) {
      return;
    }
    if (device && device != dev) {
      reset_pipelines();
    }
    device = dev;
  }

  Pipeline *csr_spmv_pipeline(Device *dev) {
    ensure_device(dev);
    if (!csr_spmv_f32) {
      csr_spmv_f32 = create_pipeline_from_spv(
          dev, kCsrSpmvF32Spv, sizeof(kCsrSpmvF32Spv),
          "vulkan_csr_spmv_f32");
    }
    return csr_spmv_f32.get();
  }

  Pipeline *bsr_spmv_pipeline(Device *dev) {
    ensure_device(dev);
    if (!bsr_spmv_f32) {
      bsr_spmv_f32 = create_pipeline_from_spv(
          dev, kBsrSpmvF32Spv, sizeof(kBsrSpmvF32Spv),
          "vulkan_bsr_spmv_f32");
    }
    return bsr_spmv_f32.get();
  }

  Pipeline *sparse_axpy_pipeline(Device *dev) {
    ensure_device(dev);
    if (!sparse_axpy_f32) {
      sparse_axpy_f32 = create_pipeline_from_spv(
          dev, kSparseAxpyF32Spv, sizeof(kSparseAxpyF32Spv),
          "vulkan_sparse_axpy_f32");
    }
    return sparse_axpy_f32.get();
  }

  Pipeline *sparse_diagonal_apply_pipeline(Device *dev) {
    ensure_device(dev);
    if (!sparse_diagonal_apply_f32) {
      sparse_diagonal_apply_f32 = create_pipeline_from_spv(
          dev, kSparseDiagonalApplyF32Spv,
          sizeof(kSparseDiagonalApplyF32Spv),
          "vulkan_sparse_diagonal_apply_f32");
    }
    return sparse_diagonal_apply_f32.get();
  }

  Pipeline *sparse_diagonal_refresh_pipeline(Device *dev) {
    ensure_device(dev);
    if (!sparse_diagonal_refresh_f32) {
      sparse_diagonal_refresh_f32 = create_pipeline_from_spv(
          dev, kSparseDiagonalRefreshF32Spv,
          sizeof(kSparseDiagonalRefreshF32Spv),
          "vulkan_sparse_diagonal_refresh_f32");
    }
    return sparse_diagonal_refresh_f32.get();
  }

  Pipeline *sparse_block_cholesky_refresh_pipeline(Device *dev) {
    ensure_device(dev);
    if (!sparse_block_cholesky_refresh_f32) {
      sparse_block_cholesky_refresh_f32 = create_pipeline_from_spv(
          dev, kSparseBlockCholeskyRefreshF32Spv,
          sizeof(kSparseBlockCholeskyRefreshF32Spv),
          "vulkan_sparse_block_cholesky_refresh_f32");
    }
    return sparse_block_cholesky_refresh_f32.get();
  }

  Pipeline *sparse_block_cholesky_apply_pipeline(Device *dev) {
    ensure_device(dev);
    if (!sparse_block_cholesky_apply_f32) {
      sparse_block_cholesky_apply_f32 = create_pipeline_from_spv(
          dev, kSparseBlockCholeskyApplyF32Spv,
          sizeof(kSparseBlockCholeskyApplyF32Spv),
          "vulkan_sparse_block_cholesky_apply_f32");
    }
    return sparse_block_cholesky_apply_f32.get();
  }

  Pipeline *sparse_dot_partial_pipeline(Device *dev) {
    ensure_device(dev);
    if (!sparse_dot_partial_f32) {
      sparse_dot_partial_f32 = create_pipeline_from_spv(
          dev, kSparseDotPartialF32Spv, sizeof(kSparseDotPartialF32Spv),
          "vulkan_sparse_dot_partial_f32");
    }
    return sparse_dot_partial_f32.get();
  }

  Pipeline *sparse_sqrt_scalar_pipeline(Device *dev) {
    ensure_device(dev);
    if (!sparse_sqrt_scalar_f32) {
      sparse_sqrt_scalar_f32 = create_pipeline_from_spv(
          dev, kSparseSqrtScalarF32Spv, sizeof(kSparseSqrtScalarF32Spv),
          "vulkan_sparse_sqrt_scalar_f32");
    }
    return sparse_sqrt_scalar_f32.get();
  }

  Pipeline *sparse_scalar_divide_pipeline(Device *dev) {
    ensure_device(dev);
    if (!sparse_scalar_divide_f32) {
      sparse_scalar_divide_f32 = create_pipeline_from_spv(
          dev, kSparseScalarDivideF32Spv,
          sizeof(kSparseScalarDivideF32Spv),
          "vulkan_sparse_scalar_divide_f32");
    }
    return sparse_scalar_divide_f32.get();
  }

  Pipeline *sparse_cg_update_pipeline(Device *dev) {
    ensure_device(dev);
    if (!sparse_cg_update_f32) {
      sparse_cg_update_f32 = create_pipeline_from_spv(
          dev, kSparseCgUpdateF32Spv, sizeof(kSparseCgUpdateF32Spv),
          "vulkan_sparse_cg_update_f32");
    }
    return sparse_cg_update_f32.get();
  }

  Pipeline *sparse_cg_direction_pipeline(Device *dev) {
    ensure_device(dev);
    if (!sparse_cg_direction_f32) {
      sparse_cg_direction_f32 = create_pipeline_from_spv(
          dev, kSparseCgDirectionF32Spv,
          sizeof(kSparseCgDirectionF32Spv),
          "vulkan_sparse_cg_direction_f32");
    }
    return sparse_cg_direction_f32.get();
  }

  Pipeline *sparse_convergence_pipeline(Device *dev) {
    ensure_device(dev);
    if (!sparse_convergence_f32) {
      sparse_convergence_f32 = create_pipeline_from_spv(
          dev, kSparseConvergenceF32Spv, sizeof(kSparseConvergenceF32Spv),
          "vulkan_sparse_convergence_f32");
    }
    return sparse_convergence_f32.get();
  }

  Pipeline *sparse_minres_scalar_pipeline(Device *dev) {
    ensure_device(dev);
    if (!sparse_minres_scalar_f32) {
      sparse_minres_scalar_f32 = create_pipeline_from_spv(
          dev, kSparseMinresScalarF32Spv,
          sizeof(kSparseMinresScalarF32Spv),
          "vulkan_sparse_minres_scalar_f32");
    }
    return sparse_minres_scalar_f32.get();
  }

  Pipeline *sparse_minres_vector_state_pipeline(Device *dev) {
    ensure_device(dev);
    if (!sparse_minres_vector_state_f32) {
      sparse_minres_vector_state_f32 = create_pipeline_from_spv(
          dev, kSparseMinresVectorStateF32Spv,
          sizeof(kSparseMinresVectorStateF32Spv),
          "vulkan_sparse_minres_vector_state_f32");
    }
    return sparse_minres_vector_state_f32.get();
  }

  Pipeline *sparse_minres_commit_pipeline(Device *dev) {
    ensure_device(dev);
    if (!sparse_minres_commit_f32) {
      sparse_minres_commit_f32 = create_pipeline_from_spv(
          dev, kSparseMinresCommitF32Spv,
          sizeof(kSparseMinresCommitF32Spv),
          "vulkan_sparse_minres_commit_f32");
    }
    return sparse_minres_commit_f32.get();
  }

  Pipeline *sparse_bicgstab_scalar_pipeline(Device *dev) {
    ensure_device(dev);
    if (!sparse_bicgstab_scalar_f32) {
      sparse_bicgstab_scalar_f32 = create_pipeline_from_spv(
          dev, kSparseBicgstabScalarF32Spv,
          sizeof(kSparseBicgstabScalarF32Spv),
          "vulkan_sparse_bicgstab_scalar_f32");
    }
    return sparse_bicgstab_scalar_f32.get();
  }
  Pipeline *sparse_bicgstab_direction_pipeline(Device *dev) {
    ensure_device(dev);
    if (!sparse_bicgstab_direction_f32) {
      sparse_bicgstab_direction_f32 = create_pipeline_from_spv(
          dev, kSparseBicgstabDirectionF32Spv,
          sizeof(kSparseBicgstabDirectionF32Spv),
          "vulkan_sparse_bicgstab_direction_f32");
    }
    return sparse_bicgstab_direction_f32.get();
  }
  Pipeline *sparse_bicgstab_intermediate_pipeline(Device *dev) {
    ensure_device(dev);
    if (!sparse_bicgstab_intermediate_f32) {
      sparse_bicgstab_intermediate_f32 = create_pipeline_from_spv(
          dev, kSparseBicgstabIntermediateF32Spv,
          sizeof(kSparseBicgstabIntermediateF32Spv),
          "vulkan_sparse_bicgstab_intermediate_f32");
    }
    return sparse_bicgstab_intermediate_f32.get();
  }
  Pipeline *sparse_bicgstab_commit_pipeline(Device *dev) {
    ensure_device(dev);
    if (!sparse_bicgstab_commit_f32) {
      sparse_bicgstab_commit_f32 = create_pipeline_from_spv(
          dev, kSparseBicgstabCommitF32Spv,
          sizeof(kSparseBicgstabCommitF32Spv),
          "vulkan_sparse_bicgstab_commit_f32");
    }
    return sparse_bicgstab_commit_f32.get();
  }
  Pipeline *sparse_bicgstab_reconcile_pipeline(Device *dev) {
    ensure_device(dev);
    if (!sparse_bicgstab_reconcile_f32) {
      sparse_bicgstab_reconcile_f32 = create_pipeline_from_spv(
          dev, kSparseBicgstabReconcileF32Spv,
          sizeof(kSparseBicgstabReconcileF32Spv),
          "vulkan_sparse_bicgstab_reconcile_f32");
    }
    return sparse_bicgstab_reconcile_f32.get();
  }

  Pipeline *sparse_gmres_multi_dot_partial_pipeline(Device *dev) {
    ensure_device(dev);
    if (!sparse_gmres_multi_dot_partial_f32) {
      sparse_gmres_multi_dot_partial_f32 = create_pipeline_from_spv(
          dev, kSparseGmresMultiDotPartialF32Spv,
          sizeof(kSparseGmresMultiDotPartialF32Spv),
          "vulkan_sparse_gmres_multi_dot_partial_f32");
    }
    return sparse_gmres_multi_dot_partial_f32.get();
  }
  Pipeline *sparse_gmres_multi_dot_final_pipeline(Device *dev) {
    ensure_device(dev);
    if (!sparse_gmres_multi_dot_final_f32) {
      sparse_gmres_multi_dot_final_f32 = create_pipeline_from_spv(
          dev, kSparseGmresMultiDotFinalF32Spv,
          sizeof(kSparseGmresMultiDotFinalF32Spv),
          "vulkan_sparse_gmres_multi_dot_final_f32");
    }
    return sparse_gmres_multi_dot_final_f32.get();
  }
  Pipeline *sparse_gmres_projection_pipeline(Device *dev) {
    ensure_device(dev);
    if (!sparse_gmres_projection_f32) {
      sparse_gmres_projection_f32 = create_pipeline_from_spv(
          dev, kSparseGmresProjectionF32Spv,
          sizeof(kSparseGmresProjectionF32Spv),
          "vulkan_sparse_gmres_projection_f32");
    }
    return sparse_gmres_projection_f32.get();
  }
  Pipeline *sparse_gmres_basis_pipeline(Device *dev) {
    ensure_device(dev);
    if (!sparse_gmres_basis_f32) {
      sparse_gmres_basis_f32 = create_pipeline_from_spv(
          dev, kSparseGmresBasisF32Spv, sizeof(kSparseGmresBasisF32Spv),
          "vulkan_sparse_gmres_basis_f32");
    }
    return sparse_gmres_basis_f32.get();
  }
  Pipeline *sparse_gmres_combine_pipeline(Device *dev) {
    ensure_device(dev);
    if (!sparse_gmres_combine_f32) {
      sparse_gmres_combine_f32 = create_pipeline_from_spv(
          dev, kSparseGmresCombineF32Spv,
          sizeof(kSparseGmresCombineF32Spv),
          "vulkan_sparse_gmres_combine_f32");
    }
    return sparse_gmres_combine_f32.get();
  }
  Pipeline *sparse_gmres_scalar_pipeline(Device *dev) {
    ensure_device(dev);
    if (!sparse_gmres_scalar_f32) {
      sparse_gmres_scalar_f32 = create_pipeline_from_spv(
          dev, kSparseGmresScalarF32Spv,
          sizeof(kSparseGmresScalarF32Spv),
          "vulkan_sparse_gmres_scalar_f32");
    }
    return sparse_gmres_scalar_f32.get();
  }

  Pipeline *sparse_triplet_pack_pipeline(Device *dev) {
    ensure_device(dev);
    if (!sparse_triplet_pack_f32) {
      sparse_triplet_pack_f32 = create_pipeline_from_spv(
          dev, kSparseTripletPackF32Spv, sizeof(kSparseTripletPackF32Spv),
          "vulkan_sparse_triplet_pack_f32");
    }
    return sparse_triplet_pack_f32.get();
  }

  Pipeline *sparse_triplet_pack_packed_pipeline(Device *dev) {
    ensure_device(dev);
    if (!sparse_triplet_pack_packed_f32) {
      sparse_triplet_pack_packed_f32 = create_pipeline_from_spv(
          dev, kSparseTripletPackPackedF32Spv,
          sizeof(kSparseTripletPackPackedF32Spv),
          "vulkan_sparse_triplet_pack_packed_f32");
    }
    return sparse_triplet_pack_packed_f32.get();
  }

  Pipeline *sparse_segment_flags_pipeline(Device *dev) {
    ensure_device(dev);
    if (!sparse_segment_flags_u64) {
      sparse_segment_flags_u64 = create_pipeline_from_spv(
          dev, kSparseSegmentFlagsU64Spv,
          sizeof(kSparseSegmentFlagsU64Spv),
          "vulkan_sparse_segment_flags_u64");
    }
    return sparse_segment_flags_u64.get();
  }

  Pipeline *sparse_segment_scatter_pipeline(Device *dev) {
    ensure_device(dev);
    if (!sparse_segment_scatter_u64) {
      sparse_segment_scatter_u64 = create_pipeline_from_spv(
          dev, kSparseSegmentScatterU64Spv,
          sizeof(kSparseSegmentScatterU64Spv),
          "vulkan_sparse_segment_scatter_u64");
    }
    return sparse_segment_scatter_u64.get();
  }

  Pipeline *sparse_segment_reduce_pipeline(Device *dev) {
    ensure_device(dev);
    if (!sparse_segment_reduce_f32) {
      sparse_segment_reduce_f32 = create_pipeline_from_spv(
          dev, kSparseSegmentReduceF32Spv,
          sizeof(kSparseSegmentReduceF32Spv),
          "vulkan_sparse_segment_reduce_f32");
    }
    return sparse_segment_reduce_f32.get();
  }

  Pipeline *sparse_csr_finalize_pipeline(Device *dev) {
    ensure_device(dev);
    if (!sparse_csr_finalize_u64) {
      sparse_csr_finalize_u64 = create_pipeline_from_spv(
          dev, kSparseCsrFinalizeU64Spv,
          sizeof(kSparseCsrFinalizeU64Spv),
          "vulkan_sparse_csr_finalize_u64");
    }
    return sparse_csr_finalize_u64.get();
  }

  Pipeline *sparse_assembly_finalize_control_pipeline(Device *dev) {
    ensure_device(dev);
    if (!sparse_assembly_finalize_control) {
      sparse_assembly_finalize_control = create_pipeline_from_spv(
          dev, kSparseAssemblyFinalizeControlSpv,
          sizeof(kSparseAssemblyFinalizeControlSpv),
          "vulkan_sparse_assembly_finalize_control");
    }
    return sparse_assembly_finalize_control.get();
  }

  DeviceAllocation alloc_storage(size_t bytes) {
    DeviceAllocation alloc{kDeviceNullAllocation};
    Device::AllocParams params;
    params.size = bytes;
    params.usage = AllocUsage::Storage;
    RhiResult res = device->allocate_memory(params, &alloc);
    TI_ERROR_IF(res != RhiResult::success,
                "Failed to allocate Vulkan sparse algebra workspace: "
                "RhiResult({})",
                res);
    return alloc;
  }

  bool needs_partial_realloc(size_t bytes) const {
    return partial_capacity < bytes;
  }

  bool has_workspace_allocs() const {
    return partial != kDeviceNullAllocation;
  }

  void clear_partial_alloc() {
    ++replay_generation;
    sparse_dot_partial_bindings.reset();
    sparse_dot_partial_command_replay.reset();
    if (device && partial != kDeviceNullAllocation) {
      device->dealloc_memory(partial);
    }
    partial = kDeviceNullAllocation;
    partial_capacity = 0;
    cached_bytes = 0;
  }

  void ensure_partial(size_t bytes) {
    if (bytes == 0 || !needs_partial_realloc(bytes)) {
      cached_bytes = partial_capacity;
      return;
    }
    clear_partial_alloc();
    partial = alloc_storage(bytes);
    partial_capacity = bytes;
    cached_bytes = partial_capacity;
  }

  VulkanReplayResourceSet<5> bind_csr_spmv(
      Program *program,
      DeviceAllocation row_offsets,
      size_t row_offsets_bytes,
      DeviceAllocation column_indices,
      size_t column_indices_bytes,
      DeviceAllocation values,
      size_t values_bytes,
      DeviceAllocation x,
      size_t x_bytes,
      DeviceAllocation y,
      size_t y_bytes) {
    return csr_spmv_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 5>{
            rw_buffer_request(row_offsets, 0, row_offsets_bytes),
            rw_buffer_request(column_indices, 0, column_indices_bytes),
            rw_buffer_request(values, 0, values_bytes),
            rw_buffer_request(x, 0, x_bytes),
            rw_buffer_request(y, 0, y_bytes)});
  }

  VulkanReplayResourceSet<5> bind_bsr_spmv(
      Program *program,
      DeviceAllocation row_offsets,
      size_t row_offsets_bytes,
      DeviceAllocation column_indices,
      size_t column_indices_bytes,
      DeviceAllocation values,
      size_t values_bytes,
      DeviceAllocation x,
      size_t x_bytes,
      DeviceAllocation y,
      size_t y_bytes) {
    return bsr_spmv_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 5>{
            rw_buffer_request(row_offsets, 0, row_offsets_bytes),
            rw_buffer_request(column_indices, 0, column_indices_bytes),
            rw_buffer_request(values, 0, values_bytes),
            rw_buffer_request(x, 0, x_bytes),
            rw_buffer_request(y, 0, y_bytes)});
  }

  VulkanReplayResourceSet<2> bind_sparse_axpy(Program *program,
                                               DeviceAllocation x,
                                               size_t x_bytes,
                                               DeviceAllocation y,
                                               size_t y_bytes) {
    return sparse_axpy_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 2>{
            rw_buffer_request(x, 0, x_bytes),
            rw_buffer_request(y, 0, y_bytes)});
  }

  VulkanReplayResourceSet<3> bind_sparse_diagonal_apply(
      Program *program,
      DeviceAllocation inverse_diagonal,
      size_t inverse_bytes,
      DeviceAllocation input,
      size_t input_bytes,
      DeviceAllocation output,
      size_t output_bytes) {
    return sparse_diagonal_apply_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 3>{
            rw_buffer_request(inverse_diagonal, 0, inverse_bytes),
            rw_buffer_request(input, 0, input_bytes),
            rw_buffer_request(output, 0, output_bytes)});
  }

  VulkanReplayResourceSet<4> bind_sparse_diagonal_refresh(
      Program *program,
      DeviceAllocation values,
      size_t values_bytes,
      DeviceAllocation diagonal_offsets,
      size_t offsets_bytes,
      DeviceAllocation staging_inverse,
      size_t inverse_bytes,
      DeviceAllocation status,
      size_t status_bytes) {
    return sparse_diagonal_refresh_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 4>{
            rw_buffer_request(values, 0, values_bytes),
            rw_buffer_request(diagonal_offsets, 0, offsets_bytes),
            rw_buffer_request(staging_inverse, 0, inverse_bytes),
            rw_buffer_request(status, 0, status_bytes)});
  }

  VulkanReplayResourceSet<4> bind_sparse_block_cholesky_refresh(
      Program *program,
      DeviceAllocation values,
      size_t values_bytes,
      DeviceAllocation diagonal_block_offsets,
      size_t offsets_bytes,
      DeviceAllocation staging_factors,
      size_t factor_bytes,
      DeviceAllocation status,
      size_t status_bytes) {
    return sparse_block_cholesky_refresh_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 4>{
            rw_buffer_request(values, 0, values_bytes),
            rw_buffer_request(diagonal_block_offsets, 0, offsets_bytes),
            rw_buffer_request(staging_factors, 0, factor_bytes),
            rw_buffer_request(status, 0, status_bytes)});
  }

  VulkanReplayResourceSet<3> bind_sparse_block_cholesky_apply(
      Program *program,
      DeviceAllocation factor_blocks,
      size_t factor_bytes,
      DeviceAllocation input,
      size_t input_bytes,
      DeviceAllocation output,
      size_t output_bytes) {
    return sparse_block_cholesky_apply_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 3>{
            rw_buffer_request(factor_blocks, 0, factor_bytes),
            rw_buffer_request(input, 0, input_bytes),
            rw_buffer_request(output, 0, output_bytes)});
  }

  VulkanReplayResourceSet<3> bind_sparse_dot_partial(
      Program *program,
      DeviceAllocation x,
      size_t x_bytes,
      DeviceAllocation y,
      size_t y_bytes,
      DeviceAllocation partial_alloc,
      size_t partial_bytes) {
    return sparse_dot_partial_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 3>{
            rw_buffer_request(x, 0, x_bytes),
            rw_buffer_request(y, 0, y_bytes),
            rw_buffer_request(partial_alloc, 0, partial_bytes)});
  }

  VulkanReplayResourceSet<1> bind_sparse_sqrt_scalar(
      Program *program,
      DeviceAllocation value,
      size_t value_bytes) {
    return sparse_sqrt_scalar_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 1>{
            rw_buffer_request(value, 0, value_bytes)});
  }

  VulkanReplayResourceSet<4> bind_sparse_scalar_divide(
      Program *program,
      DeviceAllocation numerator,
      DeviceAllocation denominator,
      DeviceAllocation quotient,
      DeviceAllocation status,
      size_t scalar_bytes) {
    return sparse_scalar_divide_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 4>{
            rw_buffer_request(numerator, 0, scalar_bytes),
            rw_buffer_request(denominator, 0, scalar_bytes),
            rw_buffer_request(quotient, 0, scalar_bytes),
            rw_buffer_request(status, 0, sizeof(int32_t))});
  }

  VulkanReplayResourceSet<5> bind_sparse_cg_update(
      Program *program,
      DeviceAllocation direction,
      DeviceAllocation applied_direction,
      DeviceAllocation alpha,
      DeviceAllocation solution,
      DeviceAllocation residual,
      size_t vector_bytes) {
    return sparse_cg_update_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 5>{
            rw_buffer_request(direction, 0, vector_bytes),
            rw_buffer_request(applied_direction, 0, vector_bytes),
            rw_buffer_request(alpha, 0, sizeof(float32)),
            rw_buffer_request(solution, 0, vector_bytes),
            rw_buffer_request(residual, 0, vector_bytes)});
  }

  VulkanReplayResourceSet<3> bind_sparse_cg_direction(
      Program *program,
      DeviceAllocation residual,
      DeviceAllocation beta,
      DeviceAllocation direction,
      size_t vector_bytes) {
    return sparse_cg_direction_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 3>{
            rw_buffer_request(residual, 0, vector_bytes),
            rw_buffer_request(beta, 0, sizeof(float32)),
            rw_buffer_request(direction, 0, vector_bytes)});
  }

  VulkanReplayResourceSet<4> bind_sparse_convergence(
      Program *program,
      DeviceAllocation residual_squared,
      DeviceAllocation status,
      DeviceAllocation completed_iterations,
      DeviceAllocation rhs_squared) {
    return sparse_convergence_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 4>{
            rw_buffer_request(residual_squared, 0, sizeof(float32)),
            rw_buffer_request(status, 0, sizeof(int32_t)),
            rw_buffer_request(completed_iterations, 0, sizeof(int32_t)),
            rw_buffer_request(rhs_squared, 0, sizeof(float32))});
  }

  VulkanReplayResourceSet<4> bind_sparse_minres_scalar(
      Program *program,
      DeviceAllocation initial_residual_squared,
      DeviceAllocation rhs_squared,
      DeviceAllocation dot,
      DeviceAllocation state) {
    return sparse_minres_scalar_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 4>{
            rw_buffer_request(initial_residual_squared, 0, sizeof(float32)),
            rw_buffer_request(rhs_squared, 0, sizeof(float32)),
            rw_buffer_request(dot, 0, sizeof(float32)),
            rw_buffer_request(state, 0, 33 * sizeof(uint32_t))});
  }

  VulkanReplayResourceSet<3> bind_sparse_minres_vector_state(
      Program *program,
      DeviceAllocation source,
      DeviceAllocation destination,
      DeviceAllocation state,
      size_t vector_bytes) {
    return sparse_minres_vector_state_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 3>{
            rw_buffer_request(source, 0, vector_bytes),
            rw_buffer_request(destination, 0, vector_bytes),
            rw_buffer_request(state, 0, 33 * sizeof(uint32_t))});
  }

  VulkanReplayResourceSet<9> bind_sparse_minres_commit(
      Program *program,
      const std::array<DeviceAllocation, 9> &allocs,
      size_t vector_bytes) {
    return sparse_minres_commit_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 9>{
            rw_buffer_request(allocs[0], 0, vector_bytes),
            rw_buffer_request(allocs[1], 0, vector_bytes),
            rw_buffer_request(allocs[2], 0, vector_bytes),
            rw_buffer_request(allocs[3], 0, vector_bytes),
            rw_buffer_request(allocs[4], 0, vector_bytes),
            rw_buffer_request(allocs[5], 0, vector_bytes),
            rw_buffer_request(allocs[6], 0, vector_bytes),
            rw_buffer_request(allocs[7], 0, vector_bytes),
            rw_buffer_request(allocs[8], 0, 33 * sizeof(uint32_t))});
  }

  VulkanReplayResourceSet<5> bind_sparse_bicgstab_scalar(
      Program *program,
      const std::array<DeviceAllocation, 5> &allocs) {
    return sparse_bicgstab_scalar_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 5>{
            rw_buffer_request(allocs[0], 0, sizeof(float32)),
            rw_buffer_request(allocs[1], 0, sizeof(float32)),
            rw_buffer_request(allocs[2], 0, sizeof(float32)),
            rw_buffer_request(allocs[3], 0, sizeof(float32)),
            rw_buffer_request(allocs[4], 0, 24 * sizeof(uint32_t))});
  }
  VulkanReplayResourceSet<4> bind_sparse_bicgstab_direction(
      Program *program,
      const std::array<DeviceAllocation, 4> &allocs,
      size_t vector_bytes) {
    return sparse_bicgstab_direction_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 4>{
            rw_buffer_request(allocs[0], 0, vector_bytes),
            rw_buffer_request(allocs[1], 0, vector_bytes),
            rw_buffer_request(allocs[2], 0, vector_bytes),
            rw_buffer_request(allocs[3], 0, 24 * sizeof(uint32_t))});
  }
  VulkanReplayResourceSet<4> bind_sparse_bicgstab_intermediate(
      Program *program,
      const std::array<DeviceAllocation, 4> &allocs,
      size_t vector_bytes) {
    return sparse_bicgstab_intermediate_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 4>{
            rw_buffer_request(allocs[0], 0, vector_bytes),
            rw_buffer_request(allocs[1], 0, vector_bytes),
            rw_buffer_request(allocs[2], 0, vector_bytes),
            rw_buffer_request(allocs[3], 0, 24 * sizeof(uint32_t))});
  }
  VulkanReplayResourceSet<7> bind_sparse_bicgstab_commit(
      Program *program,
      const std::array<DeviceAllocation, 7> &allocs,
      size_t vector_bytes) {
    return sparse_bicgstab_commit_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 7>{
            rw_buffer_request(allocs[0], 0, vector_bytes),
            rw_buffer_request(allocs[1], 0, vector_bytes),
            rw_buffer_request(allocs[2], 0, vector_bytes),
            rw_buffer_request(allocs[3], 0, vector_bytes),
            rw_buffer_request(allocs[4], 0, vector_bytes),
            rw_buffer_request(allocs[5], 0, vector_bytes),
            rw_buffer_request(allocs[6], 0, 24 * sizeof(uint32_t))});
  }
  VulkanReplayResourceSet<7> bind_sparse_bicgstab_reconcile(
      Program *program,
      const std::array<DeviceAllocation, 7> &allocs,
      size_t vector_bytes) {
    return sparse_bicgstab_reconcile_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 7>{
            rw_buffer_request(allocs[0], 0, vector_bytes),
            rw_buffer_request(allocs[1], 0, vector_bytes),
            rw_buffer_request(allocs[2], 0, vector_bytes),
            rw_buffer_request(allocs[3], 0, vector_bytes),
            rw_buffer_request(allocs[4], 0, vector_bytes),
            rw_buffer_request(allocs[5], 0, vector_bytes),
            rw_buffer_request(allocs[6], 0, 24 * sizeof(uint32_t))});
  }

  VulkanReplayResourceSet<4> bind_sparse_gmres_multi_dot_partial(
      Program *program,
      const std::array<DeviceAllocation, 4> &allocs,
      size_t basis_bytes,
      size_t vector_bytes,
      size_t partial_bytes) {
    return sparse_gmres_multi_dot_partial_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 4>{
            rw_buffer_request(allocs[0], 0, basis_bytes),
            rw_buffer_request(allocs[1], 0, vector_bytes),
            rw_buffer_request(allocs[2], 0, partial_bytes),
            rw_buffer_request(allocs[3], 0, 32 * sizeof(uint32_t))});
  }

  VulkanReplayResourceSet<3> bind_sparse_gmres_multi_dot_final(
      Program *program,
      const std::array<DeviceAllocation, 3> &allocs,
      size_t partial_bytes,
      size_t projection_bytes) {
    return sparse_gmres_multi_dot_final_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 3>{
            rw_buffer_request(allocs[0], 0, partial_bytes),
            rw_buffer_request(allocs[1], 0, projection_bytes),
            rw_buffer_request(allocs[2], 0, 32 * sizeof(uint32_t))});
  }

  VulkanReplayResourceSet<5> bind_sparse_gmres_projection(
      Program *program,
      const std::array<DeviceAllocation, 5> &allocs,
      size_t basis_bytes,
      size_t vector_bytes,
      size_t projection_bytes,
      size_t hessenberg_bytes) {
    return sparse_gmres_projection_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 5>{
            rw_buffer_request(allocs[0], 0, basis_bytes),
            rw_buffer_request(allocs[1], 0, vector_bytes),
            rw_buffer_request(allocs[2], 0, projection_bytes),
            rw_buffer_request(allocs[3], 0, hessenberg_bytes),
            rw_buffer_request(allocs[4], 0, 32 * sizeof(uint32_t))});
  }

  VulkanReplayResourceSet<4> bind_sparse_gmres_basis(
      Program *program,
      const std::array<DeviceAllocation, 4> &allocs,
      size_t vector_bytes,
      size_t basis_bytes) {
    return sparse_gmres_basis_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 4>{
            rw_buffer_request(allocs[0], 0, vector_bytes),
            rw_buffer_request(allocs[1], 0, basis_bytes),
            rw_buffer_request(allocs[2], 0, vector_bytes),
            rw_buffer_request(allocs[3], 0, 32 * sizeof(uint32_t))});
  }

  VulkanReplayResourceSet<4> bind_sparse_gmres_combine(
      Program *program,
      const std::array<DeviceAllocation, 4> &allocs,
      size_t basis_bytes,
      size_t coefficient_bytes,
      size_t vector_bytes) {
    return sparse_gmres_combine_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 4>{
            rw_buffer_request(allocs[0], 0, basis_bytes),
            rw_buffer_request(allocs[1], 0, coefficient_bytes),
            rw_buffer_request(allocs[2], 0, vector_bytes),
            rw_buffer_request(allocs[3], 0, 32 * sizeof(uint32_t))});
  }

  VulkanReplayResourceSet<10> bind_sparse_gmres_scalar(
      Program *program,
      const std::array<DeviceAllocation, 10> &allocs,
      size_t hessenberg_bytes,
      size_t restart_bytes,
      size_t g_bytes) {
    return sparse_gmres_scalar_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 10>{
            rw_buffer_request(allocs[0], 0, sizeof(float32)),
            rw_buffer_request(allocs[1], 0, sizeof(float32)),
            rw_buffer_request(allocs[2], 0, sizeof(float32)),
            rw_buffer_request(allocs[3], 0, sizeof(float32)),
            rw_buffer_request(allocs[4], 0, hessenberg_bytes),
            rw_buffer_request(allocs[5], 0, restart_bytes),
            rw_buffer_request(allocs[6], 0, restart_bytes),
            rw_buffer_request(allocs[7], 0, g_bytes),
            rw_buffer_request(allocs[8], 0, restart_bytes),
            rw_buffer_request(allocs[9], 0, 32 * sizeof(uint32_t))});
  }

  VulkanReplayResourceSet<7> bind_sparse_triplet_pack(
      Program *program,
      DeviceAllocation rows,
      DeviceAllocation columns,
      DeviceAllocation values,
      DeviceAllocation keys,
      DeviceAllocation sorted_values,
      DeviceAllocation active_count,
      DeviceAllocation control,
      size_t capacity) {
    return sparse_triplet_pack_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 7>{
            rw_buffer_request(rows, 0, capacity * sizeof(int32_t)),
            rw_buffer_request(columns, 0, capacity * sizeof(int32_t)),
            rw_buffer_request(values, 0, capacity * sizeof(float32)),
            rw_buffer_request(keys, 0, capacity * sizeof(uint64_t)),
            rw_buffer_request(sorted_values, 0,
                              capacity * sizeof(float32)),
            rw_buffer_request(active_count, 0, sizeof(int32_t)),
            rw_buffer_request(control, 0, 2 * sizeof(int32_t))});
  }

  VulkanReplayResourceSet<5> bind_sparse_triplet_pack_packed(
      Program *program,
      DeviceAllocation packed_triplets,
      DeviceAllocation keys,
      DeviceAllocation sorted_values,
      DeviceAllocation active_count,
      DeviceAllocation control,
      size_t capacity) {
    return sparse_triplet_pack_packed_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 5>{
            rw_buffer_request(packed_triplets, 0,
                              (capacity * 3 + 2) * sizeof(int32_t)),
            rw_buffer_request(keys, 0, capacity * sizeof(uint64_t)),
            rw_buffer_request(sorted_values, 0,
                              capacity * sizeof(float32)),
            rw_buffer_request(active_count, 0, sizeof(int32_t)),
            rw_buffer_request(control, 0, 2 * sizeof(int32_t))});
  }

  VulkanReplayResourceSet<4> bind_sparse_segment_flags(
      Program *program,
      DeviceAllocation keys,
      DeviceAllocation segment_ids,
      DeviceAllocation active_count,
      DeviceAllocation control,
      size_t capacity) {
    return sparse_segment_flags_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 4>{
            rw_buffer_request(keys, 0, capacity * sizeof(uint64_t)),
            rw_buffer_request(segment_ids, 0,
                              capacity * sizeof(int32_t)),
            rw_buffer_request(active_count, 0, sizeof(int32_t)),
            rw_buffer_request(control, 0, 2 * sizeof(int32_t))});
  }

  VulkanReplayResourceSet<6> bind_sparse_segment_scatter(
      Program *program,
      DeviceAllocation keys,
      DeviceAllocation segment_ids,
      DeviceAllocation unique_keys,
      DeviceAllocation segment_offsets,
      DeviceAllocation active_count,
      DeviceAllocation control,
      size_t capacity) {
    return sparse_segment_scatter_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 6>{
            rw_buffer_request(keys, 0, capacity * sizeof(uint64_t)),
            rw_buffer_request(segment_ids, 0,
                              capacity * sizeof(int32_t)),
            rw_buffer_request(unique_keys, 0,
                              capacity * sizeof(uint64_t)),
            rw_buffer_request(segment_offsets, 0,
                              (capacity + 1) * sizeof(int32_t)),
            rw_buffer_request(active_count, 0, sizeof(int32_t)),
            rw_buffer_request(control, 0, 2 * sizeof(int32_t))});
  }

  VulkanReplayResourceSet<5> bind_sparse_segment_reduce(
      Program *program,
      DeviceAllocation sorted_values,
      DeviceAllocation segment_offsets,
      DeviceAllocation unique_values,
      DeviceAllocation active_count,
      DeviceAllocation control,
      size_t capacity) {
    return sparse_segment_reduce_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 5>{
            rw_buffer_request(sorted_values, 0,
                              capacity * sizeof(float32)),
            rw_buffer_request(segment_offsets, 0,
                              (capacity + 1) * sizeof(int32_t)),
            rw_buffer_request(unique_values, 0,
                              capacity * sizeof(float32)),
            rw_buffer_request(active_count, 0, sizeof(int32_t)),
            rw_buffer_request(control, 0, 2 * sizeof(int32_t))});
  }

  VulkanReplayResourceSet<5> bind_sparse_csr_finalize(
      Program *program,
      DeviceAllocation unique_keys,
      DeviceAllocation column_indices,
      DeviceAllocation row_offsets,
      DeviceAllocation active_count,
      DeviceAllocation control,
      size_t capacity,
      size_t rows) {
    return sparse_csr_finalize_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 5>{
            rw_buffer_request(unique_keys, 0,
                              capacity * sizeof(uint64_t)),
            rw_buffer_request(column_indices, 0,
                              capacity * sizeof(int32_t)),
            rw_buffer_request(row_offsets, 0,
                              (rows + 1) * sizeof(int32_t)),
            rw_buffer_request(active_count, 0, sizeof(int32_t)),
            rw_buffer_request(control, 0, 2 * sizeof(int32_t))});
  }

  VulkanReplayResourceSet<2> bind_sparse_assembly_finalize_control(
      Program *program,
      DeviceAllocation active_count,
      DeviceAllocation control) {
    return sparse_assembly_finalize_control_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 2>{
            rw_buffer_request(active_count, 0, sizeof(int32_t)),
            rw_buffer_request(control, 0, 2 * sizeof(int32_t))});
  }
};

auto get_sparse_algebra_cache(Program *program, Device *device) {
  return acquire_vulkan_cache<VulkanSparseAlgebraCache>(
      program, PrimitiveWorkspaceFamily::sparse_algebra,
      [device](auto &cache) { cache.ensure_device(device); });
}

void check_vulkan_sparse_f32_vector(const char *role,
                                    Ndarray *array,
                                    std::size_t n) {
  TI_ERROR_IF(!array, "Vulkan sparse algebra received a null {} vector.",
              role);
  TI_ERROR_IF(array->shape.size() != 1 ||
                  array->get_element_data_type() != PrimitiveType::f32 ||
                  !array->get_element_shape().empty() ||
                  array->get_element_size() != sizeof(float32) ||
                  array->get_nelement() != n,
              "Vulkan sparse algebra {} must contain exactly {} scalar f32 "
              "entries.",
              role, n);
}

void check_vulkan_sparse_f32_output(Ndarray *output) {
  TI_ERROR_IF(!output, "Vulkan sparse algebra received a null output.");
  TI_ERROR_IF(output->shape.size() != 1 ||
                  output->get_element_data_type() != PrimitiveType::f32 ||
                  !output->get_element_shape().empty() ||
                  output->get_element_size() != sizeof(float32) ||
                  output->get_nelement() != 1,
              "Vulkan sparse algebra reduction output must contain exactly "
              "one scalar f32 entry.");
}

void check_vulkan_sparse_i32_status(Ndarray *status) {
  TI_ERROR_IF(!status, "Vulkan sparse algebra received a null status.");
  TI_ERROR_IF(status->shape.size() != 1 ||
                  status->get_element_data_type() != PrimitiveType::i32 ||
                  !status->get_element_shape().empty() ||
                  status->get_element_size() != sizeof(int32_t) ||
                  status->get_nelement() != 1,
              "Vulkan sparse algebra status must contain exactly one "
              "scalar i32 entry.");
}

void check_vulkan_sparse_i32_vector(const char *role,
                                    Ndarray *array,
                                    std::size_t n) {
  TI_ERROR_IF(!array, "Vulkan sparse algebra received a null {} vector.",
              role);
  TI_ERROR_IF(array->shape.size() != 1 ||
                  array->get_element_data_type() != PrimitiveType::i32 ||
                  !array->get_element_shape().empty() ||
                  array->get_element_size() != sizeof(int32_t) ||
                  array->get_nelement() != n,
              "Vulkan sparse algebra {} must contain exactly {} scalar i32 "
              "entries.",
              role, n);
}

uint32_t vulkan_sparse_f32_word(float value) {
  uint32_t word = 0;
  static_assert(sizeof(word) == sizeof(value));
  std::memcpy(&word, &value, sizeof(word));
  return word;
}
}  // namespace

bool Program::vulkan_sparse_algebra_available() const {
  return compile_config().arch == Arch::vulkan;
}

bool Program::vulkan_sparse_assembly_available() const {
  if (compile_config().arch != Arch::vulkan || !program_impl_) {
    return false;
  }
  Device *device = program_impl_->get_compute_device();
  return device &&
         device->get_caps().get(DeviceCapability::spirv_has_int64) != 0;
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
  auto submission_guard = acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(!vulkan_sparse_assembly_available(),
              "Vulkan sparse assembly requires Vulkan shaderInt64 support.");
  TI_ERROR_IF(capacity == 0 ||
                  capacity >=
                      static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "Vulkan sparse assembly capacity must be in [1, INT_MAX).");
  TI_ERROR_IF(rows == 0 || cols == 0 ||
                  rows >=
                      static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
                  cols >
                      static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "Vulkan sparse assembly rows must be in [1, INT_MAX), and "
              "columns in [1, INT_MAX].");
  const bool packed_input = packed_triplets != nullptr;
  TI_ERROR_IF(
      packed_input
          ? (triplet_rows || triplet_columns || triplet_values)
          : (!triplet_rows || !triplet_columns || !triplet_values),
      "Vulkan sparse assembly requires exactly one input layout: packed "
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
    TI_ERROR_IF(!array,
                "Vulkan sparse assembly received a null ndarray.");
    TI_ERROR_IF(array->shape.size() != 1 ||
                    !array->get_element_shape().empty(),
                "Vulkan sparse assembly expects scalar 1D ndarrays.");
  }
  auto check_array = [](const char *name, Ndarray *array, DataType dtype,
                        std::size_t count, std::size_t item_bytes) {
    TI_ERROR_IF(array->get_element_data_type() != dtype ||
                    array->get_nelement() != count ||
                    array->get_element_size() != item_bytes,
                "Vulkan sparse assembly {} has an unexpected dtype, shape, "
                "or byte width; expected exactly {} scalar entries.",
                name, count);
  };
  if (packed_input) {
    check_array("packed triplets", packed_triplets, PrimitiveType::i32,
                capacity * 3 + 2, sizeof(int32_t));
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

  // Preserve the original output indices so replay keys stay easy to audit:
  // 0..2 inputs, 3..11 staging/control, 12 active count, 13 packed input.
  std::array<DeviceAllocation, 14> allocs{};
  if (packed_input) {
    allocs[13] = packed_triplets->get_device_allocation();
  } else {
    allocs[0] = triplet_rows->get_device_allocation();
    allocs[1] = triplet_columns->get_device_allocation();
    allocs[2] = triplet_values->get_device_allocation();
  }
  const std::array<Ndarray *, 10> outputs{
      sorted_keys,    sorted_values, segment_ids, unique_keys,
      segment_offsets, unique_values, row_offsets, column_indices,
      control,        active_count};
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    const std::size_t allocation_index = i < 8 ? i + 3 : (i == 8 ? 11 : 12);
    allocs[allocation_index] = outputs[i]->get_device_allocation();
  }
  for (std::size_t i = 0; i < allocs.size(); ++i) {
    if (allocs[i] == kDeviceNullAllocation) {
      continue;
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (allocs[j] == kDeviceNullAllocation) {
        continue;
      }
      TI_ERROR_IF(allocs[i] == allocs[j],
                  "Vulkan sparse assembly buffers must not alias.");
    }
  }
  std::vector<const Ndarray *> resources(arrays.begin(), arrays.end());
  retain_ndarrays_for_external_submission(resources.data(), resources.size());

  Device *device = get_compute_device();
  TI_ERROR_IF(!device,
              "Vulkan sparse assembly requires a compute device.");
  constexpr int kKeyTypeU64 = 3;
  constexpr int kValueTypeF32 = 1;

  bool use_radix8 = false;
  const std::size_t max_scan_count = std::max(capacity, rows + 1);
  const auto scan_levels = scan_level_lengths(max_scan_count);
  const std::size_t scan_workspace_request =
      scan_workspace_bytes(scan_levels, sizeof(int32_t),
                           std::max<size_t>(device->get_storage_buffer_binding_limits().offset_alignment,
                                            sizeof(int32_t)));
  const bool sort_growth_sync =
      sparse_sort_needs_growth(this, device, capacity, use_radix8);
  const bool scan_growth_sync =
      sparse_scan_needs_growth(this, device, scan_workspace_request);
  VulkanSparseAssemblyDispatchInfo result;
  result.workspace_growth_synchronized =
      sort_growth_sync || scan_growth_sync;
  if (result.workspace_growth_synchronized) {
    synchronize();
  }
  result.radix_sort_workspace_bytes =
      reserve_sparse_sort(this, device, capacity, use_radix8);
  result.scan_workspace_bytes =
      reserve_sparse_scan(this, device, scan_workspace_request);

  fill_ndarray_fast_u32(control, 0);
  const uint32_t groups = static_cast<uint32_t>(
      (capacity + kBlockSize - 1) / kBlockSize);
  const std::array<uint32_t, 4> assembly_params{
      static_cast<uint32_t>(capacity), static_cast<uint32_t>(rows),
      static_cast<uint32_t>(cols), 0u};
  const uint32_t push_bytes =
      static_cast<uint32_t>(assembly_params.size() * sizeof(uint32_t));
  const bool profiler_scopes = profiler != nullptr;

  {
    auto cache_lease = get_sparse_algebra_cache(this, device);
    auto &cache = *cache_lease;
    Pipeline *pipeline =
        packed_input ? cache.sparse_triplet_pack_packed_pipeline(device)
                     : cache.sparse_triplet_pack_pipeline(device);
    ShaderResourceSet *bindings =
        packed_input
            ? cache
                  .bind_sparse_triplet_pack_packed(
                      this, allocs[13], allocs[3], allocs[4], allocs[12],
                      allocs[11], capacity)
                  .bindings
            : cache
                  .bind_sparse_triplet_pack(
                      this, allocs[0], allocs[1], allocs[2], allocs[3],
                      allocs[4], allocs[12], allocs[11], capacity)
                  .bindings;
    auto record = [allocs, pipeline, bindings, assembly_params, push_bytes,
                   profiler_scopes, packed_input](Device *,
                                                   CommandList *cmdlist) {
      dispatch_pipeline_with_push_constants(
          cmdlist, pipeline, bindings, assembly_params.data(), push_bytes,
          static_cast<uint32_t>((assembly_params[0] + kBlockSize - 1) /
                                kBlockSize),
          1, 1,
          profiler_scopes
              ? (packed_input ? "vulkan_sparse_triplet_pack_packed_f32"
                              : "vulkan_sparse_triplet_pack_f32")
              : nullptr);
      cmdlist->buffer_barrier(allocs[3]);
      cmdlist->buffer_barrier(allocs[4]);
      cmdlist->buffer_barrier(allocs[12]);
      cmdlist->buffer_barrier(allocs[11]);
    };
    VulkanCommandReplayKey key;
    key.push(packed_input ? 153 : 148);
    if (packed_input) {
      for (std::size_t i : {13u, 3u, 4u, 12u, 11u}) {
        key.push(allocs[i].alloc_id);
        key.push(vulkan_allocation_generation(allocs[i]));
      }
    } else {
      for (std::size_t i : {0u, 1u, 2u, 3u, 4u, 12u, 11u}) {
        key.push(allocs[i].alloc_id);
        key.push(vulkan_allocation_generation(allocs[i]));
      }
    }
    for (uint32_t word : assembly_params) {
      key.push(word);
    }
    key.push_ptr(pipeline);
    key.push_ptr(bindings);
    auto &replay =
        packed_input ? cache.sparse_triplet_pack_packed_command_replay
                     : cache.sparse_triplet_pack_command_replay;
    if (!replay.submit_or_record(this, device, key, profiler_scopes, record)) {
      enqueue_compute_op_lambda(record, {});
    }
  }

  vulkan_radix_sort_u32_ndarray(sorted_keys, sorted_values, kKeyTypeU64,
                                kValueTypeF32);

  {
    auto cache_lease = get_sparse_algebra_cache(this, device);
    auto &cache = *cache_lease;
    Pipeline *pipeline = cache.sparse_segment_flags_pipeline(device);
    ShaderResourceSet *bindings =
        cache
            .bind_sparse_segment_flags(this, allocs[3], allocs[5], allocs[12],
                                       allocs[11], capacity)
            .bindings;
    const std::array<uint32_t, 4> params{
        static_cast<uint32_t>(capacity), 0u, 0u, 0u};
    auto record = [allocs, pipeline, bindings, params, push_bytes, groups,
                   profiler_scopes](Device *, CommandList *cmdlist) {
      dispatch_pipeline_with_push_constants(
          cmdlist, pipeline, bindings, params.data(), push_bytes, groups, 1, 1,
          profiler_scopes ? "vulkan_sparse_segment_flags_u64" : nullptr);
      cmdlist->buffer_barrier(allocs[5]);
      cmdlist->buffer_barrier(allocs[11]);
    };
    VulkanCommandReplayKey key;
    key.push(149);
    for (std::size_t i : {3u, 5u, 12u, 11u}) {
      key.push(allocs[i].alloc_id);
      key.push(vulkan_allocation_generation(allocs[i]));
    }
    key.push(static_cast<uint64_t>(capacity));
    key.push_ptr(pipeline);
    key.push_ptr(bindings);
    if (!cache.sparse_segment_flags_command_replay.submit_or_record(
            this, device, key, profiler_scopes, record)) {
      enqueue_compute_op_lambda(record, {});
    }
  }

  vulkan_inclusive_scan_ndarray(segment_ids, 0);

  {
    auto cache_lease = get_sparse_algebra_cache(this, device);
    auto &cache = *cache_lease;
    Pipeline *pipeline = cache.sparse_segment_scatter_pipeline(device);
    ShaderResourceSet *bindings =
        cache
            .bind_sparse_segment_scatter(this, allocs[3], allocs[5],
                                         allocs[6], allocs[7], allocs[12],
                                         allocs[11], capacity)
            .bindings;
    const std::array<uint32_t, 4> params{
        static_cast<uint32_t>(capacity), 0u, 0u, 0u};
    auto record = [allocs, pipeline, bindings, params, push_bytes, groups,
                   profiler_scopes](Device *, CommandList *cmdlist) {
      dispatch_pipeline_with_push_constants(
          cmdlist, pipeline, bindings, params.data(), push_bytes, groups, 1, 1,
          profiler_scopes ? "vulkan_sparse_segment_scatter_u64" : nullptr);
      cmdlist->buffer_barrier(allocs[6]);
      cmdlist->buffer_barrier(allocs[7]);
      cmdlist->buffer_barrier(allocs[11]);
    };
    VulkanCommandReplayKey key;
    key.push(150);
    for (std::size_t i : {3u, 5u, 6u, 7u, 12u, 11u}) {
      key.push(allocs[i].alloc_id);
      key.push(vulkan_allocation_generation(allocs[i]));
    }
    key.push(static_cast<uint64_t>(capacity));
    key.push_ptr(pipeline);
    key.push_ptr(bindings);
    if (!cache.sparse_segment_scatter_command_replay.submit_or_record(
            this, device, key, profiler_scopes, record)) {
      enqueue_compute_op_lambda(record, {});
    }
  }

  {
    auto cache_lease = get_sparse_algebra_cache(this, device);
    auto &cache = *cache_lease;
    Pipeline *pipeline = cache.sparse_segment_reduce_pipeline(device);
    ShaderResourceSet *bindings =
        cache
            .bind_sparse_segment_reduce(this, allocs[4], allocs[7], allocs[8],
                                        allocs[12], allocs[11], capacity)
            .bindings;
    const std::array<uint32_t, 4> params{
        static_cast<uint32_t>(capacity), 0u, 0u, 0u};
    auto record = [allocs, pipeline, bindings, params, push_bytes, groups,
                   profiler_scopes](Device *, CommandList *cmdlist) {
      dispatch_pipeline_with_push_constants(
          cmdlist, pipeline, bindings, params.data(), push_bytes, groups, 1, 1,
          profiler_scopes ? "vulkan_sparse_segment_reduce_f32" : nullptr);
      cmdlist->buffer_barrier(allocs[8]);
      cmdlist->buffer_barrier(allocs[11]);
    };
    VulkanCommandReplayKey key;
    key.push(151);
    for (std::size_t i : {4u, 7u, 8u, 12u, 11u}) {
      key.push(allocs[i].alloc_id);
      key.push(vulkan_allocation_generation(allocs[i]));
    }
    key.push(static_cast<uint64_t>(capacity));
    key.push_ptr(pipeline);
    key.push_ptr(bindings);
    if (!cache.sparse_segment_reduce_command_replay.submit_or_record(
            this, device, key, profiler_scopes, record)) {
      enqueue_compute_op_lambda(record, {});
    }
  }

  fill_ndarray_fast_u32(row_offsets, 0);
  {
    auto cache_lease = get_sparse_algebra_cache(this, device);
    auto &cache = *cache_lease;
    Pipeline *pipeline = cache.sparse_csr_finalize_pipeline(device);
    ShaderResourceSet *bindings =
        cache
            .bind_sparse_csr_finalize(this, allocs[6], allocs[10], allocs[9],
                                      allocs[12], allocs[11], capacity, rows)
            .bindings;
    auto record = [allocs, pipeline, bindings, assembly_params, push_bytes,
                   groups, profiler_scopes](Device *, CommandList *cmdlist) {
      dispatch_pipeline_with_push_constants(
          cmdlist, pipeline, bindings, assembly_params.data(), push_bytes,
          groups, 1, 1,
          profiler_scopes ? "vulkan_sparse_csr_finalize_u64" : nullptr);
      cmdlist->buffer_barrier(allocs[9]);
      cmdlist->buffer_barrier(allocs[10]);
      cmdlist->buffer_barrier(allocs[11]);
    };
    VulkanCommandReplayKey key;
    key.push(152);
    for (std::size_t i : {6u, 9u, 10u, 12u, 11u}) {
      key.push(allocs[i].alloc_id);
      key.push(vulkan_allocation_generation(allocs[i]));
    }
    for (uint32_t word : assembly_params) {
      key.push(word);
    }
    key.push_ptr(pipeline);
    key.push_ptr(bindings);
    if (!cache.sparse_csr_finalize_command_replay.submit_or_record(
            this, device, key, profiler_scopes, record)) {
      enqueue_compute_op_lambda(record, {});
    }
  }

  vulkan_inclusive_scan_ndarray(row_offsets, 0);

  {
    auto cache_lease = get_sparse_algebra_cache(this, device);
    auto &cache = *cache_lease;
    Pipeline *pipeline =
        cache.sparse_assembly_finalize_control_pipeline(device);
    ShaderResourceSet *bindings =
        cache
            .bind_sparse_assembly_finalize_control(
                this, allocs[12], allocs[11])
            .bindings;
    const std::array<uint32_t, 4> params{
        static_cast<uint32_t>(capacity), 0u, 0u, 0u};
    auto record = [allocs, pipeline, bindings, params, push_bytes,
                   profiler_scopes](Device *, CommandList *cmdlist) {
      dispatch_pipeline_with_push_constants(
          cmdlist, pipeline, bindings, params.data(), push_bytes, 1, 1, 1,
          profiler_scopes ? "vulkan_sparse_assembly_finalize_control"
                          : nullptr);
      cmdlist->buffer_barrier(allocs[11]);
    };
    VulkanCommandReplayKey key;
    key.push(154);
    for (std::size_t i : {12u, 11u}) {
      key.push(allocs[i].alloc_id);
      key.push(vulkan_allocation_generation(allocs[i]));
    }
    key.push(static_cast<uint64_t>(capacity));
    key.push_ptr(pipeline);
    key.push_ptr(bindings);
    if (!cache.sparse_assembly_finalize_control_command_replay.submit_or_record(
            this, device, key, profiler_scopes, record)) {
      enqueue_compute_op_lambda(record, {});
    }
  }
  result.radix_sort_workspace_bytes = vulkan_radix_sort_workspace_bytes();
  result.scan_workspace_bytes = vulkan_scan_workspace_bytes();
  return result;
}

void Program::vulkan_copy_ndarray_prefix(Ndarray *dst,
                                         Ndarray *src,
                                         std::size_t bytes) {
  auto submission_guard = acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan ndarray prefix copy is only available on Vulkan.");
  TI_ERROR_IF(!dst || !src,
              "Vulkan ndarray prefix copy received a null ndarray.");
  const std::size_t dst_bytes =
      dst->get_nelement() * dst->get_element_size();
  const std::size_t src_bytes =
      src->get_nelement() * src->get_element_size();
  TI_ERROR_IF(bytes > dst_bytes || bytes > src_bytes,
              "Vulkan ndarray prefix copy of {} bytes exceeds destination {} "
              "or source {} bytes.",
              bytes, dst_bytes, src_bytes);
  if (bytes == 0 || dst == src) {
    return;
  }
  const Ndarray *resources[] = {dst, src};
  retain_ndarrays_for_external_submission(resources, std::size(resources));
  const DeviceAllocation dst_alloc = dst->get_device_allocation();
  const DeviceAllocation src_alloc = src->get_device_allocation();
  enqueue_compute_op_lambda(
      [dst_alloc, src_alloc, bytes](Device *, CommandList *cmdlist) {
        cmdlist->buffer_copy(dst_alloc.get_ptr(0), src_alloc.get_ptr(0), bytes);
        cmdlist->buffer_barrier(dst_alloc.get_ptr(0), bytes);
      },
      {});
  runtime_statistics().record_transfer(RuntimeTransferKind::kDeviceToDevice,
                                       bytes);
}

std::size_t Program::vulkan_csr_spmv(Ndarray *row_offsets,
                                     Ndarray *column_indices,
                                     Ndarray *values,
                                     Ndarray *x,
                                     Ndarray *y,
                                     std::size_t rows,
                                     std::size_t cols,
                                     std::size_t nnz) {
  auto submission_guard = acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(!vulkan_sparse_algebra_available(),
              "Vulkan native CSR SpMV is only available on Vulkan.");
  TI_ERROR_IF(!row_offsets || !x || !y ||
                  (nnz > 0 && (!column_indices || !values)),
              "Vulkan native CSR SpMV received inconsistent storage for nnz "
              "{}.",
              nnz);
  TI_ERROR_IF(rows == 0 || cols == 0,
              "Vulkan native CSR SpMV requires non-empty dimensions.");
  TI_ERROR_IF(rows > std::numeric_limits<uint32_t>::max() ||
                  cols > std::numeric_limits<uint32_t>::max() ||
                  nnz > std::numeric_limits<uint32_t>::max(),
              "Vulkan native CSR SpMV dimensions exceed UINT32_MAX.");
  const auto scalar_i32 = [](const Ndarray *array) {
    return array->shape.size() == 1 &&
           array->get_element_data_type() == PrimitiveType::i32 &&
           array->get_element_shape().empty() &&
           array->get_element_size() == sizeof(int32_t);
  };
  const auto scalar_f32 = [](const Ndarray *array) {
    return array->shape.size() == 1 &&
           array->get_element_data_type() == PrimitiveType::f32 &&
           array->get_element_shape().empty() &&
           array->get_element_size() == sizeof(float32);
  };
  TI_ERROR_IF(!scalar_i32(row_offsets) ||
                  row_offsets->get_nelement() != rows + 1,
              "Vulkan native CSR SpMV row offsets must contain rows + 1 "
              "scalar i32 entries.");
  TI_ERROR_IF(!scalar_f32(x) || x->get_nelement() != cols ||
                  !scalar_f32(y) || y->get_nelement() != rows,
              "Vulkan native CSR SpMV expects scalar f32 x/y vectors matching "
              "the matrix dimensions.");
  TI_ERROR_IF(x->get_device_allocation() == y->get_device_allocation(),
              "Vulkan native CSR SpMV does not support aliased x/y buffers.");
  if (nnz == 0) {
    fill_ndarray_fast_u32(y, 0);
    return 0;
  }
  TI_ERROR_IF(!scalar_i32(column_indices) ||
                  column_indices->get_nelement() != nnz,
              "Vulkan native CSR SpMV column indices must contain nnz scalar "
              "i32 entries.");
  TI_ERROR_IF(!scalar_f32(values) || values->get_nelement() != nnz,
              "Vulkan native CSR SpMV values must contain nnz scalar f32 "
              "entries.");

  const Ndarray *resources[] = {row_offsets, column_indices, values, x, y};
  retain_ndarrays_for_external_submission(resources,
                                          std::size(resources));
  const auto row_offsets_alloc = row_offsets->get_device_allocation();
  const auto column_indices_alloc = column_indices->get_device_allocation();
  const auto values_alloc = values->get_device_allocation();
  const auto x_alloc = x->get_device_allocation();
  const auto y_alloc = y->get_device_allocation();
  const size_t row_offsets_bytes = (rows + 1) * sizeof(int32_t);
  const size_t column_indices_bytes = nnz * sizeof(int32_t);
  const size_t values_bytes = nnz * sizeof(float32);
  const size_t x_bytes = cols * sizeof(float32);
  const size_t y_bytes = rows * sizeof(float32);

  Device *device = get_compute_device();
  TI_ERROR_IF(!device, "Vulkan native CSR SpMV requires a compute device.");
  auto cache_lease = get_sparse_algebra_cache(this, device);
  auto &cache = *cache_lease;
  Pipeline *pipeline = cache.csr_spmv_pipeline(device);
  ShaderResourceSet *bindings =
      cache
          .bind_csr_spmv(this, row_offsets_alloc, row_offsets_bytes,
                         column_indices_alloc, column_indices_bytes,
                         values_alloc, values_bytes, x_alloc, x_bytes, y_alloc,
                         y_bytes)
          .bindings;
  const std::array<uint32_t, 4> param_words{
      static_cast<uint32_t>(rows), static_cast<uint32_t>(cols),
      static_cast<uint32_t>(nnz), 0u};
  const uint32_t push_bytes =
      static_cast<uint32_t>(param_words.size() * sizeof(uint32_t));
  constexpr std::size_t kMaxDispatchGroups = 65535;
  const uint32_t groups = static_cast<uint32_t>(std::min(
      kMaxDispatchGroups, (rows + kBlockSize - 1) / kBlockSize));
  const bool profiler_scopes = profiler != nullptr;
  auto record_spmv =
      [y_alloc, y_bytes, pipeline, bindings, param_words, push_bytes, groups,
       profiler_scopes](Device * /*op_device*/, CommandList *cmdlist) {
        dispatch_pipeline_with_push_constants(
            cmdlist, pipeline, bindings, param_words.data(), push_bytes,
            groups, 1, 1,
            profiler_scopes ? "vulkan_csr_spmv_f32" : nullptr);
        cmdlist->buffer_barrier(y_alloc.get_ptr(0), y_bytes);
      };
  VulkanCommandReplayKey command_key;
  command_key.push(140);
  push_vulkan_command_key_range(command_key, row_offsets_alloc, 0,
                                row_offsets_bytes);
  push_vulkan_command_key_range(command_key, column_indices_alloc, 0,
                                column_indices_bytes);
  push_vulkan_command_key_range(command_key, values_alloc, 0, values_bytes);
  push_vulkan_command_key_range(command_key, x_alloc, 0, x_bytes);
  push_vulkan_command_key_range(command_key, y_alloc, 0, y_bytes);
  for (uint32_t word : param_words) {
    command_key.push(word);
  }
  command_key.push(groups);
  command_key.push_ptr(pipeline);
  command_key.push_ptr(bindings);
  if (!cache.csr_spmv_command_replay.submit_or_record(
          this, device, command_key, profiler_scopes, record_spmv)) {
    enqueue_compute_op_lambda(record_spmv, {});
  }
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
  auto submission_guard = acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(!vulkan_sparse_algebra_available(),
              "Vulkan native BSR SpMV is only available on Vulkan.");
  TI_ERROR_IF(!row_offsets || !column_indices || !values || !x || !y,
              "Vulkan native BSR SpMV received a null storage buffer.");
  TI_ERROR_IF(block_rows == 0 || block_cols == 0 || block_nnz == 0,
              "Vulkan native BSR SpMV requires non-empty dimensions and "
              "storage.");
  TI_ERROR_IF(!supported_bsr_block_size(block_size),
              "Vulkan native BSR SpMV supports block sizes 2 through 12, got {}.",
              block_size);
  TI_ERROR_IF(block_rows > std::numeric_limits<uint32_t>::max() ||
                  block_cols > std::numeric_limits<uint32_t>::max() ||
                  block_nnz > std::numeric_limits<uint32_t>::max(),
              "Vulkan native BSR SpMV block dimensions exceed UINT32_MAX.");
  TI_ERROR_IF(
      block_rows > std::numeric_limits<std::size_t>::max() / block_size ||
          block_cols > std::numeric_limits<std::size_t>::max() / block_size ||
          block_nnz > std::numeric_limits<std::size_t>::max() / block_size /
                          block_size,
      "Vulkan native BSR SpMV scalar dimensions overflow size_t.");
  const std::size_t rows = block_rows * block_size;
  const std::size_t cols = block_cols * block_size;
  const std::size_t value_count = block_nnz * block_size * block_size;
  TI_ERROR_IF(rows > std::numeric_limits<uint32_t>::max() ||
                  cols > std::numeric_limits<uint32_t>::max() ||
                  value_count > std::numeric_limits<uint32_t>::max(),
              "Vulkan native BSR SpMV scalar dimensions exceed UINT32_MAX.");

  const auto scalar_i32 = [](const Ndarray *array) {
    return array->shape.size() == 1 &&
           array->get_element_data_type() == PrimitiveType::i32 &&
           array->get_element_shape().empty() &&
           array->get_element_size() == sizeof(int32_t);
  };
  const auto scalar_f32 = [](const Ndarray *array) {
    return array->shape.size() == 1 &&
           array->get_element_data_type() == PrimitiveType::f32 &&
           array->get_element_shape().empty() &&
           array->get_element_size() == sizeof(float32);
  };
  TI_ERROR_IF(!scalar_i32(row_offsets) ||
                  row_offsets->get_nelement() != block_rows + 1,
              "Vulkan native BSR SpMV row offsets must contain block_rows "
              "+ 1 scalar i32 entries.");
  TI_ERROR_IF(!scalar_i32(column_indices) ||
                  column_indices->get_nelement() != block_nnz,
              "Vulkan native BSR SpMV column indices must contain block_nnz "
              "scalar i32 entries.");
  TI_ERROR_IF(!scalar_f32(values) ||
                  values->get_nelement() != value_count,
              "Vulkan native BSR SpMV values have an invalid shape.");
  TI_ERROR_IF(!scalar_f32(x) || x->get_nelement() != cols ||
                  !scalar_f32(y) || y->get_nelement() != rows,
              "Vulkan native BSR SpMV expects scalar f32 x/y vectors "
              "matching the scalar matrix dimensions.");
  TI_ERROR_IF(x->get_device_allocation() == y->get_device_allocation(),
              "Vulkan native BSR SpMV does not support aliased x/y "
              "buffers.");

  const Ndarray *resources[] = {row_offsets, column_indices, values, x, y};
  retain_ndarrays_for_external_submission(resources,
                                          std::size(resources));
  const auto row_offsets_alloc = row_offsets->get_device_allocation();
  const auto column_indices_alloc = column_indices->get_device_allocation();
  const auto values_alloc = values->get_device_allocation();
  const auto x_alloc = x->get_device_allocation();
  const auto y_alloc = y->get_device_allocation();
  const size_t row_offsets_bytes =
      (block_rows + 1) * sizeof(int32_t);
  const size_t column_indices_bytes = block_nnz * sizeof(int32_t);
  const size_t values_bytes = value_count * sizeof(float32);
  const size_t x_bytes = cols * sizeof(float32);
  const size_t y_bytes = rows * sizeof(float32);

  Device *device = get_compute_device();
  TI_ERROR_IF(!device, "Vulkan native BSR SpMV requires a compute device.");
  auto cache_lease = get_sparse_algebra_cache(this, device);
  auto &cache = *cache_lease;
  Pipeline *pipeline = cache.bsr_spmv_pipeline(device);
  ShaderResourceSet *bindings =
      cache
          .bind_bsr_spmv(this, row_offsets_alloc, row_offsets_bytes,
                         column_indices_alloc, column_indices_bytes,
                         values_alloc, values_bytes, x_alloc, x_bytes, y_alloc,
                         y_bytes)
          .bindings;
  const std::array<uint32_t, 4> param_words{
      static_cast<uint32_t>(block_rows),
      static_cast<uint32_t>(block_cols),
      static_cast<uint32_t>(block_nnz),
      static_cast<uint32_t>(block_size)};
  const uint32_t push_bytes =
      static_cast<uint32_t>(param_words.size() * sizeof(uint32_t));
  constexpr std::size_t kMaxDispatchGroups = 65535;
  const uint32_t groups = static_cast<uint32_t>(std::min(
      kMaxDispatchGroups, (rows + kBlockSize - 1) / kBlockSize));
  const bool profiler_scopes = profiler != nullptr;
  auto record_spmv =
      [y_alloc, y_bytes, pipeline, bindings, param_words, push_bytes, groups,
       profiler_scopes](Device * /*op_device*/, CommandList *cmdlist) {
        dispatch_pipeline_with_push_constants(
            cmdlist, pipeline, bindings, param_words.data(), push_bytes,
            groups, 1, 1,
            profiler_scopes ? "vulkan_bsr_spmv_f32" : nullptr);
        cmdlist->buffer_barrier(y_alloc.get_ptr(0), y_bytes);
      };
  VulkanCommandReplayKey command_key;
  command_key.push(141);
  push_vulkan_command_key_range(command_key, row_offsets_alloc, 0,
                                row_offsets_bytes);
  push_vulkan_command_key_range(command_key, column_indices_alloc, 0,
                                column_indices_bytes);
  push_vulkan_command_key_range(command_key, values_alloc, 0, values_bytes);
  push_vulkan_command_key_range(command_key, x_alloc, 0, x_bytes);
  push_vulkan_command_key_range(command_key, y_alloc, 0, y_bytes);
  for (uint32_t word : param_words) {
    command_key.push(word);
  }
  command_key.push(groups);
  command_key.push_ptr(pipeline);
  command_key.push_ptr(bindings);
  if (!cache.bsr_spmv_command_replay.submit_or_record(
          this, device, command_key, profiler_scopes, record_spmv)) {
    enqueue_compute_op_lambda(record_spmv, {});
  }
  return 0;
}

bool Program::vulkan_transform_available() const {
  return compile_config().arch == Arch::vulkan;
}

bool Program::vulkan_transform_value_type_available(int value_type) const {
  if (compile_config().arch != Arch::vulkan) {
    return false;
  }
  if (value_type >= 0 && value_type <= 2) {
    return true;
  }
  if (value_type == 3 || value_type == 4) {
    return const_cast<Program *>(this)
               ->get_device_caps()
               .get(DeviceCapability::spirv_has_int64) != 0;
  }
  if (value_type == 5) {
    return const_cast<Program *>(this)
               ->get_device_caps()
               .get(DeviceCapability::spirv_has_float64) != 0;
  }
  return false;
}

std::size_t Program::vulkan_sparse_axpy(Ndarray *x,
                                        Ndarray *y,
                                        std::size_t n,
                                        float alpha) {
  auto submission_guard = acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(!vulkan_sparse_algebra_available(),
              "Vulkan sparse axpy is only available on Vulkan.");
  TI_ERROR_IF(n == 0 || n > std::numeric_limits<uint32_t>::max(),
              "Vulkan sparse axpy length must be in [1, UINT32_MAX].");
  check_vulkan_sparse_f32_vector("x", x, n);
  check_vulkan_sparse_f32_vector("y", y, n);
  TI_ERROR_IF(x->get_device_allocation() == y->get_device_allocation(),
              "Vulkan sparse axpy does not support aliased x/y buffers.");

  const Ndarray *resources[] = {x, y};
  retain_ndarrays_for_external_submission(resources, std::size(resources));
  const auto x_alloc = x->get_device_allocation();
  const auto y_alloc = y->get_device_allocation();
  const size_t vector_bytes = n * sizeof(float32);
  Device *device = get_compute_device();
  TI_ERROR_IF(!device, "Vulkan sparse axpy requires a compute device.");
  auto cache_lease = get_sparse_algebra_cache(this, device);
  auto &cache = *cache_lease;
  Pipeline *pipeline = cache.sparse_axpy_pipeline(device);
  ShaderResourceSet *bindings =
      cache.bind_sparse_axpy(this, x_alloc, vector_bytes, y_alloc,
                             vector_bytes)
          .bindings;
  const std::array<uint32_t, 4> param_words{
      static_cast<uint32_t>(n), vulkan_sparse_f32_word(alpha), 0u, 0u};
  const uint32_t push_bytes =
      static_cast<uint32_t>(param_words.size() * sizeof(uint32_t));
  constexpr std::size_t kMaxDispatchGroups = 65535;
  const uint32_t groups = static_cast<uint32_t>(std::min(
      kMaxDispatchGroups, (n + kBlockSize - 1) / kBlockSize));
  const bool profiler_scopes = profiler != nullptr;
  auto record_axpy =
      [y_alloc, vector_bytes, pipeline, bindings, param_words, push_bytes,
       groups, profiler_scopes](Device * /*op_device*/, CommandList *cmdlist) {
        dispatch_pipeline_with_push_constants(
            cmdlist, pipeline, bindings, param_words.data(), push_bytes,
            groups, 1, 1,
            profiler_scopes ? "vulkan_sparse_axpy_f32" : nullptr);
        cmdlist->buffer_barrier(y_alloc.get_ptr(0), vector_bytes);
      };
  VulkanCommandReplayKey command_key;
  command_key.push(141);
  push_vulkan_command_key_range(command_key, x_alloc, 0, vector_bytes);
  push_vulkan_command_key_range(command_key, y_alloc, 0, vector_bytes);
  for (uint32_t word : param_words) {
    command_key.push(word);
  }
  command_key.push(groups);
  command_key.push_ptr(pipeline);
  command_key.push_ptr(bindings);
  if (!cache.sparse_axpy_command_replay.submit_or_record(
          this, device, command_key, profiler_scopes, record_axpy)) {
    enqueue_compute_op_lambda(record_axpy, {});
  }
  return cache.allocated_bytes();
}

std::size_t Program::vulkan_sparse_diagonal_refresh(
    Ndarray *values,
    Ndarray *diagonal_offsets,
    Ndarray *staging_inverse,
    Ndarray *status,
    std::size_t rows,
    std::size_t nnz) {
  auto submission_guard = acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(!vulkan_sparse_algebra_available(),
              "Vulkan sparse diagonal refresh is only available on "
              "Vulkan.");
  TI_ERROR_IF(rows == 0 || nnz == 0 ||
                  rows > std::numeric_limits<uint32_t>::max() ||
                  nnz > std::numeric_limits<uint32_t>::max(),
              "Vulkan sparse diagonal refresh geometry must fit in "
              "non-zero uint32 ranges.");
  check_vulkan_sparse_f32_vector("values", values, nnz);
  check_vulkan_sparse_i32_vector("diagonal offsets", diagonal_offsets,
                                 rows);
  check_vulkan_sparse_f32_vector("staging inverse", staging_inverse,
                                 rows);
  check_vulkan_sparse_i32_status(status);
  const auto values_alloc = values->get_device_allocation();
  const auto offsets_alloc = diagonal_offsets->get_device_allocation();
  const auto staging_alloc = staging_inverse->get_device_allocation();
  const auto status_alloc = status->get_device_allocation();
  TI_ERROR_IF(values_alloc == offsets_alloc || values_alloc == staging_alloc ||
                  values_alloc == status_alloc ||
                  offsets_alloc == staging_alloc ||
                  offsets_alloc == status_alloc ||
                  staging_alloc == status_alloc,
              "Vulkan sparse diagonal refresh resources must not alias.");

  const Ndarray *resources[] = {values, diagonal_offsets, staging_inverse,
                                status};
  retain_ndarrays_for_external_submission(resources, std::size(resources));
  const size_t values_bytes = nnz * sizeof(float32);
  const size_t offsets_bytes = rows * sizeof(int32_t);
  const size_t inverse_bytes = rows * sizeof(float32);
  const size_t status_bytes = sizeof(int32_t);
  Device *device = get_compute_device();
  TI_ERROR_IF(!device,
              "Vulkan sparse diagonal refresh requires a compute device.");
  auto cache_lease = get_sparse_algebra_cache(this, device);
  auto &cache = *cache_lease;
  Pipeline *pipeline = cache.sparse_diagonal_refresh_pipeline(device);
  ShaderResourceSet *bindings =
      cache
          .bind_sparse_diagonal_refresh(
              this, values_alloc, values_bytes, offsets_alloc,
              offsets_bytes, staging_alloc, inverse_bytes, status_alloc,
              status_bytes)
          .bindings;
  const std::array<uint32_t, 4> param_words{
      static_cast<uint32_t>(rows), static_cast<uint32_t>(nnz), 0u, 0u};
  const uint32_t push_bytes =
      static_cast<uint32_t>(param_words.size() * sizeof(uint32_t));
  constexpr std::size_t kMaxDispatchGroups = 65535;
  const uint32_t groups = static_cast<uint32_t>(std::min(
      kMaxDispatchGroups, (rows + kBlockSize - 1) / kBlockSize));
  const bool profiler_scopes = profiler != nullptr;
  auto record_refresh =
      [staging_alloc, status_alloc, inverse_bytes, status_bytes, pipeline,
       bindings, param_words, push_bytes, groups,
       profiler_scopes](Device * /*op_device*/, CommandList *cmdlist) {
        dispatch_pipeline_with_push_constants(
            cmdlist, pipeline, bindings, param_words.data(), push_bytes,
            groups, 1, 1,
            profiler_scopes ? "vulkan_sparse_diagonal_refresh_f32"
                            : nullptr);
        cmdlist->buffer_barrier(staging_alloc.get_ptr(0), inverse_bytes);
        cmdlist->buffer_barrier(status_alloc.get_ptr(0), status_bytes);
      };
  VulkanCommandReplayKey command_key;
  command_key.push(148);
  push_vulkan_command_key_range(command_key, values_alloc, 0, values_bytes);
  push_vulkan_command_key_range(command_key, offsets_alloc, 0,
                                offsets_bytes);
  push_vulkan_command_key_range(command_key, staging_alloc, 0,
                                inverse_bytes);
  push_vulkan_command_key_range(command_key, status_alloc, 0,
                                status_bytes);
  for (uint32_t word : param_words) {
    command_key.push(word);
  }
  command_key.push(groups);
  command_key.push_ptr(pipeline);
  command_key.push_ptr(bindings);
  if (!cache.sparse_diagonal_refresh_command_replay.submit_or_record(
          this, device, command_key, profiler_scopes, record_refresh)) {
    enqueue_compute_op_lambda(record_refresh, {});
  }
  return cache.allocated_bytes();
}

std::size_t Program::vulkan_sparse_diagonal_apply(
    Ndarray *inverse_diagonal,
    Ndarray *input,
    Ndarray *output,
    std::size_t n) {
  auto submission_guard = acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(!vulkan_sparse_algebra_available(),
              "Vulkan sparse diagonal apply is only available on Vulkan.");
  TI_ERROR_IF(n == 0 || n > std::numeric_limits<uint32_t>::max(),
              "Vulkan sparse diagonal apply length must be in [1, "
              "UINT32_MAX].");
  check_vulkan_sparse_f32_vector("inverse diagonal", inverse_diagonal, n);
  check_vulkan_sparse_f32_vector("input", input, n);
  check_vulkan_sparse_f32_vector("output", output, n);
  const auto inverse_alloc = inverse_diagonal->get_device_allocation();
  const auto input_alloc = input->get_device_allocation();
  const auto output_alloc = output->get_device_allocation();
  TI_ERROR_IF(inverse_alloc == input_alloc || inverse_alloc == output_alloc,
              "Vulkan sparse diagonal apply inverse storage must not alias "
              "an input or output vector.");

  const Ndarray *resources[] = {inverse_diagonal, input, output};
  retain_ndarrays_for_external_submission(resources, std::size(resources));
  const size_t vector_bytes = n * sizeof(float32);
  Device *device = get_compute_device();
  TI_ERROR_IF(!device,
              "Vulkan sparse diagonal apply requires a compute device.");
  auto cache_lease = get_sparse_algebra_cache(this, device);
  auto &cache = *cache_lease;
  Pipeline *pipeline = cache.sparse_diagonal_apply_pipeline(device);
  ShaderResourceSet *bindings =
      cache
          .bind_sparse_diagonal_apply(
              this, inverse_alloc, vector_bytes, input_alloc, vector_bytes,
              output_alloc, vector_bytes)
          .bindings;
  const std::array<uint32_t, 4> param_words{
      static_cast<uint32_t>(n), 0u, 0u, 0u};
  const uint32_t push_bytes =
      static_cast<uint32_t>(param_words.size() * sizeof(uint32_t));
  constexpr std::size_t kMaxDispatchGroups = 65535;
  const uint32_t groups = static_cast<uint32_t>(std::min(
      kMaxDispatchGroups, (n + kBlockSize - 1) / kBlockSize));
  const bool profiler_scopes = profiler != nullptr;
  auto record_apply =
      [output_alloc, vector_bytes, pipeline, bindings, param_words,
       push_bytes, groups,
       profiler_scopes](Device * /*op_device*/, CommandList *cmdlist) {
        dispatch_pipeline_with_push_constants(
            cmdlist, pipeline, bindings, param_words.data(), push_bytes,
            groups, 1, 1,
            profiler_scopes ? "vulkan_sparse_diagonal_apply_f32" : nullptr);
        cmdlist->buffer_barrier(output_alloc.get_ptr(0), vector_bytes);
      };
  VulkanCommandReplayKey command_key;
  command_key.push(142);
  push_vulkan_command_key_range(command_key, inverse_alloc, 0, vector_bytes);
  push_vulkan_command_key_range(command_key, input_alloc, 0, vector_bytes);
  push_vulkan_command_key_range(command_key, output_alloc, 0, vector_bytes);
  for (uint32_t word : param_words) {
    command_key.push(word);
  }
  command_key.push(groups);
  command_key.push_ptr(pipeline);
  command_key.push_ptr(bindings);
  if (!cache.sparse_diagonal_apply_command_replay.submit_or_record(
          this, device, command_key, profiler_scopes, record_apply)) {
    enqueue_compute_op_lambda(record_apply, {});
  }
  return cache.allocated_bytes();
}

std::size_t Program::vulkan_sparse_block_cholesky_refresh(
    Ndarray *values,
    Ndarray *diagonal_block_offsets,
    Ndarray *staging_factors,
    Ndarray *status,
    std::size_t block_rows,
    std::size_t block_nnz,
    std::size_t block_size) {
  auto submission_guard = acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(!vulkan_sparse_algebra_available(),
              "Vulkan sparse block Cholesky refresh is only available on "
              "Vulkan.");
  TI_ERROR_IF(block_rows == 0 || block_nnz == 0 ||
                  block_rows > std::numeric_limits<uint32_t>::max() ||
                  block_nnz > std::numeric_limits<uint32_t>::max(),
              "Vulkan sparse block Cholesky refresh geometry must fit in "
              "non-zero uint32 ranges.");
  TI_ERROR_IF(!supported_bsr_block_size(block_size),
              "Vulkan sparse block Cholesky refresh supports block sizes "
              "2 through 12, got {}.",
              block_size);
  TI_ERROR_IF(block_nnz >
                      std::numeric_limits<std::size_t>::max() /
                          block_size / block_size ||
                  block_rows >
                      std::numeric_limits<std::size_t>::max() /
                          block_size / block_size,
              "Vulkan sparse block Cholesky refresh dimensions overflow "
              "size_t.");
  const std::size_t value_count = block_nnz * block_size * block_size;
  const std::size_t factor_count = block_rows * block_size * block_size;
  check_vulkan_sparse_f32_vector("values", values, value_count);
  check_vulkan_sparse_i32_vector("diagonal block offsets",
                                 diagonal_block_offsets, block_rows);
  check_vulkan_sparse_f32_vector("staging factors", staging_factors,
                                 factor_count);
  check_vulkan_sparse_i32_status(status);
  const auto values_alloc = values->get_device_allocation();
  const auto offsets_alloc =
      diagonal_block_offsets->get_device_allocation();
  const auto staging_alloc = staging_factors->get_device_allocation();
  const auto status_alloc = status->get_device_allocation();
  TI_ERROR_IF(values_alloc == offsets_alloc || values_alloc == staging_alloc ||
                  values_alloc == status_alloc ||
                  offsets_alloc == staging_alloc ||
                  offsets_alloc == status_alloc ||
                  staging_alloc == status_alloc,
              "Vulkan sparse block Cholesky refresh resources must not "
              "alias.");

  const Ndarray *resources[] = {values, diagonal_block_offsets,
                                staging_factors, status};
  retain_ndarrays_for_external_submission(resources, std::size(resources));
  const size_t values_bytes = value_count * sizeof(float32);
  const size_t offsets_bytes = block_rows * sizeof(int32_t);
  const size_t factor_bytes = factor_count * sizeof(float32);
  const size_t status_bytes = sizeof(int32_t);
  Device *device = get_compute_device();
  TI_ERROR_IF(!device,
              "Vulkan sparse block Cholesky refresh requires a compute "
              "device.");
  auto cache_lease = get_sparse_algebra_cache(this, device);
  auto &cache = *cache_lease;
  Pipeline *pipeline = cache.sparse_block_cholesky_refresh_pipeline(device);
  ShaderResourceSet *bindings =
      cache
          .bind_sparse_block_cholesky_refresh(
              this, values_alloc, values_bytes, offsets_alloc,
              offsets_bytes, staging_alloc, factor_bytes, status_alloc,
              status_bytes)
          .bindings;
  const std::array<uint32_t, 4> param_words{
      static_cast<uint32_t>(block_rows),
      static_cast<uint32_t>(block_nnz),
      static_cast<uint32_t>(block_size), 0u};
  const uint32_t push_bytes =
      static_cast<uint32_t>(param_words.size() * sizeof(uint32_t));
  constexpr std::size_t kMaxDispatchGroups = 65535;
  const uint32_t groups = static_cast<uint32_t>(std::min(
      kMaxDispatchGroups,
      (block_rows + kBlockSize - 1) / kBlockSize));
  const bool profiler_scopes = profiler != nullptr;
  auto record_refresh =
      [staging_alloc, status_alloc, factor_bytes, status_bytes, pipeline,
       bindings, param_words, push_bytes, groups,
       profiler_scopes](Device * /*op_device*/, CommandList *cmdlist) {
        dispatch_pipeline_with_push_constants(
            cmdlist, pipeline, bindings, param_words.data(), push_bytes,
            groups, 1, 1,
            profiler_scopes
                ? "vulkan_sparse_block_cholesky_refresh_f32"
                : nullptr);
        cmdlist->buffer_barrier(staging_alloc.get_ptr(0), factor_bytes);
        cmdlist->buffer_barrier(status_alloc.get_ptr(0), status_bytes);
      };
  VulkanCommandReplayKey command_key;
  command_key.push(149);
  push_vulkan_command_key_range(command_key, values_alloc, 0, values_bytes);
  push_vulkan_command_key_range(command_key, offsets_alloc, 0,
                                offsets_bytes);
  push_vulkan_command_key_range(command_key, staging_alloc, 0,
                                factor_bytes);
  push_vulkan_command_key_range(command_key, status_alloc, 0,
                                status_bytes);
  for (uint32_t word : param_words) {
    command_key.push(word);
  }
  command_key.push(groups);
  command_key.push_ptr(pipeline);
  command_key.push_ptr(bindings);
  if (!cache.sparse_block_cholesky_refresh_command_replay.submit_or_record(
          this, device, command_key, profiler_scopes, record_refresh)) {
    enqueue_compute_op_lambda(record_refresh, {});
  }
  return cache.allocated_bytes();
}

std::size_t Program::vulkan_sparse_block_diagonal_apply(
    Ndarray *factor_blocks,
    Ndarray *input,
    Ndarray *output,
    std::size_t block_rows,
    std::size_t block_size) {
  auto submission_guard = acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(
      !vulkan_sparse_algebra_available(),
      "Vulkan sparse block diagonal apply is only available on Vulkan.");
  TI_ERROR_IF(block_rows == 0 ||
                  block_rows > std::numeric_limits<uint32_t>::max(),
              "Vulkan sparse block diagonal apply block_rows must be in "
              "[1, UINT32_MAX].");
  TI_ERROR_IF(!supported_bsr_block_size(block_size),
              "Vulkan sparse block diagonal apply supports block sizes 2 through 12, got {}.",
              block_size);
  TI_ERROR_IF(
      block_rows > std::numeric_limits<std::size_t>::max() / block_size ||
          block_rows * block_size >
              std::numeric_limits<std::size_t>::max() / block_size,
      "Vulkan sparse block diagonal apply dimensions overflow size_t.");
  const std::size_t rows = block_rows * block_size;
  const std::size_t factor_count = rows * block_size;
  TI_ERROR_IF(rows > std::numeric_limits<uint32_t>::max() ||
                  factor_count > std::numeric_limits<uint32_t>::max(),
              "Vulkan sparse block diagonal apply scalar dimensions exceed "
              "UINT32_MAX.");
  check_vulkan_sparse_f32_vector("Cholesky factors", factor_blocks,
                                 factor_count);
  check_vulkan_sparse_f32_vector("input", input, rows);
  check_vulkan_sparse_f32_vector("output", output, rows);
  const auto factor_alloc = factor_blocks->get_device_allocation();
  const auto input_alloc = input->get_device_allocation();
  const auto output_alloc = output->get_device_allocation();
  TI_ERROR_IF(factor_alloc == input_alloc || factor_alloc == output_alloc,
              "Vulkan sparse block Cholesky storage must not alias "
              "an input or output vector.");

  const Ndarray *resources[] = {factor_blocks, input, output};
  retain_ndarrays_for_external_submission(resources, std::size(resources));
  const size_t factor_bytes = factor_count * sizeof(float32);
  const size_t vector_bytes = rows * sizeof(float32);
  Device *device = get_compute_device();
  TI_ERROR_IF(!device,
              "Vulkan sparse block diagonal apply requires a compute "
              "device.");
  auto cache_lease = get_sparse_algebra_cache(this, device);
  auto &cache = *cache_lease;
  Pipeline *pipeline = cache.sparse_block_cholesky_apply_pipeline(device);
  ShaderResourceSet *bindings =
      cache
          .bind_sparse_block_cholesky_apply(
              this, factor_alloc, factor_bytes, input_alloc, vector_bytes,
              output_alloc, vector_bytes)
          .bindings;
  const std::array<uint32_t, 4> param_words{
      static_cast<uint32_t>(block_rows),
      static_cast<uint32_t>(block_size), 0u, 0u};
  const uint32_t push_bytes =
      static_cast<uint32_t>(param_words.size() * sizeof(uint32_t));
  constexpr std::size_t kMaxDispatchGroups = 65535;
  const uint32_t groups = static_cast<uint32_t>(std::min(
      kMaxDispatchGroups,
      (block_rows + kBlockSize - 1) / kBlockSize));
  const bool profiler_scopes = profiler != nullptr;
  auto record_apply =
      [output_alloc, vector_bytes, pipeline, bindings, param_words,
       push_bytes, groups,
       profiler_scopes](Device * /*op_device*/, CommandList *cmdlist) {
        dispatch_pipeline_with_push_constants(
            cmdlist, pipeline, bindings, param_words.data(), push_bytes,
            groups, 1, 1,
            profiler_scopes
                ? "vulkan_sparse_block_cholesky_apply_f32"
                : nullptr);
        cmdlist->buffer_barrier(output_alloc.get_ptr(0), vector_bytes);
      };
  VulkanCommandReplayKey command_key;
  command_key.push(143);
  push_vulkan_command_key_range(command_key, factor_alloc, 0, factor_bytes);
  push_vulkan_command_key_range(command_key, input_alloc, 0, vector_bytes);
  push_vulkan_command_key_range(command_key, output_alloc, 0, vector_bytes);
  for (uint32_t word : param_words) {
    command_key.push(word);
  }
  command_key.push(groups);
  command_key.push_ptr(pipeline);
  command_key.push_ptr(bindings);
  if (!cache.sparse_block_cholesky_apply_command_replay.submit_or_record(
          this, device, command_key, profiler_scopes, record_apply)) {
    enqueue_compute_op_lambda(record_apply, {});
  }
  return cache.allocated_bytes();
}

namespace {

std::size_t vulkan_sparse_dot_impl(Program *program,
                                   Ndarray *x,
                                   Ndarray *y,
                                   Ndarray *output,
                                   std::size_t n,
                                   bool take_sqrt) {
  TI_ERROR_IF(!program->vulkan_sparse_algebra_available(),
              "Vulkan sparse dot/norm is only available on Vulkan.");
  TI_ERROR_IF(n == 0 || n > std::numeric_limits<uint32_t>::max(),
              "Vulkan sparse dot/norm length must be in [1, UINT32_MAX].");
  check_vulkan_sparse_f32_vector("x", x, n);
  check_vulkan_sparse_f32_vector("y", y, n);
  check_vulkan_sparse_f32_output(output);
  const auto x_alloc = x->get_device_allocation();
  const auto y_alloc = y->get_device_allocation();
  const auto output_alloc = output->get_device_allocation();
  TI_ERROR_IF(output_alloc == x_alloc || output_alloc == y_alloc,
              "Vulkan sparse dot/norm output must not alias an input "
              "buffer.");

  const Ndarray *resources[] = {x, y, output};
  program->retain_ndarrays_for_external_submission(resources,
                                                    std::size(resources));
  const size_t vector_bytes = n * sizeof(float32);
  constexpr size_t kTargetItemsPerGroup = 1024;
  constexpr size_t kMaxDispatchGroups = 65535;
  const size_t group_count = std::min(
      kMaxDispatchGroups,
      (n + kTargetItemsPerGroup - 1) / kTargetItemsPerGroup);
  const uint32_t groups = static_cast<uint32_t>(group_count);
  const size_t partial_bytes = group_count * sizeof(float32);
  Device *device = program->get_compute_device();
  TI_ERROR_IF(!device,
              "Vulkan sparse dot/norm requires a compute device.");
  auto cache_lease = get_sparse_algebra_cache(program, device);
  auto &cache = *cache_lease;
  if (cache.has_workspace_allocs() &&
      cache.needs_partial_realloc(partial_bytes)) {
    program->synchronize();
  }
  cache.ensure_partial(partial_bytes);
  const auto partial_alloc = cache.partial;
  Pipeline *partial_pipeline = cache.sparse_dot_partial_pipeline(device);
  ShaderResourceSet *partial_bindings =
      cache
          .bind_sparse_dot_partial(program, x_alloc, vector_bytes, y_alloc,
                                   vector_bytes, partial_alloc, partial_bytes)
          .bindings;
  const std::array<uint32_t, 4> param_words{
      static_cast<uint32_t>(n), 0u, 0u, 0u};
  const uint32_t push_bytes =
      static_cast<uint32_t>(param_words.size() * sizeof(uint32_t));
  const bool profiler_scopes = program->profiler != nullptr;
  auto record_dot_partial =
      [partial_alloc, partial_bytes, partial_pipeline, partial_bindings,
       param_words, push_bytes, groups,
       profiler_scopes](Device * /*op_device*/, CommandList *cmdlist) {
        dispatch_pipeline_with_push_constants(
            cmdlist, partial_pipeline, partial_bindings, param_words.data(),
            push_bytes, groups, 1, 1,
            profiler_scopes ? "vulkan_sparse_dot_partial_f32" : nullptr);
        cmdlist->buffer_barrier(partial_alloc.get_ptr(0), partial_bytes);
      };
  VulkanCommandReplayKey partial_key;
  partial_key.push(142);
  push_vulkan_command_key_range(partial_key, x_alloc, 0, vector_bytes);
  push_vulkan_command_key_range(partial_key, y_alloc, 0, vector_bytes);
  push_vulkan_command_key_range(partial_key, partial_alloc, 0,
                                partial_bytes);
  for (uint32_t word : param_words) {
    partial_key.push(word);
  }
  partial_key.push(groups);
  partial_key.push_ptr(partial_pipeline);
  partial_key.push_ptr(partial_bindings);
  if (!cache.sparse_dot_partial_command_replay.submit_or_record(
          program, device, partial_key, profiler_scopes,
          record_dot_partial)) {
    program->enqueue_compute_op_lambda(record_dot_partial, {});
  }

  const size_t reduce_workspace = vulkan_reduce_storage_impl(
      program, partial_alloc, output_alloc, group_count, sizeof(float32),
      sizeof(float32), 1, 0, 0, sizeof(float32), 0, sizeof(float32), false,
      false);
  if (take_sqrt) {
    constexpr size_t kScalarBytes = sizeof(float32);
    Pipeline *sqrt_pipeline = cache.sparse_sqrt_scalar_pipeline(device);
    ShaderResourceSet *sqrt_bindings =
        cache.bind_sparse_sqrt_scalar(program, output_alloc, kScalarBytes)
            .bindings;
    auto record_sqrt = [output_alloc, sqrt_pipeline, sqrt_bindings,
                        profiler_scopes](Device * /*op_device*/,
                                         CommandList *cmdlist) {
      dispatch_pipeline(cmdlist, sqrt_pipeline, sqrt_bindings, 1, 1, 1,
                        profiler_scopes
                            ? "vulkan_sparse_sqrt_scalar_f32"
                            : nullptr);
      cmdlist->buffer_barrier(output_alloc.get_ptr(0), sizeof(float32));
    };
    VulkanCommandReplayKey sqrt_key;
    sqrt_key.push(143);
    push_vulkan_command_key_range(sqrt_key, output_alloc, 0, kScalarBytes);
    sqrt_key.push_ptr(sqrt_pipeline);
    sqrt_key.push_ptr(sqrt_bindings);
    if (!cache.sparse_sqrt_scalar_command_replay.submit_or_record(
            program, device, sqrt_key, profiler_scopes, record_sqrt)) {
      program->enqueue_compute_op_lambda(record_sqrt, {});
    }
  }
  return cache.allocated_bytes() + reduce_workspace;
}

}  // namespace

std::size_t Program::vulkan_sparse_dot(Ndarray *x,
                                       Ndarray *y,
                                       Ndarray *output,
                                       std::size_t n) {
  auto submission_guard = acquire_runtime_resource_submission_guard();
  return vulkan_sparse_dot_impl(this, x, y, output, n, false);
}

std::size_t Program::vulkan_sparse_norm(Ndarray *x,
                                        Ndarray *output,
                                        std::size_t n) {
  auto submission_guard = acquire_runtime_resource_submission_guard();
  return vulkan_sparse_dot_impl(this, x, x, output, n, true);
}

std::size_t Program::vulkan_sparse_scalar_divide(Ndarray *numerator,
                                                 Ndarray *denominator,
                                                 Ndarray *quotient,
                                                 Ndarray *status) {
  auto submission_guard = acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(!vulkan_sparse_algebra_available(),
              "Vulkan sparse scalar divide is only available on Vulkan.");
  check_vulkan_sparse_f32_output(numerator);
  check_vulkan_sparse_f32_output(denominator);
  check_vulkan_sparse_f32_output(quotient);
  check_vulkan_sparse_i32_status(status);
  const std::array<DeviceAllocation, 4> allocs{
      numerator->get_device_allocation(), denominator->get_device_allocation(),
      quotient->get_device_allocation(), status->get_device_allocation()};
  for (std::size_t i = 0; i < allocs.size(); ++i) {
    for (std::size_t j = i + 1; j < allocs.size(); ++j) {
      TI_ERROR_IF(allocs[i] == allocs[j],
                  "Vulkan sparse scalar divide buffers must not alias.");
    }
  }
  const Ndarray *resources[] = {numerator, denominator, quotient, status};
  retain_ndarrays_for_external_submission(resources, std::size(resources));
  constexpr size_t kScalarBytes = sizeof(float32);
  Device *device = get_compute_device();
  TI_ERROR_IF(!device,
              "Vulkan sparse scalar divide requires a compute device.");
  auto cache_lease = get_sparse_algebra_cache(this, device);
  auto &cache = *cache_lease;
  Pipeline *pipeline = cache.sparse_scalar_divide_pipeline(device);
  ShaderResourceSet *bindings =
      cache
          .bind_sparse_scalar_divide(this, allocs[0], allocs[1], allocs[2],
                                     allocs[3], kScalarBytes)
          .bindings;
  const bool profiler_scopes = profiler != nullptr;
  auto record_divide =
      [allocs, pipeline, bindings,
       profiler_scopes](Device * /*op_device*/, CommandList *cmdlist) {
        dispatch_pipeline(cmdlist, pipeline, bindings, 1, 1, 1,
                          profiler_scopes
                              ? "vulkan_sparse_scalar_divide_f32"
                              : nullptr);
        cmdlist->buffer_barrier(allocs[2].get_ptr(0), sizeof(float32));
        cmdlist->buffer_barrier(allocs[3].get_ptr(0), sizeof(int32_t));
      };
  VulkanCommandReplayKey command_key;
  command_key.push(144);
  push_vulkan_command_key_range(command_key, allocs[0], 0, kScalarBytes);
  push_vulkan_command_key_range(command_key, allocs[1], 0, kScalarBytes);
  push_vulkan_command_key_range(command_key, allocs[2], 0, kScalarBytes);
  push_vulkan_command_key_range(command_key, allocs[3], 0, sizeof(int32_t));
  command_key.push_ptr(pipeline);
  command_key.push_ptr(bindings);
  if (!cache.sparse_scalar_divide_command_replay.submit_or_record(
          this, device, command_key, profiler_scopes, record_divide)) {
    enqueue_compute_op_lambda(record_divide, {});
  }
  return cache.allocated_bytes();
}

std::size_t Program::vulkan_sparse_cg_update(Ndarray *direction,
                                             Ndarray *applied_direction,
                                             Ndarray *alpha,
                                             Ndarray *solution,
                                             Ndarray *residual,
                                             std::size_t n) {
  auto submission_guard = acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(!vulkan_sparse_algebra_available(),
              "Vulkan sparse CG update is only available on Vulkan.");
  TI_ERROR_IF(n == 0 || n > std::numeric_limits<uint32_t>::max(),
              "Vulkan sparse CG update length must be in [1, UINT32_MAX].");
  check_vulkan_sparse_f32_vector("direction", direction, n);
  check_vulkan_sparse_f32_vector("applied direction", applied_direction,
                                 n);
  check_vulkan_sparse_f32_output(alpha);
  check_vulkan_sparse_f32_vector("solution", solution, n);
  check_vulkan_sparse_f32_vector("residual", residual, n);
  const std::array<DeviceAllocation, 5> allocs{
      direction->get_device_allocation(),
      applied_direction->get_device_allocation(),
      alpha->get_device_allocation(), solution->get_device_allocation(),
      residual->get_device_allocation()};
  for (std::size_t i = 0; i < allocs.size(); ++i) {
    for (std::size_t j = i + 1; j < allocs.size(); ++j) {
      TI_ERROR_IF(allocs[i] == allocs[j],
                  "Vulkan sparse CG update buffers must not alias.");
    }
  }
  const Ndarray *resources[] = {direction, applied_direction, alpha, solution,
                                residual};
  retain_ndarrays_for_external_submission(resources, std::size(resources));
  const size_t vector_bytes = n * sizeof(float32);
  Device *device = get_compute_device();
  TI_ERROR_IF(!device,
              "Vulkan sparse CG update requires a compute device.");
  auto cache_lease = get_sparse_algebra_cache(this, device);
  auto &cache = *cache_lease;
  Pipeline *pipeline = cache.sparse_cg_update_pipeline(device);
  ShaderResourceSet *bindings =
      cache
          .bind_sparse_cg_update(this, allocs[0], allocs[1], allocs[2],
                                 allocs[3], allocs[4], vector_bytes)
          .bindings;
  const std::array<uint32_t, 4> param_words{
      static_cast<uint32_t>(n), 0u, 0u, 0u};
  const uint32_t push_bytes =
      static_cast<uint32_t>(param_words.size() * sizeof(uint32_t));
  constexpr std::size_t kMaxDispatchGroups = 65535;
  const uint32_t groups = static_cast<uint32_t>(std::min(
      kMaxDispatchGroups, (n + kBlockSize - 1) / kBlockSize));
  const bool profiler_scopes = profiler != nullptr;
  auto record_update =
      [allocs, vector_bytes, pipeline, bindings, param_words, push_bytes,
       groups, profiler_scopes](Device * /*op_device*/, CommandList *cmdlist) {
        dispatch_pipeline_with_push_constants(
            cmdlist, pipeline, bindings, param_words.data(), push_bytes,
            groups, 1, 1,
            profiler_scopes ? "vulkan_sparse_cg_update_f32" : nullptr);
        cmdlist->buffer_barrier(allocs[3].get_ptr(0), vector_bytes);
        cmdlist->buffer_barrier(allocs[4].get_ptr(0), vector_bytes);
      };
  VulkanCommandReplayKey command_key;
  command_key.push(145);
  push_vulkan_command_key_range(command_key, allocs[0], 0, vector_bytes);
  push_vulkan_command_key_range(command_key, allocs[1], 0, vector_bytes);
  push_vulkan_command_key_range(command_key, allocs[2], 0, sizeof(float32));
  push_vulkan_command_key_range(command_key, allocs[3], 0, vector_bytes);
  push_vulkan_command_key_range(command_key, allocs[4], 0, vector_bytes);
  for (uint32_t word : param_words) {
    command_key.push(word);
  }
  command_key.push(groups);
  command_key.push_ptr(pipeline);
  command_key.push_ptr(bindings);
  if (!cache.sparse_cg_update_command_replay.submit_or_record(
          this, device, command_key, profiler_scopes, record_update)) {
    enqueue_compute_op_lambda(record_update, {});
  }
  return cache.allocated_bytes();
}

std::size_t Program::vulkan_sparse_cg_direction(Ndarray *residual,
                                                Ndarray *beta,
                                                Ndarray *direction,
                                                std::size_t n) {
  auto submission_guard = acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(!vulkan_sparse_algebra_available(),
              "Vulkan sparse CG direction is only available on Vulkan.");
  TI_ERROR_IF(n == 0 || n > std::numeric_limits<uint32_t>::max(),
              "Vulkan sparse CG direction length must be in [1, UINT32_MAX].");
  check_vulkan_sparse_f32_vector("residual", residual, n);
  check_vulkan_sparse_f32_output(beta);
  check_vulkan_sparse_f32_vector("direction", direction, n);
  const std::array<DeviceAllocation, 3> allocs{
      residual->get_device_allocation(), beta->get_device_allocation(),
      direction->get_device_allocation()};
  TI_ERROR_IF(allocs[0] == allocs[1] || allocs[0] == allocs[2] ||
                  allocs[1] == allocs[2],
              "Vulkan sparse CG direction buffers must not alias.");
  const Ndarray *resources[] = {residual, beta, direction};
  retain_ndarrays_for_external_submission(resources, std::size(resources));
  const size_t vector_bytes = n * sizeof(float32);
  Device *device = get_compute_device();
  TI_ERROR_IF(!device,
              "Vulkan sparse CG direction requires a compute device.");
  auto cache_lease = get_sparse_algebra_cache(this, device);
  auto &cache = *cache_lease;
  Pipeline *pipeline = cache.sparse_cg_direction_pipeline(device);
  ShaderResourceSet *bindings =
      cache
          .bind_sparse_cg_direction(this, allocs[0], allocs[1], allocs[2],
                                    vector_bytes)
          .bindings;
  const std::array<uint32_t, 4> param_words{
      static_cast<uint32_t>(n), 0u, 0u, 0u};
  const uint32_t push_bytes =
      static_cast<uint32_t>(param_words.size() * sizeof(uint32_t));
  constexpr std::size_t kMaxDispatchGroups = 65535;
  const uint32_t groups = static_cast<uint32_t>(std::min(
      kMaxDispatchGroups, (n + kBlockSize - 1) / kBlockSize));
  const bool profiler_scopes = profiler != nullptr;
  auto record_direction =
      [allocs, vector_bytes, pipeline, bindings, param_words, push_bytes,
       groups, profiler_scopes](Device * /*op_device*/, CommandList *cmdlist) {
        dispatch_pipeline_with_push_constants(
            cmdlist, pipeline, bindings, param_words.data(), push_bytes,
            groups, 1, 1,
            profiler_scopes ? "vulkan_sparse_cg_direction_f32" : nullptr);
        cmdlist->buffer_barrier(allocs[2].get_ptr(0), vector_bytes);
      };
  VulkanCommandReplayKey command_key;
  command_key.push(146);
  push_vulkan_command_key_range(command_key, allocs[0], 0, vector_bytes);
  push_vulkan_command_key_range(command_key, allocs[1], 0, sizeof(float32));
  push_vulkan_command_key_range(command_key, allocs[2], 0, vector_bytes);
  for (uint32_t word : param_words) {
    command_key.push(word);
  }
  command_key.push(groups);
  command_key.push_ptr(pipeline);
  command_key.push_ptr(bindings);
  if (!cache.sparse_cg_direction_command_replay.submit_or_record(
          this, device, command_key, profiler_scopes, record_direction)) {
    enqueue_compute_op_lambda(record_direction, {});
  }
  return cache.allocated_bytes();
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
  auto submission_guard = acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(!vulkan_sparse_algebra_available(),
              "Vulkan sparse MINRES is only available on Vulkan.");
  TI_ERROR_IF(stage > 4 || !std::isfinite(absolute_tolerance) ||
                  !std::isfinite(relative_tolerance) ||
                  absolute_tolerance < 0.0f || relative_tolerance < 0.0f ||
                  (absolute_tolerance == 0.0f &&
                   relative_tolerance == 0.0f),
              "Vulkan sparse MINRES scalar stage received invalid "
              "controls.");
  check_vulkan_sparse_f32_output(initial_residual_squared);
  check_vulkan_sparse_f32_output(rhs_squared);
  check_vulkan_sparse_f32_output(dot);
  check_vulkan_sparse_i32_vector("MINRES state", state, 33);
  const std::array<DeviceAllocation, 4> allocs{
      initial_residual_squared->get_device_allocation(),
      rhs_squared->get_device_allocation(), dot->get_device_allocation(),
      state->get_device_allocation()};
  for (std::size_t i = 0; i < allocs.size(); ++i) {
    for (std::size_t j = i + 1; j < allocs.size(); ++j) {
      TI_ERROR_IF(allocs[i] == allocs[j],
                  "Vulkan sparse MINRES scalar buffers must not alias.");
    }
  }
  const Ndarray *resources[] = {initial_residual_squared, rhs_squared, dot,
                                state};
  retain_ndarrays_for_external_submission(resources, std::size(resources));
  Device *device = get_compute_device();
  TI_ERROR_IF(!device, "Vulkan sparse MINRES requires a compute device.");
  auto cache_lease = get_sparse_algebra_cache(this, device);
  auto &cache = *cache_lease;
  Pipeline *pipeline = cache.sparse_minres_scalar_pipeline(device);
  ShaderResourceSet *bindings =
      cache
          .bind_sparse_minres_scalar(this, allocs[0], allocs[1], allocs[2],
                                     allocs[3])
          .bindings;
  const uint32_t flags = (limit_reached ? 1u : 0u) |
                         (has_preconditioner ? 2u : 0u) |
                         (stop_on_estimate ? 4u : 0u);
  const std::array<uint32_t, 4> param_words{
      vulkan_sparse_f32_word(absolute_tolerance),
      vulkan_sparse_f32_word(relative_tolerance), stage, flags};
  const uint32_t push_bytes =
      static_cast<uint32_t>(param_words.size() * sizeof(uint32_t));
  const bool profiler_scopes = profiler != nullptr;
  auto record_scalar =
      [allocs, pipeline, bindings, param_words, push_bytes,
       profiler_scopes](Device * /*op_device*/, CommandList *cmdlist) {
        dispatch_pipeline_with_push_constants(
            cmdlist, pipeline, bindings, param_words.data(), push_bytes, 1,
            1, 1,
            profiler_scopes ? "vulkan_sparse_minres_scalar_f32" : nullptr);
        cmdlist->buffer_barrier(allocs[3].get_ptr(0),
                                33 * sizeof(uint32_t));
      };
  VulkanCommandReplayKey command_key;
  command_key.push(150);
  push_vulkan_command_key_range(command_key, allocs[0], 0, sizeof(float32));
  push_vulkan_command_key_range(command_key, allocs[1], 0, sizeof(float32));
  push_vulkan_command_key_range(command_key, allocs[2], 0, sizeof(float32));
  push_vulkan_command_key_range(command_key, allocs[3], 0,
                                33 * sizeof(uint32_t));
  for (uint32_t word : param_words) {
    command_key.push(word);
  }
  command_key.push_ptr(pipeline);
  command_key.push_ptr(bindings);
  if (!cache.sparse_minres_scalar_command_replay.submit_or_record(
          this, device, command_key, profiler_scopes, record_scalar)) {
    enqueue_compute_op_lambda(record_scalar, {});
  }
  return cache.allocated_bytes();
}

std::size_t Program::vulkan_sparse_minres_vector_state(
    Ndarray *source,
    Ndarray *destination,
    Ndarray *state,
    std::size_t n,
    std::uint32_t coefficient,
    bool add) {
  auto submission_guard = acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(!vulkan_sparse_algebra_available(),
              "Vulkan sparse MINRES is only available on Vulkan.");
  TI_ERROR_IF(n == 0 || n > std::numeric_limits<uint32_t>::max() ||
                  coefficient >= 25,
              "Vulkan sparse MINRES vector stage received invalid "
              "geometry.");
  check_vulkan_sparse_f32_vector("MINRES source", source, n);
  check_vulkan_sparse_f32_vector("MINRES destination", destination, n);
  check_vulkan_sparse_i32_vector("MINRES state", state, 33);
  const std::array<DeviceAllocation, 3> allocs{
      source->get_device_allocation(), destination->get_device_allocation(),
      state->get_device_allocation()};
  TI_ERROR_IF(allocs[0] == allocs[1] || allocs[0] == allocs[2] ||
                  allocs[1] == allocs[2],
              "Vulkan sparse MINRES vector buffers must not alias.");
  const Ndarray *resources[] = {source, destination, state};
  retain_ndarrays_for_external_submission(resources, std::size(resources));
  const size_t vector_bytes = n * sizeof(float32);
  Device *device = get_compute_device();
  TI_ERROR_IF(!device, "Vulkan sparse MINRES requires a compute device.");
  auto cache_lease = get_sparse_algebra_cache(this, device);
  auto &cache = *cache_lease;
  Pipeline *pipeline = cache.sparse_minres_vector_state_pipeline(device);
  ShaderResourceSet *bindings =
      cache
          .bind_sparse_minres_vector_state(this, allocs[0], allocs[1],
                                            allocs[2], vector_bytes)
          .bindings;
  const std::array<uint32_t, 4> param_words{
      static_cast<uint32_t>(n), coefficient, add ? 1u : 0u, 0u};
  const uint32_t push_bytes =
      static_cast<uint32_t>(param_words.size() * sizeof(uint32_t));
  constexpr std::size_t kMaxDispatchGroups = 65535;
  const uint32_t groups = static_cast<uint32_t>(std::min(
      kMaxDispatchGroups, (n + kBlockSize - 1) / kBlockSize));
  const bool profiler_scopes = profiler != nullptr;
  auto record_vector =
      [allocs, vector_bytes, pipeline, bindings, param_words, push_bytes,
       groups,
       profiler_scopes](Device * /*op_device*/, CommandList *cmdlist) {
        dispatch_pipeline_with_push_constants(
            cmdlist, pipeline, bindings, param_words.data(), push_bytes,
            groups, 1, 1,
            profiler_scopes ? "vulkan_sparse_minres_vector_state_f32"
                            : nullptr);
        cmdlist->buffer_barrier(allocs[1].get_ptr(0), vector_bytes);
      };
  VulkanCommandReplayKey command_key;
  command_key.push(151);
  push_vulkan_command_key_range(command_key, allocs[0], 0, vector_bytes);
  push_vulkan_command_key_range(command_key, allocs[1], 0, vector_bytes);
  push_vulkan_command_key_range(command_key, allocs[2], 0,
                                33 * sizeof(uint32_t));
  for (uint32_t word : param_words) {
    command_key.push(word);
  }
  command_key.push(groups);
  command_key.push_ptr(pipeline);
  command_key.push_ptr(bindings);
  if (!cache.sparse_minres_vector_state_command_replay.submit_or_record(
          this, device, command_key, profiler_scopes, record_vector)) {
    enqueue_compute_op_lambda(record_vector, {});
  }
  return cache.allocated_bytes();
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
  auto submission_guard = acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(!vulkan_sparse_algebra_available(),
              "Vulkan sparse MINRES is only available on Vulkan.");
  TI_ERROR_IF(n == 0 || n > std::numeric_limits<uint32_t>::max(),
              "Vulkan sparse MINRES commit received invalid geometry.");
  Ndarray *vectors[] = {v, r1, r2, lanczos_residual, w_older,
                        w_old, w, solution};
  const char *roles[] = {"v", "r1", "r2", "Lanczos residual",
                         "older direction", "old direction", "direction",
                         "solution"};
  for (std::size_t i = 0; i < std::size(vectors); ++i) {
    check_vulkan_sparse_f32_vector(roles[i], vectors[i], n);
  }
  check_vulkan_sparse_i32_vector("MINRES state", state, 33);
  const std::array<DeviceAllocation, 9> allocs{
      v->get_device_allocation(),
      r1->get_device_allocation(),
      r2->get_device_allocation(),
      lanczos_residual->get_device_allocation(),
      w_older->get_device_allocation(),
      w_old->get_device_allocation(),
      w->get_device_allocation(),
      solution->get_device_allocation(),
      state->get_device_allocation()};
  for (std::size_t i = 0; i < allocs.size(); ++i) {
    for (std::size_t j = i + 1; j < allocs.size(); ++j) {
      TI_ERROR_IF(allocs[i] == allocs[j],
                  "Vulkan sparse MINRES commit buffers must not alias.");
    }
  }
  const Ndarray *resources[] = {v,       r1,    r2,       lanczos_residual,
                                w_older, w_old, w,        solution,
                                state};
  retain_ndarrays_for_external_submission(resources, std::size(resources));
  const size_t vector_bytes = n * sizeof(float32);
  Device *device = get_compute_device();
  TI_ERROR_IF(!device, "Vulkan sparse MINRES requires a compute device.");
  auto cache_lease = get_sparse_algebra_cache(this, device);
  auto &cache = *cache_lease;
  Pipeline *pipeline = cache.sparse_minres_commit_pipeline(device);
  ShaderResourceSet *bindings =
      cache.bind_sparse_minres_commit(this, allocs, vector_bytes).bindings;
  const std::array<uint32_t, 4> param_words{
      static_cast<uint32_t>(n), 0u, 0u, 0u};
  const uint32_t push_bytes =
      static_cast<uint32_t>(param_words.size() * sizeof(uint32_t));
  constexpr std::size_t kMaxDispatchGroups = 65535;
  const uint32_t groups = static_cast<uint32_t>(std::min(
      kMaxDispatchGroups, (n + kBlockSize - 1) / kBlockSize));
  const bool profiler_scopes = profiler != nullptr;
  auto record_commit =
      [allocs, vector_bytes, pipeline, bindings, param_words, push_bytes,
       groups,
       profiler_scopes](Device * /*op_device*/, CommandList *cmdlist) {
        dispatch_pipeline_with_push_constants(
            cmdlist, pipeline, bindings, param_words.data(), push_bytes,
            groups, 1, 1,
            profiler_scopes ? "vulkan_sparse_minres_commit_f32" : nullptr);
        for (std::size_t index : {1u, 2u, 4u, 5u, 6u, 7u}) {
          cmdlist->buffer_barrier(allocs[index].get_ptr(0), vector_bytes);
        }
      };
  VulkanCommandReplayKey command_key;
  command_key.push(152);
  for (std::size_t index = 0; index < allocs.size(); ++index) {
    push_vulkan_command_key_range(
        command_key, allocs[index], 0,
        index == 8 ? 33 * sizeof(uint32_t) : vector_bytes);
  }
  for (uint32_t word : param_words) {
    command_key.push(word);
  }
  command_key.push(groups);
  command_key.push_ptr(pipeline);
  command_key.push_ptr(bindings);
  if (!cache.sparse_minres_commit_command_replay.submit_or_record(
          this, device, command_key, profiler_scopes, record_commit)) {
    enqueue_compute_op_lambda(record_commit, {});
  }
  return cache.allocated_bytes();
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
  auto submission_guard = acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(!vulkan_sparse_algebra_available(),
              "Vulkan sparse BiCGSTAB is only available on Vulkan.");
  TI_ERROR_IF(stage > 6 || !std::isfinite(absolute_tolerance) ||
                  !std::isfinite(relative_tolerance) ||
                  absolute_tolerance < 0.0f || relative_tolerance < 0.0f ||
                  (absolute_tolerance == 0.0f &&
                   relative_tolerance == 0.0f),
              "Vulkan sparse BiCGSTAB scalar stage received invalid "
              "controls.");
  check_vulkan_sparse_f32_output(initial_residual_squared);
  check_vulkan_sparse_f32_output(rhs_squared);
  check_vulkan_sparse_f32_output(dot0);
  check_vulkan_sparse_f32_output(dot1);
  check_vulkan_sparse_i32_vector("BiCGSTAB state", state, 24);
  const std::array<DeviceAllocation, 5> allocs{
      initial_residual_squared->get_device_allocation(),
      rhs_squared->get_device_allocation(), dot0->get_device_allocation(),
      dot1->get_device_allocation(), state->get_device_allocation()};
  for (std::size_t i = 0; i < allocs.size(); ++i) {
    for (std::size_t j = i + 1; j < allocs.size(); ++j) {
      TI_ERROR_IF(allocs[i] == allocs[j],
                  "Vulkan sparse BiCGSTAB scalar buffers must not alias.");
    }
  }
  const Ndarray *resources[] = {initial_residual_squared, rhs_squared, dot0,
                                dot1, state};
  retain_ndarrays_for_external_submission(resources, std::size(resources));
  Device *device = get_compute_device();
  TI_ERROR_IF(!device,
              "Vulkan sparse BiCGSTAB requires a compute device.");
  auto cache_lease = get_sparse_algebra_cache(this, device);
  auto &cache = *cache_lease;
  Pipeline *pipeline = cache.sparse_bicgstab_scalar_pipeline(device);
  ShaderResourceSet *bindings =
      cache.bind_sparse_bicgstab_scalar(this, allocs).bindings;
  const std::array<uint32_t, 4> param_words{
      vulkan_sparse_f32_word(absolute_tolerance),
      vulkan_sparse_f32_word(relative_tolerance), stage,
      limit_reached ? 1u : 0u};
  const uint32_t push_bytes =
      static_cast<uint32_t>(param_words.size() * sizeof(uint32_t));
  const bool profiler_scopes = profiler != nullptr;
  auto record = [allocs, pipeline, bindings, param_words, push_bytes,
                 profiler_scopes](Device *, CommandList *cmdlist) {
    dispatch_pipeline_with_push_constants(
        cmdlist, pipeline, bindings, param_words.data(), push_bytes, 1, 1, 1,
        profiler_scopes ? "vulkan_sparse_bicgstab_scalar_f32" : nullptr);
    cmdlist->buffer_barrier(allocs[4].get_ptr(0),
                            24 * sizeof(uint32_t));
  };
  VulkanCommandReplayKey key;
  key.push(153);
  for (std::size_t index = 0; index < allocs.size(); ++index) {
    push_vulkan_command_key_range(
        key, allocs[index], 0,
        index == 4 ? 24 * sizeof(uint32_t) : sizeof(float32));
  }
  for (uint32_t word : param_words) {
    key.push(word);
  }
  key.push_ptr(pipeline);
  key.push_ptr(bindings);
  if (!cache.sparse_bicgstab_scalar_command_replay.submit_or_record(
          this, device, key, profiler_scopes, record)) {
    enqueue_compute_op_lambda(record, {});
  }
  return cache.allocated_bytes();
}

std::size_t Program::vulkan_sparse_bicgstab_direction(
    Ndarray *residual,
    Ndarray *direction,
    Ndarray *operator_direction,
    Ndarray *state,
    std::size_t n) {
  auto submission_guard = acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(!vulkan_sparse_algebra_available(),
              "Vulkan sparse BiCGSTAB is only available on Vulkan.");
  TI_ERROR_IF(n == 0 || n > std::numeric_limits<uint32_t>::max(),
              "Vulkan sparse BiCGSTAB direction received invalid "
              "geometry.");
  check_vulkan_sparse_f32_vector("BiCGSTAB residual", residual, n);
  check_vulkan_sparse_f32_vector("BiCGSTAB direction", direction, n);
  check_vulkan_sparse_f32_vector(
      "BiCGSTAB operator direction", operator_direction, n);
  check_vulkan_sparse_i32_vector("BiCGSTAB state", state, 24);
  const std::array<DeviceAllocation, 4> allocs{
      residual->get_device_allocation(), direction->get_device_allocation(),
      operator_direction->get_device_allocation(),
      state->get_device_allocation()};
  for (std::size_t i = 0; i < allocs.size(); ++i) {
    for (std::size_t j = i + 1; j < allocs.size(); ++j) {
      TI_ERROR_IF(allocs[i] == allocs[j],
                  "Vulkan sparse BiCGSTAB direction buffers must not "
                  "alias.");
    }
  }
  const Ndarray *resources[] = {residual, direction, operator_direction,
                                state};
  retain_ndarrays_for_external_submission(resources, std::size(resources));
  const size_t vector_bytes = n * sizeof(float32);
  Device *device = get_compute_device();
  TI_ERROR_IF(!device,
              "Vulkan sparse BiCGSTAB requires a compute device.");
  auto cache_lease = get_sparse_algebra_cache(this, device);
  auto &cache = *cache_lease;
  Pipeline *pipeline = cache.sparse_bicgstab_direction_pipeline(device);
  ShaderResourceSet *bindings =
      cache.bind_sparse_bicgstab_direction(this, allocs, vector_bytes)
          .bindings;
  const std::array<uint32_t, 4> param_words{
      static_cast<uint32_t>(n), 0u, 0u, 0u};
  const uint32_t push_bytes =
      static_cast<uint32_t>(param_words.size() * sizeof(uint32_t));
  constexpr std::size_t kMaxDispatchGroups = 65535;
  const uint32_t groups = static_cast<uint32_t>(std::min(
      kMaxDispatchGroups, (n + kBlockSize - 1) / kBlockSize));
  const bool profiler_scopes = profiler != nullptr;
  auto record = [allocs, vector_bytes, pipeline, bindings, param_words,
                 push_bytes, groups,
                 profiler_scopes](Device *, CommandList *cmdlist) {
    dispatch_pipeline_with_push_constants(
        cmdlist, pipeline, bindings, param_words.data(), push_bytes, groups,
        1, 1,
        profiler_scopes ? "vulkan_sparse_bicgstab_direction_f32" : nullptr);
    cmdlist->buffer_barrier(allocs[1].get_ptr(0), vector_bytes);
  };
  VulkanCommandReplayKey key;
  key.push(154);
  for (std::size_t index = 0; index < allocs.size(); ++index) {
    push_vulkan_command_key_range(
        key, allocs[index], 0,
        index == 3 ? 24 * sizeof(uint32_t) : vector_bytes);
  }
  key.push(static_cast<uint32_t>(n));
  key.push(groups);
  key.push_ptr(pipeline);
  key.push_ptr(bindings);
  if (!cache.sparse_bicgstab_direction_command_replay.submit_or_record(
          this, device, key, profiler_scopes, record)) {
    enqueue_compute_op_lambda(record, {});
  }
  return cache.allocated_bytes();
}

std::size_t Program::vulkan_sparse_bicgstab_intermediate(
    Ndarray *residual,
    Ndarray *operator_direction,
    Ndarray *intermediate,
    Ndarray *state,
    std::size_t n) {
  auto submission_guard = acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(!vulkan_sparse_algebra_available(),
              "Vulkan sparse BiCGSTAB is only available on Vulkan.");
  TI_ERROR_IF(n == 0 || n > std::numeric_limits<uint32_t>::max(),
              "Vulkan sparse BiCGSTAB intermediate received invalid "
              "geometry.");
  check_vulkan_sparse_f32_vector("BiCGSTAB residual", residual, n);
  check_vulkan_sparse_f32_vector(
      "BiCGSTAB operator direction", operator_direction, n);
  check_vulkan_sparse_f32_vector(
      "BiCGSTAB intermediate residual", intermediate, n);
  check_vulkan_sparse_i32_vector("BiCGSTAB state", state, 24);
  const std::array<DeviceAllocation, 4> allocs{
      residual->get_device_allocation(),
      operator_direction->get_device_allocation(),
      intermediate->get_device_allocation(), state->get_device_allocation()};
  for (std::size_t i = 0; i < allocs.size(); ++i) {
    for (std::size_t j = i + 1; j < allocs.size(); ++j) {
      TI_ERROR_IF(allocs[i] == allocs[j],
                  "Vulkan sparse BiCGSTAB intermediate buffers must not "
                  "alias.");
    }
  }
  const Ndarray *resources[] = {residual, operator_direction, intermediate,
                                state};
  retain_ndarrays_for_external_submission(resources, std::size(resources));
  const size_t vector_bytes = n * sizeof(float32);
  Device *device = get_compute_device();
  TI_ERROR_IF(!device,
              "Vulkan sparse BiCGSTAB requires a compute device.");
  auto cache_lease = get_sparse_algebra_cache(this, device);
  auto &cache = *cache_lease;
  Pipeline *pipeline = cache.sparse_bicgstab_intermediate_pipeline(device);
  ShaderResourceSet *bindings =
      cache.bind_sparse_bicgstab_intermediate(this, allocs, vector_bytes)
          .bindings;
  const std::array<uint32_t, 4> param_words{
      static_cast<uint32_t>(n), 0u, 0u, 0u};
  const uint32_t push_bytes =
      static_cast<uint32_t>(param_words.size() * sizeof(uint32_t));
  constexpr std::size_t kMaxDispatchGroups = 65535;
  const uint32_t groups = static_cast<uint32_t>(std::min(
      kMaxDispatchGroups, (n + kBlockSize - 1) / kBlockSize));
  const bool profiler_scopes = profiler != nullptr;
  auto record = [allocs, vector_bytes, pipeline, bindings, param_words,
                 push_bytes, groups,
                 profiler_scopes](Device *, CommandList *cmdlist) {
    dispatch_pipeline_with_push_constants(
        cmdlist, pipeline, bindings, param_words.data(), push_bytes, groups,
        1, 1,
        profiler_scopes ? "vulkan_sparse_bicgstab_intermediate_f32"
                        : nullptr);
    cmdlist->buffer_barrier(allocs[2].get_ptr(0), vector_bytes);
  };
  VulkanCommandReplayKey key;
  key.push(155);
  for (std::size_t index = 0; index < allocs.size(); ++index) {
    push_vulkan_command_key_range(
        key, allocs[index], 0,
        index == 3 ? 24 * sizeof(uint32_t) : vector_bytes);
  }
  key.push(static_cast<uint32_t>(n));
  key.push(groups);
  key.push_ptr(pipeline);
  key.push_ptr(bindings);
  if (!cache.sparse_bicgstab_intermediate_command_replay.submit_or_record(
          this, device, key, profiler_scopes, record)) {
    enqueue_compute_op_lambda(record, {});
  }
  return cache.allocated_bytes();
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
  auto submission_guard = acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(!vulkan_sparse_algebra_available(),
              "Vulkan sparse BiCGSTAB is only available on Vulkan.");
  TI_ERROR_IF(n == 0 || n > std::numeric_limits<uint32_t>::max(),
              "Vulkan sparse BiCGSTAB commit received invalid geometry.");
  Ndarray *vectors[] = {solution_direction, solution_intermediate,
                        intermediate, operator_intermediate, solution,
                        residual};
  const char *roles[] = {"solution direction", "solution intermediate",
                         "intermediate residual", "operator intermediate",
                         "solution", "residual"};
  for (std::size_t i = 0; i < std::size(vectors); ++i) {
    check_vulkan_sparse_f32_vector(roles[i], vectors[i], n);
  }
  check_vulkan_sparse_i32_vector("BiCGSTAB state", state, 24);
  const std::array<DeviceAllocation, 7> allocs{
      solution_direction->get_device_allocation(),
      solution_intermediate->get_device_allocation(),
      intermediate->get_device_allocation(),
      operator_intermediate->get_device_allocation(),
      solution->get_device_allocation(), residual->get_device_allocation(),
      state->get_device_allocation()};
  TI_ERROR_IF(allocs[4] == allocs[5] || allocs[4] == allocs[6] ||
                  allocs[5] == allocs[6],
              "Vulkan sparse BiCGSTAB commit output/state buffers must not "
              "alias.");
  for (std::size_t index = 0; index < 4; ++index) {
    TI_ERROR_IF(allocs[index] == allocs[4] ||
                    allocs[index] == allocs[5] ||
                    allocs[index] == allocs[6],
                "Vulkan sparse BiCGSTAB commit inputs must not alias its "
                "output/state buffers.");
  }
  const Ndarray *resources[] = {
      solution_direction, solution_intermediate, intermediate,
      operator_intermediate, solution, residual, state};
  retain_ndarrays_for_external_submission(resources, std::size(resources));
  const size_t vector_bytes = n * sizeof(float32);
  Device *device = get_compute_device();
  TI_ERROR_IF(!device,
              "Vulkan sparse BiCGSTAB requires a compute device.");
  auto cache_lease = get_sparse_algebra_cache(this, device);
  auto &cache = *cache_lease;
  Pipeline *pipeline = cache.sparse_bicgstab_commit_pipeline(device);
  ShaderResourceSet *bindings =
      cache.bind_sparse_bicgstab_commit(this, allocs, vector_bytes).bindings;
  const std::array<uint32_t, 4> param_words{
      static_cast<uint32_t>(n), 0u, 0u, 0u};
  const uint32_t push_bytes =
      static_cast<uint32_t>(param_words.size() * sizeof(uint32_t));
  constexpr std::size_t kMaxDispatchGroups = 65535;
  const uint32_t groups = static_cast<uint32_t>(std::min(
      kMaxDispatchGroups, (n + kBlockSize - 1) / kBlockSize));
  const bool profiler_scopes = profiler != nullptr;
  auto record = [allocs, vector_bytes, pipeline, bindings, param_words,
                 push_bytes, groups,
                 profiler_scopes](Device *, CommandList *cmdlist) {
    dispatch_pipeline_with_push_constants(
        cmdlist, pipeline, bindings, param_words.data(), push_bytes, groups,
        1, 1,
        profiler_scopes ? "vulkan_sparse_bicgstab_commit_f32" : nullptr);
    cmdlist->buffer_barrier(allocs[4].get_ptr(0), vector_bytes);
    cmdlist->buffer_barrier(allocs[5].get_ptr(0), vector_bytes);
  };
  VulkanCommandReplayKey key;
  key.push(156);
  for (std::size_t index = 0; index < allocs.size(); ++index) {
    push_vulkan_command_key_range(
        key, allocs[index], 0,
        index == 6 ? 24 * sizeof(uint32_t) : vector_bytes);
  }
  key.push(static_cast<uint32_t>(n));
  key.push(groups);
  key.push_ptr(pipeline);
  key.push_ptr(bindings);
  if (!cache.sparse_bicgstab_commit_command_replay.submit_or_record(
          this, device, key, profiler_scopes, record)) {
    enqueue_compute_op_lambda(record, {});
  }
  return cache.allocated_bytes();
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
  auto submission_guard = acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(!vulkan_sparse_algebra_available(),
              "Vulkan sparse BiCGSTAB is only available on Vulkan.");
  TI_ERROR_IF(n == 0 || n > std::numeric_limits<uint32_t>::max(),
              "Vulkan sparse BiCGSTAB reconcile received invalid "
              "geometry.");
  Ndarray *vectors[] = {true_residual, residual, shadow_residual, direction,
                        operator_direction, solution};
  const char *roles[] = {"true residual", "residual", "shadow residual",
                         "direction", "operator direction", "solution"};
  for (std::size_t i = 0; i < std::size(vectors); ++i) {
    check_vulkan_sparse_f32_vector(roles[i], vectors[i], n);
  }
  check_vulkan_sparse_i32_vector("BiCGSTAB state", state, 24);
  const std::array<DeviceAllocation, 7> allocs{
      true_residual->get_device_allocation(),
      residual->get_device_allocation(),
      shadow_residual->get_device_allocation(),
      direction->get_device_allocation(),
      operator_direction->get_device_allocation(),
      solution->get_device_allocation(), state->get_device_allocation()};
  for (std::size_t i = 0; i < allocs.size(); ++i) {
    for (std::size_t j = i + 1; j < allocs.size(); ++j) {
      TI_ERROR_IF(allocs[i] == allocs[j],
                  "Vulkan sparse BiCGSTAB reconcile buffers must not "
                  "alias.");
    }
  }
  const Ndarray *resources[] = {true_residual, residual, shadow_residual,
                                direction, operator_direction, solution,
                                state};
  retain_ndarrays_for_external_submission(resources, std::size(resources));
  const size_t vector_bytes = n * sizeof(float32);
  Device *device = get_compute_device();
  TI_ERROR_IF(!device,
              "Vulkan sparse BiCGSTAB requires a compute device.");
  auto cache_lease = get_sparse_algebra_cache(this, device);
  auto &cache = *cache_lease;
  Pipeline *pipeline = cache.sparse_bicgstab_reconcile_pipeline(device);
  ShaderResourceSet *bindings =
      cache.bind_sparse_bicgstab_reconcile(this, allocs, vector_bytes)
          .bindings;
  const std::array<uint32_t, 4> param_words{
      static_cast<uint32_t>(n), 0u, 0u, 0u};
  const uint32_t push_bytes =
      static_cast<uint32_t>(param_words.size() * sizeof(uint32_t));
  constexpr std::size_t kMaxDispatchGroups = 65535;
  const uint32_t groups = static_cast<uint32_t>(std::min(
      kMaxDispatchGroups, (n + kBlockSize - 1) / kBlockSize));
  const bool profiler_scopes = profiler != nullptr;
  auto record = [allocs, vector_bytes, pipeline, bindings, param_words,
                 push_bytes, groups,
                 profiler_scopes](Device *, CommandList *cmdlist) {
    dispatch_pipeline_with_push_constants(
        cmdlist, pipeline, bindings, param_words.data(), push_bytes, groups,
        1, 1,
        profiler_scopes ? "vulkan_sparse_bicgstab_reconcile_f32"
                        : nullptr);
    for (std::size_t index = 1; index <= 5; ++index) {
      cmdlist->buffer_barrier(allocs[index].get_ptr(0), vector_bytes);
    }
  };
  VulkanCommandReplayKey key;
  key.push(157);
  for (std::size_t index = 0; index < allocs.size(); ++index) {
    push_vulkan_command_key_range(
        key, allocs[index], 0,
        index == 6 ? 24 * sizeof(uint32_t) : vector_bytes);
  }
  key.push(static_cast<uint32_t>(n));
  key.push(groups);
  key.push_ptr(pipeline);
  key.push_ptr(bindings);
  if (!cache.sparse_bicgstab_reconcile_command_replay.submit_or_record(
          this, device, key, profiler_scopes, record)) {
    enqueue_compute_op_lambda(record, {});
  }
  return cache.allocated_bytes();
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
  auto submission_guard = acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(!vulkan_sparse_algebra_available(),
              "Vulkan sparse GMRES is only available on Vulkan.");
  TI_ERROR_IF(n == 0 || n > std::numeric_limits<uint32_t>::max() ||
                  basis_stride < n ||
                  basis_stride > std::numeric_limits<uint32_t>::max() ||
                  basis_count == 0 || basis_count > 32 ||
                  group_count == 0 || group_count > 65535,
              "Vulkan sparse GMRES multi-dot received invalid geometry.");
  TI_ERROR_IF(!basis || basis->shape.size() != 1 ||
                  basis->get_element_data_type() != PrimitiveType::f32 ||
                  !basis->get_element_shape().empty() ||
                  basis->get_element_size() != sizeof(float32) ||
                  basis->get_nelement() < basis_count * basis_stride,
              "Vulkan sparse GMRES basis storage is too small.");
  check_vulkan_sparse_f32_vector("GMRES work", work, n);
  TI_ERROR_IF(!partials || partials->shape.size() != 1 ||
                  partials->get_element_data_type() != PrimitiveType::f32 ||
                  !partials->get_element_shape().empty() ||
                  partials->get_element_size() != sizeof(float32) ||
                  partials->get_nelement() <
                      basis_count * group_count,
              "Vulkan sparse GMRES multi-dot partial storage is too small.");
  TI_ERROR_IF(!projection || projection->shape.size() != 1 ||
                  projection->get_element_data_type() != PrimitiveType::f32 ||
                  !projection->get_element_shape().empty() ||
                  projection->get_element_size() != sizeof(float32) ||
                  projection->get_nelement() < basis_count,
              "Vulkan sparse GMRES projection storage is too small.");
  check_vulkan_sparse_i32_vector("GMRES state", state, 32);
  const std::array<DeviceAllocation, 5> all_allocs{
      basis->get_device_allocation(), work->get_device_allocation(),
      partials->get_device_allocation(), projection->get_device_allocation(),
      state->get_device_allocation()};
  for (std::size_t i = 0; i < all_allocs.size(); ++i) {
    for (std::size_t j = i + 1; j < all_allocs.size(); ++j) {
      TI_ERROR_IF(all_allocs[i] == all_allocs[j],
                  "Vulkan sparse GMRES multi-dot buffers must not alias.");
    }
  }
  const Ndarray *resources[] = {basis, work, partials, projection, state};
  retain_ndarrays_for_external_submission(resources, std::size(resources));
  const size_t basis_bytes =
      basis->get_nelement() * sizeof(float32);
  const size_t vector_bytes = n * sizeof(float32);
  const size_t partial_bytes =
      basis_count * group_count * sizeof(float32);
  const size_t projection_bytes = basis_count * sizeof(float32);
  Device *device = get_compute_device();
  TI_ERROR_IF(!device, "Vulkan sparse GMRES requires a compute device.");
  auto cache_lease = get_sparse_algebra_cache(this, device);
  auto &cache = *cache_lease;
  Pipeline *partial_pipeline =
      cache.sparse_gmres_multi_dot_partial_pipeline(device);
  const std::array<DeviceAllocation, 4> partial_allocs{
      all_allocs[0], all_allocs[1], all_allocs[2], all_allocs[4]};
  ShaderResourceSet *partial_bindings =
      cache
          .bind_sparse_gmres_multi_dot_partial(
              this, partial_allocs, basis_bytes, vector_bytes, partial_bytes)
          .bindings;
  const std::array<uint32_t, 4> partial_params{
      static_cast<uint32_t>(n), static_cast<uint32_t>(basis_stride),
      static_cast<uint32_t>(basis_count),
      static_cast<uint32_t>(group_count)};
  const bool profiler_scopes = profiler != nullptr;
  auto record_partial =
      [partial_allocs, partial_bytes, partial_pipeline, partial_bindings,
       partial_params,
       profiler_scopes](Device *, CommandList *cmdlist) {
        dispatch_pipeline_with_push_constants(
            cmdlist, partial_pipeline, partial_bindings,
            partial_params.data(), sizeof(partial_params),
            partial_params[3], 1, 1,
            profiler_scopes
                ? "vulkan_sparse_gmres_multi_dot_partial_f32"
                : nullptr);
        cmdlist->buffer_barrier(partial_allocs[2].get_ptr(0),
                                partial_bytes);
      };
  VulkanCommandReplayKey partial_key;
  partial_key.push(160);
  push_vulkan_command_key_range(partial_key, partial_allocs[0], 0,
                                basis_bytes);
  push_vulkan_command_key_range(partial_key, partial_allocs[1], 0,
                                vector_bytes);
  push_vulkan_command_key_range(partial_key, partial_allocs[2], 0,
                                partial_bytes);
  push_vulkan_command_key_range(partial_key, partial_allocs[3], 0,
                                32 * sizeof(uint32_t));
  for (uint32_t word : partial_params) {
    partial_key.push(word);
  }
  partial_key.push_ptr(partial_pipeline);
  partial_key.push_ptr(partial_bindings);
  if (!cache.sparse_gmres_multi_dot_partial_command_replay.submit_or_record(
          this, device, partial_key, profiler_scopes, record_partial)) {
    enqueue_compute_op_lambda(record_partial, {});
  }

  Pipeline *final_pipeline =
      cache.sparse_gmres_multi_dot_final_pipeline(device);
  const std::array<DeviceAllocation, 3> final_allocs{
      all_allocs[2], all_allocs[3], all_allocs[4]};
  ShaderResourceSet *final_bindings =
      cache
          .bind_sparse_gmres_multi_dot_final(
              this, final_allocs, partial_bytes, projection_bytes)
          .bindings;
  const std::array<uint32_t, 4> final_params{
      static_cast<uint32_t>(group_count),
      static_cast<uint32_t>(basis_count), 0u, 0u};
  auto record_final =
      [final_allocs, projection_bytes, final_pipeline, final_bindings,
       final_params,
       profiler_scopes](Device *, CommandList *cmdlist) {
        dispatch_pipeline_with_push_constants(
            cmdlist, final_pipeline, final_bindings, final_params.data(),
            sizeof(final_params), final_params[1], 1, 1,
            profiler_scopes
                ? "vulkan_sparse_gmres_multi_dot_final_f32"
                : nullptr);
        cmdlist->buffer_barrier(final_allocs[1].get_ptr(0),
                                projection_bytes);
      };
  VulkanCommandReplayKey final_key;
  final_key.push(161);
  push_vulkan_command_key_range(final_key, final_allocs[0], 0,
                                partial_bytes);
  push_vulkan_command_key_range(final_key, final_allocs[1], 0,
                                projection_bytes);
  push_vulkan_command_key_range(final_key, final_allocs[2], 0,
                                32 * sizeof(uint32_t));
  for (uint32_t word : final_params) {
    final_key.push(word);
  }
  final_key.push_ptr(final_pipeline);
  final_key.push_ptr(final_bindings);
  if (!cache.sparse_gmres_multi_dot_final_command_replay.submit_or_record(
          this, device, final_key, profiler_scopes, record_final)) {
    enqueue_compute_op_lambda(record_final, {});
  }
  return cache.allocated_bytes();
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
  auto submission_guard = acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(!vulkan_sparse_algebra_available(),
              "Vulkan sparse GMRES is only available on Vulkan.");
  TI_ERROR_IF(n == 0 || n > std::numeric_limits<uint32_t>::max() ||
                  basis_stride < n ||
                  basis_stride > std::numeric_limits<uint32_t>::max() ||
                  (restart != 8 && restart != 16 && restart != 32) ||
                  step >= restart || pass > 1,
              "Vulkan sparse GMRES projection received invalid controls.");
  check_vulkan_sparse_f32_vector(
      "GMRES basis", basis, (restart + 1) * basis_stride);
  check_vulkan_sparse_f32_vector("GMRES work", work, n);
  check_vulkan_sparse_f32_vector("GMRES projection", projection, restart);
  check_vulkan_sparse_f32_vector(
      "GMRES Hessenberg storage", hessenberg, restart * (restart + 1));
  check_vulkan_sparse_i32_vector("GMRES state", state, 32);
  const std::array<DeviceAllocation, 5> allocs{
      basis->get_device_allocation(), work->get_device_allocation(),
      projection->get_device_allocation(), hessenberg->get_device_allocation(),
      state->get_device_allocation()};
  for (std::size_t i = 0; i < allocs.size(); ++i) {
    for (std::size_t j = i + 1; j < allocs.size(); ++j) {
      TI_ERROR_IF(allocs[i] == allocs[j],
                  "Vulkan sparse GMRES projection buffers must not alias.");
    }
  }
  const Ndarray *resources[] = {basis, work, projection, hessenberg, state};
  retain_ndarrays_for_external_submission(resources, std::size(resources));
  const size_t basis_bytes =
      (restart + 1) * basis_stride * sizeof(float32);
  const size_t vector_bytes = n * sizeof(float32);
  const size_t projection_bytes = restart * sizeof(float32);
  const size_t hessenberg_bytes =
      restart * (restart + 1) * sizeof(float32);
  Device *device = get_compute_device();
  TI_ERROR_IF(!device, "Vulkan sparse GMRES requires a compute device.");
  auto cache_lease = get_sparse_algebra_cache(this, device);
  auto &cache = *cache_lease;
  Pipeline *pipeline = cache.sparse_gmres_projection_pipeline(device);
  ShaderResourceSet *bindings =
      cache
          .bind_sparse_gmres_projection(
              this, allocs, basis_bytes, vector_bytes, projection_bytes,
              hessenberg_bytes)
          .bindings;
  const std::array<uint32_t, 5> params{
      static_cast<uint32_t>(n), static_cast<uint32_t>(basis_stride),
      static_cast<uint32_t>(restart), static_cast<uint32_t>(step),
      static_cast<uint32_t>(pass)};
  constexpr std::size_t kMaxDispatchGroups = 65535;
  const uint32_t groups = static_cast<uint32_t>(std::min(
      kMaxDispatchGroups, (n + kBlockSize - 1) / kBlockSize));
  const bool profiler_scopes = profiler != nullptr;
  auto record =
      [allocs, vector_bytes, hessenberg_bytes, pipeline, bindings, params,
       groups, profiler_scopes](Device *, CommandList *cmdlist) {
        dispatch_pipeline_with_push_constants(
            cmdlist, pipeline, bindings, params.data(), sizeof(params),
            groups, 1, 1,
            profiler_scopes ? "vulkan_sparse_gmres_projection_f32"
                            : nullptr);
        cmdlist->buffer_barrier(allocs[1].get_ptr(0), vector_bytes);
        cmdlist->buffer_barrier(allocs[3].get_ptr(0), hessenberg_bytes);
      };
  VulkanCommandReplayKey key;
  key.push(162);
  push_vulkan_command_key_range(key, allocs[0], 0, basis_bytes);
  push_vulkan_command_key_range(key, allocs[1], 0, vector_bytes);
  push_vulkan_command_key_range(key, allocs[2], 0, projection_bytes);
  push_vulkan_command_key_range(key, allocs[3], 0, hessenberg_bytes);
  push_vulkan_command_key_range(key, allocs[4], 0,
                                32 * sizeof(uint32_t));
  for (uint32_t word : params) {
    key.push(word);
  }
  key.push(groups);
  key.push_ptr(pipeline);
  key.push_ptr(bindings);
  if (!cache.sparse_gmres_projection_command_replay.submit_or_record(
          this, device, key, profiler_scopes, record)) {
    enqueue_compute_op_lambda(record, {});
  }
  return cache.allocated_bytes();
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
  auto submission_guard = acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(!vulkan_sparse_algebra_available(),
              "Vulkan sparse GMRES is only available on Vulkan.");
  TI_ERROR_IF(n == 0 || n > std::numeric_limits<uint32_t>::max() ||
                  basis_stride < n ||
                  basis_stride > std::numeric_limits<uint32_t>::max() ||
                  row > 32 || mode > 2,
              "Vulkan sparse GMRES basis update received invalid controls.");
  check_vulkan_sparse_f32_vector("GMRES basis source", source, n);
  check_vulkan_sparse_f32_vector("GMRES current basis vector", current, n);
  TI_ERROR_IF(!basis || basis->shape.size() != 1 ||
                  basis->get_element_data_type() != PrimitiveType::f32 ||
                  !basis->get_element_shape().empty() ||
                  basis->get_element_size() != sizeof(float32) ||
                  basis->get_nelement() < (row + 1) * basis_stride,
              "Vulkan sparse GMRES basis storage is too small.");
  check_vulkan_sparse_i32_vector("GMRES state", state, 32);
  const std::array<DeviceAllocation, 4> allocs{
      source->get_device_allocation(), basis->get_device_allocation(),
      current->get_device_allocation(), state->get_device_allocation()};
  for (std::size_t i = 0; i < allocs.size(); ++i) {
    for (std::size_t j = i + 1; j < allocs.size(); ++j) {
      TI_ERROR_IF(allocs[i] == allocs[j],
                  "Vulkan sparse GMRES basis buffers must not alias.");
    }
  }
  const Ndarray *resources[] = {source, basis, current, state};
  retain_ndarrays_for_external_submission(resources, std::size(resources));
  const size_t vector_bytes = n * sizeof(float32);
  const size_t basis_bytes = basis->get_nelement() * sizeof(float32);
  Device *device = get_compute_device();
  TI_ERROR_IF(!device, "Vulkan sparse GMRES requires a compute device.");
  auto cache_lease = get_sparse_algebra_cache(this, device);
  auto &cache = *cache_lease;
  Pipeline *pipeline = cache.sparse_gmres_basis_pipeline(device);
  ShaderResourceSet *bindings =
      cache.bind_sparse_gmres_basis(
               this, allocs, vector_bytes, basis_bytes)
          .bindings;
  const std::array<uint32_t, 4> params{
      static_cast<uint32_t>(n), static_cast<uint32_t>(basis_stride),
      static_cast<uint32_t>(row), static_cast<uint32_t>(mode)};
  constexpr std::size_t kMaxDispatchGroups = 65535;
  const uint32_t groups = static_cast<uint32_t>(std::min(
      kMaxDispatchGroups, (n + kBlockSize - 1) / kBlockSize));
  const bool profiler_scopes = profiler != nullptr;
  auto record = [allocs, basis_bytes, vector_bytes, pipeline, bindings,
                 params, groups,
                 profiler_scopes](Device *, CommandList *cmdlist) {
    dispatch_pipeline_with_push_constants(
        cmdlist, pipeline, bindings, params.data(), sizeof(params), groups,
        1, 1, profiler_scopes ? "vulkan_sparse_gmres_basis_f32" : nullptr);
    cmdlist->buffer_barrier(allocs[1].get_ptr(0), basis_bytes);
    cmdlist->buffer_barrier(allocs[2].get_ptr(0), vector_bytes);
  };
  VulkanCommandReplayKey key;
  key.push(163);
  push_vulkan_command_key_range(key, allocs[0], 0, vector_bytes);
  push_vulkan_command_key_range(key, allocs[1], 0, basis_bytes);
  push_vulkan_command_key_range(key, allocs[2], 0,
                                vector_bytes);
  push_vulkan_command_key_range(key, allocs[3], 0,
                                32 * sizeof(uint32_t));
  for (uint32_t word : params) {
    key.push(word);
  }
  key.push(groups);
  key.push_ptr(pipeline);
  key.push_ptr(bindings);
  if (!cache.sparse_gmres_basis_command_replay.submit_or_record(
          this, device, key, profiler_scopes, record)) {
    enqueue_compute_op_lambda(record, {});
  }
  return cache.allocated_bytes();
}

std::size_t Program::vulkan_sparse_gmres_combine(
    Ndarray *basis,
    Ndarray *coefficients,
    Ndarray *update,
    Ndarray *state,
    std::size_t n,
    std::size_t basis_stride) {
  auto submission_guard = acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(!vulkan_sparse_algebra_available(),
              "Vulkan sparse GMRES is only available on Vulkan.");
  TI_ERROR_IF(n == 0 || n > std::numeric_limits<uint32_t>::max() ||
                  basis_stride < n ||
                  basis_stride > std::numeric_limits<uint32_t>::max(),
              "Vulkan sparse GMRES basis combination received invalid "
              "geometry.");
  const std::size_t restart = coefficients->get_nelement();
  TI_ERROR_IF(restart != 8 && restart != 16 && restart != 32,
              "Vulkan sparse GMRES coefficients require restart 8, 16, or "
              "32.");
  TI_ERROR_IF(!basis || basis->shape.size() != 1 ||
                  basis->get_element_data_type() != PrimitiveType::f32 ||
                  !basis->get_element_shape().empty() ||
                  basis->get_element_size() != sizeof(float32) ||
                  basis->get_nelement() < restart * basis_stride,
              "Vulkan GMRES/FGMRES basis storage is too small.");
  check_vulkan_sparse_f32_vector(
      "GMRES coefficients", coefficients, restart);
  check_vulkan_sparse_f32_vector("GMRES update", update, n);
  check_vulkan_sparse_i32_vector("GMRES state", state, 32);
  const std::array<DeviceAllocation, 4> allocs{
      basis->get_device_allocation(), coefficients->get_device_allocation(),
      update->get_device_allocation(), state->get_device_allocation()};
  for (std::size_t i = 0; i < allocs.size(); ++i) {
    for (std::size_t j = i + 1; j < allocs.size(); ++j) {
      TI_ERROR_IF(allocs[i] == allocs[j],
                  "Vulkan sparse GMRES combination buffers must not alias.");
    }
  }
  const Ndarray *resources[] = {basis, coefficients, update, state};
  retain_ndarrays_for_external_submission(resources, std::size(resources));
  const size_t basis_bytes =
      basis->get_nelement() * sizeof(float32);
  const size_t coefficient_bytes = restart * sizeof(float32);
  const size_t vector_bytes = n * sizeof(float32);
  Device *device = get_compute_device();
  TI_ERROR_IF(!device, "Vulkan sparse GMRES requires a compute device.");
  auto cache_lease = get_sparse_algebra_cache(this, device);
  auto &cache = *cache_lease;
  Pipeline *pipeline = cache.sparse_gmres_combine_pipeline(device);
  ShaderResourceSet *bindings =
      cache
          .bind_sparse_gmres_combine(
              this, allocs, basis_bytes, coefficient_bytes, vector_bytes)
          .bindings;
  const std::array<uint32_t, 4> params{
      static_cast<uint32_t>(n), static_cast<uint32_t>(basis_stride), 0u, 0u};
  constexpr std::size_t kMaxDispatchGroups = 65535;
  const uint32_t groups = static_cast<uint32_t>(std::min(
      kMaxDispatchGroups, (n + kBlockSize - 1) / kBlockSize));
  const bool profiler_scopes = profiler != nullptr;
  auto record = [allocs, vector_bytes, pipeline, bindings, params, groups,
                 profiler_scopes](Device *, CommandList *cmdlist) {
    dispatch_pipeline_with_push_constants(
        cmdlist, pipeline, bindings, params.data(), sizeof(params), groups,
        1, 1,
        profiler_scopes ? "vulkan_sparse_gmres_combine_f32" : nullptr);
    cmdlist->buffer_barrier(allocs[2].get_ptr(0), vector_bytes);
  };
  VulkanCommandReplayKey key;
  key.push(164);
  push_vulkan_command_key_range(key, allocs[0], 0, basis_bytes);
  push_vulkan_command_key_range(key, allocs[1], 0, coefficient_bytes);
  push_vulkan_command_key_range(key, allocs[2], 0, vector_bytes);
  push_vulkan_command_key_range(key, allocs[3], 0,
                                32 * sizeof(uint32_t));
  for (uint32_t word : params) {
    key.push(word);
  }
  key.push(groups);
  key.push_ptr(pipeline);
  key.push_ptr(bindings);
  if (!cache.sparse_gmres_combine_command_replay.submit_or_record(
          this, device, key, profiler_scopes, record)) {
    enqueue_compute_op_lambda(record, {});
  }
  return cache.allocated_bytes();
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
  auto submission_guard = acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(!vulkan_sparse_algebra_available(),
              "Vulkan sparse GMRES is only available on Vulkan.");
  TI_ERROR_IF((restart != 8 && restart != 16 && restart != 32) ||
                  max_iterations > std::numeric_limits<uint32_t>::max() ||
                  stage > 4 || step >= restart ||
                  !std::isfinite(absolute_tolerance) ||
                  !std::isfinite(relative_tolerance) ||
                  absolute_tolerance < 0.0f || relative_tolerance < 0.0f ||
                  (absolute_tolerance == 0.0f &&
                   relative_tolerance == 0.0f),
              "Vulkan sparse GMRES scalar stage received invalid "
              "controls.");
  check_vulkan_sparse_f32_output(initial_residual_squared);
  check_vulkan_sparse_f32_output(rhs_squared);
  check_vulkan_sparse_f32_output(dot0);
  check_vulkan_sparse_f32_output(dot1);
  check_vulkan_sparse_f32_vector(
      "GMRES Hessenberg storage", hessenberg, restart * (restart + 1));
  check_vulkan_sparse_f32_vector("GMRES cosines", cosines, restart);
  check_vulkan_sparse_f32_vector("GMRES sines", sines, restart);
  check_vulkan_sparse_f32_vector("GMRES least-squares rhs", g, restart + 1);
  check_vulkan_sparse_f32_vector(
      "GMRES coefficients", coefficients, restart);
  check_vulkan_sparse_i32_vector("GMRES state", state, 32);
  const std::array<DeviceAllocation, 10> allocs{
      initial_residual_squared->get_device_allocation(),
      rhs_squared->get_device_allocation(), dot0->get_device_allocation(),
      dot1->get_device_allocation(), hessenberg->get_device_allocation(),
      cosines->get_device_allocation(), sines->get_device_allocation(),
      g->get_device_allocation(), coefficients->get_device_allocation(),
      state->get_device_allocation()};
  for (std::size_t i = 0; i < allocs.size(); ++i) {
    for (std::size_t j = i + 1; j < allocs.size(); ++j) {
      TI_ERROR_IF(allocs[i] == allocs[j],
                  "Vulkan sparse GMRES scalar buffers must not alias.");
    }
  }
  const Ndarray *resources[] = {initial_residual_squared, rhs_squared, dot0,
                                dot1, hessenberg, cosines, sines, g,
                                coefficients, state};
  retain_ndarrays_for_external_submission(resources, std::size(resources));
  const size_t hessenberg_bytes =
      restart * (restart + 1) * sizeof(float32);
  const size_t restart_bytes = restart * sizeof(float32);
  const size_t g_bytes = (restart + 1) * sizeof(float32);
  Device *device = get_compute_device();
  TI_ERROR_IF(!device, "Vulkan sparse GMRES requires a compute device.");
  auto cache_lease = get_sparse_algebra_cache(this, device);
  auto &cache = *cache_lease;
  Pipeline *pipeline = cache.sparse_gmres_scalar_pipeline(device);
  ShaderResourceSet *bindings =
      cache
          .bind_sparse_gmres_scalar(
              this, allocs, hessenberg_bytes, restart_bytes, g_bytes)
          .bindings;
  const std::array<uint32_t, 7> params{
      vulkan_sparse_f32_word(absolute_tolerance),
      vulkan_sparse_f32_word(relative_tolerance),
      static_cast<uint32_t>(restart),
      static_cast<uint32_t>(max_iterations),
      static_cast<uint32_t>(stage), static_cast<uint32_t>(step),
      limit_reached ? 1u : 0u};
  const bool profiler_scopes = profiler != nullptr;
  auto record =
      [allocs, hessenberg_bytes, restart_bytes, g_bytes, pipeline, bindings,
       params, profiler_scopes](Device *, CommandList *cmdlist) {
        dispatch_pipeline_with_push_constants(
            cmdlist, pipeline, bindings, params.data(), sizeof(params), 1, 1,
            1, profiler_scopes ? "vulkan_sparse_gmres_scalar_f32"
                               : nullptr);
        cmdlist->buffer_barrier(allocs[4].get_ptr(0), hessenberg_bytes);
        cmdlist->buffer_barrier(allocs[5].get_ptr(0), restart_bytes);
        cmdlist->buffer_barrier(allocs[6].get_ptr(0), restart_bytes);
        cmdlist->buffer_barrier(allocs[7].get_ptr(0), g_bytes);
        cmdlist->buffer_barrier(allocs[8].get_ptr(0), restart_bytes);
        cmdlist->buffer_barrier(allocs[9].get_ptr(0),
                                32 * sizeof(uint32_t));
      };
  VulkanCommandReplayKey key;
  key.push(165);
  const std::array<size_t, 10> bytes{
      sizeof(float32), sizeof(float32), sizeof(float32), sizeof(float32),
      hessenberg_bytes, restart_bytes, restart_bytes, g_bytes,
      restart_bytes, 32 * sizeof(uint32_t)};
  for (std::size_t index = 0; index < allocs.size(); ++index) {
    push_vulkan_command_key_range(key, allocs[index], 0, bytes[index]);
  }
  for (uint32_t word : params) {
    key.push(word);
  }
  key.push_ptr(pipeline);
  key.push_ptr(bindings);
  if (!cache.sparse_gmres_scalar_command_replay.submit_or_record(
          this, device, key, profiler_scopes, record)) {
    enqueue_compute_op_lambda(record, {});
  }
  return cache.allocated_bytes();
}

std::size_t Program::vulkan_sparse_convergence(
    Ndarray *residual_squared,
    Ndarray *status,
    Ndarray *completed_iterations,
    Ndarray *rhs_squared,
    float absolute_tolerance,
    float relative_tolerance,
    std::uint32_t iteration) {
  auto submission_guard = acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(!vulkan_sparse_algebra_available(),
              "Vulkan sparse convergence is only available on Vulkan.");
  TI_ERROR_IF(!std::isfinite(absolute_tolerance) ||
                  !std::isfinite(relative_tolerance) ||
                  absolute_tolerance < 0.0f || relative_tolerance < 0.0f ||
                  (absolute_tolerance == 0.0f &&
                   relative_tolerance == 0.0f),
              "Vulkan sparse convergence requires finite non-negative atol "
              "and rtol with at least one positive tolerance.");
  check_vulkan_sparse_f32_output(residual_squared);
  check_vulkan_sparse_f32_output(rhs_squared);
  check_vulkan_sparse_i32_status(status);
  check_vulkan_sparse_i32_status(completed_iterations);
  const std::array<DeviceAllocation, 4> allocs{
      residual_squared->get_device_allocation(),
      status->get_device_allocation(),
      completed_iterations->get_device_allocation(),
      rhs_squared->get_device_allocation()};
  TI_ERROR_IF(allocs[0] == allocs[1] || allocs[0] == allocs[2] ||
                  allocs[0] == allocs[3] || allocs[1] == allocs[2] ||
                  allocs[1] == allocs[3] || allocs[2] == allocs[3],
              "Vulkan sparse convergence buffers must not alias.");
  const Ndarray *resources[] = {residual_squared, status,
                                completed_iterations, rhs_squared};
  retain_ndarrays_for_external_submission(resources, std::size(resources));
  Device *device = get_compute_device();
  TI_ERROR_IF(!device,
              "Vulkan sparse convergence requires a compute device.");
  auto cache_lease = get_sparse_algebra_cache(this, device);
  auto &cache = *cache_lease;
  Pipeline *pipeline = cache.sparse_convergence_pipeline(device);
  ShaderResourceSet *bindings =
      cache.bind_sparse_convergence(this, allocs[0], allocs[1], allocs[2],
                                    allocs[3])
          .bindings;
  const std::array<uint32_t, 4> param_words{
      vulkan_sparse_f32_word(absolute_tolerance),
      vulkan_sparse_f32_word(relative_tolerance), iteration, 0u};
  const uint32_t push_bytes =
      static_cast<uint32_t>(param_words.size() * sizeof(uint32_t));
  const bool profiler_scopes = profiler != nullptr;
  auto record_convergence =
      [allocs, pipeline, bindings, param_words, push_bytes,
       profiler_scopes](Device * /*op_device*/, CommandList *cmdlist) {
        dispatch_pipeline_with_push_constants(
            cmdlist, pipeline, bindings, param_words.data(), push_bytes, 1, 1,
            1, profiler_scopes ? "vulkan_sparse_convergence_f32" : nullptr);
        cmdlist->buffer_barrier(allocs[1].get_ptr(0), sizeof(int32_t));
        cmdlist->buffer_barrier(allocs[2].get_ptr(0), sizeof(int32_t));
      };
  VulkanCommandReplayKey command_key;
  command_key.push(147);
  push_vulkan_command_key_range(command_key, allocs[0], 0, sizeof(float32));
  push_vulkan_command_key_range(command_key, allocs[1], 0, sizeof(int32_t));
  push_vulkan_command_key_range(command_key, allocs[2], 0, sizeof(int32_t));
  push_vulkan_command_key_range(command_key, allocs[3], 0, sizeof(float32));
  for (uint32_t word : param_words) {
    command_key.push(word);
  }
  command_key.push_ptr(pipeline);
  command_key.push_ptr(bindings);
  if (!cache.sparse_convergence_command_replay.submit_or_record(
          this, device, command_key, profiler_scopes, record_convergence)) {
    enqueue_compute_op_lambda(record_convergence, {});
  }
  return cache.allocated_bytes();
}

std::uint64_t Program::vulkan_sparse_algebra_replay_generation() {
  TI_ERROR_IF(!vulkan_sparse_algebra_available(),
              "Vulkan sparse replay generation is only available on Vulkan.");
  Device *device = get_compute_device();
  TI_ERROR_IF(!device,
              "Vulkan sparse replay generation requires a compute device.");
  auto cache_lease = get_sparse_algebra_cache(this, device);
  return cache_lease->replay_generation;
}

}  // namespace taichi::lang

#endif  // TI_WITH_VULKAN
