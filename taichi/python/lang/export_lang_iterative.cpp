#include <cstddef>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include "taichi/ir/snode.h"
#include "taichi/struct/dense_snode_schema.h"
#include "taichi/common/commit_hash.h"
#include "taichi/common/runtime_contract.h"
#include "taichi/aot/argpack_layout.h"
#include "taichi/rhi/cuda/cuda_capability.h"
#include "pybind11/functional.h"
#include "pybind11/pybind11.h"
#include "pybind11/eigen.h"
#include "pybind11/numpy.h"
#include "fp16.h"

#include "taichi/ir/expression_ops.h"
#include "taichi/ir/frontend_ir.h"
#include "taichi/ir/statements.h"
#include "taichi/analysis/offline_cache_util.h"
#include "taichi/program/graph_builder.h"
#include "taichi/program/graph_kernel_composer.h"
#include "taichi/program/graph_value_program.h"
#include "taichi/program/graph_value_fusion.h"
#include "taichi/program/cuda_scan_capture.h"
#include "taichi/program/cuda_cublaslt_capture.h"
#include "taichi/program/cuda_cutensor_capture.h"
#include "taichi/program/cuda_cusparselt_capture.h"
#include "taichi/program/cuda_cudss_capture.h"
#include "taichi/runtime/cuda/cudss_plan.h"
#include "taichi/program/extension.h"
#include "taichi/program/kernel_compile_request.h"
#include "taichi/program/ndarray.h"
#include "taichi/program/prepared_primitive.h"
#include "taichi/runtime/native_operation_registry.h"
#include "taichi/program/matrix.h"
#include "taichi/program/runtime_statistics.h"
#include "taichi/program/storage_view.h"
#include "taichi/python/export_storage_view.h"
#include "taichi/python/export_vulkan_ray_program.h"
#include "taichi/python/export_torch_cuda.h"
#include "taichi/python/export_torch_vulkan.h"
#include "taichi/python/export_external_cuda_call.h"
#include "taichi/program/vulkan_ray_program.h"
#include "taichi/python/export.h"
#include "taichi/math/svd.h"
#include "taichi/system/timeline.h"
#include "taichi/system/profiler_annotation.h"
#include "taichi/util/environ_config.h"
#include "taichi/codegen/spirv/spv_stats.h"
#include "taichi/python/snode_registry.h"
#include "taichi/program/sparse_matrix.h"
#include "taichi/program/sparse_matrix_export.h"
#include "taichi/program/sparse_preconditioner.h"
#include "taichi/program/sparse_solver.h"
#include "taichi/program/conjugate_gradient.h"
#include "taichi/program/sparse_bicgstab.h"
#include "taichi/program/sparse_fixed_bicgstab.h"
#include "taichi/program/sparse_fixed_gmres.h"
#include "taichi/program/sparse_minres.h"
#include "taichi/program/sparse_operator_minres.h"
#include "taichi/program/sparse_device_bicgstab.h"
#include "taichi/program/sparse_device_gmres.h"
#include "taichi/program/sparse_device_minres.h"
#include "taichi/aot/graph_data.h"
#include "taichi/runtime/gfx/runtime.h"
#include "taichi/runtime/gfx/graph_recording.h"
#include "taichi/ir/mesh.h"

#include "taichi/program/kernel_profiler.h"
#include "taichi/python/lang/export_lang_bindings.h"

namespace taichi::lang_bindings {
using namespace taichi::lang;

void bind_iterative_solvers(py::module &m) {
  // Conjugate Gradient solver
  auto sparse_solve_result_to_dict = [](const SparseSolveResult &result) {
    const char *termination_reason = "not_run";
    switch (result.status) {
      case SparseSolveStatus::kMaxIterations:
        termination_reason = "max_iterations";
        break;
      case SparseSolveStatus::kBreakdown:
        termination_reason = "breakdown";
        break;
      case SparseSolveStatus::kConverged:
        termination_reason = "converged";
        break;
      case SparseSolveStatus::kNotRun:
        break;
    }
    py::dict snapshot;
    snapshot["status_code"] = static_cast<int>(result.status);
    snapshot["termination_reason"] = termination_reason;
    snapshot["converged"] = result.converged();
    snapshot["breakdown"] = result.breakdown();
    snapshot["reached_max_iterations"] =
        result.reached_max_iterations();
    snapshot["iterations"] = result.iterations;
    snapshot["initial_residual_norm"] = result.initial_residual_norm;
    snapshot["residual_norm"] = result.residual_norm;
    snapshot["absolute_tolerance"] = result.absolute_tolerance;
    snapshot["relative_tolerance"] = result.relative_tolerance;
    snapshot["relative_reference_norm"] =
        result.relative_reference_norm;
    snapshot["effective_tolerance"] = result.effective_tolerance;
    snapshot["breakdown_reason"] =
        result.breakdown()
            ? (result.breakdown_reason == SparseSolveBreakdownReason::none
                   ? "unspecified"
                   : sparse_solve_breakdown_reason_name(
                         result.breakdown_reason))
            : "none";
    return snapshot;
  };
  auto sparse_solve_plan_stats_to_dict =
      [](const SparseSolvePlanRuntimeStatistics &stats) {
        py::dict identity;
        identity["backend_family"] = stats.backend_family;
        identity["method"] = stats.method;
        identity["dtype"] = stats.dtype;
        identity["rows"] = stats.rows;
        identity["cols"] = stats.cols;
        identity["max_iterations"] = stats.max_iterations;
        identity["absolute_tolerance"] = stats.absolute_tolerance;
        identity["relative_tolerance"] = stats.relative_tolerance;
        identity["last_relative_reference_norm"] =
            stats.last_relative_reference_norm;
        identity["last_effective_tolerance"] =
            stats.last_effective_tolerance;
        identity["last_breakdown_reason"] = stats.last_breakdown_reason;
        identity["preconditioner_method"] =
            stats.preconditioner_method;
        identity["operator_action_provider"] =
            stats.operator_action_provider;
        identity["operator_asynchronous_submit"] =
            stats.operator_asynchronous_submit;
        identity["operator_execution_kind"] =
            stats.operator_execution_kind;
        identity["operator_backend_execution_path"] =
            stats.operator_backend_execution_path;
        identity["solver_execution_policy"] =
            stats.solver_execution_policy;
        identity["requested_solver_execution_policy"] =
            stats.requested_solver_execution_policy;
        identity["host_check_interval"] = stats.host_check_interval;
        identity["bounded_chunk_limit"] = stats.bounded_chunk_limit;
        identity["bounded_preferred_chunk_size"] =
            stats.bounded_preferred_chunk_size;
        identity["bounded_control_path"] = stats.bounded_control_path;
        identity["bounded_chunk_schedule"] = stats.bounded_chunk_schedule;
        identity["solver_graph_enabled"] =
            stats.solver_graph_enabled;
        identity["solver_replay_unavailable_reason"] =
            stats.solver_replay_unavailable_reason;
        identity["solver_scalar_location"] =
            stats.solver_scalar_location;
        identity["solver_stream_policy"] =
            stats.solver_stream_policy;
        identity["control_readback_strategy"] =
            stats.control_readback_strategy;
        identity["preconditioning_side"] = stats.preconditioning_side;
        identity["preconditioner_action_provider"] =
            stats.preconditioner_action_provider;
        identity["preconditioner_behavior"] =
            stats.preconditioner_behavior;
        identity["preconditioner_asynchronous_submit"] =
            stats.preconditioner_asynchronous_submit;
        identity["preconditioner_action_count"] =
            stats.preconditioner_action_count;
        identity["preconditioner_action_selection"] =
            stats.preconditioner_action_selection;
        identity["operator_pattern_version"] =
            stats.operator_pattern_version;
        identity["operator_numeric_version"] =
            stats.operator_numeric_version;
        identity["last_solve_pattern_version"] =
            stats.last_solve_pattern_version;
        identity["last_solve_numeric_version"] =
            stats.last_solve_numeric_version;
        identity["operator_pattern_changed_since_last_solve"] =
            stats.operator_pattern_changed_since_last_solve;
        identity["operator_numeric_changed_since_last_solve"] =
            stats.operator_numeric_changed_since_last_solve;

        py::dict operations;
        operations["solve_calls"] = stats.solve_calls;
        operations["total_iterations"] = stats.total_iterations;
        operations["workspace_builds"] = stats.workspace_builds;
        operations["workspace_reuses"] = stats.workspace_reuses;
        operations["operator_apply_calls"] =
            stats.operator_apply_calls_available
                ? py::cast(stats.operator_apply_calls)
                : py::none();
        operations["dot_product_calls"] =
            stats.dot_product_calls_available
                ? py::cast(stats.dot_product_calls)
                : py::none();
        operations["multi_dot_calls"] =
            stats.multi_dot_calls_available
                ? py::cast(stats.multi_dot_calls)
                : py::none();
        operations["vector_update_calls"] =
            stats.vector_update_calls_available
                ? py::cast(stats.vector_update_calls)
                : py::none();
        operations["host_scalar_reductions"] =
            stats.host_scalar_reductions;
        operations["device_scalar_operations"] =
            stats.device_scalar_operations;
        operations["host_scalar_readbacks"] =
            stats.host_scalar_readbacks;
        operations["host_readback_batches"] =
            stats.host_readback_batches;
        operations["host_synchronizations"] =
            stats.host_synchronizations;
        operations["logical_iterations"] =
            stats.logical_iterations;
        operations["executed_iterations"] =
            stats.executed_iterations;
        operations["wasted_iterations"] =
            stats.wasted_iterations;
        operations["solver_chunk_builds"] =
            stats.solver_chunk_builds;
        operations["solver_chunk_reuses"] =
            stats.solver_chunk_reuses;
        operations["solver_chunk_direct_submissions"] =
            stats.solver_chunk_direct_submissions;
        operations["solver_chunk_replays"] =
            stats.solver_chunk_replays;
        operations["solver_chunk_rebinds"] =
            stats.solver_chunk_rebinds;
        operations["solver_chunk_invalidations"] =
            stats.solver_chunk_invalidations;
        operations["solver_chunk_submissions"] = stats.solver_chunk_submissions;
        operations["convergence_observations"] = stats.convergence_observations;
        operations["last_logical_iterations"] = stats.last_logical_iterations;
        operations["last_executed_iterations"] = stats.last_executed_iterations;
        operations["last_convergence_observation_boundaries"] =
            stats.last_convergence_observation_boundaries;
        operations["restart_cycles"] = stats.restart_cycles;
        operations["happy_breakdowns"] = stats.happy_breakdowns;
        operations["restart"] = stats.restart;
        operations["orthogonalization_strategy"] =
            stats.orthogonalization_strategy;
        operations["orthogonalization_passes"] =
            stats.orthogonalization_passes;
        operations["fixed_iteration_only"] =
            stats.fixed_iteration_only;
        operations["bounded_masked_execution"] =
            stats.bounded_masked_execution;
        operations["preconditioner_apply_calls"] =
            stats.preconditioner_apply_calls_available
                ? py::cast(stats.preconditioner_apply_calls)
                : py::none();
        operations["preconditioner_action_selections"] =
            stats.preconditioner_action_selections;
        operations["preconditioner_schedule_wraps"] =
            stats.preconditioner_schedule_wraps;
        operations["operator_generation_pins"] =
            stats.operator_generation_pins;
        operations["operator_generation_changes"] =
            stats.operator_generation_changes;
        operations["operator_numeric_generation_changes"] =
            stats.operator_numeric_generation_changes;
        operations["operator_binding_generation_changes"] =
            stats.operator_binding_generation_changes;
        operations["operator_plan_invalidations"] =
            stats.operator_plan_invalidations;
        operations["operator_execution_plan_builds"] =
            stats.operator_execution_plan_builds;
        operations["operator_execution_plan_reuses"] =
            stats.operator_execution_plan_reuses;
        operations["operator_binding_rebinds"] =
            stats.operator_binding_rebinds;
        operations["operator_sequence_submissions"] =
            stats.operator_sequence_submissions;
        operations["operator_compiled_graph_submissions"] =
            stats.operator_compiled_graph_submissions;
        operations["operator_runtime_capture_submissions"] =
            stats.operator_runtime_capture_submissions;
        operations["operator_backend_captures"] =
            stats.operator_backend_captures;
        operations["operator_backend_replays"] =
            stats.operator_backend_replays;
        operations["operator_ordinary_fallbacks"] =
            stats.operator_ordinary_fallbacks;
        operations["operator_cache_invalidations"] =
            stats.operator_cache_invalidations;
        operations["preconditioner_generation_pins"] =
            stats.preconditioner_generation_pins;
        operations["preconditioner_generation_changes"] =
            stats.preconditioner_generation_changes;
        operations["preconditioner_numeric_generation_changes"] =
            stats.preconditioner_numeric_generation_changes;
        operations["preconditioner_binding_generation_changes"] =
            stats.preconditioner_binding_generation_changes;
        operations["preconditioner_plan_invalidations"] =
            stats.preconditioner_plan_invalidations;
        operations["preconditioner_setup_calls"] =
            stats.preconditioner_setup_calls;
        operations["preconditioner_update_calls"] =
            stats.preconditioner_update_calls;
        operations["preconditioner_update_successes"] =
            stats.preconditioner_update_successes;
        operations["preconditioner_update_noops"] =
            stats.preconditioner_update_noops;
        operations["preconditioner_update_failures"] =
            stats.preconditioner_update_failures;

        py::dict resources;
        resources["persistent_vector_count"] =
            stats.persistent_vector_count;
        resources["persistent_vector_reserved_bytes"] =
            stats.persistent_vector_reserved_bytes;
        resources["persistent_scalar_count"] =
            stats.persistent_scalar_count;
        resources["persistent_scalar_reserved_bytes"] =
            stats.persistent_scalar_reserved_bytes;
        resources["solver_library_workspace_reserved_bytes"] =
            stats.solver_library_workspace_reserved_bytes;
        resources["basis_vector_count"] =
            stats.basis_vector_count;
        resources["basis_reserved_bytes"] =
            stats.basis_reserved_bytes;
        resources["preconditioned_basis_vector_count"] =
            stats.preconditioned_basis_vector_count;
        resources["preconditioned_basis_reserved_bytes"] =
            stats.preconditioned_basis_reserved_bytes;
        resources["solver_replay_executable_count"] =
            stats.solver_replay_executable_count;
        resources["solver_replay_opaque_bytes"] = py::none();
        resources["cublas_handle_count"] = stats.cublas_handle_count;
        resources["cublas_stream_bound"] =
            stats.cublas_stream_bound;
        resources["cublas_device_pointer_mode"] =
            stats.cublas_device_pointer_mode;
        resources["external_preconditioner"] =
            stats.external_preconditioner;
        resources["preconditioner_ownership_scope"] =
            stats.preconditioner_ownership_scope;
        resources["opaque_provider_resource_bytes"] = py::none();
        resources["solver_state_rebuilt_each_solve"] =
            stats.solver_state_rebuilt_each_solve;
        resources["transient_solver_workspace_bytes"] =
            stats.transient_solver_workspace_bytes_available
                ? py::cast(stats.transient_solver_workspace_bytes)
                : py::none();
        resources["ownership_scope"] =
            "solve_plan_vectors_scalars_and_provider_handle";
        resources["excluded"] =
            "operator_resources_rhs_solution_and_caller_vectors";

        py::dict transfers;
        transfers["device_to_device_bytes"] =
            stats.device_to_device_bytes;
        transfers["device_to_host_bytes"] =
            stats.device_to_host_bytes;
        transfers["host_to_device_bytes"] =
            stats.host_to_device_bytes;
        transfers["scope"] = "copies_issued_directly_by_solve_plan";

        py::dict result;
        result["schema_version"] = 1;
        result["identity"] = std::move(identity);
        result["operations"] = std::move(operations);
        result["resources"] = std::move(resources);
        result["transfers"] = std::move(transfers);
        return result;
      };
  auto sparse_preconditioner_stats_to_dict =
      [](const SparsePreconditionerPlanRuntimeStatistics &stats) {
        py::dict identity;
        identity["backend_family"] = stats.backend_family;
        identity["method"] = stats.method;
        identity["dtype"] = stats.dtype;
        identity["rows"] = stats.rows;
        if (stats.block_size > 0) {
          identity["block_rows"] = stats.block_rows;
          identity["block_size"] = stats.block_size;
        } else {
          identity["block_rows"] = py::none();
          identity["block_size"] = py::none();
        }
        identity["operator_pattern_version_at_build"] =
            stats.operator_pattern_version_at_build;
        identity["operator_numeric_version_at_build"] =
            stats.operator_numeric_version_at_build;
        identity["operator_pattern_version_current"] =
            stats.operator_pattern_version_current;
        identity["operator_numeric_version_current"] =
            stats.operator_numeric_version_current;
        identity["operator_stale"] = stats.operator_stale;
        identity["preconditioner_pattern_version_at_build"] =
            stats.preconditioner_pattern_version_at_build;
        identity["preconditioner_numeric_version_at_build"] =
            stats.preconditioner_numeric_version_at_build;
        identity["preconditioner_pattern_version_current"] =
            stats.preconditioner_pattern_version_current;
        identity["preconditioner_numeric_version_current"] =
            stats.preconditioner_numeric_version_current;
        identity["preconditioner_stale"] = stats.preconditioner_stale;

        py::dict operations;
        operations["apply_calls"] = stats.apply_calls;
        operations["numeric_refresh_calls"] =
            stats.numeric_refresh_calls;
        operations["numeric_refresh_successes"] =
            stats.numeric_refresh_successes;
        operations["numeric_refresh_noops"] =
            stats.numeric_refresh_noops;
        operations["numeric_refresh_failures"] =
            stats.numeric_refresh_failures;

        py::dict resources;
        resources["persistent_inverse_count"] =
            stats.persistent_inverse_count;
        resources["persistent_inverse_reserved_bytes"] =
            stats.persistent_inverse_reserved_bytes;
        resources["persistent_refresh_reserved_bytes"] =
            stats.persistent_refresh_reserved_bytes;
        resources["refresh_peak_temporary_host_bytes"] =
            stats.refresh_peak_temporary_host_bytes;
        resources["refresh_peak_temporary_device_bytes"] =
            stats.refresh_peak_temporary_device_bytes;
        const bool external_inverse_operator =
            stats.method == "compiled_kernel_inverse_apply" ||
            stats.method == "compiled_graph_inverse_apply";
        resources["ownership_scope"] =
            external_inverse_operator ? "external_inverse_operator"
                                      : "preconditioner_inverse";
        resources["excluded"] =
            external_inverse_operator
                ? "target_inverse_operators_input_output_and_program_shared_"
                  "cache"
                : "operator_input_output_and_program_shared_cache";

        py::dict transfers;
        transfers["construction_device_to_host_bytes"] =
            stats.construction_device_to_host_bytes;
        transfers["construction_host_to_device_bytes"] =
            stats.construction_host_to_device_bytes;
        transfers["construction_host_synchronizations"] =
            stats.construction_host_synchronizations;
        transfers["refresh_device_to_host_bytes"] =
            stats.refresh_device_to_host_bytes;
        transfers["refresh_full_values_device_to_host_bytes"] =
            stats.refresh_full_values_device_to_host_bytes;
        transfers["refresh_status_device_to_host_bytes"] =
            stats.refresh_status_device_to_host_bytes;
        transfers["refresh_host_to_device_bytes"] =
            stats.refresh_host_to_device_bytes;
        transfers["refresh_device_to_device_bytes"] =
            stats.refresh_device_to_device_bytes;
        transfers["refresh_host_synchronizations"] =
            stats.refresh_host_synchronizations;
        transfers["refresh_device_kernel_launches"] =
            stats.refresh_device_kernel_launches;
        transfers["refresh_device_allocations"] =
            stats.refresh_device_allocations;
        transfers["apply_host_transfer_bytes"] = 0;

        py::dict contract;
        contract["fixed_csr_only"] = stats.method == "jacobi";
        contract["fixed_bsr_only"] = stats.method == "block_jacobi";
        contract["in_place_apply_supported"] =
            stats.in_place_apply_supported;
        contract["numeric_refresh_supported"] =
            stats.numeric_refresh_supported;
        contract["device_native_numeric_refresh"] =
            stats.device_native_numeric_refresh;
        contract["stable_refresh_binding"] =
            stats.stable_refresh_binding;
        contract["numeric_update_requires_refresh"] =
            stats.numeric_refresh_supported;
        contract["numeric_update_requires_rebuild"] =
            !stats.numeric_refresh_supported;
        contract["pattern_update_requires_rebuild"] = true;
        contract["public_solver_integration"] = false;

        py::dict result;
        result["schema_version"] = 3;
        result["identity"] = std::move(identity);
        result["operations"] = std::move(operations);
        result["resources"] = std::move(resources);
        result["transfers"] = std::move(transfers);
        result["contract"] = std::move(contract);
        return result;
      };

  py::class_<LinearOperatorSession>(
      m, "LinearOperatorSession")
      .def("_submit", &LinearOperatorSession::submit,
           py::keep_alive<1, 2>(), py::arg("program"), py::arg("input"),
           py::arg("output"))
      .def("_wait", &LinearOperatorSession::wait)
      .def("_mark_synchronized",
           &LinearOperatorSession::mark_synchronized);

  py::class_<ExperimentalPreconditionerSession>(
      m, "ExperimentalPreconditionerSession")
      .def("_apply", &ExperimentalPreconditionerSession::apply,
           py::keep_alive<1, 2>(), py::arg("program"), py::arg("input"),
           py::arg("output"))
      .def("_metadata", [](const ExperimentalPreconditionerSession &session) {
        auto stamp_to_dict = [](const OperatorResourceStamp &stamp) {
          py::dict result;
          result["program_generation"] = stamp.program_generation;
          result["schema_revision"] = stamp.schema_revision;
          result["topology_revision"] = stamp.topology_revision;
          result["numeric_revision"] = stamp.numeric_revision;
          result["binding_revision"] = stamp.binding_revision;
          return result;
        };
        py::dict result;
        result["schema_version"] = 1;
        result["target_stamp"] =
            stamp_to_dict(session.target_stamp());
        result["action_stamp"] =
            stamp_to_dict(session.action_stamp());
        return result;
      });

  py::class_<ExperimentalPreconditionerPlanHandle>(
      m, "ExperimentalPreconditionerPlanHandle")
      .def("_setup", &ExperimentalPreconditionerPlanHandle::setup,
           py::keep_alive<1, 2>(), py::arg("program"))
      .def("_validate_update",
           &ExperimentalPreconditionerPlanHandle::validate_update,
           py::keep_alive<1, 2>(), py::arg("program"),
           py::arg("accept_reuse"))
      .def("_update", &ExperimentalPreconditionerPlanHandle::update,
           py::keep_alive<1, 2>(), py::arg("program"),
           py::arg("accept_reuse"))
      .def("_pin", &ExperimentalPreconditionerPlanHandle::pin,
           py::keep_alive<0, 1>(), py::keep_alive<1, 2>(),
           py::arg("program"))
      .def("_metadata", [](const ExperimentalPreconditionerPlanHandle &plan) {
        auto stamp_to_dict = [](const OperatorResourceStamp &stamp) {
          py::dict result;
          result["program_generation"] = stamp.program_generation;
          result["schema_revision"] = stamp.schema_revision;
          result["topology_revision"] = stamp.topology_revision;
          result["numeric_revision"] = stamp.numeric_revision;
          result["binding_revision"] = stamp.binding_revision;
          return result;
        };
        py::dict result;
        result["schema_version"] = 1;
        result["method"] = plan.method();
        result["behavior"] = "fixed_linear";
        result["supported"] = true;
        result["is_setup"] = plan.is_setup();
        result["built_from_operator_stamp"] =
            stamp_to_dict(plan.built_from_operator_stamp());
        result["accepted_target_stamp"] =
            stamp_to_dict(plan.accepted_target_stamp());
        result["accepted_action_stamp"] =
            stamp_to_dict(plan.accepted_action_stamp());
        return result;
      })
      .def("_debug_runtime_stats",
           [](const ExperimentalPreconditionerPlanHandle &plan) {
             const auto stats = plan.debug_runtime_statistics();
             py::dict result;
             result["schema_version"] = 1;
             result["setup_calls"] = stats.setup_calls;
             result["update_calls"] = stats.update_calls;
             result["update_successes"] = stats.update_successes;
             result["update_noops"] = stats.update_noops;
             result["update_failures"] = stats.update_failures;
             result["target_generation_changes"] =
                 stats.target_generation_changes;
             result["action_generation_changes"] =
                 stats.action_generation_changes;
             result["rebuild_attestations"] =
                 stats.rebuild_attestations;
             result["reuse_attestations"] = stats.reuse_attestations;
             result["pins"] = stats.pins;
             result["apply_calls"] = stats.apply_calls;
             result["stale_rejections"] = stats.stale_rejections;
             result["approved_generations_published"] =
                 stats.approved_generations_published;
             result["approved_generations_retired"] =
                 stats.approved_generations_retired;
             result["approved_generations_released"] =
                 stats.approved_generations_released;
             result["approved_generation_active_leases"] =
                 stats.approved_generation_active_leases;
             result["has_current_approved_generation"] =
                 stats.has_current_approved_generation;
             return result;
           });

  py::class_<LinearOperatorRecordableKernel,
             std::shared_ptr<LinearOperatorRecordableKernel>>(
      m, "LinearOperatorRecordableKernel")
      .def_property_readonly(
          "_kernel", &LinearOperatorRecordableKernel::kernel,
          py::return_value_policy::reference_internal)
      .def_property_readonly(
          "_topology", &LinearOperatorRecordableKernel::topology,
          py::return_value_policy::reference_internal)
      .def_property_readonly(
          "_numeric", &LinearOperatorRecordableKernel::numeric,
          py::return_value_policy::reference_internal)
      .def_property_readonly(
          "_graph_dispatches",
          [](const LinearOperatorRecordableKernel &record) {
            py::list result;
            const auto *graph = record.graph();
            if (!graph) {
              return result;
            }
            for (const auto &dispatch : graph->dispatches) {
              result.append(py::make_tuple(
                  py::cast(dispatch.ti_kernel,
                           py::return_value_policy::reference_internal,
                           py::cast(&record, py::return_value_policy::reference)),
                  dispatch.symbolic_args));
            }
            return result;
          })
      .def_property_readonly(
          "_fixed_i32",
          [](const LinearOperatorRecordableKernel &record) {
            py::dict result;
            for (const auto &[name, value] : record.fixed_i32()) {
              result[py::str(name)] = value;
            }
            return result;
          })
      .def_property_readonly(
          "_fixed_ndarrays",
          [](const LinearOperatorRecordableKernel &record) {
            py::dict result;
            for (const auto &[name, value] : record.fixed_ndarrays()) {
              result[py::str(name)] =
                  py::cast(value, py::return_value_policy::reference);
            }
            return result;
          })
      .def_property_readonly(
          "_fixed_ndarray_roles",
          [](const LinearOperatorRecordableKernel &record) {
            py::dict result;
            for (const auto &[name, role] : record.fixed_ndarray_roles()) {
              const char *label = nullptr;
              switch (role) {
                case LinearOperatorRecordableKernel::NdarrayRole::topology:
                  label = "topology";
                  break;
                case LinearOperatorRecordableKernel::NdarrayRole::numeric:
                  label = "numeric";
                  break;
                case LinearOperatorRecordableKernel::NdarrayRole::workspace:
                  label = "workspace";
                  break;
              }
              TI_ASSERT(label);
              result[py::str(name)] = label;
            }
            return result;
          })
      .def_property_readonly(
          "_state_dependencies",
          [](const LinearOperatorRecordableKernel &record) {
            py::list result;
            for (const auto &dependency : record.state_dependencies()) {
              result.append(py::make_tuple(
                  dependency.tree_id, dependency.generation,
                  dependency.layout_fingerprint));
            }
            return result;
          })
      .def_property_readonly(
          "_recordable_stats",
          [](const LinearOperatorRecordableKernel &record) {
            py::dict result;
            std::unordered_set<const Ndarray *> unique_fixed;
            if (record.topology()) {
              unique_fixed.insert(record.topology());
            }
            if (record.numeric()) {
              unique_fixed.insert(record.numeric());
            }
            for (const auto &[name, value] : record.fixed_ndarrays()) {
              (void)name;
              if (value) {
                unique_fixed.insert(value);
              }
            }
            std::uint64_t fixed_snapshot_bytes = 0;
            for (const auto *value : unique_fixed) {
              fixed_snapshot_bytes +=
                  value->get_nelement() * value->get_element_size();
            }
            result["dispatch_count"] =
                record.graph() ? record.graph()->dispatches.size() : 1;
            result["fixed_ndarray_count"] =
                record.fixed_ndarrays().size() +
                (record.topology() ? 1 : 0) +
                (record.numeric() ? 1 : 0);
            result["provider_fixed_snapshot_reserved_bytes"] =
                fixed_snapshot_bytes;
            result["outer_graph_resource_snapshot_copies"] = 0;
            result["outer_graph_resource_snapshot_reserved_bytes"] = 0;
            result["state_tree_count"] =
                record.state_dependencies().size();
            result["state_snapshot_copies"] = 0;
            result["state_snapshot_reserved_bytes"] = 0;
            return result;
          })
      .def_property_readonly(
          "active_size", &LinearOperatorRecordableKernel::active_size)
      .def("_resource_stamp", [](const LinearOperatorRecordableKernel &record) {
        const auto stamp = record.resource_stamp();
        return py::make_tuple(
            stamp.program_identity, stamp.program_generation,
            stamp.schema_revision, stamp.topology_revision,
            stamp.numeric_revision, stamp.binding_revision);
      });

  py::class_<LinearOperatorAffineParameterSnapshot,
             std::shared_ptr<LinearOperatorAffineParameterSnapshot>>(
      m, "LinearOperatorAffineParameterSnapshot")
      .def_property_readonly(
          "alpha", &LinearOperatorAffineParameterSnapshot::alpha)
      .def_property_readonly(
          "beta", &LinearOperatorAffineParameterSnapshot::beta)
      .def_property_readonly(
          "version", &LinearOperatorAffineParameterSnapshot::version);

  py::class_<LinearOperatorHandle>(
      m, "LinearOperatorHandle")
      .def("_apply", &LinearOperatorHandle::apply,
           py::keep_alive<1, 2>(), py::arg("program"),
           py::arg("input"), py::arg("output"))
      .def("_apply_dense_storage",
           &LinearOperatorHandle::apply_dense_storage,
           py::keep_alive<1, 2>(), py::arg("program"), py::arg("input"),
           py::arg("output"))
      .def(
          "_apply_generalized",
          [](LinearOperatorHandle &handle, Program *program,
             const Ndarray &input, const py::object &addend,
             const Ndarray &output, double alpha, double beta) {
            const Ndarray *native_addend = nullptr;
            if (beta != 0.0) {
              TI_ERROR_IF(addend.is_none(),
                          "LinearOperator generalized apply with nonzero "
                          "beta requires an addend.");
              native_addend = &py::cast<const Ndarray &>(addend);
            }
            handle.apply_generalized(program, input, native_addend, output,
                                     alpha, beta);
          },
          py::keep_alive<1, 2>(), py::arg("program"), py::arg("input"),
          py::arg("addend"), py::arg("output"), py::arg("alpha"),
          py::arg("beta"))
      .def(
          "_update_numeric",
          [](LinearOperatorHandle &handle, Program *program,
             const py::dict &arguments,
             std::uint64_t expected_topology_version,
             std::uint64_t expected_numeric_version) {
            LinearOperatorHandle::NumericUpdateArguments native;
            for (const auto &item : arguments) {
              native.emplace(py::cast<std::string>(item.first),
                             &py::cast<const Ndarray &>(item.second));
            }
            handle.update_numeric(program, native, expected_topology_version,
                                  expected_numeric_version);
          },
          py::keep_alive<1, 2>(), py::arg("program"), py::arg("arguments"),
          py::arg("expected_topology_version"),
          py::arg("expected_numeric_version"))
      .def("_supports_numeric_update",
           &LinearOperatorHandle::supports_numeric_update)
      .def("_update_affine_parameters",
           &LinearOperatorHandle::update_affine_parameters,
           py::arg("alpha"), py::arg("beta"),
           py::arg("expected_version"), py::arg("next_version"))
      .def("_supports_affine_parameter_update",
           &LinearOperatorHandle::supports_affine_parameter_update)
      .def("_affine_parameter_snapshot",
           &LinearOperatorHandle::affine_parameter_snapshot)
      .def("_supports_recordable_kernel",
           &LinearOperatorHandle::supports_recordable_kernel)
      .def(
          "_recordable_kernel",
          [](LinearOperatorHandle &handle, bool adjoint) {
            return handle.recordable_kernel(
                adjoint ? OperatorApplyMode::adjoint
                        : OperatorApplyMode::forward);
          },
          py::arg("adjoint") = false)
      .def("_resource_stamp", [](const LinearOperatorHandle &handle) {
        const auto stamp = handle.resource_stamp();
        return py::make_tuple(
            stamp.program_identity, stamp.program_generation,
            stamp.schema_revision, stamp.topology_revision,
            stamp.numeric_revision, stamp.binding_revision);
      })
      .def("_begin_session",
           &LinearOperatorHandle::begin_session,
           py::keep_alive<0, 1>())
      .def("_metadata", [](const LinearOperatorHandle &handle) {
        const auto &descriptor = handle.descriptor();
        const auto &capabilities = handle.capabilities();
        const auto &traits = handle.mathematical_traits();
        const auto stamp = handle.resource_stamp();
        const auto claim_to_dict = [](const OperatorTraitClaim &claim) {
          py::dict result;
          result["known"] = claim.known();
          result["value"] = claim.known()
                                  ? py::cast(claim.value)
                                  : py::none();
          const char *provenance = "unspecified";
          switch (claim.provenance) {
            case OperatorTraitProvenance::asserted_by_user:
              provenance = "asserted_by_user";
              break;
            case OperatorTraitProvenance::derived_structurally:
              provenance = "derived_structurally";
              break;
            case OperatorTraitProvenance::constructed_by_framework:
              provenance = "constructed_by_framework";
              break;
            case OperatorTraitProvenance::empirically_checked:
              provenance = "empirically_checked";
              break;
            case OperatorTraitProvenance::unspecified:
              break;
          }
          result["provenance"] = provenance;
          result["validity_scope"] = claim.validity_scope;
          return result;
        };
        py::dict capabilities_dict;
        capabilities_dict["forward_apply"] = capabilities.forward_apply;
        capabilities_dict["adjoint_apply"] = capabilities.adjoint_apply;
        capabilities_dict["native_generalized_apply"] =
            capabilities.native_generalized_apply;
        capabilities_dict["asynchronous_submit"] =
            capabilities.asynchronous_submit;
        capabilities_dict["explicit_sequence"] =
            capabilities.explicit_sequence;
        capabilities_dict["compiled_graph"] = capabilities.compiled_graph;
        capabilities_dict["runtime_capture"] = capabilities.runtime_capture;
        capabilities_dict["binding_rebind"] = capabilities.binding_rebind;
        capabilities_dict["persistent_workspace"] =
            capabilities.persistent_workspace;
        capabilities_dict["dense_storage_operands"] =
            capabilities.dense_storage_operands;
        capabilities_dict["dense_storage_affine_operands"] =
            capabilities.dense_storage_affine_operands;
        py::dict traits_dict;
        traits_dict["self_adjoint"] =
            claim_to_dict(traits.self_adjoint);
        traits_dict["positive_definite"] =
            claim_to_dict(traits.positive_definite);
        traits_dict["positive_semidefinite"] =
            claim_to_dict(traits.positive_semidefinite);
        traits_dict["singular"] = claim_to_dict(traits.singular);
        py::dict resource_stamp;
        resource_stamp["program_generation"] = stamp.program_generation;
        resource_stamp["schema_revision"] = stamp.schema_revision;
        resource_stamp["topology_revision"] = stamp.topology_revision;
        resource_stamp["numeric_revision"] = stamp.numeric_revision;
        resource_stamp["binding_revision"] = stamp.binding_revision;
        py::dict result;
        result["schema_version"] = 1;
        result["provider"] = handle.provider_name();
        result["dtype"] = data_type_name(descriptor.domain.scalar_type);
        result["shape"] = py::make_tuple(
            descriptor.range.scalar_extent,
            descriptor.domain.scalar_extent);
        result["entry_shape"] = descriptor.domain.entry_shape;
        result["execution_kind"] =
            operator_execution_kind_name(handle.execution_kind());
        result["capabilities"] = std::move(capabilities_dict);
        result["traits"] = std::move(traits_dict);
        result["resource_stamp"] = std::move(resource_stamp);
        return result;
      })
      .def("_debug_runtime_stats",
           [](const LinearOperatorHandle &handle) {
             const auto stats = handle.debug_runtime_statistics();
             py::dict result;
             result["schema_version"] = 1;
             result["provider"] = handle.provider_name();
             result["execution_kind"] =
                 operator_execution_kind_name(stats.execution_kind);
             result["submissions"] = stats.submissions;
             result["primitive_apply_calls"] =
                 stats.primitive_apply_calls;
             result["generalized_lowerings"] =
                 stats.generalized_lowerings;
             result["scratch_builds"] = stats.scratch_builds;
             result["scratch_reuses"] = stats.scratch_reuses;
             result["scratch_reserved_bytes"] =
                 stats.scratch_reserved_bytes;
             result["generation_pins"] = stats.generation_pins;
             result["generation_changes"] = stats.generation_changes;
             result["invalidations"] = stats.invalidations;
             result["execution_plan_builds"] =
                 stats.execution_plan_builds;
             result["execution_plan_reuses"] =
                 stats.execution_plan_reuses;
             result["binding_rebinds"] = stats.binding_rebinds;
             result["sequence_submissions"] =
                 stats.sequence_submissions;
             result["compiled_graph_submissions"] =
                 stats.compiled_graph_submissions;
             result["runtime_capture_submissions"] =
                 stats.runtime_capture_submissions;
             result["backend_captures"] = stats.backend_captures;
             result["backend_replays"] = stats.backend_replays;
             result["ordinary_fallbacks"] =
                 stats.ordinary_fallbacks;
             result["cache_invalidations"] =
                 stats.cache_invalidations;
             result["backend_path"] =
                 operator_backend_execution_path_name(
                     stats.last_backend_path);
             return result;
           });

  m.def(
      "_make_linear_operator",
      [](Program *program, SparseMatrix &matrix, int self_adjoint,
         int positive_definite, int positive_semidefinite, int singular) {
        return make_linear_operator_handle(
            program, matrix,
            make_asserted_operator_traits(
                self_adjoint, positive_definite,
                positive_semidefinite, singular));
      },
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::arg("program"), py::arg("matrix"),
      py::arg("self_adjoint") = -1,
      py::arg("positive_definite") = -1,
      py::arg("positive_semidefinite") = -1,
      py::arg("singular") = -1);
  m.def("_make_experimental_preconditioner_plan",
        make_experimental_preconditioner_plan_handle,
        py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
        py::keep_alive<0, 3>(), py::arg("program"), py::arg("target"),
        py::arg("action"), py::arg("method"));
  m.def("_make_experimental_preconditioner_action",
        make_experimental_preconditioner_action_handle,
        py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
        py::arg("program"), py::arg("plan"));
  m.def(
      "_make_compiled_kernel_operator",
      [](Program *program, Kernel &forward_kernel,
         const py::object &adjoint_kernel, std::size_t range_extent,
         std::size_t domain_extent, std::uint64_t topology_version,
         std::uint64_t numeric_version, const Ndarray &topology_data,
         const py::object &numeric_data, int self_adjoint,
         int positive_definite, int positive_semidefinite, int singular) {
        Kernel *adjoint = nullptr;
        if (!adjoint_kernel.is_none()) {
          adjoint = &py::cast<Kernel &>(adjoint_kernel);
        }
        const Ndarray *numeric = nullptr;
        if (!numeric_data.is_none()) {
          numeric = &py::cast<const Ndarray &>(numeric_data);
        }
        return make_compiled_kernel_operator_handle(
            program, forward_kernel, adjoint, range_extent, domain_extent,
            topology_version, numeric_version, topology_data, numeric,
            make_asserted_operator_traits(
                self_adjoint, positive_definite, positive_semidefinite,
                singular));
      },
      py::keep_alive<0, 1>(), py::arg("program"),
      py::arg("forward_kernel"), py::arg("adjoint_kernel"),
      py::arg("range_extent"), py::arg("domain_extent"),
      py::arg("topology_version"), py::arg("numeric_version"),
      py::arg("topology_data"), py::arg("numeric_data"),
      py::arg("self_adjoint") = -1,
      py::arg("positive_definite") = -1,
      py::arg("positive_semidefinite") = -1,
      py::arg("singular") = -1);
  m.def(
      "_make_compiled_graph_operator",
      [](Program *program, const aot::CompiledGraph &forward_graph,
         const py::object &adjoint_graph, std::size_t range_extent,
         std::size_t domain_extent, std::uint64_t topology_version,
         std::uint64_t numeric_version, const py::dict &fixed_i32_args,
         const py::dict &topology_args, const py::dict &numeric_args,
         const py::dict &workspace_args, const py::dict &state_args,
         int self_adjoint,
         int positive_definite, int positive_semidefinite, int singular) {
        const aot::CompiledGraph *adjoint = nullptr;
        if (!adjoint_graph.is_none()) {
          adjoint = &py::cast<const aot::CompiledGraph &>(adjoint_graph);
        }
        std::unordered_map<std::string, std::int32_t> fixed_i32;
        for (const auto &item : fixed_i32_args) {
          fixed_i32.emplace(py::cast<std::string>(item.first),
                            py::cast<std::int32_t>(item.second));
        }
        auto parse_ndarrays = [](const py::dict &arguments) {
          std::unordered_map<std::string, const Ndarray *> result;
          for (const auto &item : arguments) {
            result.emplace(py::cast<std::string>(item.first),
                           &py::cast<const Ndarray &>(item.second));
          }
          return result;
        };
        std::vector<SNodeTreeDependency> state_dependencies;
        state_dependencies.reserve(state_args.size());
        for (const auto &item : state_args) {
          const auto name = py::cast<std::string>(item.first);
          TI_ERROR_IF(name.empty(),
                      "Compiled-Graph fixed Field state names must be "
                      "non-empty.");
          const auto &descriptor =
              py::cast<const storage::DenseStorageDescriptor &>(item.second);
          const auto source_kind = descriptor.source_kind();
          const auto &owner = descriptor.owner();
          TI_ERROR_IF(
              (source_kind != storage::StorageSourceKind::kDenseScalarField &&
               source_kind != storage::StorageSourceKind::kDensePackedField) ||
                  owner.kind != storage::StorageOwnerKind::kSNodePayload ||
                  storage::validate_storage_owner(*program, descriptor) !=
                      storage::StorageFailureReason::kNone,
              "Compiled-Graph fixed Field state '{}' must be a live "
              "root-dense scalar, vector, or matrix Field owned by the same "
              "Program.",
              name);
          state_dependencies.push_back(owner.tree);
        }
        return make_compiled_graph_operator_handle(
            program, forward_graph, adjoint, range_extent, domain_extent,
            topology_version, numeric_version, std::move(fixed_i32),
            parse_ndarrays(topology_args), parse_ndarrays(numeric_args),
            parse_ndarrays(workspace_args), std::move(state_dependencies),
            make_asserted_operator_traits(
                self_adjoint, positive_definite, positive_semidefinite,
                singular));
      },
      py::keep_alive<0, 1>(), py::arg("program"),
      py::arg("forward_graph"), py::arg("adjoint_graph"),
      py::arg("range_extent"), py::arg("domain_extent"),
      py::arg("topology_version"), py::arg("numeric_version"),
      py::arg("fixed_i32_arguments"), py::arg("topology_arguments"),
      py::arg("numeric_arguments"), py::arg("workspace_arguments"),
      py::arg("state_arguments") = py::dict(),
      py::arg("self_adjoint") = -1,
      py::arg("positive_definite") = -1,
      py::arg("positive_semidefinite") = -1,
      py::arg("singular") = -1);
  m.def(
      "_make_identity_operator",
      [](Program *program, DataType dtype, std::size_t size) {
        return make_identity_operator_handle(
            program, OperatorSpaceDesc{dtype, size});
      },
      py::keep_alive<0, 1>(), py::arg("program"),
      py::arg("dtype"), py::arg("size"));
  m.def("_make_adjoint_operator",
        make_adjoint_operator_handle,
        py::keep_alive<0, 1>(), py::arg("operand"));
  m.def("_make_scaled_operator",
        make_scaled_operator_handle,
        py::keep_alive<0, 2>(), py::arg("scale"), py::arg("operand"));
  m.def("_make_sum_operator",
        make_sum_operator_handle,
        py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
        py::arg("left"), py::arg("right"));
  m.def("_make_composed_operator",
        make_composed_operator_handle,
        py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
        py::arg("outer"), py::arg("inner"));
  m.def("_make_parameterized_affine_operator",
        make_parameterized_affine_operator_handle,
        py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
        py::arg("left"), py::arg("right"), py::arg("alpha"),
        py::arg("beta"), py::arg("alpha_min"),
        py::arg("alpha_max"), py::arg("beta_min"),
        py::arg("beta_max"));
  m.def(
      "_make_block_diagonal_operator",
      [](const py::iterable &items) {
        std::vector<LinearOperatorHandle *> blocks;
        for (const auto &item : items) {
          blocks.push_back(
              py::cast<LinearOperatorHandle *>(item));
        }
        return make_block_diagonal_operator_handle(blocks);
      },
      py::arg("blocks"));

  py::class_<SparseJacobiPreconditionerPlan>(
      m, "SparseJacobiPreconditionerPlan")
      .def("_refresh_numeric",
           &SparseJacobiPreconditionerPlan::refresh_numeric)
      .def("apply", &SparseJacobiPreconditionerPlan::apply)
      .def("_debug_runtime_stats",
           [sparse_preconditioner_stats_to_dict](
               const SparseJacobiPreconditionerPlan &plan) {
             return sparse_preconditioner_stats_to_dict(
                 plan.debug_runtime_statistics());
           });
  m.def("_make_sparse_jacobi_preconditioner_plan",
        make_sparse_jacobi_preconditioner_plan, py::keep_alive<0, 1>(),
        py::keep_alive<0, 2>());
  py::class_<SparseBlockJacobiPreconditionerPlan>(
      m, "SparseBlockJacobiPreconditionerPlan")
      .def("apply", &SparseBlockJacobiPreconditionerPlan::apply)
      .def("_refresh_numeric",
           &SparseBlockJacobiPreconditionerPlan::refresh_numeric)
      .def("_debug_runtime_stats",
           [sparse_preconditioner_stats_to_dict](
               const SparseBlockJacobiPreconditionerPlan &plan) {
             return sparse_preconditioner_stats_to_dict(
                 plan.debug_runtime_statistics());
           });
  m.def("_make_sparse_block_jacobi_preconditioner_plan",
        make_sparse_block_jacobi_preconditioner_plan,
        py::keep_alive<0, 1>(), py::keep_alive<0, 2>());
  py::class_<CompiledKernelPreconditionerPlan>(
      m, "CompiledKernelPreconditionerPlan")
      .def("apply", &CompiledKernelPreconditionerPlan::apply)
      .def("_debug_runtime_stats",
           [sparse_preconditioner_stats_to_dict](
               const CompiledKernelPreconditionerPlan &plan) {
             return sparse_preconditioner_stats_to_dict(
                 plan.debug_runtime_statistics());
           });
  m.def("_make_compiled_kernel_preconditioner_plan",
        make_compiled_kernel_preconditioner_plan,
        py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
        py::keep_alive<0, 3>(), py::arg("program"),
        py::arg("target_operator"), py::arg("inverse_apply_operator"),
        py::arg("assume_symmetric_positive_definite"));
  py::class_<CG<Eigen::VectorXf, float>>(m, "CGf")
      .def(py::init<SparseMatrix &, int, float, bool>())
      .def("solve", &CG<Eigen::VectorXf, float>::solve)
      .def("set_x", &CG<Eigen::VectorXf, float>::set_x)
      .def("reset_x", &CG<Eigen::VectorXf, float>::reset_x)
      .def("get_x", &CG<Eigen::VectorXf, float>::get_x)
      .def("set_x_ndarray", &CG<Eigen::VectorXf, float>::set_x_ndarray)
      .def("set_b", &CG<Eigen::VectorXf, float>::set_b)
      .def("set_b_ndarray", &CG<Eigen::VectorXf, float>::set_b_ndarray)
      .def("is_success", &CG<Eigen::VectorXf, float>::is_success)
      .def("get_status", &CG<Eigen::VectorXf, float>::get_status)
      .def("get_iterations", &CG<Eigen::VectorXf, float>::get_iterations)
      .def("get_initial_residual_norm",
           &CG<Eigen::VectorXf, float>::get_initial_residual_norm)
      .def("get_residual_norm",
           &CG<Eigen::VectorXf, float>::get_residual_norm)
      .def("_get_last_result", [sparse_solve_result_to_dict](
                                    const CG<Eigen::VectorXf, float> &cg) {
        return sparse_solve_result_to_dict(cg.get_last_result());
      })
      .def("_debug_runtime_stats", [sparse_solve_plan_stats_to_dict](
                                         const CG<Eigen::VectorXf, float> &cg) {
        return sparse_solve_plan_stats_to_dict(
            cg.debug_runtime_statistics());
      });
  py::class_<CG<Eigen::VectorXd, double>>(m, "CGd")
      .def(py::init<SparseMatrix &, int, double, bool>())
      .def("solve", &CG<Eigen::VectorXd, double>::solve)
      .def("set_x", &CG<Eigen::VectorXd, double>::set_x)
      .def("reset_x", &CG<Eigen::VectorXd, double>::reset_x)
      .def("set_x_ndarray", &CG<Eigen::VectorXd, double>::set_x_ndarray)
      .def("get_x", &CG<Eigen::VectorXd, double>::get_x)
      .def("set_b_ndarray", &CG<Eigen::VectorXd, double>::set_b_ndarray)
      .def("set_b", &CG<Eigen::VectorXd, double>::set_b)
      .def("is_success", &CG<Eigen::VectorXd, double>::is_success)
      .def("get_status", &CG<Eigen::VectorXd, double>::get_status)
      .def("get_iterations", &CG<Eigen::VectorXd, double>::get_iterations)
      .def("get_initial_residual_norm",
           &CG<Eigen::VectorXd, double>::get_initial_residual_norm)
      .def("get_residual_norm",
           &CG<Eigen::VectorXd, double>::get_residual_norm)
      .def("_get_last_result", [sparse_solve_result_to_dict](
                                    const CG<Eigen::VectorXd, double> &cg) {
        return sparse_solve_result_to_dict(cg.get_last_result());
      })
      .def("_debug_runtime_stats", [sparse_solve_plan_stats_to_dict](
                                         const CG<Eigen::VectorXd, double> &cg) {
        return sparse_solve_plan_stats_to_dict(
            cg.debug_runtime_statistics());
      });
  m.def(
      "make_float_cg_solver",
      [](SparseMatrix &A, int max_iters, float absolute_tolerance,
         bool verbose, float relative_tolerance) {
        return make_cg_solver<Eigen::VectorXf, float>(
            A, max_iters, absolute_tolerance, verbose,
            relative_tolerance);
      },
      py::arg("matrix"), py::arg("max_iterations"),
      py::arg("absolute_tolerance"), py::arg("verbose"),
      py::arg("relative_tolerance") = 0.0f);
  m.def(
      "make_double_cg_solver",
      [](SparseMatrix &A, int max_iters, double absolute_tolerance,
         bool verbose, double relative_tolerance) {
        return make_cg_solver<Eigen::VectorXd, double>(
            A, max_iters, absolute_tolerance, verbose,
            relative_tolerance);
      },
      py::arg("matrix"), py::arg("max_iterations"),
      py::arg("absolute_tolerance"), py::arg("verbose"),
      py::arg("relative_tolerance") = 0.0);

  py::class_<SparseBiCGSTAB<Eigen::VectorXf, float>>(
      m, "SparseBiCGSTABf")
      .def("solve", &SparseBiCGSTAB<Eigen::VectorXf, float>::solve)
      .def("set_x", &SparseBiCGSTAB<Eigen::VectorXf, float>::set_x)
      .def("reset_x", &SparseBiCGSTAB<Eigen::VectorXf, float>::reset_x)
      .def("get_x", &SparseBiCGSTAB<Eigen::VectorXf, float>::get_x)
      .def("set_x_ndarray",
           &SparseBiCGSTAB<Eigen::VectorXf, float>::set_x_ndarray)
      .def("set_b", &SparseBiCGSTAB<Eigen::VectorXf, float>::set_b)
      .def("set_b_ndarray",
           &SparseBiCGSTAB<Eigen::VectorXf, float>::set_b_ndarray)
      .def("is_success",
           &SparseBiCGSTAB<Eigen::VectorXf, float>::is_success)
      .def("get_status",
           &SparseBiCGSTAB<Eigen::VectorXf, float>::get_status)
      .def("get_iterations",
           &SparseBiCGSTAB<Eigen::VectorXf, float>::get_iterations)
      .def("get_initial_residual_norm",
           &SparseBiCGSTAB<Eigen::VectorXf,
                           float>::get_initial_residual_norm)
      .def("get_residual_norm",
           &SparseBiCGSTAB<Eigen::VectorXf, float>::get_residual_norm)
      .def("_get_last_result",
           [sparse_solve_result_to_dict](
               const SparseBiCGSTAB<Eigen::VectorXf, float> &solver) {
             return sparse_solve_result_to_dict(solver.get_last_result());
           })
      .def("_debug_runtime_stats",
           [sparse_solve_plan_stats_to_dict](
               const SparseBiCGSTAB<Eigen::VectorXf, float> &solver) {
             return sparse_solve_plan_stats_to_dict(
                 solver.debug_runtime_statistics());
           });
  py::class_<SparseBiCGSTAB<Eigen::VectorXd, double>>(
      m, "SparseBiCGSTABd")
      .def("solve", &SparseBiCGSTAB<Eigen::VectorXd, double>::solve)
      .def("set_x", &SparseBiCGSTAB<Eigen::VectorXd, double>::set_x)
      .def("reset_x", &SparseBiCGSTAB<Eigen::VectorXd, double>::reset_x)
      .def("get_x", &SparseBiCGSTAB<Eigen::VectorXd, double>::get_x)
      .def("set_x_ndarray",
           &SparseBiCGSTAB<Eigen::VectorXd, double>::set_x_ndarray)
      .def("set_b", &SparseBiCGSTAB<Eigen::VectorXd, double>::set_b)
      .def("set_b_ndarray",
           &SparseBiCGSTAB<Eigen::VectorXd, double>::set_b_ndarray)
      .def("is_success",
           &SparseBiCGSTAB<Eigen::VectorXd, double>::is_success)
      .def("get_status",
           &SparseBiCGSTAB<Eigen::VectorXd, double>::get_status)
      .def("get_iterations",
           &SparseBiCGSTAB<Eigen::VectorXd, double>::get_iterations)
      .def("get_initial_residual_norm",
           &SparseBiCGSTAB<Eigen::VectorXd,
                           double>::get_initial_residual_norm)
      .def("get_residual_norm",
           &SparseBiCGSTAB<Eigen::VectorXd, double>::get_residual_norm)
      .def("_get_last_result",
           [sparse_solve_result_to_dict](
               const SparseBiCGSTAB<Eigen::VectorXd, double> &solver) {
             return sparse_solve_result_to_dict(solver.get_last_result());
           })
      .def("_debug_runtime_stats",
           [sparse_solve_plan_stats_to_dict](
               const SparseBiCGSTAB<Eigen::VectorXd, double> &solver) {
             return sparse_solve_plan_stats_to_dict(
                 solver.debug_runtime_statistics());
           });
  m.def(
      "make_float_sparse_bicgstab_solver",
      [](SparseMatrix &matrix, int max_iterations,
         float absolute_tolerance, bool verbose,
         float relative_tolerance) {
        return std::make_unique<SparseBiCGSTAB<Eigen::VectorXf, float>>(
            matrix, max_iterations, absolute_tolerance, verbose,
            relative_tolerance);
      },
      py::arg("matrix"), py::arg("max_iterations"),
      py::arg("absolute_tolerance"), py::arg("verbose"),
      py::arg("relative_tolerance") = 0.0f);
  m.def(
      "make_double_sparse_bicgstab_solver",
      [](SparseMatrix &matrix, int max_iterations,
         double absolute_tolerance, bool verbose,
         double relative_tolerance) {
        return std::make_unique<SparseBiCGSTAB<Eigen::VectorXd, double>>(
            matrix, max_iterations, absolute_tolerance, verbose,
            relative_tolerance);
      },
      py::arg("matrix"), py::arg("max_iterations"),
      py::arg("absolute_tolerance"), py::arg("verbose"),
      py::arg("relative_tolerance") = 0.0);

  py::class_<FixedSparseBiCGSTAB<Eigen::VectorXf, float>>(
      m, "FixedSparseBiCGSTABf")
      .def("solve", &FixedSparseBiCGSTAB<Eigen::VectorXf, float>::solve)
      .def("solve_ndarray",
           &FixedSparseBiCGSTAB<Eigen::VectorXf, float>::solve_ndarray)
      .def("set_x", &FixedSparseBiCGSTAB<Eigen::VectorXf, float>::set_x)
      .def("reset_x",
           &FixedSparseBiCGSTAB<Eigen::VectorXf, float>::reset_x)
      .def("get_x", &FixedSparseBiCGSTAB<Eigen::VectorXf, float>::get_x)
      .def("set_x_ndarray",
           &FixedSparseBiCGSTAB<Eigen::VectorXf, float>::set_x_ndarray)
      .def("set_b", &FixedSparseBiCGSTAB<Eigen::VectorXf, float>::set_b)
      .def("set_b_ndarray",
           &FixedSparseBiCGSTAB<Eigen::VectorXf, float>::set_b_ndarray)
      .def("is_success",
           &FixedSparseBiCGSTAB<Eigen::VectorXf, float>::is_success)
      .def("get_status",
           &FixedSparseBiCGSTAB<Eigen::VectorXf, float>::get_status)
      .def("get_iterations",
           &FixedSparseBiCGSTAB<Eigen::VectorXf, float>::get_iterations)
      .def("get_initial_residual_norm",
           &FixedSparseBiCGSTAB<Eigen::VectorXf,
                                float>::get_initial_residual_norm)
      .def("get_residual_norm",
           &FixedSparseBiCGSTAB<Eigen::VectorXf,
                                float>::get_residual_norm)
      .def("_get_last_result",
           [sparse_solve_result_to_dict](
               const FixedSparseBiCGSTAB<Eigen::VectorXf, float> &solver) {
             return sparse_solve_result_to_dict(solver.get_last_result());
           })
      .def("_debug_runtime_stats",
           [sparse_solve_plan_stats_to_dict](
               const FixedSparseBiCGSTAB<Eigen::VectorXf, float> &solver) {
             return sparse_solve_plan_stats_to_dict(
                 solver.debug_runtime_statistics());
           });
  py::class_<FixedSparseBiCGSTAB<Eigen::VectorXd, double>>(
      m, "FixedSparseBiCGSTABd")
      .def("solve", &FixedSparseBiCGSTAB<Eigen::VectorXd, double>::solve)
      .def("solve_ndarray",
           &FixedSparseBiCGSTAB<Eigen::VectorXd, double>::solve_ndarray)
      .def("set_x", &FixedSparseBiCGSTAB<Eigen::VectorXd, double>::set_x)
      .def("reset_x",
           &FixedSparseBiCGSTAB<Eigen::VectorXd, double>::reset_x)
      .def("get_x", &FixedSparseBiCGSTAB<Eigen::VectorXd, double>::get_x)
      .def("set_x_ndarray",
           &FixedSparseBiCGSTAB<Eigen::VectorXd, double>::set_x_ndarray)
      .def("set_b", &FixedSparseBiCGSTAB<Eigen::VectorXd, double>::set_b)
      .def("set_b_ndarray",
           &FixedSparseBiCGSTAB<Eigen::VectorXd, double>::set_b_ndarray)
      .def("is_success",
           &FixedSparseBiCGSTAB<Eigen::VectorXd, double>::is_success)
      .def("get_status",
           &FixedSparseBiCGSTAB<Eigen::VectorXd, double>::get_status)
      .def("get_iterations",
           &FixedSparseBiCGSTAB<Eigen::VectorXd, double>::get_iterations)
      .def("get_initial_residual_norm",
           &FixedSparseBiCGSTAB<Eigen::VectorXd,
                                double>::get_initial_residual_norm)
      .def("get_residual_norm",
           &FixedSparseBiCGSTAB<Eigen::VectorXd,
                                double>::get_residual_norm)
      .def("_get_last_result",
           [sparse_solve_result_to_dict](
               const FixedSparseBiCGSTAB<Eigen::VectorXd, double> &solver) {
             return sparse_solve_result_to_dict(solver.get_last_result());
           })
      .def("_debug_runtime_stats",
           [sparse_solve_plan_stats_to_dict](
               const FixedSparseBiCGSTAB<Eigen::VectorXd, double> &solver) {
             return sparse_solve_plan_stats_to_dict(
                 solver.debug_runtime_statistics());
           });
  m.def(
      "_make_float_cpu_fixed_sparse_bicgstab_solver",
      [](Program *program, SparseMatrix &matrix, int max_iterations,
         float absolute_tolerance, bool verbose,
         float relative_tolerance) {
        return std::make_unique<
            FixedSparseBiCGSTAB<Eigen::VectorXf, float>>(
            program, matrix, max_iterations, absolute_tolerance, verbose,
            relative_tolerance);
      },
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::arg("program"), py::arg("matrix"),
      py::arg("max_iterations"), py::arg("absolute_tolerance"),
      py::arg("verbose"), py::arg("relative_tolerance") = 0.0f);
  m.def(
      "_make_double_cpu_fixed_sparse_bicgstab_solver",
      [](Program *program, SparseMatrix &matrix, int max_iterations,
         double absolute_tolerance, bool verbose,
         double relative_tolerance) {
        return std::make_unique<
            FixedSparseBiCGSTAB<Eigen::VectorXd, double>>(
            program, matrix, max_iterations, absolute_tolerance, verbose,
            relative_tolerance);
      },
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::arg("program"), py::arg("matrix"),
      py::arg("max_iterations"), py::arg("absolute_tolerance"),
      py::arg("verbose"), py::arg("relative_tolerance") = 0.0);
  m.def(
      "_make_float_cpu_experimental_bicgstab_solver",
      [](Program *program, LinearOperatorHandle &operator_handle,
         int max_iterations, float absolute_tolerance,
         float relative_tolerance) {
        TI_ERROR_IF(operator_handle.program() != program,
                    "BiCGSTAB operator belongs to a different Program.");
        return std::make_unique<
            FixedSparseBiCGSTAB<Eigen::VectorXf, float>>(
            program, operator_handle.binding(), max_iterations,
            absolute_tolerance, false, relative_tolerance);
      },
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::arg("program"), py::arg("operator"),
      py::arg("max_iterations"), py::arg("absolute_tolerance"),
      py::arg("relative_tolerance") = 0.0f);
  m.def(
      "_make_double_cpu_experimental_bicgstab_solver",
      [](Program *program, LinearOperatorHandle &operator_handle,
         int max_iterations, double absolute_tolerance,
         double relative_tolerance) {
        TI_ERROR_IF(operator_handle.program() != program,
                    "BiCGSTAB operator belongs to a different Program.");
        return std::make_unique<
            FixedSparseBiCGSTAB<Eigen::VectorXd, double>>(
            program, operator_handle.binding(), max_iterations,
            absolute_tolerance, false, relative_tolerance);
      },
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::arg("program"), py::arg("operator"),
      py::arg("max_iterations"), py::arg("absolute_tolerance"),
      py::arg("relative_tolerance") = 0.0);
  m.def(
      "_make_float_cpu_preconditioned_experimental_bicgstab_solver",
      [](Program *program, LinearOperatorHandle &operator_handle,
         LinearOperatorHandle &preconditioner,
         int max_iterations, float absolute_tolerance,
         float relative_tolerance) {
        TI_ERROR_IF(operator_handle.program() != program ||
                        preconditioner.program() != program,
                    "BiCGSTAB operator and preconditioner must belong to "
                    "the target Program.");
        return std::make_unique<
            FixedSparseBiCGSTAB<Eigen::VectorXf, float>>(
            program, operator_handle.binding(), preconditioner,
            max_iterations, absolute_tolerance, false,
            relative_tolerance);
      },
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::keep_alive<0, 3>(), py::arg("program"), py::arg("operator"),
      py::arg("preconditioner"), py::arg("max_iterations"),
      py::arg("absolute_tolerance"), py::arg("relative_tolerance") = 0.0f);
  m.def(
      "_make_double_cpu_preconditioned_experimental_bicgstab_solver",
      [](Program *program, LinearOperatorHandle &operator_handle,
         LinearOperatorHandle &preconditioner,
         int max_iterations, double absolute_tolerance,
         double relative_tolerance) {
        TI_ERROR_IF(operator_handle.program() != program ||
                        preconditioner.program() != program,
                    "BiCGSTAB operator and preconditioner must belong to "
                    "the target Program.");
        return std::make_unique<
            FixedSparseBiCGSTAB<Eigen::VectorXd, double>>(
            program, operator_handle.binding(), preconditioner,
            max_iterations, absolute_tolerance, false,
            relative_tolerance);
      },
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::keep_alive<0, 3>(), py::arg("program"), py::arg("operator"),
      py::arg("preconditioner"), py::arg("max_iterations"),
      py::arg("absolute_tolerance"), py::arg("relative_tolerance") = 0.0);

  py::class_<FixedSparseGMRES<Eigen::VectorXf, float>>(
      m, "FixedSparseGMRESf")
      .def("solve_ndarray",
           &FixedSparseGMRES<Eigen::VectorXf, float>::solve_ndarray)
      .def("_get_last_result",
           [sparse_solve_result_to_dict](
               const FixedSparseGMRES<Eigen::VectorXf, float> &solver) {
             return sparse_solve_result_to_dict(solver.get_last_result());
           })
      .def("_debug_runtime_stats",
           [sparse_solve_plan_stats_to_dict](
               const FixedSparseGMRES<Eigen::VectorXf, float> &solver) {
             return sparse_solve_plan_stats_to_dict(
                 solver.debug_runtime_statistics());
           });
  py::class_<FixedSparseGMRES<Eigen::VectorXd, double>>(
      m, "FixedSparseGMRESd")
      .def("solve_ndarray",
           &FixedSparseGMRES<Eigen::VectorXd, double>::solve_ndarray)
      .def("_get_last_result",
           [sparse_solve_result_to_dict](
               const FixedSparseGMRES<Eigen::VectorXd, double> &solver) {
             return sparse_solve_result_to_dict(solver.get_last_result());
           })
      .def("_debug_runtime_stats",
           [sparse_solve_plan_stats_to_dict](
               const FixedSparseGMRES<Eigen::VectorXd, double> &solver) {
             return sparse_solve_plan_stats_to_dict(
                 solver.debug_runtime_statistics());
           });
  m.def(
      "_make_float_cpu_experimental_gmres_solver",
      [](Program *program, LinearOperatorHandle &operator_handle,
         int max_iterations, int restart, float absolute_tolerance,
         float relative_tolerance) {
        TI_ERROR_IF(operator_handle.program() != program,
                    "GMRES operator belongs to a different Program.");
        return std::make_unique<
            FixedSparseGMRES<Eigen::VectorXf, float>>(
            program, operator_handle.binding(), max_iterations, restart,
            absolute_tolerance, false, relative_tolerance);
      },
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::arg("program"), py::arg("operator"),
      py::arg("max_iterations"), py::arg("restart"),
      py::arg("absolute_tolerance"), py::arg("relative_tolerance") = 0.0f);
  m.def(
      "_make_double_cpu_experimental_gmres_solver",
      [](Program *program, LinearOperatorHandle &operator_handle,
         int max_iterations, int restart, double absolute_tolerance,
         double relative_tolerance) {
        TI_ERROR_IF(operator_handle.program() != program,
                    "GMRES operator belongs to a different Program.");
        return std::make_unique<
            FixedSparseGMRES<Eigen::VectorXd, double>>(
            program, operator_handle.binding(), max_iterations, restart,
            absolute_tolerance, false, relative_tolerance);
      },
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::arg("program"), py::arg("operator"),
      py::arg("max_iterations"), py::arg("restart"),
      py::arg("absolute_tolerance"), py::arg("relative_tolerance") = 0.0);
  m.def(
      "_make_float_cpu_preconditioned_experimental_gmres_solver",
      [](Program *program, LinearOperatorHandle &operator_handle,
         LinearOperatorHandle &preconditioner,
         int max_iterations, int restart, float absolute_tolerance,
         float relative_tolerance) {
        TI_ERROR_IF(operator_handle.program() != program ||
                        preconditioner.program() != program,
                    "GMRES operator and preconditioner must belong to "
                    "the target Program.");
        return std::make_unique<
            FixedSparseGMRES<Eigen::VectorXf, float>>(
            program, operator_handle.binding(), preconditioner,
            max_iterations, restart, absolute_tolerance, false,
            relative_tolerance);
      },
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::keep_alive<0, 3>(), py::arg("program"), py::arg("operator"),
      py::arg("preconditioner"), py::arg("max_iterations"),
      py::arg("restart"), py::arg("absolute_tolerance"),
      py::arg("relative_tolerance") = 0.0f);
  m.def(
      "_make_double_cpu_preconditioned_experimental_gmres_solver",
      [](Program *program, LinearOperatorHandle &operator_handle,
         LinearOperatorHandle &preconditioner,
         int max_iterations, int restart, double absolute_tolerance,
         double relative_tolerance) {
        TI_ERROR_IF(operator_handle.program() != program ||
                        preconditioner.program() != program,
                    "GMRES operator and preconditioner must belong to "
                    "the target Program.");
        return std::make_unique<
            FixedSparseGMRES<Eigen::VectorXd, double>>(
            program, operator_handle.binding(), preconditioner,
            max_iterations, restart, absolute_tolerance, false,
            relative_tolerance);
      },
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::keep_alive<0, 3>(), py::arg("program"), py::arg("operator"),
      py::arg("preconditioner"), py::arg("max_iterations"),
      py::arg("restart"), py::arg("absolute_tolerance"),
      py::arg("relative_tolerance") = 0.0);
  m.def(
      "_make_float_cpu_variable_preconditioned_experimental_gmres_solver",
      [](Program *program, LinearOperatorHandle &operator_handle,
         const py::list &preconditioners, int max_iterations, int restart,
         float absolute_tolerance, float relative_tolerance) {
        std::vector<LinearOperatorHandle *> actions;
        actions.reserve(preconditioners.size());
        for (const auto &item : preconditioners) {
          auto *action =
              item.cast<LinearOperatorHandle *>();
          TI_ERROR_IF(!action || action->program() != program,
                      "FGMRES actions must belong to the target Program.");
          actions.push_back(action);
        }
        TI_ERROR_IF(operator_handle.program() != program,
                    "FGMRES operator belongs to a different Program.");
        return std::make_unique<
            FixedSparseGMRES<Eigen::VectorXf, float>>(
            program, operator_handle.binding(), actions, max_iterations,
            restart, absolute_tolerance, false, relative_tolerance);
      },
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::keep_alive<0, 3>(), py::arg("program"), py::arg("operator"),
      py::arg("preconditioners"), py::arg("max_iterations"),
      py::arg("restart"), py::arg("absolute_tolerance"),
      py::arg("relative_tolerance") = 0.0f);
  m.def(
      "_make_double_cpu_variable_preconditioned_experimental_gmres_solver",
      [](Program *program, LinearOperatorHandle &operator_handle,
         const py::list &preconditioners, int max_iterations, int restart,
         double absolute_tolerance, double relative_tolerance) {
        std::vector<LinearOperatorHandle *> actions;
        actions.reserve(preconditioners.size());
        for (const auto &item : preconditioners) {
          auto *action =
              item.cast<LinearOperatorHandle *>();
          TI_ERROR_IF(!action || action->program() != program,
                      "FGMRES actions must belong to the target Program.");
          actions.push_back(action);
        }
        TI_ERROR_IF(operator_handle.program() != program,
                    "FGMRES operator belongs to a different Program.");
        return std::make_unique<
            FixedSparseGMRES<Eigen::VectorXd, double>>(
            program, operator_handle.binding(), actions, max_iterations,
            restart, absolute_tolerance, false, relative_tolerance);
      },
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::keep_alive<0, 3>(), py::arg("program"), py::arg("operator"),
      py::arg("preconditioners"), py::arg("max_iterations"),
      py::arg("restart"), py::arg("absolute_tolerance"),
      py::arg("relative_tolerance") = 0.0);

  py::class_<OperatorMINRES<Eigen::VectorXf, float>>(m, "OperatorMINRESf")
      .def("solve_ndarray",
           &OperatorMINRES<Eigen::VectorXf, float>::solve_ndarray)
      .def("_get_last_result",
           [sparse_solve_result_to_dict](
               const OperatorMINRES<Eigen::VectorXf, float> &solver) {
             return sparse_solve_result_to_dict(solver.get_last_result());
           })
      .def("_debug_runtime_stats",
           [sparse_solve_plan_stats_to_dict](
               const OperatorMINRES<Eigen::VectorXf, float> &solver) {
             return sparse_solve_plan_stats_to_dict(
                 solver.debug_runtime_statistics());
           });
  py::class_<OperatorMINRES<Eigen::VectorXd, double>>(m, "OperatorMINRESd")
      .def("solve_ndarray",
           &OperatorMINRES<Eigen::VectorXd, double>::solve_ndarray)
      .def("_get_last_result",
           [sparse_solve_result_to_dict](
               const OperatorMINRES<Eigen::VectorXd, double> &solver) {
             return sparse_solve_result_to_dict(solver.get_last_result());
           })
      .def("_debug_runtime_stats",
           [sparse_solve_plan_stats_to_dict](
               const OperatorMINRES<Eigen::VectorXd, double> &solver) {
             return sparse_solve_plan_stats_to_dict(
                 solver.debug_runtime_statistics());
           });
  m.def(
      "_make_float_cpu_experimental_minres_solver",
      [](Program *program, LinearOperatorHandle &operator_handle,
         int max_iterations, float absolute_tolerance,
         float relative_tolerance, SparseMatrix *matrix,
         SparseJacobiPreconditionerPlan *jacobi,
         SparseBlockJacobiPreconditionerPlan *block_jacobi,
         LinearOperatorHandle *preconditioner) {
        TI_ERROR_IF(operator_handle.program() != program,
                    "MINRES operator belongs to a different Program.");
        return std::make_unique<OperatorMINRES<Eigen::VectorXf, float>>(
            program, operator_handle.binding(), max_iterations,
            absolute_tolerance, relative_tolerance, matrix, jacobi,
            block_jacobi, preconditioner);
      },
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::keep_alive<0, 6>(), py::keep_alive<0, 7>(), py::keep_alive<0, 8>(),
      py::keep_alive<0, 9>(), py::arg("program"), py::arg("operator"),
      py::arg("max_iterations"), py::arg("absolute_tolerance"),
      py::arg("relative_tolerance") = 0.0f, py::arg("matrix") = nullptr,
      py::arg("jacobi") = nullptr, py::arg("block_jacobi") = nullptr,
      py::arg("preconditioner") = nullptr);
  m.def(
      "_make_double_cpu_experimental_minres_solver",
      [](Program *program, LinearOperatorHandle &operator_handle,
         int max_iterations, double absolute_tolerance,
         double relative_tolerance, SparseMatrix *matrix,
         SparseJacobiPreconditionerPlan *jacobi,
         SparseBlockJacobiPreconditionerPlan *block_jacobi,
         LinearOperatorHandle *preconditioner) {
        TI_ERROR_IF(operator_handle.program() != program,
                    "MINRES operator belongs to a different Program.");
        return std::make_unique<OperatorMINRES<Eigen::VectorXd, double>>(
            program, operator_handle.binding(), max_iterations,
            absolute_tolerance, relative_tolerance, matrix, jacobi,
            block_jacobi, preconditioner);
      },
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::keep_alive<0, 6>(), py::keep_alive<0, 7>(), py::keep_alive<0, 8>(),
      py::keep_alive<0, 9>(), py::arg("program"), py::arg("operator"),
      py::arg("max_iterations"), py::arg("absolute_tolerance"),
      py::arg("relative_tolerance") = 0.0, py::arg("matrix") = nullptr,
      py::arg("jacobi") = nullptr, py::arg("block_jacobi") = nullptr,
      py::arg("preconditioner") = nullptr);

  py::class_<DeviceMINRES>(m, "DeviceMINRES")
      .def("solve", &DeviceMINRES::solve)
      .def(
          "_configure_execution_policy",
          [](DeviceMINRES &solver, const std::string &policy,
             int check_interval) {
            SparseSolveExecutionPolicy native_policy;
            if (policy == "host_each_iteration") {
              native_policy =
                  SparseSolveExecutionPolicy::host_each_iteration;
            } else if (policy == "host_check_every_k") {
              native_policy =
                  SparseSolveExecutionPolicy::host_check_every_k;
            } else if (policy == "fixed_budget_masked") {
              native_policy =
                  SparseSolveExecutionPolicy::fixed_budget_masked;
            } else {
              TI_ERROR("Unsupported device MINRES execution policy '{}'.",
                       policy);
            }
            solver.configure_execution_policy(native_policy,
                                              check_interval);
          },
          py::arg("policy"), py::arg("check_interval"))
      .def("is_success", &DeviceMINRES::is_success)
      .def("get_status", &DeviceMINRES::get_status)
      .def("get_iterations", &DeviceMINRES::get_iterations)
      .def("get_initial_residual_norm",
           &DeviceMINRES::get_initial_residual_norm)
      .def("get_residual_norm", &DeviceMINRES::get_residual_norm)
      .def("_get_last_result",
           [sparse_solve_result_to_dict](const DeviceMINRES &solver) {
             return sparse_solve_result_to_dict(solver.get_last_result());
           })
      .def("_debug_runtime_stats",
           [sparse_solve_plan_stats_to_dict](const DeviceMINRES &solver) {
             return sparse_solve_plan_stats_to_dict(
                 solver.debug_runtime_statistics());
           });
  m.def(
      "_make_device_experimental_minres_solver",
      [](Program *program, LinearOperatorHandle &operator_handle,
         int max_iterations, float absolute_tolerance,
         float relative_tolerance) {
        return make_device_minres_solver(
            program, operator_handle, nullptr, nullptr, nullptr, nullptr,
            max_iterations, absolute_tolerance, relative_tolerance);
      },
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::arg("program"), py::arg("operator"), py::arg("max_iterations"),
      py::arg("absolute_tolerance"), py::arg("relative_tolerance") = 0.0f);
  m.def(
      "_make_device_fixed_sparse_minres_solver",
      [](Program *program, LinearOperatorHandle &operator_handle,
         SparseMatrix &matrix, int max_iterations,
         float absolute_tolerance, float relative_tolerance) {
        return make_device_minres_solver(
            program, operator_handle, &matrix, nullptr, nullptr, nullptr,
            max_iterations, absolute_tolerance, relative_tolerance);
      },
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::keep_alive<0, 3>(), py::arg("program"), py::arg("operator"),
      py::arg("matrix"), py::arg("max_iterations"),
      py::arg("absolute_tolerance"), py::arg("relative_tolerance") = 0.0f);
  m.def(
      "_make_device_jacobi_minres_solver",
      [](Program *program, LinearOperatorHandle &operator_handle,
         SparseMatrix &matrix, SparseJacobiPreconditionerPlan &preconditioner,
         int max_iterations, float absolute_tolerance,
         float relative_tolerance) {
        return make_device_minres_solver(
            program, operator_handle, &matrix, &preconditioner, nullptr,
            nullptr, max_iterations, absolute_tolerance,
            relative_tolerance);
      },
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::keep_alive<0, 3>(), py::keep_alive<0, 4>(),
      py::arg("program"), py::arg("operator"), py::arg("matrix"),
      py::arg("preconditioner"), py::arg("max_iterations"),
      py::arg("absolute_tolerance"), py::arg("relative_tolerance") = 0.0f);
  m.def(
      "_make_device_block_jacobi_minres_solver",
      [](Program *program, LinearOperatorHandle &operator_handle,
         SparseMatrix &matrix,
         SparseBlockJacobiPreconditionerPlan &preconditioner,
         int max_iterations, float absolute_tolerance,
         float relative_tolerance) {
        return make_device_minres_solver(
            program, operator_handle, &matrix, nullptr, &preconditioner,
            nullptr, max_iterations, absolute_tolerance,
            relative_tolerance);
      },
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::keep_alive<0, 3>(), py::keep_alive<0, 4>(),
      py::arg("program"), py::arg("operator"), py::arg("matrix"),
      py::arg("preconditioner"), py::arg("max_iterations"),
      py::arg("absolute_tolerance"), py::arg("relative_tolerance") = 0.0f);
  m.def(
      "_make_device_operator_preconditioned_minres_solver",
      [](Program *program, LinearOperatorHandle &operator_handle,
         LinearOperatorHandle &preconditioner,
         int max_iterations, float absolute_tolerance,
         float relative_tolerance) {
        return make_device_minres_solver(
            program, operator_handle, nullptr, nullptr, nullptr,
            &preconditioner, max_iterations, absolute_tolerance,
            relative_tolerance);
      },
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::keep_alive<0, 3>(), py::arg("program"), py::arg("operator"),
      py::arg("preconditioner"), py::arg("max_iterations"),
      py::arg("absolute_tolerance"), py::arg("relative_tolerance") = 0.0f);

  py::class_<DeviceGMRES>(m, "DeviceGMRES")
      .def("solve", &DeviceGMRES::solve)
      .def(
          "_configure_execution_policy",
          [](DeviceGMRES &solver, const std::string &policy,
             int check_interval) {
            SparseSolveExecutionPolicy native_policy;
            if (policy == "host_check_every_k") {
              native_policy =
                  SparseSolveExecutionPolicy::host_check_every_k;
            } else if (policy == "fixed_budget_masked") {
              native_policy =
                  SparseSolveExecutionPolicy::fixed_budget_masked;
            } else {
              TI_ERROR("Unsupported device GMRES execution policy '{}'.",
                       policy);
            }
            solver.configure_execution_policy(native_policy,
                                              check_interval);
          },
          py::arg("policy"), py::arg("check_interval"))
      .def("is_success", &DeviceGMRES::is_success)
      .def("get_status", &DeviceGMRES::get_status)
      .def("get_iterations", &DeviceGMRES::get_iterations)
      .def("get_initial_residual_norm",
           &DeviceGMRES::get_initial_residual_norm)
      .def("get_residual_norm", &DeviceGMRES::get_residual_norm)
      .def("_get_last_result",
           [sparse_solve_result_to_dict](const DeviceGMRES &solver) {
             return sparse_solve_result_to_dict(solver.get_last_result());
           })
      .def("_debug_runtime_stats",
           [sparse_solve_plan_stats_to_dict](const DeviceGMRES &solver) {
             return sparse_solve_plan_stats_to_dict(
                 solver.debug_runtime_statistics());
           });
  m.def(
      "_make_device_experimental_gmres_solver",
      [](Program *program, LinearOperatorHandle &operator_handle,
         int max_iterations, int restart, float absolute_tolerance,
         float relative_tolerance) {
        return make_device_gmres_solver(
            program, operator_handle, nullptr, nullptr, max_iterations,
            restart, absolute_tolerance, relative_tolerance);
      },
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::arg("program"), py::arg("operator"), py::arg("max_iterations"),
      py::arg("restart"), py::arg("absolute_tolerance"),
      py::arg("relative_tolerance") = 0.0f);
  m.def(
      "_make_device_fixed_sparse_gmres_solver",
      [](Program *program, LinearOperatorHandle &operator_handle,
         SparseMatrix &matrix, int max_iterations, int restart,
         float absolute_tolerance, float relative_tolerance) {
        return make_device_gmres_solver(
            program, operator_handle, &matrix, nullptr, max_iterations,
            restart, absolute_tolerance, relative_tolerance);
      },
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::keep_alive<0, 3>(), py::arg("program"), py::arg("operator"),
      py::arg("matrix"), py::arg("max_iterations"), py::arg("restart"),
      py::arg("absolute_tolerance"),
      py::arg("relative_tolerance") = 0.0f);
  m.def(
      "_make_device_operator_preconditioned_gmres_solver",
      [](Program *program, LinearOperatorHandle &operator_handle,
         LinearOperatorHandle &preconditioner,
         int max_iterations, int restart, float absolute_tolerance,
         float relative_tolerance) {
        return make_device_gmres_solver(
            program, operator_handle, nullptr, &preconditioner,
            max_iterations, restart, absolute_tolerance,
            relative_tolerance);
      },
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::keep_alive<0, 3>(), py::arg("program"), py::arg("operator"),
      py::arg("preconditioner"), py::arg("max_iterations"),
      py::arg("restart"), py::arg("absolute_tolerance"),
      py::arg("relative_tolerance") = 0.0f);
  m.def(
      "_make_device_variable_preconditioned_gmres_solver",
      [](Program *program, LinearOperatorHandle &operator_handle,
         const py::list &preconditioners, int max_iterations, int restart,
         float absolute_tolerance, float relative_tolerance) {
        std::vector<LinearOperatorHandle *> actions;
        actions.reserve(preconditioners.size());
        for (const auto &item : preconditioners) {
          auto *action =
              item.cast<LinearOperatorHandle *>();
          TI_ERROR_IF(!action || action->program() != program,
                      "Device FGMRES actions must belong to the target "
                      "Program.");
          actions.push_back(action);
        }
        TI_ERROR_IF(operator_handle.program() != program,
                    "Device FGMRES operator belongs to a different "
                    "Program.");
        return make_device_fgmres_solver(
            program, operator_handle, std::move(actions), max_iterations,
            restart, absolute_tolerance, relative_tolerance);
      },
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::keep_alive<0, 3>(), py::arg("program"), py::arg("operator"),
      py::arg("preconditioners"), py::arg("max_iterations"),
      py::arg("restart"), py::arg("absolute_tolerance"),
      py::arg("relative_tolerance") = 0.0f);

  py::class_<DeviceBiCGSTAB>(m, "DeviceBiCGSTAB")
      .def("solve", &DeviceBiCGSTAB::solve)
      .def(
          "_configure_execution_policy",
          [](DeviceBiCGSTAB &solver, const std::string &policy,
             int check_interval) {
            SparseSolveExecutionPolicy native_policy;
            if (policy == "host_each_iteration") {
              native_policy =
                  SparseSolveExecutionPolicy::host_each_iteration;
            } else if (policy == "host_check_every_k") {
              native_policy =
                  SparseSolveExecutionPolicy::host_check_every_k;
            } else if (policy == "fixed_budget_masked") {
              native_policy =
                  SparseSolveExecutionPolicy::fixed_budget_masked;
            } else {
              TI_ERROR(
                  "Unsupported device BiCGSTAB execution policy '{}'.",
                  policy);
            }
            solver.configure_execution_policy(native_policy,
                                              check_interval);
          },
          py::arg("policy"), py::arg("check_interval"))
      .def("is_success", &DeviceBiCGSTAB::is_success)
      .def("get_status", &DeviceBiCGSTAB::get_status)
      .def("get_iterations", &DeviceBiCGSTAB::get_iterations)
      .def("get_initial_residual_norm",
           &DeviceBiCGSTAB::get_initial_residual_norm)
      .def("get_residual_norm", &DeviceBiCGSTAB::get_residual_norm)
      .def("_get_last_result",
           [sparse_solve_result_to_dict](const DeviceBiCGSTAB &solver) {
             return sparse_solve_result_to_dict(solver.get_last_result());
           })
      .def("_debug_runtime_stats",
           [sparse_solve_plan_stats_to_dict](const DeviceBiCGSTAB &solver) {
             return sparse_solve_plan_stats_to_dict(
                 solver.debug_runtime_statistics());
           });
  m.def(
      "_make_device_experimental_bicgstab_solver",
      [](Program *program, LinearOperatorHandle &operator_handle,
         int max_iterations, float absolute_tolerance,
         float relative_tolerance) {
        return make_device_bicgstab_solver(
            program, operator_handle, nullptr, nullptr, max_iterations,
            absolute_tolerance, relative_tolerance);
      },
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::arg("program"), py::arg("operator"), py::arg("max_iterations"),
      py::arg("absolute_tolerance"), py::arg("relative_tolerance") = 0.0f);
  m.def(
      "_make_device_fixed_sparse_bicgstab_solver",
      [](Program *program, LinearOperatorHandle &operator_handle,
         SparseMatrix &matrix, int max_iterations,
         float absolute_tolerance, float relative_tolerance) {
        return make_device_bicgstab_solver(
            program, operator_handle, &matrix, nullptr, max_iterations,
            absolute_tolerance, relative_tolerance);
      },
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::keep_alive<0, 3>(), py::arg("program"), py::arg("operator"),
      py::arg("matrix"), py::arg("max_iterations"),
      py::arg("absolute_tolerance"), py::arg("relative_tolerance") = 0.0f);
  m.def(
      "_make_device_operator_preconditioned_bicgstab_solver",
      [](Program *program, LinearOperatorHandle &operator_handle,
         LinearOperatorHandle &preconditioner,
         int max_iterations, float absolute_tolerance,
         float relative_tolerance) {
        return make_device_bicgstab_solver(
            program, operator_handle, nullptr, &preconditioner,
            max_iterations, absolute_tolerance, relative_tolerance);
      },
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::keep_alive<0, 3>(), py::arg("program"), py::arg("operator"),
      py::arg("preconditioner"), py::arg("max_iterations"),
      py::arg("absolute_tolerance"), py::arg("relative_tolerance") = 0.0f);

  py::class_<SparseMINRES<Eigen::VectorXf, float>>(m, "SparseMINRESf")
      .def("solve", &SparseMINRES<Eigen::VectorXf, float>::solve)
      .def("set_x", &SparseMINRES<Eigen::VectorXf, float>::set_x)
      .def("reset_x", &SparseMINRES<Eigen::VectorXf, float>::reset_x)
      .def("get_x", &SparseMINRES<Eigen::VectorXf, float>::get_x)
      .def("set_x_ndarray",
           &SparseMINRES<Eigen::VectorXf, float>::set_x_ndarray)
      .def("set_b", &SparseMINRES<Eigen::VectorXf, float>::set_b)
      .def("set_b_ndarray",
           &SparseMINRES<Eigen::VectorXf, float>::set_b_ndarray)
      .def("is_success", &SparseMINRES<Eigen::VectorXf, float>::is_success)
      .def("get_status", &SparseMINRES<Eigen::VectorXf, float>::get_status)
      .def("get_iterations",
           &SparseMINRES<Eigen::VectorXf, float>::get_iterations)
      .def("get_initial_residual_norm",
           &SparseMINRES<Eigen::VectorXf,
                         float>::get_initial_residual_norm)
      .def("get_residual_norm",
           &SparseMINRES<Eigen::VectorXf, float>::get_residual_norm)
      .def("_get_last_result",
           [sparse_solve_result_to_dict](
               const SparseMINRES<Eigen::VectorXf, float> &solver) {
             return sparse_solve_result_to_dict(solver.get_last_result());
           })
      .def("_debug_runtime_stats",
           [sparse_solve_plan_stats_to_dict](
               const SparseMINRES<Eigen::VectorXf, float> &solver) {
             return sparse_solve_plan_stats_to_dict(
                 solver.debug_runtime_statistics());
           });
  py::class_<SparseMINRES<Eigen::VectorXd, double>>(m, "SparseMINRESd")
      .def("solve", &SparseMINRES<Eigen::VectorXd, double>::solve)
      .def("set_x", &SparseMINRES<Eigen::VectorXd, double>::set_x)
      .def("reset_x", &SparseMINRES<Eigen::VectorXd, double>::reset_x)
      .def("get_x", &SparseMINRES<Eigen::VectorXd, double>::get_x)
      .def("set_x_ndarray",
           &SparseMINRES<Eigen::VectorXd, double>::set_x_ndarray)
      .def("set_b", &SparseMINRES<Eigen::VectorXd, double>::set_b)
      .def("set_b_ndarray",
           &SparseMINRES<Eigen::VectorXd, double>::set_b_ndarray)
      .def("is_success", &SparseMINRES<Eigen::VectorXd, double>::is_success)
      .def("get_status", &SparseMINRES<Eigen::VectorXd, double>::get_status)
      .def("get_iterations",
           &SparseMINRES<Eigen::VectorXd, double>::get_iterations)
      .def("get_initial_residual_norm",
           &SparseMINRES<Eigen::VectorXd,
                         double>::get_initial_residual_norm)
      .def("get_residual_norm",
           &SparseMINRES<Eigen::VectorXd, double>::get_residual_norm)
      .def("_get_last_result",
           [sparse_solve_result_to_dict](
               const SparseMINRES<Eigen::VectorXd, double> &solver) {
             return sparse_solve_result_to_dict(solver.get_last_result());
           })
      .def("_debug_runtime_stats",
           [sparse_solve_plan_stats_to_dict](
               const SparseMINRES<Eigen::VectorXd, double> &solver) {
             return sparse_solve_plan_stats_to_dict(
                 solver.debug_runtime_statistics());
           });
  m.def(
      "make_float_sparse_minres_solver",
      [](SparseMatrix &matrix, int max_iterations,
         float absolute_tolerance, bool verbose,
         float relative_tolerance) {
        return std::make_unique<SparseMINRES<Eigen::VectorXf, float>>(
            matrix, max_iterations, absolute_tolerance, verbose,
            relative_tolerance);
      },
      py::arg("matrix"), py::arg("max_iterations"),
      py::arg("absolute_tolerance"), py::arg("verbose"),
      py::arg("relative_tolerance") = 0.0f);
  m.def(
      "make_double_sparse_minres_solver",
      [](SparseMatrix &matrix, int max_iterations,
         double absolute_tolerance, bool verbose,
         double relative_tolerance) {
        return std::make_unique<SparseMINRES<Eigen::VectorXd, double>>(
            matrix, max_iterations, absolute_tolerance, verbose,
            relative_tolerance);
      },
      py::arg("matrix"), py::arg("max_iterations"),
      py::arg("absolute_tolerance"), py::arg("verbose"),
      py::arg("relative_tolerance") = 0.0);
  m.def(
      "_make_float_cpu_fixed_sparse_minres_solver",
      [](Program *program, SparseMatrix &matrix, int max_iterations,
         float absolute_tolerance, bool verbose,
         float relative_tolerance) {
        return std::make_unique<SparseMINRES<Eigen::VectorXf, float>>(
            program, matrix, max_iterations, absolute_tolerance, verbose,
            relative_tolerance);
      },
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::arg("program"), py::arg("matrix"),
      py::arg("max_iterations"), py::arg("absolute_tolerance"),
      py::arg("verbose"), py::arg("relative_tolerance") = 0.0f);
  m.def(
      "_make_double_cpu_fixed_sparse_minres_solver",
      [](Program *program, SparseMatrix &matrix, int max_iterations,
         double absolute_tolerance, bool verbose,
         double relative_tolerance) {
        return std::make_unique<SparseMINRES<Eigen::VectorXd, double>>(
            program, matrix, max_iterations, absolute_tolerance, verbose,
            relative_tolerance);
      },
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::arg("program"), py::arg("matrix"),
      py::arg("max_iterations"), py::arg("absolute_tolerance"),
      py::arg("verbose"), py::arg("relative_tolerance") = 0.0);

  py::class_<CUCG>(m, "CUCG")
      .def("solve", &CUCG::solve)
      .def(
          "_configure_execution_policy",
          [](CUCG &cg, const std::string &policy, int check_interval,
             bool require_native) {
            SparseSolveExecutionPolicy native_policy;
            if (policy == "host_each_iteration") {
              native_policy =
                  SparseSolveExecutionPolicy::host_each_iteration;
            } else if (policy == "host_check_every_k") {
              native_policy =
                  SparseSolveExecutionPolicy::host_check_every_k;
            } else if (policy == "bounded_convergent") {
              native_policy = SparseSolveExecutionPolicy::bounded_convergent;
            } else if (policy == "device_convergent") {
              native_policy = SparseSolveExecutionPolicy::device_convergent;
            } else {
              TI_ERROR("Unsupported CUDA CG execution policy '{}'.",
                       policy);
            }
            cg.configure_execution_policy(native_policy, check_interval,
                                          require_native);
          },
          py::arg("policy"), py::arg("check_interval"),
          py::arg("require_native") = false)
      .def("is_success", &CUCG::is_success)
      .def("get_status", &CUCG::get_status)
      .def("get_iterations", &CUCG::get_iterations)
      .def("get_initial_residual_norm", &CUCG::get_initial_residual_norm)
      .def("get_residual_norm", &CUCG::get_residual_norm)
      .def("_get_last_result", [sparse_solve_result_to_dict](const CUCG &cg) {
        return sparse_solve_result_to_dict(cg.get_last_result());
      })
      .def("_debug_runtime_stats", [sparse_solve_plan_stats_to_dict](
                                         const CUCG &cg) {
        return sparse_solve_plan_stats_to_dict(
            cg.debug_runtime_statistics());
      });
  m.def(
      "make_cucg_solver",
      [](SparseMatrix &matrix, int max_iterations,
         float absolute_tolerance, bool verbose,
         float relative_tolerance) {
        return make_cucg_solver(matrix, max_iterations,
                                absolute_tolerance, verbose,
                                relative_tolerance);
      },
      py::arg("matrix"), py::arg("max_iterations"),
      py::arg("absolute_tolerance"), py::arg("verbose"),
      py::arg("relative_tolerance") = 0.0f);
  m.def(
      "_make_cuda_jacobi_pcg_solver",
      [](Program *program, SparseMatrix &matrix,
         SparseJacobiPreconditionerPlan &preconditioner,
         int max_iterations, float absolute_tolerance, bool verbose,
         float relative_tolerance) {
        return make_cuda_jacobi_pcg_solver(
            program, matrix, preconditioner, max_iterations,
            absolute_tolerance, verbose, relative_tolerance);
      },
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::keep_alive<0, 3>(), py::arg("program"), py::arg("matrix"),
      py::arg("preconditioner"), py::arg("max_iterations"),
      py::arg("absolute_tolerance"), py::arg("verbose"),
      py::arg("relative_tolerance") = 0.0f);
  m.def(
      "_make_cuda_block_jacobi_pcg_solver",
      [](Program *program, SparseMatrix &matrix,
         SparseBlockJacobiPreconditionerPlan &preconditioner,
         int max_iterations, float absolute_tolerance, bool verbose,
         float relative_tolerance) {
        return make_cuda_block_jacobi_pcg_solver(
            program, matrix, preconditioner, max_iterations,
            absolute_tolerance, verbose, relative_tolerance);
      },
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::keep_alive<0, 3>(), py::arg("program"), py::arg("matrix"),
      py::arg("preconditioner"), py::arg("max_iterations"),
      py::arg("absolute_tolerance"), py::arg("verbose"),
      py::arg("relative_tolerance") = 0.0f);
  m.def(
      "_make_cuda_compiled_kernel_cg_solver",
      make_cuda_compiled_kernel_cg_solver,
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::arg("program"), py::arg("matrix"),
      py::arg("max_iterations"), py::arg("absolute_tolerance"),
      py::arg("verbose"), py::arg("relative_tolerance") = 0.0f);
  m.def(
      "_make_cuda_compiled_graph_cg_solver",
      make_cuda_compiled_graph_cg_solver,
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::arg("program"), py::arg("matrix"),
      py::arg("max_iterations"), py::arg("absolute_tolerance"),
      py::arg("verbose"), py::arg("relative_tolerance") = 0.0f);
  m.def(
      "_make_cuda_compiled_kernel_pcg_solver",
      make_cuda_compiled_kernel_pcg_solver,
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::keep_alive<0, 3>(), py::arg("program"), py::arg("matrix"),
      py::arg("preconditioner"), py::arg("max_iterations"),
      py::arg("absolute_tolerance"), py::arg("verbose"),
      py::arg("relative_tolerance") = 0.0f);
  m.def(
      "_make_cuda_experimental_pcg_solver",
      make_cuda_experimental_pcg_solver,
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::keep_alive<0, 3>(), py::arg("program"), py::arg("matrix"),
      py::arg("preconditioner"), py::arg("max_iterations"),
      py::arg("absolute_tolerance"), py::arg("verbose"),
      py::arg("relative_tolerance") = 0.0f);

  py::class_<CpuSparseCGPlan>(m, "CpuSparseCGPlan")
      .def("solve", &CpuSparseCGPlan::solve)
      .def("is_success", &CpuSparseCGPlan::is_success)
      .def("get_status", &CpuSparseCGPlan::get_status)
      .def("get_iterations", &CpuSparseCGPlan::get_iterations)
      .def("get_initial_residual_norm",
           &CpuSparseCGPlan::get_initial_residual_norm)
      .def("get_residual_norm", &CpuSparseCGPlan::get_residual_norm)
      .def("_get_last_result",
           [sparse_solve_result_to_dict](const CpuSparseCGPlan &plan) {
             return sparse_solve_result_to_dict(plan.get_last_result());
           })
      .def("_debug_runtime_stats",
           [sparse_solve_plan_stats_to_dict](const CpuSparseCGPlan &plan) {
             return sparse_solve_plan_stats_to_dict(
                 plan.debug_runtime_statistics());
           });
  m.attr("CpuBsrCGPlan") = m.attr("CpuSparseCGPlan");
  m.def(
      "_make_cpu_operator_cg_solver",
      [](Program *program, SparseMatrix &matrix, int max_iterations,
         double absolute_tolerance, double relative_tolerance) {
        return make_cpu_operator_cg_solver(
            program, matrix, max_iterations, absolute_tolerance,
            relative_tolerance);
      },
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::arg("program"), py::arg("matrix"),
      py::arg("max_iterations"), py::arg("absolute_tolerance"),
      py::arg("relative_tolerance") = 0.0);
  m.def(
      "_make_cpu_experimental_cg_solver",
      make_cpu_experimental_cg_solver,
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::arg("program"), py::arg("operator"),
      py::arg("max_iterations"), py::arg("absolute_tolerance"),
      py::arg("relative_tolerance") = 0.0);
  m.def(
      "_make_cpu_experimental_pcg_solver",
      make_cpu_experimental_pcg_solver,
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::keep_alive<0, 3>(), py::arg("program"), py::arg("operator"),
      py::arg("preconditioner"), py::arg("max_iterations"),
      py::arg("absolute_tolerance"),
      py::arg("relative_tolerance") = 0.0);
  m.def(
      "_make_cpu_jacobi_pcg_solver",
      [](Program *program, SparseMatrix &matrix,
         SparseJacobiPreconditionerPlan &preconditioner,
         int max_iterations, double absolute_tolerance,
         double relative_tolerance) {
        return make_cpu_jacobi_pcg_solver(
            program, matrix, preconditioner, max_iterations,
            absolute_tolerance, relative_tolerance);
      },
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::keep_alive<0, 3>(), py::arg("program"), py::arg("matrix"),
      py::arg("preconditioner"), py::arg("max_iterations"),
      py::arg("absolute_tolerance"),
      py::arg("relative_tolerance") = 0.0);
  m.def(
      "_make_cpu_block_jacobi_pcg_solver",
      [](Program *program, SparseMatrix &matrix,
         SparseBlockJacobiPreconditionerPlan &preconditioner,
         int max_iterations, double absolute_tolerance,
         double relative_tolerance) {
        return make_cpu_block_jacobi_pcg_solver(
            program, matrix, preconditioner, max_iterations,
            absolute_tolerance, relative_tolerance);
      },
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::keep_alive<0, 3>(), py::arg("program"), py::arg("matrix"),
      py::arg("preconditioner"), py::arg("max_iterations"),
      py::arg("absolute_tolerance"),
      py::arg("relative_tolerance") = 0.0);
  m.def(
      "_make_cpu_compiled_kernel_pcg_solver",
      make_cpu_compiled_kernel_pcg_solver,
      py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
      py::keep_alive<0, 3>(), py::arg("program"), py::arg("matrix"),
      py::arg("preconditioner"), py::arg("max_iterations"),
      py::arg("absolute_tolerance"),
      py::arg("relative_tolerance") = 0.0);

  py::class_<VulkanCGIterationPlan>(m, "VulkanCGIterationPlan")
      .def("solve", &VulkanCGIterationPlan::solve)
      .def(
          "_configure_execution_policy",
          [](VulkanCGIterationPlan &cg, const std::string &policy,
             int check_interval) {
            SparseSolveExecutionPolicy native_policy;
            if (policy == "host_check_every_k") {
              native_policy =
                  SparseSolveExecutionPolicy::host_check_every_k;
            } else if (policy == "bounded_convergent") {
              native_policy = SparseSolveExecutionPolicy::bounded_convergent;
            } else if (policy == "fixed_budget_masked") {
              native_policy =
                  SparseSolveExecutionPolicy::fixed_budget_masked;
            } else {
              TI_ERROR("Unsupported Vulkan CG execution policy '{}'.",
                       policy);
            }
            cg.configure_execution_policy(native_policy, check_interval);
          },
          py::arg("policy"), py::arg("check_interval"))
      .def("is_success", &VulkanCGIterationPlan::is_success)
      .def("get_iterations",
           &VulkanCGIterationPlan::get_iterations)
      .def("get_initial_residual_norm",
           &VulkanCGIterationPlan::get_initial_residual_norm)
      .def("get_residual_norm",
           &VulkanCGIterationPlan::get_residual_norm)
      .def("get_status", &VulkanCGIterationPlan::get_status)
      .def("_get_last_result", [sparse_solve_result_to_dict](
                                    const VulkanCGIterationPlan &plan) {
        return sparse_solve_result_to_dict(plan.get_last_result());
      })
      .def("_debug_runtime_stats",
           [sparse_solve_plan_stats_to_dict](
               const VulkanCGIterationPlan &plan) {
             return sparse_solve_plan_stats_to_dict(
                 plan.debug_runtime_statistics());
           });
  m.def("_make_vulkan_cg_iteration_plan",
        make_vulkan_cg_iteration_plan);
  m.def("_make_vulkan_cg_convergence_plan",
        make_vulkan_cg_convergence_plan, py::keep_alive<0, 1>(),
        py::keep_alive<0, 2>(), py::arg("program"), py::arg("matrix"),
        py::arg("max_iterations"), py::arg("absolute_tolerance"),
        py::arg("relative_tolerance") = 0.0f);
  m.def("_make_vulkan_jacobi_pcg_convergence_plan",
        make_vulkan_jacobi_pcg_convergence_plan,
        py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
        py::keep_alive<0, 3>(), py::arg("program"), py::arg("matrix"),
        py::arg("preconditioner"), py::arg("max_iterations"),
        py::arg("absolute_tolerance"),
        py::arg("relative_tolerance") = 0.0f);
  m.def("_make_vulkan_block_jacobi_pcg_convergence_plan",
        make_vulkan_block_jacobi_pcg_convergence_plan,
        py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
        py::keep_alive<0, 3>(), py::arg("program"), py::arg("matrix"),
        py::arg("preconditioner"), py::arg("max_iterations"),
        py::arg("absolute_tolerance"),
        py::arg("relative_tolerance") = 0.0f);
  m.def("_make_vulkan_compiled_kernel_cg_convergence_plan",
        make_vulkan_compiled_kernel_cg_convergence_plan,
        py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
        py::arg("program"), py::arg("matrix"),
        py::arg("max_iterations"), py::arg("absolute_tolerance"),
        py::arg("relative_tolerance") = 0.0f);
  m.def("_make_vulkan_compiled_graph_cg_convergence_plan",
        make_vulkan_compiled_graph_cg_convergence_plan,
        py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
        py::arg("program"), py::arg("matrix"),
        py::arg("max_iterations"), py::arg("absolute_tolerance"),
        py::arg("relative_tolerance") = 0.0f);
  m.def("_make_vulkan_compiled_kernel_pcg_convergence_plan",
        make_vulkan_compiled_kernel_pcg_convergence_plan,
        py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
        py::keep_alive<0, 3>(), py::arg("program"), py::arg("matrix"),
        py::arg("preconditioner"), py::arg("max_iterations"),
        py::arg("absolute_tolerance"),
        py::arg("relative_tolerance") = 0.0f);
  m.def("_make_vulkan_experimental_pcg_convergence_plan",
        make_vulkan_experimental_pcg_convergence_plan,
        py::keep_alive<0, 1>(), py::keep_alive<0, 2>(),
        py::keep_alive<0, 3>(), py::arg("program"), py::arg("matrix"),
        py::arg("preconditioner"), py::arg("max_iterations"),
        py::arg("absolute_tolerance"),
        py::arg("relative_tolerance") = 0.0f);
}

}  // namespace taichi::lang_bindings
