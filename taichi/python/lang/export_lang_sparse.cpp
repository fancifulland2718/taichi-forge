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
#include "taichi/python/lang/export_lang_tracking.h"

namespace taichi::lang_bindings {
using namespace taichi::lang;

void bind_program_sparse(ProgramBinding &program) {
  program
       .def("create_sparse_matrix",
           [](Program *program, int n, int m, DataType dtype,
              std::string storage_format) {
             TI_ERROR_IF(!arch_is_cpu(program->compile_config().arch) &&
                             !arch_is_cuda(program->compile_config().arch),
                         "SparseMatrix only supports CPU and CUDA for now.");
             if (arch_is_cpu(program->compile_config().arch))
               return make_sparse_matrix(n, m, dtype, storage_format);
              else
                return make_cu_sparse_matrix(n, m, dtype);
            })
      .def("_create_bsr_pattern",
           [](Program *program, int block_rows, int block_cols, int block_size,
              const Ndarray &row_offsets, const Ndarray &column_indices) {
             return std::make_shared<SparseBsrPattern>(
                 program, block_rows, block_cols, block_size, row_offsets,
                 column_indices);
           },
           py::keep_alive<0, 1>())
      .def("_create_csr_pattern",
           [](Program *program, int rows, int cols,
              const Ndarray &row_offsets, const Ndarray &column_indices) {
             return std::make_shared<SparseCsrPattern>(
                 program, rows, cols, row_offsets, column_indices);
           },
           py::keep_alive<0, 1>())
      .def("_create_compiled_kernel_linear_operator",
           [](Program *program, Kernel &kernel, int size,
              std::uint64_t topology_version,
              std::uint64_t numeric_version,
              const Ndarray &operator_data) -> std::unique_ptr<SparseMatrix> {
             return std::make_unique<CompiledKernelLinearOperator>(
                 program, kernel, size, topology_version, numeric_version,
                 operator_data);
           },
           py::keep_alive<0, 1>())
      .def("_create_compiled_kernel_linear_operator_with_numeric_data",
           [](Program *program, Kernel &kernel, int size,
              std::uint64_t topology_version,
              std::uint64_t numeric_version,
              const Ndarray &topology_data,
              const Ndarray &numeric_data) -> std::unique_ptr<SparseMatrix> {
             return std::make_unique<CompiledKernelLinearOperator>(
                 program, kernel, size, topology_version, numeric_version,
                 topology_data, numeric_data);
            },
            py::keep_alive<0, 1>())
      .def("_create_compiled_graph_linear_operator",
           [](Program *program, const aot::CompiledGraph &graph, int size,
              std::uint64_t topology_version,
              std::uint64_t numeric_version, const py::dict &fixed_i32_args,
              const py::dict &topology_args, const py::dict &numeric_args,
              const py::dict &workspace_args,
              const py::dict &state_args) -> std::unique_ptr<SparseMatrix> {
             CompiledGraphLinearOperator::FixedI32Arguments fixed_i32;
             for (const auto &item : fixed_i32_args) {
               fixed_i32.emplace(py::cast<std::string>(item.first),
                                 py::cast<std::int32_t>(item.second));
             }
             auto parse_ndarrays = [](const py::dict &arguments) {
               CompiledGraphLinearOperator::NdarrayArguments result;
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
                   py::cast<const storage::DenseStorageDescriptor &>(
                       item.second);
               const auto source_kind = descriptor.source_kind();
               const auto &owner = descriptor.owner();
               TI_ERROR_IF(
                   (source_kind !=
                        storage::StorageSourceKind::kDenseScalarField &&
                    source_kind !=
                        storage::StorageSourceKind::kDensePackedField) ||
                       owner.kind !=
                           storage::StorageOwnerKind::kSNodePayload ||
                       storage::validate_storage_owner(*program, descriptor) !=
                           storage::StorageFailureReason::kNone,
                   "Compiled-Graph fixed Field state '{}' must be a live "
                   "root-dense scalar, vector, or matrix Field owned by the "
                   "same Program.",
                   name);
               state_dependencies.push_back(owner.tree);
             }
             return std::make_unique<CompiledGraphLinearOperator>(
                 program, graph, size, topology_version, numeric_version,
                 std::move(fixed_i32), parse_ndarrays(topology_args),
                 parse_ndarrays(numeric_args),
                 parse_ndarrays(workspace_args),
                 std::move(state_dependencies));
           },
           py::keep_alive<0, 1>(), py::arg("graph"), py::arg("size"),
           py::arg("topology_version"), py::arg("numeric_version"),
           py::arg("fixed_i32_args"), py::arg("topology_args"),
           py::arg("numeric_args"), py::arg("workspace_args"),
           py::arg("state_args") = py::dict())
      .def("_create_csr_matrix_from_pattern",
           [](Program *program, std::shared_ptr<SparseCsrPattern> pattern,
              const Ndarray &values) -> std::unique_ptr<SparseMatrix> {
             TI_ERROR_IF(!pattern || pattern->program() != program,
                         "Internal CSR operator construction requires a "
                         "pattern owned by the same Program.");
             if (arch_is_cpu(program->compile_config().arch)) {
               return std::make_unique<CpuSparseCsrMatrix>(
                   std::move(pattern), values);
             }
             if (arch_is_cuda(program->compile_config().arch)) {
               return std::make_unique<CuSparseMatrix>(
                   std::move(pattern), values);
             }
             if (program->compile_config().arch == Arch::vulkan) {
               return std::make_unique<VulkanSparseMatrix>(
                   std::move(pattern), values);
             }
             TI_ERROR(
                 "Internal CSR operators support CPU, CUDA, and Vulkan "
                 "backends, got {}.",
                 arch_name(program->compile_config().arch));
           },
           py::keep_alive<0, 1>())
      .def("_create_bsr_matrix_from_pattern",
           [](Program *program, std::shared_ptr<SparseBsrPattern> pattern,
              const Ndarray &values) -> std::unique_ptr<SparseMatrix> {
             TI_ERROR_IF(!pattern || pattern->program() != program,
                         "Internal BSR operator construction requires a "
                         "pattern owned by the same Program.");
             if (arch_is_cpu(program->compile_config().arch)) {
               return std::make_unique<CpuSparseBsrMatrix>(
                   std::move(pattern), values);
             }
             if (arch_is_cuda(program->compile_config().arch)) {
               return std::make_unique<CuSparseBsrMatrix>(
                   std::move(pattern), values);
             }
             if (program->compile_config().arch == Arch::vulkan) {
               return std::make_unique<VulkanSparseBsrMatrix>(
                   std::move(pattern), values);
             }
             TI_ERROR(
                 "Internal BSR operators support CPU, CUDA, and Vulkan "
                 "backends, got {}.",
                 arch_name(program->compile_config().arch));
           },
           py::keep_alive<0, 1>())
      .def("_create_cpu_bsr_matrix",
           [](Program *program, int block_rows, int block_cols, int block_size,
              const Ndarray &row_offsets, const Ndarray &column_indices,
              const Ndarray &values) {
             TI_ERROR_IF(!arch_is_cpu(program->compile_config().arch),
                         "Internal CPU BSR matrices require a CPU backend.");
             return std::make_unique<CpuSparseBsrMatrix>(
                 program, block_rows, block_cols, block_size, row_offsets,
                 column_indices, values);
           },
           py::keep_alive<0, 1>())
      .def("_create_cuda_bsr_matrix",
           [](Program *program, int block_rows, int block_cols, int block_size,
              const Ndarray &row_offsets, const Ndarray &column_indices,
              const Ndarray &values) {
             TI_ERROR_IF(!arch_is_cuda(program->compile_config().arch),
                         "Internal BSR matrices require the CUDA backend.");
             return std::make_unique<CuSparseBsrMatrix>(
                 program, block_rows, block_cols, block_size, row_offsets,
                 column_indices, values);
           },
           py::keep_alive<0, 1>())
      .def("_create_vulkan_csr_matrix",
           [](Program *program, int rows, int cols, const Ndarray &row_offsets,
              const Ndarray &column_indices, const Ndarray &values) {
             TI_ERROR_IF(program->compile_config().arch != Arch::vulkan,
                         "Internal Vulkan CSR matrices require the Vulkan "
                         "backend.");
             return std::make_unique<VulkanSparseMatrix>(
                 program, rows, cols, row_offsets, column_indices, values);
           },
           py::keep_alive<0, 1>())
      .def("_create_vulkan_bsr_matrix",
           [](Program *program, int block_rows, int block_cols, int block_size,
              const Ndarray &row_offsets, const Ndarray &column_indices,
              const Ndarray &values) {
             TI_ERROR_IF(program->compile_config().arch != Arch::vulkan,
                         "Internal Vulkan BSR matrices require the Vulkan "
                         "backend.");
             return std::make_unique<VulkanSparseBsrMatrix>(
                 program, block_rows, block_cols, block_size, row_offsets,
                 column_indices, values);
           },
           py::keep_alive<0, 1>())
      .def("_vulkan_sparse_assembly_available",
           &Program::vulkan_sparse_assembly_available)
      .def("_cuda_sparse_assembly_available",
           &Program::cuda_sparse_assembly_available)
      .def("_vulkan_sparse_axpy",
           tracked_native_program_method(&Program::vulkan_sparse_axpy),
           py::arg("x"), py::arg("y"), py::arg("n"),
           py::arg("alpha"))
      .def("_vulkan_sparse_dot",
           tracked_native_program_method(&Program::vulkan_sparse_dot),
           py::arg("x"), py::arg("y"), py::arg("output"),
           py::arg("n"))
      .def("_vulkan_sparse_norm",
           tracked_native_program_method(&Program::vulkan_sparse_norm),
           py::arg("x"), py::arg("output"), py::arg("n"))
      .def("_vulkan_sparse_scalar_divide",
           tracked_native_program_method(
               &Program::vulkan_sparse_scalar_divide),
           py::arg("numerator"), py::arg("denominator"),
           py::arg("quotient"), py::arg("status"))
      .def("_vulkan_sparse_cg_update",
           tracked_native_program_method(&Program::vulkan_sparse_cg_update),
           py::arg("direction"), py::arg("applied_direction"),
           py::arg("alpha"), py::arg("solution"),
           py::arg("residual"), py::arg("n"))
      .def("_vulkan_sparse_cg_direction",
           tracked_native_program_method(
               &Program::vulkan_sparse_cg_direction),
           py::arg("residual"), py::arg("beta"),
           py::arg("direction"), py::arg("n"))
      .def("_vulkan_sparse_convergence",
           tracked_native_program_method(
               &Program::vulkan_sparse_convergence),
           py::arg("residual_squared"), py::arg("status"),
           py::arg("completed_iterations"),
           py::arg("rhs_squared"), py::arg("absolute_tolerance"),
           py::arg("relative_tolerance"), py::arg("iteration"))
      .def("_vulkan_sparse_algebra_clear_workspace",
           &Program::vulkan_sparse_algebra_clear_workspace)
      .def("_vulkan_sparse_algebra_workspace_bytes",
           &Program::vulkan_sparse_algebra_workspace_bytes)
      .def("make_sparse_matrix_from_ndarray",
           [](Program *program, SparseMatrix &sm, const Ndarray &ndarray) {
             TI_ERROR_IF(!arch_is_cpu(program->compile_config().arch) &&
                             !arch_is_cuda(program->compile_config().arch),
                         "SparseMatrix only supports CPU and CUDA for now.");
             return make_sparse_matrix_from_ndarray(program, sm, ndarray);
           });
}

void bind_sparse_matrices(py::module &m) {
  // Sparse Matrix
  py::class_<SparseMatrixBuilder>(m, "SparseMatrixBuilder")
      .def(py::init<int, int, int, DataType, const std::string &>(),
           py::arg("rows"), py::arg("cols"), py::arg("max_num_triplets"),
           py::arg("dt") = PrimitiveType::f32,
           py::arg("storage_format") = "col_major")
      .def("print_triplets_eigen", &SparseMatrixBuilder::print_triplets_eigen)
      .def("print_triplets_cuda", &SparseMatrixBuilder::print_triplets_cuda)
      .def("create_ndarray",
           [&](SparseMatrixBuilder *builder, Program *prog) {
             return builder->create_ndarray(prog);
           })
      .def("delete_ndarray",
           [&](SparseMatrixBuilder *builder, Program *prog) {
             return builder->delete_ndarray(prog);
           })
      .def("get_ndarray_data_ptr", &SparseMatrixBuilder::get_ndarray_data_ptr)
      .def("get_ndarray", &SparseMatrixBuilder::get_ndarray,
           py::return_value_policy::reference)
      .def("build", &SparseMatrixBuilder::build)
      .def("build_cuda", &SparseMatrixBuilder::build_cuda)
      .def("build_vulkan", &SparseMatrixBuilder::build_vulkan)
      .def("get_addr", [](SparseMatrixBuilder *mat) { return uint64(mat); });

  py::class_<SparsePattern, std::shared_ptr<SparsePattern>>(m,
                                                            "SparsePattern");
  auto sparse_pattern_runtime_stats =
      [](const SparsePattern &pattern) {
        const auto stats = pattern.debug_runtime_statistics();
        py::dict identity;
        identity["backend_family"] = stats.backend_family;
        identity["storage_format"] = stats.storage_format;
        identity["index_dtype"] = stats.index_dtype;
        identity["value_order"] = stats.value_order;
        identity["topology_fingerprint"] = stats.topology_fingerprint;
        identity["rows"] = stats.rows;
        identity["cols"] = stats.cols;
        identity["nnz"] = stats.nnz;
        identity["block_rows"] = stats.block_rows;
        identity["block_cols"] = stats.block_cols;
        identity["block_size"] = stats.block_size;
        identity["block_nnz"] = stats.block_nnz;
        identity["pattern_id"] = stats.pattern_id;
        identity["pattern_version"] = stats.pattern_version;

        py::dict lifecycle;
        lifecycle["immutable"] = stats.immutable;
        lifecycle["pattern_builds"] = stats.pattern_builds;
        lifecycle["operator_references"] = stats.operator_references;
        lifecycle["program_bound"] = true;

        py::dict resources;
        resources["pattern_reserved_bytes"] =
            stats.pattern_reserved_bytes;
        resources["ownership_scope"] =
            "shared_immutable_pattern_storage";
        resources["sum_once_across_operators"] = true;

        py::dict transfers;
        transfers["host_to_device_bytes"] = stats.host_to_device_bytes;
        transfers["device_to_host_bytes"] = stats.device_to_host_bytes;
        transfers["device_to_device_bytes"] =
            stats.device_to_device_bytes;
        transfers["scope"] = "pattern_creation_only";

        py::dict result;
        result["schema_version"] = 1;
        result["identity"] = std::move(identity);
        result["lifecycle"] = std::move(lifecycle);
        result["resources"] = std::move(resources);
        result["transfers"] = std::move(transfers);
        return result;
      };
  py::class_<SparseCsrPattern, SparsePattern,
             std::shared_ptr<SparseCsrPattern>>(m, "SparseCsrPattern")
      .def("_debug_runtime_stats", sparse_pattern_runtime_stats);
  py::class_<SparseBsrPattern, SparsePattern,
             std::shared_ptr<SparseBsrPattern>>(m, "SparseBsrPattern")
      .def("_debug_runtime_stats", sparse_pattern_runtime_stats);

  py::class_<CuSparseMatrix::SpmmPlanLease>(m, "_CudaSpmmPlanLease");
  py::class_<SparseMatrix>(m, "SparseMatrix")
      .def(py::init<>())
      .def(py::init<int, int, DataType>(), py::arg("rows"), py::arg("cols"),
           py::arg("dt") = PrimitiveType::f32)
      .def(py::init<SparseMatrix &>())
      .def("to_string", &SparseMatrix::to_string)
      .def("get_element", &SparseMatrix::get_element<float32>)
      .def("set_element", &SparseMatrix::set_element<float32>)
      .def("mmwrite", &SparseMatrix::mmwrite)
      .def("num_rows", &SparseMatrix::num_rows)
      .def("num_cols", &SparseMatrix::num_cols)
      .def("num_nonzero", &SparseMatrix::num_nonzero)
      .def("update_values", &SparseMatrix::update_values)
      .def(
          "_snapshot_cuda_csr",
          [](SparseMatrix &matrix, Program &program, bool include_values) {
            auto snapshot = snapshot_cuda_csr(program, matrix, include_values);
            auto bytes = [](const auto &data) {
              return py::bytes(reinterpret_cast<const char *>(data.data()),
                               data.size() * sizeof(data[0]));
            };
            return py::make_tuple(
                snapshot.rows, snapshot.columns, bytes(snapshot.row_offsets),
                bytes(snapshot.column_indices), bytes(snapshot.values));
          },
          py::arg("program"), py::arg("include_values") = true)
      .def(
          "_snapshot_cuda_bsr",
          [](SparseMatrix &matrix, Program &program, bool include_values) {
            auto snapshot = snapshot_cuda_bsr(program, matrix, include_values);
            auto bytes = [](const auto &data) {
              return py::bytes(reinterpret_cast<const char *>(data.data()),
                               data.size() * sizeof(data[0]));
            };
            return py::make_tuple(
                snapshot.block_rows, snapshot.block_columns,
                snapshot.block_size, bytes(snapshot.row_offsets),
                bytes(snapshot.column_indices), bytes(snapshot.values));
          },
          py::arg("program"), py::arg("include_values") = true)
      .def(
          "_cuda_cusparse_retain_spmm_plan",
          [](SparseMatrix &matrix, int rhs_count, int algorithm,
             bool release_cache) {
            auto *csr = dynamic_cast<CuSparseMatrix *>(&matrix);
            TI_ERROR_IF(csr == nullptr,
                        "CUDA SpMM ownership requires a scalar CSR matrix.");
            return csr->retain_spmm_plan(rhs_count, algorithm, release_cache);
          },
          py::arg("rhs_count"), py::arg("algorithm"),
          py::arg("release_cache") = false, py::keep_alive<0, 1>())
      .def(
          "_cuda_cusparse_prepare_spmm",
          [](SparseMatrix &matrix, Program *program, const Ndarray &input,
             const Ndarray &output, int rhs_count, int algorithm) {
            auto *csr = dynamic_cast<CuSparseMatrix *>(&matrix);
            TI_ERROR_IF(csr == nullptr,
                        "CUDA cuSPARSE SpMM preparation requires a scalar CSR "
                        "matrix.");
            csr->nd_spmm(program, input, output, rhs_count, algorithm, true);
          },
          py::arg("program"), py::arg("input"), py::arg("output"),
          py::arg("rhs_count"), py::arg("algorithm"))
      .def(
          "_cuda_cusparse_spmm_plan_info",
          [](const SparseMatrix &matrix, int rhs_count, int algorithm) {
            const auto *csr = dynamic_cast<const CuSparseMatrix *>(&matrix);
            TI_ERROR_IF(csr == nullptr,
                        "CUDA cuSPARSE SpMM plan info requires a scalar CSR "
                        "matrix.");
            const auto info = csr->spmm_plan_info(rhs_count, algorithm);
            py::dict result;
            result["prepared"] = info.prepared;
            result["preprocess_attempted"] = info.preprocess_attempted;
            result["preprocessed"] = info.preprocessed;
            result["preprocess_error"] = info.preprocess_error;
            result["workspace_bytes"] = info.workspace_bytes;
            return result;
          },
          py::arg("rhs_count"), py::arg("algorithm"))
      .def(
          "_cuda_cusparse_spmm_f32",
          [](SparseMatrix &matrix, Program *program, const Ndarray &input,
             const Ndarray &output, int rhs_count, int algorithm) {
            auto *csr = dynamic_cast<CuSparseMatrix *>(&matrix);
            TI_ERROR_IF(csr == nullptr,
                        "CUDA cuSPARSE SpMM supports scalar CSR matrices "
                        "only.");
            csr->nd_spmm(program, input, output, rhs_count, algorithm);
          },
          py::arg("program"), py::arg("input"), py::arg("output"),
          py::arg("rhs_count"), py::arg("algorithm"))
      .def(
          "_cuda_cusparse_spsv_f32",
          [](SparseMatrix &matrix, Program *program, const Ndarray &input,
             const Ndarray &output, int fill_mode, bool unit_diagonal,
             bool transpose) {
            auto *csr = dynamic_cast<CuSparseMatrix *>(&matrix);
            TI_ERROR_IF(csr == nullptr,
                        "CUDA cuSPARSE SpSV supports scalar CSR matrices "
                        "only.");
            csr->nd_spsv(program, input, output, fill_mode, unit_diagonal,
                         transpose);
          },
          py::arg("program"), py::arg("input"), py::arg("output"),
          py::arg("fill_mode"), py::arg("unit_diagonal"),
          py::arg("transpose"))
      .def(
          "_cuda_cusparse_spsm_f32",
          [](SparseMatrix &matrix, Program *program, const Ndarray &input,
             const Ndarray &output, int rhs_count, int fill_mode,
             bool unit_diagonal, bool transpose) {
            auto *csr = dynamic_cast<CuSparseMatrix *>(&matrix);
            TI_ERROR_IF(csr == nullptr,
                        "CUDA cuSPARSE SpSM supports scalar CSR matrices "
                        "only.");
            csr->nd_spsm(program, input, output, rhs_count, fill_mode,
                         unit_diagonal, transpose);
          },
          py::arg("program"), py::arg("input"), py::arg("output"),
          py::arg("rhs_count"), py::arg("fill_mode"),
          py::arg("unit_diagonal"), py::arg("transpose"))
      .def("_debug_runtime_stats", [](const SparseMatrix &matrix) {
        const auto stats = matrix.debug_runtime_statistics();
        py::dict identity;
        identity["backend_family"] = stats.backend_family;
        identity["storage_format"] = stats.storage_format;
        identity["dtype"] = stats.dtype;
        identity["rows"] = stats.rows;
        identity["cols"] = stats.cols;
        identity["nnz"] = stats.nnz;
        if (stats.block_size > 0) {
          identity["block_rows"] = stats.block_rows;
          identity["block_cols"] = stats.block_cols;
          identity["block_size"] = stats.block_size;
          identity["block_nnz"] = stats.block_nnz;
        } else {
          identity["block_rows"] = py::none();
          identity["block_cols"] = py::none();
          identity["block_size"] = py::none();
          identity["block_nnz"] = py::none();
        }
        identity["pattern_version"] = stats.pattern_version;
        identity["numeric_version"] = stats.numeric_version;
        if (stats.pattern_storage_shared) {
          identity["pattern_id"] = stats.shared_pattern_id;
        } else {
          identity["pattern_id"] = py::none();
        }

        py::dict operations;
        operations["pattern_builds"] = stats.pattern_builds;
        operations["numeric_updates"] = stats.numeric_updates;
        operations["numeric_update_bytes"] = stats.numeric_update_bytes;
        operations["spmv_calls"] = stats.spmv_calls;
        operations["spmv_plan_builds"] = stats.spmv_plan_builds;
        operations["spmv_plan_reuses"] = stats.spmv_plan_reuses;
        operations["spmv_handle_creations"] =
            stats.spmv_handle_creations;
        operations["dense_vector_descriptor_creations"] =
            stats.dense_vector_descriptor_creations;
        operations["dense_vector_descriptor_rebinds"] =
            stats.dense_vector_descriptor_rebinds;
        operations["spmv_workspace_allocations"] =
            stats.spmv_workspace_allocations;
        operations["spmv_preprocess_builds"] =
            stats.spmv_preprocess_builds;
        operations["spmv_preprocess_reuses"] =
            stats.spmv_preprocess_reuses;
        operations["spmv_preprocess_fallbacks"] =
            stats.spmv_preprocess_fallbacks;
        operations["spmm_calls"] = stats.spmm_calls;
        operations["spmm_plan_builds"] = stats.spmm_plan_builds;
        operations["spmm_plan_reuses"] = stats.spmm_plan_reuses;
        operations["spmm_dense_descriptor_rebinds"] =
            stats.spmm_dense_descriptor_rebinds;
        operations["spmm_workspace_allocations"] =
            stats.spmm_workspace_allocations;
        operations["spmm_preprocess_builds"] =
            stats.spmm_preprocess_builds;
        operations["spmm_preprocess_reuses"] =
            stats.spmm_preprocess_reuses;
        operations["spmm_preprocess_fallbacks"] =
            stats.spmm_preprocess_fallbacks;
        operations["spsv_calls"] = stats.spsv_calls;
        operations["spsv_plan_builds"] = stats.spsv_plan_builds;
        operations["spsv_plan_reuses"] = stats.spsv_plan_reuses;
        operations["spsv_analysis_builds"] = stats.spsv_analysis_builds;
        operations["spsv_dense_descriptor_rebinds"] =
            stats.spsv_dense_descriptor_rebinds;
        operations["spsv_value_updates"] = stats.spsv_value_updates;
        operations["spsm_calls"] = stats.spsm_calls;
        operations["spsm_plan_builds"] = stats.spsm_plan_builds;
        operations["spsm_plan_reuses"] = stats.spsm_plan_reuses;
        operations["spsm_analysis_builds"] = stats.spsm_analysis_builds;
        operations["spsm_dense_descriptor_rebinds"] =
            stats.spsm_dense_descriptor_rebinds;
        operations["spsm_value_updates"] = stats.spsm_value_updates;
        operations["resource_generations_published"] =
            stats.resource_generations_published;
        operations["resource_generations_retired"] =
            stats.resource_generations_retired;
        operations["resource_generations_released"] =
            stats.resource_generations_released;

        py::dict resources;
        resources["pattern_reserved_bytes"] =
            stats.pattern_reserved_bytes;
        resources["values_reserved_bytes"] = stats.values_reserved_bytes;
        resources["spmv_workspace_reserved_bytes"] =
            stats.spmv_workspace_reserved_bytes;
        resources["spmm_workspace_reserved_bytes"] =
            stats.spmm_workspace_reserved_bytes;
        resources["spsv_workspace_reserved_bytes"] =
            stats.spsv_workspace_reserved_bytes;
        resources["spsm_workspace_reserved_bytes"] =
            stats.spsm_workspace_reserved_bytes;
        resources["operator_owned_reserved_bytes"] =
            stats.operator_owned_reserved_bytes;
        resources["numeric_update_peak_temporary_bytes"] =
            stats.numeric_update_peak_temporary_bytes;
        resources["resource_generation_active_leases"] =
            stats.resource_generation_active_leases;
        resources["resource_generation_current"] =
            stats.resource_generation_current;
        resources["operator_exclusive_reserved_bytes"] =
            stats.pattern_storage_shared
                ? stats.operator_exclusive_reserved_bytes
                : stats.operator_owned_reserved_bytes;
        resources["pattern_storage_shared"] =
            stats.pattern_storage_shared;
        if (stats.pattern_storage_shared) {
          resources["shared_pattern_operator_references"] =
              stats.shared_pattern_operator_references;
        } else {
          resources["shared_pattern_operator_references"] = py::none();
        }
        resources["sum_operator_owned_bytes_across_operators_safe"] =
            !stats.pattern_storage_shared;
        resources["matrix_descriptor_count"] =
            stats.matrix_descriptor_count;
        resources["dense_vector_descriptor_count"] =
            stats.dense_vector_descriptor_count;
        resources["spmv_handle_count"] = stats.spmv_handle_count;
        resources["spmm_plan_count"] = stats.spmm_plan_count;
        resources["spmm_dense_matrix_descriptor_count"] =
            stats.spmm_dense_matrix_descriptor_count;
        resources["spsv_plan_count"] = stats.spsv_plan_count;
        resources["spsm_plan_count"] = stats.spsm_plan_count;
        resources["triangular_dense_descriptor_count"] =
            stats.triangular_dense_descriptor_count;
        resources["opaque_provider_resource_bytes"] = py::none();
        resources["ownership_scope"] =
            stats.pattern_storage_shared
                ? "matrix_values_plan_and_shared_pattern_reference"
                : "matrix_pattern_values_and_persistent_spmv_plan";
        resources["excluded"] =
            "builder_staging_transients_input_output_vectors_and_solver_"
            "workspace";

        py::dict transfers;
        transfers["host_to_device_bytes"] = stats.host_to_device_bytes;
        transfers["device_to_host_bytes"] = stats.device_to_host_bytes;
        transfers["device_to_device_bytes"] =
            stats.device_to_device_bytes;
        transfers["scope"] = "direct_backend_copies_attributed_to_operator";

        py::dict provider;
        provider["name"] = stats.provider_name;
        if (stats.provider_version_major >= 0 &&
            stats.provider_version_minor >= 0 &&
            stats.provider_version_patch >= 0) {
          py::dict version;
          version["major"] = stats.provider_version_major;
          version["minor"] = stats.provider_version_minor;
          version["patch"] = stats.provider_version_patch;
          provider["library_version"] = std::move(version);
        } else {
          provider["library_version"] = py::none();
        }
        provider["bsr_descriptor_available"] =
            stats.provider_bsr_descriptor_available;
        provider["generic_bsr_spmv_available"] =
            stats.provider_generic_bsr_spmv_available;
        provider["spmv_preprocess_available"] =
            stats.provider_spmv_preprocess_available;
        provider["spmm_f32_available"] =
            stats.provider_spmm_f32_available;
        provider["spmm_preprocess_available"] =
            stats.provider_spmm_preprocess_available;
        provider["spsv_f32_available"] =
            stats.provider_spsv_f32_available;
        provider["spsm_f32_available"] =
            stats.provider_spsm_f32_available;
        provider["spsv_value_update_available"] =
            stats.provider_spsv_value_update_available;
        provider["spsm_value_update_available"] =
            stats.provider_spsm_value_update_available;
        provider["triangular_value_update_available"] =
            stats.provider_triangular_value_update_available;
        provider["spmv_preprocess_active"] =
            stats.spmv_preprocess_active;
        provider["spmv_preprocess_last_error"] =
            stats.spmv_preprocess_last_error;
        provider["selected_storage_format"] = stats.storage_format;
        provider["capability_scope"] =
            "loaded_library_symbols_and_version_not_performance";

        py::dict result;
        result["schema_version"] = 1;
        result["identity"] = std::move(identity);
        result["operations"] = std::move(operations);
        result["resources"] = std::move(resources);
        result["transfers"] = std::move(transfers);
        result["provider"] = std::move(provider);
        return result;
      })
      .def("get_data_type", &SparseMatrix::get_data_type);

#define MAKE_SPARSE_MATRIX(TYPE, STORAGE, VTYPE)                             \
  using STORAGE##TYPE##EigenMatrix =                                         \
      Eigen::SparseMatrix<float##TYPE, Eigen::STORAGE>;                      \
  py::class_<EigenSparseMatrix<STORAGE##TYPE##EigenMatrix>, SparseMatrix>(   \
      m, #VTYPE #STORAGE "_EigenSparseMatrix")                               \
      .def(py::init<int, int, DataType>())                                   \
      .def(py::init<EigenSparseMatrix<STORAGE##TYPE##EigenMatrix> &>())      \
      .def(py::init<const STORAGE##TYPE##EigenMatrix &>())                   \
      .def(py::self += py::self)                                             \
      .def(py::self + py::self)                                              \
      .def(py::self -= py::self)                                             \
      .def(py::self - py::self)                                              \
      .def(py::self *= float##TYPE())                                        \
      .def(py::self *float##TYPE())                                          \
      .def(float##TYPE() * py::self)                                         \
      .def(py::self *py::self)                                               \
      .def("matmul", &EigenSparseMatrix<STORAGE##TYPE##EigenMatrix>::matmul) \
      .def("spmv", &EigenSparseMatrix<STORAGE##TYPE##EigenMatrix>::spmv)     \
      .def("transpose",                                                      \
           &EigenSparseMatrix<STORAGE##TYPE##EigenMatrix>::transpose)        \
      .def("get_element",                                                    \
           &EigenSparseMatrix<STORAGE##TYPE##EigenMatrix>::get_element<      \
               float##TYPE>)                                                 \
      .def("set_element",                                                    \
           &EigenSparseMatrix<STORAGE##TYPE##EigenMatrix>::set_element<      \
               float##TYPE>)                                                 \
      .def("mat_vec_mul",                                                    \
           &EigenSparseMatrix<STORAGE##TYPE##EigenMatrix>::mat_vec_mul<      \
               Eigen::VectorX##VTYPE>);

  MAKE_SPARSE_MATRIX(32, ColMajor, f);
  MAKE_SPARSE_MATRIX(32, RowMajor, f);
  MAKE_SPARSE_MATRIX(64, ColMajor, d);
  MAKE_SPARSE_MATRIX(64, RowMajor, d);

  py::class_<CpuSparseCsrMatrix, SparseMatrix>(m, "CpuSparseCsrMatrix")
      .def("spmv", &CpuSparseCsrMatrix::nd_spmv);
  py::class_<CpuSparseBsrMatrix, SparseMatrix>(m, "CpuSparseBsrMatrix")
      .def("spmv", &CpuSparseBsrMatrix::nd_spmv);

  py::class_<CompiledKernelLinearOperator, SparseMatrix>(
      m, "CompiledKernelLinearOperator")
      .def("spmv", &CompiledKernelLinearOperator::nd_spmv)
      .def("update_numeric_data",
           &CompiledKernelLinearOperator::update_numeric_data);

  py::class_<CompiledGraphLinearOperator, SparseMatrix>(
      m, "CompiledGraphLinearOperator")
      .def("spmv", &CompiledGraphLinearOperator::nd_spmv)
      .def(
          "update_numeric_data",
          [](CompiledGraphLinearOperator &operator_, Program *program,
             const py::dict &numeric_args,
             std::uint64_t expected_topology_version,
             std::uint64_t expected_numeric_version) {
            CompiledGraphLinearOperator::NdarrayArguments numeric;
            for (const auto &item : numeric_args) {
              numeric.emplace(py::cast<std::string>(item.first),
                              &py::cast<const Ndarray &>(item.second));
            }
            operator_.update_numeric_arguments(
                program, std::move(numeric), expected_topology_version,
                expected_numeric_version);
          });

  py::class_<CuSparseMatrix, SparseMatrix>(m, "CuSparseMatrix")
      .def(py::init<int, int, DataType>())
      .def(py::init<const CuSparseMatrix &>())
      .def("spmv", &CuSparseMatrix::nd_spmv)
      .def("spsv", &CuSparseMatrix::nd_spsv)
      .def("spsm", &CuSparseMatrix::nd_spsm)
      .def("spmv_kernel", &CuSparseMatrix::nd_spmv_kernel)
      .def(py::self + py::self)
      .def(py::self - py::self)
      .def(py::self * float32())
      .def(float32() * py::self)
      .def("matmul", &CuSparseMatrix::matmul)
      .def("transpose", &CuSparseMatrix::transpose)
      .def("get_element", &CuSparseMatrix::get_element)
      .def("to_string", &CuSparseMatrix::to_string);

  py::class_<CuSparseBsrMatrix, SparseMatrix>(m, "CuSparseBsrMatrix")
      .def("spmv", &CuSparseBsrMatrix::nd_spmv)
      .def("spmv_kernel", &CuSparseBsrMatrix::nd_spmv_kernel);

  py::class_<VulkanSparseMatrix, SparseMatrix>(m, "VulkanSparseMatrix")
      .def("spmv", &VulkanSparseMatrix::nd_spmv);
  py::class_<VulkanSparseBsrMatrix, SparseMatrix>(
      m, "VulkanSparseBsrMatrix")
      .def("spmv", &VulkanSparseBsrMatrix::nd_spmv);

  py::class_<VulkanSparseAssemblyPlan>(m, "VulkanSparseAssemblyPlan")
      .def("build", &VulkanSparseAssemblyPlan::build,
           py::call_guard<py::gil_scoped_release>())
      .def("_debug_runtime_stats",
           [](const VulkanSparseAssemblyPlan &plan) {
             const auto stats = plan.debug_runtime_statistics();
             py::dict identity;
             identity["backend_family"] = "vulkan";
             identity["method"] = "radix_sort_segment_reduce_csr";
             identity["rows"] = stats.rows;
             identity["cols"] = stats.cols;
             identity["triplet_capacity"] = stats.capacity;

             py::dict status;
             status["last_status"] = stats.last_status;
             status["last_input_triplets"] = stats.last_input_triplets;
             status["last_unique_nnz"] = stats.last_unique_nnz;
             status["last_duplicate_triplets"] =
                 stats.last_duplicate_triplets;
             status["codes"] = py::dict(
                 "ok"_a = 0, "index_out_of_range"_a = 1,
                 "nonfinite_input"_a = 2,
                 "nonfinite_duplicate_sum"_a = 3,
                 "invalid_device_state"_a = 4,
                 "active_count_exceeds_capacity"_a = 5,
                 "publish_failed"_a = 6);

             py::dict operations;
             operations["build_calls"] = stats.build_calls;
             operations["successful_builds"] = stats.successful_builds;
             operations["failed_builds"] = stats.failed_builds;
             operations["workspace_builds"] = stats.workspace_builds;
             operations["workspace_reuses"] = stats.workspace_reuses;
             operations["workspace_growth_synchronizations"] =
                 stats.workspace_growth_synchronizations;
             operations["host_synchronizations"] =
                 stats.host_synchronizations;
             operations["host_control_readbacks"] =
                 stats.host_control_readbacks;
             operations["host_scalar_readbacks"] =
                 stats.host_scalar_readbacks;

             py::dict resources;
             resources["persistent_workspace_reserved_bytes"] =
                 stats.persistent_workspace_reserved_bytes;
             resources["shared_radix_sort_workspace_reserved_bytes"] =
                 stats.shared_radix_sort_workspace_reserved_bytes;
             resources["shared_scan_workspace_reserved_bytes"] =
                 stats.shared_scan_workspace_reserved_bytes;
             resources["last_output_pattern_bytes"] =
                 stats.last_output_pattern_bytes;
             resources["last_output_value_bytes"] =
                 stats.last_output_value_bytes;
             resources["workspace_ownership"] =
                 "plan_staging_plus_program_shared_sort_scan";

             py::dict transfers;
             transfers["device_to_host_bytes"] =
                 stats.device_to_host_bytes;
             transfers["device_to_device_bytes"] =
                 stats.device_to_device_bytes;
             transfers["host_to_device_bytes"] = 0;
             transfers["device_payload_readback_bytes"] = 0;

             py::dict contract;
             contract["fixed_capacity"] = true;
             contract["device_resident_triplet_payload"] = true;
             contract["transactional_publish"] = true;
             contract["exact_sized_published_csr"] = true;
             contract["sorted_unique_columns_per_row"] = true;
             contract["duplicate_reduce_order"] =
                 "sorted_segment_sequential";
             contract["control_readback_bytes_per_build"] = 8;
             contract["public_sparse_builder"] = false;
             contract["bsr_output"] = false;

             py::dict result;
             result["schema_version"] = 1;
             result["identity"] = std::move(identity);
             result["status"] = std::move(status);
             result["operations"] = std::move(operations);
             result["resources"] = std::move(resources);
             result["transfers"] = std::move(transfers);
             result["contract"] = std::move(contract);
             return result;
           });
  m.def("_make_vulkan_sparse_assembly_plan",
        [](Program *program, int rows, int cols, int capacity) {
          return std::make_unique<VulkanSparseAssemblyPlan>(
              program, rows, cols, capacity);
        });

  py::class_<CudaSparseAssemblyPlan>(m, "CudaSparseAssemblyPlan")
      .def("build", &CudaSparseAssemblyPlan::build,
           py::call_guard<py::gil_scoped_release>())
      .def("_debug_runtime_stats",
           [](const CudaSparseAssemblyPlan &plan) {
             const auto stats = plan.debug_runtime_statistics();
             py::dict identity;
             identity["backend_family"] = "cuda";
             identity["method"] = "radix_sort_segment_reduce_csr";
             identity["rows"] = stats.rows;
             identity["cols"] = stats.cols;
             identity["triplet_capacity"] = stats.capacity;

             py::dict status;
             status["last_status"] = stats.last_status;
             status["last_input_triplets"] = stats.last_input_triplets;
             status["last_unique_nnz"] = stats.last_unique_nnz;
             status["last_duplicate_triplets"] =
                 stats.last_duplicate_triplets;
             status["codes"] = py::dict(
                 "ok"_a = 0, "index_out_of_range"_a = 1,
                 "nonfinite_input"_a = 2,
                 "nonfinite_duplicate_sum"_a = 3,
                 "invalid_device_state"_a = 4,
                 "active_count_out_of_range"_a = 5,
                 "publish_failed"_a = 6);

             py::dict operations;
             operations["build_calls"] = stats.build_calls;
             operations["successful_builds"] = stats.successful_builds;
             operations["failed_builds"] = stats.failed_builds;
             operations["workspace_builds"] = stats.workspace_builds;
             operations["workspace_reuses"] = stats.workspace_reuses;
             operations["workspace_growth_synchronizations"] =
                 stats.workspace_growth_synchronizations;
             operations["host_synchronizations"] =
                 stats.host_synchronizations;
             operations["host_control_readbacks"] =
                 stats.host_control_readbacks;
             operations["host_scalar_readbacks"] =
                 stats.host_scalar_readbacks;

             py::dict resources;
             resources["persistent_workspace_reserved_bytes"] =
                 stats.persistent_workspace_reserved_bytes;
             resources["shared_radix_sort_workspace_reserved_bytes"] =
                 stats.shared_radix_sort_workspace_reserved_bytes;
             resources["shared_scan_workspace_reserved_bytes"] =
                 stats.shared_scan_workspace_reserved_bytes;
             resources["last_output_pattern_bytes"] =
                 stats.last_output_pattern_bytes;
             resources["last_output_value_bytes"] =
                 stats.last_output_value_bytes;
             resources["workspace_ownership"] =
                 "plan_staging_plus_program_shared_sort_scan";

             py::dict transfers;
             transfers["device_to_host_bytes"] =
                 stats.device_to_host_bytes;
             transfers["device_to_device_bytes"] =
                 stats.device_to_device_bytes;
             transfers["host_to_device_bytes"] = 0;
             transfers["device_payload_readback_bytes"] = 0;

             py::dict contract;
             contract["fixed_capacity"] = true;
             contract["device_active_count"] = true;
             contract["empty_matrix"] = true;
             contract["device_resident_triplet_payload"] = true;
             contract["transactional_publish"] = true;
             contract["exact_sized_published_csr"] = true;
             contract["sorted_unique_columns_per_row"] = true;
             contract["duplicate_reduce_order"] =
                 "stable_sorted_segment_sequential";
             contract["control_readback_bytes_per_build"] = 8;
             contract["public_sparse_builder"] = true;
             contract["bsr_output"] = false;
             contract["cuda_toolkit_required"] = false;

             py::dict result;
             result["schema_version"] = 1;
             result["identity"] = std::move(identity);
             result["status"] = std::move(status);
             result["operations"] = std::move(operations);
             result["resources"] = std::move(resources);
             result["transfers"] = std::move(transfers);
             result["contract"] = std::move(contract);
             return result;
           });
  m.def("_make_cuda_sparse_assembly_plan",
        [](Program *program, int rows, int cols, int capacity) {
          return std::make_unique<CudaSparseAssemblyPlan>(
              program, rows, cols, capacity);
        });
}

}  // namespace taichi::lang_bindings
