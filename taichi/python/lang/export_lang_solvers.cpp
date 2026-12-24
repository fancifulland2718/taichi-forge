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

void bind_sparse_solvers(py::module &m) {
  py::class_<SparseSolver>(m, "SparseSolver")
      .def("compute", &SparseSolver::compute)
      .def("analyze_pattern", &SparseSolver::analyze_pattern)
      .def("factorize", &SparseSolver::factorize)
      .def("validate_factorization", &SparseSolver::validate_factorization)
      .def("info", &SparseSolver::info);

#define REGISTER_EIGEN_SOLVER(dt, type, order, fd)                           \
  py::class_<EigenSparseSolver##dt##type##order, SparseSolver>(              \
      m, "EigenSparseSolver" #dt #type #order)                               \
      .def("compute", &EigenSparseSolver##dt##type##order::compute)          \
      .def("analyze_pattern",                                                \
           &EigenSparseSolver##dt##type##order::analyze_pattern)             \
      .def("factorize", &EigenSparseSolver##dt##type##order::factorize)      \
      .def("solve",                                                          \
           &EigenSparseSolver##dt##type##order::solve<Eigen::VectorX##fd>)   \
      .def("solve_rf",                                                       \
           &EigenSparseSolver##dt##type##order::solve_rf<Eigen::VectorX##fd, \
                                                         dt>)                \
      .def("info", &EigenSparseSolver##dt##type##order::info);

  REGISTER_EIGEN_SOLVER(float32, LLT, AMD, f)
  REGISTER_EIGEN_SOLVER(float32, LLT, COLAMD, f)
  REGISTER_EIGEN_SOLVER(float32, LDLT, AMD, f)
  REGISTER_EIGEN_SOLVER(float32, LDLT, COLAMD, f)
  REGISTER_EIGEN_SOLVER(float32, LU, AMD, f)
  REGISTER_EIGEN_SOLVER(float32, LU, COLAMD, f)
  REGISTER_EIGEN_SOLVER(float64, LLT, AMD, d)
  REGISTER_EIGEN_SOLVER(float64, LLT, COLAMD, d)
  REGISTER_EIGEN_SOLVER(float64, LDLT, AMD, d)
  REGISTER_EIGEN_SOLVER(float64, LDLT, COLAMD, d)
  REGISTER_EIGEN_SOLVER(float64, LU, AMD, d)
  REGISTER_EIGEN_SOLVER(float64, LU, COLAMD, d)

  py::class_<CuSparseSolver, SparseSolver>(m, "CuSparseSolver")
      .def("compute", &CuSparseSolver::compute)
      .def("analyze_pattern", &CuSparseSolver::analyze_pattern)
      .def("factorize", &CuSparseSolver::factorize)
      .def("solve_rf", &CuSparseSolver::solve_rf)
      .def("runtime_statistics", &CuSparseSolver::runtime_statistics)
      .def("ordering_permutation", &CuSparseSolver::ordering_permutation)
      .def("info", &CuSparseSolver::info);

  m.def("make_sparse_solver", &make_sparse_solver);
  m.def("make_cusparse_solver", &make_cusparse_solver);
  m.def("_snapshot_eigen_sparse_solver",
        [](SparseSolver &solver, const SparseMatrix &matrix) {
          solver.validate_factorization(matrix);
          const auto stats = matrix.debug_runtime_statistics();
          TI_ERROR_IF(stats.backend_family != "cpu" ||
                          stats.provider_name != "eigen" ||
                          (stats.storage_format != "csr" &&
                           stats.storage_format != "csc"),
                      "SparseSolver export requires a CPU Eigen CSR/CSC matrix");
          const auto dtype = matrix.get_data_type();
          TI_ERROR_IF(dtype != PrimitiveType::f32 &&
                          dtype != PrimitiveType::f64,
                      "SparseSolver export requires f32 or f64");
          auto snapshot = [&](auto scalar) {
            using Scalar = decltype(scalar);
            using Matrix = Eigen::SparseMatrix<Scalar>;
            using RowMatrix =
                Eigen::SparseMatrix<Scalar, Eigen::RowMajor>;
            Matrix canonical;
            if (stats.storage_format == "csc")
              canonical = *static_cast<const Matrix *>(matrix.get_matrix());
            else
              canonical = *static_cast<const RowMatrix *>(matrix.get_matrix());
            canonical.makeCompressed();
            auto bytes = [](const auto *data, std::size_t count) {
              return py::bytes(reinterpret_cast<const char *>(data),
                               count * sizeof(*data));
            };
            return py::make_tuple(
                canonical.rows(), canonical.nonZeros(), data_type_name(dtype),
                bytes(canonical.outerIndexPtr(), canonical.cols() + 1),
                bytes(canonical.innerIndexPtr(), canonical.nonZeros()),
                bytes(canonical.valuePtr(), canonical.nonZeros()));
          };
          return dtype == PrimitiveType::f32 ? snapshot(float(0))
                                             : snapshot(double(0));
        });
}

}  // namespace taichi::lang_bindings
