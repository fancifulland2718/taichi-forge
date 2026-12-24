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
#include "taichi/aot/graph_data.h"
#include "taichi/runtime/gfx/runtime.h"
#include "taichi/runtime/gfx/graph_recording.h"
#include "taichi/ir/mesh.h"

#include "taichi/program/kernel_profiler.h"
#include "taichi/python/lang/export_lang_bindings.h"
#include "taichi/python/lang/export_lang_tracking.h"

namespace taichi::lang_bindings {
using namespace taichi::lang;

void bind_program_libraries(ProgramBinding &program) {
  program
      .def("_create_vulkan_fft_plan",
           tracked_native_program_method(&Program::create_vulkan_fft_plan),
           py::arg("adapter_path"), py::arg("data"), py::arg("dimensions"),
           py::arg("batches"), py::arg("direction"), py::arg("normalize_inverse"),
           py::call_guard<py::gil_scoped_release>())
      .def("_create_vulkan_parallel_sort_plan",
           tracked_native_program_method(&Program::create_vulkan_parallel_sort_plan),
           py::arg("keys"), py::arg("values"), py::arg("shaders"),
           py::call_guard<py::gil_scoped_release>())
      .def("_create_vulkan_parallel_sort_plan_fused",
           tracked_native_program_method(&Program::create_vulkan_parallel_sort_plan),
           py::arg("keys"), py::arg("values"), py::arg("shaders"),
           py::call_guard<py::gil_scoped_release>())
      .def("_vulkan_parallel_sort_execute",
           &Program::vulkan_parallel_sort_execute,
           py::arg("handle"), py::call_guard<py::gil_scoped_release>())
      .def("_create_vulkan_spd_plan",
           tracked_native_program_method(&Program::create_vulkan_spd_plan),
           py::arg("source"), py::arg("output"), py::arg("shader"),
           py::call_guard<py::gil_scoped_release>())
      .def("_vulkan_spd_execute", &Program::vulkan_spd_execute,
           py::arg("handle"), py::call_guard<py::gil_scoped_release>())
      .def("_vulkan_spd_plan_statistics", &Program::vulkan_spd_plan_statistics,
           py::arg("handle"))
      .def("_vulkan_spd_graph_command", &Program::vulkan_spd_graph_command,
           py::arg("handle"), py::arg("source"), py::arg("output"))
      .def("_destroy_vulkan_spd_plan",
           tracked_native_program_method(&Program::destroy_vulkan_spd_plan),
           py::arg("handle"), py::call_guard<py::gil_scoped_release>())
      .def("_vulkan_parallel_sort_plan_statistics",
           &Program::vulkan_parallel_sort_plan_statistics, py::arg("handle"))
      .def("_destroy_vulkan_parallel_sort_plan",
           tracked_native_program_method(&Program::destroy_vulkan_parallel_sort_plan),
           py::arg("handle"), py::call_guard<py::gil_scoped_release>())
      .def("_vulkan_fft_execute",
           tracked_native_program_method(&Program::vulkan_fft_execute),
           py::arg("handle"), py::call_guard<py::gil_scoped_release>())
      .def("_create_vulkan_fft_recipe_plan",
           tracked_native_program_method(&Program::create_vulkan_fft_recipe_plan),
           py::arg("adapter_path"), py::arg("data"), py::arg("dimensions"),
           py::arg("batches"), py::arg("direction"), py::arg("normalize_inverse"),
           py::arg("batch_tile"), py::call_guard<py::gil_scoped_release>())
      .def("_vulkan_fft_plan_statistics", &Program::vulkan_fft_plan_statistics,
           py::arg("handle"))
      .def("_vulkan_fft_graph_command", &Program::vulkan_fft_graph_command,
           py::arg("handle"), py::arg("binding_name"))
      .def("_destroy_vulkan_fft_plan",
           tracked_native_program_method(&Program::destroy_vulkan_fft_plan),
           py::arg("handle"), py::call_guard<py::gil_scoped_release>())
      .def("_create_cuda_cufft_plan_1d",
           tracked_native_program_method(&Program::create_cuda_cufft_plan_1d),
           py::arg("length"), py::arg("batch_count"),
           py::arg("transform_kind") = 0,
           py::call_guard<py::gil_scoped_release>())
      .def("_create_cuda_cufft_plan_many",
           tracked_native_program_method(
               &Program::create_cuda_cufft_plan_many),
           py::arg("dimensions"), py::arg("input_embed"),
           py::arg("input_stride"), py::arg("input_distance"),
           py::arg("output_embed"), py::arg("output_stride"),
           py::arg("output_distance"), py::arg("batch_count"),
           py::arg("transform_kind"), py::arg("separable") = false,
           py::call_guard<py::gil_scoped_release>())
      .def("_create_cuda_cufft_cross_batch_plan",
           tracked_native_program_method(&Program::create_cuda_cufft_cross_batch_plan),
           py::arg("dimensions"), py::arg("batch_count"),
           py::call_guard<py::gil_scoped_release>())
      .def("_create_cuda_cufft_store_callback_plan",
           tracked_native_program_method(&Program::create_cuda_cufft_store_callback_plan),
           py::arg("dimensions"), py::arg("batch_count"),
           py::arg("lto_ir"), py::arg("symbol"),
           py::call_guard<py::gil_scoped_release>())
      .def("_cuda_cufft_execute",
           tracked_native_program_method(&Program::cuda_cufft_execute),
           py::arg("handle"), py::arg("input"), py::arg("output"),
           py::arg("direction"), py::call_guard<py::gil_scoped_release>())
      .def("_cuda_cufft_execute_c2c",
           tracked_native_program_method(&Program::cuda_cufft_execute_c2c),
           py::arg("handle"), py::arg("input"), py::arg("output"),
           py::arg("direction"), py::call_guard<py::gil_scoped_release>())
      .def("_destroy_cuda_cufft_plan",
           tracked_native_program_method(&Program::destroy_cuda_cufft_plan),
           py::arg("handle"), py::call_guard<py::gil_scoped_release>())
      .def("_cuda_cufft_plan_memory_statistics",
           &Program::cuda_cufft_plan_memory_statistics, py::arg("handle"),
           py::call_guard<py::gil_scoped_release>())
      .def("_cuda_cufft_plan_cache_statistics",
           &Program::cuda_cufft_plan_cache_statistics,
           py::call_guard<py::gil_scoped_release>())
      .def("_cuda_cublas_gemm_f32",
           tracked_native_program_method(&Program::cuda_cublas_gemm_f32),
           py::arg("a"), py::arg("b"), py::arg("output"), py::arg("rows"),
           py::arg("columns"), py::arg("inner"), py::arg("alpha"),
           py::arg("beta"), py::call_guard<py::gil_scoped_release>())
      .def("_create_cuda_cudss_plan",
           tracked_native_program_method(&Program::create_cuda_cudss_plan),
           py::arg("matrix"), py::arg("matrix_type"),
           py::arg("matrix_view"), py::arg("adapter_path"),
           py::arg("runtime_library_path") = "",
           py::call_guard<py::gil_scoped_release>())
      .def("_cuda_cudss_analyze",
           tracked_native_program_method(&Program::cuda_cudss_analyze),
           py::arg("handle"), py::arg("matrix"),
           py::call_guard<py::gil_scoped_release>())
      .def("_create_cuda_cudss_configured_plan",
           tracked_native_program_method(
               &Program::create_cuda_cudss_configured_plan),
           py::arg("matrix"), py::arg("matrix_type"), py::arg("matrix_view"),
           py::arg("adapter_path"), py::arg("runtime_library_path"),
           py::arg("configuration"), py::arg("graph_owned") = false,
           py::call_guard<py::gil_scoped_release>())
      .def("_cuda_cudss_plan_configuration",
           &Program::cuda_cudss_plan_configuration, py::arg("handle"),
           py::call_guard<py::gil_scoped_release>())
      .def(
          "_snapshot_cuda_cudss_graph_seed",
          [](Program &program, std::uint64_t handle) {
            CudaCudssPlanSnapshot snapshot;
            {
              py::gil_scoped_release release;
              snapshot = snapshot_cuda_cudss_graph_seed(program, handle);
            }
            auto bytes = [](const auto &data) {
              return py::bytes(reinterpret_cast<const char *>(data.data()),
                               data.size() * sizeof(data[0]));
            };
            return py::make_tuple(
                snapshot.rows, snapshot.nonzeros, snapshot.matrix_type,
                snapshot.matrix_view, snapshot.phase, snapshot.reordering,
                snapshot.solve_algorithm, bytes(snapshot.row_offsets),
                bytes(snapshot.column_indices), bytes(snapshot.values));
          },
          py::arg("handle"))
      .def("_snapshot_cuda_cudss_solve_seed",
           [](Program &program, std::uint64_t handle, SparseMatrix *matrix,
              bool transactional) {
             CudaCudssPlanSnapshot snapshot;
             {
               py::gil_scoped_release release;
               snapshot = program.snapshot_cuda_cudss_solve_seed(
                   handle, matrix, transactional);
             }
             auto bytes = [](const auto &data) {
               return py::bytes(reinterpret_cast<const char *>(data.data()),
                                data.size() * sizeof(data[0]));
             };
             return py::make_tuple(
                 snapshot.rows, snapshot.nonzeros, snapshot.matrix_type,
                 snapshot.matrix_view, snapshot.phase, snapshot.reordering,
                 snapshot.solve_algorithm, bytes(snapshot.row_offsets),
                 bytes(snapshot.column_indices), bytes(snapshot.values));
           }, py::arg("handle"), py::arg("matrix"),
           py::arg("transactional") = false)
      .def("_cuda_cudss_factorize",
           tracked_native_program_method(&Program::cuda_cudss_factorize),
           py::arg("handle"), py::arg("matrix"),
           py::arg("refactorize") = false,
           py::call_guard<py::gil_scoped_release>())
      .def("_cuda_cudss_solve",
           tracked_native_program_method(&Program::cuda_cudss_solve),
           py::arg("handle"), py::arg("matrix"), py::arg("rhs"),
           py::arg("solution"),
           py::call_guard<py::gil_scoped_release>())
      .def("_cuda_cudss_refactor_solve",
           tracked_native_program_method(
               &Program::cuda_cudss_refactor_solve),
           py::arg("handle"), py::arg("values"), py::arg("rhs"),
           py::arg("solution"),
           py::call_guard<py::gil_scoped_release>())
      .def("_cuda_cudss_plan_statistics",
           &Program::cuda_cudss_plan_statistics, py::arg("handle"),
           py::call_guard<py::gil_scoped_release>())
      .def("_debug_cuda_cudss_fail_next_refactor_solve",
           &Program::debug_cuda_cudss_fail_next_refactor_solve,
           py::arg("handle"), py::call_guard<py::gil_scoped_release>())
      .def("_destroy_cuda_cudss_plan",
           tracked_native_program_method(&Program::destroy_cuda_cudss_plan),
           py::arg("handle"), py::call_guard<py::gil_scoped_release>());
}

}  // namespace taichi::lang_bindings
