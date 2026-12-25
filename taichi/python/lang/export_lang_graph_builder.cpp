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
#include "taichi/program/cuda_image_capture.h"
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

namespace taichi::lang_bindings {
using namespace taichi::lang;

void bind_graph_builder(py::module &m) {
  py::enum_<aot::ArgKind>(m, "ArgKind")
      .value("SCALAR", aot::ArgKind::kScalar)
      .value("NDARRAY", aot::ArgKind::kNdarray)
      // Using this MATRIX as Scalar alias, we can move to native matrix type
      // when supported
      .value("MATRIX", aot::ArgKind::kMatrix)
      .value("TEXTURE", aot::ArgKind::kTexture)
      .value("RWTEXTURE", aot::ArgKind::kRWTexture)
      .value("ACCELERATION_STRUCTURE", aot::ArgKind::kAccelerationStructure)
      .value("TEXTURE_COLLECTION", aot::ArgKind::kTextureCollection)
      .value("ARGPACK", aot::ArgKind::kArgPack)
      .value("STRUCT", aot::ArgKind::kStruct)
      .export_values();

  py::class_<aot::Arg>(m, "Arg")
      .def(py::init<const std::string &, const DataType &, std::vector<aot::Arg>>(),
           py::arg("name"), py::arg("dtype"), py::arg("members"))
      .def(py::init<aot::ArgKind, std::string, DataType &, size_t,
                    std::vector<int>, BufferFormat>(),
           py::arg("tag"), py::arg("name"), py::arg("channel_format"),
           py::arg("num_channels"), py::arg("shape"), py::arg("texture_format"))
      .def(py::init<aot::ArgKind, std::string, DataType &, size_t,
                    std::vector<int>>(),
           py::arg("tag"), py::arg("name"), py::arg("dtype"),
           py::arg("field_dim"), py::arg("element_shape"))
      .def(py::init<aot::ArgKind, std::string, DataType &, size_t,
                    std::vector<int>>(),
           py::arg("tag"), py::arg("name"), py::arg("channel_format"),
           py::arg("num_channels"), py::arg("shape"))
      .def_readonly("tag", &aot::Arg::tag)
      .def_readonly("members", &aot::Arg::members)
      .def_readonly("needs_grad", &aot::Arg::needs_grad)
      .def("_with_needs_grad", [](aot::Arg arg, bool needs_grad) {
        TI_ERROR_IF(arg.tag != aot::ArgKind::kNdarray,
                    "Only ndarray Graph arguments carry a gradient contract");
        arg.needs_grad = needs_grad;
        return arg;
      })
      .def_readonly("name", &aot::Arg::name)
      .def_readonly("element_shape", &aot::Arg::element_shape)
      .def_readonly("texture_shape", &aot::Arg::element_shape)
      .def_readonly("field_dim", &aot::Arg::field_dim)
      .def_readonly("num_channels", &aot::Arg::num_channels)
      .def_readonly("texture_format", &aot::Arg::texture_format)
      .def("dtype", &aot::Arg::dtype)
      .def("element_dtype", &aot::Arg::element_dtype)
      .def("channel_format", &aot::Arg::dtype);

  py::class_<Node>(m, "Node");  // NOLINT(bugprone-unused-raii)

  py::class_<Sequential, Node>(m, "Sequential")
      .def(py::init<GraphBuilder *>())
      .def("append", &Sequential::append)
      .def("dispatch", &Sequential::dispatch, py::arg("kernel"),
           py::arg("args"), py::arg("label") = "")
      .def("dispatch_indirect", &Sequential::dispatch_indirect,
           py::arg("kernel"), py::arg("args"),
           py::arg("dispatch_packet"), py::arg("label") = "");

  py::class_<GraphBuilder>(m, "GraphBuilder")
      .def(py::init<>())
      .def("dispatch", &GraphBuilder::dispatch, py::arg("kernel"),
           py::arg("args"), py::arg("label") = "")
      .def("dispatch_indirect", &GraphBuilder::dispatch_indirect,
           py::arg("kernel"), py::arg("args"), py::arg("dispatch_packet"),
           py::arg("label") = "")
      .def("dispatch_cuda_bounded", &GraphBuilder::dispatch_cuda_bounded,
           py::arg("kernel"), py::arg("args"), py::arg("extent"),
           py::arg("capacity"), py::arg("block_dim"), py::arg("adaptive_grid"),
           py::arg("grouped_update") = false, py::arg("label") = "")
      .def("dispatch_cpu_bounded", &GraphBuilder::dispatch_cpu_bounded,
           py::arg("kernel"), py::arg("args"), py::arg("extent"),
           py::arg("capacity"), py::arg("label") = "")
      .def(
          "_dispatch_cuda_cusparse_spmv_capture_recipe",
          [](GraphBuilder &builder, const py::object &matrix, Program *program,
             const aot::Arg &input, const aot::Arg &output) {
            builder.dispatch_cuda_capture_cusparse_spmv(
                matrix.cast<SparseMatrix *>(), program, input, output);
          },
          py::arg("matrix"), py::arg("program"), py::arg("input"),
          py::arg("output"))
      .def(
          "_dispatch_cuda_cusparse_spmm_capture_recipe",
          [](GraphBuilder &builder, const py::object &matrix, Program *program,
             const aot::Arg &input, const aot::Arg &output, int rhs_count,
             int algorithm) {
            auto *csr = dynamic_cast<CuSparseMatrix *>(
                matrix.cast<SparseMatrix *>());
            TI_ERROR_IF(csr == nullptr,
                        "CUDA cuSPARSE SpMM capture supports scalar CSR "
                        "matrices only.");
            builder.dispatch_cuda_capture_cusparse_spmm(
                csr, program, input, output, rhs_count, algorithm);
          },
          py::arg("matrix"), py::arg("program"), py::arg("input"),
          py::arg("output"), py::arg("rhs_count"), py::arg("algorithm"))
      .def(
          "_dispatch_cuda_cusparse_spmm_owned_capture_recipe",
          [](GraphBuilder &builder, const py::object &matrix, Program *program,
             const aot::Arg &input, const aot::Arg &output, int rhs_count,
             int algorithm, std::int64_t expected_workspace) {
            auto *csr =
                dynamic_cast<CuSparseMatrix *>(matrix.cast<SparseMatrix *>());
            TI_ERROR_IF(csr == nullptr,
                        "CUDA SpMM ownership requires a scalar CSR matrix.");
            builder.dispatch_cuda_capture_cusparse_spmm(
                csr, program, input, output, rhs_count, algorithm, true,
                expected_workspace);
          },
          py::arg("matrix"), py::arg("program"), py::arg("input"),
          py::arg("output"), py::arg("rhs_count"), py::arg("algorithm"),
          py::arg("expected_workspace") = -1)
      .def(
          "_dispatch_cuda_cusparse_triangular_capture_recipe",
          [](GraphBuilder &builder, const py::object &matrix, Program *program,
             const aot::Arg &input, const aot::Arg &output, int rhs_count,
             int fill_mode, bool unit_diagonal, bool transpose) {
            auto *csr = dynamic_cast<CuSparseMatrix *>(
                matrix.cast<SparseMatrix *>());
            TI_ERROR_IF(csr == nullptr,
                        "CUDA cuSPARSE triangular capture supports scalar "
                        "CSR matrices only.");
            builder.dispatch_cuda_capture_cusparse_triangular(
                csr, program, input, output, rhs_count, fill_mode,
                unit_diagonal, transpose);
          },
          py::arg("matrix"), py::arg("program"), py::arg("input"),
          py::arg("output"), py::arg("rhs_count"), py::arg("fill_mode"),
          py::arg("unit_diagonal"), py::arg("transpose"))
      .def("_dispatch_cuda_cufft_capture_recipe",
           &GraphBuilder::dispatch_cuda_capture_cufft, py::arg("plan_handle"),
           py::arg("program"), py::arg("input"), py::arg("output"),
           py::arg("direction"), py::arg("input_scalars"),
           py::arg("output_scalars"))
      .def("_dispatch_cuda_capture_description",
           &GraphBuilder::dispatch_cuda_capture_description, py::arg("program"),
           py::arg("kind"), py::arg("arguments"))
      .def("_dispatch_cuda_addon_capture_recipe",
           &GraphBuilder::dispatch_cuda_capture_addon, py::arg("program"),
           py::arg("invoke_address"), py::arg("payload"),
           py::arg("stream_offset"), py::arg("arguments"),
           py::arg("pointer_offsets"), py::arg("scalar_counts"),
           py::arg("writable"), py::arg("error_address") = 0)
      .def("_dispatch_cuda_capture_command",
           &GraphBuilder::dispatch_cuda_capture_command)
      .def("_dispatch_cuda_image_update",
           [](GraphBuilder &builder, Program *program, const aot::Arg &pixels,
              const aot::Arg &image, BufferFormat format, uint32_t level,
              std::array<uint32_t, 2> offset,
              std::optional<std::array<uint32_t, 2>> extent) {
             builder.dispatch_cuda_capture_command(
                 make_cuda_image_update_command(program, pixels, image, format,
                                                level, offset, extent),
                 {pixels, image});
           })
      .def("_dispatch_cuda_scan_capture_recipe",
           &GraphBuilder::dispatch_cuda_capture_scan, py::arg("program"),
           py::arg("values"), py::arg("workspace"), py::arg("num_items"),
           py::arg("value_type"))
      .def("_dispatch_cuda_cublaslt_capture_recipe",
           &GraphBuilder::dispatch_cuda_capture_cublaslt, py::arg("program"),
           py::arg("plan"), py::arg("arguments"))
      .def("_dispatch_cuda_cutensor_capture_recipe",
           &GraphBuilder::dispatch_cuda_capture_cutensor, py::arg("program"),
           py::arg("plan"), py::arg("arguments"))
      .def("_dispatch_cuda_cusparselt_capture_recipe",
           &GraphBuilder::dispatch_cuda_capture_cusparselt, py::arg("program"),
           py::arg("plan"), py::arg("arguments"))
      .def("_dispatch_cuda_cudss_capture_recipe",
           &GraphBuilder::dispatch_cuda_capture_cudss, py::arg("program"),
           py::arg("handle"), py::arg("numeric_phase"), py::arg("arguments"))
      .def("_dispatch_cuda_cudss_capture_group",
           &GraphBuilder::dispatch_cuda_capture_cudss, py::arg("program"),
           py::arg("handle"), py::arg("numeric_phase"), py::arg("arguments"))
      .def("compile", &GraphBuilder::compile)
      .def("_enable_two_map_composer", &GraphBuilder::enable_two_map_composer)
      .def("_set_map_composer_max_group_size",
           &GraphBuilder::set_map_composer_max_group_size)
      .def("_set_map_composer_allowed_groups",
           &GraphBuilder::set_map_composer_allowed_groups)
      .def("_set_parallel_dispatch_groups",
           &GraphBuilder::set_parallel_dispatch_groups)
      .def("create_sequential", &GraphBuilder::new_sequential_node,
           py::return_value_policy::reference)
      .def("seq", &GraphBuilder::seq, py::return_value_policy::reference);
}

}  // namespace taichi::lang_bindings
