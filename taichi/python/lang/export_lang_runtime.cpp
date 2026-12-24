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
#ifdef TI_WITH_VULKAN
#include "taichi/runtime/gfx/aot_module_builder_impl.h"
#endif

#if TI_WITH_LLVM
#include "taichi/runtime/llvm/llvm_aot_module_builder.h"
#include "taichi/runtime/llvm/unified_aot_module_builder.h"
#include "taichi/codegen/llvm/unified_kernel_reader.h"
#include "taichi/codegen/llvm/unified_bitcode.h"
#include "llvm/Config/llvm-config.h"
#endif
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
#ifdef TI_WITH_RUNTIME_C_API
#include "taichi/runtime/aot_runtime_client.h"
#ifdef TI_WITH_VULKAN
#include "taichi/runtime/vulkan_execution_domain.h"
#endif
#ifdef TI_WITH_CUDA
#include "taichi/runtime/cuda/execution_domain.h"
#endif
#endif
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
#if defined(TI_WITH_CUDA)
#include "taichi/rhi/cuda/cuda_context.h"
#include "taichi/runtime/cuda/cuda_artifact_provider.h"
#include "taichi/runtime/cuda/cuda_compileiq_protocol.h"
#include "taichi/runtime/cuda/graph_binding_frame.h"
#include "taichi/runtime/cuda/graph_memory_pool.h"
#include "taichi/runtime/cuda/kernel_launcher.h"
#endif
#if defined(TI_WITH_VULKAN)
#include "taichi/codegen/spirv/compiled_kernel_data.h"
#include "taichi/rhi/vulkan/vulkan_device.h"
#include "taichi/rhi/vulkan/vulkan_pipeline_diagnostics.h"
#endif
#include "taichi/python/lang/export_lang_bindings.h"
#include "taichi/python/lang/export_lang_metadata.h"

namespace taichi::lang_bindings {
using namespace taichi::lang;

void bind_runtime_clients(py::module &m) {
#ifdef TI_WITH_RUNTIME_C_API
  using lang::AotRuntimeClient;
#ifdef TI_WITH_CUDA
  py::class_<lang::cuda::ExecutionDomain,
             std::shared_ptr<lang::cuda::ExecutionDomain>>(
      m, "_CudaExecutionDomain");
#endif
#ifdef TI_WITH_VULKAN
  py::class_<lang::vulkan::ExecutionDomain,
             std::shared_ptr<lang::vulkan::ExecutionDomain>>(
      m, "_VulkanExecutionDomain");
#endif
  py::class_<AotRuntimeClient, std::shared_ptr<AotRuntimeClient>>(
      m, "_AotRuntimeClient")
      .def("__enter__", &AotRuntimeClient::enter,
           py::call_guard<py::gil_scoped_release>())
      .def("__exit__",
           [](AotRuntimeClient &client, py::handle, py::handle, py::handle) {
             py::gil_scoped_release release;
             client.leave();
           })
      .def("close", &AotRuntimeClient::close,
           py::call_guard<py::gil_scoped_release>())
      .def("import_ndarray", &AotRuntimeClient::import_ndarray,
           py::call_guard<py::gil_scoped_release>())
      .def("import_dense_view", &AotRuntimeClient::import_dense_view,
           py::call_guard<py::gil_scoped_release>())
      .def("import_texture", &AotRuntimeClient::import_texture,
           py::call_guard<py::gil_scoped_release>())
      .def("import_acceleration_structure",
           &AotRuntimeClient::import_acceleration_structure,
           py::call_guard<py::gil_scoped_release>())
      .def("import_jit_kernels", &AotRuntimeClient::import_jit_kernels,
           py::arg("kernels"), py::arg("data") = AotRuntimeClient::JitDataPayloads{},
           py::call_guard<py::gil_scoped_release>())
#ifdef TI_WITH_CUDA
      .def("execution_domain", &AotRuntimeClient::execution_domain,
           py::call_guard<py::gil_scoped_release>())
#endif
#ifdef TI_WITH_VULKAN
      .def("vulkan_execution_domain", &AotRuntimeClient::vulkan_execution_domain,
           py::call_guard<py::gil_scoped_release>())
#endif
      .def_property_readonly("closed", &AotRuntimeClient::closed)
      .def("fault_snapshot", [](const AotRuntimeClient &client) {
        return runtime_fault_snapshot_to_dict(client.fault_snapshot());
      })
      .def_property_readonly("handle", &AotRuntimeClient::handle)
      .def_property_readonly("device_identity",
                             &AotRuntimeClient::device_identity)
      .def_property_readonly("arch", &AotRuntimeClient::arch);
  m.def("_borrow_aot_runtime", &AotRuntimeClient::create,
        py::call_guard<py::gil_scoped_release>());
  m.def("_borrow_aot_completion", &lang::borrow_aot_completion,
        py::call_guard<py::gil_scoped_release>());
  m.def("_publish_aot_completion", &lang::publish_aot_completion,
        py::call_guard<py::gil_scoped_release>());
#endif
  m.def("_compile_graph_segmented_reduce_values",
        [](lang::Program &program, lang::Kernel *reduction,
           const std::vector<lang::aot::Arg> &reduction_args,
           lang::Kernel *producer, const std::vector<lang::aot::Arg> &producer_args,
           lang::Kernel *consumer, const std::vector<lang::aot::Arg> &consumer_args,
           int consumer_input) {
          auto tree_guard = program.acquire_snode_tree_lifecycle_read_guard();
          TI_ERROR_IF(reduction == nullptr || reduction->program != &program,
                      "Graph value fusion requires the active source program");
          return lang::compile_graph_segmented_reduce_values(
              program.compile_config(), {reduction, reduction_args},
              {producer, producer_args}, {consumer, consumer_args}, consumer_input);
        }, py::keep_alive<0, 1>(), py::arg("program"), py::arg("reduction"),
        py::arg("reduction_args"), py::arg("producer") = nullptr,
        py::arg("producer_args") = std::vector<lang::aot::Arg>{},
        py::arg("consumer") = nullptr,
        py::arg("consumer_args") = std::vector<lang::aot::Arg>{},
        py::arg("consumer_input") = -1);
  m.def("_compose_cuda_block_while",
        [](lang::Program &program, const lang::aot::CompiledGraph &chunk,
           const std::string &predicate, int budget) {
          auto guard = program.acquire_snode_tree_lifecycle_read_guard();
          return lang::compose_cuda_while_tail(program, chunk, predicate, budget);
        }, py::keep_alive<0, 1>());
  m.def("_compose_cuda_guarded_iteration",
        [](lang::Program &program, const lang::aot::CompiledGraph &chunk,
           const std::string &predicate) {
          auto guard = program.acquire_snode_tree_lifecycle_read_guard();
          return lang::compose_cuda_while_tail(program, chunk, predicate);
        }, py::keep_alive<0, 1>());
  m.def("_compose_cuda_while_tail",
        [](lang::Program &program, const lang::aot::CompiledGraph &chunk) {
          auto guard = program.acquire_snode_tree_lifecycle_read_guard();
          return lang::compose_cuda_while_tail(program, chunk);
        }, py::keep_alive<0, 1>());
  m.def("_graph_overwrites_snapshot_scalars",
        [](lang::Kernel *kernel, const std::vector<int> &outputs) {
          if (!kernel || !kernel->program) {
            return false;
          }
          auto guard = kernel->program->acquire_snode_tree_lifecycle_read_guard();
          return lang::graph_overwrites_snapshot_scalars(
              kernel->program->compile_config(), kernel, outputs);
        });
  m.def("_graph_pointwise_value_program", [](lang::Kernel *kernel) {
    TI_ERROR_IF(kernel == nullptr, "Value-program query received a null kernel");
    auto tree_guard = kernel->program->acquire_snode_tree_lifecycle_read_guard();
    const auto program = lang::inspect_graph_pointwise_value_program(
        kernel->program->compile_config(), kernel);
    py::dict result;
    result["contract"] = "pointwise-integer32-preoffload";
    result["available"] = program.available;
    result["blocker"] = program.blocker;
    result["metadata"] = graph_kernel_metadata_to_python(program.metadata);
    result["output_argument"] = program.output_argument;
    result["output_runtime_affine"] = program.output_runtime_affine;
    result["result"] = program.result;
    py::list nodes;
    for (const auto &node : program.nodes) {
      py::dict item;
      using Kind = lang::GraphValueNode::Kind;
      const char *kind = "constant";
      switch (node.kind) {
        case Kind::constant: break;
        case Kind::index: kind = "index"; break;
        case Kind::scalar_argument: kind = "scalar_argument"; break;
        case Kind::array_load: kind = "array_load"; break;
        case Kind::unary: kind = "unary"; break;
        case Kind::binary: kind = "binary"; break;
      }
      item["kind"] = kind;
      item["dtype"] = node.dtype->to_string();
      item["operands"] = node.operands;
      item["argument"] = node.argument;
      item["constant_bits"] = node.constant_bits;
      item["runtime_affine"] = node.runtime_affine;
      item["operation"] = node.kind == Kind::unary ?
          unary_op_type_name(node.unary_op) : node.kind == Kind::binary ?
          binary_op_type_name(node.binary_op) : "";
      nodes.append(std::move(item));
    }
    result["nodes"] = std::move(nodes);
    return result;
  });
  m.def("_cuda_scan_capture_workspace_bytes", &lang::cuda_scan_capture_workspace_bytes);
  py::class_<lang::CudaCublasLtCapturePlan>(m, "_CudaCublasLtCapturePlan")
      .def(py::init<>())
      .def_static("supports_binding_frames", []() { return true; })
      .def_readwrite("execute_address", &lang::CudaCublasLtCapturePlan::execute_address)
      .def_readwrite("error_address", &lang::CudaCublasLtCapturePlan::error_address)
      .def_readwrite("plan_handle", &lang::CudaCublasLtCapturePlan::plan_handle)
      .def_readwrite("shapes", &lang::CudaCublasLtCapturePlan::shapes)
      .def_readwrite("workspace_bytes", &lang::CudaCublasLtCapturePlan::workspace_bytes);

  py::class_<CudaCutensorCapturePlan>(m, "_CudaCutensorCapturePlan")
      .def(py::init<>())
      .def_static("supports_binding_frames", []() { return true; })
      .def_readwrite("execute_address", &CudaCutensorCapturePlan::execute_address)
      .def_readwrite("handle", &CudaCutensorCapturePlan::handle)
      .def_readwrite("shapes", &CudaCutensorCapturePlan::shapes)
      .def_readwrite("workspace_bytes", &CudaCutensorCapturePlan::workspace_bytes)
      .def_readwrite("alignment_bytes", &CudaCutensorCapturePlan::alignment_bytes)
      .def_readwrite("output_alias_compatible",
                     &CudaCutensorCapturePlan::output_alias_compatible)
      .def_readwrite("alpha", &CudaCutensorCapturePlan::alpha)
      .def_readwrite("beta", &CudaCutensorCapturePlan::beta);

  py::class_<CudaCusparseLtCapturePlan>(m, "_CudaCusparseLtCapturePlan")
      .def(py::init<>())
      .def_static("supports_binding_frames", []() { return true; })
      .def_readwrite("compress_address", &CudaCusparseLtCapturePlan::compress_address)
      .def_readwrite("execute_address", &CudaCusparseLtCapturePlan::execute_address)
      .def_readwrite("handle", &CudaCusparseLtCapturePlan::handle)
      .def_readwrite("m", &CudaCusparseLtCapturePlan::m)
      .def_readwrite("n", &CudaCusparseLtCapturePlan::n)
      .def_readwrite("k", &CudaCusparseLtCapturePlan::k)
      .def_readwrite("matmul_count", &CudaCusparseLtCapturePlan::matmul_count)
      .def_readwrite("compressed_bytes", &CudaCusparseLtCapturePlan::compressed_bytes)
      .def_readwrite("compression_buffer_bytes",
                     &CudaCusparseLtCapturePlan::compression_buffer_bytes)
      .def_readwrite("workspace_bytes", &CudaCusparseLtCapturePlan::workspace_bytes)
      .def_readwrite("alignment_bytes", &CudaCusparseLtCapturePlan::alignment_bytes)
      .def_readwrite("recompress", &CudaCusparseLtCapturePlan::recompress)
      .def_readwrite("alpha", &CudaCusparseLtCapturePlan::alpha)
      .def_readwrite("beta", &CudaCusparseLtCapturePlan::beta);
}

}  // namespace taichi::lang_bindings
