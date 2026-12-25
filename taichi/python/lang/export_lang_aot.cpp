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

void bind_aot(py::module &m) {
  py::class_<KernelCompileOptions>(m, "KernelCompileOptions")
      .def(py::init<>())
      .def_readwrite("compile_tier", &KernelCompileOptions::compile_tier)
      .def_readwrite("advanced_optimization", &KernelCompileOptions::advanced_optimization)
      .def_readwrite("llvm_opt_level", &KernelCompileOptions::llvm_opt_level)
      .def_readwrite("external_optimization_level", &KernelCompileOptions::external_optimization_level)
      .def_readwrite("fast_math", &KernelCompileOptions::fast_math)
      .def_readwrite("full_simplify_global_iter_cap", &KernelCompileOptions::full_simplify_global_iter_cap);
  py::class_<AotModuleBuilder>(m, "AotModuleBuilder")
      .def("set_compile_options", &AotModuleBuilder::set_compile_options)
      .def("set_artifact_format", &AotModuleBuilder::set_artifact_format)
      .def("_build_object_key", [](AotModuleBuilder &builder, const std::string &name, Kernel *kernel) {
#ifdef TI_WITH_VULKAN
        if (auto *gfx = dynamic_cast<gfx::AotModuleBuilderImpl *>(&builder))
          return gfx->build_object_key(name, kernel);
#endif
#if TI_WITH_LLVM
        if (auto *llvm = dynamic_cast<LlvmAotModuleBuilder *>(&builder))
          return llvm->cpu_build_object_key(name, kernel);
        return LLVM::unified_build_object(builder, name);
#endif
        return std::string{};
      })
#ifdef TI_WITH_VULKAN
      .def("_relink_vulkan_value_functions",
           [](AotModuleBuilder &builder, const std::string &name,
              const std::string &key, const gfx::AotModuleBuilderImpl::ResolveValue &resolve,
              std::map<std::string, std::string> keys) {
             auto *gfx = dynamic_cast<gfx::AotModuleBuilderImpl *>(&builder);
             if (gfx && !keys.empty() &&
                 gfx->restore_build_object(name, key, resolve, &keys))
               return keys;
             return decltype(keys){};
           })
#endif
      .def("_restore_build_object", [](AotModuleBuilder &builder, const std::string &name, const std::string &key) {
#ifdef TI_WITH_VULKAN
        if (auto *gfx = dynamic_cast<gfx::AotModuleBuilderImpl *>(&builder))
          return gfx->restore_build_object(name, key);
#endif
#if TI_WITH_LLVM
        if (auto *llvm = dynamic_cast<LlvmAotModuleBuilder *>(&builder))
          return llvm->restore_cpu_build_object(name, key);
        return LLVM::restore_unified_build_object(builder, name, key);
#endif
        return false;
      })
#if TI_WITH_LLVM
      .def("_restore_build_object", &LLVM::restore_unified_storage_build_object)
      .def("_set_unified_build_directory", &LLVM::set_unified_build_directory)
      .def("_declare_unified_storage", &LLVM::declare_unified_storage,
           py::arg("root"), py::arg("parameters"), py::arg("binding_key") = "")
      .def("_add_unified_kernel",
           [](AotModuleBuilder &builder, Program &program, const std::string &name,
              const py::bytes &unit, const std::string &signature,
              const std::map<std::vector<int>, int> &constant_int_args,
              const LLVM::UnifiedUnitLoader &load_helper,
              const std::vector<std::vector<SNode *>> &storage) {
             std::string bytes = unit;
             py::gil_scoped_release release;
             auto kernel = LLVM::read_unified_kernel(program, name, bytes, signature,
                                                       constant_int_args, program.get_device_caps(), load_helper, storage);
             builder.add(name, kernel.get());
             builder.seal_kernel_export(name);
           }, py::arg("program"), py::arg("name"), py::arg("unit"), py::arg("signature"),
           py::arg("constant_int_args"), py::arg("load_helper") = py::none(),
           py::arg("storage") = std::vector<std::vector<SNode *>>{})
      .def("_set_ir_cleanup_for_testing",
           [](AotModuleBuilder &builder, bool enabled) {
             auto *llvm_builder =
                 dynamic_cast<LlvmAotModuleBuilder *>(&builder);
             TI_ERROR_IF(!llvm_builder,
                         "AOT IR cleanup requires an LLVM builder");
             llvm_builder->set_ir_cleanup_for_testing(enabled);
           })
#endif
      .def("add_field", &AotModuleBuilder::add_field)
      .def("add_ndarray_layout", &AotModuleBuilder::add_ndarray_layout)
      .def("add", &AotModuleBuilder::add)
      .def("_seal_kernel_export", &AotModuleBuilder::seal_kernel_export)
      .def("_enable_streaming_exports", &AotModuleBuilder::enable_streaming_exports)
      .def("_streaming_export_statistics", &AotModuleBuilder::streaming_export_statistics)
      .def("_kernel_resource_effects",
           [](AotModuleBuilder &builder, const std::string &name) {
             return graph_kernel_metadata_to_python(
                 builder.kernel_resource_effects(name), false);
           })
      .def("_add_with_launch_abi", &AotModuleBuilder::add_with_launch_abi)
      .def("add_kernel_template", &AotModuleBuilder::add_kernel_template)
      .def("add_graph", [](AotModuleBuilder *builder, const std::string &name,
                           const aot::CompiledGraph &graph) {
        py::dict entries;
        for (const auto &[entry, kernel] : builder->add_graph(name, graph)) {
          entries[py::str(entry)] =
              py::cast(kernel, py::return_value_policy::reference_internal,
                       py::cast(builder, py::return_value_policy::reference));
        }
        return entries;
      })
      .def("_used_snode_tree_ids", &AotModuleBuilder::used_snode_tree_ids)
      .def("_exported_snode_tree_bindings", &AotModuleBuilder::exported_snode_tree_bindings)
      .def("_add_root_storage_view", &AotModuleBuilder::add_root_storage_view)
      .def("_add_initial_root_data",
           [](AotModuleBuilder *builder,
              const std::vector<std::tuple<int, uint64_t, std::string>>
                  &entries) {
             std::vector<aot::InitialRootData> data;
             for (const auto &[tree, size, key] : entries) {
               data.push_back({tree, size, key});
             }
             builder->add_initial_root_data(data);
           })
#ifdef TI_WITH_VULKAN
      .def("_dump_vulkan_package",
           [](const AotModuleBuilder &builder, const std::string &path,
              const std::map<std::string, std::string> &labels) {
             dynamic_cast<const gfx::AotModuleBuilderImpl &>(builder)
                 .dump_vulkan_package(path, labels);
           })
#endif
      .def("dump", &AotModuleBuilder::dump);
}

}  // namespace taichi::lang_bindings
