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
#include "taichi/python/lang/export_lang_bindings.h"

namespace taichi::lang_bindings {
using namespace taichi::lang;

void bind_kernel(py::module &m) {
  py::class_<Kernel>(m, "Kernel")
      .def("_charge_specialization", &Kernel::charge_specialization)
      .def("_release_specialization_charge", &Kernel::release_specialization_charge)
      .def("_argpack_layout_json", [](Kernel *kernel, int argument) {
        TI_ERROR_IF(!kernel->program || kernel->definition_retired() || argument < 0,
                    "ArgPack layout requires a live compiled kernel argument");
        auto *program = kernel->program;
        auto guard = program->acquire_snode_tree_lifecycle_read_guard();
        const auto arch = program->compile_config().arch;
        TI_ERROR_IF(!arch_is_cpu(arch) && arch != Arch::cuda && arch != Arch::vulkan,
                    "ArgPack export layout requires CPU, CUDA or Vulkan");
        const auto layout = program->get_kernel_argument_data_layout();
        return aot::ArgPackLayout(
            *kernel, {argument}, arch == Arch::vulkan ? aot::ValueStorage::Gfx
                                                    : aot::ValueStorage::Host,
            [program, layout](const StructType *type) {
              return program->get_struct_type_with_data_layout(type, layout);
            }).to_json();
      })
      .def("no_activate",
           [](Kernel *self, SNode *snode) {
             // TODO(#2193): Also apply to @ti.func?
             self->no_activate.push_back(snode);
           })
      .def("insert_scalar_param", &Kernel::insert_scalar_param)
      .def("insert_value_param", &Kernel::insert_value_param)
      .def("record_argument_origin", &Kernel::record_argument_origin)
      .def("insert_arr_param", &Kernel::insert_arr_param)
      .def("insert_ndarray_param", &Kernel::insert_ndarray_param)
      .def("insert_texture_param", &Kernel::insert_texture_param)
      .def("insert_texture_collection_param", &Kernel::insert_texture_collection_param)
      .def("insert_pointer_param", &Kernel::insert_pointer_param)
      .def("insert_rw_texture_param", &Kernel::insert_rw_texture_param)
      .def("insert_acceleration_structure_param",
           &Kernel::insert_acceleration_structure_param)
      .def("insert_argpack_param_and_push",
           &Kernel::insert_argpack_param_and_push)
      .def("pop_argpack_stack", &Kernel::pop_argpack_stack)
      .def("insert_ret", &Kernel::insert_ret)
      .def("finalize_rets", &Kernel::finalize_rets)
      .def("finalize_params", &Kernel::finalize_params)
      .def("finish_argument_initialization",
           &Kernel::finish_argument_initialization)
      .def("make_launch_context", &Kernel::make_launch_context,
           py::arg("cpu_bounded_range") = false)
      .def("definition_retired", &Kernel::definition_retired)
      .def("_has_field_free_executable", [](const Kernel &kernel) {
        return kernel.snode_tree_dependency_state() ==
               Kernel::SNodeTreeDependencyState::none;
      })
      .def("set_compile_tier_override",
           &Kernel::set_compile_tier_override)
      .def("set_task_launch_policy", &Kernel::set_task_launch_policy)
      .def("_same_source_ir_as", [](const Kernel &kernel, const Kernel &other) {
        // Compare the existing pre-optimization cache bodies, not code-shaping
        // config or task topology. A late variant must not silently recapture
        // changed Python constants under an already frozen Graph definition.
        return kernel.has_cached_offline_cache_body() &&
               other.has_cached_offline_cache_body() &&
               kernel.get_cached_offline_cache_body() ==
                   other.get_cached_offline_cache_body();
      })
      .def("set_kernel_optimization_spec",
           &Kernel::set_kernel_optimization_spec)
      .def("set_offload_execution_plan",
           &Kernel::set_offload_execution_plan)
      .def("clear_compile_tier_override",
           &Kernel::clear_compile_tier_override)
      .def("get_compile_tier_override",
           [](Kernel *self) -> py::object {
             const auto &v = self->get_compile_tier_override();
             if (v.has_value()) {
               return py::cast(*v);
             }
             return py::none();
           })
      .def(
          "ast_builder",
          [](Kernel *self) -> ASTBuilder * {
            return &self->context->builder();
          },
          py::return_value_policy::reference_internal)
      .def("create_inline_function", &Kernel::create_inline_function,
           py::return_value_policy::reference_internal);

  py::class_<LaunchContextBuilder>(m, "KernelLaunchContext")
      .def("set_arg_int", &LaunchContextBuilder::set_arg_int)
      .def("set_arg_uint", &LaunchContextBuilder::set_arg_uint)
      .def("set_arg_float", &LaunchContextBuilder::set_arg_float)
      .def("set_struct_arg_int", &LaunchContextBuilder::set_struct_arg<int64>)
      .def("set_struct_arg_uint", &LaunchContextBuilder::set_struct_arg<uint64>)
      .def("set_struct_arg_float",
           &LaunchContextBuilder::set_struct_arg<double>)
      .def("set_arg_external_array_with_shape",
           &LaunchContextBuilder::set_arg_external_array_with_shape)
      .def("_set_arg_cuda_array",
           [](LaunchContextBuilder &ctx, const std::vector<int> &arg_id,
              uintptr_t ptr, uint64 size, const std::vector<int64> &shape) {
             ctx.set_arg_external_array_with_shape(arg_id, ptr, size, shape, 0);
             ctx.set_array_device_allocation_type(
                 arg_id, LaunchContextBuilder::DevAllocType::kCudaDevicePointer);
           })
      .def("set_arg_external_array_fortran",
           &LaunchContextBuilder::set_arg_external_array_fortran)
      .def("set_arg_argpack", &LaunchContextBuilder::set_arg_argpack)
      .def("_debug_set_argpack_resource_handle",
           [](LaunchContextBuilder &ctx, const std::vector<int> &arg_id,
              std::uint64_t domain, std::uint32_t kind, std::uint32_t index,
              std::uint32_t generation) {
             ctx.debug_set_argpack_resource_handle(
                 arg_id, RuntimeResourceHandle{domain, kind, index,
                                               generation});
           })
      .def("set_arg_ndarray", &LaunchContextBuilder::set_arg_ndarray)
      .def("set_arg_ndarray_with_grad",
           &LaunchContextBuilder::set_arg_ndarray_with_grad)
      .def("set_arg_dense_storage",
           &LaunchContextBuilder::set_arg_dense_storage)
      .def("set_arg_runtime_storage",
           &LaunchContextBuilder::set_arg_runtime_storage)
      .def("_debug_set_ndarray_resource_handle",
           [](LaunchContextBuilder &ctx, const std::vector<int> &arg_id,
              std::uint64_t domain, std::uint32_t kind, std::uint32_t index,
              std::uint32_t generation) {
             ctx.debug_set_ndarray_resource_handle(
                 arg_id, RuntimeResourceHandle{domain, kind, index,
                                               generation});
           })
      .def("set_arg_texture", &LaunchContextBuilder::set_arg_texture)
      .def("set_arg_texture_collection", &LaunchContextBuilder::set_arg_texture_collection)
      .def("set_arg_acceleration_structure",
           &LaunchContextBuilder::set_arg_acceleration_structure)
      .def("_debug_set_texture_resource_handle",
           [](LaunchContextBuilder &ctx, const std::vector<int> &arg_id,
              std::uint64_t domain, std::uint32_t kind, std::uint32_t index,
              std::uint32_t generation) {
             ctx.debug_set_texture_resource_handle(
                 arg_id, RuntimeResourceHandle{domain, kind, index,
                                               generation});
           })
      .def("set_arg_rw_texture", &LaunchContextBuilder::set_arg_rw_texture)
      .def("_set_cuda_grid_residency_waves",
           &LaunchContextBuilder::set_cuda_grid_residency_waves)
      .def("_set_cuda_range_work_per_thread_target",
           &LaunchContextBuilder::set_cuda_range_work_per_thread_target)
      .def("get_struct_ret_int", &LaunchContextBuilder::get_struct_ret_int)
      .def("get_struct_ret_uint", &LaunchContextBuilder::get_struct_ret_uint)
      .def("get_struct_ret_float", &LaunchContextBuilder::get_struct_ret_float);

  py::class_<Function>(m, "Function")
#if TI_WITH_LLVM
      .def("_emit_unified_value_function", [](Function &fn, bool simplify) {
        return py::bytes(LLVM::emit_unified_value_function(fn, simplify));
      })
#endif
      // Definition-package builders own private functions whose callers have
      // already been serialized. Retire their IR without deleting the stable
      // Program-owned function shell or touching executable/library payloads.
      .def("_retire_definition", &Function::retire_definition)
      .def("_definition_retired", &Function::definition_retired)
      .def("insert_scalar_param", &Function::insert_scalar_param)
      .def("insert_value_param", &Function::insert_value_param)
      .def("record_argument_origin", &Function::record_argument_origin)
      .def("insert_arr_param", &Function::insert_arr_param)
      .def("insert_ndarray_param", &Function::insert_ndarray_param)
      .def("insert_texture_param", &Function::insert_texture_param)
      .def("insert_texture_collection_param", &Function::insert_texture_collection_param)
      .def("insert_pointer_param", &Function::insert_pointer_param)
      .def("insert_rw_texture_param", &Function::insert_rw_texture_param)
      .def("insert_acceleration_structure_param",
           &Function::insert_acceleration_structure_param)
      .def("insert_ret", &Function::insert_ret)
      .def("set_inline_body", &Function::set_inline_body)
      .def("_set_backend_inline", &Function::set_backend_inline)
      .def("set_function_body",
           py::overload_cast<const std::function<void()> &>(
               &Function::set_function_body))
      .def("finalize_rets", &Function::finalize_rets)
      .def("finalize_params", &Function::finalize_params)
      .def("finish_argument_initialization",
           &Function::finish_argument_initialization)
      .def(
          "ast_builder",
          [](Function *self) -> ASTBuilder * {
            return &self->context->builder();
          },
          py::return_value_policy::reference);
}

}  // namespace taichi::lang_bindings
