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
namespace taichi {
bool test_threading();

}  // namespace taichi

namespace taichi::lang {

std::string libdevice_path();

namespace irpass {
void get_fs_inner_stats(uint64_t *entries,
                        uint64_t *noop_returns,
                        uint64_t *total_iterations);
void reset_fs_inner_stats();
}  // namespace irpass

}  // namespace taichi::lang
#include "taichi/python/lang/export_lang_bindings.h"
#include "taichi/python/lang/export_lang_metadata.h"

namespace taichi::lang_bindings {
using namespace taichi::lang;
#ifdef TI_WITH_VULKAN
py::dict spirv_task_metadata_to_python(
    const lang::spirv::TaskAttributes &task);
#endif

void bind_program_compiler(ProgramBinding &program) {
  program
      .def(py::init<>())
      .def("_vulkan_graphics_shader_as_available", &Program::vulkan_ray_query_available)
      .def("config", &Program::compile_config,
           py::return_value_policy::reference)
      .def("sync_kernel_profiler",
           [](Program *program) {
             program->ensure_runtime_submission_allowed("kernel profiler query");
             // Vulkan publishes sampled records only on GfxRuntime drain.
#if defined(TI_WITH_VULKAN)
             if (program->compile_config().arch == Arch::vulkan) {
               auto *device = dynamic_cast<vulkan::VulkanDevice *>(
                   program->get_compute_device());
               if (device && device->profiler_has_unpublished_records())
                 program->synchronize();
               return;
             }
#endif
             program->profiler->sync();
           }, py::call_guard<py::gil_scoped_release>())
      .def("_kernel_profiler_config", [](Program *program) {
        py::dict config;
        if (auto *profiler = program->profiler.get()) {
          config["sample_every"] = profiler->sample_every();
          config["sampling_opportunities"] = profiler->sampling_opportunities();
          config["timing_available"] = profiler->timing_available();
          config["timestamp_valid_bits"] = profiler->timestamp_bits();
          config["timestamp_period_ns"] = profiler->timestamp_period_ns();
          config["record_capacity"] = profiler->record_capacity();
        }
        return config;
      })
      .def("_runtime_sequence_snapshot", [](const Program &program) {
        auto domain = program.runtime_fault_domain();
        return py::make_tuple(domain->program_domain(),
                              domain->next_submission_sequence() - 1);
      })
      .def("update_kernel_profiler",
           [](Program *program) { program->profiler->update(); })
      .def("clear_kernel_profiler",
           [](Program *program) { program->profiler->clear(); })
      .def("query_kernel_profile_info",
           [](Program *program, const std::string &name) {
             return program->query_kernel_profile_info(name);
           })
      .def("get_kernel_profiler_records",
           [](Program *program) {
             return program->profiler->get_traced_records();
           })
      .def(
          "get_kernel_profiler_device_name",
          [](Program *program) { return program->profiler->get_device_name(); })
      .def("reinit_kernel_profiler_with_metrics",
           [](Program *program, const std::vector<std::string> metrics) {
             return program->profiler->reinit_with_metrics(metrics);
           })
      .def("kernel_profiler_total_time",
           [](Program *program) { return program->profiler->get_total_time(); })
      .def("_kernel_cache_key_no_compile",
           [](Program &program, Kernel *kernel) {
             TI_ERROR_IF(kernel == nullptr,
                         "Kernel cache-key query received a null kernel");
             auto tree_guard =
                 program.acquire_snode_tree_lifecycle_read_guard();
             const auto request = resolve_kernel_compile_request(
                 program.compile_config(), program.get_device_caps(),
                 kernel->get_compile_tier_override());
             return kernel->get_or_create_kernel_key_for_cache(
                 request.config(), request.device_caps());
           })
      .def("_kernel_task_manifest",
           [](Program &program, Kernel *kernel) {
             TI_ERROR_IF(kernel == nullptr,
                         "Task manifest query received a null kernel");
             auto tree_guard =
                 program.acquire_snode_tree_lifecycle_read_guard();
             const auto &compiled = program.compile_kernel(
                 program.compile_config(), program.get_device_caps(),
                 *kernel);
             py::list result;
             for (const auto &task : compiled.task_manifest()) {
               result.append(offloaded_task_manifest_to_python(
                   overlay_execution_plan_launch_requests(task, kernel)));
             }
             return result;
           })
      .def("_kernel_resource_effects",
           [](Program &program, Kernel *kernel) {
             TI_ERROR_IF(kernel == nullptr,
                         "Resource effect query received a null kernel");
             auto tree_guard = program.acquire_snode_tree_lifecycle_read_guard();
             const auto &compiled = program.compile_kernel(
                 program.compile_config(), program.get_device_caps(), *kernel);
             return graph_kernel_metadata_to_python(compiled.graph_metadata(),
                                                    false);
           })
      .def("_kernel_vulkan_artifacts", [](Program &program, Kernel *kernel) {
        py::dict result;
#if defined(TI_WITH_VULKAN)
        TI_ERROR_IF(kernel == nullptr || program.compile_config().arch != Arch::vulkan,
                    "SPIR-V JIT artifacts require a Vulkan kernel");
        auto guard = program.acquire_snode_tree_lifecycle_read_guard();
        const auto request = resolve_kernel_compile_request(
            program.compile_config(), program.get_device_caps(), kernel->get_compile_tier_override());
        auto execution = program.compile_kernel_execution_handle(
            program.compile_config(), program.get_device_caps(), *kernel);
        const auto &compiled = execution->compiled();
        const auto &registration = execution->registration();
        const auto *spirv = dynamic_cast<const lang::spirv::CompiledKernelData *>(&compiled);
        TI_ERROR_IF(!spirv, "Vulkan kernel did not produce SPIR-V");
        py::list shaders;
        for (const auto &code : spirv->get_internal_data().src.spirv_src) {
          shaders.append(py::bytes(reinterpret_cast<const char *>(code.data()), code.size() * sizeof(uint32_t)));
        }
        result["shaders"] = shaders;
        result["metadata_json"] = liong::json::print(liong::json::serialize(spirv->get_internal_data().metadata));
        result["kernel_identity"] = compiled.kernel_identity();
        result["resolved_config"] = py::cast(request.config(), py::return_value_policy::copy);
        result["pipeline_registered"] = registration.get_handle().has_value();
#else
        TI_NOT_IMPLEMENTED
#endif
        return result;
      })
      .def("_vulkan_runtime_diagnostics", [](Program &program) {
        py::dict result;
#if defined(TI_WITH_VULKAN)
        TI_ERROR_IF(program.compile_config().arch != Arch::vulkan,
                    "Vulkan diagnostics require the Vulkan backend");
        auto *device = dynamic_cast<vulkan::VulkanDevice *>(program.get_compute_device());
        TI_ERROR_IF(!device, "Vulkan device is not materialized");
        result["device_json"] = vulkan::vulkan_device_identity_json(*device);
        result["pipeline_cache"] = program.get_gfx_runtime_for_borrowing()->pipeline_cache_diagnostics();
#else
        TI_NOT_IMPLEMENTED
#endif
        return result;
      })
      .def("_kernel_gpu_semantics_snapshot",
           [](Program &program, Kernel *kernel) {
             TI_ERROR_IF(kernel == nullptr,
                         "GPU semantics query received a null kernel");
             const auto backend = program.compile_config().arch;
             TI_ERROR_IF(backend != Arch::cuda && backend != Arch::vulkan,
                         "GPU semantics are supported only on CUDA and Vulkan, "
                         "not {}",
                         arch_name(backend));
             auto tree_guard =
                 program.acquire_snode_tree_lifecycle_read_guard();
             auto execution = program.compile_kernel_execution_handle(
                 program.compile_config(), program.get_device_caps(), *kernel);
             return compiled_kernel_gpu_semantics_to_python(
                 *execution, kernel->autodiff_mode, kernel);
           })
      .def("_kernel_gpu_artifact_qualification",
           [](Program &program, Kernel *kernel) {
             TI_ERROR_IF(kernel == nullptr,
                         "GPU artifact qualification received a null kernel");
             const auto backend = program.compile_config().arch;
             TI_ERROR_IF(backend != Arch::cuda && backend != Arch::vulkan,
                         "GPU artifact qualification is supported only on "
                         "CUDA and Vulkan, not {}",
                         arch_name(backend));
             auto tree_guard =
                 program.acquire_snode_tree_lifecycle_read_guard();
             auto execution = program.compile_kernel_execution_handle(
                 program.compile_config(), program.get_device_caps(), *kernel);
             const auto &compiled = execution->compiled();
             const auto &registration = execution->registration();
             py::dict result;
             result["backend"] = arch_name(backend);
             result["registered_before"] =
                 registration.get_handle().has_value();
             py::list tasks;
#if defined(TI_WITH_CUDA)
             if (backend == Arch::cuda) {
               const auto *llvm_compiled =
                   dynamic_cast<const LLVM::CompiledKernelData *>(&compiled);
               TI_ERROR_IF(
                   llvm_compiled == nullptr,
                   "CUDA artifact qualification requires LLVM compiled data");
               auto *launcher = dynamic_cast<cuda::KernelLauncher *>(
                   &program.get_kernel_launcher());
               TI_ERROR_IF(launcher == nullptr,
                           "CUDA artifact qualification requires the CUDA "
                           "kernel launcher");
               for (const auto &item : launcher->qualify_llvm_kernel_artifacts(
                        *llvm_compiled, registration)) {
                 py::dict encoded;
                 encoded["entry_point"] = item.entry_point;
                 encoded["function_identity"] =
                     py::int_(item.function_identity);
                 encoded["max_threads_per_block"] =
                     item.max_threads_per_block;
                 encoded["static_shared_memory_bytes"] =
                     item.static_shared_memory_bytes;
                 encoded["constant_memory_bytes"] =
                     item.constant_memory_bytes;
                 encoded["local_memory_bytes_per_thread"] =
                     item.local_memory_bytes_per_thread;
                 encoded["registers_per_thread"] =
                     item.registers_per_thread;
                 encoded["ptx_version"] = item.ptx_version;
                 encoded["binary_version"] = item.binary_version;
                 encoded["cache_mode_ca"] = item.cache_mode_ca;
                 encoded["max_dynamic_shared_bytes"] =
                     item.max_dynamic_shared_bytes;
                 encoded["preferred_shared_carveout"] =
                     item.preferred_shared_carveout;
                 encoded["block_dim"] = item.block_dim;
                 encoded["dynamic_shared_bytes"] =
                     item.dynamic_shared_bytes;
                 encoded["active_blocks_per_multiprocessor"] =
                     item.active_blocks_per_multiprocessor;
                 encoded["multiprocessor_count"] =
                     item.multiprocessor_count;
                 tasks.append(std::move(encoded));
               }
               result["provider"] = "cuda_driver";
               result["materialized"] = true;
             }
#endif
#if defined(TI_WITH_VULKAN)
             if (backend == Arch::vulkan) {
               const auto *spirv_compiled =
                   dynamic_cast<const lang::spirv::CompiledKernelData *>(
                       &compiled);
               TI_ERROR_IF(spirv_compiled == nullptr,
                           "Vulkan artifact qualification requires SPIR-V "
                           "compiled data");
               for (const auto &item : spirv_compiled->get_internal_data()
                                                .metadata.kernel_attribs
                                                .tasks_attribs) {
                 py::dict encoded = spirv_task_metadata_to_python(item);
                 encoded["pipeline_executable_statistics_available"] = false;
                 encoded["pipeline_executable_statistics_reason"] =
                     "no optional Vulkan pipeline executable provider is "
                     "installed";
                 tasks.append(std::move(encoded));
               }
               result["provider"] = "spirv_static_reflection";
               result["materialized"] = false;
             }
#endif
             result["registered_after"] = registration.get_handle().has_value();
             result["tasks"] = std::move(tasks);
             return result;
           })
      .def("_debug_gpu_artifact_qualification_stats", [](Program &program) {
        py::dict result;
        result["schema_version"] = 1;
        result["backend"] = arch_name(program.compile_config().arch);
#if defined(TI_WITH_CUDA)
        const auto stats =
            cuda::get_artifact_qualification_telemetry_snapshot();
        result["qualification_calls"] = stats.qualification_calls;
        result["registration_materializations"] =
            stats.registration_materializations;
        result["function_attribute_queries"] =
            stats.function_attribute_queries;
        result["occupancy_queries"] = stats.occupancy_queries;
#else
        result["qualification_calls"] = 0;
        result["registration_materializations"] = 0;
        result["function_attribute_queries"] = 0;
        result["occupancy_queries"] = 0;
#endif
        return result;
      })
      .def("_debug_snode_relocation_manifest",
           [](Program &program, Kernel *kernel) {
             TI_ERROR_IF(kernel == nullptr,
                         "SNode relocation manifest query received a null "
                         "kernel");
             std::vector<int> tree_ids;
             std::vector<OffloadedTaskManifest> tasks;
             std::string kernel_identity;
             Arch backend = program.compile_config().arch;
             SNodeRelocationDescriptor relocation;
             bool regular_handle_registered = false;
             bool graph_masked_handle_registered = false;
             {
               auto tree_guard =
                   program.acquire_snode_tree_lifecycle_read_guard();
               auto execution = program.compile_kernel_execution_handle(
                   program.compile_config(), program.get_device_caps(),
                   *kernel);
               const auto &compiled = execution->compiled();
               const auto &registration = execution->registration();
               tree_ids = compiled.snode_tree_ids();
               tasks = compiled.task_manifest();
               kernel_identity = compiled.kernel_identity();
               backend = compiled.arch();
               relocation = compiled.snode_relocation_descriptor();
               regular_handle_registered =
                   registration.get_handle().has_value();
               graph_masked_handle_registered =
                   registration.get_graph_masked_handle().has_value();
             }

             // The compiler/runtime descriptor is the product contract. This
             // binding only serializes it and adds the live generation
             // snapshot; it must not infer relocation admission itself.
             const auto dependencies =
                 program.snapshot_snode_tree_dependencies(tree_ids);
             py::dict result;
             result["schema_version"] = relocation.schema_version;
             result["purpose"] =
                 "relocatable_snode_executable_readiness";
             result["backend"] = arch_name(backend);
             result["kernel_identity"] = kernel_identity;
             result["has_snode_tree_dependencies"] =
                 relocation.has_snode_tree_dependencies;
             result["coverage"] = relocation.compiler_emitted
                                      ? "compiler_typed_relocation_contract"
                                      : "legacy_cache_fail_closed_contract";
             result["compiler_emitted"] = relocation.compiler_emitted;
             result["relocation_class"] = std::string(
                 snode_relocation_class_name(relocation.relocation_class));
             result["compiler_embedded_state_fully_classified"] =
                 relocation.compiler_embedded_state_fully_classified;
             result["reuse_admitted"] = relocation.reuse_admitted;
             result["regular_handle_registered"] =
                 regular_handle_registered;
             result["graph_masked_handle_registered"] =
                 graph_masked_handle_registered;

             py::list dependency_items;
             for (const auto &dependency : dependencies) {
               py::dict item;
               item["tree_id"] = dependency.tree_id;
               item["generation"] = dependency.generation;
               item["layout_fingerprint"] =
                   dependency.layout_fingerprint;
               item["binding_ownership"] = "generation";
               dependency_items.append(std::move(item));
             }
             result["tree_dependencies"] = std::move(dependency_items);

             py::list task_items;
             TI_ASSERT(tasks.size() == relocation.tasks.size());
             for (std::size_t index = 0; index < tasks.size(); ++index) {
               const auto &task = tasks[index];
               const auto &task_relocation = relocation.tasks[index];
               TI_ASSERT(task.task_index == task_relocation.task_index);
               TI_ASSERT(task.task_type == task_relocation.task_type);
               py::dict item = offloaded_task_manifest_to_python(task);
               py::list generation_state;
               for (const auto state :
                    task_relocation.generation_bound_state) {
                 generation_state.append(
                     std::string(snode_relocation_state_name(state)));
               }
               item["layout_code_candidate"] = true;
               item["relocation_class"] = std::string(
                   snode_relocation_class_name(
                       task_relocation.relocation_class));
               item["generation_bound_state"] =
                   std::move(generation_state);
               item["embedded_state_audited"] =
                   relocation.compiler_embedded_state_fully_classified;
               task_items.append(std::move(item));
             }
             result["tasks"] = std::move(task_items);

             py::list blockers;
             for (const auto blocker : relocation.blockers) {
               blockers.append(
                   std::string(snode_relocation_blocker_name(blocker)));
             }
             result["blockers"] = std::move(blockers);
             return result;
           })
      .def("_graph_task_manifest",
           [](Program &program, const aot::CompiledGraph &graph,
              bool include_external_commands) {
             auto tree_guard =
                 program.acquire_snode_tree_lifecycle_read_guard();
             py::list result;
             for (std::size_t dispatch_index = 0;
                  dispatch_index < graph.dispatches.size();
                  ++dispatch_index) {
               const auto &dispatch = graph.dispatches[dispatch_index];
               if (include_external_commands && dispatch.cuda_capture_command) {
                 // A vendor command has no Forge offload IR. Preserve its
                 // actual position without inventing a kernel/task geometry.
                 py::dict item;
                 item["external_command"] = dispatch.cuda_capture_command->kind();
                 item["dispatch_index"] = dispatch_index;
                 result.append(std::move(item));
                 continue;
               }
               TI_ERROR_IF(
                   dispatch.ti_kernel == nullptr,
                   "Task manifests are unavailable for AOT-only Graph "
                   "dispatch {} ({})",
                   dispatch_index, dispatch.kernel_name);
               const auto &compiled = program.compile_kernel(
                   program.compile_config(), program.get_device_caps(),
                   *dispatch.ti_kernel);
               for (const auto &task : compiled.task_manifest()) {
                 auto item = offloaded_task_manifest_to_python(
                     overlay_execution_plan_launch_requests(
                         task, dispatch.ti_kernel));
                 item["dispatch_index"] = dispatch_index;
                 item["kernel_name"] = dispatch.kernel_name;
                 item["dispatch_label"] = dispatch.dispatch_label;
                 item["indirect"] = dispatch.indirect_dispatch_arg.has_value();
                 item["source_dispatch_count"] =
                     std::max<std::size_t>(
                         1, dispatch.source_dispatches.size());
                 if (dispatch.indirect_dispatch_arg.has_value()) {
                   item["actual_grid_size"] = py::none();
                   item["actual_block_size"] = py::none();
                   item["actual_geometry_kind"] = "runtime_indirect";
                   item["actual_geometry_reason"] =
                       "the device-owned dispatch packet determines geometry "
                       "for each invocation without host readback";
                 }
                 result.append(std::move(item));
               }
             }
             return result;
           },
           py::arg("graph"), py::arg("include_external_commands") = false)
      .def("_graph_gpu_semantics_snapshot",
           [](Program &program, const aot::CompiledGraph &graph) {
             const auto backend = program.compile_config().arch;
             TI_ERROR_IF(backend != Arch::cuda && backend != Arch::vulkan,
                         "GPU executable-plan semantics are supported only "
                         "on CUDA and Vulkan, not {}",
                         arch_name(backend));
             auto tree_guard =
                 program.acquire_snode_tree_lifecycle_read_guard();
             py::dict result;
             result["backend"] = arch_name(backend);
             py::list segments;
             for (std::size_t dispatch_index = 0;
                  dispatch_index < graph.dispatches.size();
                  ++dispatch_index) {
               const auto &dispatch = graph.dispatches[dispatch_index];
               TI_ERROR_IF(
                   dispatch.ti_kernel == nullptr,
                   "GPU executable-plan semantics are unavailable for "
                   "AOT-only Graph dispatch {} ({})",
                   dispatch_index, dispatch.kernel_name);
               auto execution = dispatch.jit_execution_handle();
               if (!execution) {
                 execution = program.compile_kernel_execution_handle(
                     program.compile_config(), program.get_device_caps(),
                     *dispatch.ti_kernel);
               }
               TI_ERROR_IF(!execution->active(),
                           "Graph build artifact has retired");
               segments.append(compiled_kernel_gpu_semantics_to_python(
                   *execution, dispatch.ti_kernel->autodiff_mode,
                   dispatch.ti_kernel, &dispatch, dispatch_index));
             }
             result["segments"] = std::move(segments);
             return result;
           });
}

void bind_program_launch(ProgramBinding &program) {
  program
      .def("get_graphics_device",
           [](Program *program) { return program->get_graphics_device(); })
      .def("compile_kernel", &Program::compile_kernel,
           py::return_value_policy::reference)
      .def(
          "compile_kernels",
          [](Program *program, const CompileConfig &cfg,
             const std::vector<Kernel *> &kernels) {
            std::vector<const Kernel *> ks(kernels.begin(), kernels.end());
            program->compile_kernels(cfg, ks);
          },
          py::call_guard<py::gil_scoped_release>())
      .def("launch_kernel", &Program::launch_kernel)
      .def("compile_and_launch_kernel", &Program::compile_and_launch_kernel,
           py::call_guard<py::gil_scoped_release>())
      .def("_register_kernel_execution_plan",
           &Program::register_kernel_execution_plan,
           py::arg("compile_config"), py::arg("device_caps"),
           py::arg("kernel"),
           py::arg("allow_snode_tree_dependencies") = false,
           py::call_guard<py::gil_scoped_release>())
      .def("get_device_caps", &Program::get_device_caps);
}

}  // namespace taichi::lang_bindings
