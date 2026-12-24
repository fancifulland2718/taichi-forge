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

namespace taichi::lang_bindings {
using namespace taichi::lang;

void bind_program_lifecycle(ProgramBinding &program) {
  program
      .def("_collect_unused_kernel_definitions",
           &Program::collect_unused_kernel_definitions,
           py::arg("force") = false,
           py::call_guard<py::gil_scoped_release>())
      .def("_debug_kernel_lifecycle_stats", [](Program &program) {
        const auto registered = [&] {
          py::gil_scoped_release release;
          return program.get_kernel_launcher().debug_registered_kernel_count();
        }();
        std::size_t live_definitions = 0;
        std::size_t retired_shells = 0;
        auto definitions_lock = program.acquire_kernel_definition_lock();
        for (const auto &kernel : program.kernels) {
          if (kernel->ir == nullptr) {
            ++retired_shells;
          } else {
            ++live_definitions;
          }
        }
        py::dict result;
        result["total_slots"] = program.kernels.size();
        result["live_definitions"] = live_definitions;
        result["retired_shells"] = retired_shells;
        result["retired_shell_inline_bytes_lower_bound"] =
            retired_shells * sizeof(Kernel);
        result["retired_shell_total_owned_bytes_reported"] = false;
        result["registered_executables"] = registered;
        return result;
      })
      .def("_set_kernel_executable_lifecycle_telemetry_enabled",
           &Program::set_kernel_executable_lifecycle_telemetry_enabled,
           py::arg("enabled"))
      .def("_debug_kernel_executable_lifecycle_stats",
           [](Program &program, bool reset) {
             const auto [stats, registered] = [&] {
               py::gil_scoped_release release;
               auto stats = program.debug_kernel_executable_lifecycle_statistics(reset);
               return std::make_pair(
                   std::move(stats),
                   program.get_kernel_launcher().debug_registered_kernel_count());
             }();
             py::dict result;
             result["schema_version"] = 1;
             result["enabled"] = stats.enabled;
             result["memory_cache_hits"] = stats.memory_cache_hits;
             result["loaded_cache_hits"] = stats.loaded_cache_hits;
             result["disk_loads"] = stats.disk_loads;
             result["compiler_invocations"] = stats.compiler_invocations;
             result["templates_installed"] = stats.templates_installed;
             result["templates_retired"] = stats.templates_retired;
             result["resident_templates"] = stats.resident_templates;
             result["in_progress_compiles"] = stats.in_progress_compiles;
             result["live_handles"] = stats.live_handles;
             result["pinned_handles"] = stats.pinned_handles;
             result["retired_handles"] = stats.retired_handles;
             result["retired_generation_bound_handles"] =
                 stats.retired_generation_bound_handles;
             result["relocatable_templates"] =
                 stats.relocatable_templates;
             result["relocatable_template_hits"] =
                 stats.relocatable_template_hits;
             result["relocatable_bindings_created"] =
                 stats.relocatable_bindings_created;
             result["relocatable_template_reclaims"] =
                 stats.relocatable_template_reclaims;
             result["handle_inline_bytes"] = stats.handle_inline_bytes;
             result["registered_executables"] = registered;
             return result;
           },
           py::arg("reset") = false)
      .def("_debug_kernel_registration_count", [](Program &program) {
        py::gil_scoped_release release;
        return program.get_kernel_launcher().debug_registered_kernel_count();
      })
      .def("_snode_tree_layout_fingerprint",
           &Program::snode_tree_layout_fingerprint_for)
      .def("_fixed_snode_tree_layout", &Program::fixed_snode_tree_layout_json)
      .def("_snode_executable_reuse_enabled",
           &Program::snode_executable_reuse_enabled)
      .def("_debug_snode_executable_reuse_capabilities",
           [](Program &program) {
             const Arch backend = program.compile_config().arch;
             const bool backend_qualified =
                 arch_is_cpu(backend) || backend == Arch::cuda ||
                 backend == Arch::vulkan;
             py::dict result;
             result["schema_version"] = 1;
             result["backend"] = arch_name(backend);
             result["rollback_switch"] =
                 "TI_ENABLE_SNODE_EXECUTABLE_REUSE";
             result["enabled"] =
                 program.snode_executable_reuse_enabled();
             result["stale_graph_retarget"] = false;
             result["root_dense"] =
                 backend_qualified ? "partially_relocatable"
                                   : "generation_bound";
             result["pointer"] = "generation_bound";
             result["bitmasked"] = "generation_bound";
             result["dynamic"] = "generation_bound";
             result["hash"] = "generation_bound";
             return result;
           })
      .def("_prepare_relocatable_kernel_template",
           &Program::prepare_relocatable_kernel_template,
           py::call_guard<py::gil_scoped_release>())
      .def("_register_relocatable_kernel_template_candidate",
           &Program::register_relocatable_kernel_template_candidate,
           py::call_guard<py::gil_scoped_release>())
      .def("_reclaim_relocatable_kernel_templates",
           &Program::reclaim_relocatable_kernel_templates,
           py::call_guard<py::gil_scoped_release>())
      .def("_debug_snode_field_mapping_count", [](Program &program) {
        return program.get_snode_to_fields()->size();
      })
      .def("_debug_snode_runtime_directory_stats", [](Program &program) {
        const auto snapshot =
            program.debug_snode_runtime_directory_statistics();
        py::dict result;
        result["available"] = snapshot.available;
        result["host_visible"] = snapshot.host_visible;
        result["capacity"] = snapshot.capacity;
        result["active_tree_count"] = snapshot.active_tree_count;
        result["reserved_bytes"] = snapshot.reserved_bytes;
        result["growth_events"] = snapshot.growth_events;
        return result;
      })
      .def("_debug_snode_metadata_stats", [](const Program &program) {
        const auto snapshot = program.debug_snode_metadata_statistics();
        py::dict result;
        result["tree_slots"] = snapshot.tree_slots;
        result["active_tree_count"] = snapshot.active_tree_count;
        result["retired_tree_shells"] = snapshot.retired_tree_shells;
        result["free_tree_ids"] = snapshot.free_tree_ids;
        result["active_snode_count"] = snapshot.active_snode_count;
        result["retired_snode_count"] = snapshot.retired_snode_count;
        result["tree_inline_bytes_lower_bound"] =
            snapshot.tree_inline_bytes_lower_bound;
        result["snode_inline_bytes_lower_bound"] =
            snapshot.snode_inline_bytes_lower_bound;
        result["generation_table_bytes"] = snapshot.generation_table_bytes;
        result["active_table_bytes"] = snapshot.active_table_bytes;
        result["global_snode_ids_issued"] = snapshot.global_snode_ids_issued;
        result["logical_bytes_are_lower_bounds"] = true;
        return result;
      })
      .def("_debug_sparse_snode_tree_stats",
           [](Program &program, int tree_id) {
             SparseSNodeTreeStatistics snapshot;
             {
               py::gil_scoped_release release;
               snapshot =
                   program.debug_sparse_snode_tree_statistics(tree_id);
             }
             const auto optional_counter =
                 [](const RuntimeOptionalCounter &counter) -> py::object {
               if (!counter.available) {
                 return py::none();
               }
               return py::int_(counter.value);
             };
             const auto &source = snapshot.memory;
             py::dict memory;
             memory["tree_owned_reserved_bytes"] =
                 optional_counter(source.tree_owned_reserved_bytes);
             memory["root_reserved_bytes"] =
                 optional_counter(source.root_reserved_bytes);
             memory["sparse_pool_reserved_bytes"] =
                 optional_counter(source.sparse_pool_reserved_bytes);
             memory["runtime_state_reserved_bytes"] =
                 optional_counter(source.runtime_state_reserved_bytes);
             memory["runtime_metadata_requested_bytes"] =
                 optional_counter(source.runtime_metadata_requested_bytes);
             memory["direct_ambient_requested_bytes"] =
                 optional_counter(source.direct_ambient_requested_bytes);
             memory["allocator_payload_reserved_bytes"] =
                 optional_counter(source.allocator_payload_reserved_bytes);
             memory["allocator_payload_used_bytes"] =
                 optional_counter(source.allocator_payload_used_bytes);
             memory["allocator_bookkeeping_reserved_bytes"] =
                 optional_counter(
                     source.allocator_bookkeeping_reserved_bytes);
             memory["active_list_reserved_bytes"] =
                 optional_counter(source.active_list_reserved_bytes);
             memory["active_list_used_bytes"] =
                 optional_counter(source.active_list_used_bytes);
             memory["allocator_in_use_elements"] =
                 optional_counter(source.allocator_in_use_elements);
             memory["allocator_free_elements"] =
                 optional_counter(source.allocator_free_elements);
             memory["allocator_recycled_elements"] =
                 optional_counter(source.allocator_recycled_elements);
             memory["shared_listgen_workspace_reserved_bytes"] =
                 optional_counter(
                     source.shared_listgen_workspace_reserved_bytes);
             memory["tree_owned_scope"] = source.tree_owned_scope;
             memory["runtime_resource_scope"] =
                 source.runtime_resource_scope;
             memory["shared_listgen_workspace_scope"] =
                 source.shared_listgen_workspace_scope;

             py::list listgen_nodes;
             std::uint64_t requests = 0;
             std::uint64_t rebuilds = 0;
             std::uint64_t reuse_hits = 0;
             std::uint64_t invalidations = 0;
             std::uint64_t resident_evictions = 0;
             std::uint64_t candidate_slots = 0;
             std::uint64_t scanned_elements = 0;
             std::uint64_t emitted_elements = 0;
             std::uint64_t serial_rebuilds = 0;
             std::uint64_t parallel_rebuilds = 0;
             bool candidate_slots_available = true;
             bool resident_evictions_available = true;
             bool scanned_elements_available = true;
             bool emitted_elements_available = true;
             bool serial_rebuilds_available = true;
             bool parallel_rebuilds_available = true;
             for (const auto &node : snapshot.listgen.nodes) {
               py::dict item;
               item["snode_id"] = node.snode_id;
               item["parent_snode_id"] = node.parent_snode_id;
               item["requests"] = node.requests;
               item["rebuilds"] = node.rebuilds;
               item["reuse_hits"] = node.reuse_hits;
               item["invalidations"] = node.invalidations;
               item["resident_evictions"] =
                   optional_counter(node.resident_evictions);
               item["candidate_slots_dispatched"] =
                   optional_counter(node.candidate_slots_dispatched);
               item["scanned_elements"] =
                   optional_counter(node.scanned_elements);
               item["emitted_elements"] =
                   optional_counter(node.emitted_elements);
               item["serial_rebuilds"] =
                   optional_counter(node.serial_rebuilds);
               item["parallel_rebuilds"] =
                   optional_counter(node.parallel_rebuilds);
               item["last_rebuild_reason"] = node.last_rebuild_reason;
               listgen_nodes.append(std::move(item));
               requests += node.requests;
               rebuilds += node.rebuilds;
               reuse_hits += node.reuse_hits;
               invalidations += node.invalidations;
               resident_evictions_available &=
                   node.resident_evictions.available;
               resident_evictions += node.resident_evictions.value;
               candidate_slots_available &=
                   node.candidate_slots_dispatched.available;
               candidate_slots += node.candidate_slots_dispatched.value;
               scanned_elements_available &= node.scanned_elements.available;
               scanned_elements += node.scanned_elements.value;
               emitted_elements_available &= node.emitted_elements.available;
               emitted_elements += node.emitted_elements.value;
               serial_rebuilds_available &= node.serial_rebuilds.available;
               serial_rebuilds += node.serial_rebuilds.value;
               parallel_rebuilds_available &= node.parallel_rebuilds.available;
               parallel_rebuilds += node.parallel_rebuilds.value;
             }
             py::dict listgen_totals;
             listgen_totals["requests"] = requests;
             listgen_totals["rebuilds"] = rebuilds;
             listgen_totals["reuse_hits"] = reuse_hits;
             listgen_totals["invalidations"] = invalidations;
             listgen_totals["resident_evictions"] =
                 resident_evictions_available && !snapshot.listgen.nodes.empty()
                     ? py::cast(resident_evictions)
                     : py::none();
             listgen_totals["candidate_slots_dispatched"] =
                 candidate_slots_available && !snapshot.listgen.nodes.empty()
                     ? py::cast(candidate_slots)
                     : py::none();
             listgen_totals["scanned_elements"] =
                 scanned_elements_available && !snapshot.listgen.nodes.empty()
                     ? py::cast(scanned_elements)
                     : py::none();
             listgen_totals["emitted_elements"] =
                 emitted_elements_available && !snapshot.listgen.nodes.empty()
                     ? py::cast(emitted_elements)
                     : py::none();
             listgen_totals["serial_rebuilds"] =
                 serial_rebuilds_available && !snapshot.listgen.nodes.empty()
                     ? py::cast(serial_rebuilds)
                     : py::none();
             listgen_totals["parallel_rebuilds"] =
                 parallel_rebuilds_available && !snapshot.listgen.nodes.empty()
                     ? py::cast(parallel_rebuilds)
                     : py::none();
             py::dict listgen;
             listgen["available"] = snapshot.listgen.available;
             listgen["totals"] = std::move(listgen_totals);
             listgen["nodes"] = std::move(listgen_nodes);

             py::dict result;
             result["schema_version"] = 1;
             result["tree_id"] = snapshot.tree_id;
             result["generation"] = snapshot.generation;
             result["layout_fingerprint"] = snapshot.layout_fingerprint;
             result["backend"] = arch_name(snapshot.backend);
             result["memory"] = std::move(memory);
             result["listgen"] = std::move(listgen);
             return result;
           })
      .def("_debug_reset_sparse_listgen_stats",
           &Program::debug_reset_sparse_listgen_statistics,
           py::call_guard<py::gil_scoped_release>())
      .def("materialize_runtime", &Program::materialize_runtime)
      .def("make_aot_module_builder",
           py::overload_cast<Arch, const std::vector<std::string> &, const std::string &>(
               &Program::make_aot_module_builder),
           py::arg("arch"), py::arg("caps"), py::arg("artifact_format") = "")
      .def("get_snode_tree_size", &Program::get_snode_tree_size)
      .def("get_active_snode_tree_ids", &Program::get_active_snode_tree_ids)
      .def("_materialize_compiled_snode_tree",
           &Program::materialize_compiled_snode_tree)
      .def("get_snode_root", &Program::get_snode_root,
           py::return_value_policy::reference)
      .def(
          "create_kernel",
          [](Program *program, const std::function<void(Kernel *)> &body,
             const std::string &name, AutodiffMode autodiff_mode) {
            Kernel *kernel;
            {
              py::gil_scoped_release release;
              kernel = &program->kernel(body, name, autodiff_mode);
            }
            std::unique_ptr<std::shared_ptr<void>> lease;
            {
              auto lock = program->acquire_kernel_definition_lock();
              lease = std::make_unique<std::shared_ptr<void>>(
                  kernel->enable_definition_reclamation());
            }
            py::capsule owner(lease.get(), [](void *ptr) {
              delete static_cast<std::shared_ptr<void> *>(ptr);
            });
            lease.release();
            auto wrapper = py::cast(kernel, py::return_value_policy::reference);
            py::detail::keep_alive_impl(wrapper, owner);
            return wrapper;
          })
      .def("create_function", &Program::create_function,
           py::return_value_policy::reference);
}

}  // namespace taichi::lang_bindings
