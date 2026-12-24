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

py::dict offloaded_task_manifest_to_python(
    const lang::OffloadedTaskManifest &task) {
  py::dict item;
  item["task_id"] = task.task_id;
  item["logical_task_id"] = task.logical_task_id;
  item["optimization_spec_id"] = task.optimization_spec_id;
  item["device_range_dispatch_version"] = task.device_range_dispatch_version;
  item["requested_range_dispatch"] = task.requested_range_dispatch;
  item["task_name"] = task.task_name;
  item["backend"] = arch_name(task.arch);
  item["task_index"] = task.task_index;
  item["task_type"] = lang::offloaded_task_type_name(task.task_type);
  auto set_optional = [&](const char *name, const auto &value) {
    if (value.has_value()) {
      item[name] = *value;
    } else {
      item[name] = py::none();
    }
  };
  set_optional("requested_grid_size", task.requested_grid_size);
  set_optional("requested_block_size", task.requested_block_size);
  item["source_block_size_explicit"] = task.source_block_size_explicit;
  item["requested_thread_local_mode"] = task.requested_thread_local_mode;
  item["requested_cuda_min_blocks_per_sm"] =
      task.requested_cuda_min_blocks_per_sm;
  set_optional("requested_cuda_max_registers",
               task.requested_cuda_max_registers);
  set_optional("requested_grid_residency_waves",
               task.requested_grid_residency_waves);
  item["requested_range_work_per_thread_target"] =
      task.requested_range_work_per_thread_target;
  item["requested_memory_strategy"] = task.requested_memory_strategy;
  item["requested_sparse_list_policy"] =
      task.requested_sparse_list_policy;
  set_optional("selected_grid_size", task.selected_grid_size);
  set_optional("selected_block_size", task.selected_block_size);
  set_optional("actual_grid_size", task.actual_grid_size);
  set_optional("actual_block_size", task.actual_block_size);
  item["actual_geometry_kind"] = task.actual_geometry_kind;
  item["actual_geometry_reason"] = task.actual_geometry_reason;
  item["range_mapping"] = task.range_mapping;
  set_optional("staged_external_arg_index", task.staged_external_arg_index);
  set_optional("staged_halo_low", task.staged_halo_low);
  set_optional("staged_halo_high", task.staged_halo_high);
  item["staged_external_arg_indices"] = task.staged_external_arg_indices;
  item["staged_halo_lows"] = task.staged_halo_lows;
  item["staged_halo_highs"] = task.staged_halo_highs;
  item["staged_byte_offsets"] = task.staged_byte_offsets;
  item["staged_element_bytes"] = task.staged_element_bytes;
  item["staged_scalar_bytes"] = task.staged_scalar_bytes;
  item["staged_element_shapes"] = task.staged_element_shapes;
  item["staged_iteration_shape"] = task.staged_iteration_shape;
  item["staged_iteration_origin"] = task.staged_iteration_origin;
  item["staged_tile_shape"] = task.staged_tile_shape;
  item["staged_halo_lows_nd"] = task.staged_halo_lows_nd;
  item["staged_halo_highs_nd"] = task.staged_halo_highs_nd;
  item["staged_access_offsets"] = task.staged_access_offsets;
  item["sparse_list_op"] = task.sparse_list_op;
  item["sparse_list_snode_id"] = task.sparse_list_snode_id;
  item["sparse_list_parent_snode_id"] = task.sparse_list_parent_snode_id;
  set_optional("sparse_list_parent_grid_bound",
               task.sparse_list_parent_grid_bound);
  item["may_mutate_sparse_topology"] = task.may_mutate_sparse_topology;
  item["sparse_mutation_snode_id"] = task.sparse_mutation_snode_id;
  if (task.constant_range_size.has_value()) {
    item["constant_range_size"] = *task.constant_range_size;
  } else {
    item["constant_range_size"] = py::none();
  }
  if (task.range_bounds) {
    const auto bound = [](const lang::RangeBound &value) {
      py::dict result;
      switch (value.kind) {
        case lang::RangeBoundKind::constant_i32:
          result["kind"] = "constant_i32";
          break;
        case lang::RangeBoundKind::global_tmp_i32:
          result["kind"] = "global_tmp_i32";
          break;
        default:
          result["kind"] = "unknown";
          break;
      }
      result["value"] = value.kind == lang::RangeBoundKind::unknown
                            ? py::object(py::none())
                            : py::object(py::int_(value.value));
      return result;
    };
    py::dict bounds;
    bounds["begin"] = bound(task.range_bounds->begin);
    bounds["end"] = bound(task.range_bounds->end);
    bounds["empty_group_elision"] =
        lang::empty_range_group_proof_name(task.range_bounds->empty_group_elision);
    bounds["host_launch"] = py::none();
    if (task.range_bounds->host_launch) {
      const auto host_bound = [](const lang::HostRangeBound &value) {
        py::dict result;
        result["factor"] = value.factor;
        result["offsets"] = value.offsets;
        result["shape_product"] = value.shape_product;
        result["scale"] = value.scale;
        result["bias"] = value.bias;
        result["input_min"] = value.input_min;
        result["input_max"] = value.input_max;
        py::list program;
        for (const auto &node : value.program) {
          py::dict instruction;
          instruction["op"] = static_cast<int>(node.op);
          instruction["immediate"] = node.immediate;
          instruction["lhs"] = node.lhs;
          instruction["rhs"] = node.rhs;
          instruction["offset"] = node.offset;
          instruction["condition"] = node.condition;
          program.append(instruction);
        }
        result["program"] = program;
        return result;
      };
      py::dict host;
      host["begin"] = host_bound(task.range_bounds->host_launch->begin);
      host["end"] = host_bound(task.range_bounds->host_launch->end);
      bounds["host_launch"] = host;
    }
    item["range_bounds"] = bounds;
  } else {
    item["range_bounds"] = py::none();
  }
  item["static_shared_bytes"] = task.static_shared_bytes;
  item["dynamic_shared_bytes"] = task.dynamic_shared_bytes;
  item["dynamic_shared_bytes_runtime"] = task.dynamic_shared_bytes_runtime;
  item["thread_local_bytes"] = task.thread_local_bytes;
  return item;
}

lang::OffloadedTaskManifest overlay_execution_plan_launch_requests(
    const lang::OffloadedTaskManifest &compiled_task,
    const lang::Kernel *kernel) {
  auto task = compiled_task;
  if (kernel == nullptr ||
      !kernel->get_offload_execution_plan().has_value()) {
    return task;
  }
  const auto &spec = kernel->offload_task_optimization_spec(
      task.task_index, task.task_type);
  if (spec.grid_residency_waves > 0) {
    task.requested_grid_residency_waves = spec.grid_residency_waves;
  } else {
    task.requested_grid_residency_waves.reset();
  }
  task.requested_range_work_per_thread_target =
      spec.range_work_per_thread_target;
  task.requested_range_dispatch = spec.device_range_dispatch ? "device" : "fixed";
  if (spec.device_range_dispatch) {
    task.actual_grid_size.reset();
    task.actual_geometry_kind = "device_range_recording";
    task.actual_geometry_reason = "recording reads this task's range snapshot on device";
  }
  task.requested_memory_strategy = spec.memory_strategy;
  task.requested_sparse_list_policy = spec.sparse_list_policy;
  if (spec.sparse_list_policy == "parent_capacity_bound" &&
      task.sparse_list_parent_grid_bound.has_value() &&
      task.selected_grid_size.has_value()) {
    const auto resolved = std::min(*task.sparse_list_parent_grid_bound,
                                   *task.selected_grid_size);
    task.actual_grid_size = resolved;
    task.actual_geometry_kind = "sparse_parent_capacity_bound";
    task.actual_geometry_reason =
        "the complete sparse traversal plan capped listgen CTAs by the "
        "compiler-proven parent-list capacity";
  }
  return task;
}

py::dict graph_kernel_metadata_to_python(
    const lang::GraphKernelMetadata &metadata,
    bool include_footprints) {
  py::dict item;
  item["version"] = metadata.version;
  item["available"] = metadata.available;
  item["opaque"] = metadata.opaque;
  item["elementwise"] = metadata.elementwise;
  item["synchronization"] = metadata.synchronization;
  item["blocker"] = metadata.blocker;
  item["side_effects"] = metadata.side_effects;
  py::dict domain;
  domain["kind"] = metadata.iteration_domain.kind;
  domain["arg_id"] = metadata.iteration_domain.arg_id;
  domain["axis"] = metadata.iteration_domain.axis;
  domain["begin"] = metadata.iteration_domain.begin;
  domain["end"] = metadata.iteration_domain.end;
  domain["logical_shape"] = metadata.iteration_domain.logical_shape;
  domain["logical_origin"] = metadata.iteration_domain.logical_origin;
  item["iteration_domain"] = std::move(domain);
  py::list effects;
  for (const auto &effect : metadata.effects) {
    py::dict encoded;
    encoded["resource_kind"] = effect.resource_kind;
    encoded["arg_id"] = effect.arg_id;
    encoded["snode_tree_id"] = effect.snode_tree_id;
    encoded["snode_id"] = effect.snode_id;
    encoded["is_grad"] = effect.is_grad;
    encoded["access"] = effect.access;
    if (include_footprints) {
      py::dict footprint;
      footprint["pattern"] = effect.footprint.pattern;
      footprint["iteration_rank"] = effect.footprint.iteration_rank;
      footprint["affine_coefficients"] =
          effect.footprint.affine_coefficients;
      footprint["affine_index_offsets"] =
          effect.footprint.affine_index_offsets;
      footprint["affine_offsets"] = effect.footprint.affine_offsets;
      footprint["halo"] = effect.footprint.halo;
      footprint["contiguous_axis"] = effect.footprint.contiguous_axis;
      footprint["reuse_class"] = effect.footprint.reuse_class;
      encoded["footprint"] = std::move(footprint);
    }
    effects.append(std::move(encoded));
  }
  item["effects"] = std::move(effects);
  return item;
}

// Only the cold Graph IR bridge uses these shared views. The diagnostic
// _dispatch_metadata API continues to return independent mutable snapshots.
py::object freeze_graph_ir_metadata(py::handle value) {
  if (py::isinstance<py::dict>(value)) {
    py::dict frozen;
    for (const auto &entry : py::reinterpret_borrow<py::dict>(value)) {
      frozen[entry.first] = freeze_graph_ir_metadata(entry.second);
    }
    return py::reinterpret_steal<py::object>(PyDictProxy_New(frozen.ptr()));
  }
  if (py::isinstance<py::list>(value)) {
    const auto items = py::reinterpret_borrow<py::list>(value);
    py::tuple frozen(items.size());
    for (std::size_t i = 0; i < items.size(); ++i) {
      frozen[i] = freeze_graph_ir_metadata(items[i]);
    }
    return std::move(frozen);
  }
  return py::reinterpret_borrow<py::object>(value);
}

py::list graph_dispatch_metadata_to_python(const lang::aot::CompiledGraph &graph,
                                           bool for_ir) {
  using namespace lang;
  py::list result;
  std::unordered_map<const GraphKernelMetadata *, py::dict> metadata_views;
  auto append = [&](const std::string &kernel_name,
                    const std::string &dispatch_label,
                    const std::vector<aot::Arg> &args,
                    const std::shared_ptr<const GraphKernelMetadata> &metadata,
                    std::uint64_t logical_dispatch_id,
                    const std::string &logical_kernel_identity) {
    static const GraphKernelMetadata unavailable;
    const auto *key = metadata ? metadata.get() : &unavailable;
    py::dict item;
    if (for_ir) {
      auto found = metadata_views.find(key);
      if (found == metadata_views.end()) {
        // The IR consumer does not read footprints. Full diagnostics and
        // recipe consumers still use the independent, complete snapshot.
        py::dict shared;
        for (const auto &entry : graph_kernel_metadata_to_python(*key, false)) {
          shared[entry.first] = freeze_graph_ir_metadata(entry.second);
        }
        found = metadata_views.emplace(key, std::move(shared)).first;
      }
      item = py::reinterpret_steal<py::dict>(PyDict_Copy(found->second.ptr()));
    } else {
      item = graph_kernel_metadata_to_python(*key);
    }
    item["kernel_name"] = kernel_name;
    item["dispatch_label"] = dispatch_label;
    item["logical_kernel_identity"] = logical_kernel_identity;
    item["logical_dispatch_id"] =
        logical_dispatch_id ==
                std::numeric_limits<std::uint64_t>::max()
            ? py::none()
            : py::cast(logical_dispatch_id);
    py::list symbolic_args;
    for (const auto &arg : args) {
      py::dict encoded;
      encoded["name"] = arg.name;
      encoded["tag"] = static_cast<int>(arg.tag);
      symbolic_args.append(std::move(encoded));
    }
    item["symbolic_args"] = for_ir ? freeze_graph_ir_metadata(symbolic_args)
                                   : py::object(std::move(symbolic_args));
    if (for_ir) {
      result.append(py::reinterpret_steal<py::object>(PyDictProxy_New(item.ptr())));
    } else {
      result.append(std::move(item));
    }
  };
  for (const auto &dispatch : graph.dispatches) {
    if (dispatch.source_dispatches.empty()) {
      append(dispatch.kernel_name, dispatch.dispatch_label,
             dispatch.symbolic_args,
             dispatch.graph_metadata,
             std::numeric_limits<std::uint64_t>::max(), "");
      continue;
    }
    for (const auto &source : dispatch.source_dispatches) {
      append(source.kernel_name, source.dispatch_label,
             source.symbolic_args,
             source.graph_metadata, source.logical_dispatch_id,
             source.logical_kernel_identity);
    }
  }
  return result;
}

const char *autodiff_mode_name(AutodiffMode mode) {
  switch (mode) {
    case AutodiffMode::kNone:
      return "primal";
    case AutodiffMode::kForward:
      return "forward";
    case AutodiffMode::kReverse:
      return "adjoint";
    case AutodiffMode::kCheckAutodiffValid:
      return "validation";
  }
  return "unknown";
}

#if defined(TI_WITH_VULKAN)
const char *spirv_buffer_type_name(
    lang::spirv::TaskAttributes::BufferType type) {
  using BufferType = lang::spirv::TaskAttributes::BufferType;
  switch (type) {
    case BufferType::Root:
      return "root";
    case BufferType::GlobalTmps:
      return "global_tmps";
    case BufferType::Args:
      return "args";
    case BufferType::Rets:
      return "rets";
    case BufferType::ListGen:
      return "listgen";
    case BufferType::ExtArr:
      return "external_array";
    case BufferType::ArgPack:
      return "argpack";
    case BufferType::NodeAllocatorPool:
      return "node_allocator_pool";
    case BufferType::HashOverflow:
      return "hash_overflow";
  }
  return "unknown";
}

const char *spirv_buffer_access_name(std::uint32_t access) {
  using BufferBind = lang::spirv::TaskAttributes::BufferBind;
  if (access == BufferBind::kAccessRead) {
    return "read";
  }
  if (access == BufferBind::kAccessWrite) {
    return "write";
  }
  if (access == BufferBind::kAccessReadWrite) {
    return "read_write";
  }
  return "opaque";
}

py::dict spirv_task_metadata_to_python(
    const lang::spirv::TaskAttributes &task) {
  py::dict metadata;
  metadata["entry_point"] = task.name;
  metadata["local_size"] =
      py::make_tuple(task.advisory_num_threads_per_group, 1, 1);
  py::list bindings;
  for (const auto &binding : task.buffer_binds) {
    py::dict encoded;
    encoded["kind"] = "storage_buffer";
    encoded["buffer_type"] = spirv_buffer_type_name(binding.buffer.type);
    encoded["logical_path"] = binding.buffer.root_id;
    encoded["binding"] = binding.binding;
    encoded["chunk_count"] = binding.chunk_count;
    encoded["access"] = spirv_buffer_access_name(binding.access);
    bindings.append(std::move(encoded));
  }
  for (const auto &binding : task.texture_binds) {
    py::dict encoded;
    encoded["kind"] =
        binding.is_storage ? "storage_image" : "sampled_image";
    encoded["buffer_type"] =
        binding.is_storage ? "storage_image" : "sampled_image";
    encoded["logical_path"] = binding.arg_id;
    encoded["binding"] = binding.binding;
    encoded["chunk_count"] = 0;
    encoded["access"] = binding.is_storage ? "read_write" : "read";
    bindings.append(std::move(encoded));
  }
  for (const auto &binding : task.acceleration_structure_binds) {
    py::dict encoded;
    encoded["kind"] = "acceleration_structure";
    encoded["buffer_type"] = "acceleration_structure";
    encoded["logical_path"] = binding.arg_id;
    encoded["binding"] = binding.binding;
    encoded["chunk_count"] = 0;
    encoded["access"] = "read";
    bindings.append(std::move(encoded));
  }
  metadata["bindings"] = std::move(bindings);
  return metadata;
}
#endif

py::dict compiled_kernel_gpu_semantics_to_python(
    const lang::KernelExecutionHandle &execution,
    AutodiffMode autodiff_mode,
    const lang::Kernel *kernel,
    const lang::aot::CompiledDispatch *graph_dispatch,
    std::size_t graph_dispatch_index) {
  const auto &compiled = execution.compiled();
  const auto &registration = execution.registration();
  const auto backend = compiled.arch();
  py::dict result;
  result["backend"] = arch_name(backend);
  result["kernel_identity"] = compiled.kernel_identity();
  result["logical_kernel_identity"] = compiled.logical_kernel_identity();
  result["optimization_spec_identity"] =
      compiled.optimization_spec_identity();
  result["autodiff_role"] = autodiff_mode_name(autodiff_mode);
  result["graph_metadata"] =
      graph_kernel_metadata_to_python(compiled.graph_metadata());
  result["regular_handle_registered"] = registration.get_handle().has_value();
  result["graph_masked_handle_registered"] =
      registration.get_graph_masked_handle().has_value();
  if (graph_dispatch != nullptr) {
    result["graph_dispatch_index"] = graph_dispatch_index;
    result["graph_kernel_name"] = graph_dispatch->kernel_name;
    result["graph_dispatch_label"] = graph_dispatch->dispatch_label;
    result["graph_indirect"] =
        graph_dispatch->indirect_dispatch_arg.has_value();
    result["graph_source_dispatch_count"] =
        std::max<std::size_t>(1, graph_dispatch->source_dispatches.size());
  }
#if defined(TI_WITH_VULKAN)
  const lang::spirv::CompiledKernelData *spirv_compiled = nullptr;
  if (backend == Arch::vulkan) {
    spirv_compiled =
        dynamic_cast<const lang::spirv::CompiledKernelData *>(&compiled);
    TI_ERROR_IF(spirv_compiled == nullptr,
                "Vulkan GPU semantics require SPIR-V compiled data");
  }
#endif
  py::list tasks;
  const auto manifest = compiled.task_manifest();
  for (std::size_t index = 0; index < manifest.size(); ++index) {
    const auto task =
        overlay_execution_plan_launch_requests(manifest[index], kernel);
    auto encoded = offloaded_task_manifest_to_python(task);
    if (graph_dispatch != nullptr) {
      encoded["graph_dispatch_index"] = graph_dispatch_index;
      encoded["graph_kernel_name"] = graph_dispatch->kernel_name;
      encoded["graph_dispatch_label"] = graph_dispatch->dispatch_label;
      encoded["graph_indirect"] =
          graph_dispatch->indirect_dispatch_arg.has_value();
      encoded["graph_source_dispatch_count"] =
          std::max<std::size_t>(1, graph_dispatch->source_dispatches.size());
      if (graph_dispatch->indirect_dispatch_arg.has_value()) {
        encoded["actual_grid_size"] = py::none();
        encoded["actual_block_size"] = py::none();
        encoded["actual_geometry_kind"] = "runtime_indirect";
        encoded["actual_geometry_reason"] =
            "the device-owned dispatch packet determines geometry for each "
            "invocation without host readback";
      }
    }
#if defined(TI_WITH_VULKAN)
    if (spirv_compiled != nullptr) {
      const auto &attributes = spirv_compiled->get_internal_data()
                                   .metadata.kernel_attribs.tasks_attribs;
      TI_ERROR_IF(attributes.size() != manifest.size(),
                  "Vulkan task metadata count mismatch");
      encoded["backend_metadata"] =
          spirv_task_metadata_to_python(attributes[index]);
    }
#endif
    tasks.append(std::move(encoded));
  }
  result["tasks"] = std::move(tasks);
  return result;
}

py::dict runtime_fault_snapshot_to_dict(const lang::RuntimeFaultSnapshot &snapshot) {
  py::dict result;
  result["state"] = lang::runtime_lifecycle_state_name(snapshot.state);
  result["first_fatal_faults"] = snapshot.first_fault ? 1 : 0;
  result["rejected_submissions"] = snapshot.rejected_submissions;
  if (snapshot.first_fault) {
    const auto &fault = *snapshot.first_fault;
    py::dict first;
    first["backend"] = arch_name(fault.backend);
    first["backend_code"] = fault.backend_code;
    first["sequence"] = fault.submission_sequence;
    first["operation"] = fault.operation;
    first["message"] = fault.message;
    result["first_fault"] = std::move(first);
  } else {
    result["first_fault"] = py::none();
  }
  return result;
}

}  // namespace taichi::lang_bindings
