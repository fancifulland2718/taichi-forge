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

namespace taichi::lang_bindings {
using namespace taichi::lang;

void bind_language_types(py::module &m) {
  py::register_exception<TaichiTypeError>(m, "TaichiTypeError",
                                          PyExc_TypeError);
  py::register_exception<TaichiSyntaxError>(m, "TaichiSyntaxError",
                                            PyExc_SyntaxError);
  py::register_exception<TaichiIndexError>(m, "TaichiIndexError",
                                           PyExc_IndexError);
  py::register_exception<TaichiRuntimeError>(m, "TaichiRuntimeError",
                                             PyExc_RuntimeError);
  py::register_exception<TaichiAssertionError>(m, "TaichiAssertionError",
                                               PyExc_AssertionError);
  py::enum_<Arch>(m, "Arch", py::arithmetic())
#define PER_ARCH(x) .value(#x, Arch::x)
#include "taichi/inc/archs.inc.h"
#undef PER_ARCH
      .export_values();

  m.def("arch_name", arch_name);
  m.def("arch_from_name", arch_from_name);
  m.def("native_operation_capabilities",
        [](Arch arch, const std::string &kind, std::uint32_t version) {
          if (kind.empty() || kind.find('\0') != std::string::npos || !version)
            throw std::invalid_argument("Invalid native operation identity");
          const auto *capability =
              native_operation_registry().find(kind, version, arch);
          return capability ? static_cast<std::uint32_t>(capability->mode) : 0u;
        });

  py::enum_<SNodeType>(m, "SNodeType", py::arithmetic())
#define PER_SNODE(x) .value(#x, SNodeType::x)
#include "taichi/inc/snodes.inc.h"
#undef PER_SNODE
      .export_values();

  py::enum_<Extension>(m, "Extension", py::arithmetic())
#define PER_EXTENSION(x) .value(#x, Extension::x)
#include "taichi/inc/extensions.inc.h"
#undef PER_EXTENSION
      .export_values();

  py::enum_<ExternalArrayLayout>(m, "Layout", py::arithmetic())
      .value("AOS", ExternalArrayLayout::kAOS)
      .value("SOA", ExternalArrayLayout::kSOA)
      .value("NULL", ExternalArrayLayout::kNull)
      .export_values();

  py::enum_<AutodiffMode>(m, "AutodiffMode", py::arithmetic())
      .value("NONE", AutodiffMode::kNone)
      .value("VALIDATION", AutodiffMode::kCheckAutodiffValid)
      .value("FORWARD", AutodiffMode::kForward)
      .value("REVERSE", AutodiffMode::kReverse)
      .export_values();

  py::enum_<SNodeGradType>(m, "SNodeGradType", py::arithmetic())
      .value("PRIMAL", SNodeGradType::kPrimal)
      .value("ADJOINT", SNodeGradType::kAdjoint)
      .value("DUAL", SNodeGradType::kDual)
      .value("ADJOINT_CHECKBIT", SNodeGradType::kAdjointCheckbit)
      .export_values();

  py::enum_<BoundaryMode>(m, "BoundaryMode", py::arithmetic())
      .value("UNSAFE", BoundaryMode::kUnsafe)
      .value("CLAMP", BoundaryMode::kClamp)
      .export_values();

  // TODO(type): This should be removed
  py::class_<DataType>(m, "DataType")
      .def(py::init<Type *>())
      .def(py::self == py::self)
      .def("__hash__", &DataType::hash)
      .def("to_string", &DataType::to_string)
      .def("__str__", &DataType::to_string)
      .def("shape", &DataType::get_shape)
      .def("element_type", &DataType::get_element_type)
      .def("ptr_removed", &DataType::ptr_removed)
      .def(
          "get_ptr", [](DataType *dtype) -> Type * { return *dtype; },
          py::return_value_policy::reference)
      .def("__call__",
           [](DataType *dtype, py::args args, const py::kwargs &kwargs) {
             // Defining __call__ here to make DataType callable in Python,
             // which enables us to write `typing.Tuple[ti.i32, ti.i32]`.
             throw TaichiSyntaxError(
                 "Taichi data types cannot be called outside Taichi kernels.");
           })
      .def(py::pickle(
          [](const DataType &dt) {
            // Note: this only works for primitive types, which is fine for now.
            auto primitive =
                dynamic_cast<const PrimitiveType *>((const Type *)dt);
            TI_ASSERT(primitive);
            return py::make_tuple((std::size_t)primitive->type);
          },
          [](py::tuple t) {
            if (t.size() != 1)
              throw std::runtime_error("Invalid state!");

            DataType dt =
                PrimitiveType::get((PrimitiveTypeID)(t[0].cast<std::size_t>()));

            return dt;
          }));

  py::class_<DebugInfo>(m, "DebugInfo")
      .def(py::init<>())
      .def(py::init<std::string>())
      .def(py::init<>())
      .def_readwrite("tb", &DebugInfo::tb)
      .def_readwrite("src_loc", &DebugInfo::src_loc);

#define TI_COMPILE_OPTION_PROPERTY(field)                                     \
  .def_property(#field,                                                      \
                [](const CompileConfig &cfg) { return cfg.field; },           \
                [](CompileConfig &cfg, decltype(CompileConfig::field) value) { \
                  cfg.field = std::move(value);                             \
                  cfg.set_option_source(                                    \
                      CompileOption::field, CompileOptionSource::direct_assignment); \
                })
  py::class_<CompileConfig>(m, "CompileConfig")
      .def(py::init<>())
      .def_readwrite("arch", &CompileConfig::arch)
      .def_readwrite("opt_level", &CompileConfig::opt_level)
      TI_COMPILE_OPTION_PROPERTY(llvm_opt_level)
      TI_COMPILE_OPTION_PROPERTY(compile_tier)
      .def_readwrite("spirv_parallel_codegen",
                     &CompileConfig::spirv_parallel_codegen)
      .def_readwrite("spirv_skip_loop_unroll",
                     &CompileConfig::spirv_skip_loop_unroll)
      .def_readwrite("vulkan_cas32_add_zero",
                     &CompileConfig::vulkan_cas32_add_zero)
      .def_readwrite("vulkan_sparse_experimental",
                     &CompileConfig::vulkan_sparse_experimental)
      .def_readwrite("vulkan_quant_experimental",
                     &CompileConfig::vulkan_quant_experimental)
      .def_readwrite("hash_snode_experimental",
                     &CompileConfig::hash_snode_experimental)
      .def_readwrite("hash_snode_default_load_factor",
                     &CompileConfig::hash_snode_default_load_factor)
      .def_readwrite("hash_snode_active_list",
                     &CompileConfig::hash_snode_active_list)
      .def_readwrite("hash_snode_diagnostics",
                     &CompileConfig::hash_snode_diagnostics)
      .def_readwrite("hash_snode_compact_child_pool",
                     &CompileConfig::hash_snode_compact_child_pool)
      .def_readwrite("spirv_disabled_passes",
                     &CompileConfig::spirv_disabled_passes)
      .def_readwrite("spirv_adaptive_opt",
            &CompileConfig::spirv_adaptive_opt)
      .def_readwrite("spirv_adaptive_opt_threshold",
            &CompileConfig::spirv_adaptive_opt_threshold)
      .def_readwrite("compile_dag_scheduler",
                     &CompileConfig::compile_dag_scheduler)
      .def_readwrite("vulkan_pointer_freelist",
                     &CompileConfig::vulkan_pointer_freelist)
      .def_readwrite("vulkan_pointer_ambient_zone",
                     &CompileConfig::vulkan_pointer_ambient_zone)
      .def_readwrite("vulkan_pointer_cas_marker",
                     &CompileConfig::vulkan_pointer_cas_marker)
      .def_readwrite("vulkan_pointer_pool_fraction",
                     &CompileConfig::vulkan_pointer_pool_fraction)
      .def_readwrite("vulkan_pointer_independent_pool",
                     &CompileConfig::vulkan_pointer_independent_pool)
      .def_readwrite("vulkan_pointer_allocator_kind",
                     &CompileConfig::vulkan_pointer_allocator_kind)
      .def_readwrite("vulkan_pointer_max_chunks",
                     &CompileConfig::vulkan_pointer_max_chunks)
      .def_readwrite("vulkan_pointer_deterministic_slot",
                     &CompileConfig::vulkan_pointer_deterministic_slot)
      .def_readwrite("cuda_pointer_deterministic_slot",
                     &CompileConfig::cuda_pointer_deterministic_slot)
      .def_readwrite("cuda_pointer_fast_reset",
                     &CompileConfig::cuda_pointer_fast_reset)
      .def_readwrite("cuda_listgen_reuse",
            &CompileConfig::cuda_listgen_reuse)
      .def_readwrite("cuda_listgen_reuse_adaptive",
             &CompileConfig::cuda_listgen_reuse_adaptive)
      .def_readwrite("bitmasked_clear_data_on_deactivate",
                     &CompileConfig::bitmasked_clear_data_on_deactivate)
      .def_readwrite("print_ir", &CompileConfig::print_ir)
      .def_readwrite("print_preprocessed_ir",
                     &CompileConfig::print_preprocessed_ir)
      .def_readwrite("print_ir_dbg_info", &CompileConfig::print_ir_dbg_info)
      .def_readwrite("debug", &CompileConfig::debug)
      .def_readwrite("cfg_optimization", &CompileConfig::cfg_optimization)
      .def_readwrite("check_out_of_bound", &CompileConfig::check_out_of_bound)
      .def_readwrite("print_accessor_ir", &CompileConfig::print_accessor_ir)
      .def_readwrite("use_llvm", &CompileConfig::use_llvm)
      .def_readwrite("print_struct_llvm_ir",
                     &CompileConfig::print_struct_llvm_ir)
      .def_readwrite("print_kernel_llvm_ir",
                     &CompileConfig::print_kernel_llvm_ir)
      .def_readwrite("print_kernel_llvm_ir_optimized",
                     &CompileConfig::print_kernel_llvm_ir_optimized)
      .def_readwrite("print_kernel_asm", &CompileConfig::print_kernel_asm)
      .def_readwrite("print_kernel_amdgcn", &CompileConfig::print_kernel_amdgcn)
      .def_readwrite("simplify_before_lower_access",
                     &CompileConfig::simplify_before_lower_access)
      .def_readwrite("simplify_after_lower_access",
                     &CompileConfig::simplify_after_lower_access)
      .def_readwrite("lower_access", &CompileConfig::lower_access)
      .def_readwrite("move_loop_invariant_outside_if",
                     &CompileConfig::move_loop_invariant_outside_if)
      .def_readwrite("cache_loop_invariant_global_vars",
                     &CompileConfig::cache_loop_invariant_global_vars)
      .def_readwrite("tiered_full_simplify",
                     &CompileConfig::tiered_full_simplify)
      TI_COMPILE_OPTION_PROPERTY(full_simplify_global_iter_cap)
      .def_readwrite("auto_real_function",
                     &CompileConfig::auto_real_function)
      .def_readwrite("auto_real_function_threshold_us",
                     &CompileConfig::auto_real_function_threshold_us)
      .def_readwrite("auto_real_function_inline_budget",
                     &CompileConfig::auto_real_function_inline_budget)
      .def_readwrite("default_cpu_block_dim",
                     &CompileConfig::default_cpu_block_dim)
      .def_readwrite("cpu_block_dim_adaptive",
                     &CompileConfig::cpu_block_dim_adaptive)
      .def_readwrite("default_gpu_block_dim",
                     &CompileConfig::default_gpu_block_dim)
      .def_readonly("gpu_compute_unit_count", &CompileConfig::gpu_compute_unit_count)
      .def_readonly("gpu_subgroup_size", &CompileConfig::gpu_subgroup_size)
      .def_readwrite("gpu_max_reg", &CompileConfig::gpu_max_reg)
      .def_readwrite("saturating_grid_dim", &CompileConfig::saturating_grid_dim)
      .def_readwrite("max_block_dim", &CompileConfig::max_block_dim)
      .def_readwrite("cpu_max_num_threads", &CompileConfig::cpu_max_num_threads)
      .def_readwrite("random_seed", &CompileConfig::random_seed)
      .def_readwrite("verbose_kernel_launches",
                     &CompileConfig::verbose_kernel_launches)
      .def_readwrite("verbose", &CompileConfig::verbose)
      .def_readwrite("demote_dense_struct_fors",
                     &CompileConfig::demote_dense_struct_fors)
      .def_readwrite("spirv_skip_intermediate_listgen",
                     &CompileConfig::spirv_skip_intermediate_listgen)
      .def_readwrite("spirv_listgen_subgroup_ballot",
                     &CompileConfig::spirv_listgen_subgroup_ballot)
      .def_readwrite("listgen_static_grid_dim",
                     &CompileConfig::listgen_static_grid_dim)
      .def_readwrite("vulkan_listgen_dynamic_size",
                     &CompileConfig::vulkan_listgen_dynamic_size)
      .def_readwrite("vulkan_listgen_buffer_MB",
                     &CompileConfig::vulkan_listgen_buffer_MB)
      .def_readwrite("vulkan_dispatch_cache",
                     &CompileConfig::vulkan_dispatch_cache)
      .def_readwrite("vulkan_dispatch_cache_size",
             &CompileConfig::vulkan_dispatch_cache_size)
      .def_readwrite("vulkan_descriptor_cache_lru",
             &CompileConfig::vulkan_descriptor_cache_lru)
      .def_readwrite("vulkan_listgen_lite_barrier",
             &CompileConfig::vulkan_listgen_lite_barrier)
      .def_readwrite("vulkan_listgen_reuse",
            &CompileConfig::vulkan_listgen_reuse)
      .def_readwrite("vulkan_listgen_reuse_adaptive",
             &CompileConfig::vulkan_listgen_reuse_adaptive)
      .def_readwrite("vulkan_spv_stats", &CompileConfig::vulkan_spv_stats)
      .def_readwrite("vulkan_spv_stats_filter",
            &CompileConfig::vulkan_spv_stats_filter)
      .def_readwrite("vulkan_spv_stats_capacity",
            &CompileConfig::vulkan_spv_stats_capacity)
      .def_readwrite("vulkan_spv_stats_to_stderr",
            &CompileConfig::vulkan_spv_stats_to_stderr)
      .def_readwrite("kernel_profiler", &CompileConfig::kernel_profiler)
      .def_readwrite("timeline", &CompileConfig::timeline)
      .def_readwrite("default_fp", &CompileConfig::default_fp)
      .def_readwrite("default_ip", &CompileConfig::default_ip)
      .def_readwrite("default_up", &CompileConfig::default_up)
      .def_readwrite("device_memory_GB", &CompileConfig::device_memory_GB)
      .def_readwrite("cuda_sparse_pool_size_GB",
                     &CompileConfig::cuda_sparse_pool_size_GB)
      .def_readwrite("cuda_sparse_pool_size_floor_MiB",
                     &CompileConfig::cuda_sparse_pool_size_floor_MiB)
      .def_readwrite("cuda_sparse_pool_auto_size",
                     &CompileConfig::cuda_sparse_pool_auto_size)
      .def_readwrite("cuda_sparse_per_snode_pool",
                     &CompileConfig::cuda_sparse_per_snode_pool)
      .def_readwrite("device_memory_fraction",
                     &CompileConfig::device_memory_fraction)
      TI_COMPILE_OPTION_PROPERTY(fast_math)
      TI_COMPILE_OPTION_PROPERTY(advanced_optimization)
      .def_readwrite("ad_stack_size", &CompileConfig::ad_stack_size)
      .def_readwrite("flatten_if", &CompileConfig::flatten_if)
      .def_readwrite("make_thread_local", &CompileConfig::make_thread_local)
      .def_readwrite("make_block_local", &CompileConfig::make_block_local)
      .def_readwrite("detect_read_only", &CompileConfig::detect_read_only)
      .def_readwrite("real_matrix_scalarize",
                     &CompileConfig::real_matrix_scalarize)
      .def_readwrite("force_scalarize_matrix",
                     &CompileConfig::force_scalarize_matrix)
      .def_readwrite("half2_vectorization", &CompileConfig::half2_vectorization)
      .def_readwrite("make_cpu_multithreading_loop",
                     &CompileConfig::make_cpu_multithreading_loop)
      .def_readwrite("quant_opt_store_fusion",
                     &CompileConfig::quant_opt_store_fusion)
      .def_readwrite("quant_opt_atomic_demotion",
                     &CompileConfig::quant_opt_atomic_demotion)
      .def_readwrite("allow_nv_shader_extension",
                     &CompileConfig::allow_nv_shader_extension)
      .def_readwrite("make_mesh_block_local",
                     &CompileConfig::make_mesh_block_local)
      .def_readwrite("mesh_localize_to_end_mapping",
                     &CompileConfig::mesh_localize_to_end_mapping)
      .def_readwrite("mesh_localize_from_end_mapping",
                     &CompileConfig::mesh_localize_from_end_mapping)
      .def_readwrite("optimize_mesh_reordered_mapping",
                     &CompileConfig::optimize_mesh_reordered_mapping)
      .def_readwrite("mesh_localize_all_attr_mappings",
                     &CompileConfig::mesh_localize_all_attr_mappings)
      .def_readwrite("demote_no_access_mesh_fors",
                     &CompileConfig::demote_no_access_mesh_fors)
      .def_readwrite("experimental_auto_mesh_local",
                     &CompileConfig::experimental_auto_mesh_local)
      .def_readwrite("auto_mesh_local_default_occupacy",
                     &CompileConfig::auto_mesh_local_default_occupacy)
      .def_readwrite("offline_cache", &CompileConfig::offline_cache)
      .def_readwrite("offline_cache_file_path",
                     &CompileConfig::offline_cache_file_path)
      .def_readwrite("offline_cache_cleaning_policy",
                     &CompileConfig::offline_cache_cleaning_policy)
      .def_readwrite("offline_cache_max_size_of_files",
                     &CompileConfig::offline_cache_max_size_of_files)
      .def_readwrite("offline_cache_cleaning_factor",
                     &CompileConfig::offline_cache_cleaning_factor)
      .def_readwrite("num_compile_threads", &CompileConfig::num_compile_threads)
      .def_readwrite("vk_api_version", &CompileConfig::vk_api_version)
      .def_readwrite("vulkan_launch_buffer_pool",
                     &CompileConfig::vulkan_launch_buffer_pool)
      .def_readwrite("vulkan_launch_buffer_pool_capacity",
                     &CompileConfig::vulkan_launch_buffer_pool_capacity)
      .def_readwrite("gfx_ctx_buffer_ring",
            &CompileConfig::gfx_ctx_buffer_ring)
      .def_readwrite("gfx_ctx_buffer_ring_size",
            &CompileConfig::gfx_ctx_buffer_ring_size)
      .def_readwrite("gfx_cmdlist_lazy_submit",
                     &CompileConfig::gfx_cmdlist_lazy_submit)
      .def_readwrite("gfx_cmdlist_max_dispatches",
                     &CompileConfig::gfx_cmdlist_max_dispatches)
      .def_readwrite("cuda_stack_limit", &CompileConfig::cuda_stack_limit)
      .def_readwrite("vulkan_stack_limit", &CompileConfig::vulkan_stack_limit)
      TI_COMPILE_OPTION_PROPERTY(external_optimization_level);
#undef TI_COMPILE_OPTION_PROPERTY

  m.def("_set_compile_option_source", [](CompileConfig &cfg,
                                          const std::string &name,
                                          const std::string &source) {
    CompileOptionSource value;
    if (source == "frontend_default") {
      value = CompileOptionSource::frontend_default;
    } else if (source == "environment") {
      value = CompileOptionSource::environment;
    } else if (source == "init_keyword") {
      value = CompileOptionSource::init_keyword;
    } else if (source == "derived") {
      value = CompileOptionSource::derived;
    } else {
      throw py::value_error("Unknown compile option source: " + source);
    }
    for (size_t i = 0; i < kCompileOptionNames.size(); ++i) {
      if (name == kCompileOptionNames[i]) {
        cfg.option_sources[i] = value;
        return;
      }
    }
  });
  m.def("_get_compile_option_sources", [](const CompileConfig &cfg) {
    static constexpr const char *names[] = {
        "unspecified", "frontend_default", "environment", "init_keyword",
        "direct_assignment", "derived", "kernel_override", "export_override"};
    std::map<std::string, std::string> result;
    for (size_t i = 0; i < kCompileOptionNames.size(); ++i) {
      result[kCompileOptionNames[i]] =
          names[static_cast<size_t>(cfg.option_sources[i])];
    }
    return result;
  });

  // Cold build lookup, before a Kernel or its frontend IR exists. Reuse the
  // compiler's configuration projection rather than maintaining a Python
  // list of code-shaping options. This is not a per-call JIT cache lookup.
  m.def("_build_cache_config_key",
        [](const CompileConfig &cfg, const DeviceCapabilityConfig &caps,
           bool aot) {
          auto config = cfg;
          if (aot) {
            config.llvm_aot_relocatable_roots =
                arch_is_cpu(config.arch) || config.arch == Arch::cuda;
          }
          std::string key = get_hashed_offline_cache_key_context(config, caps, nullptr);
          // Decorator overrides may resolve defaults differently from the
          // default entry. Include each existing tier, without compiling IR.
          for (const auto &tier : {"", "fast", "balanced", "full"}) {
            auto request = resolve_kernel_compile_request(
                config, caps, *tier ? std::optional<std::string>(tier) : std::nullopt,
                aot ? CompilePurpose::aot : CompilePurpose::jit);
            key += get_hashed_offline_cache_key_context(
                request.config(), request.device_caps(), nullptr);
          }
          return key;
        });

  m.def("reset_default_compile_config",
        [&]() { default_compile_config = CompileConfig(); });
  m.def("_set_check_out_of_bound_explicit", [](bool explicit_value) {
    default_compile_config.check_out_of_bound_explicit = explicit_value;
  });

  m.def(
      "default_compile_config",
      [&]() -> CompileConfig & { return default_compile_config; },
      py::return_value_policy::reference);

  m.def("get_last_vulkan_spv_stats", []() {
    py::list ret;
#if defined(TI_WITH_METAL) || defined(TI_WITH_OPENGL) || defined(TI_WITH_DX11) || defined(TI_WITH_VULKAN)
    for (const auto &s : spirv::get_last_spv_stats()) {
      py::dict item;
      item["kernel"] = s.kernel_name;
      item["task_id"] = s.task_id;
      item["task_name"] = s.task_name;
      item["type"] = s.task_type;
      item["snode_id"] = s.snode_id;
      item["word_before"] = py::int_(s.before_words);
      item["word_after"] = py::int_(s.after_words);
      item["ray_query_initialize_before"] =
          py::int_(s.ray_query_initialize_before);
      item["ray_query_initialize_after"] =
          py::int_(s.ray_query_initialize_after);
      item["ray_query_getter_before"] =
          py::int_(s.ray_query_getter_before);
      item["ray_query_getter_after"] = py::int_(s.ray_query_getter_after);
      item["cooperative_matrix_load_before"] =
          py::int_(s.cooperative_matrix_load_before);
      item["cooperative_matrix_load_after"] =
          py::int_(s.cooperative_matrix_load_after);
      item["cooperative_matrix_mul_add_before"] =
          py::int_(s.cooperative_matrix_mul_add_before);
      item["cooperative_matrix_mul_add_after"] =
          py::int_(s.cooperative_matrix_mul_add_after);
      item["cooperative_matrix_store_before"] =
          py::int_(s.cooperative_matrix_store_before);
      item["cooperative_matrix_store_after"] =
          py::int_(s.cooperative_matrix_store_after);
      item["function_variable_before"] =
          py::int_(s.function_variable_before);
      item["function_variable_after"] =
          py::int_(s.function_variable_after);
      item["phi_before"] = py::int_(s.phi_before);
      item["phi_after"] = py::int_(s.phi_after);
      item["opt_run"] = s.opt_run;
      item["opt_ok"] = s.opt_ok;
      item["duration_us"] = s.opt_us;
      item["is_listgen"] = s.listgen_related;
      item["is_pointer"] = s.pointer_related;
      item["skipped_passes"] = s.skipped_passes;
      ret.append(item);
    }
#endif
    return ret;
  });

  m.def("get_fs_inner_stats", []() {
    uint64_t e = 0, n = 0, it = 0;
    taichi::lang::irpass::get_fs_inner_stats(&e, &n, &it);
    return py::make_tuple(e, n, it);
  });
  m.def("reset_fs_inner_stats",
        &taichi::lang::irpass::reset_fs_inner_stats);
}

void bind_compiler_types(py::module &m) {
  py::class_<Program::KernelProfilerQueryResult>(m, "KernelProfilerQueryResult")
      .def_readwrite("counter", &Program::KernelProfilerQueryResult::counter)
      .def_readwrite("min", &Program::KernelProfilerQueryResult::min)
      .def_readwrite("max", &Program::KernelProfilerQueryResult::max)
      .def_readwrite("avg", &Program::KernelProfilerQueryResult::avg);

  py::class_<KernelProfileTracedRecord>(m, "KernelProfileTracedRecord")
      .def_readwrite("register_per_thread",
                     &KernelProfileTracedRecord::register_per_thread)
      .def_readwrite("shared_mem_per_block",
                     &KernelProfileTracedRecord::shared_mem_per_block)
      .def_readwrite("grid_size", &KernelProfileTracedRecord::grid_size)
      .def_readwrite("block_size", &KernelProfileTracedRecord::block_size)
      .def_readwrite(
          "active_blocks_per_multiprocessor",
          &KernelProfileTracedRecord::active_blocks_per_multiprocessor)
      .def_readwrite("kernel_time",
                     &KernelProfileTracedRecord::kernel_elapsed_time_in_ms)
      .def_readwrite("base_time", &KernelProfileTracedRecord::time_since_base)
      .def_readwrite("name", &KernelProfileTracedRecord::name)
      .def_readwrite("metric_values",
                     &KernelProfileTracedRecord::metric_values);

  py::enum_<SNodeAccessFlag>(m, "SNodeAccessFlag", py::arithmetic())
      .value("block_local", SNodeAccessFlag::block_local)
      .value("read_only", SNodeAccessFlag::read_only)
      .value("mesh_local", SNodeAccessFlag::mesh_local)
      .export_values();

  // Export ASTBuilder
  py::class_<ASTBuilder>(m, "ASTBuilder")
      .def("make_id_expr", &ASTBuilder::make_id_expr)
      .def("create_kernel_exprgroup_return",
           &ASTBuilder::create_kernel_exprgroup_return)
      .def("create_print", &ASTBuilder::create_print)
      .def("begin_func", &ASTBuilder::begin_func)
      .def("end_func", &ASTBuilder::end_func)
      .def("stop_grad", &ASTBuilder::stop_gradient)
      .def("begin_frontend_if", &ASTBuilder::begin_frontend_if, py::arg("condition"),
           py::arg("debug_info"), py::arg("resolved_before_offload") = false)
      .def("begin_frontend_if_true", &ASTBuilder::begin_frontend_if_true)
      .def("pop_scope", &ASTBuilder::pop_scope)
      .def("begin_frontend_if_false", &ASTBuilder::begin_frontend_if_false)
      .def("merge_frontend_if_variable", &ASTBuilder::merge_frontend_if_variable)
      .def("insert_deactivate", &ASTBuilder::insert_snode_deactivate)
      .def("insert_activate", &ASTBuilder::insert_snode_activate)
      .def("expr_snode_get_addr", &ASTBuilder::snode_get_addr)
      .def("expr_snode_append", &ASTBuilder::snode_append)
      .def("expr_snode_is_active", &ASTBuilder::snode_is_active)
      .def("expr_snode_length", &ASTBuilder::snode_length)
      .def("insert_external_func_call", &ASTBuilder::insert_external_func_call)
      .def("make_matrix_expr", &ASTBuilder::make_matrix_expr)
      .def("expr_alloca", &ASTBuilder::expr_alloca)
      .def("expr_alloca_shared_array", &ASTBuilder::expr_alloca_shared_array)
      .def("create_assert_stmt", &ASTBuilder::create_assert_stmt)
      .def("expr_assign", &ASTBuilder::expr_assign)
      .def("begin_frontend_range_for", &ASTBuilder::begin_frontend_range_for)
      .def("end_frontend_range_for", &ASTBuilder::pop_scope)
      .def("begin_frontend_struct_for_on_snode",
           &ASTBuilder::begin_frontend_struct_for_on_snode)
      .def("begin_frontend_struct_for_on_external_tensor",
           &ASTBuilder::begin_frontend_struct_for_on_external_tensor)
      .def("end_frontend_struct_for", &ASTBuilder::pop_scope)
      .def("begin_frontend_mesh_for", &ASTBuilder::begin_frontend_mesh_for)
      .def("end_frontend_mesh_for", &ASTBuilder::pop_scope)
      .def("begin_frontend_while", &ASTBuilder::begin_frontend_while)
      .def("begin_frontend_ray_query_filter", &ASTBuilder::begin_frontend_ray_query_filter)
      .def("insert_break_stmt", &ASTBuilder::insert_break_stmt)
      .def("insert_continue_stmt", &ASTBuilder::insert_continue_stmt)
      .def("insert_expr_stmt", &ASTBuilder::insert_expr_stmt)
      .def("insert_thread_idx_expr", &ASTBuilder::insert_thread_idx_expr)
      .def("insert_patch_idx_expr", &ASTBuilder::insert_patch_idx_expr)
      .def("make_texture_op_expr", &ASTBuilder::make_texture_op_expr)
      .def("expand_exprs", &ASTBuilder::expand_exprs)
      .def("mesh_index_conversion", &ASTBuilder::mesh_index_conversion)
      .def("expr_subscript", &ASTBuilder::expr_subscript)
      .def("insert_func_call", &ASTBuilder::insert_func_call)
      .def("sifakis_svd_f32", sifakis_svd_export<float32, int32>)
      .def("sifakis_svd_f64", sifakis_svd_export<float64, int64>)
      .def("expr_var", &ASTBuilder::make_var)
      .def("bit_vectorize", &ASTBuilder::bit_vectorize)
      .def("parallelize", &ASTBuilder::parallelize)
      .def("strictly_serialize", &ASTBuilder::strictly_serialize)
      .def("block_dim", &ASTBuilder::block_dim)
      .def("model_block_dim", &ASTBuilder::model_block_dim)
      .def("set_device_loop_mask", &ASTBuilder::set_device_loop_mask)
      .def("one_to_one", &ASTBuilder::one_to_one)
      .def("insert_snode_access_flag", &ASTBuilder::insert_snode_access_flag)
      .def("reset_snode_access_flag", &ASTBuilder::reset_snode_access_flag);

  m.def("_device_capability_id", [](const std::string &name) { return uint32_t(str2devcap(name)); });
  py::class_<DeviceCapabilityConfig>(m, "DeviceCapabilityConfig")
      .def("get", [](const DeviceCapabilityConfig &caps,
                     const std::string &name) { return caps.get(str2devcap(name)); });

  py::class_<CompiledKernelData>(
      m, "CompiledKernelData");  // NOLINT(bugprone-unused-raii)

  m.def("_push_dispatch_label", &push_dispatch_label);
  m.def("_restore_dispatch_label", &restore_dispatch_label);
  m.def("_push_external_profiler_range", &push_external_profiler_range);
  m.def("_pop_external_profiler_range", &pop_external_profiler_range);
}

void bind_type_factory(py::module &m) {
  py::class_<Type>(m, "Type").def("to_string", &Type::to_string);

  m.def("promoted_type", promoted_type);

  // Note that it is important to specify py::return_value_policy::reference for
  // the factory methods, otherwise pybind11 will delete the Types owned by
  // TypeFactory on Python-scope pointer destruction.
  py::class_<TypeFactory>(m, "TypeFactory")
      .def("get_quant_int_type", &TypeFactory::get_quant_int_type,
           py::arg("num_bits"), py::arg("is_signed"), py::arg("compute_type"),
           py::return_value_policy::reference)
      .def("get_quant_fixed_type", &TypeFactory::get_quant_fixed_type,
           py::arg("digits_type"), py::arg("compute_type"), py::arg("scale"),
           py::return_value_policy::reference)
      .def("get_quant_float_type", &TypeFactory::get_quant_float_type,
           py::arg("digits_type"), py::arg("exponent_type"),
           py::arg("compute_type"), py::return_value_policy::reference)
      .def(
          "get_tensor_type",
          [&](TypeFactory *factory, std::vector<int> shape,
              const DataType &element_type) {
            return factory->create_tensor_type(shape, element_type);
          },
          py::return_value_policy::reference)
      .def(
          "get_struct_type",
          [&](TypeFactory *factory,
              std::vector<std::pair<DataType, std::string>> elements) {
            std::vector<AbstractDictionaryMember> members;
            for (auto &[type, name] : elements) {
              members.push_back({type, name});
            }
            return DataType(factory->get_struct_type(members));
          },
          py::return_value_policy::reference)
      .def("get_rwtexture_struct_type", &TypeFactory::get_rwtexture_struct_type,
           py::return_value_policy::reference)
      .def("get_ndarray_struct_type", &TypeFactory::get_ndarray_struct_type,
           py::arg("dt"), py::arg("ndim"), py::arg("needs_grad"),
           py::return_value_policy::reference)
      .def("get_struct_type_for_argpack_ptr",
           &TypeFactory::get_struct_type_for_argpack_ptr, py::arg("dt"),
           py::arg("layout") = "none", py::return_value_policy::reference)
      .def(
          "get_argpack_type",
          [&](TypeFactory *factory,
              std::vector<std::pair<DataType, std::string>> elements) {
            std::vector<AbstractDictionaryMember> members;
            size_t pos = 0;
            for (auto &[type, name] : elements) {
              members.push_back({type, name, ++pos});
            }
            return DataType(factory->get_argpack_type(members));
          },
          py::return_value_policy::reference);

  m.def("get_type_factory_instance", TypeFactory::get_instance,
        py::return_value_policy::reference);

  // NOLINTNEXTLINE(bugprone-unused-raii)
  py::class_<BitStructType>(m, "BitStructType");
  py::class_<BitStructTypeBuilder>(m, "BitStructTypeBuilder")
      .def(py::init<int>())
      .def("begin_placing_shared_exponent",
           &BitStructTypeBuilder::begin_placing_shared_exponent)
      .def("end_placing_shared_exponent",
           &BitStructTypeBuilder::end_placing_shared_exponent)
      .def("add_member", &BitStructTypeBuilder::add_member)
      .def("build", &BitStructTypeBuilder::build,
           py::return_value_policy::reference);

  py::class_<SNodeRegistry>(m, "SNodeRegistry")
      .def(py::init<>())
      .def("create_root", &SNodeRegistry::create_root,
           py::return_value_policy::reference);

  m.def(
      "finalize_snode_tree",
      [](SNodeRegistry *registry, const SNode *root, Program *program,
         bool compile_only) -> SNodeTree * {
        return program->add_snode_tree(registry->finalize(root), compile_only);
      },
      py::return_value_policy::reference,
      py::call_guard<py::gil_scoped_release>());

  py::class_<DenseSNodeSchema>(m, "DenseSNodeSchema")
      .def_static("capture", &DenseSNodeSchema::capture)
      .def_static("capture_tensors", &DenseSNodeSchema::capture_tensors)
      .def_static("capture_tensor_members",
                  &DenseSNodeSchema::capture_tensor_members)
      .def_static("capture_tensor_layout_members",
                  &DenseSNodeSchema::capture_tensor_layout_members)
      .def_static("from_json", &DenseSNodeSchema::from_json)
      .def("to_json", &DenseSNodeSchema::to_json)
      .def(
          "instantiate",
          [](const DenseSNodeSchema &schema, Program &program,
             const std::map<std::string, int> &dimensions) {
            TI_ERROR_IF(
                !arch_is_cpu(program.compile_config().arch) &&
                    program.compile_config().arch != Arch::cuda,
                "Dense component schemas are qualified only for CPU/CUDA");
            return program.add_snode_tree(schema.instantiate(dimensions),
                                          false);
          },
          py::return_value_policy::reference,
          py::call_guard<py::gil_scoped_release>());
}

}  // namespace taichi::lang_bindings
