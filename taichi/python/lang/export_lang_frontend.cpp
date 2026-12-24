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

namespace taichi::lang_bindings {
using namespace taichi::lang;

void bind_frontend(py::module &m) {
  py::class_<FunctionKey>(m, "FunctionKey")
      .def(py::init<const std::string &, int, int>())
      .def_readonly("instance_id", &FunctionKey::instance_id);

  m.def("test_throw", [] {
    try {
      throw IRModified();
    } catch (IRModified) {
      TI_INFO("caught");
    }
  });

  m.def("test_throw", [] { throw IRModified(); });

#if TI_WITH_LLVM
  m.def("libdevice_path", libdevice_path);
#endif

  m.def("host_arch", host_arch);
  m.def("arch_uses_llvm", arch_uses_llvm);

  m.def("set_lib_dir", [&](const std::string &dir) { compiled_lib_dir = dir; });
  m.def("set_tmp_dir", [&](const std::string &dir) { runtime_tmp_dir = dir; });

  m.def("get_commit_hash", get_commit_hash);
  m.def("get_version_string", get_version_string);
  m.def("get_version_major", get_version_major);
  m.def("get_version_minor", get_version_minor);
  m.def("get_version_patch", get_version_patch);
  m.def("get_runtime_contract_manifest", [] {
    py::dict result;
    result["schema_version"] =
        get_forge_contract_manifest_schema_version();
    result["native_abi_revision"] = get_forge_native_abi_revision();
    result["runtime_statistics_schema"] =
        get_forge_runtime_statistics_schema_version();
    result["source_id"] = get_commit_hash();
    result["shim_source_id"] = TI_COMMIT_HASH;
    result["runtime_compiler_abi"] = get_forge_native_compiler_abi();
    result["shim_compiler_abi"] = forge_compiler_abi_identity();
    const auto bitmap = get_forge_native_feature_bitmap();
    py::dict profile;
    profile["schema_version"] = 1;
    const bool profile_known = bitmap & kForgeBuildProfileKnown;
    const bool toolkit_reference = bitmap & kForgeBuildToolkitReference;
    const bool cupti = bitmap & kForgeBuildCupti;
    profile["kind"] = !profile_known ? "unknown"
                      : (toolkit_reference || cupti)
                          ? "cuda-toolkit-specialized-runtime"
                          : "portable-runtime";
    profile["cuda_toolkit_primitive_reference"] = toolkit_reference;
    profile["cupti"] = cupti;
    result["build_profile"] = std::move(profile);
    py::dict features;
    features["cpu"] = bool(bitmap & kForgeFeatureCpu);
    features["llvm"] = bool(bitmap & kForgeFeatureLlvm);
    features["cuda"] = bool(bitmap & kForgeFeatureCuda);
    features["vulkan"] = bool(bitmap & kForgeFeatureVulkan);
    features["ggui"] = bool(bitmap & kForgeFeatureGgui);
    features["opengl"] = bool(bitmap & kForgeFeatureOpenGl);
    features["display_shared_image_reuse"] =
        bool(bitmap & kForgeDisplaySharedImageReuse);
    features["completion_wait_concurrent"] =
        bool(bitmap & kForgeCompletionWaitConcurrent);
    features["completion_blocking_wait"] =
        bool(bitmap & kForgeCompletionBlockingWait);
    features["completion_wait_any"] = bool(bitmap & kForgeCompletionWaitAny);
    features["cuda_execution_domains"] =
        bool(bitmap & kForgeCudaExecutionDomains);
    features["cuda_aot_execution_domains"] =
        bool(bitmap & kForgeCudaAotExecutionDomains);
    features["cuda_jit_graph_execution_domains"] =
        bool(bitmap & kForgeCudaJitGraphExecutionDomains);
    features["cuda_external_storage_execution_domains"] =
        bool(bitmap & kForgeCudaExternalStorageExecutionDomains);
    features["cuda_canvas_execution_domains"] =
        bool(bitmap & kForgeCudaCanvasExecutionDomains);
    features["cuda_submission_parameters_u64"] =
        bool(bitmap & kForgeCudaSubmissionParameters);
    features["cuda_submission_parameters_integer"] =
        bool(bitmap & kForgeCudaSubmissionIntegerParameters);
    features["cuda_submission_parameters_float"] =
        bool(bitmap & kForgeCudaSubmissionFloatParameters);
    features["cuda_completion_gpu_timing"] =
        bool(bitmap & kForgeCudaCompletionGpuTiming);
    features["cuda_execution_instance_retirement"] =
        bool(bitmap & kForgeCudaExecutionInstanceRetirement);
    features["vulkan_execution_domains"] =
        bool(bitmap & kForgeVulkanExecutionDomains);
    features["vulkan_aot_execution_domains"] =
        bool(bitmap & kForgeVulkanAotExecutionDomains);
    features["vulkan_jit_graph_execution_domains"] =
        bool(bitmap & kForgeVulkanJitGraphExecutionDomains);
    features["vulkan_submission_parameters_u64"] =
        bool(bitmap & kForgeVulkanSubmissionParameters);
    features["vulkan_submission_parameters_integer"] =
        bool(bitmap & kForgeVulkanSubmissionIntegerParameters);
    features["vulkan_submission_parameters_float"] =
        bool(bitmap & kForgeVulkanSubmissionFloatParameters);
    features["vulkan_completion_gpu_timing"] =
        bool(bitmap & kForgeVulkanCompletionGpuTiming);
    features["vulkan_execution_instance_retirement"] =
        bool(bitmap & kForgeVulkanExecutionInstanceRetirement);
    features["vulkan_execution_domain_while"] =
        bool(bitmap & kForgeVulkanExecutionDomainWhile);
    features["vulkan_execution_domain_private_images"] =
        bool(bitmap & kForgeVulkanExecutionDomainPrivateImages);
    features["vulkan_execution_domain_image_control"] =
        bool(bitmap & kForgeVulkanExecutionDomainImageControl);
    features["vulkan_execution_domain_shared_sampled_images"] =
        bool(bitmap & kForgeVulkanExecutionDomainSharedSampledImages);
    features["vulkan_execution_domain_private_graphics"] =
        bool(bitmap & kForgeVulkanExecutionDomainPrivateGraphics);
    features["vulkan_execution_domain_live_image_writes"] =
        bool(bitmap & kForgeVulkanExecutionDomainLiveImageWrites);
    features["vulkan_execution_domain_private_ray_resources"] =
        bool(bitmap & kForgeVulkanExecutionDomainPrivateRayResources);
    features["vulkan_execution_domain_private_ray_kernels"] =
        bool(bitmap & kForgeVulkanExecutionDomainPrivateRayKernels);
    features["vulkan_execution_domain_ray_programs"] =
        bool(bitmap & kForgeVulkanExecutionDomainRayPrograms);
    features["vulkan_execution_domain_private_graphics_as"] =
        bool(bitmap & kForgeVulkanExecutionDomainPrivateGraphicsAs);
    features["vulkan_execution_domain_native_ray_loans"] =
        bool(bitmap & kForgeVulkanExecutionDomainNativeRayLoans);
    features["vulkan_execution_domain_opacity_micromaps"] =
        bool(bitmap & kForgeVulkanExecutionDomainOpacityMicromaps);
    features["vulkan_execution_domain_sparse_fields"] =
        bool(bitmap & kForgeVulkanExecutionDomainSparseFields);
    features["cuda_execution_domain_sparse_fields"] =
        bool(bitmap & kForgeCudaExecutionDomainSparseFields);
    result["features"] = std::move(features);
    result["legacy_runtime"] = false;
    return result;
  });
  m.def("get_llvm_target_support", [] {
#if defined(TI_WITH_LLVM)
    return LLVM_VERSION_STRING;
#else
    return "targets unsupported";
#endif
  });
  m.def("test_printf", [] { printf("test_printf\n"); });
  m.def("test_logging", [] { TI_INFO("test_logging"); });
  m.def("trigger_crash", [] { *(int *)(1) = 0; });
  m.def("get_max_num_indices", [] { return taichi_max_num_indices; });
  m.def("get_max_num_args", [] { return taichi_max_num_args; });
  m.def("test_threading", test_threading);
  m.def("is_extension_supported", is_extension_supported);

  m.def("query_int64", [](const std::string &key) {
    if (key == "cuda_compute_capability") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(
          CUDAContext::get_instance().get_compute_capability());
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_driver_lock_sampled_acquisitions") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(CUDADriver::get_instance()
                                      .get_telemetry_snapshot()
                                      .lock.sampled_acquisitions);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_driver_lock_contended_acquisitions") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(CUDADriver::get_instance()
                                      .get_telemetry_snapshot()
                                      .lock.contended_acquisitions);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_context_lock_sampled_acquisitions") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(
          CUDAContext::get_instance()
              .get_lock_telemetry_snapshot()
              .sampled_acquisitions);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_context_lock_contended_acquisitions") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(
          CUDAContext::get_instance()
              .get_lock_telemetry_snapshot()
              .contended_acquisitions);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_async_allocation_calls") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(
          CUDADriver::get_instance().get_telemetry_snapshot().async_allocation_calls);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_sync_allocation_fallback_calls") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(CUDADriver::get_instance()
                                      .get_telemetry_snapshot()
                                      .sync_allocation_fallback_calls);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_async_free_calls") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(
          CUDADriver::get_instance().get_telemetry_snapshot().async_free_calls);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_sync_free_fallback_calls") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(CUDADriver::get_instance()
                                      .get_telemetry_snapshot()
                                      .sync_free_fallback_calls);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_jit_module_load_calls") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(CUDADriver::get_instance()
                                      .get_telemetry_snapshot()
                                      .jit_module_load_calls);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_jit_ptx_bytes") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(
          CUDADriver::get_instance().get_telemetry_snapshot().jit_ptx_bytes);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_jit_host_wall_ns") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(CUDADriver::get_instance()
                                      .get_telemetry_snapshot()
                                      .jit_host_wall_ns);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_jit_driver_wall_us") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(CUDADriver::get_instance()
                                      .get_telemetry_snapshot()
                                      .jit_driver_wall_us);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_jit_diagnostic_loads") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(CUDADriver::get_instance()
                                      .get_telemetry_snapshot()
                                      .jit_diagnostic_loads);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_jit_info_log_bytes") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(CUDADriver::get_instance()
                                      .get_telemetry_snapshot()
                                      .jit_info_log_bytes);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_jit_error_log_bytes") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(CUDADriver::get_instance()
                                      .get_telemetry_snapshot()
                                      .jit_error_log_bytes);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_artifact_external_requests") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(
          cuda::get_cuda_artifact_provider_telemetry_snapshot()
              .external_requests);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_artifact_cache_hits") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(
          cuda::get_cuda_artifact_provider_telemetry_snapshot().cache_hits);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_artifact_cache_misses") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(
          cuda::get_cuda_artifact_provider_telemetry_snapshot().cache_misses);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_artifact_compile_calls") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(
          cuda::get_cuda_artifact_provider_telemetry_snapshot().compile_calls);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_artifact_compile_failures") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(
          cuda::get_cuda_artifact_provider_telemetry_snapshot()
              .compile_failures);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_artifact_compile_wall_ns") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(
          cuda::get_cuda_artifact_provider_telemetry_snapshot()
              .compile_wall_ns);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_artifact_cubin_loads") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(
          cuda::get_cuda_artifact_provider_telemetry_snapshot().cubin_loads);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_artifact_cubin_bytes") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(
          cuda::get_cuda_artifact_provider_telemetry_snapshot().cubin_bytes);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_artifact_cubin_unloads") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(
          cuda::get_cuda_artifact_provider_telemetry_snapshot().cubin_unloads);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_artifact_cubin_current_bytes") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(
          cuda::get_cuda_artifact_provider_telemetry_snapshot()
              .cubin_current_bytes);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_artifact_cubin_peak_bytes") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(
          cuda::get_cuda_artifact_provider_telemetry_snapshot()
              .cubin_peak_bytes);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_artifact_entry_points_loaded") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(
          cuda::get_cuda_artifact_provider_telemetry_snapshot()
              .entry_points_loaded);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_artifact_multi_entry_artifacts") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(
          cuda::get_cuda_artifact_provider_telemetry_snapshot()
              .multi_entry_artifacts);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_artifact_advanced_controls_skipped_non_user") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(
          cuda::get_cuda_artifact_provider_telemetry_snapshot()
              .advanced_controls_skipped_non_user);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_artifact_advanced_controls_fallbacks") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(
          cuda::get_cuda_artifact_provider_telemetry_snapshot()
              .advanced_controls_fallbacks);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_artifact_driver_ptx_fallbacks") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(
          cuda::get_cuda_artifact_provider_telemetry_snapshot()
              .driver_ptx_fallbacks);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_compileiq_protocol_requests") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(
          cuda::get_cuda_compileiq_protocol_telemetry_snapshot().requests);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_compileiq_protocol_cache_hits") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(
          cuda::get_cuda_compileiq_protocol_telemetry_snapshot().cache_hits);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_compileiq_worker_calls") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(
          cuda::get_cuda_compileiq_protocol_telemetry_snapshot().worker_calls);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_compileiq_worker_failures") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(
          cuda::get_cuda_compileiq_protocol_telemetry_snapshot()
              .worker_failures);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_compileiq_worker_wall_ns") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(
          cuda::get_cuda_compileiq_protocol_telemetry_snapshot()
              .worker_wall_ns);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_compileiq_acf_responses") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(
          cuda::get_cuda_compileiq_protocol_telemetry_snapshot().acf_responses);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_compileiq_pass_responses") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(
          cuda::get_cuda_compileiq_protocol_telemetry_snapshot()
              .pass_responses);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_compileiq_fail_open_responses") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(
          cuda::get_cuda_compileiq_protocol_telemetry_snapshot()
              .fail_open_responses);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_compileiq_nested_requests_rejected") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(
          cuda::get_cuda_compileiq_protocol_telemetry_snapshot()
              .nested_requests_rejected);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_retained_launch_current_bytes") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(
          cuda::get_retained_launch_buffer_telemetry_snapshot().current_bytes);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_retained_launch_peak_bytes") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(
          cuda::get_retained_launch_buffer_telemetry_snapshot().peak_bytes);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_retained_launch_allocation_calls") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(
          cuda::get_retained_launch_buffer_telemetry_snapshot()
              .allocation_calls);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_retained_launch_release_calls") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(
          cuda::get_retained_launch_buffer_telemetry_snapshot().release_calls);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_grid_residency_resolution_calls") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(
          cuda::get_grid_residency_telemetry_snapshot().resolution_calls);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_grid_residency_resolution_failures") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(
          cuda::get_grid_residency_telemetry_snapshot().resolution_failures);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_grid_residency_last_requested_waves") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(cuda::get_grid_residency_telemetry_snapshot()
                                      .last_requested_waves);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_grid_residency_last_baseline_grid") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(cuda::get_grid_residency_telemetry_snapshot()
                                      .last_baseline_grid);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_grid_residency_last_resolved_grid") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(cuda::get_grid_residency_telemetry_snapshot()
                                      .last_resolved_grid);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (
        key ==
        "cuda_grid_residency_last_active_blocks_per_multiprocessor") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(cuda::get_grid_residency_telemetry_snapshot()
                                      .last_active_blocks_per_multiprocessor);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_grid_residency_last_multiprocessor_count") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(cuda::get_grid_residency_telemetry_snapshot()
                                      .last_multiprocessor_count);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_range_coarsening_resolution_calls") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(cuda::get_grid_residency_telemetry_snapshot()
                                      .coarsening_resolution_calls);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_range_coarsening_resolution_failures") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(cuda::get_grid_residency_telemetry_snapshot()
                                      .coarsening_resolution_failures);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_range_coarsening_last_work_per_thread_target") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(cuda::get_grid_residency_telemetry_snapshot()
                                      .last_work_per_thread_target);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_range_coarsening_last_baseline_grid") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(cuda::get_grid_residency_telemetry_snapshot()
                                      .last_coarsening_baseline_grid);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "cuda_range_coarsening_last_resolved_grid") {
#if defined(TI_WITH_CUDA)
      return static_cast<int64_t>(cuda::get_grid_residency_telemetry_snapshot()
                                      .last_coarsened_grid);
#else
      TI_NOT_IMPLEMENTED
#endif
    } else if (key == "vulkan_graph_replay_slot_saturation_fallbacks") {
#if defined(TI_WITH_VULKAN)
      return static_cast<int64_t>(
          gfx::get_graph_replay_slot_saturation_fallbacks());
#else
      TI_NOT_IMPLEMENTED
#endif
    } else {
      TI_ERROR("Key {} not supported in query_int64", key);
    }
  });

  // Type system
}

}  // namespace taichi::lang_bindings
