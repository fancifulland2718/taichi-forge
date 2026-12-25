#include "program.h"
#include "taichi/rhi/host_transfer.h"
#include "taichi/analysis/gather_snode_tree_dependencies.h"

#include "taichi/ir/statements.h"
#include "taichi/program/extension.h"
#include "taichi/program/kernel_compile_request.h"
#include "taichi/program/program_lifetime.h"
#include "taichi/aot/argpack_layout.h"
#include "taichi/runtime/runtime_client.h"
#include "taichi/codegen/cpu/codegen_cpu.h"
#include "taichi/struct/struct.h"
#include "taichi/struct/dense_snode_schema.h"
#include "taichi/runtime/program_impls/opengl/opengl_program.h"
#include "taichi/runtime/program_impls/metal/metal_program.h"
#include "taichi/platform/cuda/detect_cuda.h"
#include "taichi/system/timeline.h"
#include "taichi/system/threading.h"
#include "taichi/ir/snode.h"
#include "taichi/ir/frontend_ir.h"
#include "taichi/program/snode_expr_utils.h"
#include "taichi/math/arithmetic.h"
#include "taichi/rhi/common/host_memory_pool.h"
#include "taichi/rhi/cuda/cuda_capability.h"
#include "taichi/rhi/interop/external_sync.h"
#include "taichi/rhi/interop/external_access_epoch.h"
#include "taichi/util/environ_config.h"
#ifdef TI_WITH_LLVM
#include "taichi/rhi/cpu/cpu_device.h"
#endif
#include "taichi/program/parallel_executor.h"

#include <chrono>
#include <cstddef>
#include <functional>
#include <limits>
#include <stdexcept>
#include <thread>
#include <unordered_set>
#include <utility>

#ifdef TI_WITH_CUDA
#include "taichi/rhi/cuda/cuda_context.h"
#include "taichi/runtime/cuda/execution_domain.h"
#include "taichi/rhi/cuda/cuda_driver.h"
#include "taichi/rhi/cuda/cuda_primitives.h"
#include "taichi/rhi/cuda/primitives/hierarchical_ptx.h"
#endif

#ifdef TI_WITH_LLVM
#include "taichi/rhi/llvm/device_memory_pool.h"
#include "taichi/runtime/program_impls/llvm/llvm_program.h"
#include "taichi/runtime/llvm/unified_aot_module_builder.h"
#include "taichi/codegen/llvm/struct_llvm.h"
#endif

#ifdef TI_WITH_VULKAN
#include "taichi/program/vulkan_command_replay.h"
#include "taichi/rhi/vulkan/vulkan_device.h"
#include "taichi/runtime/vulkan_execution_domain.h"
#include "taichi/runtime/program_impls/vulkan/vulkan_program.h"
#include "taichi/runtime/gfx/aot_snode_resources.h"
#include "taichi/rhi/vulkan/vulkan_loader.h"
#include "taichi/rhi/vulkan/vulkan_external_access.h"
#endif
#ifdef TI_WITH_OPENGL
#include "taichi/runtime/program_impls/opengl/opengl_program.h"
#include "taichi/rhi/opengl/opengl_api.h"
#endif
#ifdef TI_WITH_DX11
#include "taichi/runtime/program_impls/dx/dx_program.h"
#include "taichi/rhi/dx/dx_api.h"
#endif
#ifdef TI_WITH_DX12
#include "taichi/runtime/program_impls/dx12/dx12_program.h"
#include "taichi/rhi/dx12/dx12_api.h"
#endif
#ifdef TI_WITH_METAL
#include "taichi/runtime/program_impls/metal/metal_program.h"
#include "taichi/rhi/metal/metal_api.h"
#endif  // TI_WITH_METAL

#if defined(_M_X64) || defined(__x86_64)
// For _MM_SET_FLUSH_ZERO_MODE
#include <xmmintrin.h>
#endif  // defined(_M_X64) || defined(__x86_64)

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <thread>
#include <type_traits>
#include <unordered_set>
#include <vector>
#include "taichi/program/execution/program_scopes.h"

namespace taichi::lang {
namespace program_detail {
thread_local Program *active_snode_tree_lifecycle_program = nullptr;
thread_local Program *active_runtime_storage_retirement_program = nullptr;
thread_local Program *active_runtime_resource_graph_program = nullptr;
thread_local Program::RuntimeResourceGraphScope *active_runtime_resource_graph_scope = nullptr;
}  // namespace program_detail
using namespace program_detail;

namespace {
std::atomic<std::uint64_t> next_runtime_resource_domain{1};

std::uint64_t allocate_runtime_resource_domain() {
  std::uint64_t domain =
      next_runtime_resource_domain.load(std::memory_order_relaxed);
  for (;;) {
    TI_ASSERT(domain != 0 &&
              domain != (std::numeric_limits<std::uint64_t>::max)());
    if (next_runtime_resource_domain.compare_exchange_weak(
            domain, domain + 1, std::memory_order_relaxed,
            std::memory_order_relaxed)) {
      return domain;
    }
  }
}
}  // namespace

std::atomic<int> Program::num_instances_;

Program::Program(Arch desired_arch)
    : Program(desired_arch, /*compile_only=*/false) {
}

Program::Program(Arch desired_arch, bool compile_only)
    : snode_rw_accessors_bank_(this),
      lifetime_token_(std::make_shared<ProgramLifetimeToken>(this)),
      runtime_completion_domain_(allocate_runtime_resource_domain()),
      runtime_fault_domain_(std::make_shared<RuntimeFaultDomain>(
          desired_arch, runtime_completion_domain_)),
      runtime_trace_(runtime_fault_domain_->statistics(),
                     runtime_completion_domain_),
      dense_field_staging_resources_(allocate_runtime_resource_domain()),
      argpack_resources_(allocate_runtime_resource_domain()),
      ndarray_resources_(allocate_runtime_resource_domain()),
      texture_resources_(allocate_runtime_resource_domain()),
      external_dense_storage_resources_(
          allocate_runtime_resource_domain()) {
  TI_TRACE("Program initializing...");

  ordinary_launch_attribution_.enabled =
      get_environ_config("TI_DEBUG_ORDINARY_LAUNCH_ATTRIBUTION", 0) != 0;
  ordinary_owned_ndarray_fast_path_enabled_ =
      get_environ_config("TI_DEBUG_ORDINARY_NDARRAY_LEGACY_PATH", 0) == 0;
  ordinary_snode_guard_elision_enabled_ =
      get_environ_config("TI_DEBUG_ORDINARY_FORCE_SNODE_GUARD", 0) == 0;

#ifdef TI_WITH_CUDA
  if (desired_arch == Arch::cuda) {
    runtime_completion_cuda_event_pool_ =
        std::make_shared<RuntimeCompletionCudaEventPool>(
            runtime_fault_domain_,
            kRuntimeCompletionCudaEventCacheCapacity);
  }
#endif

  auto [staging_result, staging_handle] =
      dense_field_staging_resources_.emplace(
          kDenseFieldStagingResourceKind);
  TI_ERROR_IF(staging_result != DenseFieldStagingRegistry::Result::kSuccess,
              "Unable to register dense-field staging cache");
  auto [staging_lease_result, staging_lease] =
      dense_field_staging_resources_.acquire(staging_handle);
  TI_ERROR_IF(
      staging_lease_result != DenseFieldStagingRegistry::Result::kSuccess,
      "Unable to acquire dense-field staging cache");
  dense_field_staging_handle_ = staging_handle;
  dense_field_staging_lease_ = std::move(staging_lease);

  // For performance considerations and correctness of QuantFloatType
  // operations, we force floating-point operations to flush to zero on all
  // backends (including CPUs).
#if defined(_M_X64) || defined(__x86_64)
  _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
#endif  // defined(_M_X64) || defined(__x86_64)
#if defined(__arm64__) || defined(__aarch64__)
  // Enforce flush to zero on arm64 CPUs
  // https://developer.arm.com/documentation/100403/0201/register-descriptions/advanced-simd-and-floating-point-registers/aarch64-register-descriptions/fpcr--floating-point-control-register?lang=en
  std::uint64_t fpcr;
  __asm__ __volatile__("");
  __asm__ __volatile__("MRS %0, FPCR" : "=r"(fpcr));
  __asm__ __volatile__("");
  __asm__ __volatile__("MSR FPCR, %0"
                       :
                       : "ri"(fpcr | (1 << 24)));  // Bit 24 is FZ
  __asm__ __volatile__("");
#endif  // defined(__arm64__) || defined(__aarch64__)
  auto &config = compile_config_;
  config = default_compile_config;
  config.arch = desired_arch;
  if (compile_only && desired_arch == Arch::vulkan) {
    // Python programs already resolve TI_* and explicit ti.init overrides.
    config.vulkan_cas32_add_zero =
        get_environ_config("TI_VULKAN_CAS32_ADD_ZERO", 0) != 0;
    // Unified Vulkan builds SPIR-V on the consumer. Pin its private stack
    // policy once when creating the standalone compiler, before cache lookup.
    config.vulkan_stack_limit = 0;
    if (const char *limit = std::getenv("TI_VULKAN_STACK_LIMIT"); limit && *limit) {
      const char *end = limit + std::strlen(limit);
      const auto parsed = std::from_chars(limit, end, config.vulkan_stack_limit);
      TI_ERROR_IF(parsed.ec != std::errc{} || parsed.ptr != end,
                  "TI_VULKAN_STACK_LIMIT must be an unsigned 32-bit byte count");
    }
    // Standalone unified Vulkan has no frontend to supply cache settings.
    // Borrowed runtimes keep the caller's Program and its explicit policy.
    const char *enabled = std::getenv("TI_OFFLINE_CACHE");
    config.offline_cache = !enabled || !*enabled || std::stoi(enabled) != 0;
    if (const char *path = std::getenv("TI_OFFLINE_CACHE_FILE_PATH"); path && *path)
      config.offline_cache_file_path = path;
  } else if (compile_only &&
             (arch_is_cpu(desired_arch) || desired_arch == Arch::cuda)) {
    // Standalone CPU and CUDA consumers opt in to a private deployment cache.
    // Never infer permission to persist executable code from a default path.
    const char *enabled = std::getenv("TI_OFFLINE_CACHE");
    const char *path = std::getenv("TI_OFFLINE_CACHE_FILE_PATH");
    config.offline_cache = enabled && std::string(enabled) == "1" && path && *path;
    if (config.offline_cache)
      config.offline_cache_file_path = path;
  }
  config.fit();

  profiler = make_profiler(config.arch, config.kernel_profiler);
  if (arch_uses_llvm(config.arch)) {
#ifdef TI_WITH_LLVM
    if (config.arch != Arch::dx12) {
      program_impl_ = std::make_unique<LlvmProgramImpl>(config, profiler.get(),
                                                        compile_only);
    } else {
      // NOTE: use Dx12ProgramImpl to avoid using LlvmRuntimeExecutor for dx12.
#ifdef TI_WITH_DX12
      TI_ASSERT(directx12::is_dx12_api_available());
      program_impl_ = std::make_unique<Dx12ProgramImpl>(config);
#else
      TI_ERROR("This taichi is not compiled with DX12");
#endif
    }
#else
    TI_ERROR("This taichi is not compiled with LLVM");
#endif
  } else if (config.arch == Arch::metal) {
#ifdef TI_WITH_METAL
    TI_ASSERT(metal::is_metal_api_available());
    program_impl_ = std::make_unique<MetalProgramImpl>(config);
#else
    TI_ERROR("This taichi is not compiled with Metal")
#endif
  } else if (config.arch == Arch::vulkan) {
#ifdef TI_WITH_VULKAN
    TI_ASSERT(vulkan::is_vulkan_api_available());
    program_impl_ = std::make_unique<VulkanProgramImpl>(config);
#else
    TI_ERROR("This taichi is not compiled with Vulkan")
#endif
  } else if (config.arch == Arch::dx11) {
#ifdef TI_WITH_DX11
    TI_ASSERT(directx11::is_dx_api_available());
    program_impl_ = std::make_unique<Dx11ProgramImpl>(config);
#else
    TI_ERROR("This taichi is not compiled with DX11");
#endif
  } else if (config.arch == Arch::opengl) {
#ifdef TI_WITH_OPENGL
    TI_ASSERT(opengl::initialize_opengl(false));
    program_impl_ = std::make_unique<OpenglProgramImpl>(config);
#else
    TI_ERROR("This taichi is not compiled with OpenGL");
#endif
  } else if (config.arch == Arch::gles) {
#ifdef TI_WITH_OPENGL
    TI_ASSERT(opengl::initialize_opengl(true));
    program_impl_ = std::make_unique<OpenglProgramImpl>(config);
#else
    TI_ERROR("This taichi is not compiled with OpenGL");
#endif
  } else {
    TI_NOT_IMPLEMENTED
  }

  // program_impl_ should be set in the if-else branch above
  TI_ASSERT(program_impl_);

  // Phase 1c-D: propagate the user's vulkan_sparse_experimental opt-in to
  // the process-global extension table BEFORE any is_extension_supported()
  // query (the very next block already calls it for Extension::assertion).
  // Replaced for each Program; OR'd with legacy TI_VULKAN_SPARSE=1.
  set_vulkan_sparse_experimental(config.vulkan_sparse_experimental);
  // G9.1: same propagation pattern for quant_array / bit_struct on Vulkan.
  set_vulkan_quant_experimental(config.vulkan_quant_experimental);

  Device *compute_device = nullptr;
  compute_device = program_impl_->get_compute_device();
  // Must have handled all the arch fallback logic by this point.
  TI_ASSERT_INFO(num_instances_ == 0, "Only one instance at a time");
  total_compilation_time_ = 0;
  SNode::counter = 0;

  result_buffer = nullptr;
  finalized_ = false;

  if (!is_extension_supported(config.arch, Extension::assertion)) {
    if (config.check_out_of_bound) {
      TI_WARN("Out-of-bound access checking is not supported on arch={}",
              arch_name(config.arch));
      config.check_out_of_bound = false;
    }
  }

  Timelines::get_instance().set_enabled(config.timeline);

  initialize_runtime_backend_telemetry_baseline();

  // Install process-wide backend reporting only after every fallible Program
  // construction step and the single-instance check have succeeded. A failed
  // second Program must never overwrite the live Program's reporter.
  attach_runtime_fault_reporter();
  num_instances_ += 1;

  TI_TRACE("Program ({}) arch={} initialized.", fmt::ptr(this),
           arch_name(config.arch));
}

TypeFactory &Program::get_type_factory() {
  TI_WARN(
      "Program::get_type_factory() will be deprecated, Please use "
      "TypeFactory::get_instance()");
  return TypeFactory::get_instance();
}

Function *Program::create_function(const FunctionKey &func_key) {
  TI_TRACE("Creating function {}...", func_key.get_full_name());
  functions_.emplace_back(std::make_unique<Function>(this, func_key));
  TI_ASSERT(function_map_.count(func_key) == 0);
  function_map_[func_key] = functions_.back().get();
  return functions_.back().get();
}

void Program::materialize_runtime() {
  program_impl_->materialize_runtime(profiler.get(), &result_buffer);
  // Some backends create their Device lazily while materializing the runtime.
  attach_runtime_fault_reporter();
}

ThreadPool *Program::get_cpu_thread_pool() {
  TI_ERROR_IF(!arch_is_cpu(compile_config().arch),
              "CPU native primitive scheduler requested on a non-CPU "
              "backend.");
#ifdef TI_WITH_LLVM
  auto *const pool = get_llvm_program(this)->get_cpu_thread_pool();
  TI_ASSERT(pool != nullptr);
  return pool;
#else
  TI_ERROR("CPU native primitive scheduler requires LLVM support.");
  return nullptr;
#endif
}

void Program::set_cpu_scheduler_telemetry_enabled(bool enabled) {
  get_cpu_thread_pool()->set_telemetry_enabled(enabled);
}

std::unordered_map<std::string, std::uint64_t>
Program::debug_cpu_scheduler_telemetry(bool reset) {
  const auto stats = get_cpu_thread_pool()->telemetry_statistics(reset);
  return {
      {"schema_version", 1},
      {"enabled", stats.enabled ? 1u : 0u},
      {"jobs_submitted", stats.jobs_submitted},
      {"jobs_completed", stats.jobs_completed},
      {"queued_jobs", stats.queued_jobs},
      {"nested_serial_jobs", stats.nested_serial_jobs},
      {"tasks_requested", stats.tasks_requested},
      {"tasks_completed", stats.tasks_completed},
      {"nested_serial_tasks", stats.nested_serial_tasks},
      {"requested_worker_slots", stats.requested_worker_slots},
      {"joined_workers", stats.joined_workers},
      {"underfilled_jobs", stats.underfilled_jobs},
      {"cancelled_jobs", stats.cancelled_jobs},
      {"exception_jobs", stats.exception_jobs},
      {"queue_wait_ns", stats.queue_wait_ns},
      {"execution_ns", stats.execution_ns},
      {"submitter_wait_ns", stats.submitter_wait_ns},
      {"max_queue_depth", stats.max_queue_depth},
      {"max_requested_threads", stats.max_requested_threads},
      {"max_joined_workers", stats.max_joined_workers},
  };
}

void Program::set_kernel_executable_lifecycle_telemetry_enabled(bool enabled) {
  program_impl_->get_kernel_compilation_manager()
      .set_executable_lifecycle_telemetry_enabled(enabled);
}

KernelExecutableLifecycleStatistics
Program::debug_kernel_executable_lifecycle_statistics(bool reset) {
  return program_impl_->get_kernel_compilation_manager()
      .executable_lifecycle_statistics(reset);
}

void Program::attach_runtime_client(
    const std::shared_ptr<RuntimeClient> &client) {
  auto guard = acquire_runtime_resource_submission_guard();
  ensure_runtime_submission_allowed("attach runtime client");
  if (!runtime_clients_) {
    runtime_clients_ = std::make_unique<RuntimeClientRegistry>();
  }
  runtime_clients_->attach(client);
}

void Program::retain_runtime_client(
    const std::shared_ptr<RuntimeClient> &client) {
  auto guard = acquire_runtime_resource_submission_guard();
  ensure_runtime_submission_allowed("retain runtime client");
  if (!runtime_clients_) {
    runtime_clients_ = std::make_unique<RuntimeClientRegistry>();
  }
  runtime_clients_->retain(client);
}

void Program::retain_runtime_client(
    const std::shared_ptr<RuntimeClient> &client,
    const std::vector<SNodeTreeDependency> &snode_tree_dependencies) {
  // Match graph/tree-destruction lock order: tree lifecycle before resources.
  auto lifecycle_guard = acquire_snode_tree_lifecycle_read_guard();
  auto guard = acquire_runtime_resource_submission_guard();
  ensure_runtime_submission_allowed("retain SNode runtime client");
  // IDs can be reused, so qualify the frozen closure by generation before
  // registering it. Successful destruction removes every matching client
  // before an ID can become available to a new tree.
  validate_snode_tree_dependencies(snode_tree_dependencies, "Runtime client");
  std::vector<int> snode_tree_ids;
  snode_tree_ids.reserve(snode_tree_dependencies.size());
  for (const auto &dependency : snode_tree_dependencies)
    snode_tree_ids.push_back(dependency.tree_id);
  if (!runtime_clients_)
    runtime_clients_ = std::make_unique<RuntimeClientRegistry>();
  runtime_clients_->retain(client, std::move(snode_tree_ids));
}

void Program::detach_runtime_client(RuntimeClient *client) {
  // The borrower holds its own lifecycle lock and the existing submission
  // guard. Finalization invokes callbacks without either registry lock held.
  if (runtime_clients_) {
    runtime_clients_->detach(client);
  }
}

void Program::retain_external_storage_client(
    const std::shared_ptr<RuntimeClient> &client,
    const storage::StorageOwnerRef &owner) {
  auto guard = acquire_runtime_resource_submission_guard();
  ensure_runtime_submission_allowed("retain external storage client");
  const auto handle = external_dense_storage_handle(owner);
  TI_ERROR_IF(!handle, "External dense storage belongs to another Program");
  auto [result, lease] = external_dense_storage_resources_.acquire(handle);
  TI_ERROR_IF(
      result != ExternalDenseStorageRegistry::Result::kSuccess || !lease,
      "External storage client references a retired generation");
  if (!runtime_clients_)
    runtime_clients_ = std::make_unique<RuntimeClientRegistry>();
  // Whole-owner finalization closes registries before invoking client drains.
  // Keep the allocation alive through that ordering and through failed subset
  // retirement, even if the producer drops its own last view concurrently.
  runtime_clients_->retain_storage(
      client, {handle},
      std::make_shared<ExternalDenseStorageLease>(std::move(lease)));
}

gfx::GfxRuntime *Program::get_gfx_runtime_for_borrowing() {
#ifdef TI_WITH_VULKAN
  auto *impl = dynamic_cast<GfxProgramImpl *>(program_impl_.get());
  return impl ? impl->get_runtime() : nullptr;
#else
  return nullptr;
#endif
}

void Program::finalize() {
  if (active_runtime_storage_retirement_program == this)
    throw std::logic_error(
        "Cannot finalize a Program from a storage retirement callback");
  std::lock_guard<std::recursive_mutex> finalization_lock(
      runtime_finalization_mutex_);
  if (finalized_ || runtime_finalization_in_progress_) {
    return;
  }
  runtime_finalization_in_progress_ = true;
  struct FinalizingScope {
    bool &active;
    ~FinalizingScope() {
      active = false;
    }
  } finalizing_scope{runtime_finalization_in_progress_};

  runtime_fault_domain_->begin_finalizing();

  bool teardown_warning_reported = false;
  auto best_effort = [&](const char *step, auto &&operation) {
    try {
      operation();
      return true;
    } catch (const BackendRuntimeError &error) {
      runtime_fault_domain_->report_backend_error(error, 0);
      if (!runtime_fault_domain_->has_fatal_fault() &&
          !teardown_warning_reported) {
        teardown_warning_reported = true;
        TI_WARN("Program finalize step '{}' failed: {}", step, error.what());
      }
    } catch (const std::exception &error) {
      if (!runtime_fault_domain_->has_fatal_fault() &&
          !teardown_warning_reported) {
        teardown_warning_reported = true;
        TI_WARN("Program finalize step '{}' failed: {}", step, error.what());
      }
    } catch (...) {
      if (!runtime_fault_domain_->has_fatal_fault() &&
          !teardown_warning_reported) {
        teardown_warning_reported = true;
        TI_WARN("Program finalize step '{}' failed with an unknown error",
                step);
      }
    }
    return false;
  };

#ifdef TI_WITH_CUDA
  best_effort("retire CUDA execution domains", [&] {
    std::shared_ptr<cuda::ExecutionDomainRegistry> domains;
    {
      std::lock_guard<std::recursive_mutex> lock(
          runtime_resource_submission_mutex_);
      domains = cuda_execution_domains_;
    }
    if (domains)
      domains->retire();
  });
#endif
#ifdef TI_WITH_VULKAN
  best_effort("retire Vulkan execution domains", [&] {
    std::shared_ptr<vulkan::ExecutionDomainRegistry> domains;
    {
      std::lock_guard<std::recursive_mutex> lock(
          runtime_resource_submission_mutex_);
      domains = vulkan_execution_domains_;
    }
    if (domains)
      domains->retire();
  });
#endif
  best_effort("close runtime resources", [&] {
    std::lock_guard<std::recursive_mutex> submission_lock(
        runtime_resource_submission_mutex_);
    close_argpack_resources();
    close_ndarray_resources();
    close_texture_resources();
    close_external_dense_storage_resources();
    dense_field_staging_open_ = false;
  });
  TI_TRACE("Program finalizing...");

  bool synchronized = false;
  if (!runtime_fault_domain_->has_fatal_fault()) {
    synchronized = best_effort("backend synchronize", [&] {
      std::lock_guard<std::recursive_mutex> submission_lock(
          runtime_resource_submission_mutex_);
      RuntimeSubmissionWriteScope completion_submission_scope(this);
      program_impl_->synchronize();
      const bool had_submission = runtime_submission_pending_.exchange(
          false, std::memory_order_acq_rel);
      std::uint64_t submission_epoch =
          runtime_submission_epoch_.load(std::memory_order_relaxed);
      if (had_submission) {
        const std::uint64_t previous = runtime_submission_epoch_.fetch_add(
            1, std::memory_order_relaxed);
        TI_ASSERT(previous != (std::numeric_limits<std::uint64_t>::max)());
        submission_epoch = previous + 1;
      }
      complete_all_runtime_completions();
      release_completed_argpack_leases();
      release_completed_ndarray_leases();
      release_completed_texture_leases();
      release_completed_external_dense_storage_leases();
      release_completed_vulkan_native_resources();
      last_runtime_completion_submission_epoch_.store(
          submission_epoch, std::memory_order_release);
    });
  }
  if (!synchronized) {
    runtime_submission_pending_.store(false, std::memory_order_release);
    const auto fault = runtime_fault_domain_->snapshot();
    const std::string reason =
        fault.first_fault
            ? fault.first_fault->message
            : "Program finalized after backend synchronization failed";
    fail_all_runtime_completions(reason);
    release_completed_argpack_leases();
    release_completed_ndarray_leases();
    release_completed_texture_leases();
    release_completed_external_dense_storage_leases();
    release_completed_vulkan_native_resources();
  }
  best_effort("retire attached runtime clients", [&] {
    if (runtime_clients_) {
      runtime_clients_->retire();
    }
  });
  best_effort("clear primitive workspace arena",
              [&] { primitive_workspace_arena_.clear(); });
  if (compile_config().arch == Arch::vulkan) {
    best_effort("clear Vulkan graphics pipelines",
                [&] { vulkan_clear_graphics_pipelines(); });
    best_effort("clear Vulkan ray scenes",
                [&] { vulkan_clear_ray_scenes(); });
    best_effort("clear Vulkan FFT plans", [&] { vulkan_clear_fft_plans(); });
    best_effort("clear Vulkan Parallel Sort plans",
                [&] { vulkan_clear_parallel_sort_plans(); });
    best_effort("clear Vulkan SPD plans", [&] { vulkan_clear_spd_plans(); });
    best_effort("clear Vulkan primitive caches",
                [&] { vulkan_clear_primitive_caches(); });
  }
  if (compile_config().arch == Arch::cuda) {
    best_effort("clear CUDA cuDSS plans", [&] { cuda_clear_cudss_plans(); });
    best_effort("clear CUDA cuFFT plans", [&] { cuda_clear_cufft_plans(); });
    best_effort("clear CUDA cuBLAS GEMM provider",
                [&] { cuda_clear_cublas_gemm(); });
  }
  best_effort("finalize ArgPack resources",
              [&] { argpack_resources_.finalize({kArgPackResourceKind}); });
  best_effort("finalize Ndarray resources",
              [&] { ndarray_resources_.finalize({kNdarrayResourceKind}); });
  best_effort("finalize Texture resources",
              [&] { texture_resources_.finalize({kTextureResourceKind}); });
  best_effort("finalize external dense storage", [&] {
    external_dense_storage_resources_.finalize(
        {kExternalDenseStorageResourceKind});
  });
  best_effort("close dense-field staging", [&] {
    std::lock_guard<std::recursive_mutex> submission_lock(
        runtime_resource_submission_mutex_);
    close_dense_field_staging_resource();
  });
  best_effort("close Graph observation staging", [&] {
    std::lock_guard<std::recursive_mutex> submission_lock(
        runtime_resource_submission_mutex_);
    graph_observation_staging_.readback.reset();
    graph_observation_staging_.capacity = 0;
#ifdef TI_WITH_CUDA
    if (compile_config().arch == Arch::cuda &&
        runtime_fault_domain_->backend_calls_safe()) {
      auto context_guard = CUDAContext::get_instance().get_guard();
      auto &driver = CUDADriver::get_instance();
      for (const auto &entry : graph_observation_staging_.cuda_readbacks) {
        if (entry.second.host_ptr) {
          driver.mem_free_host(entry.second.host_ptr);
        }
      }
    }
#endif
    graph_observation_staging_.cuda_readbacks.clear();
    graph_observation_staging_.cuda_pinned_bytes = 0;
  });
  best_effort("clear CUDA completion event cache", [&] {
    if (runtime_completion_cuda_event_pool_) {
      runtime_completion_cuda_event_pool_->clear();
    }
  });
  if (arch_uses_llvm(compile_config().arch) ||
      compile_config().arch == Arch::vulkan) {
    best_effort("finalize backend runtime",
                [&] { program_impl_->finalize(); });
  }
  detach_runtime_fault_reporter();

  Stmt::reset_counter();

  finalized_ = true;
  num_instances_ -= 1;
  runtime_fault_domain_->mark_finalized();
  best_effort("write offline cache",
              [&] { program_impl_->dump_cache_data_to_disk(); });
  compile_config_ = default_compile_config;
  TI_TRACE("Program ({}) finalized_.", fmt::ptr(this));

  // Reset memory pool
  best_effort("reset host memory pool",
              [&] { HostMemoryPool::get_instance().reset(); });
}

HostMemoryPoolStats Program::get_host_memory_pool_stats() const {
#ifdef TI_WITH_LLVM
  if (auto *llvm_impl = dynamic_cast<LlvmProgramImpl *>(program_impl_.get())) {
    return llvm_impl->get_runtime_executor()->get_host_memory_pool_stats();
  }
#endif
  return HostMemoryPool::get_instance().get_stats();
}

void Program::clear_primitive_workspaces() {
  clear_primitive_workspaces_for(PrimitiveWorkspaceBackend::any,
                                 PrimitiveWorkspaceFamily::any);
}

void Program::clear_primitive_workspaces_for(
    PrimitiveWorkspaceBackend backend,
    PrimitiveWorkspaceFamily family) {
  // Block native/Graph host submissions before establishing completion. A
  // synchronize-before-retire sequence alone is unsafe: a caller that had
  // already acquired a workspace lease could enqueue after the wait returned.
  // The existing recursive resource-submission domain closes that gap without
  // adding any lock to ordinary kernel submission.
  auto submission_guard = acquire_runtime_resource_submission_guard();
  // Resource destructors may call backend deallocation APIs. Establish an
  // explicit completion boundary here instead of letting an arena budget or
  // cache lookup introduce an invisible wait after enqueue.
  synchronize();
  primitive_workspace_arena_.clear(backend, family);
}

int Program::default_block_dim(const CompileConfig &config) {
  if (arch_is_cpu(config.arch)) {
    return config.default_cpu_block_dim;
  } else {
    return config.default_gpu_block_dim;
  }
}

void Program::print_memory_profiler_info() {
  program_impl_->print_memory_profiler_info(snode_trees_, result_buffer);
}

std::size_t Program::get_snode_num_dynamically_allocated(SNode *snode) {
  return program_impl_->get_snode_num_dynamically_allocated(snode,
                                                            result_buffer);
}

void Program::reset_hash_snode_probe_stats() {
  program_impl_->reset_hash_snode_probe_stats(result_buffer);
}

std::vector<int64> Program::get_hash_snode_probe_stats() {
  return program_impl_->get_hash_snode_probe_stats(result_buffer);
}

DeviceAllocation Program::allocate_host_read_memory_on_device(
    std::size_t alloc_size,
    AllocUsage usage) {
  if (arch_is_cpu(compile_config().arch)) {
    return program_impl_->allocate_memory_on_device(alloc_size, result_buffer,
                                                    usage);
  }
  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(!device,
              "Host-readable Graph observation storage requires a compute "
              "device.");
  DeviceAllocation allocation;
  const RhiResult result = device->allocate_memory(
      {alloc_size, /*host_write=*/false, /*host_read=*/true,
       /*export_sharing=*/false, usage},
      &allocation);
  TI_ERROR_IF(result != RhiResult::success,
              "Unable to allocate host-readable Graph observation storage: "
              "{}",
              result);
  return allocation;
}

std::pair<const ArgPackType *, size_t>
Program::get_argpack_type_with_data_layout(const ArgPackType *old_ty,
                                           const std::string &layout) {
  // Convert to StructType
  auto *struct_type_old =
      TypeFactory::get_instance()
          .get_struct_type(old_ty->elements(), old_ty->get_layout())
          ->as<StructType>();
  // Call get_struct_type_with_data_layout
  auto [struct_type, size] = program_impl_->get_struct_type_with_data_layout(
      const_cast<StructType *>(struct_type_old), layout);
  // Convert back to ArgPackType
  auto *new_ty =
      TypeFactory::get_instance()
          .get_argpack_type(struct_type->elements(), struct_type->get_layout())
          ->as<ArgPackType>();
  return {new_ty, size};
}

std::pair<const StructType *, size_t> Program::get_struct_type_with_data_layout(
    const StructType *old_ty,
    const std::string &layout) {
  return program_impl_->get_struct_type_with_data_layout(old_ty, layout);
}

Program::~Program() {
  if (lifetime_token_) {
    lifetime_token_->invalidate();
  }
  lifetime_token_.reset();
  finalize();
}

DeviceCapabilityConfig translate_devcaps(const std::vector<std::string> &caps) {
  // Each device capability assignment is named like this:
  // - `spirv_version=1.3`
  // - `spirv_has_int8`
  DeviceCapabilityConfig cfg{};
  for (const std::string &cap : caps) {
    std::string_view key;
    uint32_t value;
    size_t ieq = cap.find('=');
    if (ieq == std::string::npos) {
      key = cap;
      value = 1;
    } else {
      key = std::string_view(cap.c_str(), ieq);
      value = (uint32_t)std::atol(cap.c_str() + ieq + 1);
    }
    DeviceCapability devcap = str2devcap(key);
    cfg.set(devcap, value);
  }

  // Assign default caps (that always present).
  if (!cfg.contains(DeviceCapability::spirv_version)) {
    cfg.set(DeviceCapability::spirv_version, 0x10300);
  }
  return cfg;
}

std::unique_ptr<AotModuleBuilder> Program::make_aot_module_builder(
    Arch arch, const std::vector<std::string> &caps, const std::string &format) {
  if (format == "unified-bc-library") {
#ifdef TI_WITH_LLVM
    TI_ERROR_IF(compile_config().arch != arch, "Unified LLVM frontend target differs from the active Program");
    return LLVM::make_unified_aot_module_builder(compile_config(), translate_devcaps(caps));
#else
    TI_ERROR("Unified bitcode libraries require an LLVM-enabled producer");
#endif
  }
  auto builder = make_aot_module_builder(arch, caps);
  if (builder && !format.empty()) builder->set_artifact_format(format);
  return builder;
}

std::unique_ptr<AotModuleBuilder> Program::make_aot_module_builder(
    Arch arch,
    const std::vector<std::string> &caps) {
  DeviceCapabilityConfig cfg = translate_devcaps(caps);
  // FIXME: This couples the runtime backend with the target AOT backend. E.g.
  // If we want to build a Metal AOT module, we have to be on the macOS
  // platform. Consider decoupling this part
  if (arch_uses_llvm(compile_config().arch) ||
      compile_config().arch == Arch::metal ||
      compile_config().arch == Arch::vulkan ||
      compile_config().arch == Arch::opengl ||
      compile_config().arch == Arch::gles ||
      compile_config().arch == Arch::dx12) {
    return program_impl_->make_aot_module_builder(cfg);
  }
  return nullptr;
}

int Program::allocate_snode_tree_id() {
  if (auto *registry = program_impl_->get_snode_tree_id_registry()) {
    // AOT may occupy a retired JIT slot or the next index. Preserve those
    // holes for later reuse without exposing them as active JIT trees.
    std::vector<int> occupied;
    try {
      while (true) {
        const bool reuse = !free_snode_tree_ids_.empty();
        TI_ERROR_IF(!reuse && snode_trees_.size() >=
                                 std::size_t(std::numeric_limits<int>::max()),
                    "Program SNode tree ID space exhausted");
        const int id = reuse ? free_snode_tree_ids_.top()
                             : static_cast<int>(snode_trees_.size());
        if (registry->try_reserve(id)) {
          if (reuse) free_snode_tree_ids_.pop();
          for (auto it = occupied.rbegin(); it != occupied.rend(); ++it)
            free_snode_tree_ids_.push(*it);
          return id;
        }
        occupied.push_back(id);
        if (reuse) {
          free_snode_tree_ids_.pop();
        } else {
          snode_trees_.emplace_back(nullptr);
          snode_tree_generations_.push_back(0);
          snode_tree_active_.push_back(0);
        }
      }
    } catch (...) {
      for (auto it = occupied.rbegin(); it != occupied.rend(); ++it)
        free_snode_tree_ids_.push(*it);
      throw;
    }
  }
  if (free_snode_tree_ids_.empty()) {
    return snode_trees_.size();
  } else {
    int id = free_snode_tree_ids_.top();
    free_snode_tree_ids_.pop();
    return id;
  }
}

void Program::enqueue_compute_op_lambda(
    std::function<void(Device *device, CommandList *cmdlist)> op,
    const std::vector<ComputeOpImageRef> &image_refs) {
#ifdef TI_WITH_VULKAN
  if (try_record_vulkan_native_command(this, op)) {
    return;
  }
#endif
  program_impl_->enqueue_compute_op_lambda(op, image_refs);
}

StreamSemaphore Program::enqueue_graphics_op_lambda(
    std::function<void(GraphicsDevice *device, CommandList *cmdlist)> op,
    const std::vector<ComputeOpImageRef> &image_refs,
    const std::vector<std::uint64_t> &replay_key) {
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Runtime-ordered graphics commands currently require Vulkan.");
#ifdef TI_WITH_VULKAN
  TI_ERROR_IF(vulkan_native_command_recording_context != nullptr,
              "Graphics commands cannot be nested into a compute native "
              "command recording.");
#endif
  return program_impl_->enqueue_graphics_op_lambda(std::move(op), image_refs,
                                                   replay_key);
}

}  // namespace taichi::lang
