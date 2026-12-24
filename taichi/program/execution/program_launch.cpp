#include "taichi/program/program.h"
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
using namespace program_detail;

namespace {
std::uint64_t ordinary_launch_now_ns() noexcept {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}
}  // namespace

namespace {
// Compact correlation hints for the existing 32-byte trace slot. The full
// specialization remains authoritative in task_manifest(), never in the trace.
std::uint32_t trace_tag(const std::string &text) noexcept {
  if (text.empty())
    return 0;
  std::uint32_t hash = 2166136261u;
  for (unsigned char c : text)
    hash = (hash ^ c) * 16777619u;
  return hash;
}
}  // namespace

void Program::launch_kernel(const KernelExecutionHandle &execution,
                            LaunchContextBuilder &ctx) {
  TI_ERROR_IF(!execution.active(), "Kernel execution has retired");
  const auto &compiled_kernel_data = execution.compiled();
  const auto *registration = &execution.registration();
  ensure_runtime_submission_allowed("kernel launch");
  std::optional<RuntimeTraceRecorder::Scope> trace;
  if (runtime_trace_.enabled()) {
    const auto key = trace_tag(compiled_kernel_data.kernel_identity());
    trace.emplace(&runtime_trace_, RuntimeTraceEventKind::kKernelSubmission,
                  (std::uint64_t{key} << 32) | trace_tag(ctx.dispatch_label()));
  }
  if (ctx.argpack_ptrs.empty() && ctx.ndarray_ptrs.empty() &&
      ctx.texture_ptrs.empty() && ctx.dense_storage_ptrs.empty()) {
    const bool attribute = ordinary_launch_attribution_.enabled;
    const std::uint64_t total_started =
        attribute ? ordinary_launch_now_ns() : 0;
    if (attribute) {
      ordinary_launch_attribution_.launches.fetch_add(
          1, std::memory_order_relaxed);
      ordinary_launch_attribution_.no_resource_fast_path.fetch_add(
          1, std::memory_order_relaxed);
    }
    auto launch_backend = [&] {
      const std::uint64_t started = attribute ? ordinary_launch_now_ns() : 0;
      program_impl_->get_kernel_launcher().launch_kernel(compiled_kernel_data,
                                                         *registration, ctx);
      if (attribute) {
        ordinary_launch_attribution_.backend_submit_ns.fetch_add(
            ordinary_launch_now_ns() - started, std::memory_order_relaxed);
      }
    };
    auto account_completion = [&] {
      const std::uint64_t started = attribute ? ordinary_launch_now_ns() : 0;
      account_runtime_submission(RuntimeSubmissionKind::kKernel);
      check_runtime_error_after_kernel_launch(compiled_kernel_data);
      if (attribute) {
        ordinary_launch_attribution_.completion_accounting_ns.fetch_add(
            ordinary_launch_now_ns() - started, std::memory_order_relaxed);
      }
    };
    auto finish_attribution = [&] {
      if (attribute) {
        ordinary_launch_attribution_.total_host_ns.fetch_add(
            ordinary_launch_now_ns() - total_started,
            std::memory_order_relaxed);
      }
    };
    // Keep the pre-registry ordinary-launch machine path intact. Routing this
    // overwhelmingly common case through launch_kernel_impl() added an
    // out-of-line call, optional guard construction, and a registered-handle
    // branch even though none of them can contribute ownership here.
    if (active_snode_tree_lifecycle_program != this &&
        (!ordinary_snode_guard_elision_enabled_ ||
         compiled_kernel_data.has_snode_tree_dependencies())) {
      const std::uint64_t started = attribute ? ordinary_launch_now_ns() : 0;
      auto lifecycle_guard = acquire_snode_tree_lifecycle_read_guard();
      if (attribute) {
        ordinary_launch_attribution_.snode_guard_acquisitions.fetch_add(
            1, std::memory_order_relaxed);
        ordinary_launch_attribution_.snode_guard_wait_ns.fetch_add(
            ordinary_launch_now_ns() - started,
            std::memory_order_relaxed);
      }
      if (!runtime_completion_tracking_enabled_.load(
              std::memory_order_acquire)) {
        launch_backend();
        account_completion();
        finish_attribution();
        return;
      }
      auto completion_scope = acquire_runtime_submission_scope();
      launch_backend();
      account_completion();
      finish_attribution();
      return;
    }
    if (active_snode_tree_lifecycle_program != this && attribute) {
      ordinary_launch_attribution_.snode_guard_elisions.fetch_add(
          1, std::memory_order_relaxed);
    }
    if (!runtime_completion_tracking_enabled_.load(
            std::memory_order_acquire)) {
      launch_backend();
      account_completion();
      finish_attribution();
      return;
    }
    auto completion_scope = acquire_runtime_submission_scope();
    launch_backend();
    account_completion();
    finish_attribution();
    return;
  }

  if (active_runtime_resource_graph_program == this && ctx.argpack_ptrs.empty()) {
    const bool attribute = ordinary_launch_attribution_.enabled;
    const std::uint64_t total_started =
        attribute ? ordinary_launch_now_ns() : 0;
    if (attribute) {
      ordinary_launch_attribution_.launches.fetch_add(
          1, std::memory_order_relaxed);
      ordinary_launch_attribution_.graph_transaction_dispatches.fetch_add(
          1, std::memory_order_relaxed);
    }
    // The enclosing Graph transaction has validated and pinned every runtime
    // argument while owning runtime_resource_submission_mutex_. Per-dispatch
    // owner/handle checks remain, but no registry lookup or recursive lock is
    // needed here.
    TI_ASSERT(ctx.argpack_ptrs.empty());
    resolve_ndarray_launch_context_under_guard(ctx);
    resolve_runtime_storage_launch_context_under_guard(ctx);
    resolve_texture_launch_context_under_guard(ctx);
    auto completion_scope = acquire_runtime_submission_scope();
    const std::uint64_t backend_started =
        attribute ? ordinary_launch_now_ns() : 0;
    program_impl_->get_kernel_launcher().launch_kernel(compiled_kernel_data,
                                                       *registration, ctx);
    if (attribute) {
      ordinary_launch_attribution_.backend_submit_ns.fetch_add(
          ordinary_launch_now_ns() - backend_started,
          std::memory_order_relaxed);
    }
    const std::uint64_t completion_started =
        attribute ? ordinary_launch_now_ns() : 0;
    account_runtime_submission(RuntimeSubmissionKind::kKernel);
    check_runtime_error_after_kernel_launch(compiled_kernel_data);
    if (attribute) {
      ordinary_launch_attribution_.completion_accounting_ns.fetch_add(
          ordinary_launch_now_ns() - completion_started,
          std::memory_order_relaxed);
      ordinary_launch_attribution_.total_host_ns.fetch_add(
          ordinary_launch_now_ns() - total_started,
          std::memory_order_relaxed);
    }
    return;
  }
  launch_kernel_impl(compiled_kernel_data, ctx, nullptr, registration);
}

void Program::launch_registered_kernel(
    const CompiledKernelData &compiled_kernel_data,
    KernelLaunchHandle handle,
    LaunchContextBuilder &ctx) {
  ensure_runtime_submission_allowed("registered kernel launch");
  std::optional<RuntimeTraceRecorder::Scope> trace;
  if (runtime_trace_.enabled()) {
    const auto key = trace_tag(compiled_kernel_data.kernel_identity());
    trace.emplace(&runtime_trace_, RuntimeTraceEventKind::kKernelSubmission,
                  (std::uint64_t{key} << 32) | trace_tag(ctx.dispatch_label()));
  }
  launch_kernel_impl(compiled_kernel_data, ctx, &handle, nullptr);
}

void Program::launch_kernel_impl(const CompiledKernelData &compiled_kernel_data,
                                 LaunchContextBuilder &ctx,
                                 const KernelLaunchHandle *registered_handle,
                                 const KernelRegistrationState *registration) {
  const bool attribute = ordinary_launch_attribution_.enabled;
  const std::uint64_t total_started =
      attribute ? ordinary_launch_now_ns() : 0;
  if (attribute) {
    ordinary_launch_attribution_.launches.fetch_add(
        1, std::memory_order_relaxed);
    const bool has_resources =
        !ctx.argpack_ptrs.empty() || !ctx.ndarray_ptrs.empty() ||
        !ctx.texture_ptrs.empty() || !ctx.dense_storage_ptrs.empty();
    if (has_resources) {
      ordinary_launch_attribution_.general_resource_launches.fetch_add(
          1, std::memory_order_relaxed);
    } else {
      ordinary_launch_attribution_.no_resource_fast_path.fetch_add(
          1, std::memory_order_relaxed);
    }
    if (ctx.argpack_ptrs.empty() && !ctx.ndarray_ptrs.empty() &&
        ctx.texture_ptrs.empty() && ctx.dense_storage_ptrs.empty()) {
      ordinary_launch_attribution_.owned_ndarray_only_launches.fetch_add(
          1, std::memory_order_relaxed);
    }
  }
  auto finish_attribution = [&] {
    if (attribute) {
      ordinary_launch_attribution_.total_host_ns.fetch_add(
          ordinary_launch_now_ns() - total_started,
          std::memory_order_relaxed);
    }
  };
  struct ResolvedDenseBindingReset {
    LaunchContextBuilder *ctx;
    ~ResolvedDenseBindingReset() {
      ctx->clear_resolved_dense_storage();
    }
  } resolved_dense_binding_reset{&ctx};

  std::optional<SNodeTreeLifecycleReadGuard> lifecycle_guard;
  if (active_snode_tree_lifecycle_program != this &&
      (!ordinary_snode_guard_elision_enabled_ ||
       compiled_kernel_data.has_snode_tree_dependencies())) {
    // Global lock order is SNodeTree lifecycle -> runtime-resource submission.
    // Graph already holds the former; ordinary launches acquire it here.
    const std::uint64_t started = attribute ? ordinary_launch_now_ns() : 0;
    lifecycle_guard.emplace(acquire_snode_tree_lifecycle_read_guard());
    if (attribute) {
      ordinary_launch_attribution_.snode_guard_acquisitions.fetch_add(
          1, std::memory_order_relaxed);
      ordinary_launch_attribution_.snode_guard_wait_ns.fetch_add(
          ordinary_launch_now_ns() - started, std::memory_order_relaxed);
    }
  } else if (active_snode_tree_lifecycle_program != this && attribute) {
    ordinary_launch_attribution_.snode_guard_elisions.fetch_add(
        1, std::memory_order_relaxed);
  }
  // launch_kernel() handles the dominant no-resource path before entering this
  // ownership-oriented slow path. Keep a defensive fast path for internal
  // registered-handle callers that do not make the same promise.
  if (ctx.argpack_ptrs.empty() && ctx.ndarray_ptrs.empty() &&
      ctx.texture_ptrs.empty() && ctx.dense_storage_ptrs.empty()) {
    auto completion_scope = acquire_runtime_submission_scope();
    const std::uint64_t backend_started =
        attribute ? ordinary_launch_now_ns() : 0;
    if (registered_handle) {
      program_impl_->get_kernel_launcher().launch_registered_kernel(
          compiled_kernel_data, *registered_handle, ctx);
    } else {
      program_impl_->get_kernel_launcher().launch_kernel(compiled_kernel_data,
                                                         *registration, ctx);
    }
    if (attribute) {
      ordinary_launch_attribution_.backend_submit_ns.fetch_add(
          ordinary_launch_now_ns() - backend_started,
          std::memory_order_relaxed);
    }
    const std::uint64_t completion_started =
        attribute ? ordinary_launch_now_ns() : 0;
    account_runtime_submission(RuntimeSubmissionKind::kKernel);
    check_runtime_error_after_kernel_launch(compiled_kernel_data);
    if (attribute) {
      ordinary_launch_attribution_.completion_accounting_ns.fetch_add(
          ordinary_launch_now_ns() - completion_started,
          std::memory_order_relaxed);
    }
    finish_attribution();
    return;
  }

  if (active_runtime_resource_graph_program == this && ctx.argpack_ptrs.empty()) {
    TI_ASSERT(ctx.argpack_ptrs.empty());
    resolve_ndarray_launch_context_under_guard(ctx);
    resolve_runtime_storage_launch_context_under_guard(ctx);
    resolve_texture_launch_context_under_guard(ctx);
    auto completion_scope = acquire_runtime_submission_scope();
    const std::uint64_t backend_started =
        attribute ? ordinary_launch_now_ns() : 0;
    if (registered_handle) {
      program_impl_->get_kernel_launcher().launch_registered_kernel(
          compiled_kernel_data, *registered_handle, ctx);
    } else {
      program_impl_->get_kernel_launcher().launch_kernel(compiled_kernel_data,
                                                         *registration, ctx);
    }
    if (attribute) {
      ordinary_launch_attribution_.backend_submit_ns.fetch_add(
          ordinary_launch_now_ns() - backend_started,
          std::memory_order_relaxed);
    }
    const std::uint64_t completion_started =
        attribute ? ordinary_launch_now_ns() : 0;
    account_runtime_submission(RuntimeSubmissionKind::kKernel);
    check_runtime_error_after_kernel_launch(compiled_kernel_data);
    if (attribute) {
      ordinary_launch_attribution_.completion_accounting_ns.fetch_add(
          ordinary_launch_now_ns() - completion_started,
          std::memory_order_relaxed);
    }
    finish_attribution();
    return;
  }

  if (ctx.argpack_ptrs.empty() && ctx.ndarray_ptrs.empty() &&
      ctx.dense_storage_ptrs.empty()) {
    // Texture-only kernels are common in staging and visualization. Do not
    // value-initialize the unrelated ArgPack/Ndarray inline lease arrays on
    // every submission. This keeps the same submission transaction and
    // failure recovery as the general mixed-resource path below.
    const std::uint64_t lock_started =
        attribute ? ordinary_launch_now_ns() : 0;
    std::unique_lock<std::recursive_mutex> resource_submission_lock(
        runtime_resource_submission_mutex_);
    if (attribute) {
      ordinary_launch_attribution_.resource_lock_acquisitions.fetch_add(
          1, std::memory_order_relaxed);
      ordinary_launch_attribution_.resource_lock_wait_ns.fetch_add(
          ordinary_launch_now_ns() - lock_started,
          std::memory_order_relaxed);
    }
    auto completion_scope = acquire_runtime_submission_scope();
    const bool retain_resources_until_sync =
        arch_is_gpu(compile_config().arch);
    const std::uint64_t resolution_started =
        attribute ? ordinary_launch_now_ns() : 0;
    TextureLaunchLeases texture_leases;
    if (retain_resources_until_sync) {
      texture_leases = acquire_texture_launch_leases(ctx);
    } else {
      resolve_texture_launch_context(ctx);
    }
    if (attribute) {
      ordinary_launch_attribution_.resource_resolution_ns.fetch_add(
          ordinary_launch_now_ns() - resolution_started,
          std::memory_order_relaxed);
    }

    bool pin_attempted = false;
    auto pin_after_submission = [&] {
      if (!retain_resources_until_sync || pin_attempted) {
        return;
      }
      pin_attempted = true;
      if (texture_leases.empty()) {
        return;
      }
      try {
        pin_texture_launch_leases(texture_leases);
      } catch (...) {
        program_impl_->synchronize();
        release_completed_texture_leases();
        throw;
      }
    };
    auto launch = [&] {
      const std::uint64_t backend_started =
          attribute ? ordinary_launch_now_ns() : 0;
      if (registered_handle) {
        program_impl_->get_kernel_launcher().launch_registered_kernel(
            compiled_kernel_data, *registered_handle, ctx);
      } else {
        program_impl_->get_kernel_launcher().launch_kernel(compiled_kernel_data,
                                                           *registration, ctx);
      }
      if (attribute) {
        ordinary_launch_attribution_.backend_submit_ns.fetch_add(
            ordinary_launch_now_ns() - backend_started,
            std::memory_order_relaxed);
      }
      const std::uint64_t completion_started =
          attribute ? ordinary_launch_now_ns() : 0;
      account_runtime_submission(RuntimeSubmissionKind::kKernel);
      pin_after_submission();
      check_runtime_error_after_kernel_launch(compiled_kernel_data);
      if (attribute) {
        ordinary_launch_attribution_.completion_accounting_ns.fetch_add(
            ordinary_launch_now_ns() - completion_started,
            std::memory_order_relaxed);
      }
    };
    try {
      launch();
    } catch (...) {
      const std::exception_ptr launch_error = std::current_exception();
      if (retain_resources_until_sync && !pin_attempted) {
        try {
          pin_after_submission();
        } catch (...) {
        }
      }
      std::rethrow_exception(launch_error);
    }
    finish_attribution();
    return;
  }

  const std::uint64_t lock_started =
      attribute ? ordinary_launch_now_ns() : 0;
  std::unique_lock<std::recursive_mutex> resource_submission_lock(
      runtime_resource_submission_mutex_);
  if (attribute) {
    ordinary_launch_attribution_.resource_lock_acquisitions.fetch_add(
        1, std::memory_order_relaxed);
    ordinary_launch_attribution_.resource_lock_wait_ns.fetch_add(
        ordinary_launch_now_ns() - lock_started,
        std::memory_order_relaxed);
  }
  auto completion_scope = acquire_runtime_submission_scope();
  const bool retain_resources_until_sync = arch_is_gpu(compile_config().arch);
  const std::uint64_t resolution_started =
      attribute ? ordinary_launch_now_ns() : 0;
  ArgPackLaunchLeases argpack_leases;
  if (!ctx.argpack_ptrs.empty()) {
    argpack_leases = acquire_argpack_launch_leases(ctx);
  }
  NdarrayLaunchLeases ndarray_leases;
  if (!ctx.ndarray_ptrs.empty()) {
    if (retain_resources_until_sync) {
      ndarray_leases = acquire_ndarray_launch_leases(ctx);
    } else {
      resolve_ndarray_launch_context(ctx);
    }
  }
  ExternalDenseStorageLaunchLeases external_dense_storage_leases;
  if (!ctx.dense_storage_ptrs.empty()) {
    resolve_dense_storage_launch_context(ctx, ndarray_leases,
                                         external_dense_storage_leases);
  }
  TextureLaunchLeases texture_leases;
  if (!ctx.texture_ptrs.empty()) {
    if (retain_resources_until_sync) {
      texture_leases = acquire_texture_launch_leases(ctx);
    } else {
      resolve_texture_launch_context(ctx);
    }
  }
  if (attribute) {
    ordinary_launch_attribution_.resource_resolution_ns.fetch_add(
        ordinary_launch_now_ns() - resolution_started,
        std::memory_order_relaxed);
  }

  ExternalAccessEpoch external_access_epoch;
  begin_external_access_epoch(external_access_epoch, external_dense_storage_leases);
  bool pin_attempted = false;
  auto pin_after_submission = [&] {
    if (!retain_resources_until_sync || pin_attempted) {
      return;
    }
    pin_attempted = true;
    try {
      if (!argpack_leases.empty()) {
        pin_argpack_launch_leases(argpack_leases);
      }
      if (!ndarray_leases.empty()) {
        pin_ndarray_launch_leases(ndarray_leases);
      }
      if (!texture_leases.empty()) {
        pin_texture_launch_leases(texture_leases);
      }
      if (!external_dense_storage_leases.empty()) {
        pin_external_dense_storage_launch_leases(
            external_dense_storage_leases);
      }
    } catch (...) {
      // Submission already happened. If metadata allocation fails, complete
      // the backend work before allowing the stack leases to unwind.
      program_impl_->synchronize();
      release_completed_argpack_leases();
      release_completed_ndarray_leases();
      release_completed_texture_leases();
      release_completed_external_dense_storage_leases();
      release_completed_vulkan_native_resources();
      throw;
    }
  };
  auto launch = [&] {
    const std::uint64_t backend_started =
        attribute ? ordinary_launch_now_ns() : 0;
    if (registered_handle) {
      program_impl_->get_kernel_launcher().launch_registered_kernel(
          compiled_kernel_data, *registered_handle, ctx);
    } else {
      program_impl_->get_kernel_launcher().launch_kernel(compiled_kernel_data,
                                                         *registration, ctx);
    }
    if (attribute) {
      ordinary_launch_attribution_.backend_submit_ns.fetch_add(
          ordinary_launch_now_ns() - backend_started,
          std::memory_order_relaxed);
    }
    const std::uint64_t completion_started =
        attribute ? ordinary_launch_now_ns() : 0;
    account_runtime_submission(RuntimeSubmissionKind::kKernel);
    pin_after_submission();
    check_runtime_error_after_kernel_launch(compiled_kernel_data);
    if (attribute) {
      ordinary_launch_attribution_.completion_accounting_ns.fetch_add(
          ordinary_launch_now_ns() - completion_started,
          std::memory_order_relaxed);
    }
  };

  try {
    launch();
    external_access_epoch.release();
  } catch (...) {
    const std::exception_ptr launch_error = std::current_exception();
    if (retain_resources_until_sync && !pin_attempted) {
      try {
        pin_after_submission();
      } catch (...) {
        // pin_after_submission synchronized before reporting its own failure;
        // preserve the backend exception that initiated this recovery path.
      }
    }
    try {
      external_access_epoch.release();
    } catch (...) {
    }
    std::rethrow_exception(launch_error);
  }
  finish_attribution();
}

void Program::RegisteredKernelExecutionPlan::launch(
    Program &program,
    LaunchContextBuilder &ctx) const {
  if (!dependencies_.empty()) {
    auto scope = begin_launch(program);
    scope->launch(ctx);
    return;
  }
  TI_ERROR_IF(&program != owner_,
              "Registered kernel execution plan belongs to another Program");
  TI_ASSERT(compiled_ != nullptr);
  TI_ERROR_IF(!execution_->active(), "Kernel execution plan has retired");
  if (program.ordinary_launch_attribution_.enabled) {
    program.ordinary_launch_attribution_.registered_execution_plan_launches
        .fetch_add(1, std::memory_order_relaxed);
  }
  program.launch_registered_kernel(*compiled_, handle_, ctx);
}

std::unique_ptr<Program::RegisteredKernelExecutionPlanLaunchScope>
Program::RegisteredKernelExecutionPlan::begin_launch(Program &program) const {
  TI_ERROR_IF(&program != owner_,
              "Registered kernel execution plan belongs to another Program");
  TI_ASSERT(compiled_ != nullptr);
  std::optional<SNodeTreeLifecycleReadGuard> lifecycle_guard;
  if (!dependencies_.empty()) {
    const bool attribute = program.ordinary_launch_attribution_.enabled;
    const std::uint64_t started = attribute ? ordinary_launch_now_ns() : 0;
    lifecycle_guard.emplace(
        program.acquire_snode_tree_lifecycle_read_guard());
    if (attribute) {
      program.ordinary_launch_attribution_.snode_guard_acquisitions.fetch_add(
          1, std::memory_order_relaxed);
      program.ordinary_launch_attribution_.snode_guard_wait_ns.fetch_add(
          ordinary_launch_now_ns() - started, std::memory_order_relaxed);
    }
    // Validate before Python constructs a context from the retained Kernel
    // ABI. The returned scope keeps this transaction live through submission.
    const std::uint64_t current_epoch = lifecycle_guard->epoch();
    if (validated_snode_tree_epoch_.load(std::memory_order_acquire) !=
        current_epoch) {
      if (attribute) {
        program.ordinary_launch_attribution_
            .registered_plan_snode_validation_scans.fetch_add(
                1, std::memory_order_relaxed);
      }
      program.validate_snode_tree_dependencies(
          dependencies_, "Registered kernel execution plan");
      validated_snode_tree_epoch_.store(current_epoch,
                                        std::memory_order_release);
    } else if (attribute) {
      program.ordinary_launch_attribution_
          .registered_plan_snode_validation_epoch_fast_hits.fetch_add(
              1, std::memory_order_relaxed);
    }
  }
  TI_ERROR_IF(!execution_->active(), "Kernel execution plan has retired");
  return std::unique_ptr<RegisteredKernelExecutionPlanLaunchScope>(
      new RegisteredKernelExecutionPlanLaunchScope(
          &program, execution_, handle_, std::move(lifecycle_guard)));
}

void Program::RegisteredKernelExecutionPlanLaunchScope::launch(
    LaunchContextBuilder &ctx) {
  TI_ERROR_IF(launched_,
              "Registered kernel execution plan launch scope was already used");
  TI_ASSERT(program_ != nullptr);
  TI_ASSERT(compiled_ != nullptr);
  TI_ERROR_IF(!execution_->active(), "Kernel execution plan has retired");
  launched_ = true;
  if (program_->ordinary_launch_attribution_.enabled) {
    program_->ordinary_launch_attribution_.registered_execution_plan_launches
        .fetch_add(1, std::memory_order_relaxed);
  }
  program_->launch_registered_kernel(*compiled_, handle_, ctx);
}

std::unique_ptr<Program::RegisteredKernelExecutionPlan>
Program::register_kernel_execution_plan(
    const CompileConfig &compile_config,
    const DeviceCapabilityConfig &caps,
    const Kernel &kernel_def,
    bool allow_snode_tree_dependencies) {
  auto lifecycle_guard = acquire_snode_tree_lifecycle_read_guard();
  auto execution =
      compile_kernel_execution_handle(compile_config, caps, kernel_def);
  const auto &compiled = execution->compiled();
  if (!execution->registration().get_handle() ||
      (compiled.has_snode_tree_dependencies() &&
       !allow_snode_tree_dependencies)) {
    return nullptr;
  }
  std::vector<SNodeTreeDependency> dependencies;
  if (compiled.has_snode_tree_dependencies()) {
    dependencies =
        snapshot_snode_tree_dependencies_unlocked(compiled.snode_tree_ids());
  }
  const std::uint64_t validated_snode_tree_epoch =
      dependencies.empty() ? 0 : lifecycle_guard.epoch();
  return std::unique_ptr<RegisteredKernelExecutionPlan>(
      new RegisteredKernelExecutionPlan(
          this, execution, *execution->registration().get_handle(),
          std::move(dependencies), validated_snode_tree_epoch));
}

void Program::compile_and_launch_kernel(
    const CompileConfig &compile_config,
    const DeviceCapabilityConfig &caps,
    const Kernel &kernel_def,
    LaunchContextBuilder &ctx) {
  const bool attribute = ordinary_launch_attribution_.enabled;
  const std::uint64_t total_started =
      attribute ? ordinary_launch_now_ns() : 0;
  std::optional<SNodeTreeLifecycleReadGuard> lifecycle_guard;
  const auto dependency_state = kernel_def.snode_tree_dependency_state();
  const bool needs_lifecycle_guard =
      !ordinary_snode_guard_elision_enabled_ ||
      dependency_state != Kernel::SNodeTreeDependencyState::none ||
      !kernel_def.has_matching_cached_request(compile_config, caps);
  if (needs_lifecycle_guard) {
    const std::uint64_t started = attribute ? ordinary_launch_now_ns() : 0;
    lifecycle_guard.emplace(acquire_snode_tree_lifecycle_read_guard());
    if (attribute) {
      ordinary_launch_attribution_.snode_guard_acquisitions.fetch_add(
          1, std::memory_order_relaxed);
      ordinary_launch_attribution_.snode_guard_wait_ns.fetch_add(
          ordinary_launch_now_ns() - started, std::memory_order_relaxed);
    }
  } else if (attribute) {
    ordinary_launch_attribution_.snode_guard_elisions.fetch_add(
        1, std::memory_order_relaxed);
  }
  const std::uint64_t compile_started =
      attribute ? ordinary_launch_now_ns() : 0;
  auto execution =
      compile_kernel_execution_handle(compile_config, caps, kernel_def);
  const auto &compiled = execution->compiled();
  if (attribute) {
    ordinary_launch_attribution_.compile_lookup_ns.fetch_add(
        ordinary_launch_now_ns() - compile_started,
        std::memory_order_relaxed);
  }
  if (ordinary_snode_guard_elision_enabled_ &&
      !compiled.has_snode_tree_dependencies()) {
    lifecycle_guard.reset();
  }
  launch_kernel(*execution, ctx);
  if (attribute) {
    ordinary_launch_attribution_.compile_and_launch_total_ns.fetch_add(
        ordinary_launch_now_ns() - total_started,
        std::memory_order_relaxed);
  }
}

void Program::check_runtime_error_after_kernel_launch(
    const CompiledKernelData &compiled_kernel_data) {
  if (!arch_uses_llvm(compiled_kernel_data.arch())) {
    return;
  }
  const bool check_runtime_error =
      compile_config().debug ||
      compiled_kernel_data.may_trigger_hash_overflow();
  if (ordinary_launch_attribution_.enabled) {
    auto &counter = check_runtime_error
                        ? ordinary_launch_attribution_.runtime_error_checks
                        : ordinary_launch_attribution_
                              .runtime_error_check_elisions;
    counter.fetch_add(1, std::memory_order_relaxed);
  }
  if (check_runtime_error) {
    program_impl_->check_runtime_error(result_buffer);
  }
}

void Program::debug_reset_ordinary_launch_attribution() noexcept {
  std::lock_guard<std::recursive_mutex> submission_lock(
      runtime_resource_submission_mutex_);
  auto &stats = ordinary_launch_attribution_;
#define TI_RESET_ORDINARY_LAUNCH_COUNTER(name) \
  stats.name.store(0, std::memory_order_relaxed)
  TI_RESET_ORDINARY_LAUNCH_COUNTER(launches);
  TI_RESET_ORDINARY_LAUNCH_COUNTER(no_resource_fast_path);
  TI_RESET_ORDINARY_LAUNCH_COUNTER(registered_execution_plan_launches);
  TI_RESET_ORDINARY_LAUNCH_COUNTER(graph_transaction_dispatches);
  TI_RESET_ORDINARY_LAUNCH_COUNTER(general_resource_launches);
  TI_RESET_ORDINARY_LAUNCH_COUNTER(owned_ndarray_only_launches);
  TI_RESET_ORDINARY_LAUNCH_COUNTER(snode_guard_acquisitions);
  TI_RESET_ORDINARY_LAUNCH_COUNTER(snode_guard_elisions);
  TI_RESET_ORDINARY_LAUNCH_COUNTER(registered_plan_snode_validation_scans);
  TI_RESET_ORDINARY_LAUNCH_COUNTER(
      registered_plan_snode_validation_epoch_fast_hits);
  TI_RESET_ORDINARY_LAUNCH_COUNTER(resource_lock_acquisitions);
  TI_RESET_ORDINARY_LAUNCH_COUNTER(ndarray_slot_validations);
  TI_RESET_ORDINARY_LAUNCH_COUNTER(ndarray_map_lookups);
  TI_RESET_ORDINARY_LAUNCH_COUNTER(ndarray_lease_clones);
  TI_RESET_ORDINARY_LAUNCH_COUNTER(ndarray_inflight_reuses);
  TI_RESET_ORDINARY_LAUNCH_COUNTER(ndarray_pins);
  TI_RESET_ORDINARY_LAUNCH_COUNTER(runtime_error_checks);
  TI_RESET_ORDINARY_LAUNCH_COUNTER(runtime_error_check_elisions);
  TI_RESET_ORDINARY_LAUNCH_COUNTER(total_host_ns);
  TI_RESET_ORDINARY_LAUNCH_COUNTER(compile_lookup_ns);
  TI_RESET_ORDINARY_LAUNCH_COUNTER(compile_and_launch_total_ns);
  TI_RESET_ORDINARY_LAUNCH_COUNTER(snode_guard_wait_ns);
  TI_RESET_ORDINARY_LAUNCH_COUNTER(resource_lock_wait_ns);
  TI_RESET_ORDINARY_LAUNCH_COUNTER(resource_resolution_ns);
  TI_RESET_ORDINARY_LAUNCH_COUNTER(backend_submit_ns);
  TI_RESET_ORDINARY_LAUNCH_COUNTER(completion_accounting_ns);
#undef TI_RESET_ORDINARY_LAUNCH_COUNTER
  if (program_impl_) {
    program_impl_->get_kernel_launcher().debug_reset_launch_attribution();
  }
}

std::unordered_map<std::string, std::uint64_t>
Program::debug_ordinary_launch_attribution() const {
  const auto &stats = ordinary_launch_attribution_;
  auto load = [](const std::atomic<std::uint64_t> &value) {
    return value.load(std::memory_order_relaxed);
  };
  std::unordered_map<std::string, std::uint64_t> result = {
      {"enabled", stats.enabled ? 1u : 0u},
      {"owned_ndarray_fast_path",
       ordinary_owned_ndarray_fast_path_enabled_ ? 1u : 0u},
      {"snode_guard_elision",
       ordinary_snode_guard_elision_enabled_ ? 1u : 0u},
      {"launches", load(stats.launches)},
      {"no_resource_fast_path", load(stats.no_resource_fast_path)},
      {"registered_execution_plan_launches",
       load(stats.registered_execution_plan_launches)},
      {"graph_transaction_dispatches",
       load(stats.graph_transaction_dispatches)},
      {"general_resource_launches", load(stats.general_resource_launches)},
      {"owned_ndarray_only_launches",
       load(stats.owned_ndarray_only_launches)},
      {"snode_guard_acquisitions", load(stats.snode_guard_acquisitions)},
      {"snode_guard_elisions", load(stats.snode_guard_elisions)},
      {"registered_plan_snode_validation_scans",
       load(stats.registered_plan_snode_validation_scans)},
      {"registered_plan_snode_validation_epoch_fast_hits",
       load(stats.registered_plan_snode_validation_epoch_fast_hits)},
      {"resource_lock_acquisitions", load(stats.resource_lock_acquisitions)},
      {"ndarray_slot_validations", load(stats.ndarray_slot_validations)},
      {"ndarray_map_lookups", load(stats.ndarray_map_lookups)},
      {"ndarray_lease_clones", load(stats.ndarray_lease_clones)},
      {"ndarray_inflight_reuses", load(stats.ndarray_inflight_reuses)},
      {"ndarray_pins", load(stats.ndarray_pins)},
      {"runtime_error_checks", load(stats.runtime_error_checks)},
      {"runtime_error_check_elisions",
       load(stats.runtime_error_check_elisions)},
      {"total_host_ns", load(stats.total_host_ns)},
      {"compile_lookup_ns", load(stats.compile_lookup_ns)},
      {"compile_and_launch_total_ns",
       load(stats.compile_and_launch_total_ns)},
      {"snode_guard_wait_ns", load(stats.snode_guard_wait_ns)},
      {"resource_lock_wait_ns", load(stats.resource_lock_wait_ns)},
      {"resource_resolution_ns", load(stats.resource_resolution_ns)},
      {"backend_submit_ns", load(stats.backend_submit_ns)},
      {"completion_accounting_ns", load(stats.completion_accounting_ns)},
  };
  if (program_impl_) {
    for (const auto &[name, value] :
         program_impl_->get_kernel_launcher().debug_launch_attribution()) {
      result.emplace("backend_" + name, value);
    }
  }
  return result;
}

}  // namespace taichi::lang
