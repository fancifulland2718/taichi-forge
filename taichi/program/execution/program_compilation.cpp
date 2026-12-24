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

bool Program::prepare_relocatable_kernel_template(
    const Kernel &kernel_def,
    const std::vector<int> &direct_template_tree_ids) {
  if (!kernel_def.definition_retired() ||
      kernel_def.get_cached_kernel_key().empty()) {
    return false;
  }
  std::vector<int> normalized = direct_template_tree_ids;
  std::sort(normalized.begin(), normalized.end());
  normalized.erase(std::unique(normalized.begin(), normalized.end()),
                   normalized.end());
  if (normalized != kernel_def.snode_tree_dependencies()) {
    return false;
  }
  auto lifecycle_guard = acquire_snode_tree_lifecycle_read_guard();
  auto dependencies =
      snapshot_snode_tree_dependencies_unlocked(normalized);
  return program_impl_->get_kernel_compilation_manager()
             .instantiate_relocatable_execution_handle(
                 kernel_def.get_cached_kernel_key(), dependencies) != nullptr;
}

bool Program::register_relocatable_kernel_template_candidate(
    const Kernel &kernel_def,
    const std::vector<int> &direct_template_tree_ids) {
  if (kernel_def.definition_retired()) {
    return false;
  }
  std::vector<int> normalized = direct_template_tree_ids;
  std::sort(normalized.begin(), normalized.end());
  normalized.erase(std::unique(normalized.begin(), normalized.end()),
                   normalized.end());
  std::lock_guard<std::mutex> lock(relocatable_kernel_candidate_mutex_);
  relocatable_kernel_candidates_[&kernel_def] = std::move(normalized);
  return true;
}

std::uint64_t Program::reclaim_relocatable_kernel_templates(
    std::size_t maximum_resident) {
  return program_impl_->get_kernel_compilation_manager()
      .reclaim_relocatable_templates(maximum_resident);
}

bool Program::snode_executable_reuse_enabled() const noexcept {
  return program_impl_->get_kernel_compilation_manager()
      .relocatable_reuse_enabled();
}

std::size_t Program::collect_unused_kernel_definitions(bool force) {
  // A first launch can compile a kernel inside a submission transaction.
  // Leave the sweep pending until an outer caller can take the write lock.
  if (active_snode_tree_lifecycle_program == this)
    return 0;
  // Match tree retirement's lock order. No device synchronization is needed:
  // submitted work owns executable state independently of frontend IR.
  std::unique_lock<std::shared_mutex> lifecycle_lock(snode_tree_lifecycle_mutex_);
  auto definitions_lock = acquire_kernel_definition_lock();
  if (!force && kernel_definitions_added_since_sweep_ <
                    kernels.size() / 2 + kernels.size() % 2) {
    return 0;
  }
  kernel_definitions_added_since_sweep_ = 0;
  std::size_t released_charges = 0;
  std::lock_guard<std::mutex> candidate_lock(relocatable_kernel_candidate_mutex_);
  kernels.erase(std::remove_if(kernels.begin(), kernels.end(),
                               [&](const std::unique_ptr<Kernel> &kernel) {
    if (!kernel->definition_unreferenced())
      return false;
    released_charges += kernel->release_specialization_charge();
    relocatable_kernel_candidates_.erase(kernel.get());
    return true;
  }), kernels.end());
  return released_charges;
}

std::vector<std::vector<int>> Program::unified_kernel_affine_arguments(
    const CompileConfig &config, const DeviceCapabilityConfig &caps,
    const Kernel &kernel) {
  // Explicit shared-staging plans can override LLVM stride qualification
  // after lowering. The portable format does not emit these plans.
  TI_ASSERT(!kernel.get_offload_execution_plan());
  // The portable reader has already resolved helpers and restored the typed
  // ExternalPtr/shape accesses. When these prove every array argument, no
  // target scheduling pass is needed just to describe the unbound callable.
  // A dead compact access or an opaque call may disappear during lowering.
  // Keep the target proof for those mixed or unresolved cases.
  auto direct = irpass::analysis::gather_kernel_runtime_dependencies(*kernel.ir);
  const auto array_count = std::count_if(
      kernel.nested_parameters.begin(), kernel.nested_parameters.end(),
      [](const auto &parameter) {
        return parameter.second.ptype == ParameterType::kNdarray;
      });
  if (direct.runtime_affine_arrays.size() == array_count &&
      std::all_of(direct.runtime_affine_arrays.begin(), direct.runtime_affine_arrays.end(),
                  [&](const auto &path) {
                    const auto it = kernel.nested_parameters.find(path);
                    return it != kernel.nested_parameters.end() &&
                           it->second.ptype == ParameterType::kNdarray;
                  }))
    return std::move(direct.runtime_affine_arrays);
  auto request = resolve_kernel_compile_request(config, caps, kernel.get_compile_tier_override());
  auto ir = program_impl_->get_kernel_compilation_manager().lower_kernel_ir(request, kernel, nullptr);
  return irpass::analysis::gather_kernel_runtime_dependencies(*ir).runtime_affine_arrays;
}

const CompiledKernelData &Program::compile_kernel(
    const CompileConfig &compile_config,
    const DeviceCapabilityConfig &caps,
    const Kernel &kernel_def) {
  std::optional<RuntimeTraceRecorder::Scope> trace;
  if (runtime_trace_.enabled())
    trace.emplace(&runtime_trace_, RuntimeTraceEventKind::kKernelPreparation);
  auto start_t = Time::get_time();
  TI_AUTO_PROF;
  auto &mgr = program_impl_->get_kernel_compilation_manager();
  const auto request = resolve_kernel_compile_request(
      compile_config, caps, kernel_def.get_compile_tier_override());
  if (kernel_def.ir == nullptr) {
    auto handle = mgr.instantiate_relocatable_execution_handle(
        kernel_def.get_or_create_kernel_key_for_cache(request.config(),
                                                      request.device_caps()),
        snapshot_snode_tree_dependencies(
            kernel_def.snode_tree_dependencies()));
    TI_ERROR_IF(
        handle == nullptr,
        "Cannot compile a kernel whose SNodeTree dependency has been "
        "destroyed; rebuild the kernel/Graph.");
    total_compilation_time_ += Time::get_time() - start_t;
    return handle->compiled();
  }
  const auto &ckd =
      mgr.load_or_compile(request, kernel_def);
  kernel_def.set_snode_tree_dependencies(ckd.snode_tree_ids());
  total_compilation_time_ += Time::get_time() - start_t;
  return ckd;
}

std::shared_ptr<KernelExecutionHandle>
Program::compile_kernel_execution_handle(
    const CompileConfig &compile_config,
    const DeviceCapabilityConfig &caps,
    const Kernel &kernel_def) {
  return compile_kernel_execution_handle(compile_config, caps, kernel_def, {});
}

std::shared_ptr<KernelExecutionHandle>
Program::compile_kernel_execution_handle(
    const CompileConfig &compile_config,
    const DeviceCapabilityConfig &caps,
    const Kernel &kernel_def,
    const std::function<std::unique_ptr<Kernel>()> &restore_source) {
  std::optional<RuntimeTraceRecorder::Scope> trace;
  if (runtime_trace_.enabled())
    trace.emplace(&runtime_trace_, RuntimeTraceEventKind::kKernelPreparation);
  auto start_t = Time::get_time();
  TI_AUTO_PROF;
  auto &mgr = program_impl_->get_kernel_compilation_manager();
  const auto request = resolve_kernel_compile_request(
      compile_config, caps, kernel_def.get_compile_tier_override());
  if (kernel_def.ir == nullptr) {
    auto handle = mgr.instantiate_relocatable_execution_handle(
        kernel_def.get_or_create_kernel_key_for_cache(request.config(),
                                                      request.device_caps()),
        snapshot_snode_tree_dependencies(
            kernel_def.snode_tree_dependencies()));
    TI_ERROR_IF(
        handle == nullptr,
        "Cannot compile a kernel whose SNodeTree dependency has been "
        "destroyed; rebuild the kernel/Graph.");
    total_compilation_time_ += Time::get_time() - start_t;
    return handle;
  }
  auto handle = mgr.load_or_compile_execution_handle(
      request, kernel_def, restore_source);
  kernel_def.set_snode_tree_dependencies(handle->compiled().snode_tree_ids());
  total_compilation_time_ += Time::get_time() - start_t;
  return handle;
}

const CompiledKernelData *Program::find_cached_kernel(
    const CompileConfig &compile_config,
    const std::string &kernel_key,
    const Kernel &kernel_def) {
  if (kernel_def.ir == nullptr) {
    auto handle = program_impl_->get_kernel_compilation_manager()
                      .instantiate_relocatable_execution_handle(
                          kernel_key,
                          snapshot_snode_tree_dependencies(
                              kernel_def.snode_tree_dependencies()));
    return handle == nullptr ? nullptr : &handle->compiled();
  }
  auto &mgr = program_impl_->get_kernel_compilation_manager();
  const auto *compiled = mgr.find_cached_kernel(
      kernel_key, kernel_def, compile_config.arch,
      compile_config.offline_cache);
  if (compiled != nullptr) {
    kernel_def.set_snode_tree_dependencies(compiled->snode_tree_ids());
  }
  return compiled;
}

std::shared_ptr<KernelExecutionHandle>
Program::find_cached_kernel_execution_handle(
    const CompileConfig &compile_config,
    const std::string &kernel_key,
    const Kernel &kernel_def) {
  if (kernel_def.ir == nullptr) {
    return program_impl_->get_kernel_compilation_manager()
        .instantiate_relocatable_execution_handle(
            kernel_key,
            snapshot_snode_tree_dependencies(
                kernel_def.snode_tree_dependencies()));
  }
  auto &mgr = program_impl_->get_kernel_compilation_manager();
  auto handle = mgr.find_cached_execution_handle(
      kernel_key, kernel_def, compile_config.arch,
      compile_config.offline_cache);
  if (handle != nullptr) {
    kernel_def.set_snode_tree_dependencies(
        handle->compiled().snode_tree_ids());
  }
  return handle;
}

// P5.b: batch / parallel kernel compilation.
//
// Design:
// 1. Compilation is dispatched to a ParallelExecutor with
//    `compile_config.num_compile_threads` workers.
// 2. All heavy lifting (IR passes, LLVM opt, SPIR-V codegen, GPU module load)
//    runs on worker threads. The main thread only submits + flushes.
// 3. Ordering: kernel compilation is order-independent at the C++ level —
//    @ti.func inlining and template specialization are resolved in Python
//    before a `Kernel` object ever reaches C++. Each kernel is compiled as a
//    self-contained unit.
// 4. Thread-safety:
//    - `KernelCompilationManager::load_or_compile` is guarded by its own
//      cache_mutex_ (P5.a) so concurrent cache hits/inserts are safe.
//    - LLVM: TaichiLLVMContext maintains per-thread state in a synchronized
//      registry; first-touch on a worker lazily clones the runtime module +
//      struct_modules from the main thread (which is already quiescent after
//      materialize_runtime). Exited workers retire their registry entries.
//    - CUDA: `cuModuleLoadDataEx` is serialized by CUDAContext::get_lock_guard
//      inside JITSessionCUDA; all optimization runs in parallel.
//    - Vulkan: SPIR-V codegen touches no shared state.
// 5. Error propagation: the first exception from any worker is captured and
//    rethrown on the calling thread after flush(); remaining workers still
//    finish their in-flight tasks so we never leave the executor in a bad
//    state.
//
// V7 (2026-04-26) — thread-local depth counter that tracks whether the
// current thread is acting as a compile_kernels outer worker. The LLVM
// codegen path consults this via Program::in_compile_kernels_worker() to
// avoid double-pool oversubscription. Only incremented when
// compile_config.compile_dag_scheduler is true.
namespace {
thread_local int g_compile_kernels_worker_depth = 0;

bool collect_unique_compile_kernels(
    const std::vector<const Kernel *> &kernels,
    std::vector<const Kernel *> &deduplicated) {
  if (kernels.size() <= 1) {
    return false;
  }

  bool has_duplicate = false;
  if (kernels.size() <= 32) {
    for (std::size_t i = 1; i < kernels.size() && !has_duplicate; ++i) {
      for (std::size_t j = 0; j < i; ++j) {
        if (kernels[i] == kernels[j]) {
          has_duplicate = true;
          break;
        }
      }
    }
    if (!has_duplicate) {
      return false;
    }
  }

  deduplicated.clear();
  deduplicated.reserve(kernels.size());
  std::unordered_set<const Kernel *> seen;
  seen.reserve(kernels.size());
  for (const Kernel *kernel : kernels) {
    if (seen.insert(kernel).second) {
      deduplicated.push_back(kernel);
    }
  }
  return deduplicated.size() != kernels.size();
}

class CompileKernelsWorkerDepthScope {
 public:
  explicit CompileKernelsWorkerDepthScope(bool enabled) : enabled_(enabled) {
    if (enabled_) {
      ++g_compile_kernels_worker_depth;
    }
  }

  ~CompileKernelsWorkerDepthScope() {
    if (enabled_) {
      --g_compile_kernels_worker_depth;
    }
  }

 private:
  bool enabled_{false};
};
}  // namespace

bool Program::in_compile_kernels_worker() {
  return g_compile_kernels_worker_depth > 0;
}

// Caller contract: do NOT destroy SNode trees concurrently with this call.
void Program::compile_kernels(
    const CompileConfig &compile_config,
    const std::vector<const Kernel *> &kernels) {
  if (kernels.empty()) {
    return;
  }
  auto start_t = Time::get_time();
  const auto caps = get_device_caps();
  // D4: the Python API returns the submitted task count, but the backend only
  // needs to compile each materialized specialization once. Keep the common
  // unique-task path allocation-free.
  std::vector<const Kernel *> deduplicated_jobs;
  const auto *compile_jobs = &kernels;
  if (collect_unique_compile_kernels(kernels, deduplicated_jobs)) {
    compile_jobs = &deduplicated_jobs;
  }

  const int n_compile_threads =
      std::max(1, compile_config.num_compile_threads);
  int n_workers = std::min<int>(n_compile_threads, (int)compile_jobs->size());

  auto &mgr = program_impl_->get_kernel_compilation_manager();
  const bool dag_mode = compile_config.compile_dag_scheduler;
  // V8.a (2026-04-26): when dag_mode is on and there are fewer kernels than
  // compile threads, skip the outer ParallelExecutor entirely. The serial
  // outer loop lets each kernel's inner offload pool (LLVM
  // compilation_workers / SPIR-V V2 std::async) consume the full T-wide
  // worker budget on its own. With V7 enabled the previous behaviour would
  // create only N outer workers and force inner-serial, leaving (T-N) cores
  // idle. See compile_doc/优化总规划.md §3.5.
  const bool prefer_inner_parallelism =
      dag_mode && (int)compile_jobs->size() < n_compile_threads;
  if (n_workers <= 1 || prefer_inner_parallelism) {
    // Fast path: honour the same serial path as compile_kernel.
    for (auto *k : *compile_jobs) {
      const auto request = resolve_kernel_compile_request(
          compile_config, caps, k->get_compile_tier_override());
      const auto &compiled =
          mgr.load_or_compile(request, *k);
      k->set_snode_tree_dependencies(compiled.snode_tree_ids());
    }
    total_compilation_time_ += Time::get_time() - start_t;
    return;
  }

  std::mutex err_mu;
  std::exception_ptr first_error;

  {
    ParallelExecutor exec("compile_kernels", n_workers);
    for (auto *k : *compile_jobs) {
      exec.enqueue([&, k]() {
        // V7: mark this worker so the LLVM inner pool stays serial.
        CompileKernelsWorkerDepthScope worker_scope(dag_mode);
        try {
          const auto request = resolve_kernel_compile_request(
              compile_config, caps, k->get_compile_tier_override());
          const auto &compiled = mgr.load_or_compile(
              request, *k);
          k->set_snode_tree_dependencies(compiled.snode_tree_ids());
        } catch (...) {
          std::lock_guard<std::mutex> g(err_mu);
          if (!first_error) {
            first_error = std::current_exception();
          }
        }
      });
    }
    // ~ParallelExecutor runs flush() implicitly via its destructor.
    exec.flush();
  }

  total_compilation_time_ += Time::get_time() - start_t;
  if (first_error) {
    std::rethrow_exception(first_error);
  }
}

}  // namespace taichi::lang
