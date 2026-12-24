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
std::uint64_t saturating_counter_delta(std::uint64_t current,
                                       std::uint64_t baseline) noexcept {
  return current >= baseline ? current - baseline : 0;
}

std::uint64_t saturating_counter_add(std::uint64_t lhs,
                                     std::uint64_t rhs) noexcept {
  const auto maximum = (std::numeric_limits<std::uint64_t>::max)();
  return lhs > maximum - rhs ? maximum : lhs + rhs;
}
}  // namespace

void Program::release_completed_argpack_leases() {
  ArgPackInflightLeaseMap completed;
  {
    std::lock_guard<std::mutex> lock(argpack_lifecycle_mutex_);
    completed.swap(argpack_inflight_leases_);
  }
  completed.clear();
}

void Program::release_completed_ndarray_leases() {
  NdarrayInflightLeaseMap completed;
  {
    std::lock_guard<std::mutex> lock(ndarray_lifecycle_mutex_);
    completed.swap(ndarray_inflight_leases_);
  }
  completed.clear();
}

void Program::release_completed_texture_leases() {
  TextureInflightLeaseMap completed;
  {
    std::lock_guard<std::mutex> lock(texture_lifecycle_mutex_);
    completed.swap(texture_inflight_leases_);
  }
  completed.clear();
}

void Program::release_completed_external_dense_storage_leases() {
  ExternalDenseStorageInflightLeaseMap completed;
  {
    std::lock_guard<std::mutex> lock(external_dense_storage_lifecycle_mutex_);
    completed.swap(external_dense_storage_inflight_leases_);
  }
  completed.clear();
}

void Program::pin_cuda_provider_plan(
    std::shared_ptr<CudaProviderCompletionResource> plan) {
  TI_ASSERT(plan != nullptr);
  const auto *identity = plan.get();
  const std::uint64_t token = plan->submission_retirement_token();
  const auto found = cuda_provider_inflight_plans_.find(identity);
  if (found == cuda_provider_inflight_plans_.end()) {
    cuda_provider_inflight_plans_.emplace(
        identity, CudaProviderInflightPlan{std::move(plan), token});
  } else if (token != 0) {
    found->second.retirement_token = token;
  }
}

void Program::release_completed_cuda_provider_plans() {
  CudaProviderInflightPlanMap completed;
  completed.swap(cuda_provider_inflight_plans_);
  for (auto &item : completed) {
    item.second.resource->on_submission_retired(item.second.retirement_token);
  }
  completed.clear();
}

void Program::release_completed_vulkan_native_resources() {
  // CUDA provider plans and Vulkan native objects share the same completion
  // retirement boundary even though their backend-specific ownership differs.
  release_completed_cuda_provider_plans();
  std::vector<void *> cuda_batch_events;
  {
    std::lock_guard<std::mutex> lock(cuda_batch_event_mutex_);
    cuda_batch_events.swap(cuda_batch_event_retirements_);
  }
  for (void *event : cuda_batch_events) {
    runtime_completion_cuda_event_pool_->release(event, /*reusable=*/true);
  }
  std::vector<std::shared_ptr<VulkanGraphicsPipelineResource>> graphics;
  std::vector<std::shared_ptr<VulkanTriangleSceneResource>> ray_scenes;
  std::vector<std::shared_ptr<VulkanRayResource>> ray_resources;
  {
    std::lock_guard<std::mutex> lock(vulkan_graphics_pipeline_mutex_);
    graphics.swap(vulkan_graphics_pipeline_retirements_);
  }
  {
    std::lock_guard<std::mutex> lock(vulkan_ray_scene_mutex_);
    ray_scenes.swap(vulkan_ray_scene_retirements_);
    ray_resources.swap(vulkan_ray_resource_retirements_);
  }
  graphics.clear();
  ray_scenes.clear();
  ray_resources.clear();
}

std::size_t Program::RuntimeCompletionResourceBatch::retained_resource_count(
    std::uint32_t kind) const noexcept {
  if (kind == kArgPackResourceKind) {
    return argpacks.size();
  }
  if (kind == kNdarrayResourceKind) {
    return ndarrays.size();
  }
  if (kind == kTextureResourceKind) {
    return textures.size();
  }
  if (kind == kExternalDenseStorageResourceKind) {
    return external_dense_storage.size();
  }
  if (kind == kCudaProviderPlanResourceKind) {
    return cuda_provider_plans.size();
  }
  if (kind == kVulkanGraphicsPipelineResourceKind) {
    return vulkan_graphics_pipelines.size();
  }
  if (kind == kVulkanRaySceneResourceKind) {
    return vulkan_ray_scenes.size();
  }
  if (kind == kVulkanRayResourceKind) {
    return vulkan_ray_resources.size();
  }
  return 0;
}

Program::RuntimeCompletionResourceBatch::~RuntimeCompletionResourceBatch() {
  for (auto &item : cuda_provider_plans) {
    item.second.resource->on_submission_retired(item.second.retirement_token);
  }
  if (cuda_event_pool) {
    for (void *event : cuda_batch_events) {
      cuda_event_pool->release(event, /*reusable=*/true);
    }
  }
}

void Program::pin_runtime_cuda_batch_events(std::vector<void *> events) {
  if (events.empty()) {
    return;
  }
  std::lock_guard<std::mutex> lock(cuda_batch_event_mutex_);
  cuda_batch_event_retirements_.insert(cuda_batch_event_retirements_.end(),
                                       events.begin(), events.end());
}

std::shared_ptr<Program::RuntimeCompletionResourceBatch>
Program::detach_runtime_completion_resources() {
  bool has_resources = false;
  {
    std::lock_guard<std::mutex> lock(argpack_lifecycle_mutex_);
    has_resources = !argpack_inflight_leases_.empty();
  }
  if (!has_resources) {
    std::lock_guard<std::mutex> lock(ndarray_lifecycle_mutex_);
    has_resources = !ndarray_inflight_leases_.empty();
  }
  if (!has_resources) {
    std::lock_guard<std::mutex> lock(texture_lifecycle_mutex_);
    has_resources = !texture_inflight_leases_.empty();
  }
  if (!has_resources) {
    std::lock_guard<std::mutex> lock(external_dense_storage_lifecycle_mutex_);
    has_resources = !external_dense_storage_inflight_leases_.empty();
  }
  if (!has_resources) {
    std::lock_guard<std::mutex> lock(vulkan_graphics_pipeline_mutex_);
    has_resources = !vulkan_graphics_pipeline_retirements_.empty();
  }
  if (!has_resources) {
    has_resources = !cuda_provider_inflight_plans_.empty();
  }
  if (!has_resources) {
    std::lock_guard<std::mutex> lock(vulkan_ray_scene_mutex_);
    has_resources = !vulkan_ray_scene_retirements_.empty() ||
                    !vulkan_ray_resource_retirements_.empty();
  }
  if (!has_resources) {
    std::lock_guard<std::mutex> lock(cuda_batch_event_mutex_);
    has_resources = !cuda_batch_event_retirements_.empty();
  }
  if (!has_resources) {
    return nullptr;
  }

  // Allocate the control block before moving any lease. A metadata allocation
  // failure therefore leaves the legacy synchronize-owned maps intact.
  auto batch = std::make_shared<RuntimeCompletionResourceBatch>();
  {
    std::lock_guard<std::mutex> lock(argpack_lifecycle_mutex_);
    batch->argpacks.swap(argpack_inflight_leases_);
  }
  {
    std::lock_guard<std::mutex> lock(ndarray_lifecycle_mutex_);
    batch->ndarrays.swap(ndarray_inflight_leases_);
  }
  {
    std::lock_guard<std::mutex> lock(texture_lifecycle_mutex_);
    batch->textures.swap(texture_inflight_leases_);
  }
  {
    std::lock_guard<std::mutex> lock(external_dense_storage_lifecycle_mutex_);
    batch->external_dense_storage.swap(external_dense_storage_inflight_leases_);
  }
  batch->cuda_provider_plans.swap(cuda_provider_inflight_plans_);
  {
    std::lock_guard<std::mutex> lock(vulkan_graphics_pipeline_mutex_);
    batch->vulkan_graphics_pipelines.swap(
        vulkan_graphics_pipeline_retirements_);
  }
  {
    std::lock_guard<std::mutex> lock(vulkan_ray_scene_mutex_);
    batch->vulkan_ray_scenes.swap(vulkan_ray_scene_retirements_);
    batch->vulkan_ray_resources.swap(vulkan_ray_resource_retirements_);
  }
  {
    std::lock_guard<std::mutex> lock(cuda_batch_event_mutex_);
    batch->cuda_batch_events.swap(cuda_batch_event_retirements_);
  }
  if (!batch->cuda_batch_events.empty()) {
    batch->cuda_event_pool = runtime_completion_cuda_event_pool_;
  }
  TI_ASSERT(!batch->empty());
  return batch;
}

void Program::acquire_runtime_submission_reader() noexcept {
  for (;;) {
    const std::uint64_t previous =
        runtime_submission_gate_.fetch_add(1, std::memory_order_acquire);
    TI_ASSERT((previous & kRuntimeSubmissionReaderMask) !=
              kRuntimeSubmissionReaderMask);
    if ((previous & kRuntimeSubmissionWriterBit) == 0) {
      return;
    }
    runtime_submission_gate_.fetch_sub(1, std::memory_order_release);
    std::this_thread::yield();
  }
}

void Program::release_runtime_submission_reader() noexcept {
  const std::uint64_t previous =
      runtime_submission_gate_.fetch_sub(1, std::memory_order_release);
  TI_ASSERT((previous & kRuntimeSubmissionReaderMask) != 0);
}

void Program::acquire_runtime_submission_writer() noexcept {
  for (;;) {
    std::uint64_t observed =
        runtime_submission_gate_.load(std::memory_order_acquire);
    if ((observed & kRuntimeSubmissionWriterBit) != 0) {
      std::this_thread::yield();
      continue;
    }
    if (runtime_submission_gate_.compare_exchange_weak(
            observed, observed | kRuntimeSubmissionWriterBit,
            std::memory_order_acq_rel, std::memory_order_acquire)) {
      break;
    }
  }
  while ((runtime_submission_gate_.load(std::memory_order_acquire) &
          kRuntimeSubmissionReaderMask) != 0) {
    std::this_thread::yield();
  }
}

void Program::release_runtime_submission_writer() noexcept {
  const std::uint64_t observed =
      runtime_submission_gate_.load(std::memory_order_relaxed);
  TI_ASSERT(observed == kRuntimeSubmissionWriterBit);
  runtime_submission_gate_.store(0, std::memory_order_release);
}

void Program::track_runtime_completion(
    const RuntimeCompletion &completion) {
  TI_ASSERT(completion.valid() && completion.has_backend_work());
  std::lock_guard<std::mutex> lock(runtime_completion_mutex_);
  runtime_completions_.push_back(completion);
}

void Program::collect_ready_runtime_completions(std::size_t max_polls) {
  std::lock_guard<std::mutex> lock(runtime_completion_mutex_);
  const std::size_t poll_count =
      std::min(max_polls, runtime_completions_.size());
  for (std::size_t i = 0; i < poll_count; ++i) {
    RuntimeCompletion completion = runtime_completions_.front();
    // Query before mutating the registry. A backend exception therefore keeps
    // the completion tracked for reset/synchronize, and appending before
    // popping gives the same guarantee if deque growth reports OOM.
    if (completion.done() && !completion.has_backend_work()) {
      runtime_completions_.pop_front();
    } else {
      runtime_completions_.push_back(std::move(completion));
      runtime_completions_.pop_front();
    }
  }
}

void Program::complete_all_runtime_completions() noexcept {
  std::deque<RuntimeCompletion> completed;
  {
    std::lock_guard<std::mutex> lock(runtime_completion_mutex_);
    completed.swap(runtime_completions_);
  }
  for (const auto &completion : completed) {
    completion.mark_completed();
  }
}

void Program::fail_all_runtime_completions(
    const std::string &reason) noexcept {
  std::deque<RuntimeCompletion> failed;
  {
    std::lock_guard<std::mutex> lock(runtime_completion_mutex_);
    failed.swap(runtime_completions_);
  }
  for (const auto &completion : failed) {
    completion.invalidate_and_release(reason);
  }
}

void Program::attach_runtime_fault_reporter() {
  TI_ASSERT(program_impl_ != nullptr);
  Device *compute_device = program_impl_->get_compute_device();
  Device *graphics_device = program_impl_->get_graphics_device();
  if (compute_device != nullptr) {
    compute_device->set_backend_fault_reporter(runtime_fault_domain_);
  }
  if (graphics_device != nullptr && graphics_device != compute_device) {
    graphics_device->set_backend_fault_reporter(runtime_fault_domain_);
  }
#ifdef TI_WITH_CUDA
  if (compile_config().arch == Arch::cuda) {
    CUDADriver::get_instance_without_context().set_fault_reporter(
        runtime_fault_domain_);
  }
#endif
}

void Program::detach_runtime_fault_reporter() noexcept {
  // Device-local reporters retire with their backend. Only the shared CUDA
  // driver slot needs an explicit identity-checked detach after finalization.
#ifdef TI_WITH_CUDA
  if (compile_config().arch == Arch::cuda) {
    CUDADriver::get_instance_without_context().clear_fault_reporter(
        runtime_fault_domain_);
  }
#endif
}

void Program::debug_inject_runtime_fault(
    std::int64_t backend_code,
    const std::string &operation,
    const std::string &message) {
  const std::uint64_t sequence =
      runtime_fault_domain_->next_submission_sequence();
  runtime_fault_domain_->report_fatal(
      {compile_config().arch, backend_code, sequence, operation, message});
}

std::size_t Program::runtime_completion_resource_count(
    std::uint32_t kind) const noexcept {
  std::lock_guard<std::mutex> lock(runtime_completion_mutex_);
  std::size_t count = 0;
  for (const auto &completion : runtime_completions_) {
    count += completion.retained_resource_count(kind);
  }
  return count;
}

RuntimeCompletion Program::record_runtime_completion(
    StreamGpuTiming gpu_timing,
    std::vector<RuntimeGpuRegionTiming> gpu_region_timings) {
  return record_runtime_completion_with_wait_mode(
      false, std::move(gpu_timing), std::move(gpu_region_timings));
}

RuntimeCompletion Program::record_runtime_completion_with_wait_mode(
    bool blocking_sync,
    StreamGpuTiming gpu_timing,
    std::vector<RuntimeGpuRegionTiming> gpu_region_timings) {
  TI_ERROR_IF(blocking_sync && !arch_is_cpu(compile_config().arch) &&
                  compile_config().arch != Arch::cuda &&
                  compile_config().arch != Arch::vulkan,
              "Blocking completion wait requires CPU, CUDA or Vulkan");
  ensure_runtime_submission_allowed("runtime completion recording");
  // Bound host polling work, not the number of valid in-flight submissions.
  // Synchronize/reset/finalize fully drain the registry; until then the
  // backend and available device memory define the natural backlog limit.
  collect_ready_runtime_completions(kRuntimeCompletionPollBudget);

  RuntimeCompletion result;
  {
    // Lock order: resource submission -> completion submission. Kernel/Graph
    // paths acquire the corresponding shared scope only after their existing
    // SNode/resource guards, so completion recording cannot invert the order.
    std::lock_guard<std::recursive_mutex> resource_lock(
        runtime_resource_submission_mutex_);
    // New submissions acquire the reader gate from this point onward. A
    // submission that observed the old disabled state may still overlap this
    // writer; its successful dirty-bit publication linearizes it after this
    // completion, which is valid because the two host calls overlap.
    runtime_completion_tracking_enabled_.store(true,
                                               std::memory_order_release);
    RuntimeSubmissionWriteScope submission_scope(this);
    TI_ERROR_IF(finalized_,
                "Cannot record a completion after Program finalize");

    if (!runtime_submission_pending_.exchange(false,
                                              std::memory_order_acq_rel)) {
      if (last_default_runtime_completion_.valid())
        return last_default_runtime_completion_;
      return RuntimeCompletion::completed(compile_config().arch,
                                          runtime_completion_domain_, 0,
                                          runtime_fault_domain_);
    }

    const std::uint64_t previous_submission_epoch =
        runtime_submission_epoch_.fetch_add(1, std::memory_order_relaxed);
    TI_ASSERT(previous_submission_epoch !=
              (std::numeric_limits<std::uint64_t>::max)());
    const std::uint64_t submission_epoch = previous_submission_epoch + 1;

    const std::uint64_t sequence =
        runtime_fault_domain_->allocate_submission_sequence();
    std::optional<RuntimeTraceRecorder::Scope> trace;
    if (runtime_trace_.enabled())
      trace.emplace(&runtime_trace_, RuntimeTraceEventKind::kCompletionRecord,
                    sequence);

    try {
      if (arch_is_cpu(compile_config().arch)) {
        // CPU launches are synchronous. Preserve that contract and reuse the
        // completed singleton instead of pretending to run a background task.
        program_impl_->synchronize();
        result = RuntimeCompletion::completed(
            compile_config().arch, runtime_completion_domain_, sequence,
            runtime_fault_domain_);
      } else if (compile_config().arch == Arch::cuda) {
        // Existing Driver API symbols are loaded dynamically; no cudart or
        // Toolkit-versioned runtime dependency is introduced.
        result = RuntimeCompletion::from_cuda_stream_with_wait_mode(
            blocking_sync, runtime_completion_domain_, sequence, nullptr,
            runtime_fault_domain_, runtime_completion_cuda_event_pool_,
            std::move(gpu_timing),
            std::move(gpu_region_timings));
      } else if (compile_config().arch == Arch::vulkan) {
        // Resolve completion while holding the writer boundary: an earlier
        // transaction token may not cover resources submitted in the interim.
        // Gfx reuses only a current queue fence, otherwise recording a marker.
        result = RuntimeCompletion::from_stream_semaphore(
            Arch::vulkan, runtime_completion_domain_, sequence,
            program_impl_->record_completion_semaphore(), runtime_fault_domain_,
            std::move(gpu_timing), std::move(gpu_region_timings));
      } else {
        // F2's supported contract is CPU/CUDA/Vulkan. Other compiled backends
        // retain their legacy synchronous fallback without a fake token.
        program_impl_->synchronize();
        result = RuntimeCompletion::completed(
            compile_config().arch, runtime_completion_domain_, sequence,
            runtime_fault_domain_);
      }

      if (result.has_backend_work()) {
        result.attach_resources(detach_runtime_completion_resources());
        track_runtime_completion(result);
      } else {
        release_completed_argpack_leases();
        release_completed_ndarray_leases();
        release_completed_texture_leases();
        release_completed_external_dense_storage_leases();
        release_completed_vulkan_native_resources();
      }
      last_default_runtime_completion_ = result;
      last_runtime_completion_submission_epoch_.store(
          submission_epoch, std::memory_order_release);
    } catch (...) {
      const std::exception_ptr submission_error = std::current_exception();
      if (runtime_fault_domain_->has_fatal_fault()) {
        const auto fault = runtime_fault_domain_->snapshot();
        const std::string reason =
            fault.first_fault ? fault.first_fault->message
                              : "Runtime backend entered a fatal state";
        result.invalidate_and_release(reason);
        fail_all_runtime_completions(reason);
        release_completed_argpack_leases();
        release_completed_ndarray_leases();
        release_completed_texture_leases();
        release_completed_external_dense_storage_leases();
        release_completed_vulkan_native_resources();
        last_runtime_completion_submission_epoch_.store(
            submission_epoch, std::memory_order_release);
        std::rethrow_exception(submission_error);
      }
      // No completion can safely own a partially detached submission. Finish
      // the backend first, then restore the pre-F2 synchronize release rule.
      try {
        program_impl_->synchronize();
      } catch (const BackendRuntimeError &sync_error) {
        runtime_fault_domain_->report_backend_error(sync_error, sequence);
        if (runtime_fault_domain_->has_fatal_fault()) {
          const auto fault = runtime_fault_domain_->snapshot();
          const std::string reason =
              fault.first_fault ? fault.first_fault->message
                                : "Runtime backend entered a fatal state";
          result.invalidate_and_release(reason);
          fail_all_runtime_completions(reason);
          release_completed_argpack_leases();
          release_completed_ndarray_leases();
          release_completed_texture_leases();
          release_completed_external_dense_storage_leases();
          release_completed_vulkan_native_resources();
          last_runtime_completion_submission_epoch_.store(
              submission_epoch, std::memory_order_release);
        }
        throw;
      }
      result.mark_completed();
      complete_all_runtime_completions();
      release_completed_argpack_leases();
      release_completed_ndarray_leases();
      release_completed_texture_leases();
      release_completed_external_dense_storage_leases();
      release_completed_vulkan_native_resources();
      last_runtime_completion_submission_epoch_.store(
          submission_epoch, std::memory_order_release);
      throw;
    }
  }

  return result;
}

std::unique_ptr<Program::RuntimeSubmissionTransaction>
Program::begin_runtime_submission_transaction(bool gpu_timing,
                                               bool cuda_concurrent_batch) {
  ensure_runtime_submission_allowed("submission transaction");
  TI_ERROR_IF(finalized_,
              "Cannot begin a submission transaction after Program finalize");
  return std::unique_ptr<RuntimeSubmissionTransaction>(
      new RuntimeSubmissionTransaction(this, gpu_timing,
                                       cuda_concurrent_batch));
}

void *Program::register_runtime_cuda_concurrent_stream(void *stream) {
  RuntimeSubmissionTransaction *transaction =
      active_runtime_submission_telemetry_transaction();
  TI_ERROR_IF(transaction == nullptr || transaction->program_ != this,
              "Concurrent CUDA Graph replay requires an active batch transaction");
  return transaction->register_cuda_concurrent_stream(stream);
}

Program::RuntimeSubmissionTransaction *&
Program::active_runtime_submission_telemetry_transaction() noexcept {
  static thread_local RuntimeSubmissionTransaction *active_transaction =
      nullptr;
  return active_transaction;
}

std::unordered_map<std::string, std::uint64_t>
Program::debug_runtime_completion_stats() const {
  std::uint64_t active = 0;
  std::uint64_t pending = 0;
  std::uint64_t failed = 0;
  {
    std::lock_guard<std::mutex> lock(runtime_completion_mutex_);
    active = runtime_completions_.size();
    for (const auto &completion : runtime_completions_) {
      if (!completion.first_error_message().empty()) {
        ++failed;
      } else if (completion.has_backend_work()) {
        ++pending;
      }
    }
  }
  const auto cuda_events = runtime_completion_cuda_event_pool_
                               ? runtime_completion_cuda_event_pool_->snapshot()
                               : RuntimeCompletionCudaEventPoolSnapshot{};
  return {
      {"domain", runtime_completion_domain_},
      {"submission_epoch",
       runtime_submission_epoch_.load(std::memory_order_acquire)},
      {"completed_submission_epoch",
       last_runtime_completion_submission_epoch_.load(
           std::memory_order_acquire)},
      {"next_sequence", runtime_fault_domain_->next_submission_sequence()},
      {"active", active},
      {"pending", pending},
      {"failed", failed},
      {"retained_argpacks",
       runtime_completion_resource_count(kArgPackResourceKind)},
      {"retained_ndarrays",
       runtime_completion_resource_count(kNdarrayResourceKind)},
      {"retained_textures",
       runtime_completion_resource_count(kTextureResourceKind)},
      {"retained_vulkan_graphics_pipelines",
       runtime_completion_resource_count(
           kVulkanGraphicsPipelineResourceKind)},
      {"retained_vulkan_ray_scenes",
       runtime_completion_resource_count(kVulkanRaySceneResourceKind)},
      {"retained_vulkan_ray_resources",
       runtime_completion_resource_count(kVulkanRayResourceKind)},
      {"retained_cuda_provider_plans",
       runtime_completion_resource_count(kCudaProviderPlanResourceKind)},
      {"cuda_completion_events_created", cuda_events.created},
      {"cuda_completion_events_reused", cuda_events.reused},
      {"cuda_completion_events_returned", cuda_events.returned},
      {"cuda_completion_events_destroyed", cuda_events.destroyed},
      {"cuda_completion_events_abandoned", cuda_events.abandoned},
      {"cuda_completion_events_cached", cuda_events.cached},
  };
}

RuntimeStatisticsSnapshot Program::runtime_statistics_snapshot() {
  RuntimeStatisticsSnapshot snapshot =
      runtime_fault_domain_->statistics().snapshot();
  const auto argpacks = debug_argpack_resource_stats();
  const auto ndarrays = debug_ndarray_resource_stats();
  const auto textures = debug_texture_resource_stats();
  const auto staging = debug_dense_field_staging_stats();
  auto sum = [&](const char *key) {
    return argpacks.at(key) + ndarrays.at(key) + textures.at(key) +
           staging.at(key);
  };
  snapshot.memory.live_resources = sum("live");
  snapshot.memory.retiring_resources = sum("retiring");
  snapshot.memory.inflight_resources =
      argpacks.at("inflight") + ndarrays.at("inflight") +
      textures.at("inflight");
  const auto graphics = debug_vulkan_graphics_resource_stats();
  const auto ray = debug_vulkan_ray_resource_stats();
  snapshot.memory.live_resources += graphics.at("live") + ray.at("live");
  snapshot.memory.retiring_resources +=
      graphics.at("retiring") + ray.at("retiring");
  snapshot.memory.inflight_resources +=
      graphics.at("completion_retained") + ray.at("completion_retained");
  std::size_t pending_cuda_provider_plans = 0;
  {
    std::lock_guard<std::recursive_mutex> lock(
        runtime_resource_submission_mutex_);
    pending_cuda_provider_plans = cuda_provider_inflight_plans_.size();
  }
  snapshot.memory.inflight_resources +=
      runtime_completion_resource_count(kCudaProviderPlanResourceKind) +
      pending_cuda_provider_plans;

  const HostMemoryPoolStats host = get_host_memory_pool_stats();
  snapshot.memory.host_requested_live_bytes = {
      host.requested_live_bytes, true};
  snapshot.memory.host_raw_bytes = {host.reserved_bytes, true};
  snapshot.memory.host_capacity_bytes = {host.capacity_bytes, true};
  auto &host_allocator = snapshot.memory.host_allocator;
  host_allocator.requested_live_bytes = {
      host.requested_live_bytes, true};
  host_allocator.peak_requested_live_bytes = {
      host.peak_requested_live_bytes, true};
  host_allocator.reserved_bytes = {host.reserved_bytes, true};
  host_allocator.committed_bytes = {
      host.committed_bytes, host.committed_bytes_available};
  host_allocator.capacity_bytes = {host.capacity_bytes, true};
  host_allocator.used_bytes = {host.used_bytes, true};
  host_allocator.available_bytes = {host.available_bytes, true};
  host_allocator.alignment_waste_bytes = {
      host.alignment_waste_bytes, true};
  host_allocator.unreclaimed_released_bytes = {
      host.unreclaimed_released_bytes, true};
  host_allocator.wasted_bytes = {host.wasted_bytes, true};
  host_allocator.chunk_count = {host.unified_chunks, true};
  host_allocator.slab_chunk_count = {host.slab_chunks, true};
  host_allocator.large_chunk_count = {host.large_chunks, true};
  host_allocator.exclusive_chunk_count = {
      host.exclusive_chunks, true};
  host_allocator.peak_reserved_bytes = {
      host.peak_reserved_bytes, true};
  host_allocator.peak_used_bytes = {host.peak_used_bytes, true};
  host_allocator.peak_wasted_bytes = {
      host.peak_wasted_bytes, true};
  host_allocator.peak_chunk_count = {host.peak_chunks, true};

#ifdef TI_WITH_CUDA
  if (compile_config().arch == Arch::cuda) {
    const auto driver = CUDADriver::get_instance().get_telemetry_snapshot();
    const auto context =
        CUDAContext::get_instance().get_lock_telemetry_snapshot();
    const auto submission =
        CUDAContext::get_instance().get_submission_lock_telemetry_snapshot();
    const auto lock_samples = saturating_counter_add(
        driver.lock.sampled_acquisitions,
        saturating_counter_add(context.sampled_acquisitions,
                               submission.sampled_acquisitions));
    const auto lock_contentions = saturating_counter_add(
        driver.lock.contended_acquisitions,
        saturating_counter_add(context.contended_acquisitions,
                               submission.contended_acquisitions));
    const auto lock_wait_ns = saturating_counter_add(
        driver.lock.sampled_wait_ns,
        saturating_counter_add(context.sampled_wait_ns,
                               submission.sampled_wait_ns));
    snapshot.synchronization.backend_waits = {
        saturating_counter_delta(
            driver.wait.waits,
            runtime_backend_telemetry_baseline_.backend_waits),
        true};
    snapshot.synchronization.backend_wait_ns = {
        saturating_counter_delta(
            driver.wait.wait_ns,
            runtime_backend_telemetry_baseline_.backend_wait_ns),
        true};
    snapshot.synchronization.backend_lock_samples = {
        saturating_counter_delta(
            lock_samples,
            runtime_backend_telemetry_baseline_.backend_lock_samples),
        true};
    snapshot.synchronization.backend_lock_contentions = {
        saturating_counter_delta(
            lock_contentions,
            runtime_backend_telemetry_baseline_.backend_lock_contentions),
        true};
    snapshot.synchronization.backend_lock_sampled_wait_ns = {
        saturating_counter_delta(
            lock_wait_ns,
            runtime_backend_telemetry_baseline_
                .backend_lock_sampled_wait_ns),
        true};
  }
#endif

#ifdef TI_WITH_VULKAN
  if (compile_config().arch == Arch::vulkan) {
    auto *device = dynamic_cast<vulkan::VulkanDevice *>(
        program_impl_->get_compute_device());
    if (device != nullptr) {
      const auto telemetry = device->runtime_telemetry_snapshot();
      snapshot.synchronization.backend_waits = {
          telemetry.wait.waits, true};
      snapshot.synchronization.backend_wait_ns = {
          telemetry.wait.wait_ns, true};
      snapshot.synchronization.backend_lock_samples = {
          telemetry.queue_lock.sampled_acquisitions, true};
      snapshot.synchronization.backend_lock_contentions = {
          telemetry.queue_lock.contended_acquisitions, true};
      snapshot.synchronization.backend_lock_sampled_wait_ns = {
          telemetry.queue_lock.sampled_wait_ns, true};
    }
  }
#endif

#ifdef TI_WITH_LLVM
  if (arch_uses_llvm(compile_config().arch)) {
    const DeviceMemoryPoolStats device =
        DeviceMemoryPool::get_instance(compile_config().arch == Arch::amdgpu
                                          ? Arch::amdgpu
                                          : Arch::cuda)
            .get_stats();
    const std::uint64_t device_live =
        device.bytes_allocated_total >= device.bytes_released_total
            ? device.bytes_allocated_total - device.bytes_released_total
            : 0;
    snapshot.memory.device_requested_live_bytes = {device_live, true};
    snapshot.memory.device_raw_bytes = {device.raw_bytes, true};
    snapshot.memory.device_cached_bytes = {device.cached_bytes, true};
  }
#endif
  return snapshot;
}

void Program::initialize_runtime_backend_telemetry_baseline() {
#ifdef TI_WITH_CUDA
  if (compile_config().arch != Arch::cuda) {
    return;
  }
  const auto driver = CUDADriver::get_instance().get_telemetry_snapshot();
  const auto context =
      CUDAContext::get_instance().get_lock_telemetry_snapshot();
  const auto submission =
      CUDAContext::get_instance().get_submission_lock_telemetry_snapshot();
  runtime_backend_telemetry_baseline_.backend_waits = driver.wait.waits;
  runtime_backend_telemetry_baseline_.backend_wait_ns = driver.wait.wait_ns;
  runtime_backend_telemetry_baseline_.backend_lock_samples =
      saturating_counter_add(
          driver.lock.sampled_acquisitions,
          saturating_counter_add(context.sampled_acquisitions,
                                 submission.sampled_acquisitions));
  runtime_backend_telemetry_baseline_.backend_lock_contentions =
      saturating_counter_add(
          driver.lock.contended_acquisitions,
          saturating_counter_add(context.contended_acquisitions,
                                 submission.contended_acquisitions));
  runtime_backend_telemetry_baseline_.backend_lock_sampled_wait_ns =
      saturating_counter_add(
          driver.lock.sampled_wait_ns,
          saturating_counter_add(context.sampled_wait_ns,
                                 submission.sampled_wait_ns));
#endif
}

}  // namespace taichi::lang
