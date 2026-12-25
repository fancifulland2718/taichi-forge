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
class RuntimeProgramSyncStatisticsScope {
 public:
  explicit RuntimeProgramSyncStatisticsScope(Program *program)
      : statistics_(program->runtime_statistics()),
        trace_(&program->runtime_trace(),
               RuntimeTraceEventKind::kProgramSynchronize),
        started_(std::chrono::steady_clock::now()),
        uncaught_exceptions_(std::uncaught_exceptions()) {
  }

  ~RuntimeProgramSyncStatisticsScope() {
    if (std::uncaught_exceptions() != uncaught_exceptions_) {
      trace_.mark_failed();
    }
    const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - started_);
    statistics_.record_program_sync(
        static_cast<std::uint64_t>(elapsed.count()));
  }

 private:
  RuntimeStatistics &statistics_;
  RuntimeTraceRecorder::Scope trace_;
  std::chrono::steady_clock::time_point started_;
  int uncaught_exceptions_;
};
}  // namespace

Program *&runtime_completion_detail::active_runtime_submission_program()
    noexcept {
  static thread_local Program *active_program = nullptr;
  return active_program;
}

Program::RuntimeResourceGraphScope::RuntimeResourceGraphScope(Program *program)
    : program_(program),
      previous_program_(active_runtime_resource_graph_program),
      lock_(program->runtime_resource_submission_mutex_, std::defer_lock),
      previous_scope_(active_runtime_resource_graph_scope) {
  program_->ensure_runtime_submission_allowed("Graph resource submission");
  lock_.lock();
  TI_ASSERT(previous_program_ == nullptr || previous_program_ == program_);
  active_runtime_resource_graph_program = program_;
  active_runtime_resource_graph_scope = this;
}

Program::RuntimeResourceGraphScope::RuntimeResourceGraphScope(
    RuntimeResourceGraphScope &&other) noexcept
    : program_(std::exchange(other.program_, nullptr)),
      previous_program_(std::exchange(other.previous_program_, nullptr)),
      lock_(std::move(other.lock_)),
      previous_scope_(std::exchange(other.previous_scope_, nullptr)),
      external_storage_leases_(std::move(other.external_storage_leases_)),
      external_access_epoch_(std::move(other.external_access_epoch_)) {
  if (active_runtime_resource_graph_scope == &other) {
    active_runtime_resource_graph_scope = this;
  }
}

Program::RuntimeResourceGraphScope::~RuntimeResourceGraphScope() {
  if (program_ == nullptr) {
    return;
  }
  try {
    finish_external_access_epoch();
  } catch (...) {
    TI_WARN("External Graph access epoch release failed during unwinding");
  }
  TI_ASSERT(active_runtime_resource_graph_program == program_);
  TI_ASSERT(active_runtime_resource_graph_scope == this);
  active_runtime_resource_graph_scope = previous_scope_;
  active_runtime_resource_graph_program = previous_program_;
}

void Program::RuntimeResourceGraphScope::finish_external_access_epoch() {
  if (external_access_epoch_) {
    external_access_epoch_->release();
    external_access_epoch_.reset();
  }
}

Program::RuntimeSubmissionWriteScope::RuntimeSubmissionWriteScope(
    Program *program)
    : program_(program) {
  program_->acquire_runtime_submission_writer();
}

Program::RuntimeSubmissionWriteScope::~RuntimeSubmissionWriteScope() {
  program_->release_runtime_submission_writer();
}

Program::RuntimeSubmissionTransaction::RuntimeSubmissionTransaction(
    Program *program,
    bool gpu_timing,
    bool cuda_concurrent_batch)
    : program_(program),
      gpu_timing_requested_(gpu_timing),
      cuda_concurrent_batch_(cuda_concurrent_batch) {
  TI_ASSERT(program_ != nullptr);
  tree_lifecycle_guard_.emplace(
      program_->acquire_snode_tree_lifecycle_read_guard());
  resource_submission_guard_ = std::unique_lock<std::recursive_mutex>(
      program_->runtime_resource_submission_mutex_);
  // The outer scope must observe tracking enabled so nested kernel/CGraph
  // launches reuse this reader instead of opening segment-local boundaries.
  program_->runtime_completion_tracking_enabled_.store(
      true, std::memory_order_release);
  submission_scope_.emplace(program_->acquire_runtime_submission_scope());
  program_->program_impl_->begin_runtime_submission_batch();
  submission_batch_open_ = true;
  try {
    if (gpu_timing) {
      if (program_->compile_config().arch == Arch::cuda) {
        gpu_timing_ = RuntimeCompletion::begin_cuda_gpu_timing(
            nullptr, program_->runtime_fault_domain_);
      } else {
        gpu_timing_ = program_->program_impl_->begin_runtime_gpu_timing();
      }
    }
    if (cuda_concurrent_batch_) {
#if defined(TI_WITH_CUDA)
      TI_ERROR_IF(program_->compile_config().arch != Arch::cuda,
                  "Concurrent Graph submission batches require CUDA");
      auto context_guard = CUDAContext::get_instance().get_guard();
      auto &driver = CUDADriver::get_instance();
      cuda_concurrent_fork_event_ =
          program_->runtime_completion_cuda_event_pool_->acquire();
      const auto error =
          driver.event_record.call(cuda_concurrent_fork_event_, nullptr);
      TI_ERROR_IF(error != CUDA_SUCCESS, "CUDA batch fork event record failed: {}",
                  driver.event_record.get_error_message(error));
#else
      TI_ERROR("Concurrent Graph submission batches require a CUDA build");
#endif
    }
    if (gpu_timing || cuda_concurrent_batch_) {
      previous_telemetry_transaction_ =
          Program::active_runtime_submission_telemetry_transaction();
      Program::active_runtime_submission_telemetry_transaction() = this;
    }
  } catch (...) {
#if defined(TI_WITH_CUDA)
    if (cuda_concurrent_fork_event_ != nullptr) {
      program_->runtime_completion_cuda_event_pool_->release(
          cuda_concurrent_fork_event_, /*reusable=*/false);
      cuda_concurrent_fork_event_ = nullptr;
    }
#endif
    try {
      program_->program_impl_->end_runtime_submission_batch();
    } catch (...) {
    }
    submission_batch_open_ = false;
    throw;
  }
}

Program::RuntimeSubmissionTransaction::~RuntimeSubmissionTransaction() {
  if (!finished_) {
    abort();
  }
}

void Program::RuntimeSubmissionTransaction::abort() noexcept {
  if (finished_) {
    return;
  }
  if ((gpu_timing_requested_ || cuda_concurrent_batch_) &&
      Program::active_runtime_submission_telemetry_transaction() == this) {
    Program::active_runtime_submission_telemetry_transaction() =
        previous_telemetry_transaction_;
  }
  if (program_ != nullptr && submission_batch_open_) {
    // Preserve already-recorded work on exception paths. A backend failure is
    // reported by the next explicit completion/synchronize boundary.
    try {
      join_cuda_concurrent_streams();
    } catch (...) {
    }
    try {
      program_->program_impl_->end_runtime_submission_batch();
    } catch (...) {
    }
    submission_batch_open_ = false;
  }
  // Exception paths may have submitted an earlier segment. Closing the reader
  // is sufficient: legacy synchronize/next completion retains responsibility
  // for any resources already pinned by that segment.
  submission_scope_.reset();
  gpu_region_timings_.clear();
  active_gpu_region_timings_.clear();
  gpu_timing_.reset();
  program_ = nullptr;
  finished_ = true;
  if (resource_submission_guard_.owns_lock()) {
    resource_submission_guard_.unlock();
  }
  tree_lifecycle_guard_.reset();
}

void *Program::RuntimeSubmissionTransaction::register_cuda_concurrent_stream(
    void *stream) {
  TI_ERROR_IF(finished_, "Runtime submission transaction already finished");
  TI_ERROR_IF(!cuda_concurrent_batch_,
              "Runtime submission transaction is not a concurrent CUDA batch");
  TI_ERROR_IF(stream == nullptr,
              "Concurrent CUDA Graph replay requires a non-default stream");
#if defined(TI_WITH_CUDA)
  if (std::find(cuda_concurrent_streams_.begin(),
                cuda_concurrent_streams_.end(), stream) !=
      cuda_concurrent_streams_.end()) {
    return stream;
  }
  auto context_guard = CUDAContext::get_instance().get_guard();
  auto &driver = CUDADriver::get_instance();
  const auto error = driver.stream_wait_event.call(
      stream, cuda_concurrent_fork_event_, 0);
  TI_ERROR_IF(error != CUDA_SUCCESS, "CUDA batch fork wait failed: {}",
              driver.stream_wait_event.get_error_message(error));
  cuda_concurrent_streams_.push_back(stream);
  return stream;
#else
  TI_ERROR("Concurrent Graph submission batches require a CUDA build");
#endif
}

void Program::RuntimeSubmissionTransaction::join_cuda_concurrent_streams() {
  if (!cuda_concurrent_batch_ || cuda_concurrent_fork_event_ == nullptr) {
    return;
  }
#if defined(TI_WITH_CUDA)
  auto context_guard = CUDAContext::get_instance().get_guard();
  auto &driver = CUDADriver::get_instance();
  std::uint32_t first_error = CUDA_SUCCESS;
  std::vector<void *> tail_events;
  tail_events.reserve(cuda_concurrent_streams_.size());
  try {
    for (void *stream : cuda_concurrent_streams_) {
      void *event =
          program_->runtime_completion_cuda_event_pool_->acquire();
      tail_events.push_back(event);
      auto error = driver.event_record.call(event, stream);
      if (error == CUDA_SUCCESS) {
        error = driver.stream_wait_event.call(nullptr, event, 0);
      }
      if (error != CUDA_SUCCESS && first_error == CUDA_SUCCESS) {
        first_error = error;
      }
    }
  } catch (...) {
    for (void *stream : cuda_concurrent_streams_) {
      driver.stream_synchronize.call(stream);
    }
    driver.stream_synchronize.call(nullptr);
    for (void *event : tail_events) {
      program_->runtime_completion_cuda_event_pool_->release(
          event, /*reusable=*/true);
    }
    if (cuda_concurrent_fork_event_ != nullptr) {
      program_->runtime_completion_cuda_event_pool_->release(
          cuda_concurrent_fork_event_, /*reusable=*/true);
      cuda_concurrent_fork_event_ = nullptr;
    }
    cuda_concurrent_streams_.clear();
    throw;
  }
  if (first_error != CUDA_SUCCESS) {
    // This is an exception-only recovery path. Preserve already-enqueued work
    // before releasing events; production batches use only event ordering.
    for (void *stream : cuda_concurrent_streams_) {
      driver.stream_synchronize.call(stream);
    }
    driver.stream_synchronize.call(nullptr);
    for (void *event : tail_events) {
      program_->runtime_completion_cuda_event_pool_->release(
          event, /*reusable=*/true);
    }
    if (cuda_concurrent_fork_event_ != nullptr) {
      program_->runtime_completion_cuda_event_pool_->release(
          cuda_concurrent_fork_event_, /*reusable=*/true);
      cuda_concurrent_fork_event_ = nullptr;
    }
  } else {
    tail_events.push_back(cuda_concurrent_fork_event_);
    cuda_concurrent_fork_event_ = nullptr;
    program_->pin_runtime_cuda_batch_events(std::move(tail_events));
  }
  cuda_concurrent_streams_.clear();
  TI_ERROR_IF(first_error != CUDA_SUCCESS, "CUDA batch join failed: {}",
              driver.stream_wait_event.get_error_message(first_error));
#endif
}

void Program::RuntimeSubmissionTransaction::mark_submission() noexcept {
  if (!finished_) {
    // Native calls now record their own operation count at the actual Program
    // method boundary. This transaction only publishes that the native
    // portion may have left backend work for the completion ticket.
    program_->mark_runtime_submission_pending();
  }
}

void Program::RuntimeSubmissionTransaction::begin_gpu_region_timing(
    const std::string &path_id) {
  TI_ERROR_IF(finished_, "Runtime submission transaction already finished");
  TI_ERROR_IF(!gpu_timing_requested_,
              "GPU region timing requires an instrumented transaction");
  TI_ERROR_IF(path_id.empty(), "GPU region timing path must not be empty");
  StreamGpuTiming timing;
  if (program_->compile_config().arch == Arch::cuda) {
    timing = RuntimeCompletion::begin_cuda_gpu_timing(
        nullptr, program_->runtime_fault_domain_);
  } else {
    timing = program_->program_impl_->begin_runtime_gpu_timing();
  }
  gpu_region_timings_.push_back({path_id, std::move(timing)});
  active_gpu_region_timings_.push_back(gpu_region_timings_.size() - 1);
}

void Program::RuntimeSubmissionTransaction::end_gpu_region_timing(
    const std::string &path_id) {
  TI_ERROR_IF(finished_, "Runtime submission transaction already finished");
  TI_ERROR_IF(active_gpu_region_timings_.empty(),
              "GPU region timing ended without a matching begin");
  const std::size_t index = active_gpu_region_timings_.back();
  auto &region = gpu_region_timings_[index];
  TI_ERROR_IF(region.path_id != path_id,
              "GPU region timing must end in nested stack order");
  if (region.timing) {
    if (program_->compile_config().arch == Arch::cuda) {
      RuntimeCompletion::end_cuda_gpu_timing(
          region.timing, nullptr, program_->runtime_fault_domain_);
    } else {
      program_->program_impl_->end_runtime_gpu_timing(region.timing);
    }
  }
  active_gpu_region_timings_.pop_back();
}

void Program::RuntimeSubmissionTransaction::retain_recorded_gpu_timings(
    Program *owner,
    const std::vector<std::pair<std::string, StreamGpuTiming>> &timings) {
  TI_ERROR_IF(finished_ || !gpu_timing_requested_ || owner != program_,
              "Recorded GPU timing requires this runtime's active timed transaction");
  for (const auto &[path, timing] : timings) {
    gpu_region_timings_.push_back({path, timing});
  }
}

void Program::retain_recorded_gpu_timings(
    const std::vector<std::pair<std::string, StreamGpuTiming>> &timings) {
  auto *transaction = active_runtime_submission_telemetry_transaction();
  TI_ERROR_IF(!transaction, "Recorded GPU timing requires an active timed transaction");
  transaction->retain_recorded_gpu_timings(this, timings);
}

RuntimeCompletion Program::RuntimeSubmissionTransaction::finish() {
  return finish_with_wait_mode(false);
}

RuntimeCompletion Program::RuntimeSubmissionTransaction::finish_with_wait_mode(
    bool blocking_sync) {
  TI_ERROR_IF(finished_, "Runtime submission transaction already finished");
  TI_ERROR_IF(!active_gpu_region_timings_.empty(),
              "Runtime submission transaction has unfinished GPU region timing");
  join_cuda_concurrent_streams();
  if (gpu_timing_) {
    if (program_->compile_config().arch == Arch::cuda) {
      RuntimeCompletion::end_cuda_gpu_timing(
          gpu_timing_, nullptr, program_->runtime_fault_domain_);
    } else {
      program_->program_impl_->end_runtime_gpu_timing(gpu_timing_);
    }
  }
  if (submission_batch_open_) {
    submission_batch_open_ = false;
    program_->program_impl_->end_runtime_submission_batch();
  }
  // record_runtime_completion() takes the writer boundary. Never attempt it
  // while this transaction still owns the corresponding reader.
  submission_scope_.reset();
  finished_ = true;
  if ((gpu_timing_requested_ || cuda_concurrent_batch_) &&
      Program::active_runtime_submission_telemetry_transaction() == this) {
    Program::active_runtime_submission_telemetry_transaction() =
        previous_telemetry_transaction_;
  }
  Program *program = std::exchange(program_, nullptr);
  // Release on success or a completion-recording exception, before returning
  // to Python. Old tickets retain their own backend completion, not this gate.
  auto tree_guard = std::move(tree_lifecycle_guard_);
  auto resource_guard = std::move(resource_submission_guard_);
  return program->record_runtime_completion_with_wait_mode(
      blocking_sync, std::move(gpu_timing_), std::move(gpu_region_timings_));
}

bool Program::synchronize_execution_domains() {
#ifdef TI_WITH_CUDA
  if (compile_config().arch == Arch::cuda) {
    std::shared_ptr<cuda::ExecutionDomainRegistry> domains;
    {
      std::lock_guard<std::recursive_mutex> lock(
          runtime_resource_submission_mutex_);
      domains = cuda_execution_domains_;
    }
    if (domains) {
      domains->synchronize();
      return true;
    }
  }
#endif
#ifdef TI_WITH_VULKAN
  if (compile_config().arch == Arch::vulkan) {
    std::shared_ptr<vulkan::ExecutionDomainRegistry> domains;
    {
      std::lock_guard<std::recursive_mutex> lock(
          runtime_resource_submission_mutex_);
      domains = vulkan_execution_domains_;
    }
    if (domains) {
      domains->synchronize();
      return true;
    }
  }
#endif
  return false;
}

void Program::synchronize() {
  ensure_runtime_submission_allowed("Program synchronize");
  RuntimeProgramSyncStatisticsScope statistics_scope(this);
  synchronize_execution_domains();
  std::lock_guard<std::recursive_mutex> submission_lock(
      runtime_resource_submission_mutex_);
  const bool tracking_was_enabled =
      runtime_completion_tracking_enabled_.exchange(
          true, std::memory_order_acq_rel);
  {
    // Nested submission scopes share one reader. A synchronous host operation
    // inside a Graph must yield that reader before waiting for the writer.
    // Keep the outer SNode/resource guards and TLS scope; restore its reader
    // after the writer on success and on exceptions, before later segments run.
    struct ReaderPause {
      explicit ReaderPause(Program *owner)
          : program(runtime_completion_detail::active_runtime_submission_program() ==
                            owner
                        ? owner
                        : nullptr) {
        if (program)
          program->release_runtime_submission_reader();
      }
      ~ReaderPause() {
        if (program)
          program->acquire_runtime_submission_reader();
      }
      Program *program;
    } reader_pause(this);
    RuntimeSubmissionWriteScope completion_submission_scope(this);
    try {
      program_impl_->synchronize();
    } catch (const BackendRuntimeError &error) {
      runtime_fault_domain_->report_backend_error(
          error, runtime_fault_domain_->next_submission_sequence());
      if (runtime_fault_domain_->has_fatal_fault()) {
        runtime_submission_pending_.store(false, std::memory_order_release);
        const auto fault = runtime_fault_domain_->snapshot();
        const std::string reason =
            fault.first_fault ? fault.first_fault->message
                              : "Runtime backend entered a fatal state";
        fail_all_runtime_completions(reason);
        release_completed_argpack_leases();
        release_completed_ndarray_leases();
        release_completed_texture_leases();
        release_completed_external_dense_storage_leases();
        release_completed_vulkan_native_resources();
      }
      throw;
    }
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
  }
  if (!tracking_was_enabled) {
    runtime_completion_tracking_enabled_.store(false,
                                               std::memory_order_release);
  }
}

StreamSemaphore Program::flush() {
  ensure_runtime_submission_allowed("Program flush");
  return program_impl_->flush();
}

StreamSemaphore Program::flush_if_pending() {
  ensure_runtime_submission_allowed("Program flush");
#if defined(TI_WITH_METAL) || defined(TI_WITH_OPENGL) || defined(TI_WITH_DX11) || defined(TI_WITH_VULKAN)
  if (auto *gfx_program = dynamic_cast<GfxProgramImpl *>(program_impl_.get())) {
    return gfx_program->flush_if_pending();
  }
#endif
  return program_impl_->flush();
}

bool Program::try_submit_pending() {
  ensure_runtime_submission_allowed("early queue submission");
#ifdef TI_WITH_VULKAN
  if (compile_config().arch != Arch::vulkan ||
      runtime_completion_detail::active_runtime_submission_program() == this ||
      active_runtime_resource_graph_program == this) {
    return false;
  }
  // Leave resource retirement and other submitters' batches in their hands.
  // Fixed Vulkan graphs also own the Gfx host boundary directly.
  RuntimeResourceSubmissionGuard guard(runtime_resource_submission_mutex_,
                                      std::try_to_lock);
  if (!guard.owns_lock()) {
    return false;
  }
  auto *runtime = get_gfx_runtime_for_borrowing();
  return runtime && runtime->try_submit_pending();
#else
  return false;
#endif
}

bool Program::has_pending_gfx_command_list() const {
#if defined(TI_WITH_METAL) || defined(TI_WITH_OPENGL) || defined(TI_WITH_DX11) || defined(TI_WITH_VULKAN)
  if (auto *gfx_program = dynamic_cast<GfxProgramImpl *>(program_impl_.get())) {
    return gfx_program->has_pending_command_list();
  }
#endif
  return false;
}

std::shared_ptr<cuda::ExecutionDomainRegistry>
Program::cuda_execution_domains() {
#ifdef TI_WITH_CUDA
  std::lock_guard<std::recursive_mutex> guard(
      runtime_resource_submission_mutex_);
  runtime_fault_domain_->throw_if_new_submission_disallowed(
      "access CUDA execution domains");
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "Execution domains require a CUDA runtime");
  if (!cuda_execution_domains_) {
    auto domains =
        std::make_shared<cuda::ExecutionDomainRegistry>(runtime_fault_domain_);
    retain_runtime_client(domains);
    cuda_execution_domains_ = std::move(domains);
  }
  return cuda_execution_domains_;
#else
  throw std::runtime_error("CUDA support is not compiled in");
#endif
}

std::shared_ptr<vulkan::ExecutionDomainRegistry>
Program::vulkan_execution_domains() {
#ifdef TI_WITH_VULKAN
  std::lock_guard<std::recursive_mutex> guard(
      runtime_resource_submission_mutex_);
  runtime_fault_domain_->throw_if_new_submission_disallowed(
      "access Vulkan execution domains");
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Execution domains require a Vulkan runtime");
  if (!vulkan_execution_domains_) {
    auto *device = dynamic_cast<vulkan::VulkanDevice *>(get_compute_device());
    if (!device)
      throw std::runtime_error("The Vulkan device is not materialized");
    auto domains = std::make_shared<vulkan::ExecutionDomainRegistry>(
        *device, runtime_fault_domain_);
    retain_runtime_client(domains);
    vulkan_execution_domains_ = std::move(domains);
  }
  return vulkan_execution_domains_;
#else
  throw std::runtime_error("Vulkan support is not compiled in");
#endif
}

struct Program::ExternalCudaSubmissionScope::CurrentContext {
#ifdef TI_WITH_CUDA
  CUDAContext::ContextGuard guard{&CUDAContext::get_instance()};
#endif
};

Program::ExternalCudaSubmissionScope::ExternalCudaSubmissionScope(
    Program *program)
    : program_(program),
      guard_(program->acquire_runtime_resource_submission_guard()) {
  TI_ERROR_IF(program_->compile_config().arch != Arch::cuda,
              "External CUDA provider submission requires the CUDA backend");
  TI_ERROR_IF(program_->finalized_,
              "Cannot register an external CUDA provider submission after "
              "Program finalize");
  current_context_ = std::make_unique<CurrentContext>();
}

Program::ExternalCudaSubmissionScope::~ExternalCudaSubmissionScope() = default;

void Program::ExternalCudaSubmissionScope::commit(
    const std::vector<const Ndarray *> &ndarrays,
    bool failed) {
  TI_ERROR_IF(committed_,
              "External CUDA provider submission was already committed");
  auto leases = program_->acquire_ndarray_leases(ndarrays);
  program_->pin_ndarray_launch_leases(leases);
  program_->mark_runtime_submission(RuntimeSubmissionKind::kNative);
  if (failed) {
    program_->record_runtime_submission_failure();
  }
  committed_ = true;
}

std::unique_ptr<Program::ExternalCudaSubmissionScope>
Program::begin_external_cuda_submission() {
  return std::unique_ptr<ExternalCudaSubmissionScope>(
      new ExternalCudaSubmissionScope(this));
}

PreparedExternalCudaStorage Program::prepare_external_cuda_storage(
    const std::vector<const storage::DenseStorageDescriptor *> &descriptors,
    const std::vector<bool> &writable,
    const std::vector<const Texture *> &textures) {
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "External CUDA storage requires the CUDA backend");
  // Hold both lifetime boundaries through pointer resolution. Preparing a
  // packet does not issue work or pin an in-flight allocation.
  std::optional<SNodeTreeLifecycleReadGuard> lifecycle_guard;
  if (active_snode_tree_lifecycle_program != this) {
    lifecycle_guard.emplace(acquire_snode_tree_lifecycle_read_guard());
  }
  auto submission_guard = acquire_runtime_resource_submission_guard();
  PreparedExternalCudaStorage packet;
  packet.storage = prepare_native_storage(descriptors, writable);
  for (std::size_t i = 0; i < descriptors.size(); ++i) {
    const auto &binding = packet.storage->binding(i);
    auto *base = program_impl_->get_device_alloc_info_ptr(
        DeviceAllocation{binding.pointer.device, binding.pointer.alloc_id});
    TI_ERROR_IF(!base, "External CUDA storage has no device pointer");
    packet.pointers.push_back(reinterpret_cast<std::uintptr_t>(base) +
                              binding.pointer.offset);
    for (std::size_t j = 0; j < i; ++j) {
      const auto &other = packet.storage->binding(j);
      const auto left = packet.pointers[j];
      const auto right = packet.pointers[i];
      TI_ERROR_IF((writable[i] || writable[j]) &&
                      left < right + binding.bytes &&
                      right < left + other.bytes,
                  "External CUDA writable storage ranges must not overlap");
    }
  }
  for (const auto *texture : textures) {
    const auto found = texture_views_.find(texture);
    TI_ERROR_IF(found == texture_views_.end() || !texture->is_cuda_texture(),
                "External CUDA texture belongs to another or retired runtime");
    packet.texture_objects.push_back(texture->get_cuda_texture_object());
    const auto handle = found->second.handle;
    if (std::find(packet.texture_handles.begin(), packet.texture_handles.end(),
                  handle) == packet.texture_handles.end()) {
      packet.texture_handles.push_back(handle);
    }
  }
  return packet;
}

void Program::invoke_external_cuda_prepared(
    const PreparedExternalCudaStorage &packet,
    const std::function<void()> &invoke) {
  with_prepared_native_storage(*packet.storage, [&] {
#ifdef TI_WITH_CUDA
    // The resource gate pins allocations, but it does not activate their
    // context. A foreign library may have changed the calling thread's context.
    auto context_guard = CUDAContext::get_instance().get_guard();
#endif
    if (!packet.texture_handles.empty()) {
      TextureLaunchLeases texture_leases;
      for (const auto handle : packet.texture_handles) {
        TI_ERROR_IF(handle.index >= texture_view_slots_.size(),
                    "Prepared external storage references a retired Texture");
        const auto &slot = texture_view_slots_[handle.index];
        TI_ERROR_IF(slot.handle != handle || !slot.view,
                    "Prepared external storage references a retired Texture");
        if (texture_inflight_leases_.find(texture_lease_key(handle)) ==
            texture_inflight_leases_.end()) {
          const auto found = texture_views_.find(slot.view);
          TI_ASSERT(found != texture_views_.end());
          auto lease = found->second.lease.clone();
          TI_ERROR_IF(!lease, "Cannot retain prepared external Texture");
          texture_leases.add(std::move(lease));
        }
      }
      if (!texture_leases.empty()) {
        pin_texture_launch_leases(texture_leases);
      }
    }
    // Resource generations are checked and pinned before the adapter can
    // enqueue work, including a partially successful call that then fails.
    // An arbitrary provider callback may itself stop tracing. Do not hold a
    // scope that stop() would have to drain on this same thread.
    mark_runtime_submission(RuntimeSubmissionKind::kNative);
    try {
      invoke();
    } catch (...) {
      record_runtime_submission_failure();
      throw;
    }
  });
}

}  // namespace taichi::lang
