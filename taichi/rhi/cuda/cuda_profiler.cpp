#include "taichi/rhi/cuda/cuda_profiler.h"
#include "taichi/rhi/cuda/cuda_types.h"

#include <unordered_set>
#include "taichi/rhi/cuda/cuda_driver.h"
#include "taichi/rhi/cuda/cuda_context.h"

namespace taichi::lang {

#if defined(TI_WITH_CUDA)

// The init logic here is temporarily set up for test CUPTI
// will not affect default toolkit (cuEvent)
KernelProfilerCUDA::KernelProfilerCUDA(bool enable) {
  metric_list_.clear();
  if (enable) {  // default profiling toolkit: event
    tool_ = ProfilingToolkit::event;
    event_toolkit_ = std::make_unique<EventToolkit>();
  }
}

ProfilingToolkit get_toolkit_enum(std::string toolkit_name) {
  if (toolkit_name.compare("default") == 0)
    return ProfilingToolkit::event;
  else if (toolkit_name.compare("cupti") == 0)
    return ProfilingToolkit::cupti;
  else
    return ProfilingToolkit::undef;
}

bool KernelProfilerCUDA::set_profiler_toolkit(std::string toolkit_name) {
  auto context_guard = CUDAContext::get_instance().get_guard();
  sync();
  ProfilingToolkit set_toolkit = get_toolkit_enum(toolkit_name);
  TI_TRACE("profiler toolkit enum = {} >>> {}", int(tool_), int(set_toolkit));
  if (set_toolkit == ProfilingToolkit::undef ||
      (set_toolkit == ProfilingToolkit::cupti && sample_every() != 1))
    return false;
  if (set_toolkit == tool_)
    return true;

  // current toolkit is CUPTI: disable
  if (tool_ == ProfilingToolkit::cupti) {
    cupti_toolkit_->end_profiling();
    cupti_toolkit_->deinit_cupti();
    cupti_toolkit_->set_status(false);
    tool_ = ProfilingToolkit::event;
    TI_TRACE("cupti >>> event ... DONE");
    return true;
  }
  // current toolkit is cuEvent: check CUPTI availability
  else if (tool_ == ProfilingToolkit::event) {
#if defined(TI_WITH_CUPTI)
    if (check_cupti_availability() && check_cupti_privileges()) {
      if (cupti_toolkit_ == nullptr)
        cupti_toolkit_ = std::make_unique<CuptiToolkit>();
      cupti_toolkit_->init_cupti();
      cupti_toolkit_->begin_profiling();
      tool_ = ProfilingToolkit::cupti;
      cupti_toolkit_->set_status(true);
      TI_TRACE("event >>> cupti ... DONE");
      return true;
    }
#endif
  }
  return false;
}

std::string KernelProfilerCUDA::get_device_name() {
  return CUDAContext::get_instance().get_device_name();
}

bool KernelProfilerCUDA::reinit_with_metrics(
    const std::vector<std::string> metrics) {
  // do not pass by reference
  TI_TRACE("KernelProfilerCUDA::reinit_with_metrics");

  if (tool_ == ProfilingToolkit::event) {
    return false;
  } else if (tool_ == ProfilingToolkit::cupti) {
    auto context_guard = CUDAContext::get_instance().get_guard();
    cupti_toolkit_->end_profiling();
    cupti_toolkit_->deinit_cupti();
    cupti_toolkit_->reset_metrics(metrics);
    cupti_toolkit_->init_cupti();
    cupti_toolkit_->begin_profiling();
    // user selected metrics
    metric_list_.clear();
    for (auto metric : metrics)
      metric_list_.push_back(metric);
    TI_TRACE("size of metric list : {} >>> {}", metrics.size(),
             metric_list_.size());
    return true;
  }

  TI_NOT_IMPLEMENTED;
}

// deprecated, move to trace()
KernelProfilerBase::TaskHandle KernelProfilerCUDA::start_with_handle(
    const std::string &kernel_name) {
  TI_NOT_IMPLEMENTED;
}

void KernelProfilerCUDA::trace(KernelProfilerBase::TaskHandle &task_handle,
                               const std::string &kernel_name,
                               void *kernel,
                               uint32_t grid_size,
                               uint32_t block_size,
                               uint32_t dynamic_smem_size,
                               void *stream) {
  ensure_record_capacity();
  int register_per_thread = 0;
  int static_shared_mem_per_block = 0;
  int max_active_blocks_per_multiprocessor = 0;
  CUDADriver::get_instance().kernel_get_attribute(
      &register_per_thread, CUfunction_attribute::CU_FUNC_ATTRIBUTE_NUM_REGS,
      kernel);
  CUDADriver::get_instance().kernel_get_attribute(
      &static_shared_mem_per_block,
      CUfunction_attribute::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, kernel);
  CUDADriver::get_instance().kernel_get_occupancy(
      &max_active_blocks_per_multiprocessor, kernel, block_size,
      dynamic_smem_size);

  KernelProfileTracedRecord record;
  record.name = kernel_name;
  record.register_per_thread = register_per_thread;
  record.shared_mem_per_block = static_shared_mem_per_block + dynamic_smem_size;
  record.grid_size = grid_size;
  record.block_size = block_size;
  record.active_blocks_per_multiprocessor =
      max_active_blocks_per_multiprocessor;

  traced_records_.push_back(std::move(record));
  if (tool_ == ProfilingToolkit::event) {
    try {
      task_handle = event_toolkit_->start_with_handle(stream);
    } catch (...) {
      traced_records_.pop_back();
      throw;
    }
  }
}

void KernelProfilerCUDA::discard_trace() noexcept {
  if (tool_ == ProfilingToolkit::event)
    event_toolkit_->discard_current();
  traced_records_.pop_back();
}

void KernelProfilerCUDA::stop(KernelProfilerBase::TaskHandle handle) {
  stop_on_stream(handle, nullptr);
}

void KernelProfilerCUDA::launch_graph(void *executable, void *stream) {
  auto submission = CUDAContext::get_instance().get_submission_lock_guard();
  auto &driver = CUDADriver::get_instance();
  if (tool_ != ProfilingToolkit::event || !sample()) {
    driver.graph_launch(executable, stream);
    return;
  }
  ensure_record_capacity();
  // Reserved aggregate name: never attribute a replay to one of its kernels,
  // and never add synthetic per-node records (conditional trips are dynamic).
  KernelProfileTracedRecord record;
  record.name = "__cuda_graph_replay__";
  traced_records_.push_back(std::move(record));
  TaskHandle handle = nullptr;
  try {
    handle = event_toolkit_->start_with_handle(stream);
    driver.graph_launch(executable, stream);
    stop_on_stream(handle, stream);
  } catch (...) {
    if (handle)
      event_toolkit_->discard_current();
    traced_records_.pop_back();
    throw;
  }
}

void KernelProfilerCUDA::stop_on_stream(KernelProfilerBase::TaskHandle handle,
                                       void *stream) {
  if (tool_ == ProfilingToolkit::event) {
    CUDADriver::get_instance().event_record(handle, stream);
  }
}

bool KernelProfilerCUDA::statistics_on_traced_records() {
  TI_ASSERT(records_size_after_statistics_ <= traced_records_.size());
  for (std::size_t record_index = records_size_after_statistics_;
       record_index < traced_records_.size(); ++record_index) {
    const auto &record = traced_records_[record_index];
    auto it =
        std::find_if(statistical_results_.begin(), statistical_results_.end(),
                     [&](KernelProfileStatisticalResult &result) {
                       return result.name == record.name;
                     });
    if (it == statistical_results_.end()) {
      statistical_results_.emplace_back(record.name);
      it = std::prev(statistical_results_.end());
    }
    it->insert_record(record.kernel_elapsed_time_in_ms);
    total_time_ms_ += record.kernel_elapsed_time_in_ms;
  }
  records_size_after_statistics_ = traced_records_.size();

  return true;
}

void KernelProfilerCUDA::sync() {
  if (tool_ == ProfilingToolkit::event) {
    update();
  } else {
    auto context_guard = CUDAContext::get_instance().get_guard();
    CUDADriver::get_instance().stream_synchronize(nullptr);
  }
}

void KernelProfilerCUDA::update() {
  if (tool_ == ProfilingToolkit::event) {
    auto &context = CUDAContext::get_instance();
    auto submission = context.get_submission_lock_guard();
    if (records_size_after_sync_ == traced_records_.size())
      return;
    auto guard = context.get_guard();
    event_toolkit_->update_record(records_size_after_sync_, traced_records_);
    records_size_after_sync_ = traced_records_.size();
    statistics_on_traced_records();
    return;
  } else if (tool_ == ProfilingToolkit::cupti) {
    auto context_guard = CUDAContext::get_instance().get_guard();
    TI_ERROR_IF(!cupti_toolkit_->update_record(records_size_after_sync_,
                                                traced_records_),
                "CUPTI failed to update kernel profiler records");
    statistics_on_traced_records();
    this->reinit_with_metrics(metric_list_);
  }

  records_size_after_sync_ = traced_records_.size();
}

void KernelProfilerCUDA::clear() {
  update();
  reset_sampling();
  total_time_ms_ = 0;
  records_size_after_sync_ = 0;
  records_size_after_statistics_ = 0;
  traced_records_.clear();
  statistical_results_.clear();
}

// must be called immediately after KernelProfilerCUDA::trace()
bool KernelProfilerCUDA::record_kernel_attributes(void *kernel,
                                                  uint32_t grid_size,
                                                  uint32_t block_size,
                                                  uint32_t dynamic_smem_size) {
  int register_per_thread = 0;
  int static_shared_mem_per_block = 0;
  int max_active_blocks_per_multiprocessor = 0;

  CUDADriver::get_instance().kernel_get_attribute(
      &register_per_thread, CUfunction_attribute::CU_FUNC_ATTRIBUTE_NUM_REGS,
      kernel);
  CUDADriver::get_instance().kernel_get_attribute(
      &static_shared_mem_per_block,
      CUfunction_attribute::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, kernel);
  CUDADriver::get_instance().kernel_get_occupancy(
      &max_active_blocks_per_multiprocessor, kernel, block_size,
      dynamic_smem_size);

  KernelProfileTracedRecord &traced_record = traced_records_.back();
  traced_record.register_per_thread = register_per_thread;
  traced_record.shared_mem_per_block =
      static_shared_mem_per_block + dynamic_smem_size;
  traced_record.grid_size = grid_size;
  traced_record.block_size = block_size;
  traced_record.active_blocks_per_multiprocessor =
      max_active_blocks_per_multiprocessor;

  return true;
}

#else

KernelProfilerCUDA::KernelProfilerCUDA(bool enable) {
  TI_NOT_IMPLEMENTED;
}
std::string KernelProfilerCUDA::get_device_name() {
  TI_NOT_IMPLEMENTED;
}
bool KernelProfilerCUDA::reinit_with_metrics(
    const std::vector<std::string> metrics) {
  return false;  // public API for all backend, do not use TI_NOT_IMPLEMENTED;
}
KernelProfilerBase::TaskHandle KernelProfilerCUDA::start_with_handle(
    const std::string &kernel_name) {
  TI_NOT_IMPLEMENTED;
}
void KernelProfilerCUDA::trace(KernelProfilerBase::TaskHandle &task_handle,
                               const std::string &kernel_name,
                               void *kernel,
                               uint32_t grid_size,
                               uint32_t block_size,
                               uint32_t dynamic_smem_size,
                               void *stream) {
  TI_NOT_IMPLEMENTED;
}
void KernelProfilerCUDA::discard_trace() noexcept {
}
void KernelProfilerCUDA::stop_on_stream(KernelProfilerBase::TaskHandle,
                                        void *) {
  TI_NOT_IMPLEMENTED;
}
void KernelProfilerCUDA::stop(KernelProfilerBase::TaskHandle handle) {
  TI_NOT_IMPLEMENTED;
}
void KernelProfilerCUDA::launch_graph(void *executable, void *stream) {
  TI_NOT_IMPLEMENTED;
}
void KernelProfilerCUDA::sync() {
  TI_NOT_IMPLEMENTED;
}
void KernelProfilerCUDA::update() {
  TI_NOT_IMPLEMENTED;
}
void KernelProfilerCUDA::clear() {
  TI_NOT_IMPLEMENTED;
}
bool KernelProfilerCUDA::record_kernel_attributes(void *kernel,
                                                  uint32_t grid_size,
                                                  uint32_t block_size,
                                                  uint32_t dynamic_smem_size) {
  TI_NOT_IMPLEMENTED;
}
#endif

#if defined(TI_WITH_CUDA)
EventToolkit::~EventToolkit() {
  if (events_.empty())
    return;
  try {
    CUDAContext::check_runtime_health();
    auto guard = CUDAContext::get_instance().get_guard();
    release_from(0);
  } catch (...) {
    // Context teardown owns any remaining handles after a fatal error.
  }
}

void EventToolkit::release_from(std::size_t first) noexcept {
  auto &driver = CUDADriver::get_instance();
  while (events_.size() > first) {
    auto &record = events_.back();
    if (record.start_event)
      driver.event_destroy.call(record.start_event);
    if (record.stop_event)
      driver.event_destroy.call(record.stop_event);
    events_.pop_back();
  }
}

KernelProfilerBase::TaskHandle EventToolkit::start_with_handle(void *stream) {
  auto &driver = CUDADriver::get_instance();
  if (pending_ == events_.size())
    events_.emplace_back();
  auto &record = events_[pending_++];
  try {
    if (!record.start_event) {
      driver.event_create(&record.start_event, CU_EVENT_DEFAULT);
      driver.event_create(&record.stop_event, CU_EVENT_DEFAULT);
    }
    record.stream = stream;
    driver.event_record(record.start_event, stream);
  } catch (...) {
    discard_current();
    throw;
  }
  return record.stop_event;
}

void EventToolkit::discard_current() noexcept {
  // Never recycle an incomplete pair. CUDA allows asynchronous destruction.
  release_from(--pending_);
}

void EventToolkit::update_record(
    uint32_t first, std::vector<KernelProfileTracedRecord> &records) {
  TI_ASSERT(first + pending_ == records.size());
  auto &driver = CUDADriver::get_instance();
  // A tail event covers earlier events only on its own stream. Keep all
  // pairs live until every read succeeds so an interrupted query is retryable.
  std::unordered_set<void *> waited;
  for (auto i = pending_; i > 0; --i) {
    const auto &event = events_[i - 1];
    if (waited.insert(event.stream).second)
      driver.event_synchronize(event.stop_event);
  }
  for (std::size_t i = 0; i < pending_; ++i) {
    const auto &event = events_[i];
    driver.event_elapsed_time(&records[first + i].kernel_elapsed_time_in_ms,
                              event.start_event, event.stop_event);
  }
  pending_ = 0;
  release_from(kMaxIdlePairs);
}
#else
EventToolkit::~EventToolkit() = default;
#endif

}  // namespace taichi::lang
