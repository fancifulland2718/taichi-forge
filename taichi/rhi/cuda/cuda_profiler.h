#pragma once

#include "taichi/system/timeline.h"
#include "taichi/program/kernel_profiler.h"
#include "taichi/rhi/cuda/cuda_driver.h"
#include "taichi/rhi/cuda/cuda_context.h"
#include "taichi/rhi/cuda/cupti_toolkit.h"

#include <string>
#include <stdint.h>

namespace taichi::lang {

enum class ProfilingToolkit : int {
  undef,
  event,
  cupti,
};

class EventToolkit;

// A CUDA kernel profiler
class KernelProfilerCUDA : public KernelProfilerBase {
 public:
  explicit KernelProfilerCUDA(bool enable);

  std::string get_device_name() override;

  bool reinit_with_metrics(const std::vector<std::string> metrics) override;
  void trace(KernelProfilerBase::TaskHandle &task_handle,
             const std::string &kernel_name,
             void *kernel,
             uint32_t grid_size,
             uint32_t block_size,
             uint32_t dynamic_smem_size,
             void *stream);
  void discard_trace() noexcept;
  void stop_on_stream(KernelProfilerBase::TaskHandle handle, void *stream);
  void sync() override;
  void update() override;
  void clear() override;
  void stop(KernelProfilerBase::TaskHandle handle) override;
  void launch_graph(void *executable, void *stream);

  bool set_profiler_toolkit(std::string toolkit_name) override;

  bool statistics_on_traced_records();

  KernelProfilerBase::TaskHandle start_with_handle(
      const std::string &kernel_name) override;

  bool record_kernel_attributes(void *kernel,
                                uint32_t grid_size,
                                uint32_t block_size,
                                uint32_t dynamic_smem_size);

 private:
  ProfilingToolkit tool_ = ProfilingToolkit::undef;

  // Instances of these toolkits may exist at the same time,
  // but only one will be enabled.
  std::unique_ptr<EventToolkit> event_toolkit_{nullptr};
  std::unique_ptr<CuptiToolkit> cupti_toolkit_{nullptr};
  std::vector<std::string> metric_list_;
  uint32_t records_size_after_sync_{0};
  std::size_t records_size_after_statistics_{0};
};

// default profiling toolkit
class EventToolkit {
 public:
  ~EventToolkit();
  void update_record(uint32_t first,
                     std::vector<KernelProfileTracedRecord> &records);
  KernelProfilerBase::TaskHandle start_with_handle(void *stream);
  void discard_current() noexcept;

 private:
  struct EventRecord {
    void *start_event{nullptr};
    void *stop_event{nullptr};
    void *stream{nullptr};
  };
  // Active prefix owns outstanding pairs. Retain only a bounded idle set.
  static constexpr std::size_t kMaxIdlePairs = 4096;
  std::vector<EventRecord> events_;
  std::size_t pending_{0};
  void release_from(std::size_t first) noexcept;
};

}  // namespace taichi::lang
