#pragma once

#include "taichi/rhi/arch.h"
#include "taichi/util/lang_util.h"

#include <algorithm>
#include <map>
#include <string>
#include <vector>
#include <memory>
#include <regex>

namespace taichi::lang {

struct KernelProfileTracedRecord {
  // kernel attributes
  int register_per_thread{0};
  int shared_mem_per_block{0};
  int grid_size{0};
  int block_size{0};
  int active_blocks_per_multiprocessor{0};
  // kernel time
  float kernel_elapsed_time_in_ms{0.0};
  float time_since_base{0.0};        // for Timeline
  std::string name;                  // kernel name
  std::vector<float> metric_values;  // user selected metrics
};

struct KernelProfileStatisticalResult {
  std::string name;
  int counter;
  double min;
  double max;
  double total;

  explicit KernelProfileStatisticalResult(const std::string &name)
      : name(name), counter(0), min(0), max(0), total(0) {
  }

  void insert_record(double t);  // TODO replace `double time` with
                                 // `KernelProfileTracedRecord record`

  bool operator<(const KernelProfileStatisticalResult &o) const;
};

class KernelProfilerBase {
 protected:
  void ensure_record_capacity() const;

  std::vector<KernelProfileTracedRecord> traced_records_;
  std::vector<KernelProfileStatisticalResult> statistical_results_;
  double total_time_ms_{0};
  std::size_t record_capacity_{131072};

 public:
  static constexpr std::size_t kDefaultRecordCapacity = 131072;
  static constexpr std::size_t kMaximumRecordCapacity = 1048576;

  KernelProfilerBase();

  // Advance once per eligible task or native CUDA replay, before acquiring
  // timing resources. The disabled profiler has no instance.
  bool sample() noexcept {
    if (!timing_available_) {
      return false;
    }
    // Attempts include launches subsequently rejected by the driver.
    const auto index = sample_index_++;
    if (sample_every_ == 1)
      return true;
    // Fixed stride can permanently miss e.g. every range_for following a
    // serial task. Rotate the selected slot with a Weyl sequence. The first
    // interval is always selected and each full block contributes one.
    const auto phase =
        static_cast<std::uint32_t>(index / sample_every_) * 2654435769u;
    const auto slot = (std::uint64_t{phase} * sample_every_) >> 32;
    return index % sample_every_ == slot;
  }
  std::uint64_t sampling_opportunities() const noexcept { return sample_index_; }
  void reset_sampling() noexcept { sample_index_ = 0; }
  std::uint32_t sample_every() const noexcept { return sample_every_; }
  void set_timestamp_capability(std::uint32_t bits, double period_ns) {
    timestamp_bits_ = bits;
    timestamp_period_ns_ = period_ns;
    timing_available_ = bits > 0 && bits <= 64 && period_ns > 0;
  }
  bool timing_available() const noexcept { return timing_available_; }
  std::uint32_t timestamp_bits() const noexcept { return timestamp_bits_; }
  double timestamp_period_ns() const noexcept { return timestamp_period_ns_; }

 private:
  std::uint32_t sample_every_{1};
  std::uint64_t sample_index_{0};
  std::uint32_t timestamp_bits_{0};
  double timestamp_period_ns_{0};
  bool timing_available_{true};

 public:
  // Needed for the CUDA backend since we need to know which task to "stop"
  using TaskHandle = void *;

  virtual bool reinit_with_metrics(const std::vector<std::string> metrics) {
    return false;
  };  // public API for all backend, do not use TI_NOT_IMPLEMENTED;

  virtual void clear() = 0;

  virtual void sync() = 0;

  virtual void update() = 0;

  virtual bool set_profiler_toolkit(std::string toolkit_name) {
    return false;
  }

  // TODO: remove start and always use start_with_handle
  virtual void start(const std::string &kernel_name) { TI_NOT_IMPLEMENTED };

  virtual TaskHandle start_with_handle(const std::string &kernel_name) {
    TI_NOT_IMPLEMENTED
  };

  static void profiler_start(KernelProfilerBase *profiler,
                             const char *kernel_name);

  virtual void stop() { TI_NOT_IMPLEMENTED };

  virtual void stop(TaskHandle){TI_NOT_IMPLEMENTED};

  static void profiler_stop(KernelProfilerBase *profiler);

  void query(const std::string &kernel_name,
             int &counter,
             double &min,
             double &max,
             double &avg);

  std::vector<KernelProfileTracedRecord> get_traced_records() {
    return traced_records_;
  }

  std::size_t record_capacity() const;
  std::size_t record_count() const;
  void set_record_capacity_for_testing(std::size_t capacity);

  double get_total_time() const;

  void insert_record(const std::string &kernel_name, double duration_ms);

  virtual std::string get_device_name() {
    std::string str(" ");
    return str;
  }

  virtual ~KernelProfilerBase() {
  }
};

std::unique_ptr<KernelProfilerBase> make_profiler(Arch arch, bool enable);

}  // namespace taichi::lang
