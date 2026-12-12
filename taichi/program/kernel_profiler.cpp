#include "kernel_profiler.h"

#include "taichi/util/environ_config.h"
#include "taichi/system/timer.h"
#include "taichi/rhi/cuda/cuda_driver.h"
#include "taichi/rhi/cuda/cuda_profiler.h"
#include "taichi/system/timeline.h"
#include "taichi/system/profiler_annotation.h"

#include "taichi/rhi/amdgpu/amdgpu_profiler.h"

namespace taichi::lang {

KernelProfilerBase::KernelProfilerBase() {
  sample_every_ = std::max(
      1, get_environ_config("TI_KERNEL_PROFILER_SAMPLE_EVERY", 1));
  const int configured = get_environ_config(
      "TI_KERNEL_PROFILER_MAX_RECORDS",
      static_cast<int>(kDefaultRecordCapacity));
  record_capacity_ = std::clamp<std::size_t>(
      static_cast<std::size_t>(std::max(1, configured)), 1,
      kMaximumRecordCapacity);
}

void KernelProfilerBase::ensure_record_capacity() const {
  TI_ERROR_IF(
      traced_records_.size() >= record_capacity_,
      "Kernel profiler reached its {}-record memory budget. Call "
      "ti.profiler.clear_kernel_profiler_info() periodically or raise "
      "TI_KERNEL_PROFILER_MAX_RECORDS (maximum {}).",
      record_capacity_, kMaximumRecordCapacity);
}

std::size_t KernelProfilerBase::record_capacity() const {
  return record_capacity_;
}

std::size_t KernelProfilerBase::record_count() const {
  return traced_records_.size();
}

void KernelProfilerBase::set_record_capacity_for_testing(
    std::size_t capacity) {
  TI_ASSERT(capacity >= 1 && capacity <= kMaximumRecordCapacity);
  TI_ASSERT(traced_records_.empty());
  record_capacity_ = capacity;
}

void KernelProfileStatisticalResult::insert_record(double t) {
  if (counter == 0) {
    min = t;
    max = t;
  }
  counter++;
  min = std::min(min, t);
  max = std::max(max, t);
  total += t;
}

bool KernelProfileStatisticalResult::operator<(
    const KernelProfileStatisticalResult &o) const {
  return total > o.total;
}

void KernelProfilerBase::profiler_start(KernelProfilerBase *profiler,
                                        const char *kernel_name) {
  TI_ASSERT(profiler);
  const auto *override_name = ScopedKernelProfilerName::current();
  profiler->start(override_name != nullptr ? *override_name
                                           : std::string(kernel_name));
}

void KernelProfilerBase::profiler_stop(KernelProfilerBase *profiler) {
  TI_ASSERT(profiler);
  profiler->stop();
}

// TODO : deprecated
void KernelProfilerBase::query(const std::string &kernel_name,
                               int &counter,
                               double &min,
                               double &max,
                               double &avg) {
  sync();
  std::regex name_regex(kernel_name + "(.*)");
  for (auto &rec : statistical_results_) {
    if (std::regex_match(rec.name, name_regex)) {
      if (counter == 0) {
        counter = rec.counter;
        min = rec.min;
        max = rec.max;
        avg = rec.total / rec.counter;
      } else if (counter == rec.counter) {
        min += rec.min;
        max += rec.max;
        avg += rec.total / rec.counter;
      } else {
        TI_WARN("{}.counter({}) != {}.counter({}).", kernel_name, counter,
                rec.name, rec.counter);
      }
    }
  }
}

double KernelProfilerBase::get_total_time() const {
  return total_time_ms_ / 1000.0;
}

void KernelProfilerBase::insert_record(const std::string &kernel_name,
                                       double duration_ms) {
  ensure_record_capacity();
  // Trace record
  KernelProfileTracedRecord record;
  record.name = kernel_name;
  record.kernel_elapsed_time_in_ms = duration_ms;
  traced_records_.push_back(record);
  // Count record
  auto it = std::find_if(
      statistical_results_.begin(), statistical_results_.end(),
      [&](KernelProfileStatisticalResult &r) { return r.name == record.name; });
  if (it == statistical_results_.end()) {
    statistical_results_.emplace_back(record.name);
    it = std::prev(statistical_results_.end());
  }
  it->insert_record(duration_ms);
  total_time_ms_ += duration_ms;
}

namespace {
// A simple profiler that uses Time::get_time()
class DefaultProfiler : public KernelProfilerBase {
 public:
  void sync() override {
  }

  void update() override {
  }

  void clear() override {
    reset_sampling();
    total_time_ms_ = 0;
    traced_records_.clear();
    statistical_results_.clear();
  }

  void start(const std::string &kernel_name) override {
    measuring_ = sample();
    if (!measuring_)
      return;
    start_t_ = Time::get_time();
    event_name_ = kernel_name;
  }

  void stop() override {
    if (!measuring_)
      return;
    auto t = Time::get_time() - start_t_;
    auto ms = t * 1000.0;
    insert_record(event_name_, ms);
  }

 private:
  bool measuring_{false};
  double start_t_;
  std::string event_name_;
};

}  // namespace

std::unique_ptr<KernelProfilerBase> make_profiler(Arch arch, bool enable) {
  if (!enable)
    return nullptr;
  if (arch == Arch::cuda) {
#if defined(TI_WITH_CUDA)
    return std::make_unique<KernelProfilerCUDA>(enable);
#else
    TI_NOT_IMPLEMENTED;
#endif
  } else if (arch == Arch::amdgpu) {
#if defined(TI_WITH_AMDGPU)
    return std::make_unique<KernelProfilerAMDGPU>();
#else
    TI_NOT_IMPLEMENTED
#endif
  } else {
    return std::make_unique<DefaultProfiler>();
  }
}

}  // namespace taichi::lang
