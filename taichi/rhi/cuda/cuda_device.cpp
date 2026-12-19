#include "taichi/rhi/cuda/cuda_device.h"
#include "taichi/rhi/llvm/device_memory_pool.h"
#include "taichi/rhi/cuda/cuda_retained_memory.h"

#include <algorithm>
#include <memory>
#include <utility>

#include "taichi/jit/jit_module.h"

namespace taichi::lang {
namespace cuda {
CudaDevice::AllocationRecord::~AllocationRecord() {
  release();
}

CudaDevice::AllocationRecord::AllocationRecord(
    AllocationRecord &&other) noexcept
    : owner(other.owner),
      ptr(other.ptr),
      size(other.size),
      is_imported(other.is_imported),
      use_preallocated(other.use_preallocated),
      use_cached(other.use_cached),
      use_memory_pool(other.use_memory_pool),
      stream(other.stream),
      initialization_done(std::exchange(other.initialization_done, nullptr)),
      mapping(std::move(other.mapping)),
      pool_owner(std::move(other.pool_owner)),
      retained_pool(std::move(other.retained_pool)) {
  other.owner = nullptr;
  other.ptr = nullptr;
}

CudaDevice::AllocationRecord &CudaDevice::AllocationRecord::operator=(
    AllocationRecord &&other) noexcept {
  if (this != &other) {
    release();
    owner = other.owner;
    ptr = other.ptr;
    size = other.size;
    is_imported = other.is_imported;
    use_preallocated = other.use_preallocated;
    use_cached = other.use_cached;
    use_memory_pool = other.use_memory_pool;
    stream = other.stream;
    initialization_done = std::exchange(other.initialization_done, nullptr);
    mapping = std::move(other.mapping);
    pool_owner = std::move(other.pool_owner);
    retained_pool = std::move(other.retained_pool);
    other.owner = nullptr;
    other.ptr = nullptr;
  }
  return *this;
}

void CudaDevice::AllocationRecord::release() {
  mapping.reset();
  if (auto event = std::exchange(initialization_done, nullptr)) {
    try {
      if (owner == nullptr || owner->backend_calls_safe()) {
        auto context = CUDAContext::get_instance().get_guard();
        CUDADriver::get_instance().event_destroy.call_with_warning(event);
      }
    } catch (...) {
      // Preserve the existing noexcept allocation retirement/fault contract.
    }
  }
  if (ptr == nullptr || is_imported) {
    return;
  }

  try {
    if (retained_pool) {
      if (owner == nullptr || owner->backend_calls_safe())
        retained_pool->release(ptr, stream);
    } else if (use_memory_pool) {
      // cuMemAllocAsync/cuMemFreeAsync require the same stream-ordered
      // lifetime contract. Cross-stream access must have an explicit CUDA
      // dependency before the allocation is retired.
      if (owner == nullptr || owner->backend_calls_safe()) {
        auto context_guard = CUDAContext::get_instance().get_guard();
        CUDADriver::get_instance().mem_free_async(ptr, stream);
      }
    } else if (use_cached) {
      // This updates only host-side cache metadata and remains safe after a
      // context-fatal error. Raw CUDA chunks intentionally remain
      // process-owned because same-context recovery is not supported.
      DeviceMemoryPool::get_instance().release_cached(owner, size, ptr);
    } else if (!use_preallocated) {
      if (owner == nullptr || owner->backend_calls_safe()) {
        DeviceMemoryPool::get_instance().release(size, ptr, true);
      }
    }
  } catch (...) {
    // AllocationRecord is destroyed from noexcept owner/destructor paths. A
    // structured CUDA error has already reached the fault reporter; leaking a
    // context-owned allocation until process teardown is safer than terminate.
  }
  owner = nullptr;
  ptr = nullptr;
  retained_pool.reset();
  pool_owner.reset();
}

void CudaDevice::AllocationRecord::record_initialization() {
  if (!ptr || !size)
    return;
  auto &driver = CUDADriver::get_instance();
  driver.event_create(&initialization_done, CU_EVENT_DISABLE_TIMING);
  driver.event_record(initialization_done, stream);
}

void CudaDevice::AllocationLease::wait_for_initialization(void *stream) const {
  if (registry_lease_->initialization_done && stream != registry_lease_->stream) {
    auto context = CUDAContext::get_instance().get_guard();
    CUDADriver::get_instance().stream_wait_event(
        stream, registry_lease_->initialization_done, 0);
  }
}

CudaDevice::AllocationLease::~AllocationLease() {
  registry_lease_ = {};
  if (device_ != nullptr) {
    // A Program-owned Ndarray may have retired the handle while the graph
    // executable still pinned it. Collect immediately when the final graph
    // lease goes away instead of retaining the allocation until a later
    // allocation or device shutdown happens to sweep the registry.
    device_->allocations_.collect_retired();
  }
}

std::unique_ptr<CudaDevice::AllocationLease>
CudaDevice::acquire_allocation_lease(DeviceAllocation handle) {
  if (handle.device != this) {
    return nullptr;
  }
  auto [result, registry_lease] = allocations_.acquire(handle.alloc_id);
  if (result != RhiResult::success) {
    return nullptr;
  }
  return std::unique_ptr<AllocationLease>(
      new AllocationLease(this, std::move(registry_lease)));
}

CudaDevice::CudaDevice() {
  // Initialize the device memory pool
  DeviceMemoryPool::get_instance(true /*merge_upon_release*/);
}

CudaDevice::~CudaDevice() {
  clear();
  if (!graph_memory_pools_.empty() && backend_calls_safe()) {
    // Program teardown normally synchronized already. A standalone device
    // must also finish its pending frees before destroying their owned pools.
    try {
      auto context = CUDAContext::get_instance().get_guard();
      CUDADriver::get_instance().stream_synchronize(nullptr);
      collect_graph_memory_pools();
    } catch (...) {
      // Driver failures have been reported; pool handles share the fault
      // domain and do not release allocations through a failed context.
    }
  }
}

CudaDevice::AllocInfo CudaDevice::get_alloc_info(
    const DeviceAllocation handle) {
  if (handle.device != this) {
    TI_ERROR("invalid DeviceAllocation");
  }
  auto [result, lease] = allocations_.acquire(handle.alloc_id);
  if (result != RhiResult::success) {
    TI_ERROR("invalid DeviceAllocation");
  }
  return lease->info();
}

void *CudaDevice::get_memory_addr(DeviceAllocation handle) {
  if (handle.device != this) {
    return nullptr;
  }
  auto [result, lease] = allocations_.acquire(handle.alloc_id);
  if (result != RhiResult::success) {
    return nullptr;
  }
  return lease->ptr;
}

RhiResult CudaDevice::allocate_memory(const AllocParams &params,
                                      DeviceAllocation *out_devalloc) {
  if (out_devalloc == nullptr) {
    return RhiResult::invalid_usage;
  }

  std::unique_ptr<MappingState> mapping;
  try {
    mapping = std::make_unique<MappingState>();
  } catch (const std::bad_alloc &) {
    return RhiResult::out_of_memory;
  }

  auto context_guard = CUDAContext::get_instance().get_guard();
  auto &mem_pool = DeviceMemoryPool::get_instance();
  const bool managed = params.host_read || params.host_write;
  void *ptr = mem_pool.allocate(params.size, DeviceMemoryPool::page_size,
                                managed);
  if (ptr == nullptr) {
    return RhiResult::out_of_memory;
  }
  if (params.size != 0) {
    CUDADriver::get_instance().memset(ptr, 0, params.size);
  }

  AllocationRecord record(this, ptr, params.size, false, false, false, false,
                          nullptr, std::move(mapping));
  record.record_initialization();
  auto [result, alloc_id] = allocations_.emplace(std::move(record));
  if (result != RhiResult::success) {
    return result;
  }
  *out_devalloc = {this, alloc_id};
  return RhiResult::success;
}

DeviceAllocation CudaDevice::allocate_memory_runtime(
    const LlvmRuntimeAllocParams &params) {
  std::unique_ptr<MappingState> mapping;
  try {
    mapping = std::make_unique<MappingState>();
  } catch (const std::bad_alloc &) {
    TI_ERROR("Failed to allocate CUDA allocation metadata");
  }

  auto context_guard = CUDAContext::get_instance().get_guard();
  const size_t size = taichi::iroundup(params.size, taichi_page_size);
  const CUstream stream = nullptr;
  void *ptr = nullptr;
  if (size != 0) {
    if (params.use_memory_pool) {
      CUDADriver::get_instance().malloc_async(&ptr, size, stream);
    } else {
      ptr = DeviceMemoryPool::get_instance().allocate_with_cache(this, params);
    }
    if (ptr != nullptr && params.zero_fill) {
      CUDADriver::get_instance().memset(ptr, 0, size);
    }
  }

  AllocationRecord record(this, ptr, size, false, true, true,
                          params.use_memory_pool, stream, std::move(mapping));
  if (params.zero_fill || params.use_memory_pool)
    record.record_initialization();
  auto [result, alloc_id] = allocations_.emplace(std::move(record));
  TI_ERROR_IF(result != RhiResult::success,
              "Failed to track CUDA runtime allocation: {}", result);
  return {this, alloc_id};
}

DeviceAllocation CudaDevice::allocate_memory_from_pool(
    std::size_t bytes,
    void *pool,
    std::shared_ptr<void> pool_owner) {
  auto mapping = std::make_unique<MappingState>();
  auto context = CUDAContext::get_instance().get_guard();
  void *ptr = nullptr;
  if (bytes != 0) {
    CUDADriver::get_instance().malloc_async_from_pool(&ptr, bytes, pool,
                                                      nullptr);
  }
  AllocationRecord record(this, ptr, bytes, false, true, false, true, nullptr,
                          std::move(mapping));
  record.pool_owner = std::move(pool_owner);
  record.record_initialization();
  auto [result, handle] = allocations_.emplace(std::move(record));
  TI_ERROR_IF(result != RhiResult::success,
              "Unable to register Graph pool allocation");
  return DeviceAllocation{this, handle};
}

DeviceAllocation CudaDevice::allocate_memory_from_retained_pool(
    std::size_t bytes, std::shared_ptr<RetainedMemoryPool> pool,
    std::shared_ptr<void> pool_owner) {
  auto mapping = std::make_unique<MappingState>();
  void *ptr = pool->allocate(bytes);
  AllocationRecord record(this, ptr, bytes, false, true, false, true, nullptr,
                          std::move(mapping));
  record.retained_pool = std::move(pool);
  record.pool_owner = std::move(pool_owner);
  auto [result, handle] = allocations_.emplace(std::move(record));
  TI_ERROR_IF(result != RhiResult::success,
              "Unable to register retained Graph pool allocation");
  return DeviceAllocation{this, handle};
}

uint64_t *CudaDevice::allocate_llvm_runtime_memory_jit(
    const LlvmRuntimeAllocParams &params) {
  auto context_guard = CUDAContext::get_instance().get_guard();
  params.runtime_jit->call<void *, std::size_t, std::size_t>(
      "runtime_memory_allocate_aligned", params.runtime, params.size,
      taichi_page_size, params.result_buffer);
  CUDADriver::get_instance().stream_synchronize(nullptr);
  uint64 *ret{nullptr};
  CUDADriver::get_instance().memcpy_device_to_host(&ret, params.result_buffer,
                                                   sizeof(uint64));
  return ret;
}

void CudaDevice::dealloc_memory(DeviceAllocation handle) {
  auto context_guard = CUDAContext::get_instance().get_guard();
  if (handle.device != this) {
    TI_WARN("invalid DeviceAllocation");
    return;
  }
  std::lock_guard<std::mutex> lifecycle_lock(mapping_lifecycle_mutex_);
  auto [result, lease] = allocations_.acquire(handle.alloc_id);
  if (result != RhiResult::success) {
    TI_WARN("invalid DeviceAllocation");
    return;
  }
  {
    std::lock_guard<std::mutex> mapping_lock(lease->mapping->mutex);
    if (lease->mapping->mapped) {
      TI_WARN("cannot deallocate a mapped CUDA allocation");
      return;
    }
  }
  // The lifecycle lock prevents a map transition after the check. Drop the
  // inspection lease so retire() can reclaim the allocation immediately.
  lease = {};
  if (allocations_.retire(handle.alloc_id) != RhiResult::success) {
    TI_WARN("invalid DeviceAllocation");
  }
}

namespace {
RhiResult cuda_transfer_failure(std::exception_ptr *error) noexcept {
  if (error)
    *error = std::current_exception();
  try {
    throw;
  } catch (const BackendRuntimeError &failure) {
    if (!error)
      TI_WARN("{}", failure.what());
    return failure.backend_code() == 2 /* CUDA_ERROR_OUT_OF_MEMORY */
               ? RhiResult::out_of_memory
               : RhiResult::error;
  } catch (const std::bad_alloc &) {
    return RhiResult::out_of_memory;
  } catch (const std::exception &failure) {
    if (!error)
      TI_WARN("{}", failure.what());
  } catch (...) {
  }
  return RhiResult::error;
}
}  // namespace

RhiResult CudaDevice::upload_data(DevicePtr *device_ptr,
                                  const void **data,
                                  size_t *size,
                                  int num_alloc) noexcept {
  return upload_data(device_ptr, data, size, num_alloc, nullptr);
}

RhiResult CudaDevice::upload_data(DevicePtr *device_ptr,
                                  const void **data,
                                  size_t *size,
                                  int num_alloc,
                                  std::exception_ptr *error) noexcept try {
  if (!device_ptr || !data || !size || num_alloc < 0) {
    return RhiResult::invalid_usage;
  }
  auto context_guard = CUDAContext::get_instance().get_guard();

  // Pin every destination until the batch completes. Check all ranges before
  // enqueueing anything and keep the common single upload allocation-free.
  using Lease = AllocationRegistry<AllocationRecord>::Lease;
  Lease single;
  std::vector<Lease> batch(num_alloc > 1 ? num_alloc : 0);
  Lease *leases = batch.empty() ? &single : batch.data();
  bool nonempty = false;
  for (int i = 0; i < num_alloc; i++) {
    if (device_ptr[i].device != this || !data[i]) {
      return RhiResult::invalid_usage;
    }
    auto [result, lease] =
        allocations_.acquire(device_ptr[i].alloc_id, device_ptr[i].offset,
                             size[i]);
    if (result != RhiResult::success ||
        (size[i] != 0 && lease->ptr == nullptr)) {
      return RhiResult::invalid_usage;
    }
    leases[i] = std::move(lease);
    nonempty |= size[i] != 0;
  }
  if (!nonempty) {
    return RhiResult::success;
  }

  // cuMemcpyHtoD_v2 can return after staging pageable host data, before
  // the DMA finishes. Nonblocking streams do not inherit default-stream
  // ordering. Complete that stream without holding the driver submission lock.
  auto &driver = CUDADriver::get_instance();
  auto &wait = driver.stream_synchronize;
  try {
    for (int i = 0; i < num_alloc; i++) {
      if (size[i] != 0) {
        driver.memcpy_host_to_device(
            static_cast<uint8_t *>(leases[i]->ptr) + device_ptr[i].offset,
            const_cast<void *>(data[i]), size[i]);
      }
    }
  } catch (...) {
    // Drain any earlier copies before releasing leases. Keep the copy error.
    wait.call_concurrent(nullptr);
    throw;
  }
  wait.check_result(wait.call_concurrent(nullptr));
  return RhiResult::success;
} catch (...) {
  return cuda_transfer_failure(error);
}

RhiResult CudaDevice::readback_data(
    DevicePtr *device_ptr,
    void **data,
    size_t *size,
    int num_alloc,
    const std::vector<StreamSemaphore> &wait_sema) noexcept {
  return readback_data(device_ptr, data, size, num_alloc, wait_sema, nullptr);
}

RhiResult CudaDevice::readback_data(
    DevicePtr *device_ptr,
    void **data,
    size_t *size,
    int num_alloc,
    const std::vector<StreamSemaphore> &wait_sema,
    std::exception_ptr *error) noexcept try {
  if (!device_ptr || !data || !size || num_alloc < 0) {
    return RhiResult::invalid_usage;
  }
  auto context_guard = CUDAContext::get_instance().get_guard();

  for (int i = 0; i < num_alloc; i++) {
    if (device_ptr[i].device != this || !data[i]) {
      return RhiResult::invalid_usage;
    }
    auto [result, lease] =
        allocations_.acquire(device_ptr[i].alloc_id, device_ptr[i].offset,
                             size[i]);
    if (result != RhiResult::success ||
        (size[i] != 0 && lease->ptr == nullptr)) {
      return RhiResult::invalid_usage;
    }
    if (size[i] != 0) {
      CUDADriver::get_instance().memcpy_device_to_host(
          data[i], static_cast<uint8_t *>(lease->ptr) + device_ptr[i].offset,
          size[i]);
    }
  }
  return RhiResult::success;
} catch (...) {
  return cuda_transfer_failure(error);
}

RhiResult CudaDevice::map(DeviceAllocation alloc, void **mapped_ptr) {
  return map(alloc, mapped_ptr, nullptr);
}

RhiResult CudaDevice::map(DeviceAllocation alloc,
                          void **mapped_ptr,
                          std::exception_ptr *error) {
  if (mapped_ptr == nullptr || alloc.device != this) {
    return RhiResult::invalid_usage;
  }
  *mapped_ptr = nullptr;
  auto context_guard = CUDAContext::get_instance().get_guard();
  std::lock_guard<std::mutex> lifecycle_lock(mapping_lifecycle_mutex_);
  auto [result, lease] = allocations_.acquire(alloc.alloc_id);
  if (result != RhiResult::success ||
      (lease->size != 0 && lease->ptr == nullptr)) {
    return result == RhiResult::success ? RhiResult::invalid_usage : result;
  }

  auto &mapping = *lease->mapping;
  std::lock_guard<std::mutex> lock(mapping.mutex);
  if (mapping.mapped) {
    return RhiResult::invalid_usage;
  }
  try {
    if (lease->size != 0) {
      mapping.staging = std::make_unique<char[]>(lease->size);
      CUDADriver::get_instance().memcpy_device_to_host(
          mapping.staging.get(), lease->ptr, lease->size);
    }
  } catch (...) {
    mapping.staging.reset();
    return cuda_transfer_failure(error);
  }
  mapping.mapped = true;
  ++mapped_allocation_count_;
  *mapped_ptr = mapping.staging.get();
  return RhiResult::success;
}

void CudaDevice::unmap(DeviceAllocation alloc) {
  if (alloc.device != this) {
    TI_WARN("invalid DeviceAllocation");
    return;
  }
  auto context_guard = CUDAContext::get_instance().get_guard();
  std::lock_guard<std::mutex> lifecycle_lock(mapping_lifecycle_mutex_);
  auto [result, lease] = allocations_.acquire(alloc.alloc_id);
  if (result != RhiResult::success) {
    TI_WARN("invalid DeviceAllocation");
    return;
  }

  auto &mapping = *lease->mapping;
  std::lock_guard<std::mutex> lock(mapping.mutex);
  if (!mapping.mapped) {
    TI_WARN("unmapping a CUDA allocation that is not mapped");
    return;
  }
  if (lease->size != 0) {
    CUDADriver::get_instance().memcpy_host_to_device(lease->ptr,
                                                     mapping.staging.get(),
                                                     lease->size);
  }
  mapping.staging.reset();
  mapping.mapped = false;
  TI_ASSERT(mapped_allocation_count_ > 0);
  --mapped_allocation_count_;
}

void CudaDevice::register_graph_memory_pool(std::shared_ptr<void> pool) {
  auto submission = CUDAContext::get_instance().get_submission_lock_guard();
  collect_graph_memory_pools();
  graph_memory_pools_.push_back(std::move(pool));
}

void CudaDevice::collect_graph_memory_pools() {
  auto submission = CUDAContext::get_instance().get_submission_lock_guard();
  std::vector<const void *> eligible;
  for (const auto &pool : graph_memory_pools_) {
    if (pool.use_count() == 1) {
      eligible.push_back(pool.get());
    }
  }
  if (eligible.empty()) {
    return;
  }
  if (backend_calls_safe()) {
    auto context = CUDAContext::get_instance().get_guard();
    // All pool allocation/free operations use the legacy default stream.
    // One nonblocking query at a cold boundary covers every eligible pool;
    // unrelated queued work may defer reclamation, never force a replay wait.
    auto &driver = CUDADriver::get_instance();
    const auto result = driver.stream_query.call(nullptr);
    if (result == CUDA_ERROR_NOT_READY) {
      return;
    }
    if (result != CUDA_SUCCESS) {
      BackendRuntimeError error(Arch::cuda, result, "stream_query",
                                driver.stream_query.get_error_message(result));
      report_backend_error(error);
      throw error;
    }
  }
  // A different thread may enqueue another pool's final free after the query.
  // Only the owners known to be retired BEFORE this completion proof qualify.
  const auto retiring = [&](const auto &pool) {
    return std::find(eligible.begin(), eligible.end(), pool.get()) !=
           eligible.end();
  };
  graph_memory_pools_.erase(std::remove_if(graph_memory_pools_.begin(),
                                           graph_memory_pools_.end(), retiring),
                            graph_memory_pools_.end());
}

void CudaDevice::register_graph_resource(
    const std::shared_ptr<RetainedGraphResource> &resource) {
  auto submission = CUDAContext::get_instance().get_submission_lock_guard();
  graph_resources_.erase(
      std::remove_if(graph_resources_.begin(), graph_resources_.end(),
                     [](const auto &entry) { return entry.expired(); }),
      graph_resources_.end());
  graph_resources_.push_back(resource);
}

void CudaDevice::clear() {
  auto submission = CUDAContext::get_instance().get_submission_lock_guard();
  auto context_guard = CUDAContext::get_instance().get_guard();
  for (const auto &entry : graph_resources_) {
    if (auto resource = entry.lock()) {
      resource->retire_graph_resource();
    }
  }
  graph_resources_.clear();
  std::lock_guard<std::mutex> lifecycle_lock(mapping_lifecycle_mutex_);
  if (mapped_allocation_count_ != 0) {
    TI_WARN("cannot clear CUDA allocations while {} allocation(s) are mapped",
            mapped_allocation_count_);
    return;
  }
  allocations_.clear();
  DeviceMemoryPool::get_instance().release_device_cache(this);
  collect_graph_memory_pools();
}

void CudaDevice::memcpy_internal(DevicePtr dst, DevicePtr src, uint64_t size) {
  if (dst.device != this || src.device != this) {
    TI_WARN("invalid DeviceAllocation");
    return;
  }
  auto context_guard = CUDAContext::get_instance().get_guard();
  auto [dst_result, dst_lease] =
      allocations_.acquire(dst.alloc_id, dst.offset, size);
  auto [src_result, src_lease] =
      allocations_.acquire(src.alloc_id, src.offset, size);
  if (dst_result != RhiResult::success || src_result != RhiResult::success ||
      (size != 0 && (dst_lease->ptr == nullptr || src_lease->ptr == nullptr))) {
    TI_WARN("invalid DeviceAllocation");
    return;
  }
  if (size != 0) {
    CUDADriver::get_instance().memcpy_device_to_device(
        static_cast<uint8_t *>(dst_lease->ptr) + dst.offset,
        static_cast<uint8_t *>(src_lease->ptr) + src.offset, size);
  }
}

RhiResult CudaDevice::copy_to_external(void *external_ptr,
                                       DevicePtr src,
                                       uint64_t size) {
  if (external_ptr == nullptr || src.device != this) {
    return RhiResult::invalid_usage;
  }
  auto context_guard = CUDAContext::get_instance().get_guard();
  auto [result, lease] = allocations_.acquire(src.alloc_id, src.offset, size);
  if (result != RhiResult::success ||
      (size != 0 && lease->ptr == nullptr)) {
    return RhiResult::invalid_usage;
  }
  if (size != 0) {
    CUDADriver::get_instance().memcpy_device_to_device(
        external_ptr, static_cast<uint8_t *>(lease->ptr) + src.offset, size);
  }
  return RhiResult::success;
}

RhiResult CudaDevice::copy_from_external(DevicePtr dst,
                                         void *external_ptr,
                                         uint64_t size) {
  if (external_ptr == nullptr || dst.device != this) {
    return RhiResult::invalid_usage;
  }
  auto context_guard = CUDAContext::get_instance().get_guard();
  auto [result, lease] = allocations_.acquire(dst.alloc_id, dst.offset, size);
  if (result != RhiResult::success ||
      (size != 0 && lease->ptr == nullptr)) {
    return RhiResult::invalid_usage;
  }
  if (size != 0) {
    CUDADriver::get_instance().memcpy_device_to_device(
        static_cast<uint8_t *>(lease->ptr) + dst.offset, external_ptr, size);
  }
  return RhiResult::success;
}

DeviceAllocation CudaDevice::import_memory(void *ptr, size_t size) {
  std::unique_ptr<MappingState> mapping;
  try {
    mapping = std::make_unique<MappingState>();
  } catch (const std::bad_alloc &) {
    TI_ERROR("Failed to allocate CUDA allocation metadata");
  }
  AllocationRecord record(this, ptr, size, true, true, false, false, nullptr,
                          std::move(mapping));
  auto [result, alloc_id] = allocations_.emplace(std::move(record));
  TI_ERROR_IF(result != RhiResult::success,
              "Failed to import CUDA DeviceAllocation: {}", result);
  return {this, alloc_id};
}

}  // namespace cuda
}  // namespace taichi::lang
