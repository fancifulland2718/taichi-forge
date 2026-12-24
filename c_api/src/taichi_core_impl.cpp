#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include <optional>
#include <unordered_set>
#include "argument_binding.h"

#include "taichi_core_impl.h"
#include "taichi_opengl_impl.h"
#include "taichi_vulkan_impl.h"
#include "taichi_llvm_impl.h"
#include "taichi_metal_impl.h"
#include "taichi/rhi/host_transfer.h"
#include "taichi/program/ndarray.h"
#include "taichi/program/texture.h"
#include "taichi/program/matrix.h"
#include "taichi/program/launch_context_builder.h"
#include "taichi/program/runtime_fault.h"
#include "taichi/common/virtual_dir.h"
#include "taichi/common/utils.h"
#include "taichi/common/json.h"
#include "taichi/runtime/native_array_contract.h"
#include "taichi/runtime/vulkan_execution_domain.h"
#ifdef TI_WITH_LLVM
#include "taichi/rhi/cpu/cpu_device.h"
#endif
#ifdef TI_WITH_CUDA
#include "taichi/runtime/cuda/execution_domain.h"
#include "taichi/rhi/cuda/cuda_device.h"
#include "taichi/rhi/cuda/cuda_context.h"
#endif

bool is_vulkan_available() {
#ifdef TI_WITH_VULKAN
  return taichi::lang::vulkan::is_vulkan_api_available();
#else
  return false;
#endif
}

bool is_opengl_available() {
#ifdef TI_WITH_OPENGL
  return taichi::lang::opengl::is_opengl_api_available();
#else
  return false;
#endif
}

bool is_cuda_available() {
#ifdef TI_WITH_CUDA
  return taichi::is_cuda_api_available();
#else
  return false;
#endif
}

bool is_x64_available() {
#if defined(TI_WITH_LLVM) &&                                           \
    (defined(__x86_64__) || defined(__x86_64) || defined(__amd64__) || \
     defined(__amd64) || defined(_M_X64))
  return true;
#else
  return false;
#endif
}

bool is_arm64_available() {
#if defined(TI_WITH_LLVM) && (defined(__arm64__) || defined(__aarch64__))
  return true;
#else
  return false;
#endif
}

bool is_metal_available() {
#if defined(__APPLE__) && defined(TI_WITH_METAL)
  return taichi::lang::metal::is_metal_api_available();
#else
  return false;
#endif  // __APPLE__
}

struct ErrorCache {
  TiError error{TI_ERROR_SUCCESS};
  std::string message{};
};

namespace {
// Error is recorded on a per-thread basis.
thread_local ErrorCache thread_error_cache;

const char *describe_error(TiError error) {
  switch (error) {
    case TI_ERROR_SUCCESS:
      return "success";
    case TI_ERROR_NOT_SUPPORTED:
      return "not supported";
    case TI_ERROR_CORRUPTED_DATA:
      return "corrupted data";
    case TI_ERROR_NAME_NOT_FOUND:
      return "name not found";
    case TI_ERROR_INVALID_ARGUMENT:
      return "invalid argument";
    case TI_ERROR_ARGUMENT_NULL:
      return "argument null";
    case TI_ERROR_ARGUMENT_OUT_OF_RANGE:
      return "argument out of range";
    case TI_ERROR_ARGUMENT_NOT_FOUND:
      return "argument not found";
    case TI_ERROR_INVALID_INTEROP:
      return "invalid interop";
    case TI_ERROR_INVALID_STATE:
      return "invalid state";
    case TI_ERROR_INCOMPATIBLE_MODULE:
      return "incompatible module";
    case TI_ERROR_OUT_OF_MEMORY:
      return "out of memory";
    default:
      return "unknown error";
  }
}
}  // namespace

Runtime::Runtime(taichi::Arch arch)
    : runtime_fault_domain_(std::make_shared<taichi::lang::RuntimeFaultDomain>(
          arch, new_handle_token())),
      arch(arch) {
}
Runtime::~Runtime() {
  if (!borrowed_fault_domain_)
    runtime_fault_domain_->mark_finalized();
}

void Runtime::borrow_runtime_fault_domain(
    std::shared_ptr<taichi::lang::RuntimeFaultDomain> domain,
    std::shared_ptr<taichi::lang::cuda::ExecutionDomainRegistry> domains,
    std::shared_ptr<taichi::lang::vulkan::ExecutionDomainRegistry> vulkan_domains) {
  std::lock_guard<std::recursive_mutex> lock(submission_mutex());
  if (!domain || domain->backend() != arch || prepared_ || native_resources_ ||
      !modules_.empty() || !memories_.empty() || borrowed_fault_domain_ ||
      cuda_execution_domains_ || vulkan_execution_domains_ ||
      execution_domains_retiring_ ||
      (arch == taichi::Arch::cuda && !domains) ||
      (arch == taichi::Arch::vulkan && !vulkan_domains))
    throw std::logic_error("Runtime fault domain must be bound before use");
#ifdef TI_WITH_CUDA
  if (domains && !domains->belongs_to(domain))
    throw std::invalid_argument(
        "CUDA execution domains belong to another runtime");
#endif
#ifdef TI_WITH_VULKAN
  if (vulkan_domains && !vulkan_domains->belongs_to(domain))
    throw std::invalid_argument(
        "Vulkan execution domains belong to another runtime");
#endif
  runtime_fault_domain_ = std::move(domain);
  cuda_execution_domains_ = std::move(domains);
  vulkan_execution_domains_ = std::move(vulkan_domains);
  borrowed_fault_domain_ = true;
}

std::shared_ptr<taichi::lang::cuda::ExecutionDomainRegistry>
Runtime::cuda_execution_domains() {
#ifdef TI_WITH_CUDA
  std::lock_guard<std::recursive_mutex> lock(submission_mutex());
  runtime_fault_domain_->throw_if_new_submission_disallowed(
      "access CUDA execution domains");
  if (arch != taichi::Arch::cuda || execution_domains_retiring_)
    throw std::runtime_error("CUDA execution-domain owner is unavailable");
  if (!cuda_execution_domains_)
    cuda_execution_domains_ =
        std::make_shared<taichi::lang::cuda::ExecutionDomainRegistry>(
            runtime_fault_domain_);
  return cuda_execution_domains_;
#else
  throw std::runtime_error("CUDA support is not compiled in");
#endif
}

void Runtime::synchronize_execution_domains() {
#ifdef TI_WITH_CUDA
  std::shared_ptr<taichi::lang::cuda::ExecutionDomainRegistry> domains;
  {
    std::lock_guard<std::recursive_mutex> lock(submission_mutex());
    domains = cuda_execution_domains_;
  }
  if (domains)
    domains->synchronize();
#endif
#ifdef TI_WITH_VULKAN
  std::shared_ptr<taichi::lang::vulkan::ExecutionDomainRegistry> vulkan_domains;
  {
    std::lock_guard<std::recursive_mutex> lock(submission_mutex());
    vulkan_domains = vulkan_execution_domains_;
  }
  if (vulkan_domains)
    vulkan_domains->synchronize();
#endif
}

void Runtime::retire_execution_domains() {
#ifdef TI_WITH_CUDA
  std::shared_ptr<taichi::lang::cuda::ExecutionDomainRegistry> domains;
  {
    std::lock_guard<std::recursive_mutex> lock(submission_mutex());
    if (borrowed_fault_domain_)
      return;
    execution_domains_retiring_ = true;
    domains = cuda_execution_domains_;
  }
  if (domains)
    domains->retire();
#endif
#ifdef TI_WITH_VULKAN
  std::shared_ptr<taichi::lang::vulkan::ExecutionDomainRegistry> vulkan_domains;
  {
    std::lock_guard<std::recursive_mutex> lock(submission_mutex());
    if (borrowed_fault_domain_)
      return;
    execution_domains_retiring_ = true;
    vulkan_domains = vulkan_execution_domains_;
  }
  if (vulkan_domains)
    vulkan_domains->retire();
#endif
}

std::shared_ptr<taichi::lang::vulkan::ExecutionDomainRegistry>
Runtime::vulkan_execution_domains() {
#ifdef TI_WITH_VULKAN
  std::lock_guard<std::recursive_mutex> lock(submission_mutex());
  runtime_fault_domain_->throw_if_new_submission_disallowed(
      "access Vulkan execution domains");
  if (arch != taichi::Arch::vulkan || execution_domains_retiring_)
    throw std::runtime_error("Vulkan execution-domain owner is unavailable");
  if (!vulkan_execution_domains_)
    vulkan_execution_domains_ =
        std::make_shared<taichi::lang::vulkan::ExecutionDomainRegistry>(
            as_vk()->get_vk(), runtime_fault_domain_);
  return vulkan_execution_domains_;
#else
  throw std::runtime_error("Vulkan support is not compiled in");
#endif
}

VulkanRuntime *Runtime::as_vk() {
  TI_ASSERT(arch == taichi::Arch::vulkan);
#ifdef TI_WITH_VULKAN
  return static_cast<VulkanRuntime *>(this);
#else
  return nullptr;
#endif
}
capi::MetalRuntime *Runtime::as_mtl() {
  TI_ASSERT(arch == taichi::Arch::metal);
#ifdef TI_WITH_METAL
  return static_cast<capi::MetalRuntime *>(this);
#else
  return nullptr;
#endif
}

namespace {
TiError rhi_error_code(taichi::lang::RhiResult result) {
  using taichi::lang::RhiResult;
  switch (result) {
    case RhiResult::out_of_memory:
      return TI_ERROR_OUT_OF_MEMORY;
    case RhiResult::not_supported:
      return TI_ERROR_NOT_SUPPORTED;
    case RhiResult::invalid_usage:
      return TI_ERROR_INVALID_ARGUMENT;
    default:
      return TI_ERROR_INVALID_STATE;
  }
}
}  // namespace

TiMemory Runtime::allocate_memory(
    const taichi::lang::Device::AllocParams &params) {
  taichi::lang::DeviceAllocation devalloc;
  auto allocation_params = params;
  if (arch == taichi::Arch::vulkan &&
      int(params.usage & taichi::lang::AllocUsage::Storage)) {
    // Like JIT ndarrays, AOT storage can carry GPU-produced dispatch packets.
    // This changes only buffer usage, without staging or extra allocation.
    allocation_params.usage =
        params.usage | taichi::lang::AllocUsage::Indirect;
  }
  using taichi::lang::RhiResult;
  auto &device = get();
  std::exception_ptr cause;
  RhiResult result;
#ifdef TI_WITH_VULKAN
  if (auto *vk = dynamic_cast<taichi::lang::vulkan::VulkanDevice *>(&device))
    result = vk->allocate_buffer(allocation_params, &devalloc, false, &cause);
  else
#endif
    result = device.allocate_memory(allocation_params, &devalloc);
  if (result != RhiResult::success) {
    auto message = fmt::format("{} buffer allocation ({} bytes, usage {}): {}",
                               taichi::arch_name(arch), params.size,
                               int(params.usage), result);
    if (cause) {
      try {
        std::rethrow_exception(cause);
      } catch (const taichi::lang::BackendRuntimeError &error) {
        message += fmt::format(" ({})", error.what());
      }
    }
    throw CApiCallError(rhi_error_code(result), message);
  }
  return devalloc2devmem(*this, devalloc, params.size);
}
void Runtime::free_memory(TiMemory devmem) {
  std::lock_guard<std::recursive_mutex> submission_lock(submission_mutex());
  free_dense_group(devmem);
  retire_native_memory(devmem);
  retire_prepared_memory(devmem);
  std::shared_ptr<void> released;
  std::shared_ptr<taichi::lang::ExternalSynchronizationDomain> released_access;
  {
    std::lock_guard<std::mutex> lock(memory_mutex_);
    const auto found = memories_.find(devmem);
    if (found == memories_.end()) {
      throw MemoryBindingError(
          "Memory is not a live allocation of this runtime");
    }
    if (found->second.owns_allocation)
      this->get().dealloc_memory(found->second.allocation);
    const auto borrowed = found->second.borrowed;
    if (borrowed) {
      const auto &entry = found->second;
      if (entry.previous)
        memories_.at(entry.previous).next = entry.next;
      else
        borrowed->first = entry.next;
      if (entry.next)
        memories_.at(entry.next).previous = entry.previous;
    }
    memories_.erase(found);
    if (borrowed && !borrowed->first) {
      borrowed->live = false;
      released_access = std::move(borrowed->external_access);
      released = std::move(borrowed->owner);
    }
  }
}

TiMemory Runtime::register_memory(taichi::lang::DeviceAllocation allocation,
                                  uint64_t size,
                                  bool release_on_failure,
                                  uint64_t base_offset,
                                  std::shared_ptr<void> storage_owner,
                                  uint64_t byte_offset,
                                  bool owns_allocation,
                                  std::shared_ptr<BorrowedMemory> borrowed,
                                  std::shared_ptr<const taichi::lang::storage::DenseStorageLayoutSpec> dense_layout) {
  TI_ASSERT(allocation.device == &get());
  try {
    if (byte_offset > std::numeric_limits<size_t>::max() ||
        size > std::numeric_limits<size_t>::max() - byte_offset)
      throw MemoryBindingError("Memory range overflows device address space");
    // Never reuse a token, including across runtime destruction. Refuse the
    // machine's exhausted handle space instead of wrapping into a live token.
    const auto handle = reinterpret_cast<TiMemory>(new_handle_token());
    std::lock_guard<std::mutex> lock(memory_mutex_);
    // Publish links only after insertion succeeds. References to unordered
    // map elements remain stable across a rehash, unlike iterators.
    auto *first = borrowed && borrowed->first ? &memories_.at(borrowed->first)
                                              : nullptr;
    memories_.emplace(
        handle, RegisteredMemory{
                    {allocation, size, base_offset, storage_owner, byte_offset,
                     owns_allocation && !storage_owner && !borrowed, false,
                     borrowed, std::move(dense_layout)},
                    TI_NULL_HANDLE, borrowed ? borrowed->first : TI_NULL_HANDLE});
    if (borrowed) {
      if (first)
        first->previous = handle;
      borrowed->first = handle;
    }
    return handle;
  } catch (...) {
    // RHI import paths allocate their own wrapper too. Retire that wrapper;
    // the backend retains ownership rules for the external storage itself.
    if (release_on_failure && owns_allocation && !storage_owner && !borrowed)
      get().dealloc_memory(allocation);
    throw;
  }
}

void Runtime::mark_local_tensor_workspace(TiMemory memory) {
  std::lock_guard<std::mutex> lock(memory_mutex_);
  // Called only for a fresh unpublished allocation. Imported memory and views
  // keep their normal, observable contents.
  memories_.at(memory).local_tensor_workspace = true;
}

Runtime::MemoryAllocation Runtime::get_memory(
    TiMemory memory,
    bool prepared_external_access) const {
  std::lock_guard<std::mutex> lock(memory_mutex_);
  const auto found = memories_.find(memory);
  if (found == memories_.end()) {
    throw MemoryBindingError("Memory is not a live allocation of this runtime");
  }
  if (found->second.borrowed && !found->second.borrowed->live)
    throw MemoryBindingError("Borrowed storage has retired with its owner");
  if (!prepared_external_access && found->second.borrowed &&
      found->second.borrowed->external_access)
    throw MemoryBindingError(
        "Synchronized external storage requires a prepared execution domain");
  return found->second;
}

void Runtime::retire_borrowed_memory(
    const std::shared_ptr<BorrowedMemory> &borrowed) {
  std::lock_guard<std::recursive_mutex> submission_lock(submission_mutex());
  if (!borrowed->live)
    return;
  std::vector<TiMemory> handles;
  {
    std::lock_guard<std::mutex> lock(memory_mutex_);
    // Snapshot before callbacks: retiring a dependent can itself close
    // handles. Failed drains leave the remaining list available for retry.
    for (auto handle = borrowed->first; handle;
         handle = memories_.at(handle).next)
      handles.push_back(handle);
  }
  // Do not revoke the generation or release backing ownership on a failed
  // drain. Retrying the original Program retirement remains safe.
  for (auto handle : handles) {
    retire_native_memory(handle);
    retire_prepared_memory(handle);
  }
  std::shared_ptr<void> released;
  std::shared_ptr<taichi::lang::ExternalSynchronizationDomain> released_access;
  {
    std::lock_guard<std::mutex> lock(memory_mutex_);
    borrowed->live = false;
    released_access = std::move(borrowed->external_access);
    released = std::move(borrowed->owner);
  }
  // Host handle shells survive invalidation, so late close is idempotent.
  // The owner's destructor may detach its Program callback outside this lock.
}

AotModule::AotModule(Runtime &runtime,
                     std::unique_ptr<taichi::lang::aot::Module> aot_module)
    : runtime_(&runtime), aot_module_(std::move(aot_module)) {
  runtime.register_module(this);
}

taichi::lang::aot::Kernel *AotModule::get_kernel(const std::string &name) {
  check_code_live();
  return aot_module_->get_kernel(name);
}
taichi::lang::aot::CompiledGraph *AotModule::get_cgraph(
    const std::string &name) {
  check_code_live();
  auto it = loaded_cgraphs_.find(name);
  if (it == loaded_cgraphs_.end()) {
    return loaded_cgraphs_
        .emplace(std::make_pair(name, aot_module_->get_graph(name)))
        .first->second.get();
  } else {
    return it->second.get();
  }
}
taichi::lang::aot::Module &AotModule::get() {
  check_code_live();
  return *aot_module_;
}
Runtime &AotModule::runtime() {
  return *runtime_;
}

void AotModule::check_code_live() const {
  if (!code_live_)
    throw MemoryBindingError(
        "Borrowed JIT code has retired with its SNode tree");
}

void AotModule::retire_borrowed_code() {
  if (!code_live_)
    return;
  runtime_->retire_prepared_module(this);
  runtime_->invalidate_module_entries(this);
  code_live_ = false;
}

// -----------------------------------------------------------------------------

uint32_t ti_get_version() {
  return TI_C_API_VERSION;
}

void ti_get_available_archs(uint32_t *arch_count, TiArch *archs) {
  if (arch_count == nullptr) {
    return;
  }

  thread_local std::vector<TiArch> AVAILABLE_ARCHS{};
  if (AVAILABLE_ARCHS.empty()) {
    if (is_vulkan_available()) {
      AVAILABLE_ARCHS.emplace_back(TI_ARCH_VULKAN);
    }
    if (is_metal_available()) {
      AVAILABLE_ARCHS.emplace_back(TI_ARCH_METAL);
    }
    if (is_cuda_available()) {
      AVAILABLE_ARCHS.emplace_back(TI_ARCH_CUDA);
    }
    if (is_x64_available()) {
      AVAILABLE_ARCHS.emplace_back(TI_ARCH_X64);
    }
    if (is_arm64_available()) {
      AVAILABLE_ARCHS.emplace_back(TI_ARCH_ARM64);
    }
    if (is_opengl_available()) {
      AVAILABLE_ARCHS.emplace_back(TI_ARCH_OPENGL);
    }
  }

  size_t n = std::min((size_t)*arch_count, AVAILABLE_ARCHS.size());
  *arch_count = (uint32_t)AVAILABLE_ARCHS.size();
  if (archs != nullptr) {
    for (size_t i = 0; i < n; ++i) {
      archs[i] = AVAILABLE_ARCHS.at(i);
    }
  }
}

TiError ti_get_last_error(uint64_t *message_size, char *message) {
  TiError out = TI_ERROR_INVALID_STATE;
  TI_CAPI_TRY_CATCH_BEGIN();
  out = thread_error_cache.error;

  // Emit message only if the output buffer is property provided.
  if (message_size == nullptr) {
    return out;
  }
  size_t buffer_size = *message_size;
  *message_size = thread_error_cache.message.size() + 1;

  if (buffer_size > 0 && message != nullptr) {
    // -1 for the byte of `\0`.
    size_t n = std::min(thread_error_cache.message.size(), buffer_size - 1);
    std::memcpy(message, thread_error_cache.message.data(), n);
    message[n] = '\0';
  }
  TI_CAPI_TRY_CATCH_END();
  return out;
}
// C-API errors MUST be set via this interface. No matter from internal or
// external procedures.
void ti_set_last_error(TiError error, const char *message) {
  TI_CAPI_TRY_CATCH_BEGIN();
  if (error < TI_ERROR_SUCCESS) {
    TI_WARN("C-API error: ({}) {}", describe_error(error), message);
    if (message != nullptr) {
      thread_error_cache.message = message;
    } else {
      thread_error_cache.message.clear();
    }
    thread_error_cache.error = error;
  } else {
    thread_error_cache.error = TI_ERROR_SUCCESS;
    thread_error_cache.message.clear();
  }
  TI_CAPI_TRY_CATCH_END();
}

TiRuntime ti_create_runtime(TiArch arch, uint32_t device_index) {
  TiRuntime out = TI_NULL_HANDLE;
  TI_CAPI_TRY_CATCH_BEGIN();
  // TI_INFO("Taichi Runtime C-API version is: {}", TI_C_API_VERSION);
  switch (arch) {
#ifdef TI_WITH_VULKAN
    case TI_ARCH_VULKAN: {
      auto param = make_vulkan_runtime_creator_params();
      if (device_index != UINT32_MAX) {
        param.device_index = device_index;
      }
      param.enable_validation_layer = is_ci();
      auto *vulkan_runtime = new VulkanRuntimeOwned(std::move(param));
      out = (TiRuntime)(static_cast<Runtime *>(vulkan_runtime));
      break;
    }
#endif  // TI_WITH_VULKAN
#ifdef TI_WITH_OPENGL
    case TI_ARCH_OPENGL: {
      TI_CAPI_NOT_SUPPORTED_IF_RV(device_index != 0);
      out = (TiRuntime)(static_cast<Runtime *>(new OpenglRuntime));
      break;
    }
#endif  // TI_WITH_OPENGL
#ifdef TI_WITH_LLVM
    case TI_ARCH_X64: {
      TI_CAPI_NOT_SUPPORTED_IF_RV(device_index != 0);
      out = (TiRuntime)(static_cast<Runtime *>(
          new capi::LlvmRuntime(taichi::Arch::x64)));
      break;
    }
    case TI_ARCH_ARM64: {
      TI_CAPI_NOT_SUPPORTED_IF_RV(device_index != 0);
      out = (TiRuntime)(static_cast<Runtime *>(
          new capi::LlvmRuntime(taichi::Arch::arm64)));
      break;
    }
    case TI_ARCH_CUDA: {
      TI_CAPI_NOT_SUPPORTED_IF_RV(device_index != 0);
      out = (TiRuntime)(static_cast<Runtime *>(
          new capi::LlvmRuntime(taichi::Arch::cuda)));
      break;
    }
#endif  // TI_WITH_LLVM
#ifdef TI_WITH_METAL
    case TI_ARCH_METAL: {
      TI_CAPI_NOT_SUPPORTED_IF_RV(device_index != 0);
      out = (TiRuntime)(static_cast<Runtime *>(new capi::MetalRuntime()));
      break;
    }
#endif  // TI_WITH_METAL
    default: {
      TI_CAPI_NOT_SUPPORTED(arch);
      return TI_NULL_HANDLE;
    }
  }
  TI_CAPI_TRY_CATCH_END();
  return out;
}
void ti_destroy_runtime(TiRuntime runtime) {
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL(runtime);
  ((Runtime *)runtime)->retire_execution_domains();
  ((Runtime *)runtime)->clear_prepared();
  ((Runtime *)runtime)->clear_native_resources();
  ((Runtime *)runtime)->clear_submission_completions();
  ((Runtime *)runtime)->retire_dense_groups();
  auto &owner = *reinterpret_cast<Runtime *>(runtime);
  owner.complete_images_on_close();
  delete (Runtime *)runtime;
  TI_CAPI_TRY_CATCH_END();
}

void ti_set_runtime_capabilities_ext(
    TiRuntime runtime,
    uint32_t capability_count,
    const TiCapabilityLevelInfo *capabilities) {
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL(runtime);

  Runtime *runtime2 = (Runtime *)runtime;
  taichi::lang::DeviceCapabilityConfig devcaps;
  if (capability_count && !capabilities) {
    ti_set_last_error(TI_ERROR_ARGUMENT_NULL, "capabilities");
    return;
  }
  for (uint32_t i = 0; i < capability_count; ++i) {
    const auto &cap_level_info = capabilities[i];
    switch (cap_level_info.capability) {
#define PER_CAPABILITY(public_name, internal_name)             \
  case TI_CAPABILITY_##public_name:                            \
    devcaps.set(taichi::lang::DeviceCapability::internal_name, \
                cap_level_info.level);                         \
    break;
#include "device_capability.inc.h"
#undef PER_CAPABILITY
      default:
        ti_set_last_error(TI_ERROR_ARGUMENT_OUT_OF_RANGE,
                          "Unknown public device capability");
        return;
    }
  }
  runtime2->get().set_caps(std::move(devcaps));

  TI_CAPI_TRY_CATCH_END();
}

void ti_get_runtime_capabilities(TiRuntime runtime,
                                 uint32_t *capability_count,
                                 TiCapabilityLevelInfo *capabilities) {
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL(runtime);

  Runtime *runtime2 = (Runtime *)runtime;
  const taichi::lang::DeviceCapabilityConfig &devcaps =
      runtime2->get().get_caps();

  if (capability_count == nullptr) {
    return;
  }

  uint32_t count = 0;
  for (const auto &entry : devcaps.to_inner()) {
    TiCapability capability;
    switch (entry.first) {
#define PER_CAPABILITY(public_name, internal_name)    \
  case taichi::lang::DeviceCapability::internal_name: \
    capability = TI_CAPABILITY_##public_name;         \
    break;
#include "device_capability.inc.h"
#undef PER_CAPABILITY
      default:
        continue;  // Internal-only capabilities have no public ABI entry.
    }
    if (capabilities != nullptr && count < *capability_count)
      capabilities[count] = {capability, entry.second};
    ++count;
  }

  *capability_count = count;

  TI_CAPI_TRY_CATCH_END();
}

void ti_get_runtime_fault_snapshot_ext(TiRuntime runtime,
                                       uint64_t *size,
                                       char *json) {
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL(runtime);
  TI_CAPI_ARGUMENT_NULL(size);
  using namespace liong::json;
  auto &owner = *reinterpret_cast<Runtime *>(runtime);
  std::lock_guard<std::recursive_mutex> lock(owner.submission_mutex());
  const auto snapshot = owner.runtime_fault_domain()->snapshot();
  JsonValue first;
  if (snapshot.first_fault) {
    const auto &fault = *snapshot.first_fault;
    first = JsonValue(JsonObject{
        {"backend", JsonValue(taichi::arch_name(fault.backend))},
        {"backend_code", JsonValue(fault.backend_code)},
        {"sequence", JsonValue(fault.submission_sequence)},
        {"operation", JsonValue(fault.operation)},
        {"message", JsonValue(fault.message)}});
  }
  const auto text = print(JsonValue(JsonObject{
      {"schema_version", JsonValue(1)},
      {"state", JsonValue(taichi::lang::runtime_lifecycle_state_name(snapshot.state))},
      {"first_fatal_faults", JsonValue(snapshot.first_fault ? 1 : 0)},
      {"rejected_submissions", JsonValue(snapshot.rejected_submissions)},
      {"first_fault", std::move(first)}}));
  const auto capacity = *size;
  *size = text.size() + 1;
  if (json && capacity >= *size)
    std::memcpy(json, text.c_str(), *size);
  TI_CAPI_TRY_CATCH_END();
}

TiMemory ti_allocate_memory(TiRuntime runtime,
                            const TiMemoryAllocateInfo *create_info) {
  TiMemory out = TI_NULL_HANDLE;
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL_RV(runtime);
  TI_CAPI_ARGUMENT_NULL_RV(create_info);

  const bool local_tensor = create_info->usage & TI_MEMORY_USAGE_LOCAL_TENSOR_EXT_BIT;
  if (local_tensor && (create_info->usage !=
          (TI_MEMORY_USAGE_STORAGE_BIT | TI_MEMORY_USAGE_LOCAL_TENSOR_EXT_BIT) ||
          create_info->export_sharing)) {
    ti_set_last_error(TI_ERROR_INVALID_ARGUMENT, "Local tensor scratch requires private storage");
    return TI_NULL_HANDLE;
  }
  taichi::lang::AllocUsage usage{};
  if (create_info->usage & TI_MEMORY_USAGE_STORAGE_BIT) {
    usage = usage | taichi::lang::AllocUsage::Storage;
  }
  if (create_info->usage & TI_MEMORY_USAGE_UNIFORM_BIT) {
    usage = usage | taichi::lang::AllocUsage::Uniform;
  }
  if (create_info->usage & TI_MEMORY_USAGE_VERTEX_BIT) {
    usage = usage | taichi::lang::AllocUsage::Vertex;
  }
  if (create_info->usage & TI_MEMORY_USAGE_INDEX_BIT) {
    usage = usage | taichi::lang::AllocUsage::Index;
  }
  if (create_info->usage & TI_MEMORY_USAGE_INDIRECT_BIT) {
    usage = usage | taichi::lang::AllocUsage::Indirect;
  }

  taichi::lang::Device::AllocParams params{};
  params.size = create_info->size;
  params.host_write = create_info->host_write;
  params.host_read = create_info->host_read;
  params.export_sharing = create_info->export_sharing;
  params.usage = usage;

  try {
    out = ((Runtime *)runtime)->allocate_memory(params);
    if (local_tensor && out)
      reinterpret_cast<Runtime *>(runtime)->mark_local_tensor_workspace(out);
  } catch (const std::bad_alloc &e) {
    const auto message =
        fmt::format("Allocating {} bytes for {}: {}", params.size,
                    taichi::arch_name(((Runtime *)runtime)->arch), e.what());
    ti_set_last_error(TI_ERROR_OUT_OF_MEMORY, message.c_str());
    return TI_NULL_HANDLE;
  }
  TI_CAPI_TRY_CATCH_END();
  return out;
}

void ti_free_memory(TiRuntime runtime, TiMemory devmem) {
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL(runtime);
  TI_CAPI_ARGUMENT_NULL(devmem);

  Runtime *runtime2 = (Runtime *)runtime;
  runtime2->free_memory(devmem);
  TI_CAPI_TRY_CATCH_END();
}

namespace {
void check_transfer_result(taichi::lang::RhiResult result,
                           const std::exception_ptr &cause = {}) {
  using taichi::lang::RhiResult;
  if (result == RhiResult::success)
    return;
  const auto code = rhi_error_code(result);
  const char *fallback;
  switch (result) {
    case RhiResult::out_of_memory:
      fallback = "Host transfer allocation failed";
      break;
    case RhiResult::not_supported:
      fallback = "Host transfer is not supported";
      break;
    case RhiResult::invalid_usage:
      fallback = "Invalid host transfer";
      break;
    default:
      fallback = "Host transfer failed";
  }
  if (cause) {
    try {
      std::rethrow_exception(cause);
    } catch (const std::exception &failure) {
      ti_set_last_error(code, failure.what());
      return;
    } catch (...) {
      // Retain the status of a non-standard backend error at the C boundary.
    }
  }
  ti_set_last_error(code, fallback);
}

taichi::lang::RhiResult check_transfer_result(
    const taichi::lang::HostTransferResult &transfer) {
  check_transfer_result(transfer.status, transfer.cause);
  return transfer.status;
}
}  // namespace

void *ti_map_memory(TiRuntime runtime, TiMemory devmem) {
  void *out = nullptr;
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL_RV(runtime);
  TI_CAPI_ARGUMENT_NULL_RV(devmem);

  Runtime *runtime2 = (Runtime *)runtime;
  const auto memory = runtime2->get_memory(devmem);
  if (memory.dense_layout)
    throw MemoryBindingError("Strided ndarray storage requires logical ndarray transfers");
  check_transfer_result(map_memory(runtime2->get(), memory.allocation, &out));
  if (out)
    out = static_cast<char *>(out) + memory.byte_offset;
  TI_CAPI_TRY_CATCH_END();
  return out;
}
void ti_unmap_memory(TiRuntime runtime, TiMemory devmem) {
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL(runtime);
  TI_CAPI_ARGUMENT_NULL(devmem);

  Runtime *runtime2 = (Runtime *)runtime;
  try {
    runtime2->get().unmap(devmem2devalloc(*runtime2, devmem));
  } catch (const std::invalid_argument &error) {
    ti_set_last_error(TI_ERROR_INVALID_ARGUMENT, error.what());
  }
  TI_CAPI_TRY_CATCH_END();
}

TiImage Runtime::register_image(ImageRecord record) {
  const auto allocation = record.allocation;
  if (allocation.device != &get())
    throw MemoryBindingError("Foreign image allocation");
  try {
    record.generation = new_handle_token();
    const auto handle = reinterpret_cast<TiImage>(record.generation);
    if (!image_slots_.try_emplace(allocation.alloc_id, record.generation).second)
      throw MemoryBindingError("Duplicate image allocation");
    images_.emplace(handle, record);
    return handle;
  } catch (const MemoryBindingError &) {
    throw;
  } catch (...) {
    image_slots_.erase(allocation.alloc_id);
    untrack_image(allocation);
    static_cast<taichi::lang::GraphicsDevice &>(get()).destroy_image(allocation);
    throw;
  }
}

Runtime::ImageRecord &Runtime::resolve_image(TiImage image) {
  auto found = images_.find(image);
  if (found == images_.end() || !found->second.live ||
      found->second.generation != reinterpret_cast<uintptr_t>(image))
    throw MemoryBindingError("Invalid or expired image handle for this runtime");
  return found->second;
}

taichi::lang::DeviceAllocation Runtime::bind_image(const TiTexture &texture) {
  auto &record = resolve_image(texture.image);
  const auto &extent = record.extent;
  if (texture.extent.width != extent.width ||
      texture.extent.height != extent.height ||
      texture.extent.depth != extent.depth ||
      texture.extent.array_layer_count != extent.array_layer_count ||
      (record.format != TI_FORMAT_UNKNOWN && texture.format != record.format))
    throw MemoryBindingError("Texture descriptor does not match image");
  record.pending = true;
  return record.allocation;
}

void Runtime::release_image(ImageRecord &record) {
  const auto allocation = record.allocation;
  auto slot = image_slots_.find(allocation.alloc_id);
  if (allocation.device != &get() || slot == image_slots_.end() ||
      slot->second != record.generation)
    throw MemoryBindingError("Image pool generation mismatch");
  // Imported RHI wrappers own the view only. The external image is borrowed.
  untrack_image(allocation);
  static_cast<taichi::lang::GraphicsDevice &>(get()).destroy_image(allocation);
  image_slots_.erase(slot);
}

void Runtime::free_image(TiImage image) {
  std::lock_guard<std::recursive_mutex> lock(submission_mutex());
  auto &record = resolve_image(image);
  record.live = false;
  if (!prepared_) {
    if (!record.pending) {
      release_image(record);
      images_.erase(image);
    }
    return;
  }
  retire_prepared_image(image);
  auto found = images_.find(image);
  if (found != images_.end() && !found->second.pending) {
    release_image(found->second);
    images_.erase(image);
  }
}

void Runtime::complete_images_on_close() {
  std::lock_guard<std::recursive_mutex> lock(submission_mutex());
  if (!images_.empty()) {
    wait();
    complete_images(true);
  }
}

void Runtime::complete_images(bool all) {
  for (auto it = images_.begin(); it != images_.end();) {
    if (all || !it->second.live) {
      release_image(it->second);
      it = images_.erase(it);
    } else {
      it->second.pending = false;
      ++it;
    }
  }
}

TiImage ti_allocate_image(TiRuntime runtime,
                          const TiImageAllocateInfo *allocate_info) {
  TiImage out = TI_NULL_HANDLE;
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL_RV(runtime);
  TI_CAPI_ARGUMENT_NULL_RV(allocate_info);

  const auto &extent = allocate_info->extent;
  TI_CAPI_INVALID_ARGUMENT_RV(!extent.width || !extent.height || !extent.depth ||
                              !extent.array_layer_count || !allocate_info->mip_level_count);
  const auto max_extent = std::max({extent.width, extent.height, extent.depth});
  TI_CAPI_INVALID_ARGUMENT_RV(allocate_info->mip_level_count > 32 ||
                              !(max_extent >> (allocate_info->mip_level_count - 1)));
  TI_CAPI_INVALID_ARGUMENT_RV(allocate_info->format == TI_FORMAT_UNKNOWN ||
      (allocate_info->dimension == TI_IMAGE_DIMENSION_1D && extent.height != 1) ||
      (allocate_info->dimension != TI_IMAGE_DIMENSION_3D && extent.depth != 1));
  TI_CAPI_NOT_SUPPORTED_IF_RV(allocate_info->extent.array_layer_count > 1);

  taichi::lang::ImageAllocUsage usage{};
  if (allocate_info->usage & TI_IMAGE_USAGE_STORAGE_BIT) {
    usage = usage | taichi::lang::ImageAllocUsage::Storage;
  }
  if (allocate_info->usage & TI_IMAGE_USAGE_SAMPLED_BIT) {
    usage = usage | taichi::lang::ImageAllocUsage::Sampled;
  }
  if (allocate_info->usage & TI_IMAGE_USAGE_ATTACHMENT_BIT) {
    usage = usage | taichi::lang::ImageAllocUsage::Attachment;
  }

  switch ((taichi::lang::ImageDimension)allocate_info->dimension) {
#define PER_IMAGE_DIMENSION(x) case taichi::lang::ImageDimension::x:
#include "taichi/inc/rhi_constants.inc.h"
#undef PER_IMAGE_DIMENSION
    break;
    default: {
      ti_set_last_error(TI_ERROR_ARGUMENT_OUT_OF_RANGE,
                        "allocate_info->dimension");
      return TI_NULL_HANDLE;
    }
  }

  switch ((taichi::lang::BufferFormat)allocate_info->format) {
#define PER_BUFFER_FORMAT(x) case taichi::lang::BufferFormat::x:
#include "taichi/inc/rhi_constants.inc.h"
#undef PER_BUFFER_FORMAT
    break;
    default: {
      ti_set_last_error(TI_ERROR_ARGUMENT_OUT_OF_RANGE,
                        "allocate_info->format");
      return TI_NULL_HANDLE;
    }
  }

  taichi::lang::ImageParams params{};
  TI_CAPI_NOT_SUPPORTED_IF_RV(allocate_info->dimension > TI_IMAGE_DIMENSION_3D);
  params.mip_levels = allocate_info->mip_level_count;
  params.x = allocate_info->extent.width;
  params.y = allocate_info->extent.height;
  params.z = allocate_info->extent.depth;
  params.dimension = (taichi::lang::ImageDimension)allocate_info->dimension;
  params.format = (taichi::lang::BufferFormat)allocate_info->format;
  params.export_sharing = false;
  params.usage = usage;

  auto *runtime2 = reinterpret_cast<Runtime *>(runtime);
  std::lock_guard<std::recursive_mutex> lock(runtime2->submission_mutex());
  out = runtime2->allocate_image(params);
  TI_CAPI_TRY_CATCH_END();
  return out;
}
void ti_free_image(TiRuntime runtime, TiImage image) {
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL(runtime);
  TI_CAPI_ARGUMENT_NULL(image);

  ((Runtime *)runtime)->free_image(image);
  TI_CAPI_TRY_CATCH_END();
}

TiSampler ti_create_sampler(TiRuntime runtime,
                            const TiSamplerCreateInfo *create_info) {
  TiSampler out = TI_NULL_HANDLE;
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_NOT_SUPPORTED(ti_create_sampler);
  TI_CAPI_TRY_CATCH_END();
  return out;
}
void ti_destroy_sampler(TiRuntime runtime, TiSampler sampler) {
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_NOT_SUPPORTED(ti_destroy_sampler);
  TI_CAPI_TRY_CATCH_END();
}

namespace {
taichi::lang::DevicePtr resolve_memory_slice(Runtime &runtime,
                                             const TiMemorySlice &slice) {
  const auto allocation = runtime.get_memory(slice.memory);
  if (allocation.dense_layout)
    throw MemoryBindingError("Strided ndarray storage requires logical ndarray transfers");
  if (slice.offset > allocation.size ||
      slice.size > allocation.size - slice.offset ||
      slice.size > std::numeric_limits<size_t>::max()) {
    throw MemoryBindingError("Memory slice exceeds its allocation capacity");
  }
  return allocation.allocation.get_ptr(allocation.byte_offset + slice.offset);
}

// Merge small adjacent CUDA transfers only within one allocation. Disjoint
// handles alone do not prove disjoint writes (including imported aliases).
// If ranges overlap, retain the original ordered batch. Host destinations
// are scattered in input order, even when their device ranges are reversed.
std::optional<TiBool> transfer_adjacent(
    Runtime &runtime,
    const std::vector<taichi::lang::DevicePtr> &pointers,
    const std::vector<size_t> &bytes,
    const void **sources,
    void **targets) {
  using namespace taichi::lang;
  // Bound temporary Host storage. Larger transfers already amortize the
  // per-copy overhead and go directly through the same synchronous batch.
  constexpr size_t max_staging = 1024 * 1024;
  size_t total = 0;
  for (auto size : bytes) {
    if (size > max_staging - total)
      return std::nullopt;
    total += size;
  }
  struct Part {
    uint64_t address;
    size_t index;
  };
  std::vector<Part> order;
  order.reserve(bytes.size());
  for (size_t i = 0; i < bytes.size(); ++i) {
    const auto range =
        resolve_native_storage_range(runtime.arch, pointers[i], bytes[i]);
    order.push_back({range.memory_offset, i});
  }
  std::sort(order.begin(), order.end(), [](const Part &a, const Part &b) {
    return a.address < b.address;
  });
  std::vector<DevicePtr> runs;
  std::vector<size_t> lengths;
  std::vector<size_t> offsets(bytes.size());
  size_t cursor = 0;
  uint64_t end = 0;
  for (const auto &[address, i] : order) {
    if (address < end)
      return std::nullopt;
    if (!runs.empty() && address == end &&
        pointers[i].device == runs.back().device &&
        pointers[i].alloc_id == runs.back().alloc_id &&
        pointers[i].offset == runs.back().offset + lengths.back()) {
      lengths.back() += bytes[i];
    } else {
      runs.push_back(pointers[i]);
      lengths.push_back(bytes[i]);
    }
    offsets[i] = cursor;
    cursor += bytes[i];
    end = address + bytes[i];  // Overflow checked by range resolution.
  }
  if (runs.size() == bytes.size())
    return std::nullopt;

  std::vector<char> staging(total);
  std::vector<const void *> inputs;
  std::vector<void *> outputs;
  cursor = 0;
  for (auto length : lengths) {
    if (sources)
      inputs.push_back(staging.data() + cursor);
    else
      outputs.push_back(staging.data() + cursor);
    cursor += length;
  }
  const auto count = static_cast<int>(runs.size());
  if (sources) {
    for (size_t i = 0; i < bytes.size(); ++i)
      std::memcpy(staging.data() + offsets[i], sources[i], bytes[i]);
    const auto status = check_transfer_result(upload_data(
        runtime.get(), runs.data(), inputs.data(), lengths.data(), count));
    return status == RhiResult::success ? TI_TRUE : TI_FALSE;
  }
  if (check_transfer_result(readback_data(runtime.get(), runs.data(),
                                          outputs.data(), lengths.data(),
                                          count)) != RhiResult::success)
    return TI_FALSE;
  for (size_t i = 0; i < bytes.size(); ++i)
    std::memcpy(targets[i], staging.data() + offsets[i], bytes[i]);
  return TI_TRUE;
}

TiBool try_transfer_ndarrays(TiRuntime handle,
                             uint32_t count,
                             const TiNdArray *arrays,
                             const void **sources,
                             void **targets,
                             const uint64_t *sizes) {
  using namespace taichi::lang;
  TI_CAPI_TRY_CATCH_BEGIN();
  if (!handle || !arrays || (!sources && !targets) || !sizes || !count ||
      count > std::numeric_limits<int>::max())
    throw MemoryBindingError("Invalid Host ndarray transfer batch");
  auto &runtime = *reinterpret_cast<Runtime *>(handle);
  if (runtime.arch != taichi::Arch::cuda)
    return TI_FALSE;
  std::lock_guard<std::recursive_mutex> lock(runtime.submission_mutex());
  std::vector<DevicePtr> pointers;
  std::vector<size_t> bytes;
  pointers.reserve(count);
  bytes.reserve(count);
  // Validate all descriptors against their current owners before any IO.
  // Resolve each member offset, never widen a transfer to its parent root.
  for (uint32_t i = 0; i < count; ++i) {
    if (capi::validated_ndarray_bytes(runtime, arrays[i]) != sizes[i] ||
        sizes[i] > std::numeric_limits<size_t>::max())
      throw MemoryBindingError("Host ndarray transfer size differs from its logical shape");
    const auto memory = runtime.get_memory(arrays[i].memory);
    if (!sizes[i] || memory.dense_layout)
      return TI_FALSE;
    if (!(sources ? sources[i] : targets[i]))
      throw MemoryBindingError("Host ndarray transfer requires a buffer");
    pointers.push_back(memory.allocation.get_ptr(memory.byte_offset));
    bytes.push_back(static_cast<size_t>(sizes[i]));
  }
  runtime.wait();
  if (auto result = transfer_adjacent(runtime, pointers, bytes, sources, targets))
    return *result;  // Never retry a device error.
  const auto status = check_transfer_result(
      sources ? upload_data(runtime.get(), pointers.data(), sources, bytes.data(),
                            static_cast<int>(count))
              : readback_data(runtime.get(), pointers.data(), targets,
                              bytes.data(), static_cast<int>(count)));
  return status == RhiResult::success ? TI_TRUE : TI_FALSE;
  TI_CAPI_TRY_CATCH_END();
  return TI_FALSE;
}

void transfer_ndarray(Runtime &runtime, const TiNdArray &array, void *host,
                      uint64_t size, bool upload) {
  using namespace taichi::lang;
  std::lock_guard<std::recursive_mutex> lock(runtime.submission_mutex());
  if (capi::validated_ndarray_bytes(runtime, array) != size)
    throw MemoryBindingError("Host ndarray transfer size differs from its logical shape");
  if (!size)
    return;
  if (!host)
    throw MemoryBindingError("Host ndarray transfer requires a buffer");
  const auto memory = runtime.get_memory(array.memory);
  runtime.wait();
  if (!memory.dense_layout) {
    auto pointer = memory.allocation.get_ptr(memory.byte_offset);
    size_t bytes = size;
    if (upload) {
      const void *source = host;
      check_transfer_result(
          upload_data(runtime.get(), &pointer, &source, &bytes));
    } else {
      check_transfer_result(
          readback_data(runtime.get(), &pointer, &host, &bytes));
    }
    return;
  }
  const auto analysis = storage::analyze_dense_storage_layout(*memory.dense_layout);
  if (analysis && analysis.properties.compact_contiguous &&
      analysis.properties.element_contiguous &&
      !analysis.properties.has_negative_stride &&
      !analysis.properties.single_record_stride_compatible &&
      (taichi::arch_is_cpu(runtime.arch) || runtime.arch == taichi::Arch::cuda ||
       runtime.arch == taichi::Arch::vulkan)) {
    // Ordered Dense axes are physically packed but logically permuted. Pack
    // once on the Host and perform one bulk transfer at this cold boundary,
    // rather than issuing one driver copy per logical element. Never use this
    // path for a view with holes: neighboring record members must stay intact.
    const auto width = capi::ndarray_storage_layout(array).element_bytes;
    const auto count = analysis.properties.item_count;
    const auto &view = *memory.dense_layout;
    std::vector<char> packed(size);
    auto *buffer = static_cast<char *>(host);
    auto reorder = [&] {
      for (uint64_t item = 0; item < count; ++item) {
        uint64_t index = item, offset = 0;
        for (std::size_t axis = view.index_shape.size(); axis-- > 0;) {
          offset += (index % view.index_shape[axis]) * view.index_strides_bytes[axis];
          index /= view.index_shape[axis];
        }
        if (upload)
          std::memcpy(packed.data() + offset, buffer + item * width, width);
        else
          std::memcpy(buffer + item * width, packed.data() + offset, width);
      }
    };
    if (upload)
      reorder();
    auto pointer = memory.allocation.get_ptr(memory.byte_offset);
    size_t bytes = size;
    RhiResult status;
    if (upload) {
      const void *source = packed.data();
      status = check_transfer_result(
          upload_data(runtime.get(), &pointer, &source, &bytes));
    } else {
      void *destination = packed.data();
      status = check_transfer_result(
          readback_data(runtime.get(), &pointer, &destination, &bytes));
    }
    if (!upload && status == RhiResult::success)
      reorder();
    return;
  }
  // Scalarized tensor axes retain the same physical records but move their
  // components into index_shape. Coalesce only proven contiguous suffix axes
  // for the existing bulk record transfers; never copy neighboring padding.
  auto records = *memory.dense_layout;
  uint64_t width = capi::ndarray_storage_layout(array).element_bytes;
  while (!records.index_shape.empty()) {
    const auto extent = records.index_shape.back();
    if (extent != 1 && records.index_strides_bytes.back() != width)
      break;
    records.element_shape.insert(records.element_shape.begin(), extent);
    records.element_strides_bytes.insert(records.element_strides_bytes.begin(), width);
    records.index_shape.pop_back();
    records.index_strides_bytes.pop_back();
    width *= extent;  // The validated logical byte product already bounds this.
  }
  const auto record_analysis = storage::analyze_dense_storage_layout(records);
  if (!record_analysis || !record_analysis.properties.single_record_stride_compatible ||
      record_analysis.properties.record_stride <= 0)
    throw MemoryBindingError("Host ndarray transfer requires a positive uniform record view");
  const auto count = record_analysis.properties.item_count;
  const auto stride = uint64_t(record_analysis.properties.record_stride);
#ifdef TI_WITH_LLVM
  if (taichi::arch_is_cpu(runtime.arch)) {
    auto &device = static_cast<cpu::CpuDevice &>(runtime.get());
    auto *data = static_cast<char *>(device.get_alloc_info(memory.allocation).ptr) + memory.byte_offset;
    auto *buffer = static_cast<char *>(host);
    for (uint64_t i = 0; i < count; ++i)
      if (upload)
        std::memcpy(data + i * stride, buffer + i * width, width);
      else
        std::memcpy(buffer + i * width, data + i * stride, width);
    return;
  }
#endif
#ifdef TI_WITH_CUDA
  if (runtime.arch == taichi::Arch::cuda) {
    auto &device = static_cast<cuda::CudaDevice &>(runtime.get());
    auto *address = static_cast<char *>(device.get_alloc_info(memory.allocation).ptr) + memory.byte_offset;
    CUDA_MEMCPY3D copy{};
    copy.srcMemoryType = upload ? ::CU_MEMORYTYPE_HOST : ::CU_MEMORYTYPE_DEVICE;
    copy.dstMemoryType = upload ? ::CU_MEMORYTYPE_DEVICE : ::CU_MEMORYTYPE_HOST;
    copy.srcHost = upload ? host : nullptr;
    copy.dstHost = upload ? nullptr : host;
    copy.srcDevice = upload ? 0 : address;
    copy.dstDevice = upload ? address : 0;
    copy.srcPitch = upload ? width : stride;
    copy.dstPitch = upload ? stride : width;
    copy.srcHeight = copy.dstHeight = count;
    copy.WidthInBytes = width;
    copy.Height = count;
    copy.Depth = 1;
    auto guard = CUDAContext::get_instance().get_guard();
    CUDADriver::get_instance().memcpy_3d(&copy);
    return;
  }
#endif
  if (runtime.arch == taichi::Arch::vulkan) {
    // One packed staging allocation and one cold submission. Copy only the
    // member's bytes, never read/modify/write neighboring fields. The normal
    // portable buffer-copy contract requires four-byte aligned regions.
    if (memory.byte_offset % 4 || stride % 4 || width % 4)
      throw MemoryBindingError("Vulkan strided transfers require four-byte aligned regions");
    auto [staging, allocation_status] = runtime.get().allocate_memory_unique(
        {size, upload, !upload, false, upload ? AllocUsage::Upload : AllocUsage::None});
    if (allocation_status != RhiResult::success) {
      check_transfer_result(allocation_status);
      return;
    }
    void *mapped = nullptr;
    if (upload) {
      const auto result =
          check_transfer_result(map_memory(runtime.get(), *staging, &mapped));
      if (result != RhiResult::success) {
        return;
      }
      std::memcpy(mapped, host, size);
      runtime.get().unmap(*staging);
    }
    auto *stream = runtime.get().get_compute_stream();
    auto [commands, status] = stream->new_command_list_unique();
    if (status != RhiResult::success) {
      check_transfer_result(status);
      return;
    }
    for (uint64_t i = 0; i < count; ++i) {
      const auto packed = staging->get_ptr(i * width);
      const auto record = memory.allocation.get_ptr(memory.byte_offset + i * stride);
      commands->buffer_copy(upload ? record : packed, upload ? packed : record, width);
    }
    stream->submit_synced(commands.get());
    if (!upload) {
      const auto result =
          check_transfer_result(map_memory(runtime.get(), *staging, &mapped));
      if (result != RhiResult::success) {
        return;
      }
      std::memcpy(host, mapped, size);
      runtime.get().unmap(*staging);
    }
    return;
  }
  throw MemoryBindingError("Strided ndarray transfers require CPU/CUDA/Vulkan");
}
void transfer_ndarray_element(Runtime &runtime, const TiNdArray &array,
                              const TiNdShape &index, void *host,
                              uint64_t size, bool upload) {
  using namespace taichi::lang;
  std::lock_guard<std::recursive_mutex> lock(runtime.submission_mutex());
  capi::validated_ndarray_bytes(runtime, array);
  const auto logical = capi::ndarray_storage_layout(array);
  if (size != logical.element_bytes || !host)
    throw MemoryBindingError("Host element transfer requires exactly one element");
  if (index.dim_count != array.shape.dim_count)
    throw MemoryBindingError("Host element index rank differs from the array");
  const auto memory = runtime.get_memory(array.memory);
  uint64_t offset = 0;
  uint64_t stride = logical.element_bytes;
  for (uint32_t axis = array.shape.dim_count; axis-- > 0;) {
    if (index.dims[axis] >= array.shape.dims[axis])
      throw MemoryBindingError("Host element index is out of bounds");
    offset += index.dims[axis] * (memory.dense_layout
        ? memory.dense_layout->index_strides_bytes[axis] : stride);
    stride *= array.shape.dims[axis];
  }
  const auto *layout = memory.dense_layout.get();
  // Validation above proves the full affine mapping stays within the retained
  // storage window. A tensor may have strided lanes (e.g. SOA); copy those lanes
  // directly instead of reading/modifying the owning record or entire array.
  const bool contiguous = !layout || storage::analyze_dense_storage_layout(*layout)
                                         .properties.element_contiguous;
  const auto width = contiguous ? size : logical.alignment;
  const auto count = size / width;
  if (count > std::numeric_limits<int>::max())
    throw MemoryBindingError("Host element lanes exceed the transfer ABI");
  std::vector<DevicePtr> pointers;
  std::vector<size_t> sizes(count, width);
  std::vector<const void *> sources;
  std::vector<void *> targets;
  for (uint64_t lane = 0; lane < count; ++lane) {
    uint64_t element_offset = 0, remaining = lane;
    if (!contiguous) {
      for (uint32_t axis = array.elem_shape.dim_count; axis-- > 0;) {
        element_offset += (remaining % array.elem_shape.dims[axis]) *
                          layout->element_strides_bytes[axis];
        remaining /= array.elem_shape.dims[axis];
      }
    }
    pointers.push_back(memory.allocation.get_ptr(
        memory.byte_offset + (layout ? layout->byte_offset : 0) + offset + element_offset));
    sources.push_back(static_cast<char *>(host) + lane * width);
    targets.push_back(static_cast<char *>(host) + lane * width);
  }
  runtime.wait();
  check_transfer_result(
      upload ? upload_data(runtime.get(), pointers.data(), sources.data(),
                           sizes.data(), int(count))
             : readback_data(runtime.get(), pointers.data(), targets.data(),
                             sizes.data(), int(count)));
}
}  // namespace

void ti_copy_ndarray_element_from_host_ext(TiRuntime runtime,
    const TiNdArray *array, const TiNdShape *index, const void *source, uint64_t size) {
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL(runtime);
  TI_CAPI_ARGUMENT_NULL(array);
  TI_CAPI_ARGUMENT_NULL(index);
  transfer_ndarray_element(*reinterpret_cast<Runtime *>(runtime), *array, *index,
                           const_cast<void *>(source), size, true);
  TI_CAPI_TRY_CATCH_END();
}

void ti_copy_ndarray_element_to_host_ext(TiRuntime runtime, void *target,
    const TiNdArray *array, const TiNdShape *index, uint64_t size) {
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL(runtime);
  TI_CAPI_ARGUMENT_NULL(array);
  TI_CAPI_ARGUMENT_NULL(index);
  transfer_ndarray_element(*reinterpret_cast<Runtime *>(runtime), *array, *index,
                           target, size, false);
  TI_CAPI_TRY_CATCH_END();
}

TiBool ti_try_copy_ndarrays_from_host_ext(TiRuntime runtime,
                                          uint32_t count,
                                          const TiNdArray *arrays,
                                          const void **sources,
                                          const uint64_t *sizes) {
  return try_transfer_ndarrays(runtime, count, arrays, sources, nullptr, sizes);
}

TiBool ti_try_copy_ndarrays_to_host_ext(TiRuntime runtime,
                                        uint32_t count,
                                        const TiNdArray *arrays,
                                        void **targets,
                                        const uint64_t *sizes) {
  return try_transfer_ndarrays(runtime, count, arrays, nullptr, targets, sizes);
}

void ti_copy_ndarray_from_host_ext(TiRuntime runtime, const TiNdArray *array,
                                   const void *source, uint64_t size) {
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL(runtime);
  TI_CAPI_ARGUMENT_NULL(array);
  transfer_ndarray(*reinterpret_cast<Runtime *>(runtime), *array,
                  const_cast<void *>(source), size, true);
  TI_CAPI_TRY_CATCH_END();
}

void ti_copy_ndarray_to_host_ext(TiRuntime runtime, void *target,
                                 const TiNdArray *array, uint64_t size) {
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL(runtime);
  TI_CAPI_ARGUMENT_NULL(array);
  transfer_ndarray(*reinterpret_cast<Runtime *>(runtime), *array, target, size, false);
  TI_CAPI_TRY_CATCH_END();
}

void ti_copy_memory_from_host_ext(TiRuntime runtime,
                                  const TiMemorySlice *dst_memory,
                                  const void *src) {
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL(runtime);
  TI_CAPI_ARGUMENT_NULL(dst_memory);
  TI_CAPI_ARGUMENT_NULL(dst_memory->memory);
  auto &runtime2 = *reinterpret_cast<Runtime *>(runtime);
  auto dst = resolve_memory_slice(runtime2, *dst_memory);
  if (dst_memory->size == 0)
    return;
  TI_CAPI_ARGUMENT_NULL(src);
  size_t size = dst_memory->size;
  runtime2.wait();
  check_transfer_result(upload_data(runtime2.get(), &dst, &src, &size));
  TI_CAPI_TRY_CATCH_END();
}

void ti_copy_memory_to_host_ext(TiRuntime runtime,
                                void *dst,
                                const TiMemorySlice *src_memory) {
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL(runtime);
  TI_CAPI_ARGUMENT_NULL(src_memory);
  TI_CAPI_ARGUMENT_NULL(src_memory->memory);
  auto &runtime2 = *reinterpret_cast<Runtime *>(runtime);
  auto src = resolve_memory_slice(runtime2, *src_memory);
  if (src_memory->size == 0)
    return;
  TI_CAPI_ARGUMENT_NULL(dst);
  size_t size = src_memory->size;
  runtime2.wait();
  check_transfer_result(readback_data(runtime2.get(), &src, &dst, &size));
  TI_CAPI_TRY_CATCH_END();
}

void ti_copy_memory_device_to_device(TiRuntime runtime,
                                     const TiMemorySlice *dst_memory,
                                     const TiMemorySlice *src_memory) {
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL(runtime);
  TI_CAPI_ARGUMENT_NULL(dst_memory);
  TI_CAPI_ARGUMENT_NULL(dst_memory->memory);
  TI_CAPI_ARGUMENT_NULL(src_memory);
  TI_CAPI_ARGUMENT_NULL(src_memory->memory);
  if (dst_memory->size != src_memory->size) {
    ti_set_last_error(TI_ERROR_INVALID_ARGUMENT,
                      "The size of memory slices are not match");
    return;
  }

  Runtime *runtime2 = (Runtime *)runtime;
  auto dst = resolve_memory_slice(*runtime2, *dst_memory);
  auto src = resolve_memory_slice(*runtime2, *src_memory);
  if (dst_memory->size == 0)
    return;
  if (dst.alloc_id == src.alloc_id &&
      dst.offset < src.offset + src_memory->size &&
      src.offset < dst.offset + dst_memory->size) {
    throw MemoryBindingError("Device memory copy slices must not overlap");
  }
  runtime2->buffer_copy(dst, src, dst_memory->size);
  TI_CAPI_TRY_CATCH_END();
}

void ti_copy_image_device_to_device(TiRuntime runtime,
                                    const TiImageSlice *dst_image,
                                    const TiImageSlice *src_image) {
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL(runtime);
  TI_CAPI_ARGUMENT_NULL(dst_image);
  TI_CAPI_ARGUMENT_NULL(dst_image->image);
  TI_CAPI_ARGUMENT_NULL(src_image);
  TI_CAPI_ARGUMENT_NULL(src_image->image);
  TI_CAPI_INVALID_ARGUMENT(src_image->extent.width != dst_image->extent.width);
  TI_CAPI_INVALID_ARGUMENT(src_image->extent.height !=
                           dst_image->extent.height);
  TI_CAPI_INVALID_ARGUMENT(src_image->extent.depth != dst_image->extent.depth);
  TI_CAPI_INVALID_ARGUMENT(src_image->extent.array_layer_count !=
                           dst_image->extent.array_layer_count);

  Runtime *runtime2 = (Runtime *)runtime;
  std::lock_guard<std::recursive_mutex> lock(runtime2->submission_mutex());
  auto &dst = runtime2->resolve_image(dst_image->image);
  auto &src = runtime2->resolve_image(src_image->image);

  if (!dst.transfer_dst || !src.transfer_src ||
      src.format == TI_FORMAT_UNKNOWN || src.format == TI_FORMAT_DEPTH24STENCIL8 ||
      (runtime2->arch != taichi::Arch::vulkan && runtime2->arch != taichi::Arch::metal)) {
    ti_set_last_error(TI_ERROR_NOT_SUPPORTED, "Unsupported image copy usage or aspect");
    return;
  }
  TI_CAPI_INVALID_ARGUMENT(src.format != dst.format);
  // Whole-image layout tracking cannot represent simultaneous transfer source
  // and destination layouts, including two imported aliases of one image.
  if (src.storage == dst.storage) {
    ti_set_last_error(TI_ERROR_NOT_SUPPORTED, "Same-storage image copy");
    return;
  }
  auto valid = [](const Runtime::ImageRecord &record, const TiImageSlice &slice) {
    const auto level = slice.mip_level;
    if (level >= record.levels || level >= 32)
      return false;
    auto fits = [](uint32_t start, uint32_t count, uint32_t limit) {
      return count && start <= limit && count <= limit - start;
    };
    auto axis = [&](uint32_t start, uint32_t length, uint32_t size) {
      return start <= INT32_MAX && fits(start, length, std::max(1u, size >> level));
    };
    return axis(slice.offset.x, slice.extent.width, record.extent.width) &&
           axis(slice.offset.y, slice.extent.height, record.extent.height) &&
           axis(slice.offset.z, slice.extent.depth, record.extent.depth) &&
           fits(slice.offset.array_layer_offset, slice.extent.array_layer_count,
                record.extent.array_layer_count);
  };
  TI_CAPI_INVALID_ARGUMENT(!valid(src, *src_image) || !valid(dst, *dst_image));

  taichi::lang::ImageCopyParams params{};
  params.source_offset = {int32_t(src_image->offset.x), int32_t(src_image->offset.y),
                          int32_t(src_image->offset.z)};
  params.destination_offset = {int32_t(dst_image->offset.x), int32_t(dst_image->offset.y),
                               int32_t(dst_image->offset.z)};
  params.source_mip_level = src_image->mip_level;
  params.destination_mip_level = dst_image->mip_level;
  params.source_base_layer = src_image->offset.array_layer_offset;
  params.destination_base_layer = dst_image->offset.array_layer_offset;
  params.layer_count = dst_image->extent.array_layer_count;
  params.image_aspect_flag =
      (src.format == TI_FORMAT_DEPTH16 || src.format == TI_FORMAT_DEPTH32F) ? 2u : 1u;
  params.width = dst_image->extent.width;
  params.height = dst_image->extent.height;
  params.depth = dst_image->extent.depth;
  dst.pending = src.pending = true;
  runtime2->copy_image(dst.allocation, src.allocation, params);
  TI_CAPI_TRY_CATCH_END();
}
void ti_track_image_ext(TiRuntime runtime,
                        TiImage image,
                        TiImageLayout layout) {
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL(runtime);
  TI_CAPI_ARGUMENT_NULL(image);

  Runtime *runtime2 = (Runtime *)runtime;
  std::lock_guard<std::recursive_mutex> lock(runtime2->submission_mutex());
  auto image2 = devimg2devalloc(*runtime2, image);
  auto layout2 = (taichi::lang::ImageLayout)layout;

  switch ((taichi::lang::ImageLayout)layout) {
#define PER_IMAGE_LAYOUT(x) case taichi::lang::ImageLayout::x:
#include "taichi/inc/rhi_constants.inc.h"
#undef PER_IMAGE_LAYOUT
    break;
    default: {
      ti_set_last_error(TI_ERROR_ARGUMENT_OUT_OF_RANGE, "layout");
      return;
    }
  }

  runtime2->track_image(image2, layout2);
  TI_CAPI_TRY_CATCH_END();
}
void ti_transition_image(TiRuntime runtime,
                         TiImage texture,
                         TiImageLayout layout) {
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL(runtime);
  TI_CAPI_ARGUMENT_NULL(texture);

  Runtime *runtime2 = (Runtime *)runtime;
  std::lock_guard<std::recursive_mutex> lock(runtime2->submission_mutex());
  auto &record = runtime2->resolve_image(texture);
  auto layout2 = (taichi::lang::ImageLayout)layout;

  switch ((taichi::lang::ImageLayout)layout) {
#define PER_IMAGE_LAYOUT(x) case taichi::lang::ImageLayout::x:
#include "taichi/inc/rhi_constants.inc.h"
#undef PER_IMAGE_LAYOUT
    break;
    default: {
      ti_set_last_error(TI_ERROR_ARGUMENT_OUT_OF_RANGE, "layout");
      return;
    }
  }

  record.pending = true;
  runtime2->transition_image(record.allocation, layout2);
  TI_CAPI_TRY_CATCH_END();
}

TiAotModule ti_load_aot_module(TiRuntime runtime, const char *module_path) {
  TiAotModule out = TI_NULL_HANDLE;
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL_RV(runtime);
  TI_CAPI_ARGUMENT_NULL_RV(module_path);

  // Preserve backend dispatch for LLVM's filesystem-based AOT loader.
  TiAotModule aot_module = ((Runtime *)runtime)->load_aot_module(module_path);

  // The backend records the specific failure (for example an unmet device
  // capability). Do not overwrite it with a generic corrupted-data error.
  out = aot_module;
  TI_CAPI_TRY_CATCH_END();
  return out;
}
TiAotModule ti_create_aot_module(TiRuntime runtime,
                                 const void *tcm,
                                 uint64_t size) {
  TiAotModule out = TI_NULL_HANDLE;
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL_RV(runtime);
  TI_CAPI_ARGUMENT_NULL_RV(tcm);

  auto dir = taichi::io::VirtualDir::from_zip(tcm, size);
  if (dir == TI_NULL_HANDLE) {
    ti_set_last_error(TI_ERROR_CORRUPTED_DATA, "tcm");
    return TI_NULL_HANDLE;
  }

  Error err = ((Runtime *)runtime)->create_aot_module(std::move(dir), out);
  err.set_last_error();

  TI_CAPI_TRY_CATCH_END();
  return out;
}
void ti_destroy_aot_module(TiAotModule aot_module) {
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL(aot_module);

  auto *module = reinterpret_cast<AotModule *>(aot_module);
  std::lock_guard<std::recursive_mutex> lock(
      module->runtime().submission_mutex());
  module->runtime().wait_for_kernel_returns(module);
  module->runtime().retire_prepared_module(module);
  delete module;
  TI_CAPI_TRY_CATCH_END();
}

TiKernel ti_get_aot_module_kernel(TiAotModule aot_module, const char *name) {
  TiKernel out = TI_NULL_HANDLE;
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL_RV(aot_module);
  TI_CAPI_ARGUMENT_NULL_RV(name);

  TiKernel kernel = TI_NULL_HANDLE;
  try {
    kernel = ((AotModule *)aot_module)->get_kernel_handle(name);
  } catch (const taichi::lang::BackendRuntimeError &error) {
    bool device_oom = error.backend() == taichi::Arch::cuda &&
                      error.backend_code() == 2 /* CUDA_ERROR_OUT_OF_MEMORY */;
#ifdef TI_WITH_VULKAN
    device_oom |= error.backend() == taichi::Arch::vulkan &&
                  (error.backend_code() == VK_ERROR_OUT_OF_DEVICE_MEMORY ||
                   error.backend_code() == VK_ERROR_OUT_OF_HOST_MEMORY);
#endif
    const auto reason =
        fmt::format("Loading AOT kernel '{}': {}", name, error.what());
    ti_set_last_error(
        device_oom ? TI_ERROR_OUT_OF_MEMORY : TI_ERROR_INVALID_STATE,
        reason.c_str());
    return TI_NULL_HANDLE;
  } catch (const taichi::lang::aot::ArtifactLoadError &e) {
    ti_set_last_error(TI_ERROR_CORRUPTED_DATA, e.what());
    return TI_NULL_HANDLE;
  }

  if (kernel == nullptr) {
    ti_set_last_error(TI_ERROR_NAME_NOT_FOUND, name);
    return TI_NULL_HANDLE;
  }

  out = kernel;
  TI_CAPI_TRY_CATCH_END();
  return out;
}

TiComputeGraph ti_get_aot_module_compute_graph(TiAotModule aot_module,
                                               const char *name) {
  TiComputeGraph out = TI_NULL_HANDLE;
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL_RV(aot_module);
  TI_CAPI_ARGUMENT_NULL_RV(name);

  TiComputeGraph cgraph = TI_NULL_HANDLE;
  try {
    cgraph = ((AotModule *)aot_module)->get_graph_handle(name);
  } catch (const taichi::lang::aot::ArtifactLoadError &e) {
    ti_set_last_error(TI_ERROR_CORRUPTED_DATA, e.what());
    return TI_NULL_HANDLE;
  }

  if (cgraph == nullptr) {
    ti_set_last_error(TI_ERROR_NAME_NOT_FOUND, name);
    return TI_NULL_HANDLE;
  }

  out = cgraph;
  TI_CAPI_TRY_CATCH_END();
  return out;
}


namespace {
bool gradient_error(const std::string &message) {
  ti_set_last_error(TI_ERROR_INVALID_ARGUMENT, message.c_str());
  return false;
}
}  // namespace

void ti_launch_kernel(TiRuntime runtime,
                      TiKernel kernel,
                      uint32_t arg_count,
                      const TiArgument *args) {
  ti_launch_kernel_with_gradients_ext(runtime, kernel, arg_count, args, 0, nullptr);
}

void ti_launch_kernel_with_gradients_ext(
    TiRuntime runtime, TiKernel kernel, uint32_t arg_count,
    const TiArgument *args, uint32_t gradient_count,
    const TiNdArrayGradientBinding *gradients) {
  TI_CAPI_TRY_CATCH_BEGIN();
  if (gradient_count) TI_CAPI_ARGUMENT_NULL(gradients);
  if (gradient_count > arg_count) {
    gradient_error("Too many gradient bindings");
    return;
  }
  std::vector<TiNdArrayBinding> bindings;
  bindings.reserve(gradient_count);
  for (uint32_t i = 0; i < gradient_count; ++i) {
    bindings.push_back({gradients[i].argument_index, 0, TI_NULL_HANDLE,
                        &gradients[i].gradient});
  }
  ti_launch_kernel_with_bindings_ext(runtime, kernel, arg_count, args,
                                     gradient_count, bindings.data());
  TI_CAPI_TRY_CATCH_END();
}

namespace {
void launch_kernel_result(Runtime &rt,
                          TiKernel kernel,
                          uint32_t arg_count,
                          const TiArgument *args,
                          uint32_t binding_count,
                          const TiNdArrayBinding *bindings,
                          bool copy_result,
                          uint64_t result_size,
                          void *result_data,
                          const std::vector<uint32_t> *constant_args = nullptr) {
  auto bound = capi::bind_kernel_arguments(rt, kernel, arg_count, args,
                                           binding_count, bindings);
  if (!bound)
    return;
  if (copy_result && (result_size != bound->kernel->ret_size ||
                      (result_size && !result_data)))
    throw MemoryBindingError("Return storage must match the compiled buffer size");
  if (constant_args)
    bound->specialize(rt, *constant_args);
  if (!bound->context->result_buffer_size) {
    bound->kernel->launch(*bound->context);
    return;
  }
  const auto &entry = rt.get_kernel(kernel);
  if (entry.pending_return) {
    rt.wait();
    entry.pending_return.reset();
  }
  // Retain before the first submission: even a launch that throws may have
  // queued a device-to-host copy. Successful completion is the only release
  // point; failed waits keep this binding with the existing module owner.
  entry.pending_return = std::move(bound);
  const auto &pending = *entry.pending_return;
  pending.kernel->launch(*pending.context);
  // GFX launch already waits and copies nonempty returns in device_to_host().
  // LLVM launch needs its explicit wait, which also reports kernel assertions.
  if (taichi::arch_uses_llvm(rt.arch))
    rt.wait();
  rt.complete_submission_completions();
  if (copy_result)
    std::memcpy(result_data, pending.context->get_context().result_buffer,
                result_size);
  entry.pending_return.reset();
}
}  // namespace

void ti_launch_kernel_with_bindings_ext(
    TiRuntime runtime, TiKernel kernel, uint32_t arg_count,
    const TiArgument *args, uint32_t binding_count,
    const TiNdArrayBinding *bindings) {
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL(runtime);
  auto &rt = *reinterpret_cast<Runtime *>(runtime);
  std::lock_guard<std::recursive_mutex> lock(rt.submission_mutex());
  launch_kernel_result(rt, kernel, arg_count, args, binding_count, bindings,
                        false, 0, nullptr);
  TI_CAPI_TRY_CATCH_END();
}

void ti_launch_kernel_with_result_ext(
    TiRuntime runtime, TiKernel kernel, uint32_t arg_count,
    const TiArgument *args, uint32_t binding_count,
    const TiNdArrayBinding *bindings, uint64_t result_size, void *result_data) {
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL(runtime);
  auto &rt = *reinterpret_cast<Runtime *>(runtime);
  std::lock_guard<std::recursive_mutex> lock(rt.submission_mutex());
  launch_kernel_result(rt, kernel, arg_count, args, binding_count, bindings,
                        true, result_size, result_data);
  TI_CAPI_TRY_CATCH_END();
}

void ti_launch_kernel_specialized_ext(
    TiRuntime runtime, TiKernel kernel, uint32_t arg_count,
    const TiArgument *args, uint32_t binding_count,
    const TiNdArrayBinding *bindings, uint32_t constant_count,
    const uint32_t *constant_args, uint64_t result_size, void *result_data) {
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL(runtime);
  if (constant_count)
    TI_CAPI_ARGUMENT_NULL(constant_args);
  auto &rt = *reinterpret_cast<Runtime *>(runtime);
  std::lock_guard<std::recursive_mutex> lock(rt.submission_mutex());
  std::vector<uint32_t> indices;
  if (constant_count)
    indices.assign(constant_args, constant_args + constant_count);
  launch_kernel_result(rt, kernel, arg_count, args, binding_count, bindings,
                       true, result_size, result_data, &indices);
  TI_CAPI_TRY_CATCH_END();
}

void ti_launch_compute_graph(TiRuntime runtime,
                             TiComputeGraph compute_graph,
                             uint32_t arg_count,
                             const TiNamedArgument *args) {
  ti_launch_compute_graph_with_gradients_ext(runtime, compute_graph, arg_count,
                                            args, 0, nullptr);
}

void ti_launch_compute_graph_with_gradients_ext(
    TiRuntime runtime, TiComputeGraph compute_graph, uint32_t arg_count,
    const TiNamedArgument *args, uint32_t gradient_count,
    const TiNamedNdArrayGradientBinding *gradients) {
  TI_CAPI_TRY_CATCH_BEGIN();
  if (gradient_count) TI_CAPI_ARGUMENT_NULL(gradients);
  if (gradient_count > arg_count) {
    gradient_error("Too many Graph gradient bindings");
    return;
  }
  std::vector<TiNamedNdArrayBinding> bindings;
  bindings.reserve(gradient_count);
  for (uint32_t i = 0; i < gradient_count; ++i) {
    bindings.push_back({gradients[i].name, 0, TI_NULL_HANDLE, &gradients[i].gradient});
  }
  ti_launch_compute_graph_with_bindings_ext(runtime, compute_graph, arg_count,
                                           args, gradient_count, bindings.data());
  TI_CAPI_TRY_CATCH_END();
}

void ti_launch_compute_graph_with_bindings_ext(
    TiRuntime runtime, TiComputeGraph compute_graph, uint32_t arg_count,
    const TiNamedArgument *args, uint32_t binding_count,
    const TiNamedNdArrayBinding *bindings) {
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL(runtime);
  auto &rt = *reinterpret_cast<Runtime *>(runtime);
  std::lock_guard<std::recursive_mutex> lock(rt.submission_mutex());
  auto bound = capi::bind_graph_arguments(rt, compute_graph, arg_count, args,
                                          binding_count, bindings);
  if (bound) {
    if (bound->dispatch_arguments.empty())
      bound->graph->run(bound->arguments, bound->gradients);
    else
      for (const auto &dispatch : bound->dispatch_arguments) {
        dispatch->context->discard_return_values();
        dispatch->kernel->launch(*dispatch->context);
      }
  }
  TI_CAPI_TRY_CATCH_END();
}

void ti_flush(TiRuntime runtime) {
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL(runtime);

  ((Runtime *)runtime)->flush();
  TI_CAPI_TRY_CATCH_END();
}
void ti_wait(TiRuntime runtime) {
  TI_CAPI_TRY_CATCH_BEGIN();
  TI_CAPI_ARGUMENT_NULL(runtime);

  auto &rt = *reinterpret_cast<Runtime *>(runtime);
  std::lock_guard<std::recursive_mutex> lock(rt.submission_mutex());
  rt.wait();
  rt.complete_submission_completions();
  TI_CAPI_TRY_CATCH_END();
}
