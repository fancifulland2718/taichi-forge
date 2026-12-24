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

void Program::ExternalDenseStorageResource::finalize() {
  if (finalized_) {
    return;
  }
  finalized_ = true;
  auto release = std::move(release_);
  if (release) {
    release();
  }
}

void Program::close_argpack_resources() {
  std::lock_guard<std::recursive_mutex> submission_lock(
      runtime_resource_submission_mutex_);
  std::lock_guard<std::mutex> lifecycle_lock(argpack_lifecycle_mutex_);
  argpack_resources_open_ = false;
  argpack_views_.clear();
}

void Program::close_ndarray_resources() {
  std::lock_guard<std::recursive_mutex> submission_lock(
      runtime_resource_submission_mutex_);
  std::lock_guard<std::mutex> lifecycle_lock(ndarray_lifecycle_mutex_);
  ndarray_resources_open_ = false;
  ndarray_views_.clear();
  ndarray_view_slots_.clear();
}

void Program::close_texture_resources() {
  std::lock_guard<std::recursive_mutex> submission_lock(
      runtime_resource_submission_mutex_);
  std::lock_guard<std::mutex> lifecycle_lock(texture_lifecycle_mutex_);
  texture_resources_open_ = false;
  texture_views_.clear();
  texture_view_slots_.clear();
}

void Program::close_external_dense_storage_resources() {
  std::lock_guard<std::recursive_mutex> submission_lock(
      runtime_resource_submission_mutex_);
  std::lock_guard<std::mutex> lifecycle_lock(
      external_dense_storage_lifecycle_mutex_);
  external_dense_storage_resources_open_ = false;
}

storage::StorageOwnerRef Program::register_external_dense_storage(
    DeviceAllocation allocation,
    std::uint64_t allocation_bytes,
    ExternalDenseStorageRelease release,
    std::shared_ptr<ExternalSynchronizationDomain> synchronization_domain) {
  ensure_runtime_submission_allowed("external dense storage registration");
  std::lock_guard<std::recursive_mutex> submission_lock(
      runtime_resource_submission_mutex_);
  std::lock_guard<std::mutex> lifecycle_lock(
      external_dense_storage_lifecycle_mutex_);
  TI_ERROR_IF(!external_dense_storage_resources_open_ || finalized_,
              "Cannot register external dense storage after finalize");
  TI_ERROR_IF(allocation_bytes != 0 && allocation == kDeviceNullAllocation,
              "Non-empty external dense storage requires an allocation");
  TI_ERROR_IF(allocation != kDeviceNullAllocation &&
                  allocation.device != program_impl_->get_compute_device(),
              "External dense storage belongs to another compute device");
  auto [result, handle] = external_dense_storage_resources_.emplace(
      kExternalDenseStorageResourceKind, allocation, allocation_bytes,
      std::move(release), std::move(synchronization_domain));
  TI_ERROR_IF(result != ExternalDenseStorageRegistry::Result::kSuccess,
              "Unable to register external dense storage resource");
  return storage::StorageOwnerRef::external_managed(handle.domain, handle.index,
                                                    handle.generation);
}

void Program::retire_external_dense_storage(
    const storage::StorageOwnerRef &owner) {
  if (active_runtime_storage_retirement_program)
    throw std::logic_error("Reentrant runtime storage destruction");
  active_runtime_storage_retirement_program = this;
  struct RetirementScope {
    ~RetirementScope() {
      active_runtime_storage_retirement_program = nullptr;
    }
  } retirement_scope;
  std::lock_guard<std::recursive_mutex> submission_lock(
      runtime_resource_submission_mutex_);
  const auto handle = external_dense_storage_handle(owner);
  TI_ERROR_IF(!handle, "External dense storage belongs to another Program");
  auto [result, lease] = external_dense_storage_resources_.acquire(handle);
  TI_ERROR_IF(
      result != ExternalDenseStorageRegistry::Result::kSuccess || !lease,
      "External dense storage is stale or already retired");
  const auto lifecycle = runtime_fault_domain_->state();
  if (runtime_clients_ && lifecycle != RuntimeLifecycleState::kFinalizing &&
      lifecycle != RuntimeLifecycleState::kFinalized) {
    // Callbacks enter only their native Runtime gate, not the borrower scope.
    // During whole-owner finalization, admission is already closed and the
    // global client drain owns these leases. Do not wait on that transaction
    // with a resource guard held: another borrower may need the same guard to
    // exit before its owner callback can finish.
    runtime_clients_->retire_storage(handle);
  }
  TI_ERROR_IF(external_dense_storage_resources_.retire(handle) !=
                  ExternalDenseStorageRegistry::Result::kSuccess,
              "External dense storage is stale or already retired");
}

bool Program::validate_external_dense_storage_owner(
    const storage::StorageOwnerRef &owner) noexcept {
  try {
    std::lock_guard<std::recursive_mutex> submission_lock(
        runtime_resource_submission_mutex_);
    const auto handle = external_dense_storage_handle(owner);
    if (!handle) {
      return false;
    }
    auto [result, lease] = external_dense_storage_resources_.acquire(handle);
    return result == ExternalDenseStorageRegistry::Result::kSuccess &&
           static_cast<bool>(lease);
  } catch (...) {
    return false;
  }
}

std::unordered_map<std::string, std::uint64_t>
Program::debug_external_dense_storage_stats() const {
  const auto completion_inflight =
      runtime_completion_resource_count(kExternalDenseStorageResourceKind);
  std::lock_guard<std::mutex> lifecycle_lock(
      external_dense_storage_lifecycle_mutex_);
  const auto stats = external_dense_storage_resources_.stats();
  return {{"slots", stats.slots},
          {"live", stats.live},
          {"retiring", stats.retiring},
          {"released", stats.released},
          {"leases", stats.leases},
          {"created_total", stats.created_total},
          {"retired_total", stats.retired_total},
          {"released_total", stats.released_total},
          {"release_errors", stats.release_errors},
          {"inflight", external_dense_storage_inflight_leases_.size() +
                           completion_inflight},
          {"closed", stats.closed ? 1u : 0u}};
}

std::unordered_map<std::string, std::uint64_t>
Program::debug_argpack_resource_stats() const {
  const auto completion_inflight =
      runtime_completion_resource_count(kArgPackResourceKind);
  std::lock_guard<std::mutex> lock(argpack_lifecycle_mutex_);
  const auto stats = argpack_resources_.stats();
  return {{"slots", stats.slots},
          {"live", stats.live},
          {"retiring", stats.retiring},
          {"released", stats.released},
          {"leases", stats.leases},
          {"created_total", stats.created_total},
          {"retired_total", stats.retired_total},
          {"released_total", stats.released_total},
          {"release_errors", stats.release_errors},
          {"views", argpack_views_.size()},
          {"inflight",
           argpack_inflight_leases_.size() + completion_inflight},
          {"closed", stats.closed ? 1u : 0u}};
}

std::unordered_map<std::string, std::uint64_t>
Program::debug_argpack_resource_identity(const ArgPack *view) const {
  std::lock_guard<std::mutex> lock(argpack_lifecycle_mutex_);
  const auto found = argpack_views_.find(view);
  TI_ERROR_IF(found == argpack_views_.end(),
              "Cannot inspect a stale or retired ArgPack");
  const auto handle = found->second.handle;
  return {{"domain", handle.domain},
          {"kind", handle.kind},
          {"index", handle.index},
          {"generation", handle.generation}};
}

std::unordered_map<std::string, std::uint64_t>
Program::debug_ndarray_resource_stats() const {
  const auto completion_inflight =
      runtime_completion_resource_count(kNdarrayResourceKind);
  std::lock_guard<std::mutex> lock(ndarray_lifecycle_mutex_);
  const auto stats = ndarray_resources_.stats();
  return {{"slots", stats.slots},
          {"live", stats.live},
          {"retiring", stats.retiring},
          {"released", stats.released},
          {"leases", stats.leases},
          {"created_total", stats.created_total},
          {"retired_total", stats.retired_total},
          {"released_total", stats.released_total},
          {"release_errors", stats.release_errors},
          {"views", ndarray_views_.size()},
          {"inflight",
           ndarray_inflight_leases_.size() + completion_inflight},
          {"closed", stats.closed ? 1u : 0u}};
}

std::unordered_map<std::string, std::uint64_t>
Program::debug_ndarray_resource_identity(const Ndarray *view) const {
  std::lock_guard<std::mutex> lock(ndarray_lifecycle_mutex_);
  const auto found = ndarray_views_.find(view);
  TI_ERROR_IF(found == ndarray_views_.end(),
              "Cannot inspect a stale or retired Ndarray");
  const auto handle = found->second.handle;
  return {{"domain", handle.domain},
          {"kind", handle.kind},
          {"index", handle.index},
          {"generation", handle.generation}};
}

std::unordered_map<std::string, std::uint64_t>
Program::debug_texture_resource_stats() const {
  const auto completion_inflight =
      runtime_completion_resource_count(kTextureResourceKind);
  std::lock_guard<std::mutex> lock(texture_lifecycle_mutex_);
  const auto stats = texture_resources_.stats();
  return {{"slots", stats.slots},
          {"live", stats.live},
          {"retiring", stats.retiring},
          {"released", stats.released},
          {"leases", stats.leases},
          {"created_total", stats.created_total},
          {"retired_total", stats.retired_total},
          {"released_total", stats.released_total},
          {"release_errors", stats.release_errors},
          {"views", texture_views_.size()},
          {"inflight",
           texture_inflight_leases_.size() + completion_inflight},
          {"closed", stats.closed ? 1u : 0u}};
}

std::unordered_map<std::string, std::uint64_t>
Program::debug_texture_resource_identity(const Texture *view) const {
  std::lock_guard<std::mutex> lock(texture_lifecycle_mutex_);
  const auto found = texture_views_.find(view);
  TI_ERROR_IF(found == texture_views_.end(),
              "Cannot inspect a stale or retired Texture");
  const auto handle = found->second.handle;
  return {{"domain", handle.domain},
          {"kind", handle.kind},
          {"index", handle.index},
          {"generation", handle.generation}};
}

Ndarray *Program::create_ndarray(const DataType type,
                                 const std::vector<int> &shape,
                                 ExternalArrayLayout layout,
                                 bool zero_fill,
                                 const DebugInfo &dbg_info,
                                 bool host_read) {
  return create_ndarray_impl(type, shape, layout, zero_fill, dbg_info,
                             host_read, {});
}

Ndarray *Program::create_ndarray_with_allocator(
    DataType type,
    const std::vector<int> &shape,
    const std::function<DeviceAllocation(std::size_t)> &allocator) {
  const auto layout = type->is<TensorType>() ? ExternalArrayLayout::kAOS
                                             : ExternalArrayLayout::kNull;
  return create_ndarray_impl(type, shape, layout, true, DebugInfo(), false,
                             allocator);
}

Ndarray *Program::create_ndarray_impl(
    DataType type,
    const std::vector<int> &shape,
    ExternalArrayLayout layout,
    bool zero_fill,
    const DebugInfo &dbg_info,
    bool host_read,
    const std::function<DeviceAllocation(std::size_t)> &allocator) {
  std::optional<RuntimeTraceRecorder::Scope> trace;
  if (runtime_trace_.enabled())
    trace.emplace(&runtime_trace_, RuntimeTraceEventKind::kArrayCreate);
  std::lock_guard<std::recursive_mutex> submission_lock(
      runtime_resource_submission_mutex_);
  {
    std::lock_guard<std::mutex> lifecycle_lock(ndarray_lifecycle_mutex_);
    TI_ERROR_IF(!ndarray_resources_open_,
                "Cannot create Ndarray after Program finalize");
  }

  auto arr = std::make_unique<Ndarray>(this, type, shape, layout, dbg_info,
                                       host_read, allocator, zero_fill);
  Ndarray *view = arr.get();
  std::unique_lock<std::mutex> lock(ndarray_lifecycle_mutex_);
  auto [result, handle] =
      ndarray_resources_.insert(kNdarrayResourceKind, std::move(arr));
  TI_ERROR_IF(result != NdarrayResourceRegistry::Result::kSuccess,
              "Unable to register the new Ndarray runtime resource");
  auto [lease_result, lease] = ndarray_resources_.acquire(handle);
  if (lease_result != NdarrayResourceRegistry::Result::kSuccess) {
    lock.unlock();
    ndarray_resources_.retire(handle);
    TI_ERROR("Unable to acquire the new Ndarray runtime resource");
  }
  view->bind_runtime_resource_handle(handle);
  bool inserted = false;
  try {
    if (handle.index >= ndarray_view_slots_.size()) {
      ndarray_view_slots_.resize(static_cast<std::size_t>(handle.index) + 1);
    }
    auto [view_iter, view_inserted] = ndarray_views_.emplace(
        view, NdarrayResourceView{handle, std::move(lease)});
    inserted = view_inserted;
    if (inserted) {
      TI_ASSERT(ndarray_view_slots_[handle.index].view == nullptr);
      ndarray_view_slots_[handle.index] = {view, handle, &view_iter->second};
    }
  } catch (...) {
    if (handle.index < ndarray_view_slots_.size() &&
        ndarray_view_slots_[handle.index].view == view) {
      ndarray_view_slots_[handle.index] = {};
    }
    lock.unlock();
    ndarray_resources_.retire(handle);
    throw;
  }
  if (!inserted) {
    if (handle.index < ndarray_view_slots_.size() &&
        ndarray_view_slots_[handle.index].view == view) {
      ndarray_view_slots_[handle.index] = {};
    }
    lock.unlock();
    ndarray_resources_.retire(handle);
    TI_ERROR("Ndarray view identity collision inside one Program");
  }
  lock.unlock();

  try {
    if (zero_fill) {
      Arch arch = compile_config().arch;
      if (arch_is_cpu(arch) || arch == Arch::cuda || arch == Arch::amdgpu) {
        fill_ndarray_fast_u32(view, /*data=*/0);
      } else if (arch != Arch::dx12) {
        // Device api support for dx12 backend are not complete yet
        Stream *stream =
            program_impl_->get_compute_device()->get_compute_stream();
        auto [cmdlist, res] = stream->new_command_list_unique();
        TI_ASSERT(res == RhiResult::success);
        const auto bytes = arch == Arch::vulkan ? kBufferSizeEntireSize
                                                : view->get_element_size() *
                                                      view->get_nelement();
        cmdlist->buffer_fill(view->ndarray_alloc_.get_ptr(0), bytes,
                             /*data=*/0);
        stream->submit_synced(cmdlist.get());
      }
    }
  } catch (...) {
    delete_ndarray(view);
    if (arch_is_gpu(compile_config().arch)) {
      synchronize();
    }
    throw;
  }
  return view;
}

ArgPack *Program::create_argpack(const DataType dt) {
  // Serialize the open check, backend allocation and publication with
  // close_argpack_resources(). This prevents a creator that started around
  // finalize from allocating against a backend whose teardown has begun.
  // The narrower lifecycle mutex is still never held across the backend call.
  std::lock_guard<std::recursive_mutex> submission_lock(
      runtime_resource_submission_mutex_);
  {
    std::lock_guard<std::mutex> lifecycle_lock(argpack_lifecycle_mutex_);
    TI_ERROR_IF(!argpack_resources_open_,
                "Cannot create ArgPack after Program finalize");
  }

  // Device allocation can enter a backend allocator. Keep it outside the
  // lifecycle critical section; only publication into the registry/view map
  // needs serialization with launch, retire and finalize.
  auto pack = std::make_unique<ArgPack>(this, dt);
  ArgPack *view = pack.get();
  std::unique_lock<std::mutex> lock(argpack_lifecycle_mutex_);
  auto [result, handle] =
      argpack_resources_.insert(kArgPackResourceKind, std::move(pack));
  TI_ERROR_IF(result != ArgPackResourceRegistry::Result::kSuccess,
              "Unable to register the new ArgPack runtime resource");

  auto [lease_result, lease] = argpack_resources_.acquire(handle);
  if (lease_result != ArgPackResourceRegistry::Result::kSuccess) {
    lock.unlock();
    argpack_resources_.retire(handle);
    TI_ERROR("Unable to acquire the new ArgPack runtime resource");
  }

  bool inserted = false;
  try {
    inserted =
        argpack_views_
            .emplace(view, ArgPackResourceView{handle, std::move(lease)})
            .second;
  } catch (...) {
    lock.unlock();
    argpack_resources_.retire(handle);
    throw;
  }
  if (!inserted) {
    lock.unlock();
    argpack_resources_.retire(handle);
    TI_ERROR("ArgPack view identity collision inside one Program");
  }
  return view;
}

void Program::delete_ndarray(Ndarray *ndarray) {
  std::optional<RuntimeTraceRecorder::Scope> trace;
  if (runtime_trace_.enabled())
    trace.emplace(&runtime_trace_, RuntimeTraceEventKind::kArrayRetire);
  // [Note] Ndarray memory deallocation
  // Ndarray's memory allocation is managed by Taichi and Python can control
  // this via Taichi indirectly. For example, when an ndarray is GC-ed in
  // Python, it signals Taichi to free its memory allocation. But Taichi will
  // make sure **no pending kernels to be executed needs the ndarray** before it
  // actually frees the memory. When `ti.reset()` is called, all ndarrays
  // allocated in this program should be gone and no longer valid in Python.
  // The registry retires an ndarray once Python no longer owns its view and
  // frees it after all submission/completion leases have been released:
  // - Python GC signals taichi that it's no longer useful
  // - All kernels using it are executed.
  std::lock_guard<std::recursive_mutex> submission_lock(
      runtime_resource_submission_mutex_);
  NdarrayResourceHandle handle;
  {
    std::lock_guard<std::mutex> lock(ndarray_lifecycle_mutex_);
    const auto found = ndarray_views_.find(ndarray);
    if (found == ndarray_views_.end()) {
      return;
    }
    handle = found->second.handle;
    // Every asynchronous use pins before releasing the Program submission
    // transaction. The owner is either in ndarray_inflight_leases_ or in a
    // RuntimeCompletion resource batch; if neither exists there is no pending
    // backend dereference to protect. Creating a new lease here would retain a
    // resource after its completion has already proved safety and force an
    // unrelated later ti.sync(). Texture/ArgPack already follow this rule.
    TI_ASSERT(handle.index < ndarray_view_slots_.size() &&
              ndarray_view_slots_[handle.index].view == ndarray &&
              ndarray_view_slots_[handle.index].handle == handle);
    ndarray_view_slots_[handle.index] = {};
    ndarray_views_.erase(found);
  }
  const auto result = ndarray_resources_.retire(handle);
  TI_ASSERT(result == NdarrayResourceRegistry::Result::kSuccess ||
            result == NdarrayResourceRegistry::Result::kInvalidHandle);
}

void Program::delete_ndarray_if_alive(
    Program *program,
    const std::weak_ptr<ProgramLifetimeToken> &lifetime,
    Ndarray *ndarray) noexcept {
  if (!program || !ndarray) {
    return;
  }
  try {
    ProgramLifetimeToken::Use use(lifetime, program);
    if (use) {
      program->delete_ndarray(ndarray);
    }
  } catch (...) {
  }
}

storage::StorageOwnerRef Program::register_external_dense_storage_if_alive(
    Program *program,
    const std::weak_ptr<ProgramLifetimeToken> &lifetime,
    DeviceAllocation allocation,
    std::uint64_t allocation_bytes,
    ExternalDenseStorageRelease release,
    std::shared_ptr<ExternalSynchronizationDomain> synchronization_domain) {
  ProgramLifetimeToken::Use use(lifetime, program);
  if (!use) {
    return {};
  }
  return program->register_external_dense_storage(
      allocation, allocation_bytes, std::move(release),
      std::move(synchronization_domain));
}

bool Program::retire_external_dense_storage_if_alive(
    Program *program,
    const std::weak_ptr<ProgramLifetimeToken> &lifetime,
    const storage::StorageOwnerRef &owner) noexcept {
  try {
    return close_external_dense_storage_if_alive(program, lifetime, owner);
  } catch (...) {
    return false;
  }
}

bool Program::close_external_dense_storage_if_alive(
    Program *program,
    const std::weak_ptr<ProgramLifetimeToken> &lifetime,
    const storage::StorageOwnerRef &owner) {
  // A client drain may call back into its owner while retirement is pending.
  if (active_runtime_storage_retirement_program)
    throw std::logic_error("Reentrant runtime storage destruction");
  if (!program || !owner.valid()) {
    return false;
  }
  ProgramLifetimeToken::Use use(lifetime, program);
  if (!use) {
    return false;
  }
  // Validate and retire atomically against another close of the same owner.
  std::lock_guard<std::recursive_mutex> lock(
      program->runtime_resource_submission_mutex_);
  if (!program->validate_external_dense_storage_owner(owner)) {
    return false;
  }
  program->retire_external_dense_storage(owner);
  return true;
}

void Program::delete_argpack(ArgPack *argpack) {
  std::lock_guard<std::recursive_mutex> submission_lock(
      runtime_resource_submission_mutex_);
  ArgPackResourceHandle handle;
  {
    std::lock_guard<std::mutex> lock(argpack_lifecycle_mutex_);
    const auto found = argpack_views_.find(argpack);
    if (found == argpack_views_.end()) {
      return;
    }
    handle = found->second.handle;
    argpack_views_.erase(found);
  }
  const auto result = argpack_resources_.retire(handle);
  TI_ASSERT(result == ArgPackResourceRegistry::Result::kSuccess ||
            result == ArgPackResourceRegistry::Result::kInvalidHandle);
}

Texture *Program::create_texture(BufferFormat buffer_format,
                                 const std::vector<int> &shape,
                                 ImageSamplerConfig sampler_config,
                                 int mip_levels) {
  // Submission transactions acquire this gate before opening their backend
  // batch, so allocation and finalize use the same resource ownership order.
  std::lock_guard<std::recursive_mutex> submission_lock(
      runtime_resource_submission_mutex_);
  ensure_runtime_submission_allowed("Texture creation");
  {
    std::lock_guard<std::mutex> lifecycle_lock(texture_lifecycle_mutex_);
    TI_ERROR_IF(!texture_resources_open_,
                "Cannot create Texture after Program finalize");
  }

  std::unique_ptr<Texture> texture;
  if (shape.size() == 1) {
    texture = std::make_unique<Texture>(this, buffer_format, shape[0], 1, 1,
                                        sampler_config, ImageDimension::d1D,
                                        mip_levels);
  } else if (shape.size() == 2) {
    texture =
        std::make_unique<Texture>(this, buffer_format, shape[0], shape[1], 1,
                                  sampler_config, ImageDimension::d2D, mip_levels);
  } else if (shape.size() == 3) {
    texture = std::make_unique<Texture>(this, buffer_format, shape[0],
                                        shape[1], shape[2], sampler_config,
                                        ImageDimension::d3D, mip_levels);
  } else {
    TI_ERROR("Texture shape invalid");
  }

  Texture *view = texture.get();
  std::unique_lock<std::mutex> lock(texture_lifecycle_mutex_);
  auto [result, handle] =
      texture_resources_.insert(kTextureResourceKind, std::move(texture));
  TI_ERROR_IF(result != TextureResourceRegistry::Result::kSuccess,
              "Unable to register the new Texture runtime resource");
  auto [lease_result, lease] = texture_resources_.acquire(handle);
  if (lease_result != TextureResourceRegistry::Result::kSuccess) {
    lock.unlock();
    texture_resources_.retire(handle);
    TI_ERROR("Unable to acquire the new Texture runtime resource");
  }
  view->bind_runtime_resource_handle(handle);
  bool inserted = false;
  try {
#ifdef TI_WITH_VULKAN
    if (compile_config().arch == Arch::vulkan)
      if (auto *runtime = get_gfx_runtime_for_borrowing())
        runtime->register_managed_image(view->get_device_allocation(), handle);
#endif
    if (texture_view_slots_.size() <= handle.index) {
      texture_view_slots_.resize(static_cast<std::size_t>(handle.index) + 1);
    }
    inserted = texture_views_
                   .emplace(view,
                            TextureResourceView{handle, std::move(lease)})
                   .second;
  } catch (...) {
    lock.unlock();
    texture_resources_.retire(handle);
    throw;
  }
  if (!inserted) {
    lock.unlock();
    texture_resources_.retire(handle);
    TI_ERROR("Texture view identity collision inside one Program");
  }
  TI_ASSERT(texture_view_slots_[handle.index].view == nullptr);
  texture_view_slots_[handle.index] = {view, handle};
  return view;
}

void Program::delete_texture(Texture *texture) {
  std::lock_guard<std::recursive_mutex> submission_lock(
      runtime_resource_submission_mutex_);
  TextureResourceHandle handle;
  {
    std::lock_guard<std::mutex> lock(texture_lifecycle_mutex_);
    const auto found = texture_views_.find(texture);
    if (found == texture_views_.end()) {
      return;
    }
    handle = found->second.handle;
    TI_ASSERT(handle.index < texture_view_slots_.size() &&
              texture_view_slots_[handle.index].view == texture &&
              texture_view_slots_[handle.index].handle == handle);
    texture_view_slots_[handle.index] = {};
    texture_views_.erase(found);
  }
  const auto result = texture_resources_.retire(handle);
  TI_ASSERT(result == TextureResourceRegistry::Result::kSuccess ||
            result == TextureResourceRegistry::Result::kInvalidHandle);
}

intptr_t Program::get_ndarray_data_ptr_as_int(const Ndarray *ndarray) {
  std::lock_guard<std::recursive_mutex> submission_lock(
      runtime_resource_submission_mutex_);
  auto leases = acquire_ndarray_leases({ndarray});
  uint64_t *data_ptr{nullptr};
  if (arch_is_cpu(compile_config().arch) ||
      compile_config().arch == Arch::cuda ||
      compile_config().arch == Arch::amdgpu) {
    // For the LLVM backends, device allocation is a physical pointer.
    data_ptr =
        program_impl_->get_device_alloc_info_ptr(ndarray->ndarray_alloc_);
  }

  // Native CUDA primitives consume the raw pointer after this helper returns.
  // Pin before releasing the submission gate; delete/reset then either sees
  // the existing in-flight owner or waits for backend synchronization.
  if (arch_is_gpu(compile_config().arch)) {
    pin_ndarray_launch_leases(leases);
  }

  return reinterpret_cast<intptr_t>(data_ptr);
}

}  // namespace taichi::lang
