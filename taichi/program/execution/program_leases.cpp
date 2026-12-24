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

bool Program::ArgPackLaunchLeases::contains(
    ArgPackResourceHandle handle) const noexcept {
  for (std::size_t i = 0; i < inline_count_; ++i) {
    if (inline_leases_[i]->handle() == handle) {
      return true;
    }
  }
  for (const auto &lease : overflow_leases_) {
    if (lease.handle() == handle) {
      return true;
    }
  }
  return false;
}

bool Program::ArgPackLaunchLeases::empty() const noexcept {
  return inline_count_ == 0 && overflow_leases_.empty();
}

void Program::ArgPackLaunchLeases::add(ArgPackResourceLease lease) {
  if (inline_count_ < inline_leases_.size()) {
    inline_leases_[inline_count_++].emplace(std::move(lease));
    return;
  }
  overflow_leases_.push_back(std::move(lease));
}

bool Program::NdarrayLaunchLeases::contains(
    NdarrayResourceHandle handle) const noexcept {
  for (std::size_t i = 0; i < inline_count_; ++i) {
    if (inline_leases_[i]->handle() == handle) {
      return true;
    }
  }
  for (const auto &lease : overflow_leases_) {
    if (lease.handle() == handle) {
      return true;
    }
  }
  return false;
}

Ndarray *Program::NdarrayLaunchLeases::find(
    NdarrayResourceHandle handle) const noexcept {
  for (std::size_t i = 0; i < inline_count_; ++i) {
    if (inline_leases_[i]->handle() == handle) {
      return inline_leases_[i]->get();
    }
  }
  for (const auto &lease : overflow_leases_) {
    if (lease.handle() == handle) {
      return lease.get();
    }
  }
  return nullptr;
}

bool Program::NdarrayLaunchLeases::empty() const noexcept {
  return inline_count_ == 0 && overflow_leases_.empty();
}

void Program::NdarrayLaunchLeases::add(NdarrayResourceLease lease) {
  if (inline_count_ < inline_leases_.size()) {
    inline_leases_[inline_count_++].emplace(std::move(lease));
    return;
  }
  overflow_leases_.push_back(std::move(lease));
}

bool Program::TextureLaunchLeases::contains(
    TextureResourceHandle handle) const noexcept {
  for (std::size_t i = 0; i < inline_count_; ++i) {
    if (inline_leases_[i]->handle() == handle) {
      return true;
    }
  }
  for (const auto &lease : overflow_leases_) {
    if (lease.handle() == handle) {
      return true;
    }
  }
  return false;
}

bool Program::TextureLaunchLeases::empty() const noexcept {
  return inline_count_ == 0 && overflow_leases_.empty();
}

void Program::TextureLaunchLeases::add(TextureResourceLease lease) {
  if (inline_count_ < inline_leases_.size()) {
    inline_leases_[inline_count_++].emplace(std::move(lease));
    return;
  }
  overflow_leases_.push_back(std::move(lease));
}

Program::ExternalDenseStorageResource *
Program::ExternalDenseStorageLaunchLeases::find(
    ExternalDenseStorageHandle handle) const noexcept {
  for (std::size_t i = 0; i < inline_count_; ++i) {
    if (inline_leases_[i]->handle() == handle) {
      return inline_leases_[i]->get();
    }
  }
  for (const auto &lease : overflow_leases_) {
    if (lease.handle() == handle) {
      return lease.get();
    }
  }
  return nullptr;
}

bool Program::ExternalDenseStorageLaunchLeases::empty() const noexcept {
  return inline_count_ == 0 && overflow_leases_.empty();
}

void Program::ExternalDenseStorageLaunchLeases::add(
    ExternalDenseStorageLease lease) {
  if (inline_count_ < inline_leases_.size()) {
    inline_leases_[inline_count_++].emplace(std::move(lease));
    return;
  }
  overflow_leases_.push_back(std::move(lease));
}
const std::vector<std::shared_ptr<ExternalSynchronizationDomain>> &
Program::ExternalDenseStorageLaunchLeases::synchronization_domains()
    const noexcept {
  return synchronization_domains_;
}

void Program::ExternalDenseStorageLaunchLeases::track_synchronization_domain(
    const std::shared_ptr<ExternalSynchronizationDomain> &domain) {
  if (!domain) {
    return;
  }
  for (const auto &existing : synchronization_domains_) {
    if (existing->identity() != domain->identity()) {
      continue;
    }
    TI_ERROR_IF(existing.get() != domain.get(),
                "External synchronization domain identity collision");
    return;
  }
  synchronization_domains_.push_back(domain);
}


std::uint64_t Program::argpack_lease_key(ArgPackResourceHandle handle) {
  return (static_cast<std::uint64_t>(handle.generation) << 32u) |
         static_cast<std::uint64_t>(handle.index);
}

std::uint64_t Program::ndarray_lease_key(NdarrayResourceHandle handle) {
  return (static_cast<std::uint64_t>(handle.generation) << 32u) |
         static_cast<std::uint64_t>(handle.index);
}

std::uint64_t Program::texture_lease_key(TextureResourceHandle handle) {
  return (static_cast<std::uint64_t>(handle.generation) << 32u) |
         static_cast<std::uint64_t>(handle.index);
}

std::uint64_t Program::external_dense_storage_lease_key(
    ExternalDenseStorageHandle handle) {
  return (static_cast<std::uint64_t>(handle.generation) << 32u) |
         static_cast<std::uint64_t>(handle.index);
}

Program::ExternalDenseStorageHandle Program::external_dense_storage_handle(
    const storage::StorageOwnerRef &owner) const noexcept {
  if (owner.kind != storage::StorageOwnerKind::kExternalManaged ||
      owner.external_owner_domain !=
          external_dense_storage_resources_.domain()) {
    return {};
  }
  return ExternalDenseStorageHandle{
      owner.external_owner_domain, kExternalDenseStorageResourceKind,
      owner.external_slot, owner.external_generation};
}

RuntimeResourceHandle Program::capture_argpack_resource_handle(
    const ArgPack *view) const {
  std::lock_guard<std::mutex> lock(argpack_lifecycle_mutex_);
  TI_ERROR_IF(!argpack_resources_open_,
              "Cannot bind an ArgPack after Program finalize");
  const auto found = argpack_views_.find(view);
  TI_ERROR_IF(found == argpack_views_.end(),
              "Cannot bind a stale or retired ArgPack");
  return found->second.handle;
}

Program::ArgPackLaunchLeases Program::acquire_argpack_launch_leases(
    const LaunchContextBuilder &ctx) {
  ArgPackLaunchLeases leases;
  std::lock_guard<std::mutex> lock(argpack_lifecycle_mutex_);
  TI_ERROR_IF(!argpack_resources_open_,
              "Cannot launch a kernel with ArgPack after Program finalize");
  for (const auto &entry : ctx.argpack_ptrs) {
    const auto expected = ctx.argpack_resource_handles.find(entry.first);
    TI_ERROR_IF(expected == ctx.argpack_resource_handles.end(),
                "Kernel launch is missing its captured ArgPack generation");
    const ArgPack *view = entry.second;
    const auto found = argpack_views_.find(view);
    TI_ERROR_IF(found == argpack_views_.end() ||
                    found->second.handle != expected->second,
                "Kernel launch references a stale or retired ArgPack");
    const ArgPackResourceView &resource_view = found->second;
    if (leases.contains(resource_view.handle)) {
      continue;
    }
    TI_ASSERT(resource_view.lease &&
              resource_view.lease.handle() == resource_view.handle);
    if (argpack_inflight_leases_.find(
            argpack_lease_key(resource_view.handle)) !=
        argpack_inflight_leases_.end()) {
      continue;
    }
    auto lease = resource_view.lease.clone();
    TI_ERROR_IF(!lease, "Kernel launch could not clone its ArgPack lease");
    leases.add(std::move(lease));
  }
  return leases;
}

Program::NdarrayLaunchLeases Program::acquire_ndarray_leases(
    std::initializer_list<const Ndarray *> views) {
  NdarrayLaunchLeases leases;
  // Every caller owns runtime_resource_submission_mutex_. Create, retire,
  // close, pin and completion release take the same outer gate before they
  // mutate these maps, so a second mutex on this read/clone path is redundant.
  TI_ERROR_IF(!ndarray_resources_open_,
              "Cannot use an Ndarray after Program finalize");
  for (const Ndarray *view : views) {
    if (view == nullptr) {
      continue;
    }
    const auto found = ndarray_views_.find(view);
    TI_ERROR_IF(found == ndarray_views_.end(),
                "Runtime operation references a stale or retired Ndarray");
    const NdarrayResourceView &resource_view = found->second;
    if (leases.contains(resource_view.handle)) {
      continue;
    }
    TI_ASSERT(resource_view.lease &&
              resource_view.lease.handle() == resource_view.handle);
    if (ndarray_inflight_leases_.find(
            ndarray_lease_key(resource_view.handle)) !=
        ndarray_inflight_leases_.end()) {
      continue;
    }
    auto lease = resource_view.lease.clone();
    TI_ERROR_IF(!lease, "Runtime operation could not clone its Ndarray lease");
    leases.add(std::move(lease));
  }
  return leases;
}

Program::NdarrayLaunchLeases Program::acquire_ndarray_leases(
    const std::vector<const Ndarray *> &views) {
  return acquire_ndarray_leases(views.data(), views.size());
}

Program::NdarrayLaunchLeases Program::acquire_ndarray_leases(
    const Ndarray *const *views,
    std::size_t count) {
  NdarrayLaunchLeases leases;
  // See the initializer_list overload: the submission gate is the outer
  // lifecycle transaction and keeps all map entries stable here.
  TI_ERROR_IF(!ndarray_resources_open_,
              "Cannot use an Ndarray after Program finalize");
  for (std::size_t i = 0; i < count; ++i) {
    const Ndarray *view = views[i];
    if (view == nullptr) {
      continue;
    }
    const auto found = ndarray_views_.find(view);
    TI_ERROR_IF(found == ndarray_views_.end(),
                "Runtime operation references a stale or retired Ndarray");
    const NdarrayResourceView &resource_view = found->second;
    if (leases.contains(resource_view.handle)) {
      continue;
    }
    if (ndarray_inflight_leases_.find(
            ndarray_lease_key(resource_view.handle)) !=
        ndarray_inflight_leases_.end()) {
      continue;
    }
    auto lease = resource_view.lease.clone();
    TI_ERROR_IF(!lease, "Runtime operation could not clone its Ndarray lease");
    leases.add(std::move(lease));
  }
  return leases;
}

Program::TextureLaunchLeases Program::acquire_texture_leases(
    std::initializer_list<const Texture *> views) {
  TextureLaunchLeases leases;
  TI_ERROR_IF(!texture_resources_open_,
              "Cannot use a Texture after Program finalize");
  for (const Texture *view : views) {
    if (view == nullptr) {
      continue;
    }
    const auto found = texture_views_.find(view);
    TI_ERROR_IF(found == texture_views_.end(),
                "Runtime operation references a stale or retired Texture");
    const TextureResourceView &resource_view = found->second;
    if (leases.contains(resource_view.handle) ||
        texture_inflight_leases_.find(
            texture_lease_key(resource_view.handle)) !=
            texture_inflight_leases_.end()) {
      continue;
    }
    auto lease = resource_view.lease.clone();
    TI_ERROR_IF(!lease, "Runtime operation could not clone its Texture lease");
    leases.add(std::move(lease));
  }
  return leases;
}

Program::TextureLaunchLeases Program::acquire_texture_leases(
    const std::vector<const Texture *> &views) {
  return acquire_texture_leases(views.data(), views.size());
}

Program::TextureLaunchLeases Program::acquire_texture_leases(
    const Texture *const *views,
    std::size_t count) {
  TextureLaunchLeases leases;
  TI_ERROR_IF(!texture_resources_open_,
              "Cannot use a Texture after Program finalize");
  for (std::size_t i = 0; i < count; ++i) {
    const Texture *view = views[i];
    if (view == nullptr) {
      continue;
    }
    const auto found = texture_views_.find(view);
    TI_ERROR_IF(found == texture_views_.end(),
                "Runtime operation references a stale or retired Texture");
    const TextureResourceView &resource_view = found->second;
    if (leases.contains(resource_view.handle) ||
        texture_inflight_leases_.find(
            texture_lease_key(resource_view.handle)) !=
            texture_inflight_leases_.end()) {
      continue;
    }
    auto lease = resource_view.lease.clone();
    TI_ERROR_IF(!lease, "Runtime operation could not clone its Texture lease");
    leases.add(std::move(lease));
  }
  return leases;
}

Program::NdarrayResourceLease Program::acquire_ndarray_external_lease(
    RuntimeResourceHandle handle) {
  std::lock_guard<std::recursive_mutex> submission_lock(
      runtime_resource_submission_mutex_);
  TI_ERROR_IF(!ndarray_resources_open_,
              "Cannot retain an Ndarray after Program finalize");
  auto [result, lease] = ndarray_resources_.acquire(handle);
  TI_ERROR_IF(result != NdarrayResourceRegistry::Result::kSuccess,
              "Cannot retain a stale or retired Ndarray");
  return std::move(lease);
}

Program::TextureResourceLease Program::acquire_texture_external_lease(
    const Texture *view) {
  std::lock_guard<std::recursive_mutex> submission_lock(
      runtime_resource_submission_mutex_);
  TI_ERROR_IF(!texture_resources_open_,
              "Cannot retain a Texture after Program finalize");
  const auto found = texture_views_.find(view);
  TI_ERROR_IF(found == texture_views_.end() ||
                  found->second.handle != view->runtime_resource_handle(),
              "Cannot retain a stale or retired Texture");
  auto lease = found->second.lease.clone();
  TI_ERROR_IF(!lease, "Cannot clone the Texture external lease");
  return lease;
}

void Program::retain_ndarrays_for_external_submission(
    const std::vector<const Ndarray *> &views) {
  retain_ndarrays_for_external_submission(views.data(), views.size());
}

void Program::retain_ndarrays_for_external_submission(
    const Ndarray *const *views,
    std::size_t count) {
  // The public contract requires the caller to keep
  // runtime_resource_submission_mutex_ for the whole external transaction.
  // Re-locking the recursive mutex here is safe but adds measurable fixed
  // overhead to every Graph replay without extending the protected interval.
  if (!arch_is_gpu(compile_config().arch)) {
    validate_ndarrays_for_external_submission(views, count);
    return;
  }
  auto leases = acquire_ndarray_leases(views, count);
  if (!leases.empty()) {
    pin_ndarray_launch_leases(leases);
  }
}

void Program::retain_runtime_storage_for_graph_submission(
    const storage::RuntimeStorageArgument *const *arguments,
    std::size_t count) {
  TI_ERROR_IF(active_runtime_resource_graph_program != this,
              "Runtime storage retention requires an active Graph scope");
  TI_ASSERT(active_runtime_resource_graph_scope != nullptr);
  NdarrayLaunchLeases ndarray_leases;
  ExternalDenseStorageLaunchLeases external_leases;
  for (std::size_t i = 0; i < count; ++i) {
    const auto *argument = arguments[i];
    TI_ERROR_IF(argument == nullptr,
                "Graph received a null runtime storage argument");
    if (argument->descriptor().owner().kind ==
        storage::StorageOwnerKind::kSNodePayload) {
      // The Graph already owns the SNodeTree lifecycle read guard. Dense
      // Field payloads never create allocator leases, so resolving them here
      // would duplicate every dispatch's address validation without adding
      // lifetime protection.
      continue;
    }
    resolve_dense_storage_descriptor(argument->descriptor(), ndarray_leases,
                                     external_leases, argument);
  }
  if (!external_leases.synchronization_domains().empty()) {
    TI_ERROR_IF(
        active_runtime_resource_graph_scope->external_access_epoch_,
        "Graph external access epoch was already acquired");
    auto epoch = std::make_unique<ExternalAccessEpoch>();
    begin_external_access_epoch(*epoch, external_leases);
    active_runtime_resource_graph_scope->external_access_epoch_ =
        std::move(epoch);
  }
  if (arch_is_gpu(compile_config().arch)) {
    if (!ndarray_leases.empty()) {
      pin_ndarray_launch_leases(ndarray_leases);
    }
    if (!external_leases.empty()) {
      pin_external_dense_storage_launch_leases(external_leases);
    }
  }
  // pin_external_dense_storage_launch_leases deliberately leaves leases whose
  // retirement is owned by the external consumer (for example a shared display
  // frame). Keep those in this transaction, not in the global inflight map.
  // The external access epoch releases before these leases leave the scope.
  auto retain_local = [&](ExternalDenseStorageLease &lease) {
    if (!lease) {
      return;
    }
    auto &retained =
        active_runtime_resource_graph_scope->external_storage_leases_;
    if (!retained) {
      retained = std::make_unique<ExternalDenseStorageLaunchLeases>();
    }
    retained->add(std::move(lease));
  };
  for (std::size_t i = 0; i < external_leases.inline_count_; ++i) {
    retain_local(*external_leases.inline_leases_[i]);
  }
  for (auto &lease : external_leases.overflow_leases_) {
    retain_local(lease);
  }
}

storage::ResolvedDenseBinding
Program::resolve_runtime_storage_argument_under_graph_guard(
    const storage::RuntimeStorageArgument &argument) {
  const bool requires_snode_guard =
      argument.descriptor().owner().kind ==
      storage::StorageOwnerKind::kSNodePayload;
  TI_ERROR_IF(active_runtime_resource_graph_program != this ||
                  (requires_snode_guard &&
                   active_snode_tree_lifecycle_program != this),
              "Runtime storage Graph signature resolution requires active "
              "resource ownership and, for Field payloads, an SNodeTree "
              "lifecycle guard");
  NdarrayLaunchLeases ndarray_leases;
  ExternalDenseStorageLaunchLeases external_leases;
  auto binding = resolve_dense_storage_descriptor(
      argument.descriptor(), ndarray_leases, external_leases, &argument);
  TI_ERROR_IF(!ndarray_leases.empty() || !external_leases.empty(),
              "Graph runtime storage was not retained before signature "
              "resolution");
  return binding;
}

void Program::validate_ndarrays_for_external_submission(
    const std::vector<const Ndarray *> &views) {
  validate_ndarrays_for_external_submission(views.data(), views.size());
}

void Program::validate_ndarrays_for_external_submission(
    const Ndarray *const *views,
    std::size_t count) {
  // Callers keep the submission guard alive through a synchronous external
  // operation. The temporary leases prove that every view still belongs to
  // this Program; the live-view lease then remains protected from retire by
  // the same gate until the operation completes.
  // Graph, Texture and GGUI callers hold runtime_resource_submission_mutex_
  // across validation and the synchronous operation.
  // The caller's submission guard keeps the live-view map stable through the
  // external operation. Debug readers may run concurrently, but all writers
  // also require the submission gate before taking ndarray_lifecycle_mutex_.
  TI_ERROR_IF(!ndarray_resources_open_,
              "Cannot use an Ndarray after Program finalize");
  for (std::size_t i = 0; i < count; ++i) {
    const Ndarray *view = views[i];
    if (view == nullptr) {
      continue;
    }
    const auto found = ndarray_views_.find(view);
    TI_ERROR_IF(found == ndarray_views_.end() ||
                    found->second.handle != view->runtime_resource_handle(),
                "Runtime operation references a stale or retired Ndarray");
    TI_ASSERT(found->second.lease && found->second.lease.get() == view &&
              found->second.lease.handle() == found->second.handle);
  }
}

void Program::retain_textures_for_external_submission(
    const std::vector<const Texture *> &views) {
  retain_textures_for_external_submission(views.data(), views.size());
}

void Program::retain_textures_for_external_submission(
    const Texture *const *views,
    std::size_t count) {
  if (!arch_is_gpu(compile_config().arch)) {
    validate_textures_for_external_submission(views, count);
    return;
  }
  auto leases = acquire_texture_leases(views, count);
  if (!leases.empty()) {
    pin_texture_launch_leases(leases);
  }
}

void Program::validate_textures_for_external_submission(
    const std::vector<const Texture *> &views) {
  validate_textures_for_external_submission(views.data(), views.size());
}

void Program::validate_textures_for_external_submission(
    const Texture *const *views,
    std::size_t count) {
  TI_ERROR_IF(!texture_resources_open_,
              "Cannot use a Texture after Program finalize");
  for (std::size_t i = 0; i < count; ++i) {
    const Texture *view = views[i];
    if (view == nullptr) {
      continue;
    }
    const auto found = texture_views_.find(view);
    TI_ERROR_IF(found == texture_views_.end() ||
                    found->second.handle != view->runtime_resource_handle(),
                "Runtime operation references a stale or retired Texture");
    TI_ASSERT(found->second.lease && found->second.lease.get() == view &&
              found->second.lease.handle() == found->second.handle);
  }
}

void Program::resolve_ndarray_launch_context(LaunchContextBuilder &ctx) {
  if (ctx.ndarray_ptrs.empty()) {
    return;
  }
  // Both callers hold runtime_resource_submission_mutex_: ordinary launch owns
  // it in launch_kernel_impl(), while AOT Graph owns an explicit transaction.
  TI_ERROR_IF(!ndarray_resources_open_,
              "Cannot resolve an Ndarray after Program finalize");

  auto resolve_view = [&](Program *owner, const Ndarray *view,
                          RuntimeResourceHandle expected_handle)
      -> const Ndarray * {
    if (view == nullptr) {
      return nullptr;
    }
    TI_ERROR_IF(owner != this,
                "Kernel launch references an Ndarray from another Program");
    if (ordinary_owned_ndarray_fast_path_enabled_) {
      TI_ERROR_IF(expected_handle.index >= ndarray_view_slots_.size(),
                  "Kernel launch references a stale or retired Ndarray");
      const auto &slot = ndarray_view_slots_[expected_handle.index];
      TI_ERROR_IF(slot.view != view || slot.handle != expected_handle ||
                      slot.resource == nullptr,
                  "Kernel launch references a stale or retired Ndarray");
      TI_ASSERT(slot.resource->lease &&
                slot.resource->lease.get() == view &&
                slot.resource->handle == expected_handle);
      if (ordinary_launch_attribution_.enabled) {
        ordinary_launch_attribution_.ndarray_slot_validations.fetch_add(
            1, std::memory_order_relaxed);
      }
      return slot.resource->lease.get();
    }
    const auto found = ndarray_views_.find(view);
    if (ordinary_launch_attribution_.enabled) {
      ordinary_launch_attribution_.ndarray_map_lookups.fetch_add(
          1, std::memory_order_relaxed);
    }
    TI_ERROR_IF(found == ndarray_views_.end() ||
                    found->second.handle != expected_handle,
                "Kernel launch references a stale or retired Ndarray");
    TI_ASSERT(found->second.lease && found->second.lease.get() == view);
    return found->second.lease.get();
  };

  for (const auto &resource_ref : ctx.ndarray_ptrs) {
    const Ndarray *data = resolve_view(resource_ref.owner, resource_ref.data,
                                       resource_ref.data_handle);
    TI_ASSERT(data != nullptr);
    const Ndarray *grad = resolve_view(resource_ref.owner, resource_ref.grad,
                                       resource_ref.grad_handle);
    (void)data;
    (void)grad;
  }
}

void Program::resolve_ndarray_launch_context_under_guard(
    LaunchContextBuilder &ctx) {
  // Caller owns runtime_resource_submission_mutex_ continuously from before
  // handle capture until backend submission. That prevents view retirement,
  // so repeating the lifecycle-map lookup per dispatch would add no safety.
  auto resolve_view = [&](Program *owner, const Ndarray *view,
                          RuntimeResourceHandle expected_handle)
      -> const Ndarray * {
    if (view == nullptr) {
      return nullptr;
    }
    TI_ERROR_IF(owner != this || !expected_handle,
                "Graph launch references an invalid Ndarray owner");
    return view;
  };

  for (const auto &ref : ctx.ndarray_ptrs) {
    const Ndarray *data = resolve_view(ref.owner, ref.data, ref.data_handle);
    TI_ASSERT(data != nullptr);
    const Ndarray *grad = resolve_view(ref.owner, ref.grad, ref.grad_handle);
    (void)data;
    (void)grad;
  }
}

void Program::resolve_runtime_storage_launch_context_under_guard(
    LaunchContextBuilder &ctx) {
  if (ctx.dense_storage_ptrs.empty()) {
    return;
  }
  NdarrayLaunchLeases ndarray_leases;
  ExternalDenseStorageLaunchLeases external_leases;
  resolve_dense_storage_launch_context(ctx, ndarray_leases, external_leases);
  TI_ERROR_IF(!ndarray_leases.empty() || !external_leases.empty(),
              "Graph runtime storage arguments were not retained before "
              "dispatch");
}

void Program::resolve_texture_launch_context(LaunchContextBuilder &ctx) {
  if (ctx.texture_ptrs.empty()) {
    return;
  }
  TI_ERROR_IF(!texture_resources_open_,
              "Cannot resolve a Texture after Program finalize");
  for (const auto &ref : ctx.texture_ptrs) {
    TI_ERROR_IF(ref.owner != this,
                "Kernel launch references a Texture from another Program");
    TI_ERROR_IF(ref.handle.index >= texture_view_slots_.size(),
                "Kernel launch references a stale or retired Texture");
    const auto &slot = texture_view_slots_[ref.handle.index];
    TI_ERROR_IF(slot.view != ref.texture || slot.handle != ref.handle,
                "Kernel launch references a stale or retired Texture");
  }
}

void Program::resolve_texture_launch_context_under_guard(
    LaunchContextBuilder &ctx) {
  for (const auto &ref : ctx.texture_ptrs) {
    TI_ERROR_IF(ref.owner != this || !ref.handle,
                "Graph launch references an invalid Texture owner");
  }
}

Program::NdarrayLaunchLeases Program::acquire_ndarray_launch_leases(
    LaunchContextBuilder &ctx) {
  NdarrayLaunchLeases leases;
  // launch_kernel_impl() owns runtime_resource_submission_mutex_. It excludes
  // create/retire/close and in-flight-map mutation for this entire validation
  // and backend submission interval; avoid a second mutex on every kernel.
  TI_ERROR_IF(!ndarray_resources_open_,
              "Cannot launch a kernel with Ndarray after Program finalize");

  auto acquire_view = [&](Program *owner, const Ndarray *view,
                           RuntimeResourceHandle expected_handle) {
    if (view == nullptr) {
      return;
    }
    TI_ERROR_IF(owner != this,
                "Kernel launch references an Ndarray from another Program");
    const NdarrayResourceView *resource_view = nullptr;
    if (ordinary_owned_ndarray_fast_path_enabled_) {
      TI_ERROR_IF(expected_handle.index >= ndarray_view_slots_.size(),
                  "Kernel launch references a stale or retired Ndarray");
      const auto &slot = ndarray_view_slots_[expected_handle.index];
      TI_ERROR_IF(slot.view != view || slot.handle != expected_handle ||
                      slot.resource == nullptr,
                  "Kernel launch references a stale or retired Ndarray");
      resource_view = slot.resource;
      if (ordinary_launch_attribution_.enabled) {
        ordinary_launch_attribution_.ndarray_slot_validations.fetch_add(
            1, std::memory_order_relaxed);
      }
    } else {
      const auto found = ndarray_views_.find(view);
      if (ordinary_launch_attribution_.enabled) {
        ordinary_launch_attribution_.ndarray_map_lookups.fetch_add(
            1, std::memory_order_relaxed);
      }
      TI_ERROR_IF(found == ndarray_views_.end() ||
                      found->second.handle != expected_handle,
                  "Kernel launch references a stale or retired Ndarray");
      resource_view = &found->second;
    }
    TI_ASSERT(resource_view->lease && resource_view->lease.get() == view &&
              resource_view->lease.handle() == expected_handle);
    if (leases.contains(expected_handle)) {
      return;
    }
    if (ndarray_inflight_leases_.find(ndarray_lease_key(expected_handle)) !=
        ndarray_inflight_leases_.end()) {
      if (ordinary_launch_attribution_.enabled) {
        ordinary_launch_attribution_.ndarray_inflight_reuses.fetch_add(
            1, std::memory_order_relaxed);
      }
      return;
    }
    auto lease = resource_view->lease.clone();
    TI_ERROR_IF(!lease, "Kernel launch could not clone its Ndarray lease");
    if (ordinary_launch_attribution_.enabled) {
      ordinary_launch_attribution_.ndarray_lease_clones.fetch_add(
          1, std::memory_order_relaxed);
    }
    leases.add(std::move(lease));
  };

  for (const auto &resource_ref : ctx.ndarray_ptrs) {
    acquire_view(resource_ref.owner, resource_ref.data,
                 resource_ref.data_handle);
    acquire_view(resource_ref.owner, resource_ref.grad,
                 resource_ref.grad_handle);
  }
  return leases;
}

storage::ResolvedDenseBinding Program::resolve_dense_storage_descriptor(
    const storage::DenseStorageDescriptor &descriptor,
    NdarrayLaunchLeases &ndarray_leases,
    ExternalDenseStorageLaunchLeases &external_leases,
    const storage::RuntimeStorageArgument *runtime_argument) {
  TI_ERROR_IF(!ndarray_resources_open_,
              "Cannot resolve dense storage after Program finalize");

  if (runtime_argument != nullptr) {
    const auto &qualification = runtime_argument->qualification();
    TI_ERROR_IF(&runtime_argument->descriptor() != &descriptor,
                "Runtime storage argument descriptor identity was lost");
    TI_ERROR_IF(
        runtime_argument->requirement().backend != compile_config().arch,
        "Runtime storage argument was qualified for backend {} but "
        "submitted to {}",
        arch_name(runtime_argument->requirement().backend),
        arch_name(compile_config().arch));
    TI_ERROR_IF(!qualification.capabilities.bindable ||
                    !qualification.capabilities.zero_copy_qualified,
                "Runtime storage argument is not zero-copy bindable: {}",
                storage::to_string(qualification.reason));
  }

  auto find_snode = [](SNode *root, int target_id) -> SNode * {
    auto visit = [&](auto &&self, SNode *node) -> SNode * {
      if (node == nullptr) {
        return nullptr;
      }
      if (node->id == target_id) {
        return node;
      }
      for (const auto &child : node->ch) {
        if (SNode *found = self(self, child.get())) {
          return found;
        }
      }
      return nullptr;
    };
    return visit(visit, root);
  };

  const auto &owner = descriptor.owner();
  const auto &properties = descriptor.properties();
  if (owner.kind == storage::StorageOwnerKind::kExternalManaged) {
    TI_ERROR_IF(owner.external_owner_domain !=
                    external_dense_storage_resources_.domain(),
                "External dense storage belongs to another Program");
  } else {
    TI_ERROR_IF(owner.program_domain != runtime_program_generation(),
                "Dense storage binding belongs to another Program generation");
  }
  const bool safe_positive_affine =
      !properties.has_negative_stride && properties.element_contiguous &&
      properties.uniqueness ==
          storage::StorageMappingUniqueness::kProvenUnique;
  TI_ERROR_IF((!properties.ndarray_abi_compatible && !safe_positive_affine) ||
                  properties.reachable_begin < 0 ||
                  properties.reachable_end < properties.reachable_begin ||
                  properties.reachable_begin != descriptor.byte_offset(),
              "Dense storage binding is not a supported unique dense range");
  TI_ERROR_IF(!properties.ndarray_abi_compatible &&
                  owner.kind == storage::StorageOwnerKind::kExternalManaged,
              "Affine external dense storage requires an external access "
              "epoch and is not supported for runtime affine bindings");

  storage::ResolvedDenseBinding binding;
  if (runtime_argument != nullptr) {
    binding.runtime_signature = runtime_argument->stable_signature();
    binding.synchronization_domain_identity =
        runtime_argument->synchronization_domain_identity();
    binding.capabilities = runtime_argument->qualification().capabilities;
  }
  binding.byte_offset = static_cast<std::uint64_t>(properties.reachable_begin);
  binding.byte_size = static_cast<std::uint64_t>(properties.reachable_end -
                                                 properties.reachable_begin);

  if (owner.kind == storage::StorageOwnerKind::kProgramNdarray) {
    const auto handle = owner.ndarray_handle;
    TI_ERROR_IF(handle.index >= ndarray_view_slots_.size(),
                "Dense storage binding references a stale or retired Ndarray");
    const auto &slot = ndarray_view_slots_[handle.index];
    TI_ERROR_IF(slot.view == nullptr || slot.handle != handle ||
                    slot.resource == nullptr,
                "Dense storage binding references a stale or retired Ndarray");
    const Ndarray *array = slot.view;
    if (arch_is_gpu(compile_config().arch) &&
        ndarray_leases.find(handle) == nullptr &&
        ndarray_inflight_leases_.find(ndarray_lease_key(handle)) ==
            ndarray_inflight_leases_.end()) {
      TI_ASSERT(slot.resource->handle == handle && slot.resource->lease);
      auto lease = slot.resource->lease.clone();
      TI_ERROR_IF(!lease,
                  "Dense storage binding could not clone its Ndarray lease");
      ndarray_leases.add(std::move(lease));
    }
    TI_ASSERT(array != nullptr);
    const std::size_t element_size = array->get_element_size();
    const std::size_t element_count = array->get_nelement();
    TI_ERROR_IF(element_size != 0 &&
                    element_count > (std::numeric_limits<std::size_t>::max)() /
                                        element_size,
                "Ndarray byte span overflow while resolving storage");
    const std::size_t allocation_bytes = element_size * element_count;
    TI_ERROR_IF(binding.byte_offset > allocation_bytes ||
                    binding.byte_size > allocation_bytes - binding.byte_offset,
                "Dense storage range exceeds its Ndarray allocation");
    binding.allocation = array->get_device_allocation();
    dense_storage_ndarray_bindings_.fetch_add(1, std::memory_order_relaxed);
  } else if (owner.kind == storage::StorageOwnerKind::kSNodePayload) {
    const int tree_id = owner.tree.tree_id;
    TI_ERROR_IF(
        tree_id < 0 ||
            static_cast<std::size_t>(tree_id) >= snode_trees_.size() ||
            static_cast<std::size_t>(tree_id) >= snode_tree_active_.size() ||
            !snode_tree_active_[tree_id] || snode_trees_[tree_id] == nullptr,
        "Dense storage binding references a retired SNodeTree");
    SNodeTree *tree = snode_trees_[tree_id].get();
    TI_ERROR_IF(tree->generation() != owner.tree.generation,
                "Dense storage binding references a retired SNodeTree "
                "generation");
    TI_ERROR_IF(tree->layout_fingerprint() != owner.tree.layout_fingerprint,
                "Dense storage binding SNodeTree layout has changed");
    SNode *anchor = find_snode(tree->root(), owner.anchor_snode_id);
    TI_ERROR_IF(anchor == nullptr || anchor->type != SNodeType::place,
                "Dense storage binding anchor is no longer available");
    DevicePtr field_ptr;
    const auto arch = compile_config().arch;
    if (arch_is_cpu(arch) || arch == Arch::cuda) {
      field_ptr = get_snode_tree_device_ptr(tree_id).get_ptr(
          dense_snode_member_layout(*anchor).offset);
    } else if (arch == Arch::vulkan) {
      field_ptr = get_snode_tree_device_ptr(tree_id).get_ptr(
          get_field_in_tree_offset(tree_id, anchor));
    } else {
      field_ptr = get_dense_field_device_ptr(anchor);
    }
    const std::uint64_t payload_begin = owner.snode_payload_byte_begin;
    const std::uint64_t payload_end = owner.snode_payload_byte_end;
    TI_ERROR_IF(field_ptr.offset != payload_begin,
                "Dense storage binding base no longer matches its SNode "
                "layout");
    TI_ERROR_IF(payload_end < payload_begin ||
                    binding.byte_offset < payload_begin ||
                    binding.byte_offset > payload_end ||
                    binding.byte_size > payload_end - binding.byte_offset,
                "Dense storage range exceeds its SNode payload");
    binding.allocation = DeviceAllocation{field_ptr.device, field_ptr.alloc_id};
    dense_storage_field_bindings_.fetch_add(1, std::memory_order_relaxed);
  } else if (owner.kind == storage::StorageOwnerKind::kExternalManaged) {
    const auto handle = external_dense_storage_handle(owner);
    TI_ERROR_IF(!handle, "External dense storage belongs to another Program");
    ExternalDenseStorageResource *resource = external_leases.find(handle);
    if (resource == nullptr) {
      // An inflight lease keeps retired storage physically alive, but must not
      // make a retired generation eligible for a new submission. Acquire from
      // the registry first to validate the current live state, then reuse the
      // existing ownership only as a launch-time optimization.
      auto [result, lease] = external_dense_storage_resources_.acquire(handle);
      TI_ERROR_IF(
          result != ExternalDenseStorageRegistry::Result::kSuccess || !lease,
          "External dense storage is stale or retired");
      if (active_runtime_resource_graph_program == this &&
          active_runtime_resource_graph_scope->external_storage_leases_) {
        resource = active_runtime_resource_graph_scope->external_storage_leases_
                       ->find(handle);
      }
      if (resource == nullptr) {
        const auto inflight = external_dense_storage_inflight_leases_.find(
            external_dense_storage_lease_key(handle));
        if (inflight != external_dense_storage_inflight_leases_.end()) {
          resource = inflight->second.get();
        } else {
          external_leases.add(std::move(lease));
          resource = external_leases.find(handle);
        }
      }
    }
    TI_ERROR_IF(resource == nullptr,
                "External dense storage lease was not acquired");
    if (runtime_argument != nullptr &&
        runtime_argument->synchronization_domain_identity() != 0) {
      TI_ERROR_IF(!resource->synchronization_domain ||
                      resource->synchronization_domain->identity() !=
                          runtime_argument->synchronization_domain_identity(),
                  "External dense storage synchronization domain is stale or "
                  "mismatched");
    }
    external_leases.track_synchronization_domain(
        resource->synchronization_domain);
    TI_ERROR_IF(binding.byte_offset > resource->allocation_bytes ||
                    binding.byte_size >
                        resource->allocation_bytes - binding.byte_offset,
                "Dense storage range exceeds its external allocation");
    binding.allocation = resource->allocation;
    dense_storage_external_bindings_.fetch_add(1, std::memory_order_relaxed);
  } else {
    TI_ERROR("Dense storage binding does not accept this owner kind");
  }

  binding.valid = true;
  dense_storage_resolved_bindings_.fetch_add(1, std::memory_order_relaxed);
  dense_storage_resolved_bytes_.fetch_add(binding.byte_size,
                                          std::memory_order_relaxed);
  return binding;
}

void Program::resolve_dense_storage_launch_context(
    LaunchContextBuilder &ctx,
    NdarrayLaunchLeases &ndarray_leases,
    ExternalDenseStorageLaunchLeases &external_leases) {
  bool resolved_here = false;
  for (std::size_t i = 0; i < ctx.dense_storage_ptrs.size(); ++i) {
    auto &resource = ctx.dense_storage_ptrs[i];
    TI_ERROR_IF(resource.descriptor == nullptr,
                "Dense storage launch context lost its descriptor");
    if (resource.resolved.valid) {
      continue;
    }
    ctx.set_resolved_dense_storage(
        i, resolve_dense_storage_descriptor(*resource.descriptor,
                                            ndarray_leases, external_leases,
                                            resource.runtime_argument));
    resolved_here = true;
  }
  if (resolved_here) {
    dense_storage_direct_submissions_.fetch_add(1, std::memory_order_relaxed);
  }
}

Program::DenseStorageBorrow Program::borrow_dense_storage(
    const storage::DenseStorageDescriptor &descriptor,
    const std::shared_ptr<RuntimeClient> &client) {
  std::optional<SNodeTreeLifecycleReadGuard> tree_guard;
  if (active_snode_tree_lifecycle_program != this)
    tree_guard.emplace(acquire_snode_tree_lifecycle_read_guard());
  auto resource_guard = acquire_runtime_resource_submission_guard();
  ensure_runtime_submission_allowed("borrow dense storage");
  const auto &owner = descriptor.owner();
  TI_ERROR_IF(
      !client || (owner.kind != storage::StorageOwnerKind::kProgramNdarray &&
                  owner.kind != storage::StorageOwnerKind::kSNodePayload &&
                  owner.kind != storage::StorageOwnerKind::kExternalManaged),
      "Dense storage borrowing requires a live managed range");
  const auto &properties = descriptor.properties();
  const auto arch = compile_config().arch;
  const bool record_view =
      (arch_is_cpu(arch) || arch == Arch::cuda ||
       (arch == Arch::vulkan && properties.compact_contiguous)) &&
      owner.kind == storage::StorageOwnerKind::kSNodePayload &&
      (properties.single_record_stride_compatible ||
       properties.compact_contiguous) &&
      properties.element_contiguous && !properties.has_negative_stride &&
      properties.uniqueness == storage::StorageMappingUniqueness::kProvenUnique;
  TI_ERROR_IF(
      !(properties.ndarray_abi_compatible && properties.compact_contiguous &&
        properties.canonical_aos) && !record_view,
      "Dense storage borrowing requires a compact read-write AOS range or a qualified SNode record");
  TI_ERROR_IF(
      !properties.element_contiguous ||
          descriptor.access() != storage::StorageAccess::kReadWrite,
      "Dense storage borrowing requires a compact read-write AOS range or a qualified SNode record");
  NdarrayLaunchLeases arrays;
  ExternalDenseStorageLaunchLeases external;
  const auto binding =
      resolve_dense_storage_descriptor(descriptor, arrays, external);
  DenseStorageBorrow result{
      binding.allocation, binding.byte_offset, binding.byte_size, {}};
  if (owner.kind == storage::StorageOwnerKind::kProgramNdarray) {
    // Launch resolution may reuse an inflight lease. A cold borrower instead
    // owns its own reference, independently of default-stream completion.
    auto lease = acquire_ndarray_external_lease(owner.ndarray_handle);
    TI_ERROR_IF(!lease, "Cannot retain borrowed ndarray storage");
    result.lease = std::make_shared<NdarrayResourceLease>(std::move(lease));
  } else if (owner.kind == storage::StorageOwnerKind::kExternalManaged) {
    auto [status, lease] = external_dense_storage_resources_.acquire(
        external_dense_storage_handle(owner));
    TI_ERROR_IF(status != ExternalDenseStorageRegistry::Result::kSuccess ||
                    !lease || !lease->synchronization_domain,
                "External borrowing requires live synchronized storage");
    bool qualified = compile_config().arch == Arch::cuda;
#ifdef TI_WITH_VULKAN
    if (compile_config().arch == Arch::vulkan) {
      auto imported = std::dynamic_pointer_cast<vulkan::VulkanExternalBufferOwner>(
          lease->synchronization_domain);
      qualified = imported && imported->ndarray_allocation() == binding.allocation;
      if (auto display =
              std::dynamic_pointer_cast<vulkan::VulkanDisplayBufferOwner>(
                  lease->synchronization_domain)) {
        qualified = display->selection().program_owner ==
                        runtime_fault_domain_->program_domain() &&
                    display->ndarray_allocation() == binding.allocation;
      }
    }
#endif
    TI_ERROR_IF(!qualified,
                "External borrowing requires qualified CUDA or Vulkan storage");
    result.external_access = lease->synchronization_domain;
    result.lease =
        std::make_shared<ExternalDenseStorageLease>(std::move(lease));
    retain_external_storage_client(client, owner);
  } else {
    retain_runtime_client(client, {owner.tree});
  }
  return result;
}

std::shared_ptr<PreparedNativeStorage> Program::prepare_native_storage(
    const std::vector<const storage::DenseStorageDescriptor *> &descriptors,
    const std::vector<bool> &writable) {
  TI_ERROR_IF(descriptors.size() != writable.size(),
              "Native storage access coverage is inconsistent.");
  std::optional<SNodeTreeLifecycleReadGuard> lifecycle_guard;
  if (active_snode_tree_lifecycle_program != this) {
    lifecycle_guard.emplace(acquire_snode_tree_lifecycle_read_guard());
  }
  auto submission_guard = acquire_runtime_resource_submission_guard();
  auto plan = std::make_shared<PreparedNativeStorage>();
  plan->owner_ = this;
  plan->program_generation_ = runtime_program_generation();
  plan->validated_tree_epoch_ = snode_tree_mutation_epoch();
  NdarrayLaunchLeases ndarray_leases;
  ExternalDenseStorageLaunchLeases external_leases;
  for (std::size_t i = 0; i < descriptors.size(); ++i) {
    TI_ERROR_IF(!descriptors[i], "Native storage descriptor is missing.");
    const auto &descriptor = *descriptors[i];
    storage::RuntimeStorageRequirement requirement;
    requirement.backend = compile_config().arch;
    requirement.consumer = storage::RuntimeStorageConsumer::kNativeConsumer;
    requirement.mode = storage::RuntimeStorageMode::kReplay;
    requirement.dense.require_unique_mapping = true;
    requirement.dense.require_writable = writable[i];
    storage::RuntimeStorageArgument argument(descriptor, requirement);
    TI_ERROR_IF(
        !argument.qualification().capabilities.replayable ||
            !argument.qualification().capabilities.zero_copy_qualified ||
            !descriptor.properties().compact_contiguous,
        "Native storage requires a compact, unique, program-owned "
        "dense range: {}.",
        storage::to_string(argument.qualification().reason));
    const auto binding = resolve_dense_storage_descriptor(
        argument.descriptor(), ndarray_leases, external_leases, &argument);
    plan->bindings_.push_back({binding.device_ptr(), binding.byte_size});
    const auto &owner = descriptor.owner();
    if (owner.kind == storage::StorageOwnerKind::kProgramNdarray) {
      if (std::find(plan->ndarray_handles_.begin(),
                    plan->ndarray_handles_.end(),
                    owner.ndarray_handle) == plan->ndarray_handles_.end()) {
        plan->ndarray_handles_.push_back(owner.ndarray_handle);
      }
    } else if (owner.kind == storage::StorageOwnerKind::kSNodePayload) {
      const auto found = std::find_if(
          plan->trees_.begin(), plan->trees_.end(),
          [&](const auto &tree) { return tree.tree_id == owner.tree.tree_id; });
      if (found == plan->trees_.end()) {
        plan->trees_.push_back(owner.tree);
      }
    } else {
      TI_ERROR("Native storage does not support external allocation owners.");
    }
  }
  // The plan owns metadata only. There is no upload, submission, allocation,
  // or in-flight lease pinning at this preparation boundary.
  return plan;
}

void Program::with_prepared_native_storage(
    const PreparedNativeStorage &plan,
    const std::function<void()> &submit) {
  std::optional<SNodeTreeLifecycleReadGuard> lifecycle_guard;
  if (!plan.trees_.empty() && active_snode_tree_lifecycle_program != this) {
    lifecycle_guard.emplace(acquire_snode_tree_lifecycle_read_guard());
  }
  auto submission_guard = acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(plan.owner_ != this ||
                  plan.program_generation_ != runtime_program_generation(),
              "Prepared native storage belongs to another runtime.");
  if (!plan.trees_.empty() &&
      plan.validated_tree_epoch_ != snode_tree_mutation_epoch()) {
    validate_snode_tree_dependencies(plan.trees_, "prepared native storage");
    plan.validated_tree_epoch_ = snode_tree_mutation_epoch();
  }
  NdarrayLaunchLeases leases;
  for (const auto handle : plan.ndarray_handles_) {
    TI_ERROR_IF(handle.index >= ndarray_view_slots_.size(),
                "Prepared native storage references a retired ndarray.");
    const auto &slot = ndarray_view_slots_[handle.index];
    TI_ERROR_IF(slot.handle != handle || !slot.view || !slot.resource,
                "Prepared native storage references a retired ndarray.");
    if (ndarray_inflight_leases_.find(ndarray_lease_key(handle)) ==
        ndarray_inflight_leases_.end()) {
      auto lease = slot.resource->lease.clone();
      TI_ERROR_IF(!lease, "Cannot retain prepared native storage.");
      leases.add(std::move(lease));
    }
  }
  // Pin before a callback that can partially submit and then throw. Existing
  // completion/fault/reset paths own release; no success-path synchronization.
  if (!leases.empty()) {
    pin_ndarray_launch_leases(leases);
  }
  submit();
}

void Program::with_resolved_dense_storage_bindings(
    const std::vector<const storage::DenseStorageDescriptor *> &descriptors,
    const DenseStorageBindingCallback &callback) {
  ensure_runtime_submission_allowed("dense storage submission");
  TI_ERROR_IF(descriptors.empty() || !callback,
              "Dense storage submission requires descriptors and a callback");
  std::optional<SNodeTreeLifecycleReadGuard> lifecycle_guard;
  if (active_snode_tree_lifecycle_program != this) {
    lifecycle_guard.emplace(acquire_snode_tree_lifecycle_read_guard());
  }
  std::lock_guard<std::recursive_mutex> resource_submission_lock(
      runtime_resource_submission_mutex_);
  NdarrayLaunchLeases ndarray_leases;
  ExternalDenseStorageLaunchLeases external_leases;
  std::vector<storage::ResolvedDenseBinding> bindings;
  bindings.reserve(descriptors.size());
  for (const auto *descriptor : descriptors) {
    TI_ERROR_IF(descriptor == nullptr,
                "Dense storage submission received a null descriptor");
    bindings.push_back(resolve_dense_storage_descriptor(
        *descriptor, ndarray_leases, external_leases));
  }
  dense_storage_direct_submissions_.fetch_add(1, std::memory_order_relaxed);
  // Resolved allocations are submission-scoped capabilities. The callback
  // may enqueue backend work, but must not retain a binding after returning.
  // GPU owner leases are pinned before this transaction unlocks and are then
  // released by RuntimeCompletion or synchronize/finalize.
  ExternalAccessEpoch external_access_epoch;
  begin_external_access_epoch(external_access_epoch, external_leases);
  try {
    callback(bindings.data(), bindings.size());
    external_access_epoch.release();
    if (arch_is_gpu(compile_config().arch)) {
      if (!ndarray_leases.empty()) {
        pin_ndarray_launch_leases(ndarray_leases);
      }
      if (!external_leases.empty()) {
        pin_external_dense_storage_launch_leases(external_leases);
      }
    }
  } catch (...) {
    const std::exception_ptr submission_error = std::current_exception();
    try {
      external_access_epoch.release();
    } catch (...) {
    }
    if (arch_is_gpu(compile_config().arch)) {
      try {
        program_impl_->synchronize();
        release_completed_ndarray_leases();
        release_completed_external_dense_storage_leases();
        release_completed_vulkan_native_resources();
      } catch (...) {
      }
    }
    std::rethrow_exception(submission_error);
  }
}

void Program::with_resolved_runtime_storage_arguments(
    const std::vector<const storage::RuntimeStorageArgument *> &arguments,
    const DenseStorageBindingCallback &callback) {
  ensure_runtime_submission_allowed("runtime storage submission");
  TI_ERROR_IF(arguments.empty() || !callback,
              "Runtime storage submission requires arguments and a callback");
  std::optional<SNodeTreeLifecycleReadGuard> lifecycle_guard;
  if (active_snode_tree_lifecycle_program != this) {
    lifecycle_guard.emplace(acquire_snode_tree_lifecycle_read_guard());
  }
  std::lock_guard<std::recursive_mutex> resource_submission_lock(
      runtime_resource_submission_mutex_);
  NdarrayLaunchLeases ndarray_leases;
  ExternalDenseStorageLaunchLeases external_leases;
  std::vector<storage::ResolvedDenseBinding> bindings;
  bindings.reserve(arguments.size());
  for (const auto *argument : arguments) {
    TI_ERROR_IF(argument == nullptr,
                "Runtime storage submission received a null argument");
    bindings.push_back(resolve_dense_storage_descriptor(
        argument->descriptor(), ndarray_leases, external_leases, argument));
  }
  dense_storage_direct_submissions_.fetch_add(1, std::memory_order_relaxed);
  ExternalAccessEpoch external_access_epoch;
  begin_external_access_epoch(external_access_epoch, external_leases);
  try {
    callback(bindings.data(), bindings.size());
    external_access_epoch.release();
    if (arch_is_gpu(compile_config().arch)) {
      if (!ndarray_leases.empty()) {
        pin_ndarray_launch_leases(ndarray_leases);
      }
      if (!external_leases.empty()) {
        pin_external_dense_storage_launch_leases(external_leases);
      }
    }
  } catch (...) {
    const std::exception_ptr submission_error = std::current_exception();
    try {
      external_access_epoch.release();
    } catch (...) {
    }
    if (arch_is_gpu(compile_config().arch)) {
      try {
        program_impl_->synchronize();
        release_completed_ndarray_leases();
        release_completed_external_dense_storage_leases();
        release_completed_vulkan_native_resources();
      } catch (...) {
      }
    }
    std::rethrow_exception(submission_error);
  }
}

intptr_t Program::get_dense_storage_data_ptr_as_int(
    const storage::ResolvedDenseBinding &binding) {
  TI_ERROR_IF(!binding.valid,
              "Cannot access an unresolved dense storage binding");
  if (!arch_is_cpu(compile_config().arch) &&
      compile_config().arch != Arch::cuda &&
      compile_config().arch != Arch::amdgpu) {
    return 0;
  }
  auto *base = program_impl_->get_device_alloc_info_ptr(binding.allocation);
  TI_ERROR_IF(base == nullptr && binding.byte_size != 0,
              "Dense storage binding resolved to a null device address");
  if (base == nullptr) {
    return 0;
  }
  return reinterpret_cast<intptr_t>(
      reinterpret_cast<std::uint8_t *>(base) + binding.byte_offset);
}

Program::TextureLaunchLeases Program::acquire_texture_launch_leases(
    LaunchContextBuilder &ctx) {
  TextureLaunchLeases leases;
  TI_ERROR_IF(!texture_resources_open_,
              "Cannot launch a kernel with Texture after Program finalize");
  for (const auto &ref : ctx.texture_ptrs) {
    TI_ERROR_IF(ref.owner != this,
                "Kernel launch references a Texture from another Program");
    TI_ERROR_IF(ref.handle.index >= texture_view_slots_.size(),
                "Kernel launch references a stale or retired Texture");
    const auto &slot = texture_view_slots_[ref.handle.index];
    TI_ERROR_IF(slot.view != ref.texture || slot.handle != ref.handle,
                "Kernel launch references a stale or retired Texture");
    if (leases.contains(ref.handle) ||
        texture_inflight_leases_.find(texture_lease_key(ref.handle)) !=
            texture_inflight_leases_.end()) {
      continue;
    }
    const auto found = texture_views_.find(ref.texture);
    TI_ASSERT(found != texture_views_.end() &&
              found->second.handle == ref.handle);
    const TextureResourceView &resource_view = found->second;
    TI_ASSERT(resource_view.lease &&
              resource_view.lease.get() == ref.texture &&
              resource_view.lease.handle() == ref.handle);
    auto lease = resource_view.lease.clone();
    TI_ERROR_IF(!lease, "Kernel launch could not clone its Texture lease");
    leases.add(std::move(lease));
  }
  return leases;
}

void Program::pin_argpack_launch_leases(ArgPackLaunchLeases &leases) {
  std::lock_guard<std::mutex> lock(argpack_lifecycle_mutex_);
  auto pin_lease = [&](ArgPackResourceLease &lease) {
    if (!lease) {
      return;
    }
    const std::uint64_t key = argpack_lease_key(lease.handle());
    if (argpack_inflight_leases_.find(key) ==
        argpack_inflight_leases_.end()) {
      argpack_inflight_leases_.emplace(key, std::move(lease));
    }
  };
  for (std::size_t i = 0; i < leases.inline_count_; ++i) {
    pin_lease(*leases.inline_leases_[i]);
  }
  for (auto &lease : leases.overflow_leases_) {
    pin_lease(lease);
  }
}

void Program::pin_ndarray_launch_leases(NdarrayLaunchLeases &leases) {
  std::lock_guard<std::mutex> lock(ndarray_lifecycle_mutex_);
  auto pin_lease = [&](NdarrayResourceLease &lease) {
    if (!lease) {
      return;
    }
    const std::uint64_t key = ndarray_lease_key(lease.handle());
    if (ndarray_inflight_leases_.find(key) ==
        ndarray_inflight_leases_.end()) {
      ndarray_inflight_leases_.emplace(key, std::move(lease));
      if (ordinary_launch_attribution_.enabled) {
        ordinary_launch_attribution_.ndarray_pins.fetch_add(
            1, std::memory_order_relaxed);
      }
    }
  };
  for (std::size_t i = 0; i < leases.inline_count_; ++i) {
    pin_lease(*leases.inline_leases_[i]);
  }
  for (auto &lease : leases.overflow_leases_) {
    pin_lease(lease);
  }
}

void Program::pin_texture_launch_leases(TextureLaunchLeases &leases) {
  std::lock_guard<std::mutex> lock(texture_lifecycle_mutex_);
  auto pin_lease = [&](TextureResourceLease &lease) {
    if (!lease) {
      return;
    }
    const std::uint64_t key = texture_lease_key(lease.handle());
    if (texture_inflight_leases_.find(key) ==
        texture_inflight_leases_.end()) {
      texture_inflight_leases_.emplace(key, std::move(lease));
    }
  };
  for (std::size_t i = 0; i < leases.inline_count_; ++i) {
    pin_lease(*leases.inline_leases_[i]);
  }
  for (auto &lease : leases.overflow_leases_) {
    pin_lease(lease);
  }
}

void Program::pin_external_dense_storage_launch_leases(
    ExternalDenseStorageLaunchLeases &leases) {
  std::lock_guard<std::mutex> lock(external_dense_storage_lifecycle_mutex_);
  auto pin_lease = [&](ExternalDenseStorageLease &lease) {
    if (!lease) {
      return;
    }
    const auto &domain = lease.get()->synchronization_domain;
    if (domain && domain->retirement_waits_for_consumer()) {
      return;
    }
    const auto key = external_dense_storage_lease_key(lease.handle());
    if (external_dense_storage_inflight_leases_.find(key) ==
        external_dense_storage_inflight_leases_.end()) {
      external_dense_storage_inflight_leases_.emplace(key, std::move(lease));
    }
  };
  for (std::size_t i = 0; i < leases.inline_count_; ++i) {
    pin_lease(*leases.inline_leases_[i]);
  }
  for (auto &lease : leases.overflow_leases_) {
    pin_lease(lease);
  }
}

void Program::begin_external_access_epoch(
    ExternalAccessEpoch &epoch,
    const ExternalDenseStorageLaunchLeases &leases) {
  const auto &domains = leases.synchronization_domains();
  if (domains.empty()) {
    return;
  }
  ExternalStreamDomain stream;
  if (arch_is_cpu(compile_config().arch)) {
    stream = ExternalStreamDomain::host(runtime_program_generation());
  } else if (compile_config().arch == Arch::cuda) {
    stream = ExternalStreamDomain::cuda(runtime_program_generation(), 1);
  } else {
    TI_ERROR("External synchronization is unsupported on backend {}",
             arch_name(compile_config().arch));
  }
  epoch = ExternalAccessEpoch(domains, stream);
}

}  // namespace taichi::lang
