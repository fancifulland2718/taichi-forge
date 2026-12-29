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
#include "taichi/program/primitives/program_primitive_support.h"

namespace taichi::lang {
using namespace primitive_detail;

namespace {
struct CpuCopyTaskContext {
  uint8_t *dst{nullptr};
  const uint8_t *src{nullptr};
  std::size_t bytes{0};
  int num_threads{1};
};

struct CpuDenseFieldCopyTaskContext {
  uint8_t *dst{nullptr};
  const uint8_t *src{nullptr};
  std::size_t item_bytes{0};
  std::size_t dst_stride{0};
  std::size_t src_stride{0};
  std::size_t n{0};
  int num_threads{1};
};

template <typename T>
struct CpuDenseFieldFillTaskContext {
  uint8_t *data{nullptr};
  std::size_t stride{sizeof(T)};
  T value{};
  std::size_t n{0};
  int num_threads{1};
};

template <typename T>
void cpu_dense_field_fill_task(void *raw_ctx,
                               int /*thread_id*/,
                               int task_id) {
  auto *ctx = static_cast<CpuDenseFieldFillTaskContext<T> *>(raw_ctx);
  const int tid = task_id;
  const std::size_t begin =
      ctx->n * static_cast<std::size_t>(tid) /
      static_cast<std::size_t>(ctx->num_threads);
  const std::size_t end =
      ctx->n * static_cast<std::size_t>(tid + 1) /
      static_cast<std::size_t>(ctx->num_threads);
  if (ctx->stride == sizeof(T)) {
    auto *data = reinterpret_cast<T *>(ctx->data);
    std::fill(data + begin, data + end, ctx->value);
    return;
  }
  for (std::size_t i = begin; i < end; ++i) {
    *reinterpret_cast<T *>(ctx->data + i * ctx->stride) = ctx->value;
  }
}

template <typename T>
void cpu_fill_dense_field_typed(uint8_t *dst_ptr,
                                std::size_t dst_stride,
                                std::size_t n,
                                uint64_t value_bits,
                                int max_threads) {
  T value{};
  std::memcpy(&value, &value_bits, sizeof(T));
  // Contiguous std::fill is bandwidth bound. Avoid waking the pool for
  // cache-sized spans and give each worker at least 1 MiB of stores.
  constexpr std::size_t items_per_mib = (1 << 20) / sizeof(T);
  std::size_t chunks = (n + 32767) / 32768;
  if (dst_stride == sizeof(T)) {
    chunks = n <= 2 * items_per_mib ? 1 : n / items_per_mib;
  }
  const int target_threads = static_cast<int>(
      std::min<std::size_t>(chunks, static_cast<std::size_t>(max_threads)));
  if (cpu_use_parallel_simple_loop(n, target_threads)) {
    CpuDenseFieldFillTaskContext<T> ctx;
    ctx.data = dst_ptr;
    ctx.stride = dst_stride;
    ctx.value = value;
    ctx.n = n;
    ctx.num_threads = target_threads;
    auto pool = get_cpu_primitive_thread_pool(max_threads);
    pool->run(target_threads, target_threads, &ctx,
             cpu_dense_field_fill_task<T>);
    return;
  }
  if (dst_stride == sizeof(T)) {
    auto *data = reinterpret_cast<T *>(dst_ptr);
    std::fill(data, data + n, value);
    return;
  }
  for (std::size_t i = 0; i < n; ++i) {
    *reinterpret_cast<T *>(dst_ptr + i * dst_stride) = value;
  }
}

void cpu_copy_task(void *raw_ctx, int /*thread_id*/, int task_id) {
  auto *ctx = static_cast<CpuCopyTaskContext *>(raw_ctx);
  const int tid = task_id;
  const std::size_t begin =
      ctx->bytes * static_cast<std::size_t>(tid) /
      static_cast<std::size_t>(ctx->num_threads);
  const std::size_t end =
      ctx->bytes * static_cast<std::size_t>(tid + 1) /
      static_cast<std::size_t>(ctx->num_threads);
  std::memcpy(ctx->dst + begin, ctx->src + begin, end - begin);
}

void cpu_dense_field_copy_task(void *raw_ctx,
                               int /*thread_id*/,
                               int task_id) {
  auto *ctx = static_cast<CpuDenseFieldCopyTaskContext *>(raw_ctx);
  const int tid = task_id;
  const std::size_t begin =
      ctx->n * static_cast<std::size_t>(tid) /
      static_cast<std::size_t>(ctx->num_threads);
  const std::size_t end =
      ctx->n * static_cast<std::size_t>(tid + 1) /
      static_cast<std::size_t>(ctx->num_threads);
  for (std::size_t i = begin; i < end; ++i) {
    std::memcpy(ctx->dst + i * ctx->dst_stride,
                ctx->src + i * ctx->src_stride, ctx->item_bytes);
  }
}

void enqueue_vulkan_readback(
    Program *program,
    std::vector<std::pair<DevicePtr, std::size_t>> ranges,
    DeviceAllocation target,
    std::size_t bytes) {
  program->enqueue_compute_op_lambda(
      [ranges = std::move(ranges), target, bytes](Device *, CommandList *cmd) {
        cmd->memory_barrier();
        std::size_t offset = 0;
        for (const auto &[source, size] : ranges) {
          if (size)
            cmd->buffer_copy(target.get_ptr(offset), source, size);
          offset += size;
        }
        // Complete transfer reads before a later dispatch overwrites a source.
        cmd->memory_barrier();
        cmd->buffer_transition(
            target.get_ptr(), bytes,
            {BufferBarrierStage::Transfer, BufferBarrierAccess::TransferWrite,
             BufferBarrierStage::Host, BufferBarrierAccess::HostRead});
      },
      {});
}

}  // namespace

uint64 Program::fetch_result_uint64(int i) {
  return program_impl_->fetch_result_uint64(i, result_buffer);
}

void Program::fill_ndarray_fast_u32(Ndarray *ndarray, uint32_t val) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!ndarray, "fill_ndarray_fast_u32 received a null ndarray.");
  auto leases = acquire_ndarray_leases({ndarray});
  const std::size_t bytes =
      ndarray->get_nelement() * ndarray->get_element_size();
  if (bytes == 0) {
    return;
  }
  if (compile_config().arch == Arch::vulkan) {
    const DeviceAllocation alloc = ndarray->ndarray_alloc_;
    enqueue_compute_op_lambda(
        [alloc, bytes, val](Device * /*device*/, CommandList *cmdlist) {
          cmdlist->buffer_fill(alloc.get_ptr(0), bytes, val);
          cmdlist->buffer_barrier(alloc);
        },
        {});
    return;
  }
  if (compile_config().arch == Arch::cuda && val == 0 &&
      bytes % sizeof(uint32_t) != 0) {
#ifdef TI_WITH_CUDA
    auto *raw_ptr =
        program_impl_->get_device_alloc_info_ptr(ndarray->ndarray_alloc_);
    TI_ERROR_IF(!raw_ptr, "CUDA ndarray fill received a null data pointer.");
    auto context_guard = CUDAContext::get_instance().get_guard();
    CUDADriver::get_instance().memset(reinterpret_cast<void *>(raw_ptr), 0,
                                      bytes);
    return;
#else
    TI_NOT_IMPLEMENTED;
#endif
  }
  if (arch_is_cpu(compile_config().arch)) {
    auto *raw_ptr =
        program_impl_->get_device_alloc_info_ptr(ndarray->ndarray_alloc_);
    TI_ERROR_IF(!raw_ptr, "CPU ndarray fill received a null data pointer.");
    if (val == 0) {
      std::memset(raw_ptr, 0, bytes);
      return;
    }
    cpu_fill_dense_field_typed<uint32_t>(
        reinterpret_cast<uint8_t *>(raw_ptr), sizeof(uint32_t),
        bytes / sizeof(uint32_t), val,
        std::max(1, static_cast<int>(compile_config().cpu_max_num_threads)));
    return;
  }
  // This is a temporary solution to bypass device api on LLVM backends.
  program_impl_->fill_ndarray(
      ndarray->ndarray_alloc_, bytes / sizeof(uint32_t), val);
}

RuntimeCompletion Program::submit_vulkan_readback(
    const std::vector<const Ndarray *> &sources,
    Ndarray *staging) {
  auto guard = acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(
      compile_config().arch != Arch::vulkan || !staging || sources.empty(),
      "Batched readback requires Vulkan sources and host-readable staging");
  auto owners = sources;
  owners.push_back(staging);
  auto leases = acquire_ndarray_leases(owners);
  TI_ERROR_IF(!staging->is_host_readable(),
              "Readback staging must be host readable");
  const auto capacity = staging->get_nelement() * staging->get_element_size();
  std::vector<std::pair<DevicePtr, std::size_t>> ranges;
  std::size_t bytes = 0;
  for (const auto *source : sources) {
    TI_ERROR_IF(!source || source == staging,
                "Invalid batched readback source");
    const auto size = source->get_nelement() * source->get_element_size();
    TI_ERROR_IF(size > capacity - bytes, "Readback exceeds staging capacity");
    ranges.emplace_back(source->ndarray_alloc_.get_ptr(), size);
    bytes += size;
  }
  TI_ERROR_IF(bytes != capacity || !bytes, "Readback staging size mismatch");
  const auto target = staging->ndarray_alloc_;
  pin_ndarray_launch_leases(leases);
  enqueue_vulkan_readback(this, std::move(ranges), target, bytes);
  mark_runtime_submission_pending();
  return record_runtime_completion();
}

void Program::copy_ndarray_fast(Ndarray *dst, Ndarray *src) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  TI_ERROR_IF(!dst || !src, "copy_ndarray_fast received a null ndarray.");
  auto leases = acquire_ndarray_leases({dst, src});
  const std::size_t dst_bytes = dst->get_nelement() * dst->get_element_size();
  const std::size_t src_bytes = src->get_nelement() * src->get_element_size();
  TI_ERROR_IF(dst_bytes != src_bytes,
              "copy_ndarray_fast requires source and destination to have the "
              "same byte size.");
  if (dst_bytes == 0 || dst == src) {
    return;
  }
  ScopedRuntimeTransferStatistics transfer_statistics(
      this, RuntimeTransferKind::kDeviceToDevice, dst_bytes);

  if (compile_config().arch == Arch::vulkan) {
    const DeviceAllocation dst_alloc = dst->ndarray_alloc_;
    const DeviceAllocation src_alloc = src->ndarray_alloc_;
    if (!leases.empty()) {
      pin_ndarray_launch_leases(leases);
    }
    enqueue_compute_op_lambda(
        [dst_alloc, src_alloc, dst_bytes](Device * /*device*/,
                                          CommandList *cmdlist) {
          cmdlist->buffer_copy(dst_alloc.get_ptr(0), src_alloc.get_ptr(0),
                               dst_bytes);
          cmdlist->buffer_barrier(dst_alloc);
        },
        {});
    mark_runtime_submission_pending();
    return;
  }

  if (arch_is_cpu(compile_config().arch)) {
    auto *dst_ptr = reinterpret_cast<uint8_t *>(
        program_impl_->get_device_alloc_info_ptr(dst->ndarray_alloc_));
    auto *src_ptr = reinterpret_cast<const uint8_t *>(
        program_impl_->get_device_alloc_info_ptr(src->ndarray_alloc_));
    TI_ERROR_IF(!dst_ptr || !src_ptr,
                "CPU ndarray copy received a null data pointer.");
    const int max_threads =
        std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
    const std::size_t chunk_bytes =
        dst_bytes <= (4 << 20) ? (1 << 20) : (256 << 10);
    const int target_threads = static_cast<int>(
        std::min<std::size_t>((dst_bytes + chunk_bytes - 1) / chunk_bytes,
                              static_cast<std::size_t>(max_threads)));
    if (dst_bytes >= (1 << 20) && target_threads > 1) {
      CpuCopyTaskContext ctx;
      ctx.dst = dst_ptr;
      ctx.src = src_ptr;
      ctx.bytes = dst_bytes;
      ctx.num_threads = target_threads;
      auto pool = get_cpu_primitive_thread_pool(max_threads);
      pool->run(target_threads, target_threads, &ctx, cpu_copy_task);
      return;
    }
    std::memcpy(dst_ptr, src_ptr, dst_bytes);
    return;
  }

  if (compile_config().arch == Arch::cuda ||
      compile_config().arch == Arch::amdgpu) {
    Device::memcpy_direct(dst->ndarray_alloc_.get_ptr(0),
                          src->ndarray_alloc_.get_ptr(0), dst_bytes);
    return;
  }

  Stream *stream = program_impl_->get_compute_device()->get_compute_stream();
  auto [cmdlist, res] = stream->new_command_list_unique();
  TI_ASSERT(res == RhiResult::success);
  cmdlist->buffer_copy(dst->ndarray_alloc_.get_ptr(0),
                       src->ndarray_alloc_.get_ptr(0), dst_bytes);
  stream->submit_synced(cmdlist.get());
}

PreparedVulkanBufferCommands Program::prepare_vulkan_buffer_commands(
    const std::vector<VulkanBufferCommand> &commands) {
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan buffer command recording requires the Vulkan backend.");
  TI_ERROR_IF(commands.empty(),
              "Vulkan buffer recording requires at least one command.");
  std::vector<storage::DenseStorageDescriptor> descriptors;
  std::vector<bool> writable;
  std::vector<std::pair<std::size_t, std::size_t>> indices;
  indices.reserve(commands.size());
  const auto absent = (std::numeric_limits<std::size_t>::max)();
  auto add_binding = [&](Ndarray *array,
                         const storage::DenseStorageDescriptor *descriptor,
                         bool write) {
    if (descriptor) {
      descriptors.push_back(*descriptor);
    } else {
      TI_ERROR_IF(!array, "Vulkan buffer command requires a storage binding.");
      const auto described = storage::describe_ndarray_storage(*array);
      TI_ERROR_IF(!described, "Vulkan buffer ndarray cannot be described.");
      descriptors.push_back(*described.descriptor);
    }
    writable.push_back(write);
    return descriptors.size() - 1;
  };
  for (const auto &command : commands) {
    std::size_t destination = absent, source = absent;
    switch (command.kind) {
      case VulkanBufferCommandKind::kFillU32:
        destination =
            add_binding(command.destination, command.destination_storage, true);
        break;
      case VulkanBufferCommandKind::kCopy:
        destination =
            add_binding(command.destination, command.destination_storage, true);
        source = add_binding(command.source, command.source_storage, false);
        break;
      case VulkanBufferCommandKind::kBufferBarrier:
        destination = add_binding(command.destination,
                                  command.destination_storage, false);
        break;
      case VulkanBufferCommandKind::kMemoryBarrier:
        break;
      default:
        TI_ERROR("Vulkan buffer command kind is invalid.");
    }
    indices.emplace_back(destination, source);
  }
  std::vector<const storage::DenseStorageDescriptor *> descriptor_ptrs;
  descriptor_ptrs.reserve(descriptors.size());
  for (const auto &descriptor : descriptors) {
    descriptor_ptrs.push_back(&descriptor);
  }
  PreparedVulkanBufferCommands plan;
  plan.storage = prepare_native_storage(descriptor_ptrs, writable);
  auto resolved =
      std::make_shared<std::vector<PreparedVulkanBufferCommands::Command>>();
  resolved->reserve(commands.size());
  auto range = [&](std::size_t binding_index, std::size_t offset,
                   std::size_t bytes) {
    const auto &binding = plan.storage->binding(binding_index);
    try {
      return resolve_vulkan_buffer_command_range(binding.pointer, binding.bytes,
                                                  offset, bytes);
    } catch (const std::invalid_argument &error) {
      TI_ERROR("{}", error.what());
    }
  };
  for (std::size_t i = 0; i < commands.size(); ++i) {
    const auto &command = commands[i];
    PreparedVulkanBufferCommands::Command item{command.kind, kDeviceNullPtr,
                                               kDeviceNullPtr, command.bytes,
                                               command.value};
    if (command.kind == VulkanBufferCommandKind::kFillU32 ||
        command.kind == VulkanBufferCommandKind::kCopy) {
      item.destination = range(indices[i].first, command.destination_offset,
                               command.bytes);
      if (command.kind == VulkanBufferCommandKind::kCopy) {
        item.source = range(indices[i].second, command.source_offset,
                            command.bytes);
        try {
          validate_vulkan_buffer_copy(item.destination, item.source, command.bytes);
        } catch (const std::invalid_argument &error) {
          TI_ERROR("{}", error.what());
        }
      }
    } else if (command.kind == VulkanBufferCommandKind::kBufferBarrier) {
      item.destination = plan.storage->binding(indices[i].first).pointer;
    }
    resolved->push_back(item);
  }
  plan.commands = std::move(resolved);
  return plan;
}

void Program::execute_vulkan_buffer_commands(
    const PreparedVulkanBufferCommands &plan) {
  with_prepared_native_storage(*plan.storage, [&] {
    enqueue_compute_op_lambda(
        [commands = plan.commands](Device *, CommandList *cmdlist) {
          taichi::lang::record_vulkan_buffer_commands(*cmdlist, *commands);
        },
        {});
    mark_runtime_submission_pending();
  });
}

void Program::record_vulkan_buffer_commands(
    const std::vector<VulkanBufferCommand> &commands) {
  execute_vulkan_buffer_commands(prepare_vulkan_buffer_commands(commands));
}

void Program::copy_ndarray_from_host(Ndarray *dst,
                                     const void *src,
                                     std::size_t bytes) {
  std::lock_guard<std::recursive_mutex> submission_lock(
      runtime_resource_submission_mutex_);
  TI_ERROR_IF(!dst || !src,
              "copy_ndarray_from_host received a null pointer.");
  auto leases = acquire_ndarray_leases({dst});
  const std::size_t expected_bytes =
      dst->get_nelement() * dst->get_element_size();
  TI_ERROR_IF(bytes != expected_bytes,
              "copy_ndarray_from_host expected {} bytes, but received {}.",
              expected_bytes, bytes);
  if (bytes == 0) {
    return;
  }
  ScopedRuntimeTransferStatistics transfer_statistics(
      this, RuntimeTransferKind::kHostToDevice, bytes);

  if (arch_is_cpu(compile_config().arch)) {
    auto *dst_ptr = reinterpret_cast<uint8_t *>(
        program_impl_->get_device_alloc_info_ptr(dst->ndarray_alloc_));
    TI_ERROR_IF(!dst_ptr,
                "CPU ndarray host upload received a null data pointer.");
    std::memcpy(dst_ptr, src, bytes);
    return;
  }

  auto *device = program_impl_->get_compute_device();
  DevicePtr dst_ptr = dst->ndarray_alloc_.get_ptr(0);
  const void *src_ptr = src;
  std::size_t size = bytes;
  const RhiResult res = device->upload_data(&dst_ptr, &src_ptr, &size, 1);
  TI_ERROR_IF(res != RhiResult::success,
              "copy_ndarray_from_host failed: {}", res);
}

void Program::copy_ndarray_to_host(Ndarray *src,
                                   void *dst,
                                   std::size_t bytes) {
  std::lock_guard<std::recursive_mutex> submission_lock(
      runtime_resource_submission_mutex_);
  TI_ERROR_IF(!src || !dst, "copy_ndarray_to_host received a null pointer.");
  auto leases = acquire_ndarray_leases({src});
  const std::size_t expected_bytes =
      src->get_nelement() * src->get_element_size();
  TI_ERROR_IF(bytes != expected_bytes,
              "copy_ndarray_to_host expected {} bytes, but received {}.",
              expected_bytes, bytes);
  if (bytes == 0) {
    return;
  }
  ScopedRuntimeTransferStatistics transfer_statistics(
      this, RuntimeTransferKind::kDeviceToHost, bytes);

  if (arch_is_cpu(compile_config().arch)) {
    auto *src_ptr = reinterpret_cast<const uint8_t *>(
        program_impl_->get_device_alloc_info_ptr(src->ndarray_alloc_));
    TI_ERROR_IF(!src_ptr,
                "CPU ndarray host readback received a null data pointer.");
    std::memcpy(dst, src_ptr, bytes);
    return;
  }

  auto *device = program_impl_->get_compute_device();
  DevicePtr src_ptr = src->ndarray_alloc_.get_ptr(0);
  void *dst_ptr = dst;
  std::size_t size = bytes;
  const RhiResult res = device->readback_data(&src_ptr, &dst_ptr, &size, 1);
  TI_ERROR_IF(res != RhiResult::success,
              "copy_ndarray_to_host failed: {}", res);
}

std::map<std::vector<int>, std::vector<std::uint8_t>>
Program::snapshot_argpack_values(
    const aot::ArgPackLayout &layout,
    const std::map<std::vector<int>, const ArgPack *> &packs) {
  auto lifecycle = acquire_snode_tree_lifecycle_read_guard();
  auto submission = acquire_runtime_resource_submission_guard();
  const auto &storages = layout.storages();
  TI_ERROR_IF(packs.size() != storages.size(),
              "ArgPack snapshot requires its exact nested pack inventory");
  std::vector<ArgPackResourceLease> leases;
  std::vector<DevicePtr> sources;
  std::vector<std::vector<std::uint8_t>> buffers;
  std::vector<void *> destinations;
  std::vector<std::size_t> sizes;
  {
    std::lock_guard<std::mutex> lock(argpack_lifecycle_mutex_);
    TI_ERROR_IF(!argpack_resources_open_, "Cannot snapshot a retired Program");
    for (const auto &storage : storages) {
      const auto found = packs.find(storage.origin.logical);
      TI_ERROR_IF(found == packs.end(), "ArgPack snapshot is missing a nested pack");
      const auto registered = argpack_views_.find(found->second);
      TI_ERROR_IF(registered == argpack_views_.end(),
                  "ArgPack snapshot references a stale or foreign owner");
      leases.push_back(registered->second.lease.clone());
      TI_ERROR_IF(!leases.back(), "ArgPack snapshot could not retain its owner");
      const auto *pack = leases.back().get();
      const auto *type = pack->dtype->as<ArgPackType>();
      if (storage.type->elements().empty()) {
        // Python owns an i32 placeholder for resource-only packs. The compiled
        // ABI has no values there, so neither that word nor its padding is read.
        buffers.emplace_back();
        continue;
      }
      const auto actual_bytes = get_argpack_type_with_data_layout(
          type, get_kernel_argument_data_layout()).second;
      TI_ERROR_IF(type->elements().size() != storage.type->elements().size() ||
                      actual_bytes != storage.bytes,
                  "ArgPack snapshot layout differs from the selected code");
      // Kernel storage uses compiler-generated member names, while the managed
      // pack retains user names. Compare the actual pure-value windows through
      // the shared layout reflector; child pointer slots are never exported.
      for (const auto &value : storage.values) {
        const auto slot = std::size_t(value.origin.physical.back());
        const auto &member = type->elements().at(slot);
        const auto end = slot + 1 < type->elements().size()
                             ? type->elements()[slot + 1].offset : actual_bytes;
        TI_ERROR_IF(member.offset != value.offset || end < member.offset,
                    "ArgPack snapshot value offset differs from the selected code");
        const aot::ValueLayout actual(value.layout.type, member.type,
                                       end - member.offset, layout.value_storage());
        TI_ERROR_IF(actual.members.size() != value.layout.members.size(),
                    "ArgPack snapshot value shape differs from the selected code");
        for (std::size_t leaf = 0; leaf < actual.members.size(); ++leaf) {
          const auto &left = actual.members[leaf];
          const auto &right = value.layout.members[leaf];
          TI_ERROR_IF(left.offset != right.offset || left.size != right.size ||
                          left.scalar_type != right.scalar_type ||
                          left.scalar_size != right.scalar_size ||
                          left.component_offsets != right.component_offsets,
                      "ArgPack snapshot value layout differs from the selected code");
        }
      }
      buffers.emplace_back(storage.bytes);
      if (storage.bytes) {
        sources.push_back(pack->get_device_allocation().get_ptr());
        destinations.push_back(buffers.back().data());
        sizes.push_back(storage.bytes);
      }
    }
  }
  synchronize();
  auto *device = program_impl_->get_compute_device();
  for (std::size_t begin = 0; begin < sizes.size();) {
    const auto count = std::min<std::size_t>(sizes.size() - begin,
                                            std::numeric_limits<int>::max());
    TI_ERROR_IF(device->readback_data(sources.data() + begin,
                                      destinations.data() + begin,
                                      sizes.data() + begin, static_cast<int>(count)) !=
                    RhiResult::success,
                "Unable to snapshot ArgPack values");
    begin += count;
  }
  std::map<std::vector<int>, std::vector<std::uint8_t>> result;
  for (std::size_t i = 0; i < storages.size(); ++i) {
    for (const auto &value : storages[i].values) {
      auto &output = result[value.origin.logical];
      output.resize(value.layout.buffer_size, 0);
      for (const auto &leaf : value.layout.members) {
        if (leaf.component_offsets.empty()) {
          std::memcpy(output.data() + leaf.offset,
                      buffers[i].data() + value.offset + leaf.offset, leaf.size);
        } else {
          for (const auto offset : leaf.component_offsets)
            std::memcpy(output.data() + offset,
                        buffers[i].data() + value.offset + offset, leaf.scalar_size);
        }
      }
    }
  }
  return result;
}

void Program::copy_ndarrays_to_host(const Ndarray *const *srcs,
                                    void *const *dsts,
                                    const std::size_t *bytes,
                                    std::size_t count,
                                    bool snapshot) {
  std::lock_guard<std::recursive_mutex> submission_lock(
      runtime_resource_submission_mutex_);
  TI_ERROR_IF(count > 0 && (!srcs || !dsts || !bytes),
              "copy_ndarrays_to_host received a null pointer table.");
  if (count == 0) {
    return;
  }
  TI_ERROR_IF(count > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "copy_ndarrays_to_host count {} exceeds the RHI limit.",
              count);
  auto leases = acquire_ndarray_leases(srcs, count);
  std::size_t total_bytes = 0;
  for (std::size_t i = 0; i < count; ++i) {
    TI_ERROR_IF(!srcs[i] || !dsts[i],
                "copy_ndarrays_to_host received a null pointer at index {}.",
                i);
    const std::size_t expected_bytes =
        srcs[i]->get_nelement() * srcs[i]->get_element_size();
    TI_ERROR_IF(bytes[i] != expected_bytes,
                "copy_ndarrays_to_host expected {} bytes at index {}, but "
                "received {}.",
                expected_bytes, i, bytes[i]);
    TI_ERROR_IF(bytes[i] > std::numeric_limits<std::size_t>::max() -
                               total_bytes,
                "copy_ndarrays_to_host byte count overflow.");
    total_bytes += bytes[i];
  }
  if (total_bytes == 0) {
    return;
  }
#ifdef TI_WITH_VULKAN
  // A synchronous single-array snapshot can end the producer's command
  // list with the transfer. Never capture temporary staging in a replay or
  // read across independent execution domains before they have drained.
  if (snapshot && count == 1 && compile_config().arch == Arch::vulkan &&
      !vulkan_execution_domains_ && !vulkan_native_command_recording_context &&
      has_pending_gfx_command_list()) {
    ensure_runtime_submission_allowed("Vulkan ndarray readback");
    auto *device = program_impl_->get_compute_device();
    auto [staging, result] = device->allocate_memory_unique(
        {total_bytes, /*host_write=*/false, /*host_read=*/true,
         /*export_sharing=*/false, AllocUsage::None});
    // On allocation pressure, drain the producer and use the regular path.
    TI_ERROR_IF(result != RhiResult::success &&
                    result != RhiResult::out_of_memory,
                "Vulkan ndarray readback allocation failed: {}", result);
    if (result == RhiResult::success) {
      ScopedRuntimeTransferStatistics transfer_statistics(
          this, RuntimeTransferKind::kDeviceToHost, total_bytes);
      enqueue_vulkan_readback(
          this, {{srcs[0]->ndarray_alloc_.get_ptr(), total_bytes}}, *staging,
          total_bytes);
      mark_runtime_submission_pending();
      synchronize();
      void *mapped = nullptr;
      const auto status = device->map(*staging, &mapped);
      TI_ERROR_IF(status != RhiResult::success || !mapped,
                  "Vulkan ndarray readback mapping failed: {}", status);
      std::memcpy(dsts[0], mapped, total_bytes);
      device->unmap(*staging);
      return;
    }
  }
#endif
  // Keep completion and every read in the same submission critical section.
  // A Python-side synchronize followed by separate copies permits another
  // thread to submit a state update between arrays in one exported snapshot.
  if (snapshot) {
    synchronize();
  }
  ScopedRuntimeTransferStatistics transfer_statistics(
      this, RuntimeTransferKind::kDeviceToHost, total_bytes);

  if (arch_is_cpu(compile_config().arch)) {
    for (std::size_t i = 0; i < count; ++i) {
      if (bytes[i] == 0) {
        continue;
      }
      auto *src_ptr = reinterpret_cast<const uint8_t *>(
          program_impl_->get_device_alloc_info_ptr(srcs[i]->ndarray_alloc_));
      TI_ERROR_IF(!src_ptr,
                  "CPU ndarray host readback received a null data pointer.");
      std::memcpy(dsts[i], src_ptr, bytes[i]);
    }
    return;
  }

  if (compile_config().arch == Arch::vulkan) {
    (void)flush_if_pending();
  }
  auto *device = program_impl_->get_compute_device();
  std::vector<DevicePtr> device_ptrs;
  std::vector<void *> host_ptrs;
  std::vector<std::size_t> copy_sizes;
  device_ptrs.reserve(count);
  host_ptrs.reserve(count);
  copy_sizes.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    if (bytes[i] == 0) {
      continue;
    }
    device_ptrs.push_back(srcs[i]->ndarray_alloc_.get_ptr(0));
    host_ptrs.push_back(dsts[i]);
    copy_sizes.push_back(bytes[i]);
  }
  const RhiResult res = device->readback_data(
      device_ptrs.data(), host_ptrs.data(), copy_sizes.data(),
      static_cast<int>(device_ptrs.size()));
  TI_ERROR_IF(res != RhiResult::success,
              "copy_ndarrays_to_host failed: {}", res);
}

Program::DenseStateSnapshot Program::snapshot_dense_state(
    const std::vector<SNodeTreeDependency> &dependencies,
    const std::vector<const Ndarray *> &arrays) {
  auto lifecycle_guard = acquire_snode_tree_lifecycle_read_guard();
  auto submission_guard = acquire_runtime_resource_submission_guard();
  validate_snode_tree_dependencies(dependencies, "Dense state snapshot");
  TI_ERROR_IF(!snode_tree_dependencies_are_fixed_dense(dependencies),
              "Dense state snapshot requires purely dense SNodeTrees.");
  TI_ERROR_IF(
      dependencies.size() > std::numeric_limits<int>::max() ||
          arrays.size() > std::numeric_limits<int>::max() - dependencies.size(),
      "Dense state snapshot exceeds the RHI transfer count range.");
  auto leases = acquire_ndarray_leases(arrays.data(), arrays.size());
  DenseStateSnapshot result;
  result.roots.resize(dependencies.size());
  result.arrays.resize(arrays.size());
  std::vector<DevicePtr> sources;
  std::vector<void *> destinations;
  std::vector<size_t> sizes;
  size_t total_bytes = 0;
  const auto add = [&](DevicePtr source, size_t bytes,
                       std::vector<uint8_t> &payload) {
    TI_ERROR_IF(bytes > std::numeric_limits<size_t>::max() - total_bytes,
                "Dense state snapshot byte count overflow.");
    total_bytes += bytes;
    payload.resize(bytes);
    if (bytes) {
      sources.push_back(source);
      destinations.push_back(payload.data());
      sizes.push_back(bytes);
    }
  };
  std::unordered_set<int> seen;
  for (size_t i = 0; i < dependencies.size(); ++i) {
    const auto id = dependencies[i].tree_id;
    TI_ERROR_IF(!seen.insert(id).second,
                "Dense state snapshot repeats SNodeTree {}.", id);
    TI_ERROR_IF(dependencies[i].layout_fingerprint !=
                    snode_tree_layout_fingerprint(*snode_trees_[id]),
                "Dense state snapshot layout changed for SNodeTree {}.", id);
    add(program_impl_->get_snode_tree_device_ptr(id),
        program_impl_->get_snode_tree_root_size(id), result.roots[i]);
  }
  for (size_t i = 0; i < arrays.size(); ++i) {
    TI_ERROR_IF(!arrays[i], "Dense state snapshot received a null ndarray.");
    const size_t count = arrays[i]->get_nelement();
    const size_t element = arrays[i]->get_element_size();
    TI_ERROR_IF(element && count > std::numeric_limits<size_t>::max() / element,
                "Dense state snapshot ndarray byte count overflow.");
    add(arrays[i]->ndarray_alloc_.get_ptr(), count * element, result.arrays[i]);
  }
  if (sources.empty()) {
    return result;
  }
  synchronize();
  ScopedRuntimeTransferStatistics transfer_statistics(
      this, RuntimeTransferKind::kDeviceToHost, total_bytes);
  const auto status = program_impl_->get_compute_device()->readback_data(
      sources.data(), destinations.data(), sizes.data(),
      static_cast<int>(sources.size()));
  TI_ERROR_IF(status != RhiResult::success,
              "Dense state snapshot readback failed: {}", status);
  return result;
}

void Program::copy_graph_observations_to_host(
    const Ndarray *const *srcs,
    void *const *dsts,
    const std::size_t *bytes,
    std::size_t count) {
  std::lock_guard<std::recursive_mutex> submission_lock(
      runtime_resource_submission_mutex_);
  TI_ERROR_IF(count > 0 && (!srcs || !dsts || !bytes),
              "copy_graph_observations_to_host received a null pointer table.");
  if (count == 0) {
    return;
  }
  TI_ERROR_IF(count > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "copy_graph_observations_to_host count {} exceeds the RHI limit.",
              count);
  auto leases = acquire_ndarray_leases(srcs, count);
  std::size_t total_bytes = 0;
  bool portable_packed_layout = true;
  for (std::size_t i = 0; i < count; ++i) {
    TI_ERROR_IF(!srcs[i] || !dsts[i],
                "copy_graph_observations_to_host received a null pointer at "
                "index {}.",
                i);
    const std::size_t expected_bytes =
        srcs[i]->get_nelement() * srcs[i]->get_element_size();
    TI_ERROR_IF(bytes[i] != expected_bytes,
                "copy_graph_observations_to_host expected {} bytes at index "
                "{}, but received {}.",
                expected_bytes, i, bytes[i]);
    TI_ERROR_IF(bytes[i] > std::numeric_limits<std::size_t>::max() -
                               total_bytes,
                "copy_graph_observations_to_host byte count overflow.");
    total_bytes += bytes[i];
    portable_packed_layout &= bytes[i] % 4 == 0;
  }
  if (total_bytes == 0) {
    return;
  }
  ScopedRuntimeTransferStatistics transfer_statistics(
      this, RuntimeTransferKind::kDeviceToHost, total_bytes);

  if (arch_is_cpu(compile_config().arch)) {
    graph_observation_staging_.direct_batches += 1;
    for (std::size_t i = 0; i < count; ++i) {
      if (bytes[i] == 0) {
        continue;
      }
      auto *src_ptr = reinterpret_cast<const uint8_t *>(
          program_impl_->get_device_alloc_info_ptr(srcs[i]->ndarray_alloc_));
      TI_ERROR_IF(!src_ptr,
                  "CPU Graph observation received a null data pointer.");
      std::memcpy(dsts[i], src_ptr, bytes[i]);
    }
    return;
  }

  if (compile_config().arch == Arch::vulkan) {
    (void)flush_if_pending();
  }
  auto *device = program_impl_->get_compute_device();
  std::vector<DevicePtr> device_ptrs;
  std::vector<void *> host_ptrs;
  std::vector<std::size_t> copy_sizes;
  device_ptrs.reserve(count);
  host_ptrs.reserve(count);
  copy_sizes.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    if (bytes[i] == 0) {
      continue;
    }
    device_ptrs.push_back(srcs[i]->ndarray_alloc_.get_ptr(0));
    host_ptrs.push_back(dsts[i]);
    copy_sizes.push_back(bytes[i]);
  }

  constexpr std::size_t kMaxPersistentObservationBytes = 4096;
  const bool persistent_staging_enabled =
      compile_config().arch == Arch::vulkan && portable_packed_layout &&
      total_bytes <= kMaxPersistentObservationBytes &&
      get_environ_config("TI_GRAPH_PERSISTENT_OBSERVATION_STAGING", 1) != 0;
  if (persistent_staging_enabled) {
    bool reused = graph_observation_staging_.readback != nullptr &&
                  graph_observation_staging_.capacity >= total_bytes;
    if (!reused) {
      std::size_t capacity = 64;
      while (capacity < total_bytes) {
        capacity *= 2;
      }
      auto [allocation, result] = device->allocate_memory_unique(
          {capacity, /*host_write=*/false, /*host_read=*/true,
           /*export_sharing=*/false, AllocUsage::None});
      if (result == RhiResult::success) {
        graph_observation_staging_.readback = std::move(allocation);
        graph_observation_staging_.capacity = capacity;
        graph_observation_staging_.allocations += 1;
      } else if (result == RhiResult::out_of_memory ||
                 result == RhiResult::not_supported) {
        graph_observation_staging_.fallback_batches += 1;
      } else {
        TI_ERROR("Allocating {} bytes of Graph observation staging failed: {}",
                 capacity, result);
      }
    }
    if (graph_observation_staging_.readback != nullptr &&
        graph_observation_staging_.capacity >= total_bytes) {
      if (reused) {
        graph_observation_staging_.reuses += 1;
      }
      const RhiResult result = readback_packed(
          *device, device_ptrs.data(), host_ptrs.data(), copy_sizes.data(),
          static_cast<int>(device_ptrs.size()),
          graph_observation_staging_.readback->get_ptr(0),
          graph_observation_staging_.capacity);
      if (result == RhiResult::success) {
        graph_observation_staging_.packed_batches += 1;
        graph_observation_staging_.packed_payload_bytes += total_bytes;
        return;
      }
      TI_ERROR_IF(
          result != RhiResult::not_supported,
          "Packed Graph observation readback ({} arrays, {} bytes) failed: {}",
          device_ptrs.size(), total_bytes, result);
      graph_observation_staging_.fallback_batches += 1;
    }
  } else {
    graph_observation_staging_.direct_batches += 1;
  }

  readback_data(*device, device_ptrs.data(), host_ptrs.data(),
                copy_sizes.data(), static_cast<int>(device_ptrs.size()))
      .check("Reading Graph observations");
}

void Program::copy_host_readable_graph_observations_to_host(
    const Ndarray *const *srcs,
    void *const *dsts,
    const std::size_t *bytes,
    std::size_t count) {
  std::lock_guard<std::recursive_mutex> submission_lock(
      runtime_resource_submission_mutex_);
  TI_ERROR_IF(count > 0 && (!srcs || !dsts || !bytes),
              "copy_host_readable_graph_observations_to_host received a null "
              "pointer table.");
  if (count == 0) {
    return;
  }
  auto leases = acquire_ndarray_leases(srcs, count);
  std::size_t total_bytes = 0;
  for (std::size_t i = 0; i < count; ++i) {
    TI_ERROR_IF(!srcs[i] || !dsts[i],
                "Host-readable Graph observation received a null pointer at "
                "index {}.",
                i);
    TI_ERROR_IF(!srcs[i]->is_host_readable(),
                "Graph observation source {} is not completion-attached "
                "host-readable storage.",
                i);
    const std::size_t expected_bytes =
        srcs[i]->get_nelement() * srcs[i]->get_element_size();
    TI_ERROR_IF(bytes[i] != expected_bytes,
                "Host-readable Graph observation expected {} bytes at index "
                "{}, but received {}.",
                expected_bytes, i, bytes[i]);
    TI_ERROR_IF(bytes[i] > std::numeric_limits<std::size_t>::max() -
                               total_bytes,
                "Host-readable Graph observation byte count overflow.");
    total_bytes += bytes[i];
  }

  const Arch arch = compile_config().arch;
  if (arch_is_cpu(arch) || arch == Arch::cuda) {
    for (std::size_t i = 0; i < count; ++i) {
      if (bytes[i] == 0) {
        continue;
      }
      const auto *src_ptr = reinterpret_cast<const uint8_t *>(
          program_impl_->get_device_alloc_info_ptr(srcs[i]->ndarray_alloc_));
      TI_ERROR_IF(!src_ptr,
                  "Host-readable Graph observation received a null data "
                  "pointer at index {}.",
                  i);
      std::memcpy(dsts[i], src_ptr, bytes[i]);
    }
  } else if (arch == Arch::vulkan) {
    Device *device = program_impl_->get_compute_device();
    TI_ERROR_IF(!device,
                "Host-readable Vulkan Graph observation requires a compute "
                "device.");
    for (std::size_t i = 0; i < count; ++i) {
      if (bytes[i] == 0) {
        continue;
      }
      void *mapped = nullptr;
      const RhiResult result = device->map(srcs[i]->ndarray_alloc_, &mapped);
      TI_ERROR_IF(result != RhiResult::success || !mapped,
                  "Unable to map host-readable Graph observation {}: {}", i,
                  result);
      std::memcpy(dsts[i], mapped, bytes[i]);
      device->unmap(srcs[i]->ndarray_alloc_);
    }
  } else {
    TI_ERROR("Completion-attached Graph observation storage is unavailable on "
             "architecture {}.",
             arch_name(arch));
  }
  graph_observation_staging_.completion_attached_batches += 1;
  graph_observation_staging_.completion_attached_bytes += total_bytes;
}

std::uint64_t Program::create_cuda_graph_observation_readback(
    std::size_t bytes) {
  std::lock_guard<std::recursive_mutex> submission_lock(
      runtime_resource_submission_mutex_);
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA Graph observation readback requires the CUDA backend.");
  TI_ERROR_IF(finalized_,
              "Cannot create CUDA Graph observation readback after Program "
              "finalize.");
  TI_ERROR_IF(bytes == 0,
              "CUDA Graph observation readback capacity must be positive.");
#ifdef TI_WITH_CUDA
  const std::uint64_t handle =
      graph_observation_staging_.next_cuda_readback_handle++;
  TI_ERROR_IF(handle == 0,
              "CUDA Graph observation readback handle overflow.");
  void *host_ptr = nullptr;
  {
    auto context_guard = CUDAContext::get_instance().get_guard();
    CUDADriver::get_instance().mem_host_alloc(&host_ptr, bytes, 0);
  }
  TI_ERROR_IF(!host_ptr,
              "CUDA Graph observation pinned-host allocation returned null.");
  try {
    const bool inserted =
        graph_observation_staging_.cuda_readbacks
            .emplace(handle,
                     GraphObservationStagingState::CudaPinnedReadback{
                         host_ptr, bytes})
            .second;
    TI_ERROR_IF(!inserted,
                "CUDA Graph observation readback handle collision.");
  } catch (...) {
    auto context_guard = CUDAContext::get_instance().get_guard();
    CUDADriver::get_instance().mem_free_host(host_ptr);
    throw;
  }
  graph_observation_staging_.cuda_pinned_bytes += bytes;
  graph_observation_staging_.allocations += 1;
  return handle;
#else
  TI_NOT_IMPLEMENTED;
#endif
}

void Program::destroy_cuda_graph_observation_readback(std::uint64_t handle) {
  std::lock_guard<std::recursive_mutex> submission_lock(
      runtime_resource_submission_mutex_);
  const auto found = graph_observation_staging_.cuda_readbacks.find(handle);
  if (found == graph_observation_staging_.cuda_readbacks.end()) {
    return;
  }
#ifdef TI_WITH_CUDA
  if (found->second.host_ptr && runtime_fault_domain_->backend_calls_safe()) {
    auto context_guard = CUDAContext::get_instance().get_guard();
    CUDADriver::get_instance().mem_free_host(found->second.host_ptr);
  }
#endif
  TI_ASSERT(graph_observation_staging_.cuda_pinned_bytes >=
            found->second.capacity);
  graph_observation_staging_.cuda_pinned_bytes -= found->second.capacity;
  graph_observation_staging_.cuda_readbacks.erase(found);
}

void Program::enqueue_cuda_graph_observation_readback(
    std::uint64_t handle,
    const Ndarray *const *srcs,
    const std::size_t *bytes,
    std::size_t count) {
  std::lock_guard<std::recursive_mutex> submission_lock(
      runtime_resource_submission_mutex_);
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA Graph observation readback requires the CUDA backend.");
  TI_ERROR_IF(count > 0 && (!srcs || !bytes),
              "CUDA Graph observation readback received a null pointer table.");
  const auto found = graph_observation_staging_.cuda_readbacks.find(handle);
  TI_ERROR_IF(found == graph_observation_staging_.cuda_readbacks.end(),
              "CUDA Graph observation readback handle is stale.");
  auto leases = acquire_ndarray_leases(srcs, count);
  std::size_t total_bytes = 0;
  for (std::size_t i = 0; i < count; ++i) {
    TI_ERROR_IF(!srcs[i],
                "CUDA Graph observation source {} is null.", i);
    const std::size_t expected_bytes =
        srcs[i]->get_nelement() * srcs[i]->get_element_size();
    TI_ERROR_IF(bytes[i] != expected_bytes,
                "CUDA Graph observation expected {} bytes at index {}, but "
                "received {}.",
                expected_bytes, i, bytes[i]);
    TI_ERROR_IF(bytes[i] > std::numeric_limits<std::size_t>::max() -
                               total_bytes,
                "CUDA Graph observation byte count overflow.");
    total_bytes += bytes[i];
  }
  TI_ERROR_IF(total_bytes > found->second.capacity,
              "CUDA Graph observation payload {} exceeds pinned capacity {}.",
              total_bytes, found->second.capacity);
  ScopedRuntimeTransferStatistics transfer_statistics(
      this, RuntimeTransferKind::kDeviceToHost, total_bytes);
#ifdef TI_WITH_CUDA
  auto submission_guard =
      CUDAContext::get_instance().get_submission_lock_guard();
  auto context_guard = CUDAContext::get_instance().get_guard();
  auto &driver = CUDADriver::get_instance();
  auto *host_ptr = static_cast<std::uint8_t *>(found->second.host_ptr);
  std::size_t offset = 0;
  for (std::size_t i = 0; i < count; ++i) {
    if (bytes[i] == 0) {
      continue;
    }
    auto *src_ptr =
        program_impl_->get_device_alloc_info_ptr(srcs[i]->ndarray_alloc_);
    TI_ERROR_IF(!src_ptr,
                "CUDA Graph observation received a null device pointer at "
                "index {}.",
                i);
    driver.memcpy_device_to_host_async(host_ptr + offset, src_ptr, bytes[i],
                                       nullptr);
    offset += bytes[i];
  }
  pin_ndarray_launch_leases(leases);
  mark_runtime_submission_pending();
  graph_observation_staging_.completion_attached_batches += 1;
  graph_observation_staging_.completion_attached_bytes += total_bytes;
#else
  TI_NOT_IMPLEMENTED;
#endif
}

void Program::copy_cuda_graph_observation_readback_to_host(
    std::uint64_t handle,
    void *const *dsts,
    const std::size_t *bytes,
    std::size_t count) {
  std::lock_guard<std::recursive_mutex> submission_lock(
      runtime_resource_submission_mutex_);
  TI_ERROR_IF(compile_config().arch != Arch::cuda,
              "CUDA Graph observation readback requires the CUDA backend.");
  TI_ERROR_IF(count > 0 && (!dsts || !bytes),
              "CUDA Graph observation host copy received a null pointer "
              "table.");
  const auto found = graph_observation_staging_.cuda_readbacks.find(handle);
  TI_ERROR_IF(found == graph_observation_staging_.cuda_readbacks.end(),
              "CUDA Graph observation readback handle is stale.");
  std::size_t total_bytes = 0;
  for (std::size_t i = 0; i < count; ++i) {
    TI_ERROR_IF(!dsts[i],
                "CUDA Graph observation destination {} is null.", i);
    TI_ERROR_IF(bytes[i] > std::numeric_limits<std::size_t>::max() -
                               total_bytes,
                "CUDA Graph observation host-copy byte count overflow.");
    total_bytes += bytes[i];
  }
  TI_ERROR_IF(total_bytes > found->second.capacity,
              "CUDA Graph observation host-copy payload {} exceeds pinned "
              "capacity {}.",
              total_bytes, found->second.capacity);
  const auto *host_ptr =
      static_cast<const std::uint8_t *>(found->second.host_ptr);
  std::size_t offset = 0;
  for (std::size_t i = 0; i < count; ++i) {
    if (bytes[i] == 0) {
      continue;
    }
    std::memcpy(dsts[i], host_ptr + offset, bytes[i]);
    offset += bytes[i];
  }
}

GraphObservationStagingStatistics
Program::graph_observation_staging_statistics() {
  std::lock_guard<std::recursive_mutex> submission_lock(
      runtime_resource_submission_mutex_);
  GraphObservationStagingStatistics result;
  result.persistent_bytes = graph_observation_staging_.capacity +
                            graph_observation_staging_.cuda_pinned_bytes;
  result.allocations = graph_observation_staging_.allocations;
  result.reuses = graph_observation_staging_.reuses;
  result.packed_batches = graph_observation_staging_.packed_batches;
  result.direct_batches = graph_observation_staging_.direct_batches;
  result.fallback_batches = graph_observation_staging_.fallback_batches;
  result.packed_payload_bytes =
      graph_observation_staging_.packed_payload_bytes;
  result.completion_attached_batches =
      graph_observation_staging_.completion_attached_batches;
  result.completion_attached_bytes =
      graph_observation_staging_.completion_attached_bytes;
  return result;
}

void Program::fill_ndarray_fast_u64(Ndarray *ndarray, uint64_t bits) {
  ScopedCpuPrimitiveProgram scope(this);
  TI_ERROR_IF(!ndarray, "64-bit fill requires an ndarray.");
  auto leases = acquire_ndarray_leases({ndarray});
  const auto dtype = ndarray->get_element_data_type();
  TI_ERROR_IF(dtype != PrimitiveType::u64 && dtype != PrimitiveType::i64 &&
                  dtype != PrimitiveType::f64,
              "64-bit fill requires u64, i64 or f64 elements.");
  const auto count =
      ndarray->get_nelement() * (ndarray->get_element_size() / sizeof(bits));
  if (!count) {
    return;
  }
  const auto dst = ndarray->get_device_allocation();
  const auto arch = compile_config().arch;
  if (arch_is_cpu(arch)) {
    auto *data = program_impl_->get_device_alloc_info_ptr(dst);
    cpu_fill_dense_field_typed<uint64_t>(
        reinterpret_cast<uint8_t *>(data), sizeof(bits), count, bits,
        std::max(1, compile_config().cpu_max_num_threads));
    return;
  }
  if (!leases.empty()) {
    pin_ndarray_launch_leases(leases);
  }
  if (arch == Arch::cuda) {
#ifdef TI_WITH_CUDA
    auto *executor = static_cast<LlvmProgramImpl *>(program_impl_.get())
                         ->get_runtime_executor();
    constexpr std::size_t block = 256;
    const auto blocks = std::min<std::size_t>(1 + (count - 1) / block, 65535);
    executor->get_runtime_jit_module()->launch<uint64_t *, uint64_t, uint64_t>(
        "runtime_fill_u64", blocks, block, 0,
        executor->get_device_alloc_info_ptr(dst), count, bits);
#else
    TI_NOT_IMPLEMENTED;
#endif
  } else if (arch == Arch::vulkan) {
#ifdef TI_WITH_VULKAN
    enqueue_compute_op_lambda(
        [dst, count, bits](Device *, CommandList *cmd) {
          static_cast<vulkan::VulkanCommandList *>(cmd)->buffer_fill_u64(
              dst, count, bits);
          cmd->buffer_barrier(dst);
        },
        {});
#else
    TI_NOT_IMPLEMENTED;
#endif
  } else {
    TI_ERROR("Native 64-bit ndarray fill is unavailable on this backend.");
  }
  mark_runtime_submission_pending();
}

double dense_field_fill_value_as_double(int value_type, uint64_t value_bits) {
  switch (value_type) {
    case 0: {
      int32_t value{};
      std::memcpy(&value, &value_bits, sizeof(value));
      return static_cast<double>(value);
    }
    case 1: {
      float value{};
      std::memcpy(&value, &value_bits, sizeof(value));
      return static_cast<double>(value);
    }
    case 2: {
      uint32_t value{};
      std::memcpy(&value, &value_bits, sizeof(value));
      return static_cast<double>(value);
    }
    default:
      TI_ERROR(
          "Native dense field fill cannot represent this value type as a "
          "32-bit device fill value.");
  }
  return 0.0;
}

DeviceAllocationUnique ensure_vulkan_dense_host_staging(
    Device *device,
    DeviceAllocationUnique &staging,
    std::size_t &capacity,
    std::size_t bytes,
    bool host_write,
    bool host_read,
    AllocUsage usage) {
  TI_ERROR_IF(!device,
              "Native dense field host copy requires a valid Vulkan device.");
  if (!staging || capacity < bytes) {
    auto [new_staging, res] = device->allocate_memory_unique(
        {bytes, host_write, host_read, false, usage});
    TI_ERROR_IF(res != RhiResult::success,
                "Native dense field host copy failed to allocate staging "
                "buffer: {}",
                res);
    capacity = bytes;
    return std::move(new_staging);
  }
  return nullptr;
}

Program::DenseFieldHostCopyStagingResource &
Program::dense_field_staging_resource() {
  TI_ERROR_IF(!dense_field_staging_open_ || !dense_field_staging_lease_,
              "Dense-field staging cache is unavailable after Program "
              "finalize");
  TI_ASSERT(dense_field_staging_lease_.handle() ==
            dense_field_staging_handle_);
  return *dense_field_staging_lease_;
}

void Program::close_dense_field_staging_resource() {
  if (dense_field_staging_lease_) {
    auto &staging = *dense_field_staging_lease_;
    std::lock_guard<std::mutex> lock(staging.mutex);
    staging.upload.reset();
    staging.upload_capacity = 0;
    staging.readback.reset();
    staging.readback_capacity = 0;
  }
  dense_field_staging_lease_.reset();
  if (dense_field_staging_handle_) {
    const auto result =
        dense_field_staging_resources_.retire(dense_field_staging_handle_);
    TI_ASSERT(result == DenseFieldStagingRegistry::Result::kSuccess ||
              result == DenseFieldStagingRegistry::Result::kInvalidHandle);
    dense_field_staging_handle_ = {};
  }
  dense_field_staging_resources_.finalize(
      {kDenseFieldStagingResourceKind});
}

std::unordered_map<std::string, std::uint64_t>
Program::debug_dense_field_staging_stats() {
  auto resource_submission_guard =
      acquire_runtime_resource_submission_guard();
  const auto stats = dense_field_staging_resources_.stats();
  std::unordered_map<std::string, std::uint64_t> result{
      {"slots", stats.slots},
      {"live", stats.live},
      {"retiring", stats.retiring},
      {"released", stats.released},
      {"leases", stats.leases},
      {"created_total", stats.created_total},
      {"retired_total", stats.retired_total},
      {"released_total", stats.released_total},
      {"release_errors", stats.release_errors},
      {"closed", stats.closed ? 1u : 0u},
      {"open", dense_field_staging_open_ ? 1u : 0u},
      {"domain", dense_field_staging_handle_.domain},
      {"kind", dense_field_staging_handle_.kind},
      {"index", dense_field_staging_handle_.index},
      {"generation", dense_field_staging_handle_.generation},
      {"upload_capacity", 0},
      {"readback_capacity", 0},
      {"has_upload", 0},
      {"has_readback", 0},
  };
  if (dense_field_staging_lease_) {
    auto &staging = *dense_field_staging_lease_;
    std::lock_guard<std::mutex> lock(staging.mutex);
    result["upload_capacity"] = staging.upload_capacity;
    result["readback_capacity"] = staging.readback_capacity;
    result["has_upload"] = staging.upload ? 1u : 0u;
    result["has_readback"] = staging.readback ? 1u : 0u;
  }
  return result;
}

std::unordered_map<std::string, std::uint64_t>
Program::debug_dense_storage_binding_stats() const {
  return {
      {"direct_submissions",
       dense_storage_direct_submissions_.load(std::memory_order_relaxed)},
      {"resolved_bindings",
       dense_storage_resolved_bindings_.load(std::memory_order_relaxed)},
      {"resolved_bytes",
       dense_storage_resolved_bytes_.load(std::memory_order_relaxed)},
      {"ndarray_bindings",
       dense_storage_ndarray_bindings_.load(std::memory_order_relaxed)},
      {"field_bindings",
       dense_storage_field_bindings_.load(std::memory_order_relaxed)},
      {"external_bindings",
       dense_storage_external_bindings_.load(std::memory_order_relaxed)},
      {"temporary_allocations", 0},
      {"temporary_bytes", 0},
  };
}

void Program::fill_dense_field(SNode *dst,
                               int value_type,
                               uint64_t value_bits,
                               std::size_t n) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  const Arch arch = compile_config().arch;
  TI_ERROR_IF(!native_dense_field_bulk_arch(arch),
              "Native dense field fill is only available on CPU, CUDA, and "
              "Vulkan backends.");
  TI_ERROR_IF(!dst, "Native dense field fill received a null field.");
  const std::size_t item_bytes = primitive_value_type_size(value_type);
  TI_ERROR_IF(item_bytes == 0,
              "Native dense field fill received an unsupported value type.");
  if (n == 0) {
    return;
  }
  if (arch == Arch::cuda) {
#ifdef TI_WITH_CUDA
    if (value_bits == 0) {
      cuda_device_zero_dense_field(dst, value_type, n);
      return;
    }
    TI_ERROR_IF(value_type > 2,
                "Native dense field fill currently supports non-zero CUDA "
                "device fills only for 32-bit primitive fields.");
    DevicePtr dst_device_ptr = get_dense_field_device_ptr(dst);
    const std::size_t dst_stride = get_dense_field_stride(dst, item_bytes);
    TI_ERROR_IF(dst_stride < item_bytes,
                "Native dense field fill received an invalid field stride.");
    if (dst_stride == item_bytes) {
      DeviceAllocation alloc{dst_device_ptr.device, dst_device_ptr.alloc_id};
      auto *base = program_impl_->get_device_alloc_info_ptr(alloc);
      TI_ERROR_IF(!base,
                  "Native dense field fill received a null CUDA field data "
                  "pointer.");
      auto *dst_raw =
          reinterpret_cast<uint8_t *>(base) + dst_device_ptr.offset;
      auto context_guard = CUDAContext::get_instance().get_guard();
      CUDADriver::get_instance().memsetd32(
          dst_raw, static_cast<uint32_t>(value_bits), n);
      return;
    }
    const double value = dense_field_fill_value_as_double(value_type, value_bits);
    cuda_device_transform_affine_dense_field(dst, dst, value_type, n, 0.0,
                                             value);
    return;
#else
    TI_ERROR("Native CUDA dense field fill requires TI_WITH_CUDA=ON.");
#endif
  }
  if (arch == Arch::vulkan) {
    if (value_bits == 0) {
      vulkan_zero_dense_field(dst, value_type, n);
      return;
    }
    TI_ERROR_IF(value_type > 2,
                "Native dense field fill currently supports non-zero Vulkan "
                "device fills only for 32-bit primitive fields.");
    DevicePtr dst_device_ptr = get_dense_field_device_ptr(dst);
    const std::size_t dst_stride = get_dense_field_stride(dst, item_bytes);
    TI_ERROR_IF(dst_stride < item_bytes,
                "Native dense field fill received an invalid field stride.");
    DeviceAllocation dst_alloc{dst_device_ptr.device, dst_device_ptr.alloc_id};
    TI_ERROR_IF(!dst_alloc.device,
                "Native dense field fill received null Vulkan storage.");
    if (dst_stride == item_bytes) {
      const std::size_t dst_bytes = n * item_bytes;
      enqueue_compute_op_lambda(
          [dst_alloc, dst_offset = dst_device_ptr.offset, dst_bytes,
           value = static_cast<uint32_t>(value_bits)](
              Device * /*device*/, CommandList *cmdlist) {
            cmdlist->buffer_fill(dst_alloc.get_ptr(dst_offset), dst_bytes,
                                 value);
            cmdlist->buffer_barrier(dst_alloc.get_ptr(dst_offset), dst_bytes);
          },
          {});
      return;
    }
    const double value = dense_field_fill_value_as_double(value_type, value_bits);
    vulkan_transform_affine_dense_field(dst, dst, value_type, n, 0.0, value);
    return;
  }
  std::size_t dst_stride = 0;
  auto *dst_ptr = map_cpu_dense_field(this, dst, value_type, n,
                                      "Native dense field fill", &dst_stride);
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  switch (value_type) {
    case 0:
      cpu_fill_dense_field_typed<int32_t>(dst_ptr, dst_stride, n, value_bits,
                                          max_threads);
      return;
    case 1:
      cpu_fill_dense_field_typed<float>(dst_ptr, dst_stride, n, value_bits,
                                        max_threads);
      return;
    case 2:
      cpu_fill_dense_field_typed<uint32_t>(dst_ptr, dst_stride, n, value_bits,
                                           max_threads);
      return;
    case 3:
      cpu_fill_dense_field_typed<uint64_t>(dst_ptr, dst_stride, n, value_bits,
                                           max_threads);
      return;
    case 4:
      cpu_fill_dense_field_typed<int64_t>(dst_ptr, dst_stride, n, value_bits,
                                          max_threads);
      return;
    case 5:
      cpu_fill_dense_field_typed<double>(dst_ptr, dst_stride, n, value_bits,
                                         max_threads);
      return;
    default:
      TI_ERROR("Native dense field fill received an unsupported value type.");
  }
}

void Program::fill_dense_field_packed(SNode *dst,
                                      int value_type,
                                      uint64_t value_bits,
                                      std::size_t n,
                                      int lane_count) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  const Arch arch = compile_config().arch;
  TI_ERROR_IF(!native_dense_field_bulk_arch(arch),
              "Native packed dense field fill is only available on CPU, CUDA, "
              "and Vulkan backends.");
  TI_ERROR_IF(!dst, "Native packed dense field fill received a null field.");
  const std::size_t item_bytes = primitive_value_type_size(value_type);
  TI_ERROR_IF(item_bytes == 0,
              "Native packed dense field fill received an unsupported value "
              "type.");
  const std::size_t scalar_items =
      dense_field_packed_scalar_items(n, lane_count,
                                      "Native packed dense field fill");
  const std::size_t bytes =
      dense_field_packed_bytes(value_type, n, lane_count,
                               "Native packed dense field fill");
  if (n == 0) {
    return;
  }
  check_dense_field_packed_stride(this, dst, value_type, lane_count,
                                  "Native packed dense field fill");
  if (arch == Arch::cuda) {
#ifdef TI_WITH_CUDA
    DevicePtr dst_device_ptr = get_dense_field_device_ptr(dst);
    DeviceAllocation alloc{dst_device_ptr.device, dst_device_ptr.alloc_id};
    auto *base = program_impl_->get_device_alloc_info_ptr(alloc);
    TI_ERROR_IF(!base,
                "Native packed dense field fill received a null CUDA field "
                "data pointer.");
    auto *dst_raw =
        reinterpret_cast<uint8_t *>(base) + dst_device_ptr.offset;
    auto context_guard = CUDAContext::get_instance().get_guard();
    if (value_bits == 0) {
      CUDADriver::get_instance().memset(dst_raw, 0, bytes);
      return;
    }
    TI_ERROR_IF(value_type > 2,
                "Native packed dense field fill currently supports non-zero "
                "CUDA device fills only for 32-bit primitive fields.");
    CUDADriver::get_instance().memsetd32(
        dst_raw, static_cast<uint32_t>(value_bits), scalar_items);
    return;
#else
    TI_ERROR("Native CUDA packed dense field fill requires TI_WITH_CUDA=ON.");
#endif
  }
  if (arch == Arch::vulkan) {
    TI_ERROR_IF(value_bits != 0 && value_type > 2,
                "Native packed dense field fill currently supports non-zero "
                "Vulkan device fills only for 32-bit primitive fields.");
    DevicePtr dst_device_ptr = get_dense_field_device_ptr(dst);
    DeviceAllocation dst_alloc{dst_device_ptr.device, dst_device_ptr.alloc_id};
    TI_ERROR_IF(!dst_alloc.device,
                "Native packed dense field fill received null Vulkan "
                "storage.");
    enqueue_compute_op_lambda(
        [dst_alloc, dst_offset = dst_device_ptr.offset, bytes,
         value = static_cast<uint32_t>(value_bits)](
            Device * /*device*/, CommandList *cmdlist) {
          cmdlist->buffer_fill(dst_alloc.get_ptr(dst_offset), bytes, value);
          cmdlist->buffer_barrier(dst_alloc.get_ptr(dst_offset), bytes);
        },
        {});
    return;
  }
  auto *dst_ptr = map_cpu_dense_field_packed(
      this, dst, value_type, n, lane_count, "Native packed dense field fill");
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  switch (value_type) {
    case 0:
      cpu_fill_dense_field_typed<int32_t>(dst_ptr, item_bytes, scalar_items,
                                          value_bits, max_threads);
      return;
    case 1:
      cpu_fill_dense_field_typed<float>(dst_ptr, item_bytes, scalar_items,
                                        value_bits, max_threads);
      return;
    case 2:
      cpu_fill_dense_field_typed<uint32_t>(dst_ptr, item_bytes, scalar_items,
                                           value_bits, max_threads);
      return;
    case 3:
      cpu_fill_dense_field_typed<uint64_t>(dst_ptr, item_bytes, scalar_items,
                                           value_bits, max_threads);
      return;
    case 4:
      cpu_fill_dense_field_typed<int64_t>(dst_ptr, item_bytes, scalar_items,
                                          value_bits, max_threads);
      return;
    case 5:
      cpu_fill_dense_field_typed<double>(dst_ptr, item_bytes, scalar_items,
                                         value_bits, max_threads);
      return;
    default:
      TI_ERROR(
          "Native packed dense field fill received an unsupported value type.");
  }
}

std::size_t Program::transform_affine_dense_field_packed(SNode *src,
                                                         SNode *dst,
                                                         int value_type,
                                                         std::size_t n,
                                                         int lane_count,
                                                         double scale,
                                                         double bias) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  const Arch arch = compile_config().arch;
  TI_ERROR_IF(!native_dense_field_bulk_arch(arch),
              "Native packed dense field transform is only available on CPU, "
              "CUDA, and Vulkan backends.");
  TI_ERROR_IF(!src || !dst,
              "Native packed dense field transform received a null field.");
  const std::size_t value_size = primitive_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "Native packed dense field transform received an unsupported "
              "value type.");
  const std::size_t scalar_items =
      dense_field_packed_scalar_items(n, lane_count,
                                      "Native packed dense field transform");
  if (n == 0) {
    return 0;
  }
  check_dense_field_packed_stride(this, src, value_type, lane_count,
                                  "Native packed dense field transform");
  check_dense_field_packed_stride(this, dst, value_type, lane_count,
                                  "Native packed dense field transform");

  if (arch == Arch::vulkan) {
    return vulkan_transform_affine_dense_field_packed(
        src, dst, value_type, n, lane_count, scale, bias);
  }

  if (arch == Arch::cuda) {
#ifdef TI_WITH_CUDA
    TI_ERROR_IF(
        scalar_items >
            static_cast<std::size_t>(std::numeric_limits<int>::max()),
        "CUDA packed dense field transform currently supports at most INT_MAX "
        "scalar items.");
    auto raw_ptr = [this](DevicePtr ptr, const char *op_name) {
      TI_ERROR_IF(!ptr.device, "{} received a null dense field device.",
                  op_name);
      DeviceAllocation alloc{ptr.device, ptr.alloc_id};
      auto *base = program_impl_->get_device_alloc_info_ptr(alloc);
      TI_ERROR_IF(!base, "{} received a null dense field data pointer.",
                  op_name);
      return static_cast<void *>(reinterpret_cast<uint8_t *>(base) +
                                 ptr.offset);
    };
    void *src_raw = raw_ptr(get_dense_field_device_ptr(src),
                            "CUDA packed dense field transform");
    void *dst_raw = raw_ptr(get_dense_field_device_ptr(dst),
                            "CUDA packed dense field transform");
    const auto cuda_value_type =
        static_cast<cuda::CudaTransformValueType>(value_type);
    TI_ERROR_IF(!cuda::driver_transform_available(),
                "CUDA packed dense field transform requires CUDA driver API "
                "support.");
    return cuda::driver_transform_affine(
        src_raw, dst_raw, static_cast<int>(scalar_items), cuda_value_type,
        scale, bias);
#else
    TI_ERROR("CUDA packed dense field transform requires TI_WITH_CUDA=ON.");
#endif
  }

  const auto *src_ptr = map_cpu_dense_field_packed(
      this, src, value_type, n, lane_count,
      "CPU native packed dense field transform");
  auto *dst_ptr = map_cpu_dense_field_packed(
      this, dst, value_type, n, lane_count,
      "CPU native packed dense field transform");
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const int chunk_items = 32768;
  const int target_threads = static_cast<int>(
      std::min<std::size_t>((scalar_items + chunk_items - 1) / chunk_items,
                            static_cast<std::size_t>(max_threads)));
  const bool use_parallel =
      cpu_use_parallel_simple_loop(scalar_items, target_threads);
  switch (value_type) {
    case 0:
      cpu_transform_run_typed<uint32_t>(
          reinterpret_cast<const uint32_t *>(src_ptr),
          reinterpret_cast<uint32_t *>(dst_ptr), scalar_items,
          static_cast<uint32_t>(static_cast<int32_t>(scale)),
          static_cast<uint32_t>(static_cast<int32_t>(bias)), use_parallel,
          target_threads, max_threads);
      return 0;
    case 1:
      cpu_transform_run_typed<float>(
          reinterpret_cast<const float *>(src_ptr),
          reinterpret_cast<float *>(dst_ptr), scalar_items,
          static_cast<float>(scale), static_cast<float>(bias), use_parallel,
          target_threads, max_threads);
      return 0;
    case 2:
      cpu_transform_run_typed<uint32_t>(
          reinterpret_cast<const uint32_t *>(src_ptr),
          reinterpret_cast<uint32_t *>(dst_ptr), scalar_items,
          static_cast<uint32_t>(scale), static_cast<uint32_t>(bias),
          use_parallel, target_threads, max_threads);
      return 0;
    case 3:
      cpu_transform_run_typed<uint64_t>(
          reinterpret_cast<const uint64_t *>(src_ptr),
          reinterpret_cast<uint64_t *>(dst_ptr), scalar_items,
          static_cast<uint64_t>(scale), static_cast<uint64_t>(bias),
          use_parallel, target_threads, max_threads);
      return 0;
    case 4:
      cpu_transform_run_typed<uint64_t>(
          reinterpret_cast<const uint64_t *>(src_ptr),
          reinterpret_cast<uint64_t *>(dst_ptr), scalar_items,
          static_cast<uint64_t>(static_cast<int64_t>(scale)),
          static_cast<uint64_t>(static_cast<int64_t>(bias)), use_parallel,
          target_threads, max_threads);
      return 0;
    case 5:
      cpu_transform_run_typed<double>(
          reinterpret_cast<const double *>(src_ptr),
          reinterpret_cast<double *>(dst_ptr), scalar_items,
          static_cast<double>(scale), static_cast<double>(bias), use_parallel,
          target_threads, max_threads);
      return 0;
    default:
      TI_ERROR(
          "Native packed dense field transform received an unsupported value "
          "type.");
  }
  return 0;
}

void Program::copy_dense_field(SNode *dst,
                               SNode *src,
                               int value_type,
                               std::size_t n) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  const Arch arch = compile_config().arch;
  TI_ERROR_IF(!native_dense_field_bulk_arch(arch),
              "Native dense field copy is only available on CPU, CUDA, and "
              "Vulkan backends.");
  TI_ERROR_IF(!dst || !src,
              "Native dense field copy received a null field.");
  const std::size_t item_bytes = primitive_value_type_size(value_type);
  TI_ERROR_IF(item_bytes == 0,
              "Native dense field copy received an unsupported value type.");
  if (n == 0 || dst == src) {
    return;
  }
  if (n > std::numeric_limits<std::size_t>::max() / item_bytes) {
    TI_ERROR("Native dense field copy received an oversized request.");
  }
  ScopedRuntimeTransferStatistics transfer_statistics(
      this, RuntimeTransferKind::kDeviceToDevice, n * item_bytes);

  if (arch == Arch::cuda || arch == Arch::vulkan) {
    const std::size_t dst_stride = get_dense_field_stride(dst, item_bytes);
    const std::size_t src_stride = get_dense_field_stride(src, item_bytes);
    DevicePtr dst_ptr = get_dense_field_device_ptr(dst);
    DevicePtr src_ptr = get_dense_field_device_ptr(src);
    Device *device = program_impl_->get_compute_device();
    TI_ERROR_IF(!device || dst_ptr.device != device || src_ptr.device != device,
                "Native dense field copy received invalid device storage.");
    const std::size_t bytes = n * item_bytes;
    if (arch == Arch::vulkan) {
      if (dst_stride != item_bytes || src_stride != item_bytes) {
        vulkan_transform_affine_dense_field(src, dst, value_type, n, 1.0, 0.0);
        return;
      }
      DeviceAllocation dst_alloc{dst_ptr.device, dst_ptr.alloc_id};
      DeviceAllocation src_alloc{src_ptr.device, src_ptr.alloc_id};
      enqueue_compute_op_lambda(
          [dst_alloc, src_alloc, dst_offset = dst_ptr.offset,
           src_offset = src_ptr.offset,
           bytes](Device * /*device*/, CommandList *cmdlist) {
            cmdlist->buffer_copy(dst_alloc.get_ptr(dst_offset),
                                 src_alloc.get_ptr(src_offset), bytes);
            cmdlist->buffer_barrier(dst_alloc.get_ptr(dst_offset), bytes);
          },
          {});
      return;
    }
    if (dst_stride != item_bytes || src_stride != item_bytes) {
      cuda_device_transform_affine_dense_field(src, dst, value_type, n, 1.0,
                                               0.0);
      return;
    }
    Device::memcpy_direct(dst_ptr, src_ptr, bytes);
    return;
  }

  std::size_t dst_stride = 0;
  std::size_t src_stride = 0;
  auto *dst_ptr = map_cpu_dense_field(this, dst, value_type, n,
                                      "Native dense field copy", &dst_stride);
  const auto *src_ptr = map_cpu_dense_field(this, src, value_type, n,
                                           "Native dense field copy",
                                           &src_stride);
  const std::size_t bytes = n * item_bytes;
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  if (dst_stride == item_bytes && src_stride == item_bytes) {
    const std::size_t chunk_bytes =
        bytes <= (4 << 20) ? (1 << 20) : (256 << 10);
    const int target_threads = static_cast<int>(
        std::min<std::size_t>((bytes + chunk_bytes - 1) / chunk_bytes,
                              static_cast<std::size_t>(max_threads)));
    if (bytes >= (1 << 20) && target_threads > 1) {
      CpuCopyTaskContext ctx;
      ctx.dst = dst_ptr;
      ctx.src = src_ptr;
      ctx.bytes = bytes;
      ctx.num_threads = target_threads;
      auto pool = get_cpu_primitive_thread_pool(max_threads);
      pool->run(target_threads, target_threads, &ctx, cpu_copy_task);
      return;
    }
    std::memcpy(dst_ptr, src_ptr, bytes);
    return;
  }

  const int chunk_items = 32768;
  const int target_threads = static_cast<int>(
      std::min<std::size_t>((n + chunk_items - 1) / chunk_items,
                            static_cast<std::size_t>(max_threads)));
  if (cpu_use_parallel_simple_loop(n, target_threads)) {
    CpuDenseFieldCopyTaskContext ctx;
    ctx.dst = dst_ptr;
    ctx.src = src_ptr;
    ctx.item_bytes = item_bytes;
    ctx.dst_stride = dst_stride;
    ctx.src_stride = src_stride;
    ctx.n = n;
    ctx.num_threads = target_threads;
    auto pool = get_cpu_primitive_thread_pool(max_threads);
    pool->run(target_threads, target_threads, &ctx, cpu_dense_field_copy_task);
    return;
  }
  for (std::size_t i = 0; i < n; ++i) {
    std::memcpy(dst_ptr + i * dst_stride, src_ptr + i * src_stride,
                item_bytes);
  }
}

void Program::copy_dense_field_packed(SNode *dst,
                                      SNode *src,
                                      int value_type,
                                      std::size_t n,
                                      int lane_count) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  const Arch arch = compile_config().arch;
  TI_ERROR_IF(!native_dense_field_bulk_arch(arch),
              "Native packed dense field copy is only available on CPU, CUDA, "
              "and Vulkan backends.");
  TI_ERROR_IF(!dst || !src,
              "Native packed dense field copy received a null field.");
  const std::size_t bytes =
      dense_field_packed_bytes(value_type, n, lane_count,
                               "Native packed dense field copy");
  if (n == 0 || dst == src) {
    return;
  }
  ScopedRuntimeTransferStatistics transfer_statistics(
      this, RuntimeTransferKind::kDeviceToDevice, bytes);
  check_dense_field_packed_stride(this, dst, value_type, lane_count,
                                  "Native packed dense field copy");
  check_dense_field_packed_stride(this, src, value_type, lane_count,
                                  "Native packed dense field copy");

  if (arch == Arch::cuda || arch == Arch::vulkan) {
    DevicePtr dst_ptr = get_dense_field_device_ptr(dst);
    DevicePtr src_ptr = get_dense_field_device_ptr(src);
    Device *device = program_impl_->get_compute_device();
    TI_ERROR_IF(!device || dst_ptr.device != device || src_ptr.device != device,
                "Native packed dense field copy received invalid device "
                "storage.");
    if (arch == Arch::vulkan) {
      DeviceAllocation dst_alloc{dst_ptr.device, dst_ptr.alloc_id};
      DeviceAllocation src_alloc{src_ptr.device, src_ptr.alloc_id};
      enqueue_compute_op_lambda(
          [dst_alloc, src_alloc, dst_offset = dst_ptr.offset,
           src_offset = src_ptr.offset,
           bytes](Device * /*device*/, CommandList *cmdlist) {
            cmdlist->buffer_copy(dst_alloc.get_ptr(dst_offset),
                                 src_alloc.get_ptr(src_offset), bytes);
            cmdlist->buffer_barrier(dst_alloc.get_ptr(dst_offset), bytes);
          },
          {});
      return;
    }
    Device::memcpy_direct(dst_ptr, src_ptr, bytes);
    return;
  }

  auto *dst_ptr = map_cpu_dense_field_packed(
      this, dst, value_type, n, lane_count, "Native packed dense field copy");
  const auto *src_ptr = map_cpu_dense_field_packed(
      this, src, value_type, n, lane_count, "Native packed dense field copy");
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const std::size_t chunk_bytes =
      bytes <= (4 << 20) ? (1 << 20) : (256 << 10);
  const int target_threads = static_cast<int>(
      std::min<std::size_t>((bytes + chunk_bytes - 1) / chunk_bytes,
                            static_cast<std::size_t>(max_threads)));
  if (bytes >= (1 << 20) && target_threads > 1) {
    CpuCopyTaskContext ctx;
    ctx.dst = dst_ptr;
    ctx.src = src_ptr;
    ctx.bytes = bytes;
    ctx.num_threads = target_threads;
    auto pool = get_cpu_primitive_thread_pool(max_threads);
    pool->run(target_threads, target_threads, &ctx, cpu_copy_task);
    return;
  }
  std::memcpy(dst_ptr, src_ptr, bytes);
}

void Program::copy_dense_field_to_ndarray(Ndarray *dst,
                                          SNode *src,
                                          int value_type,
                                          std::size_t n,
                                          int lane_count) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  auto resource_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(!dst || !src,
              "Native dense-field-to-ndarray copy received a null operand.");
  const Arch arch = compile_config().arch;
  TI_ERROR_IF(!native_dense_field_bulk_arch(arch),
              "Native dense-field-to-ndarray copy is only available on CPU, "
              "CUDA, and Vulkan backends.");
  const std::size_t bytes = dense_field_packed_bytes(
      value_type, n, lane_count, "Native dense-field-to-ndarray copy");
  TI_ERROR_IF(dst->get_nelement() * dst->get_element_size() != bytes,
              "Native dense-field-to-ndarray copy requires an exactly sized "
              "destination ndarray.");
  check_dense_field_packed_stride(
      this, src, value_type, lane_count,
      "Native dense-field-to-ndarray copy");
  if (bytes == 0) {
    return;
  }
  auto leases = acquire_ndarray_leases({dst});
  ScopedRuntimeTransferStatistics transfer_statistics(
      this, RuntimeTransferKind::kDeviceToDevice, bytes);

  if (arch == Arch::cuda || arch == Arch::vulkan) {
    DevicePtr src_ptr = get_dense_field_device_ptr(src);
    const DeviceAllocation dst_alloc = dst->ndarray_alloc_;
    Device *device = program_impl_->get_compute_device();
    TI_ERROR_IF(!device || src_ptr.device != device ||
                    dst_alloc.device != device,
                "Native dense-field-to-ndarray copy received invalid device "
                "storage.");
    if (arch == Arch::vulkan) {
      DeviceAllocation src_alloc{src_ptr.device, src_ptr.alloc_id};
      enqueue_compute_op_lambda(
          [dst_alloc, src_alloc, src_offset = src_ptr.offset,
           bytes](Device * /*device*/, CommandList *cmdlist) {
            cmdlist->buffer_copy(dst_alloc.get_ptr(0),
                                 src_alloc.get_ptr(src_offset), bytes);
            cmdlist->buffer_barrier(dst_alloc);
          },
          {});
      mark_runtime_submission_pending();
      pin_ndarray_launch_leases(leases);
      return;
    }
    Device::memcpy_direct(dst_alloc.get_ptr(0), src_ptr, bytes);
    return;
  }

  auto *dst_ptr = reinterpret_cast<uint8_t *>(
      program_impl_->get_device_alloc_info_ptr(dst->ndarray_alloc_));
  const auto *src_ptr = map_cpu_dense_field_packed(
      this, src, value_type, n, lane_count,
      "Native dense-field-to-ndarray copy");
  TI_ERROR_IF(!dst_ptr,
              "Native dense-field-to-ndarray copy received null CPU ndarray "
              "storage.");
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const std::size_t chunk_bytes =
      bytes <= (4 << 20) ? (1 << 20) : (256 << 10);
  const int target_threads = static_cast<int>(
      std::min<std::size_t>((bytes + chunk_bytes - 1) / chunk_bytes,
                            static_cast<std::size_t>(max_threads)));
  if (bytes >= (1 << 20) && target_threads > 1) {
    CpuCopyTaskContext ctx;
    ctx.dst = dst_ptr;
    ctx.src = src_ptr;
    ctx.bytes = bytes;
    ctx.num_threads = target_threads;
    auto pool = get_cpu_primitive_thread_pool(max_threads);
    pool->run(target_threads, target_threads, &ctx, cpu_copy_task);
    return;
  }
  std::memcpy(dst_ptr, src_ptr, bytes);
}

void Program::copy_ndarray_to_dense_field(SNode *dst,
                                          Ndarray *src,
                                          int value_type,
                                          std::size_t n,
                                          int lane_count) {
  ScopedCpuPrimitiveProgram cpu_primitive_program_scope(this);
  auto resource_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(!dst || !src,
              "Native ndarray-to-dense-field copy received a null operand.");
  const Arch arch = compile_config().arch;
  TI_ERROR_IF(!native_dense_field_bulk_arch(arch),
              "Native ndarray-to-dense-field copy is only available on CPU, "
              "CUDA, and Vulkan backends.");
  const std::size_t bytes = dense_field_packed_bytes(
      value_type, n, lane_count, "Native ndarray-to-dense-field copy");
  TI_ERROR_IF(src->get_nelement() * src->get_element_size() != bytes,
              "Native ndarray-to-dense-field copy requires an exactly sized "
              "source ndarray.");
  check_dense_field_packed_stride(
      this, dst, value_type, lane_count,
      "Native ndarray-to-dense-field copy");
  if (bytes == 0) {
    return;
  }
  auto leases = acquire_ndarray_leases({src});
  ScopedRuntimeTransferStatistics transfer_statistics(
      this, RuntimeTransferKind::kDeviceToDevice, bytes);

  if (arch == Arch::cuda || arch == Arch::vulkan) {
    DevicePtr dst_ptr = get_dense_field_device_ptr(dst);
    const DeviceAllocation src_alloc = src->ndarray_alloc_;
    Device *device = program_impl_->get_compute_device();
    TI_ERROR_IF(!device || dst_ptr.device != device ||
                    src_alloc.device != device,
                "Native ndarray-to-dense-field copy received invalid device "
                "storage.");
    if (arch == Arch::vulkan) {
      DeviceAllocation dst_alloc{dst_ptr.device, dst_ptr.alloc_id};
      enqueue_compute_op_lambda(
          [dst_alloc, src_alloc, dst_offset = dst_ptr.offset,
           bytes](Device * /*device*/, CommandList *cmdlist) {
            cmdlist->buffer_copy(dst_alloc.get_ptr(dst_offset),
                                 src_alloc.get_ptr(0), bytes);
            cmdlist->buffer_barrier(dst_alloc.get_ptr(dst_offset), bytes);
          },
          {});
      mark_runtime_submission_pending();
      pin_ndarray_launch_leases(leases);
      return;
    }
    Device::memcpy_direct(dst_ptr, src_alloc.get_ptr(0), bytes);
    return;
  }

  auto *dst_ptr = map_cpu_dense_field_packed(
      this, dst, value_type, n, lane_count,
      "Native ndarray-to-dense-field copy");
  const auto *src_ptr = reinterpret_cast<const uint8_t *>(
      program_impl_->get_device_alloc_info_ptr(src->ndarray_alloc_));
  TI_ERROR_IF(!src_ptr,
              "Native ndarray-to-dense-field copy received null CPU ndarray "
              "storage.");
  const int max_threads =
      std::max(1, static_cast<int>(compile_config().cpu_max_num_threads));
  const std::size_t chunk_bytes =
      bytes <= (4 << 20) ? (1 << 20) : (256 << 10);
  const int target_threads = static_cast<int>(
      std::min<std::size_t>((bytes + chunk_bytes - 1) / chunk_bytes,
                            static_cast<std::size_t>(max_threads)));
  if (bytes >= (1 << 20) && target_threads > 1) {
    CpuCopyTaskContext ctx;
    ctx.dst = dst_ptr;
    ctx.src = src_ptr;
    ctx.bytes = bytes;
    ctx.num_threads = target_threads;
    auto pool = get_cpu_primitive_thread_pool(max_threads);
    pool->run(target_threads, target_threads, &ctx, cpu_copy_task);
    return;
  }
  std::memcpy(dst_ptr, src_ptr, bytes);
}
void Program::copy_dense_field_from_host(SNode *dst,
                                         std::uintptr_t src,
                                         std::size_t src_bytes,
                                         int value_type,
                                         std::size_t n) {
  const Arch arch = compile_config().arch;
  std::optional<RuntimeResourceSubmissionGuard> resource_submission_guard;
  if (arch == Arch::vulkan) {
    resource_submission_guard.emplace(
        acquire_runtime_resource_submission_guard());
  }
  TI_ERROR_IF(!native_dense_field_bulk_arch(arch),
              "Native dense field host copy is only available on CPU, CUDA, "
              "and Vulkan backends.");
  TI_ERROR_IF(!dst || !src, "Native dense field host copy received a null "
                            "field or source pointer.");
  const std::size_t item_bytes = primitive_value_type_size(value_type);
  TI_ERROR_IF(item_bytes == 0,
              "Native dense field host copy received an unsupported value "
              "type.");
  TI_ERROR_IF(n > std::numeric_limits<std::size_t>::max() / item_bytes,
              "Native dense field host copy received an oversized request.");
  const std::size_t expected_bytes = n * item_bytes;
  TI_ERROR_IF(src_bytes != expected_bytes,
              "Native dense field host copy received mismatched source size.");
  if (n == 0) {
    return;
  }
  ScopedRuntimeTransferStatistics transfer_statistics(
      this, RuntimeTransferKind::kHostToDevice, src_bytes);
  if (arch == Arch::cuda || arch == Arch::vulkan) {
    const std::size_t dst_stride = get_dense_field_stride(dst, item_bytes);
    TI_ERROR_IF(dst_stride != item_bytes,
                "Native dense field path currently supports device host copy "
                "only for contiguous dense fields.");
    DevicePtr dst_ptr = get_dense_field_device_ptr(dst);
    Device *device = program_impl_->get_compute_device();
    TI_ERROR_IF(!device || dst_ptr.device != device,
                "Native dense field host copy received invalid device "
                "storage.");
    if (arch == Arch::vulkan) {
      auto &staging = dense_field_staging_resource();
      std::lock_guard<std::mutex> lock(staging.mutex);
      if (auto new_staging = ensure_vulkan_dense_host_staging(
              device, staging.upload, staging.upload_capacity, src_bytes,
              /*host_write=*/true, /*host_read=*/false, AllocUsage::Upload)) {
        staging.upload = std::move(new_staging);
      }
      void *mapped{nullptr};
      RhiResult res = device->map(*staging.upload, &mapped);
      TI_ERROR_IF(res != RhiResult::success || !mapped,
                  "Native dense field host copy failed to map staging buffer: "
                  "{}",
                  res);
      std::memcpy(mapped, reinterpret_cast<const void *>(src), src_bytes);
      device->unmap(*staging.upload);
      Stream *stream = device->get_compute_stream();
      auto [cmdlist, cmd_res] = stream->new_command_list_unique();
      TI_ERROR_IF(cmd_res != RhiResult::success,
                  "Native dense field host copy failed to create command "
                  "list: {}",
                  cmd_res);
      cmdlist->buffer_copy(dst_ptr, staging.upload->get_ptr(0), src_bytes);
      stream->submit_synced(cmdlist.get());
      return;
    }
    const void *src_ptr = reinterpret_cast<const void *>(src);
    std::size_t size = src_bytes;
    const RhiResult res = device->upload_data(&dst_ptr, &src_ptr, &size, 1);
    TI_ERROR_IF(res != RhiResult::success,
                "Native dense field host copy failed: {}", res);
    return;
  }
  std::size_t dst_stride = 0;
  auto *dst_ptr = map_cpu_dense_field(this, dst, value_type, n,
                                      "Native dense field host copy",
                                      &dst_stride);
  const auto *src_ptr = reinterpret_cast<const uint8_t *>(src);
  if (dst_stride == item_bytes) {
    std::memcpy(dst_ptr, src_ptr, src_bytes);
    return;
  }
  for (std::size_t i = 0; i < n; ++i) {
    std::memcpy(dst_ptr + i * dst_stride, src_ptr + i * item_bytes, item_bytes);
  }
}

void Program::copy_dense_field_packed_from_host(SNode *dst,
                                                std::uintptr_t src,
                                                std::size_t src_bytes,
                                                int value_type,
                                                std::size_t n,
                                                int lane_count) {
  const Arch arch = compile_config().arch;
  std::optional<RuntimeResourceSubmissionGuard> resource_submission_guard;
  if (arch == Arch::vulkan) {
    resource_submission_guard.emplace(
        acquire_runtime_resource_submission_guard());
  }
  TI_ERROR_IF(!native_dense_field_bulk_arch(arch),
              "Native packed dense field host copy is only available on CPU, "
              "CUDA, and Vulkan backends.");
  TI_ERROR_IF(!dst || !src,
              "Native packed dense field host copy received a null field or "
              "source pointer.");
  const std::size_t expected_bytes =
      dense_field_packed_bytes(value_type, n, lane_count,
                               "Native packed dense field host copy");
  TI_ERROR_IF(src_bytes != expected_bytes,
              "Native packed dense field host copy received mismatched source "
              "size.");
  if (n == 0) {
    return;
  }
  ScopedRuntimeTransferStatistics transfer_statistics(
      this, RuntimeTransferKind::kHostToDevice, src_bytes);
  check_dense_field_packed_stride(this, dst, value_type, lane_count,
                                  "Native packed dense field host copy");
  if (arch == Arch::cuda || arch == Arch::vulkan) {
    DevicePtr dst_ptr = get_dense_field_device_ptr(dst);
    Device *device = program_impl_->get_compute_device();
    TI_ERROR_IF(!device || dst_ptr.device != device,
                "Native packed dense field host copy received invalid device "
                "storage.");
    if (arch == Arch::vulkan) {
      auto &staging = dense_field_staging_resource();
      std::lock_guard<std::mutex> lock(staging.mutex);
      if (auto new_staging = ensure_vulkan_dense_host_staging(
              device, staging.upload, staging.upload_capacity, src_bytes,
              /*host_write=*/true, /*host_read=*/false, AllocUsage::Upload)) {
        staging.upload = std::move(new_staging);
      }
      void *mapped{nullptr};
      RhiResult res = device->map(*staging.upload, &mapped);
      TI_ERROR_IF(res != RhiResult::success || !mapped,
                  "Native packed dense field host copy failed to map staging "
                  "buffer: {}",
                  res);
      std::memcpy(mapped, reinterpret_cast<const void *>(src), src_bytes);
      device->unmap(*staging.upload);
      Stream *stream = device->get_compute_stream();
      auto [cmdlist, cmd_res] = stream->new_command_list_unique();
      TI_ERROR_IF(cmd_res != RhiResult::success,
                  "Native packed dense field host copy failed to create "
                  "command list: {}",
                  cmd_res);
      cmdlist->buffer_copy(dst_ptr, staging.upload->get_ptr(0), src_bytes);
      stream->submit_synced(cmdlist.get());
      return;
    }
    const void *src_ptr = reinterpret_cast<const void *>(src);
    std::size_t size = src_bytes;
    const RhiResult res = device->upload_data(&dst_ptr, &src_ptr, &size, 1);
    TI_ERROR_IF(res != RhiResult::success,
                "Native packed dense field host copy failed: {}", res);
    return;
  }
  auto *dst_ptr = map_cpu_dense_field_packed(
      this, dst, value_type, n, lane_count,
      "Native packed dense field host copy");
  std::memcpy(dst_ptr, reinterpret_cast<const void *>(src), src_bytes);
}

void Program::read_dense_device_span_to_host(DevicePtr src_ptr,
                                             std::uintptr_t dst,
                                             std::size_t dst_bytes) {
  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(!device || src_ptr.device != device,
              "Native dense field host readback received invalid device "
              "storage.");
  if (compile_config().arch == Arch::vulkan) {
    auto &staging = dense_field_staging_resource();
    std::lock_guard<std::mutex> lock(staging.mutex);
    if (auto new_staging = ensure_vulkan_dense_host_staging(
            device, staging.readback, staging.readback_capacity, dst_bytes,
            /*host_write=*/false, /*host_read=*/true, AllocUsage::None)) {
      staging.readback = std::move(new_staging);
    }
    Stream *stream = device->get_compute_stream();
    auto [cmdlist, cmd_res] = stream->new_command_list_unique();
    TI_ERROR_IF(cmd_res != RhiResult::success,
                "Native dense field host readback failed to create command "
                "list: {}",
                cmd_res);
    cmdlist->buffer_copy(
        staging.readback->get_ptr(0), src_ptr, dst_bytes);
    stream->submit_synced(cmdlist.get());
    void *mapped{nullptr};
    RhiResult res = device->map(*staging.readback, &mapped);
    TI_ERROR_IF(res != RhiResult::success || !mapped,
                "Native dense field host readback failed to map staging "
                "buffer: {}",
                res);
    std::memcpy(reinterpret_cast<void *>(dst), mapped, dst_bytes);
    device->unmap(*staging.readback);
    return;
  }
  void *dst_ptr = reinterpret_cast<void *>(dst);
  std::size_t size = dst_bytes;
  const RhiResult res = device->readback_data(&src_ptr, &dst_ptr, &size, 1);
  TI_ERROR_IF(res != RhiResult::success,
              "Native dense field host readback failed: {}", res);
}

bool Program::try_copy_dense_field_planes_to_host(
    const std::vector<SNode *> &planes,
    std::uintptr_t dst,
    std::size_t dst_bytes,
    std::size_t n) {
  const auto arch = compile_config().arch;
  if ((arch != Arch::cuda && arch != Arch::vulkan) || planes.empty() ||
      !dst || n == 0 || dst_bytes % planes.size() != 0) {
    return false;
  }
  synchronize();
  auto guard = acquire_runtime_resource_submission_guard();
  const auto plane_bytes = dst_bytes / planes.size();
  DevicePtr first{};
  for (std::size_t i = 0; i < planes.size(); ++i) {
    SNode *leaf = planes[i];
    if (!leaf || leaf->type != SNodeType::place || !leaf->parent ||
        leaf->parent->type != SNodeType::dense || !leaf->parent->parent ||
        leaf->parent->parent->type != SNodeType::root ||
        leaf->num_active_indices != 1 || !leaf->dt->is<PrimitiveType>() ||
        leaf->is_bit_level || leaf->dt != planes[0]->dt ||
        leaf->get_total_num_elements_towards_root() != n) {
      return false;
    }
    const std::size_t item_bytes = data_type_size(leaf->dt);
    if (item_bytes < 4 || plane_bytes % item_bytes ||
        plane_bytes / item_bytes != n ||
        get_dense_field_stride(leaf, item_bytes) != item_bytes) {
      return false;
    }
    const DevicePtr ptr = get_dense_field_device_ptr(leaf);
    if (i == 0) {
      first = ptr;
    } else if (ptr.device != first.device || ptr.alloc_id != first.alloc_id ||
               ptr.offset < first.offset || ptr.offset - first.offset != i * plane_bytes) {
      return false;
    }
  }
  ScopedRuntimeTransferStatistics transfer_statistics(
      this, RuntimeTransferKind::kDeviceToHost, dst_bytes);
  read_dense_device_span_to_host(first, dst, dst_bytes);
  return true;
}

void Program::copy_dense_field_to_host(SNode *src,
                                       std::uintptr_t dst,
                                       std::size_t dst_bytes,
                                       int value_type,
                                       std::size_t n) {
  const Arch arch = compile_config().arch;
  std::optional<RuntimeResourceSubmissionGuard> resource_submission_guard;
  if (arch == Arch::vulkan) {
    resource_submission_guard.emplace(
        acquire_runtime_resource_submission_guard());
  }
  TI_ERROR_IF(!native_dense_field_bulk_arch(arch),
              "Native dense field host readback is only available on CPU, "
              "CUDA, and Vulkan backends.");
  TI_ERROR_IF(!src || !dst,
              "Native dense field host readback received a null field or "
              "destination pointer.");
  const std::size_t item_bytes = primitive_value_type_size(value_type);
  TI_ERROR_IF(item_bytes == 0,
              "Native dense field host readback received an unsupported "
              "value type.");
  TI_ERROR_IF(n > std::numeric_limits<std::size_t>::max() / item_bytes,
              "Native dense field host readback received an oversized "
              "request.");
  const std::size_t expected_bytes = n * item_bytes;
  TI_ERROR_IF(dst_bytes != expected_bytes,
              "Native dense field host readback received mismatched "
              "destination size.");
  if (n == 0) {
    return;
  }
  ScopedRuntimeTransferStatistics transfer_statistics(
      this, RuntimeTransferKind::kDeviceToHost, dst_bytes);
  if (arch == Arch::cuda || arch == Arch::vulkan) {
    const std::size_t src_stride = get_dense_field_stride(src, item_bytes);
    TI_ERROR_IF(src_stride != item_bytes,
                "Native dense field path currently supports device host "
                "readback only for contiguous dense fields.");
    DevicePtr src_ptr = get_dense_field_device_ptr(src);
    read_dense_device_span_to_host(src_ptr, dst, dst_bytes);
    return;
  }
  std::size_t src_stride = 0;
  const auto *src_ptr = map_cpu_dense_field(this, src, value_type, n,
                                           "Native dense field host readback",
                                           &src_stride);
  auto *dst_ptr = reinterpret_cast<uint8_t *>(dst);
  if (src_stride == item_bytes) {
    std::memcpy(dst_ptr, src_ptr, dst_bytes);
    return;
  }
  for (std::size_t i = 0; i < n; ++i) {
    std::memcpy(dst_ptr + i * item_bytes, src_ptr + i * src_stride,
                item_bytes);
  }
}

void Program::copy_dense_field_packed_to_host(SNode *src,
                                              std::uintptr_t dst,
                                              std::size_t dst_bytes,
                                              int value_type,
                                              std::size_t n,
                                              int lane_count) {
  const Arch arch = compile_config().arch;
  std::optional<RuntimeResourceSubmissionGuard> resource_submission_guard;
  if (arch == Arch::vulkan) {
    resource_submission_guard.emplace(
        acquire_runtime_resource_submission_guard());
  }
  TI_ERROR_IF(!native_dense_field_bulk_arch(arch),
              "Native packed dense field host readback is only available on "
              "CPU, CUDA, and Vulkan backends.");
  TI_ERROR_IF(!src || !dst,
              "Native packed dense field host readback received a null field "
              "or destination pointer.");
  const std::size_t expected_bytes =
      dense_field_packed_bytes(value_type, n, lane_count,
                               "Native packed dense field host readback");
  TI_ERROR_IF(dst_bytes != expected_bytes,
              "Native packed dense field host readback received mismatched "
              "destination size.");
  if (n == 0) {
    return;
  }
  ScopedRuntimeTransferStatistics transfer_statistics(
      this, RuntimeTransferKind::kDeviceToHost, dst_bytes);
  check_dense_field_packed_stride(this, src, value_type, lane_count,
                                  "Native packed dense field host readback");
  if (arch == Arch::cuda || arch == Arch::vulkan) {
    DevicePtr src_ptr = get_dense_field_device_ptr(src);
    Device *device = program_impl_->get_compute_device();
    TI_ERROR_IF(!device || src_ptr.device != device,
                "Native packed dense field host readback received invalid "
                "device storage.");
    if (arch == Arch::vulkan) {
      auto &staging = dense_field_staging_resource();
      std::lock_guard<std::mutex> lock(staging.mutex);
      if (auto new_staging = ensure_vulkan_dense_host_staging(
              device, staging.readback, staging.readback_capacity, dst_bytes,
              /*host_write=*/false, /*host_read=*/true, AllocUsage::None)) {
        staging.readback = std::move(new_staging);
      }
      Stream *stream = device->get_compute_stream();
      auto [cmdlist, cmd_res] = stream->new_command_list_unique();
      TI_ERROR_IF(cmd_res != RhiResult::success,
                  "Native packed dense field host readback failed to create "
                  "command list: {}",
                  cmd_res);
      cmdlist->buffer_copy(
          staging.readback->get_ptr(0), src_ptr, dst_bytes);
      stream->submit_synced(cmdlist.get());
      void *mapped{nullptr};
      RhiResult res = device->map(*staging.readback, &mapped);
      TI_ERROR_IF(res != RhiResult::success || !mapped,
                  "Native packed dense field host readback failed to map "
                  "staging buffer: {}",
                  res);
      std::memcpy(reinterpret_cast<void *>(dst), mapped, dst_bytes);
      device->unmap(*staging.readback);
      return;
    }
    void *dst_ptr = reinterpret_cast<void *>(dst);
    std::size_t size = dst_bytes;
    const RhiResult res = device->readback_data(&src_ptr, &dst_ptr, &size, 1);
    TI_ERROR_IF(res != RhiResult::success,
                "Native packed dense field host readback failed: {}", res);
    return;
  }
  const auto *src_ptr = map_cpu_dense_field_packed(
      this, src, value_type, n, lane_count,
      "Native packed dense field host readback");
  std::memcpy(reinterpret_cast<void *>(dst), src_ptr, dst_bytes);
}

}  // namespace taichi::lang
