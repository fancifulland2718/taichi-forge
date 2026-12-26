#include "taichi/runtime/fixed_execution.h"
#include "taichi/program/runtime_fault.h"
#include "taichi/program/runtime_completion.h"
#include "taichi/rhi/interop/external_access_epoch.h"

#include <algorithm>
#include <exception>
#include <mutex>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <limits>
#include <map>
#include <set>
#include <unordered_set>
#include "taichi/aot/graph_data.h"
#include "taichi/runtime/native_operation.h"
#include "taichi/runtime/native_kernel_resource.h"
#include "taichi/runtime/native_kernel_result.h"
#include "taichi/runtime/native_image.h"
#include "taichi/runtime/native_acceleration_structure.h"
#include "taichi/program/launch_context_builder.h"
#ifdef TI_WITH_LLVM
#include "taichi/runtime/llvm/aot_graph_data.h"
#include "taichi/runtime/cpu/kernel_launcher.h"
#include "taichi/rhi/cpu/cpu_device.h"
#endif
#ifdef TI_WITH_CUDA
#include "taichi/runtime/cuda/binding_frame_replay.h"
#include "taichi/runtime/cuda/fixed_graph.h"
#include "taichi/runtime/cuda/execution_domain.h"
#include "taichi/runtime/cuda/ordered_submission.h"
#include "taichi/rhi/cuda/cuda_context.h"
#include "taichi/runtime/cuda/kernel_launcher.h"
#include "taichi/rhi/cuda/cuda_device.h"
#include "taichi/rhi/cuda/cuda_driver.h"
#endif
#ifdef TI_WITH_VULKAN
#include "taichi/runtime/gfx/aot_graph_data.h"
#include "taichi/runtime/fixed_execution_vulkan.h"
#include "taichi/rhi/vulkan/vulkan_external_access.h"
#endif

namespace taichi::lang {
struct FixedExecution::State {
  std::shared_ptr<RuntimeFaultDomain> fault_domain;
  std::vector<std::unique_ptr<FixedExecution>> storage_frames;
  std::size_t next_storage_frame{0};
  bool storage_ring_failed{false};
  std::uint32_t kind{0};
  std::size_t bytes{0};
  std::size_t workspace_bytes{0};
  // Destroy backend recordings before their retained workspace owners.
  std::vector<std::shared_ptr<NativeOperation>> native_operations;
  std::vector<std::shared_ptr<NativeKernelResourceBinding>> kernel_resources;
  std::vector<std::shared_ptr<NativeKernelResultStorage>> kernel_results;
  std::size_t native_workspace_bytes{0};
  // Host steps retire their native blocks and readback commands before staging
  // and provider owners. All selection storage/commands are prepared cold.
  DeviceAllocationUnique host_staging;
  using HostSteps = std::vector<std::function<void()>>;
  HostSteps host_steps;
  bool host_cuda{false};
  bool host_failed{false};
  static void run_host_steps(const HostSteps &steps) {
    for (const auto &step : steps)
      step();
  }
#ifdef TI_WITH_LLVM
  struct CpuStep {
    cpu::KernelLauncher *launcher{nullptr};
    std::vector<cpu::KernelLauncher::PreparedLaunch> launches;
    std::function<void()> native;
  };
  std::vector<CpuStep> cpu_steps;
  struct CpuParameter {
    char *destination;
    std::size_t slot;
    std::size_t bytes;
  };
  std::vector<CpuParameter> cpu_parameters;
  std::size_t cpu_parameter_count{0};
  static void run_cpu_steps(std::vector<CpuStep> &steps) {
    for (auto &step : steps) {
      if (step.launcher)
        step.launcher->launch_prepared(step.launches);
      else
        step.native();
    }
  }
#endif
#ifdef TI_WITH_CUDA
  // Default-stream recipes use the same coarse external ownership epoch as
  // ordinary JIT Graphs. Declare it before recordings so graph retirement
  // completes before the last external allocation owner is released.
  std::unique_ptr<PreparedExternalAccess> cuda_default_external_access;
  std::optional<cuda::KernelLauncher::SparseAccess> cuda_sparse_access;
  std::shared_ptr<cuda::ExecutionDomain> cuda_domain;
  std::shared_ptr<cuda::ExecutionInstance> cuda_registration;
  // Declared before recordings so legacy destruction drains before releasing
  // the resource's domain claim. Independent instances retain another copy.
  std::vector<std::shared_ptr<void>> cuda_provider_bindings;
  std::vector<std::shared_ptr<CudaProviderCompletionResource>> cuda_providers;
  std::unique_ptr<cuda::FixedGraph> cuda_graph;
  std::shared_ptr<cuda::FixedGraph> cuda_frame;
  std::shared_ptr<cuda::BindingFrameReplay> cuda_binding_replay;
  using CudaStep = std::variant<std::unique_ptr<cuda::FixedGraph>,
                                std::shared_ptr<NativeOperation>>;
  struct CudaInstance final : RuntimeClient, RuntimeCompletionResources {
    std::shared_ptr<RuntimeCompletionResources> operands;
    std::unique_ptr<PreparedExternalAccess> external_access;
    ExternalStreamDomain external_stream;
    std::vector<CudaStep> steps;
    std::vector<std::shared_ptr<NativeOperation>> ordered;
    std::size_t parameter_count{0};
    std::mutex parameter_mutex;
    RuntimeCompletion parameter_use;
    // Contains no ExecutionDomain reference. One domain registration owns the
    // entire recipe, including partial construction and provider-only recipes.
    std::vector<std::shared_ptr<RuntimeClient>> parts;
    std::mutex retirement_mutex;
    std::exception_ptr retirement_error;
    bool retired{false};
    void retire() override {
      std::lock_guard<std::mutex> lock(retirement_mutex);
      if (retirement_error)
        std::rethrow_exception(retirement_error);
      if (retired)
        return;
      for (const auto &part : parts) {
        try {
          part->retire();
        } catch (...) {
          if (!retirement_error)
            retirement_error = std::current_exception();
        }
      }
      if (retirement_error)
        std::rethrow_exception(retirement_error);
      steps.clear();
      parts.clear();
      ordered.clear();
      parameter_use = {};
      external_access.reset();
      std::atomic_store(&operands,
                        std::shared_ptr<RuntimeCompletionResources>{});
      retired = true;
    }
    std::size_t retained_resource_count(
        std::uint32_t kind) const noexcept override {
      const auto retained = std::atomic_load(&operands);
      return retained ? retained->retained_resource_count(kind) : 0;
    }
  };
  std::shared_ptr<CudaInstance> cuda_instance;
  std::size_t cuda_ordered_count{0};
  std::vector<CudaStep> cuda_steps;
  // Retire submitted native work before releasing graph/provider owners.
  std::unique_ptr<cuda::OrderedSubmissions> cuda_ordered;
  bool cuda_failed{false};
#endif
#ifdef TI_WITH_VULKAN
  std::shared_ptr<vulkan::ExecutionDomain> vulkan_domain;
  std::shared_ptr<vulkan::ExecutionInstance> vulkan_registration;
  struct VulkanInstance final : RuntimeClient, RuntimeCompletionResources {
    struct Slot {
      DeviceAllocationUnique parameters;
      StreamGpuTiming timing;
      std::vector<std::shared_ptr<gfx::GfxRuntime::SparseDiagnosticSnapshot>>
          diagnostics;
    };
    struct Variants {
      std::shared_ptr<const vulkan::ExecutionDomain::Commands> ordinary;
      std::shared_ptr<const vulkan::ExecutionDomain::Commands> first;
      std::shared_ptr<const vulkan::ExecutionDomain::Commands> sampled;
      std::shared_ptr<const vulkan::ExecutionDomain::Commands> sampled_first;
    };
    class UnsupportedTiming final : public StreamGpuTimingObject {
     public:
      StreamGpuTimingSnapshot snapshot() const override {
        StreamGpuTimingSnapshot result;
        result.status = "unsupported";
        return result;
      }
    };
    struct Payload {
      Device *device{nullptr};
      std::shared_ptr<gfx::GfxRuntime::FixedGraphWorkspace> workspace;
      // Branch-local mutable GlobalTmps survive every command variant.
      std::vector<std::shared_ptr<gfx::GfxRuntime::FixedGraphWorkspace>>
          branch_workspaces;
      std::shared_ptr<vulkan::ExecutionDomain::ForkJoin> fork_join;
      std::vector<std::shared_ptr<NativeOperation>> operations;
      std::vector<std::shared_ptr<NativeKernelResourceBinding>> resources;
      std::vector<std::shared_ptr<NativeKernelResultStorage>> results;
      std::vector<std::shared_ptr<gfx::GfxRuntime::GraphReplayExecutable::Slot>> recordings;
      struct ParameterTarget {
        DevicePtr destination;
        std::size_t slot;
        std::size_t bytes;
      };
      std::vector<ParameterTarget> parameter_targets;
      std::vector<Slot> slots;
    };
    std::shared_ptr<RuntimeCompletionResources> operands;
    std::shared_ptr<Payload> payload;
    std::shared_ptr<const vulkan::ExecutionDomain::Commands> commands;
    std::shared_ptr<const vulkan::ExecutionDomain::Commands> first_commands;
    std::vector<Variants> variants;
    std::size_t parameter_count{0};
    bool gpu_timing{false};
    bool sparse_diagnostics{false};
    bool external_bound{false};
    std::mutex mutex;
    bool initialized{false};
    bool retired{false};
    void retire() override {
      std::lock_guard<std::mutex> lock(mutex);
      variants.clear();
      first_commands.reset();
      commands.reset();
      payload.reset();
      std::atomic_store(&operands,
                        std::shared_ptr<RuntimeCompletionResources>{});
      retired = true;
    }
    std::size_t retained_resource_count(
        std::uint32_t kind) const noexcept override {
      const auto retained = std::atomic_load(&operands);
      return retained ? retained->retained_resource_count(kind) : 0;
    }
  };
  std::shared_ptr<VulkanInstance> vulkan_instance;
  std::shared_ptr<std::vector<SubmissionParameterValue>> vulkan_parameters;
  std::vector<std::unique_ptr<gfx::GraphReplayRegistration>> vulkan_graphs;
  gfx::GfxRuntime *vulkan_runtime{nullptr};
#endif
};

namespace {
void check_pointer_copy(void *destination, void *source, std::size_t bytes) {
  auto dst = reinterpret_cast<std::uintptr_t>(destination);
  auto src = reinterpret_cast<std::uintptr_t>(source);
  if (bytes && (!dst || !src || (dst <= src ? src - dst : dst - src) < bytes))
    throw std::invalid_argument(
        "Fixed copy pointers must be live and nonoverlapping");
}
#ifdef TI_WITH_LLVM
void *cpu_pointer(DevicePtr ptr, std::size_t bytes) {
  auto *device = dynamic_cast<cpu::CpuDevice *>(ptr.device);
  void *result = nullptr;
  if (!device || device->map_range_for_cpu_native(ptr, bytes, &result) !=
                     RhiResult::success)
    throw std::invalid_argument("Fixed CPU operation requires owned storage");
  return result;
}
#endif
#ifdef TI_WITH_CUDA
void *cuda_pointer(DevicePtr ptr) {
  auto *device = dynamic_cast<cuda::CudaDevice *>(ptr.device);
  if (!device)
    throw std::invalid_argument("Fixed CUDA operation requires CUDA storage");
  auto *base = device->get_memory_addr(ptr);
  return ptr.offset ? static_cast<char *>(base) + ptr.offset : base;
}
#endif
}  // namespace

FixedExecution::FixedExecution(
    Arch arch,
    Device &device,
    gfx::GfxRuntime *gfx_runtime,
    const std::vector<Operation> &operations,
    NativeRecordingState *sequence_state,
    std::shared_ptr<RuntimeFaultDomain> fault_domain,
    std::shared_ptr<cuda::BindingFrameReplay> binding_replay,
    std::shared_ptr<void> binding_operands,
    const VulkanSubmissionRecipe *submission_recipe,
    const OrderedStorageRing *storage_ring,
    const CudaExecutionBinding *execution_binding,
    const VulkanExecutionBinding *vulkan_binding,
    std::shared_ptr<cpu::SparseRuntimeView> cpu_view)
    : state_(std::make_unique<State>()) {
  if (cpu_view && !arch_is_cpu(arch))
    throw std::invalid_argument("CPU SNode view requires CPU execution");
  state_->fault_domain = std::move(fault_domain);
  if (vulkan_binding) {
    if (arch != Arch::vulkan || execution_binding || !state_->fault_domain ||
        storage_ring || binding_replay || binding_operands || submission_recipe)
      throw std::invalid_argument(
          "Independent Vulkan execution requires a qualified fixed recipe");
#ifdef TI_WITH_VULKAN
    if (!vulkan_binding->domain || !vulkan_binding->operands ||
        !vulkan_binding->domain->belongs_to(state_->fault_domain))
      throw std::invalid_argument(
          "Fixed Vulkan execution requires its runtime domain and operands");
    if (vulkan_binding->retirement_parts && !vulkan_binding->instance)
      throw std::invalid_argument(
          "Grouped Vulkan preparation requires its logical instance owner");
    if (operations.empty())
      throw std::invalid_argument("Independent Vulkan execution is empty");
    if (vulkan_binding->parameter_count > std::numeric_limits<std::size_t>::max() / 8)
      throw std::invalid_argument("Vulkan submission parameter size overflows address space");
    state_->vulkan_domain = vulkan_binding->domain;
    state_->vulkan_registration = vulkan_binding->instance;
#else
    throw std::invalid_argument("Vulkan execution domains are unavailable");
#endif
  }
  if (execution_binding) {
    if (arch != Arch::cuda || !state_->fault_domain ||
        !execution_binding->domain || !execution_binding->operands ||
        storage_ring || binding_replay || binding_operands || submission_recipe)
      throw std::invalid_argument(
          "Independent fixed execution requires an owned CUDA capture recipe");
#ifdef TI_WITH_CUDA
    if (!execution_binding->domain->belongs_to(state_->fault_domain))
      throw std::invalid_argument(
          "Fixed execution domain belongs to another runtime owner");
    state_->cuda_domain = execution_binding->domain;
    state_->cuda_registration = execution_binding->instance;
    if (execution_binding->retirement_parts && !state_->cuda_registration)
      throw std::invalid_argument(
          "Grouped CUDA preparation requires its logical instance owner");
#else
    throw std::invalid_argument("CUDA execution domains are unavailable");
#endif
  }
  if (storage_ring) {
    if ((!arch_is_cpu(arch) && arch != Arch::cuda && arch != Arch::vulkan) ||
        binding_replay || binding_operands || submission_recipe)
      throw std::invalid_argument(
          "Ordered storage rings require an ordinary CPU/CUDA/Vulkan queue");
    const auto width = storage_ring->frame_size(operations.size());
    for (const auto &operation : operations) {
      if (const auto *dispatch = std::get_if<Dispatch>(&operation)) {
        if (!dispatch->resources.empty() ||
            dispatch->indirect_dispatch != kDeviceNullPtr ||
            dispatch->bounded_extent != kDeviceNullPtr)
          throw std::invalid_argument(
              "Ordered storage rings require ordinary buffer dispatches");
      } else if (!std::holds_alternative<BufferCopy>(operation) &&
                 !std::holds_alternative<BufferFill>(operation)) {
        throw std::invalid_argument(
            "Ordered storage rings require kernel/copy/fill operations");
      }
    }
    state_->storage_frames.reserve(storage_ring->capacity);
    for (std::size_t offset = 0; offset < operations.size(); offset += width) {
      std::vector<Operation> frame(operations.begin() + offset,
                                  operations.begin() + offset + width);
      auto prepared = std::make_unique<FixedExecution>(
          arch, device, gfx_runtime, frame, nullptr, state_->fault_domain,
          nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, cpu_view);
      if (!state_->storage_frames.empty() &&
          prepared->execution_kind() != state_->kind)
        throw std::invalid_argument("Ordered storage ring frame kinds differ");
      state_->kind = prepared->execution_kind();
      const auto add = [](std::size_t &total, std::size_t bytes) {
        if (bytes > std::numeric_limits<std::size_t>::max() - total)
          throw std::invalid_argument("Ordered storage ring size overflow");
        total += bytes;
      };
      add(state_->bytes, prepared->argument_bytes());
      add(state_->workspace_bytes, prepared->workspace_bytes());
      state_->storage_frames.push_back(std::move(prepared));
    }
    return;
  }
  if (submission_recipe) {
    if (arch != Arch::vulkan)
      throw std::invalid_argument("Selected Vulkan submission requires Vulkan");
    submission_recipe->validate(operations.size());
    for (const auto &operation : operations) {
      if (std::holds_alternative<std::shared_ptr<const Branch>>(operation) ||
          std::holds_alternative<std::shared_ptr<const While>>(operation) ||
          std::holds_alternative<std::shared_ptr<const Parallel>>(operation))
        throw std::invalid_argument(
            "Vulkan submission recipes require a flat replay sequence");
    }
  }
  if (binding_replay) {
    if (arch != Arch::cuda || !binding_operands)
      throw std::invalid_argument(
          "Shared binding replay requires CUDA and owned operands");
#ifdef TI_WITH_CUDA
    if (!binding_replay->belongs_to(state_->fault_domain))
      throw std::invalid_argument(
          "CUDA binding replay belongs to another runtime owner");
    for (const auto &operation : operations) {
      if (const auto *dispatch = std::get_if<Dispatch>(&operation)) {
        if (dispatch->bounded_extent != kDeviceNullPtr ||
            dispatch->indirect_dispatch != kDeviceNullPtr ||
            dispatch->adaptive_block_dim)
          throw std::invalid_argument(
              "CUDA binding replay requires fixed dispatches");
      } else if (const auto *native =
                     std::get_if<std::shared_ptr<NativeOperation>>(
                         &operation)) {
        if (!*native ||
            (*native)->execution_mode() != NativeOperationMode::cuda_capture)
          throw std::invalid_argument(
              "CUDA binding replay requires capture-compatible native "
              "operations");
      } else if (!std::holds_alternative<BufferCopy>(operation) &&
                 !std::holds_alternative<BufferFill>(operation)) {
        throw std::invalid_argument(
            "CUDA binding replay requires a flat operation sequence");
      }
    }
#else
    throw std::invalid_argument(
        "CUDA binding replay is unavailable in this runtime");
#endif
  }
  if (state_->fault_domain)
    state_->fault_domain->throw_if_submission_disallowed(
        "prepare fixed execution");
  if (operations.empty())
    throw std::invalid_argument("Fixed execution requires a nonempty batch");
  // Selected Vulkan admits one explicit flat fork/join region. Other Vulkan
  // routes retain their existing rejection; no persistent plan format changes.
  const Parallel *vulkan_parallel = nullptr;
  std::size_t vulkan_parallel_index = 0;
  if (vulkan_binding) {
    for (std::size_t i = 0; i < operations.size(); ++i) {
      if (const auto *parallel =
              std::get_if<std::shared_ptr<const Parallel>>(&operations[i])) {
        if (!*parallel || vulkan_parallel)
          throw std::invalid_argument(
              "Selected Vulkan parallel requires one nonnull flat fork/join region");
        vulkan_parallel = parallel->get();
        vulkan_parallel_index = i;
      }
    }
    if (vulkan_parallel) {
      for (const auto &operation : operations) {
        if (const auto *dispatch = std::get_if<Dispatch>(&operation)) {
          if (dispatch->indirect_dispatch != kDeviceNullPtr ||
              dispatch->bounded_extent != kDeviceNullPtr ||
              dispatch->adaptive_block_dim)
            throw std::invalid_argument(
                "Selected Vulkan parallel requires ordinary dispatch boundaries");
        } else if (!std::holds_alternative<BufferCopy>(operation) &&
                   !std::holds_alternative<BufferFill>(operation) &&
                   !std::holds_alternative<std::shared_ptr<const Parallel>>(
                       operation)) {
          throw std::invalid_argument(
              "Selected Vulkan parallel cannot combine control or native operations");
        }
      }
    }
  }
  // Validate every descriptor before preparing backend state or commands.
  std::unordered_set<const NativeOperation *> owners;
  NativeRecordingState recording_state =
      sequence_state ? *sequence_state : NativeRecordingState{};
  std::unordered_set<const void *> active_controls;
  bool has_host_selection = false;
#ifdef TI_WITH_CUDA
  std::vector<std::pair<cuda::KernelLauncher *, KernelLaunchHandle>>
      cuda_sparse_dispatches;
#endif
  const auto validate_private_resources = [&](const auto &resources,
                                               bool inside_control) {
#ifdef TI_WITH_VULKAN
    if (vulkan_binding) {
      for (const auto &use : resources) {
        const auto &resource = use.resource;
        if (!resource || resource->arch() != arch ||
            &resource->device() != &device ||
            (!vulkan_binding->private_resources.count(resource.get()) &&
             (!gfx_runtime || !gfx_runtime->has_fixed_shared_ray_access(
                                  vulkan_binding->workspace, use))))
          throw std::invalid_argument(
              "Independent Vulkan stateful resource must belong to this "
              "prepared instance or hold a qualified AS loan");
        if (inside_control)
          throw std::invalid_argument(
              "Independent Vulkan stateful resources require a flat region");
      }
    }
#endif
  };
  std::function<void(const std::vector<Operation> &, NativeRecordingState &,
                     bool)>
      validate;
  validate = [&](const std::vector<Operation> &operations,
                 NativeRecordingState &recording_state, bool inside_control) {
    for (const auto &operation : operations) {
#ifdef TI_WITH_VULKAN
      if (vulkan_binding) {
        if (std::holds_alternative<std::shared_ptr<const Branch>>(operation))
          throw std::invalid_argument(
              "Independent Vulkan execution requires fixed device while control");
        if (const auto *dispatch = std::get_if<Dispatch>(&operation)) {
          std::map<std::size_t, std::size_t> offsets;
          for (const auto &patch : dispatch->parameters) {
            if (!dispatch->kernel ||
                patch.slot >= vulkan_binding->parameter_count ||
                (patch.bytes != 4 && patch.bytes != 8) ||
                patch.argument_offset % 4 ||
                patch.argument_offset > dispatch->kernel->args_size ||
                dispatch->kernel->args_size - patch.argument_offset <
                    patch.bytes)
              throw std::invalid_argument(
                  "Invalid Vulkan integer submission parameter binding");
            const auto next = offsets.lower_bound(patch.argument_offset);
            if ((next != offsets.end() &&
                 next->first - patch.argument_offset < patch.bytes) ||
                (next != offsets.begin() &&
                 patch.argument_offset - std::prev(next)->first <
                     std::prev(next)->second))
              throw std::invalid_argument("Overlapping Vulkan submission parameter bindings");
            offsets.emplace(patch.argument_offset, patch.bytes);
          }
        }
      }
#endif

      if (const auto *value =
              std::get_if<std::shared_ptr<const Branch>>(&operation)) {
        const auto &branch = *value;
        if (!branch || branch->selector.device != &device ||
            branch->selector.offset % 4 ||
            (!arch_is_cpu(arch) && arch != Arch::cuda &&
             !(arch == Arch::vulkan && branch->mode == BranchExecutionMode::host)))
          throw std::invalid_argument(
              "Fixed branch requires a supported lowering and aligned selector storage");
        const bool host = branch->mode == BranchExecutionMode::host;
        if (host && execution_binding)
          throw std::invalid_argument(
              "Host selection has no independent CUDA execution contract");
        const bool masked = branch->mode == BranchExecutionMode::cuda_masked;
        if (!host && !masked && branch->mode != BranchExecutionMode::native)
          throw std::invalid_argument("Unsupported fixed branch execution mode");
        if (masked) {
          const auto flat = [](const auto &region) {
            return std::all_of(region.begin(), region.end(), [](const auto &op) {
              const auto *dispatch = std::get_if<Dispatch>(&op);
              return dispatch && !dispatch->indirect_dispatch.alloc_id &&
                     !dispatch->bounded_extent.alloc_id &&
                     !dispatch->adaptive_block_dim;
            });
          };
          if (arch != Arch::cuda || inside_control || !flat(branch->condition) ||
              !std::all_of(branch->bodies.begin(), branch->bodies.end(), flat))
            throw std::invalid_argument(
                "Selected CUDA masked branch requires flat kernel regions on CUDA");
        }
        if (host && inside_control && !arch_is_cpu(arch))
          throw std::invalid_argument(
              "Native GPU control cannot contain host selection");
        has_host_selection |= host;
        branch->selection.validate(branch->bodies.size());
        if (!active_controls.insert(branch.get()).second)
          throw std::invalid_argument(
              "Fixed control descriptors contain a cycle");
        // Conditions execute exactly once. Only native GPU control restricts
        // their execution mode; conditional fact joins apply to both modes.
        const bool native_control = !host;
        validate(branch->condition, recording_state, native_control);
        auto joined = recording_state.initialized;
        bool first = branch->selection.has_default;
        for (const auto &body : branch->bodies) {
          auto facts = recording_state.control_branch();
          validate(body, facts, native_control);
          if (first) {
            joined = std::move(facts.initialized);
            first = false;
          } else {
            for (auto it = joined.begin(); it != joined.end();) {
              if (facts.initialized.count(*it))
                ++it;
              else
                it = joined.erase(it);
            }
          }
        }
        // With no default, the untouched incoming state is also a path. Only
        // facts true on every path reach the suffix; opaque facts are
        // unchanged.
        recording_state.initialized = std::move(joined);
        active_controls.erase(branch.get());
        continue;
      }
      if (const auto *value =
              std::get_if<std::shared_ptr<const Parallel>>(&operation)) {
        const auto &parallel = *value;
        if ((arch != Arch::cuda && !(arch == Arch::vulkan && vulkan_binding)) ||
            inside_control || !parallel || parallel->branches.size() < 2)
          throw std::invalid_argument(
              "Fixed parallel requires CUDA or selected Vulkan, a flat region "
              "and at least two branches");
        CudaImageAccess fork_images;
        for (const auto &branch : parallel->branches) {
          if (branch.empty())
            throw std::invalid_argument(
                "Fixed parallel requires nonempty branches");
          for (const auto &item : branch) {
            const auto *dispatch = std::get_if<Dispatch>(&item);
            if (!dispatch || dispatch->bounded_extent != kDeviceNullPtr ||
                dispatch->indirect_dispatch != kDeviceNullPtr)
              throw std::invalid_argument(
                  "Fixed parallel requires ordinary kernel branches");
          }
          auto branch_state = recording_state.control_branch();
          validate(branch, branch_state, true);
          if (arch == Arch::cuda) {
            CudaImageAccess branch_images;
            for (const auto &item : branch)
              for (const auto &resource : std::get<Dispatch>(item).resources)
                branch_images.record(resource.get());
            fork_images.merge_concurrent(branch_images);
          }
        }
        continue;
      }
      if (const auto *value =
              std::get_if<std::shared_ptr<const While>>(&operation)) {
        const auto &loop = *value;
        if (!loop || loop->predicate.device != &device ||
            loop->predicate.offset % 4 || loop->body.empty())
          throw std::invalid_argument(
              "Fixed while requires aligned predicate storage and nonempty "
              "bodies");
        const bool host = loop->host_control;
        if (host && (arch != Arch::cuda || inside_control || execution_binding ||
                     loop->vulkan || loop->cuda_control))
          throw std::invalid_argument(
              "Host while requires ordinary CUDA execution outside native GPU "
              "control");
        has_host_selection |= host;
        if ((arch == Arch::vulkan) != bool(loop->vulkan))
          throw std::invalid_argument(
              "Fixed while requires a matching selected Vulkan recipe on "
              "Vulkan only");
        if (loop->cuda_control) {
          const auto flat = [](const auto &region) {
            return std::all_of(region.begin(), region.end(), [](const auto &op) {
              return std::holds_alternative<Dispatch>(op);
            });
          };
          if (arch != Arch::cuda || inside_control || !flat(loop->condition) ||
              !flat(loop->body))
            throw std::invalid_argument(
                "Selected CUDA control requires flat kernel "
                "regions on CUDA");
          loop->cuda_control->validate(
              loop->condition.size(), loop->condition.size() + loop->body.size(),
              loop->continue_while_nonzero);
          for (const auto &inner : loop->cuda_control->inners)
            if (inner.predicate.device != &device ||
                !inner.predicate.alloc_id || inner.predicate.offset % 4)
              throw std::invalid_argument(
                  "Invalid CUDA nested predicate storage");
        }
        if (loop->vulkan) {
          const auto &control = *loop->vulkan;
          const auto valid = [&](DevicePtr ptr) {
            return ptr.device == &device && ptr.alloc_id && ptr.offset % 4 == 0;
          };
          const auto flat = [](const auto &region) {
            return std::all_of(region.begin(), region.end(),
                               [](const auto &op) {
                                 return std::holds_alternative<Dispatch>(op);
                               });
          };
          if (inside_control || !loop->continue_while_nonzero ||
              !valid(control.counter) ||
              (control.status != kDeviceNullPtr && !valid(control.status)) ||
              !flat(loop->condition) || !flat(loop->body))
            throw std::invalid_argument(
                "Invalid flat Vulkan structured recording recipe");
          if (control.nested) {
            if (!control.recipe.chunks.empty())
              throw std::invalid_argument(
                  "Nested Vulkan control cannot carry flat chunks");
            control.nested->validate(loop->condition.size(),
                                     loop->condition.size() + loop->body.size(),
                                     loop->max_iterations);
            for (const auto &inner : control.nested->inners)
              if (!valid(inner.predicate) || !valid(inner.counter) ||
                  (inner.status && !valid(*inner.status)))
                throw std::invalid_argument(
                    "Invalid Vulkan inner control storage");
          } else {
            control.recipe.validate(loop->max_iterations);
          }
        }
        if (!active_controls.insert(loop.get()).second)
          throw std::invalid_argument(
              "Fixed control descriptors contain a cycle");
        auto condition = recording_state.control_branch();
        validate(loop->condition, condition, !host);
        // The initial condition always executes, including a zero budget. Body
        // facts cannot escape a possibly zero-trip loop.
        recording_state.initialized = condition.initialized;
        auto body = condition;
        validate(loop->body, body, !host);
        // Monotonic initialization plus stateless operations is loop-invariant;
        // do not rewalk or unroll regions to validate another iteration.
        for (const auto *resource : condition.initialized)
          if (!body.initialized.count(resource))
            throw std::invalid_argument(
                "Loop providers cannot invalidate established initialization "
                "facts");
        active_controls.erase(loop.get());
        continue;
      }
      if (const auto *dispatch = std::get_if<Dispatch>(&operation)) {
        if (dispatch->adaptive_block_dim &&
            (arch != Arch::cuda || dispatch->bounded_extent == kDeviceNullPtr ||
             !dispatch->bounded_binding_identity))
          throw std::invalid_argument(
              "Adaptive launch requires a CUDA bounded binding identity");
        if (dispatch->bounded_extent != kDeviceNullPtr &&
            ((!arch_is_cpu(arch) && arch != Arch::cuda) || inside_control ||
             dispatch->indirect_dispatch != kDeviceNullPtr ||
             dispatch->bounded_extent.device != &device ||
             dispatch->bounded_extent.offset % 4 || !dispatch->bounded_capacity ||
             dispatch->bounded_capacity >
                 std::numeric_limits<std::int32_t>::max()))
          throw std::invalid_argument(
              "Exact bounded launch requires a flat CPU/CUDA range and i32 capacity");
        if (dispatch->indirect_dispatch != kDeviceNullPtr &&
            (arch != Arch::vulkan || inside_control ||
             dispatch->indirect_dispatch.device != &device ||
             dispatch->indirect_dispatch.offset % 4))
          throw std::invalid_argument(
              "Indirect dispatch requires a flat Vulkan recording and aligned packet");
        if (!dispatch->kernel || !dispatch->context ||
            !dispatch->context->argpack_ptrs.empty())
          throw std::invalid_argument(
              "Fixed execution requires loaded entries without "
              "Program-owned ArgPacks");
        const auto &result = dispatch->context->prepared_result;
        if ((dispatch->kernel->ret_size && !result) ||
            (result && !result->matches(arch, device, *dispatch->kernel)))
          throw std::invalid_argument(
              "Fixed kernel returns require matching owned result storage");
        if (result)
          state_->kernel_results.push_back(result);
#ifdef TI_WITH_CUDA
        if (arch == Arch::cuda) {
          auto *kernel = dynamic_cast<llvm_aot::KernelImpl *>(dispatch->kernel);
          auto *launcher =
              kernel ? dynamic_cast<cuda::KernelLauncher *>(&kernel->launcher())
                     : nullptr;
          if (!launcher)
            throw std::invalid_argument(
                "CUDA execution domain requires a CUDA kernel launcher");
          if (execution_binding) {
            const auto view = execution_binding->runtime_views.find(launcher);
            launcher->validate_execution_domain(
                kernel->handle(), view == execution_binding->runtime_views.end()
                                      ? nullptr
                                      : view->second.get());
          } else
            cuda_sparse_dispatches.emplace_back(launcher, kernel->handle());
        }
#endif
        std::set<std::vector<int>> resource_arguments;
        for (const auto &resource : dispatch->resources) {
          if (!resource ||
              !resource_arguments.insert(resource->argument()).second)
            throw std::invalid_argument(
                "Duplicate or null kernel resource owner");
          resource->validate(arch, device, *dispatch->kernel,
                             *dispatch->context, recording_state);
          validate_private_resources(resource->vulkan_stateful_resources(),
                                     inside_control);
          state_->kernel_resources.push_back(resource);
        }
        for (const auto &[index, param] : dispatch->kernel->nested_parameters) {
          // One qualified root owner covers every nested pack in its subtree.
          // Resolved pointers alone cannot keep their storage alive for replay.
          if (param.is_argpack && index.size() == 1 &&
              !resource_arguments.count(index))
            throw std::invalid_argument(
                "Fixed ArgPacks require generation-qualified root owners");
          if ((param.ptype == ParameterType::kTexture ||
                param.ptype == ParameterType::kRWTexture ||
                param.ptype == ParameterType::kAccelerationStructure ||
                param.ptype == ParameterType::kTextureCollection) &&
               !resource_arguments.count(index))
            throw std::invalid_argument(
                "Fixed kernel resources require generation-qualified owners");
        }
      } else if (const auto *copy = std::get_if<BufferCopy>(&operation)) {
        if (copy->source.device != &device ||
            copy->destination.device != &device)
          throw std::invalid_argument(
              "Fixed copy storage belongs to another device");
      } else if (const auto *fill = std::get_if<BufferFill>(&operation)) {
        if (fill->destination.device != &device ||
            fill->destination.offset % 4 || fill->bytes % 4)
          throw std::invalid_argument(
              "Fixed fill requires aligned 32-bit storage");
      } else {
        const auto &native =
            std::get<std::shared_ptr<NativeOperation>>(operation);
        if (!native || native->arch() != arch || &native->device() != &device)
          throw std::invalid_argument(
              "Fixed native operation belongs to another execution device");
        const auto mode = native->execution_mode();
        if (execution_binding)
          native->validate_cuda_execution_domain();
        if (vulkan_binding) {
          native->validate_vulkan_execution_domain();
          validate_private_resources(
              native->vulkan_recording_requirements().stateful_resources,
              inside_control);
        }
        if (vulkan_binding && inside_control &&
            native->vulkan_recording_requirements().graphics_queue)
          throw std::invalid_argument(
              "Independent Vulkan graphics requires a flat execution region");
        if (!((arch_is_cpu(arch) && mode == NativeOperationMode::cpu) ||
              (arch == Arch::cuda &&
               (mode == NativeOperationMode::cuda_capture ||
                mode == NativeOperationMode::cuda_ordered ||
                mode == NativeOperationMode::cuda_synchronous)) ||
              (arch == Arch::vulkan &&
               mode == NativeOperationMode::vulkan_inline)))
          throw std::invalid_argument(
              "Fixed native operation mode/backend mismatch");
        if (inside_control && arch == Arch::cuda &&
            mode != NativeOperationMode::cuda_capture)
          throw std::invalid_argument(
              "GPU control cannot contain host-invoked native operations");
        native->validate_recording(recording_state);
        if (owners.insert(native.get()).second) {
          state_->native_operations.push_back(native);
          if (native->workspace_bytes() >
              std::numeric_limits<std::size_t>::max() - state_->workspace_bytes)
            throw std::invalid_argument(
                "Native workspace accounting overflows address space");
          state_->workspace_bytes += native->workspace_bytes();
        }
      }
    }
  };
  validate(operations, recording_state, false);
#ifdef TI_WITH_CUDA
  if (arch == Arch::cuda && !execution_binding) {
    state_->cuda_sparse_access.emplace(
        cuda::KernelLauncher::prepare_sparse_graph_access(
            cuda_sparse_dispatches));
    state_->cuda_sparse_access->submit([] {});
  }
  if (arch == Arch::cuda) {
    std::unordered_set<CudaProviderCompletionResource *> providers;
    const auto identity =
        state_->cuda_domain ? state_->cuda_domain->snapshot().identity : 0;
    for (const auto &operation : state_->native_operations) {
      auto provider = operation->cuda_ordered_resource();
      if (provider && providers.insert(provider.get()).second) {
        state_->cuda_provider_bindings.push_back(
            provider->bind_execution_domain(identity));
        state_->cuda_providers.push_back(std::move(provider));
      }
    }
  }
#endif
#ifdef TI_WITH_CUDA
  if (binding_replay) {
    std::vector<std::vector<std::uint64_t>> invariants;
    invariants.reserve(state_->native_operations.size());
    for (const auto &operation : state_->native_operations)
      invariants.push_back(operation->cuda_binding_frame_invariants());
    binding_replay->validate_invariants(std::move(invariants));
  }
#endif
  state_->native_workspace_bytes = state_->workspace_bytes;
  if (has_host_selection && !arch_is_cpu(arch)) {
    if (arch != Arch::cuda && arch != Arch::vulkan)
      throw std::invalid_argument("Host selection requires CUDA or Vulkan");
    state_->host_cuda = arch == Arch::cuda;
    // The full validation above must finish before any backend allocation or
    // capture. Child blocks receive incoming facts, not the final joined facts.
    std::function<std::function<std::int32_t()>(DevicePtr)> reader;
#ifdef TI_WITH_CUDA
    if (arch == Arch::cuda) {
      if (!state_->fault_domain)
        state_->fault_domain = std::make_shared<RuntimeFaultDomain>(arch, 0);
      reader = [](DevicePtr ptr) {
        return [source = cuda_pointer(ptr)] {
          std::int32_t value;
          CUDADriver::get_instance().memcpy_device_to_host(&value, source, 4);
          return value;
        };
      };
    }
#endif
#ifdef TI_WITH_VULKAN
    if (arch == Arch::vulkan) {
      if (!gfx_runtime)
        throw std::invalid_argument("Host Vulkan selection requires a runtime");
      auto staging = device.allocate_memory_unique(
          {4, false, true, false, AllocUsage::None});
      if (staging.second != RhiResult::success)
        throw std::runtime_error("Cannot allocate host selector staging");
      state_->host_staging = std::move(staging.first);
      state_->workspace_bytes += 4;
      reader = [&, staging = state_->host_staging.get()](DevicePtr ptr) {
        auto command = device.get_compute_stream()->new_command_list_unique();
        if (command.second != RhiResult::success)
          throw std::runtime_error("Cannot prepare host selector readback");
        std::shared_ptr<CommandList> commands(std::move(command.first));
        commands->memory_barrier();
        commands->buffer_copy(staging->get_ptr(), ptr, 4);
        commands->memory_barrier();
        return [device = &device, gfx_runtime, staging, commands] {
          (void)gfx_runtime->flush_if_pending();
          device->get_compute_stream()->submit_synced(commands.get());
          void *mapped = nullptr;
          if (device->map(*staging, &mapped) != RhiResult::success)
            throw std::runtime_error("Cannot map host selector staging");
          std::int32_t value;
          std::memcpy(&value, mapped, 4);
          device->unmap(*staging);
          return value;
        };
      };
    }
#endif
    if (!reader)
      throw std::invalid_argument("Host selection backend is not compiled");
    std::function<State::HostSteps(const std::vector<Operation> &,
                                  NativeRecordingState &)>
        prepare;
    prepare = [&](const std::vector<Operation> &region,
                  NativeRecordingState &facts) {
      State::HostSteps steps;
      std::vector<Operation> block;
      const auto flush = [&] {
        if (block.empty())
          return;
        auto prepared = std::make_shared<FixedExecution>(
            arch, device, gfx_runtime, block, &facts, state_->fault_domain);
        // Shared provider workspace was counted once by the outer validation.
        const auto extra = prepared->workspace_bytes() -
                           prepared->state_->native_workspace_bytes;
        if (prepared->argument_bytes() >
                std::numeric_limits<std::size_t>::max() - state_->bytes ||
            extra > std::numeric_limits<std::size_t>::max() -
                        state_->workspace_bytes)
          throw std::invalid_argument("Host control storage size overflow");
        state_->bytes += prepared->argument_bytes();
        state_->workspace_bytes += extra;
        steps.push_back([prepared] { prepared->run(); });
        block.clear();
      };
      for (const auto &operation : region) {
        const auto *loop_value =
            std::get_if<std::shared_ptr<const While>>(&operation);
        if (loop_value && (*loop_value)->host_control) {
          flush();
          const auto &loop = **loop_value;
          struct PreparedWhile {
            std::function<std::int32_t()> read;
            State::HostSteps condition;
            State::HostSteps body;
          };
          auto prepared = std::make_shared<PreparedWhile>();
          prepared->read = reader(loop.predicate);
          auto condition = facts.control_branch();
          prepared->condition = prepare(loop.condition, condition);
          facts.initialized = condition.initialized;
          auto body = condition;
          prepared->body = prepare(loop.body, body);
          steps.push_back([prepared, budget = loop.max_iterations,
                           nonzero = loop.continue_while_nonzero] {
            State::run_host_steps(prepared->condition);
            for (std::uint64_t iteration = 0;
                 iteration < budget && ((prepared->read() != 0) == nonzero);
                 ++iteration) {
              State::run_host_steps(prepared->body);
              State::run_host_steps(prepared->condition);
            }
          });
          continue;
        }
        const auto *value =
            std::get_if<std::shared_ptr<const Branch>>(&operation);
        if (!value || (*value)->mode != BranchExecutionMode::host) {
          block.push_back(operation);
          continue;
        }
        flush();
        const auto &branch = **value;
        struct PreparedBranch {
          std::function<std::int32_t()> read;
          State::HostSteps condition;
          std::vector<State::HostSteps> bodies;
        };
        auto prepared = std::make_shared<PreparedBranch>();
        prepared->read = reader(branch.selector);
        prepared->condition = prepare(branch.condition, facts);
        auto joined = facts.initialized;
        bool first = branch.selection.has_default;
        for (const auto &body : branch.bodies) {
          auto selected = facts.control_branch();
          prepared->bodies.push_back(prepare(body, selected));
          if (first) {
            joined = std::move(selected.initialized);
            first = false;
          } else {
            for (auto it = joined.begin(); it != joined.end();) {
              if (selected.initialized.count(*it))
                ++it;
              else
                it = joined.erase(it);
            }
          }
        }
        facts.initialized = std::move(joined);
        steps.push_back([prepared, selection = branch.selection] {
          State::run_host_steps(prepared->condition);
          const auto index =
              selection.select(prepared->read(), prepared->bodies.size());
          if (index < prepared->bodies.size())
            State::run_host_steps(prepared->bodies[index]);
        });
      }
      flush();
      return steps;
    };
    auto facts = sequence_state ? *sequence_state : NativeRecordingState{};
    state_->host_steps = prepare(operations, facts);
    state_->kind = 5;
    if (sequence_state)
      *sequence_state = std::move(recording_state);
    return;
  }
#ifdef TI_WITH_LLVM
  if (arch_is_cpu(arch)) {
    std::function<std::vector<State::CpuStep>(const std::vector<Operation> &)>
        prepare;
    prepare = [&](const std::vector<Operation> &operations) {
      std::vector<State::CpuStep> steps;
      for (const auto &operation : operations) {
        if (const auto *value =
                std::get_if<std::shared_ptr<const Branch>>(&operation)) {
          const auto &branch = **value;
          auto *selector =
              static_cast<std::int32_t *>(cpu_pointer(branch.selector, 4));
          struct PreparedBranch {
            std::vector<State::CpuStep> condition;
            std::vector<std::vector<State::CpuStep>> bodies;
          };
          auto prepared = std::make_shared<PreparedBranch>();
          prepared->condition = prepare(branch.condition);
          for (const auto &body : branch.bodies)
            prepared->bodies.push_back(prepare(body));
          steps.push_back(
              {nullptr, {}, [selector, selection = branch.selection, prepared] {
                 State::run_cpu_steps(prepared->condition);
                 const auto index =
                     selection.select(*selector, prepared->bodies.size());
                 if (index < prepared->bodies.size())
                   State::run_cpu_steps(prepared->bodies[index]);
               }});
          continue;
        }
        if (const auto *value =
                std::get_if<std::shared_ptr<const While>>(&operation)) {
          const auto &loop = **value;
          auto *predicate =
              static_cast<std::uint32_t *>(cpu_pointer(loop.predicate, 4));
          auto condition = std::make_shared<std::vector<State::CpuStep>>(
              prepare(loop.condition));
          auto body =
              std::make_shared<std::vector<State::CpuStep>>(prepare(loop.body));
          steps.push_back(
              {nullptr,
               {},
               [condition, body, predicate, budget = loop.max_iterations,
                nonzero = loop.continue_while_nonzero] {
                 State::run_cpu_steps(*condition);
                 for (std::uint64_t iteration = 0;
                      iteration < budget && ((*predicate != 0) == nonzero);
                      ++iteration) {
                   State::run_cpu_steps(*body);
                   State::run_cpu_steps(*condition);
                 }
               }});
          continue;
        }
        if (const auto *dispatch = std::get_if<Dispatch>(&operation)) {
          auto *loaded = dynamic_cast<llvm_aot::KernelImpl *>(dispatch->kernel);
          auto *launcher =
              loaded ? dynamic_cast<cpu::KernelLauncher *>(&loaded->launcher())
                     : nullptr;
          if (!launcher)
            throw std::invalid_argument("Fixed CPU entry is not registered");
          if (steps.empty() || steps.back().launcher != launcher)
            steps.push_back({launcher, {}, {}});
          steps.back().launches.push_back(
              launcher->prepare_launch(loaded->handle(), *dispatch->context, cpu_view));
          auto &launch = steps.back().launches.back();
          for (const auto &patch : dispatch->parameters) {
            state_->cpu_parameters.push_back({
                launch.scalar_argument(patch.argument_offset, patch.bytes),
                patch.slot, patch.bytes});
            state_->cpu_parameter_count =
                std::max(state_->cpu_parameter_count, patch.slot + 1);
          }
          state_->bytes += dispatch->context->arg_buffer_size +
                           dispatch->context->arg_buffer_prefix_size();
        } else if (const auto *native =
                       std::get_if<std::shared_ptr<NativeOperation>>(
                           &operation)) {
          steps.push_back(
              {nullptr, {}, [native = *native] { native->run_cpu(); }});
        } else {
          State::CpuStep step;
          if (const auto *copy = std::get_if<BufferCopy>(&operation)) {
            auto bytes = copy->bytes;
            auto *dst = cpu_pointer(copy->destination, bytes);
            auto *src = cpu_pointer(copy->source, bytes);
            check_pointer_copy(dst, src, bytes);
            step.native = [dst, src, bytes] {
              if (bytes)
                std::memcpy(dst, src, bytes);
            };
          } else {
            const auto &fill = std::get<BufferFill>(operation);
            auto *dst = static_cast<std::uint32_t *>(
                cpu_pointer(fill.destination, fill.bytes));
            auto count = fill.bytes / 4;
            auto value = fill.value;
            step.native = [dst, count, value] {
              if (count)
                std::fill_n(dst, count, value);
            };
          }
          steps.push_back(std::move(step));
        }
      }
      return steps;
    };
    state_->cpu_steps = prepare(operations);
    if (sequence_state)
      *sequence_state = std::move(recording_state);
    return;
  }
#endif
#ifdef TI_WITH_CUDA
  if (arch == Arch::cuda) {
    if (!state_->fault_domain &&
        std::any_of(state_->native_operations.begin(), state_->native_operations.end(),
                    [](const auto &op) {
                      return op->execution_mode() == NativeOperationMode::cuda_ordered;
                    }))
      state_->fault_domain = std::make_shared<RuntimeFaultDomain>(Arch::cuda, 0);
    using CudaOperation = cuda::FixedGraph::Operation;
    if (execution_binding) {
      struct InstanceOperands final : RuntimeCompletionResources {
        std::shared_ptr<RuntimeCompletionResources> bindings;
        std::vector<std::shared_ptr<NativeOperation>> operations;
        std::vector<std::shared_ptr<NativeKernelResourceBinding>> resources;
        std::vector<std::shared_ptr<NativeKernelResultStorage>> results;
        std::vector<std::shared_ptr<void>> provider_bindings;
        std::size_t retained_resource_count(
            std::uint32_t kind) const noexcept override {
          return bindings->retained_resource_count(kind);
        }
      };
      auto retained = std::make_shared<InstanceOperands>();
      retained->bindings = execution_binding->operands;
      retained->operations = state_->native_operations;
      retained->resources = state_->kernel_resources;
      retained->results = state_->kernel_results;
      retained->provider_bindings = state_->cuda_provider_bindings;
      state_->cuda_instance = std::make_shared<State::CudaInstance>();
      state_->cuda_instance->operands = std::move(retained);
      state_->cuda_instance->parameter_count =
          execution_binding->parameter_count;
      for (const auto &provider : state_->cuda_providers)
        state_->cuda_instance->parts.push_back(provider);
    }
    auto &steps =
        execution_binding ? state_->cuda_instance->steps : state_->cuda_steps;
    std::size_t ordered_operations = 0;
    bool synchronous_operations = false;
    auto account = [&](const cuda::FixedGraph &graph) {
      if (graph.argument_bytes() >
              std::numeric_limits<std::size_t>::max() - state_->bytes ||
          graph.control_bytes() >
              std::numeric_limits<std::size_t>::max() - state_->workspace_bytes)
        throw std::invalid_argument("Fixed CUDA storage size overflow");
      state_->bytes += graph.argument_bytes();
      state_->workspace_bytes += graph.control_bytes();
      if (graph.capture_bytes() >
          std::numeric_limits<std::size_t>::max() - state_->workspace_bytes)
        throw std::invalid_argument("Fixed CUDA capture storage size overflow");
      state_->workspace_bytes += graph.capture_bytes();
    };
    auto flush = [&](std::vector<CudaOperation> &native) {
      if (native.empty())
        return;
      auto graph = execution_binding ? cuda::FixedGraph::prepare_execution_part(
                                           native, state_->fault_domain,
                                           state_->cuda_instance->operands,
                                           state_->cuda_instance->parts,
                                           *state_->cuda_domain)
                                     : std::make_unique<cuda::FixedGraph>(
                                           native, state_->fault_domain);
      account(*graph);
      steps.emplace_back(std::move(graph));
      native.clear();
    };
    std::function<std::vector<CudaOperation>(const std::vector<Operation> &)>
        prepare;
    prepare = [&](const std::vector<Operation> &operations) {
      std::vector<CudaOperation> native;
      for (const auto &operation : operations) {
        if (const auto *branch =
                std::get_if<std::shared_ptr<const Branch>>(&operation)) {
          auto result = std::make_shared<cuda::FixedGraph::Branch>();
          result->selector = cuda_pointer((*branch)->selector);
          result->selection = (*branch)->selection;
          result->mode = (*branch)->mode;
          result->condition = prepare((*branch)->condition);
          for (const auto &body : (*branch)->bodies)
            result->bodies.push_back(prepare(body));
          native.emplace_back(std::move(result));
        } else if (const auto *parallel =
                       std::get_if<std::shared_ptr<const Parallel>>(
                           &operation)) {
          auto result = std::make_shared<cuda::FixedGraph::Parallel>();
          for (const auto &branch : (*parallel)->branches)
            result->branches.push_back(prepare(branch));
          native.emplace_back(std::move(result));
        } else if (const auto *value =
                       std::get_if<std::shared_ptr<const While>>(&operation)) {
          const auto &loop = **value;
          auto result = std::make_shared<cuda::FixedGraph::While>();
          result->predicate = cuda_pointer(loop.predicate);
          result->max_iterations = loop.max_iterations;
          result->continue_while_nonzero = loop.continue_while_nonzero;
          result->condition = prepare(loop.condition);
          result->body = prepare(loop.body);
          if (loop.cuda_control) {
            result->recipe.emplace();
            result->recipe->encoding = loop.cuda_control->encoding;
            for (const auto &inner : loop.cuda_control->inners)
              result->recipe->inners.push_back(
                  {cuda_pointer(inner.predicate), inner.condition_begin,
                   inner.body_begin, inner.end, inner.max_iterations});
          }
          native.emplace_back(std::move(result));
        } else if (const auto *dispatch = std::get_if<Dispatch>(&operation)) {
          auto *loaded = dynamic_cast<llvm_aot::KernelImpl *>(dispatch->kernel);
          auto *launcher =
              loaded ? dynamic_cast<cuda::KernelLauncher *>(&loaded->launcher())
                     : nullptr;
          if (!launcher)
            throw std::invalid_argument("Fixed CUDA entry is not registered");
          const auto &live = dispatch->context->device_range_tasks();
          const auto &persisted = loaded->device_range_tasks();
          TI_ERROR_IF(!live.empty() && !persisted.empty() && live != persisted,
                      "Borrowed and persisted range dispatch policies differ");
          const auto &selection = live.empty() ? persisted : live;
          native.emplace_back(cuda::FixedGraph::Dispatch{
              launcher,
              loaded->handle(),
              dispatch->context,
              {},
              {},
              dispatch->bounded_extent == kDeviceNullPtr
                  ? nullptr
                  : cuda_pointer(dispatch->bounded_extent),
              dispatch->bounded_capacity,
              dispatch->adaptive_block_dim,
              dispatch->grouped_update,
              dispatch->bounded_binding_identity,
              dispatch->parameters,
              std::vector<std::size_t>(selection.begin(), selection.end())});
          if (execution_binding) {
            const auto view = execution_binding->runtime_views.find(launcher);
            if (view != execution_binding->runtime_views.end())
              std::get<cuda::FixedGraph::Dispatch>(native.back()).runtime_view =
                  view->second;
          }
        } else if (const auto *external =
                       std::get_if<std::shared_ptr<NativeOperation>>(
                           &operation)) {
          const auto mode = (*external)->execution_mode();
          if (mode == NativeOperationMode::cuda_synchronous ||
              mode == NativeOperationMode::cuda_ordered) {
            ordered_operations += mode == NativeOperationMode::cuda_ordered;
            synchronous_operations |= mode == NativeOperationMode::cuda_synchronous;
            flush(native);
            steps.emplace_back(*external);
            if (execution_binding)
              state_->cuda_instance->ordered.push_back(*external);
            continue;
          }
          native.emplace_back(cuda::FixedGraph::Dispatch{
              nullptr,
              {},
              nullptr,
              [external = *external](void *stream) {
                external->record_cuda(stream);
              },
              [external = *external] {
                return external->take_cuda_capture_resources();
              }});
        } else if (const auto *copy = std::get_if<BufferCopy>(&operation)) {
          auto *dst = cuda_pointer(copy->destination);
          auto *src = cuda_pointer(copy->source);
          auto bytes = copy->bytes;
          check_pointer_copy(dst, src, bytes);
          native.emplace_back(cuda::FixedGraph::Dispatch{
              nullptr, {}, nullptr, [dst, src, bytes](void *stream) {
                if (bytes)
                  CUDADriver::get_instance().memcpy_device_to_device_async(
                      dst, src, bytes, stream);
              }});
        } else {
          const auto &fill = std::get<BufferFill>(operation);
          auto *dst = cuda_pointer(fill.destination);
          auto count = fill.bytes / 4;
          auto value = fill.value;
          native.emplace_back(cuda::FixedGraph::Dispatch{
              nullptr, {}, nullptr, [dst, count, value](void *stream) {
                if (count)
                  CUDADriver::get_instance().memsetd32_async(dst, value, count,
                                                             stream);
              }});
        }
      }
      return native;
    };
    if (execution_binding) {
      const auto prepare_instance = [&] {
        for (const auto &operation : state_->native_operations)
          operation->prepare_cuda_execution_domain(
              state_->fault_domain, state_->cuda_instance->parts);
        auto native = prepare(operations);
        flush(native);
      };
      if (execution_binding->retirement_parts) {
        execution_binding->retirement_parts->push_back(state_->cuda_instance);
        prepare_instance();
      } else {
        state_->cuda_registration =
            state_->cuda_domain->prepare_owned_instance(
                state_->cuda_instance, [&](const auto &) { prepare_instance(); });
      }
      state_->kind = ordered_operations ? 4 : 1;
      state_->cuda_ordered_count = ordered_operations;
      if (sequence_state)
        *sequence_state = std::move(recording_state);
      return;
    }
    auto native = prepare(operations);
    if (binding_replay) {
      struct FrameOperands {
        std::shared_ptr<void> bindings;
        std::vector<std::shared_ptr<NativeOperation>> operations;
        std::vector<std::shared_ptr<NativeKernelResourceBinding>> resources;
        std::vector<std::shared_ptr<NativeKernelResultStorage>> results;
      };
      auto retained = std::make_shared<FrameOperands>();
      retained->bindings = std::move(binding_operands);
      retained->operations = state_->native_operations;
      retained->resources = state_->kernel_resources;
      retained->results = state_->kernel_results;
      auto &cuda = CUDAContext::get_instance();
      auto lock = cuda.get_submission_lock_guard();
      auto guard = cuda.get_guard();
      state_->cuda_frame = cuda::FixedGraph::capture_binding_frame(
          native, std::move(retained), state_->fault_domain);
      account(*state_->cuda_frame);
      binding_replay->prepare(state_->cuda_frame->binding_source(),
                              state_->cuda_frame);
      state_->cuda_binding_replay = std::move(binding_replay);
      state_->kind = 1;
    } else if (state_->cuda_steps.empty()) {
      state_->cuda_graph =
          std::make_unique<cuda::FixedGraph>(native, state_->fault_domain);
      state_->kind = 1;
      account(*state_->cuda_graph);
    } else {
      flush(native);
      state_->kind = synchronous_operations ? 3 : 4;
      if (ordered_operations)
        state_->cuda_ordered = std::make_unique<cuda::OrderedSubmissions>(
            ordered_operations, state_->fault_domain);
    }
    if (sequence_state)
      *sequence_state = std::move(recording_state);
    return;
  }
#endif
#ifdef TI_WITH_VULKAN
  if (arch == Arch::vulkan) {
    std::vector<gfx::GfxRuntime::GraphRecordingOperation> native;
    const bool independent =
        submission_recipe &&
        submission_recipe->kind ==
            VulkanSubmissionRecipe::Kind::independent_graphics;
    std::shared_ptr<State::VulkanInstance> instance;
    std::vector<const Dispatch *> dispatch_sources;
    std::shared_ptr<gfx::GfxRuntime::FixedGraphWorkspace> recording_workspace;
    std::shared_ptr<gfx::GfxRuntime::FixedGraphParameters> parameters;
    const auto has_parameters = [](const auto &op) {
      const auto *dispatch = std::get_if<Dispatch>(&op);
      return dispatch && !dispatch->parameters.empty();
    };
    if (!vulkan_binding && std::any_of(operations.begin(), operations.end(), has_parameters)) {
      parameters = std::make_shared<gfx::GfxRuntime::FixedGraphParameters>();
      std::size_t count = 0;
      for (const auto &op : operations) {
        const auto *dispatch = std::get_if<Dispatch>(&op);
        if (!dispatch || submission_recipe || storage_ring)
          throw std::invalid_argument("Ordinary Vulkan parameters require flat kernel dispatches");
        parameters->patches.push_back(dispatch->parameters);
        for (const auto &patch : dispatch->parameters)
          count = std::max(count, patch.slot + 1);
      }
      state_->vulkan_parameters = std::make_shared<std::vector<SubmissionParameterValue>>(count);
      parameters->values = state_->vulkan_parameters;
    }
    const auto bind_dispatch = [&](const Dispatch &dispatch) {
      auto *loaded = dynamic_cast<gfx::KernelImpl *>(dispatch.kernel);
      if (!loaded || (gfx_runtime && gfx_runtime != &loaded->runtime()))
        throw std::invalid_argument(
            "Fixed Vulkan entries must share a runtime");
      gfx_runtime = &loaded->runtime();
      if (vulkan_binding) {
        dispatch_sources.push_back(&dispatch);
        if (!instance->payload->workspace)
          instance->payload->workspace = vulkan_binding->workspace
              ? vulkan_binding->workspace : gfx_runtime->create_fixed_graph_workspace();
        // The complete owner closure was validated above. Register only these
        // qualified kernel resources with the detached command workspace.
        for (const auto &binding : dispatch.resources)
          for (const auto &use : binding->vulkan_stateful_resources())
            if (auto scene =
                    std::dynamic_pointer_cast<NativeAccelerationStructure>(use.resource))
              gfx_runtime->prepare_fixed_acceleration_structure(
                  instance->payload->workspace, std::move(scene));
      }
      const auto &live = dispatch.context->device_range_tasks();
      const auto &persisted = loaded->device_range_tasks();
      TI_ERROR_IF(!live.empty() && !persisted.empty() && live != persisted,
                  "Borrowed and persisted range dispatch policies differ");
      gfx::GfxRuntime::GraphDispatch result{
          loaded->handle(), dispatch.context, dispatch.indirect_dispatch, 1,
          live.empty() ? persisted : live};
      for (const auto &binding : dispatch.resources) {
        const auto &uses = binding->vulkan_stateful_resources();
        result.stateful_resources.insert(result.stateful_resources.end(), uses.begin(), uses.end());
      }
      return result;
    };
    const auto retain =
        [&](std::unique_ptr<gfx::GraphReplayRegistration> graph) {
          const auto info = graph->snapshot_stats();
          state_->bytes += info.known_persistent_argument_bytes -
                           info.known_persistent_control_bytes;
          state_->workspace_bytes += info.known_persistent_control_bytes;
          state_->vulkan_graphs.push_back(std::move(graph));
        };
    const auto roots = [&] {
      std::vector<int> ids;
      for (const auto *dispatch : dispatch_sources) {
        const auto &trees = static_cast<gfx::KernelImpl *>(dispatch->kernel)->params().snode_tree_ids;
        ids.insert(ids.end(), trees.begin(), trees.end());
      }
      std::sort(ids.begin(), ids.end());
      ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
      return ids;
    };
    const auto retain_detached = [&](std::shared_ptr<gfx::GfxRuntime::GraphReplayExecutable::Slot> recording) {
      auto &payload = *instance->payload;
      if (recording->args_buffers.size() != dispatch_sources.size())
        throw std::runtime_error("Vulkan control dispatch argument mapping changed");
      for (std::size_t i = 0; i < dispatch_sources.size(); ++i) {
        const auto *arguments = recording->args_buffers[i].get();
        for (const auto &patch : dispatch_sources[i]->parameters) {
          if (!arguments)
            throw std::invalid_argument("Vulkan parameter target has no argument buffer");
          payload.parameter_targets.push_back(
              {arguments->get_ptr(patch.argument_offset), patch.slot,
               patch.bytes});
        }
      }
      payload.recordings.push_back(std::move(recording));
    };
    const auto flush = [&] {
      if (native.empty())
        return;
      if (!gfx_runtime)
        throw std::invalid_argument(
            "Fixed Vulkan operations require a runtime");
      if (vulkan_binding) {
        auto &payload = *instance->payload;
        retain_detached(gfx_runtime->prepare_fixed_commands(
            native, state_->vulkan_domain->new_command_list(),
            recording_workspace ? recording_workspace : payload.workspace, {},
            roots()));
        dispatch_sources.clear();
        native.clear();
        return;
      }
      if (parameters)
        retain(gfx_runtime->prepare_parameterized_graph(native, parameters));
      else
        retain(gfx_runtime->prepare_fixed_graph(native, {}, {}, independent));
      native.clear();
    };
    const auto record_sequence = [&](const std::vector<Operation> &region) {
      std::size_t operation_index = 0, segment_index = 0;
      for (const auto &operation : region) {
        // The descriptor is consumed at prepare time only. Existing registrations
        // retain the actual commands, dependencies and completion protocol.
        if (submission_recipe && !independent && operation_index &&
            operation_index == submission_recipe->ends[segment_index]) {
          flush();
          ++segment_index;
        }
        ++operation_index;
        if (const auto *value =
                std::get_if<std::shared_ptr<const While>>(&operation)) {
          const auto &loop = **value;
          if (!loop.max_iterations) {
            for (const auto &op : loop.condition)
              native.push_back({bind_dispatch(std::get<Dispatch>(op)), {}});
            continue;
          }
          flush();
          std::vector<gfx::GfxRuntime::GraphDispatch> dispatches;
          const auto append = [&](const auto &region) {
            for (const auto &op : region)
              dispatches.push_back(bind_dispatch(std::get<Dispatch>(op)));
          };
          append(loop.condition);
          append(loop.body);
          if (loop.vulkan->nested) {
            gfx::GfxRuntime::GraphNestedStructuredControl control;
            control.outer_predicate = loop.predicate;
            control.outer_counter = loop.vulkan->counter;
            control.outer_status = loop.vulkan->status;
            control.outer_has_status = control.outer_status != kDeviceNullPtr;
            control.outer_condition_dispatch_count = loop.condition.size();
            control.outer_max_iterations =
                static_cast<std::uint32_t>(loop.max_iterations);
            for (const auto &source : loop.vulkan->nested->inners) {
              gfx::GfxRuntime::GraphNestedStructuredInnerControl inner;
              inner.inner_predicate = source.predicate;
              inner.inner_counter = source.counter;
              inner.inner_has_status = bool(source.status);
              inner.inner_status = source.status.value_or(kDeviceNullPtr);
              inner.inner_condition_dispatch_begin = source.condition_begin;
              inner.inner_body_dispatch_begin = source.body_begin;
              inner.inner_dispatch_end = source.end;
              inner.inner_max_iterations = source.max_iterations;
              inner.inner_chunk_size = source.chunk_size;
              control.inner_controls.push_back(inner);
            }
            if (vulkan_binding) {
              retain_detached(gfx_runtime->prepare_fixed_control_commands(
                  dispatches, nullptr, &control, state_->vulkan_domain->new_command_list(),
                  instance->payload->workspace, {}, roots()));
              dispatch_sources.clear();
            } else {
              retain(gfx_runtime->prepare_fixed_nested_structured_graph(
                  dispatches, control, {}));
            }
            continue;
          }
          append(loop.condition);
          gfx::GfxRuntime::GraphStructuredControl control;
          control.predicate = loop.predicate;
          control.counter = loop.vulkan->counter;
          control.status = loop.vulkan->status;
          control.has_status = control.status != kDeviceNullPtr;
          control.initial_dispatch_count = loop.condition.size();
          for (const auto &chunk : loop.vulkan->recipe.chunks) {
            control.max_iterations = chunk.iterations;
            control.strategy = chunk.strategy;
            if (vulkan_binding) {
              retain_detached(gfx_runtime->prepare_fixed_control_commands(
                  dispatches, &control, nullptr, state_->vulkan_domain->new_command_list(),
                  instance->payload->workspace, {}, roots()));
            } else {
              retain(gfx_runtime->prepare_fixed_structured_graph(dispatches, control, {}));
            }
            control.execute_initial_dispatches = false;
          }
          dispatch_sources.clear();
        } else if (const auto *dispatch = std::get_if<Dispatch>(&operation)) {
          native.push_back({bind_dispatch(*dispatch), {}});
        } else if (const auto *external =
                       std::get_if<std::shared_ptr<NativeOperation>>(
                           &operation)) {
          gfx::GfxRuntime::GraphRecordingOperation op;
          op.inline_recording = true;
          auto requirements = (*external)->vulkan_recording_requirements();
          op.stateful_resources = std::move(requirements.stateful_resources);
          op.images = std::move(requirements.images);
          op.graphics_queue = requirements.graphics_queue;
          op.buffers = std::move(requirements.buffers);
          if (requirements.image_uses) {
            op.image_uses.emplace();
            for (const auto &use : *requirements.image_uses) {
              if (!use.image)
                throw std::invalid_argument("Native image access has no owner");
              op.image_uses->emplace_back(use.image->gfx_sampled_allocation(),
                                           use.sampled_only);
            }
          }
          op.external = [external = *external, independent = bool(vulkan_binding)](Device *device,
                                               CommandList *commands) {
            commands->memory_barrier();
            if (independent)
              external->record_vulkan_independent(device, commands);
            else
              external->record_vulkan(device, commands);
            commands->memory_barrier();
          };
          native.push_back(std::move(op));
        } else {
          gfx::GfxRuntime::GraphRecordingOperation op;
          op.inline_recording = true;
          if (const auto *copy = std::get_if<BufferCopy>(&operation)) {
            if (copy->source.offset % 4 || copy->destination.offset % 4 ||
                copy->bytes % 4)
              throw std::invalid_argument(
                  "Vulkan copies require 4-byte alignment");
            op.buffers = {{copy->source, copy->destination}};
            op.external = [copy = *copy](Device *, CommandList *commands) {
              if (copy.bytes) {
                commands->memory_barrier();
                commands->buffer_copy(copy.destination, copy.source, copy.bytes);
                commands->memory_barrier();
              }
            };
          } else {
            const auto &fill = std::get<BufferFill>(operation);
            op.buffers = {{fill.destination}};
            op.external = [fill](Device *, CommandList *commands) {
              if (fill.bytes) {
                commands->memory_barrier();
                commands->buffer_fill(fill.destination, fill.bytes, fill.value);
                commands->memory_barrier();
              }
            };
          }
          native.push_back(std::move(op));
        }
      }
      flush();
    };
    if (vulkan_binding) {
      instance = std::make_shared<State::VulkanInstance>();
      state_->vulkan_instance = instance;
      instance->operands = vulkan_binding->operands;
      instance->parameter_count = vulkan_binding->parameter_count;
      instance->gpu_timing = state_->vulkan_domain->gpu_timing_enabled();
      instance->payload = std::make_shared<State::VulkanInstance::Payload>();
      auto &payload = *instance->payload;
      payload.device = &device;
      payload.operations = std::move(state_->native_operations);
      payload.resources = std::move(state_->kernel_resources);
      payload.results = std::move(state_->kernel_results);
      const auto prepare = [&] {
        if (gfx_runtime)
          payload.workspace = vulkan_binding->workspace
                                  ? vulkan_binding->workspace
                                  : gfx_runtime->create_fixed_graph_workspace();
        std::vector<CommandList *> compute, suffix;
        std::vector<std::shared_ptr<const vulkan::ExecutionDomain::Commands>>
            branches;
        const auto recorded_since = [&](std::size_t begin) {
          std::vector<CommandList *> commands;
          for (std::size_t i = begin; i < payload.recordings.size(); ++i)
            commands.push_back(payload.recordings[i]->cmdlist.get());
          return commands;
        };
        if (vulkan_parallel) {
          payload.fork_join = state_->vulkan_domain->prepare_fork_join(
              vulkan_parallel->branches.size());
          record_sequence(std::vector<Operation>(
              operations.begin(), operations.begin() + vulkan_parallel_index));
          compute = recorded_since(0);
          for (const auto &branch : vulkan_parallel->branches) {
            // Binding a first branch may discover the runtime when the prefix
            // is empty. Validation already requires every entry to share it.
            if (!gfx_runtime) {
              auto *kernel = dynamic_cast<gfx::KernelImpl *>(
                  std::get<Dispatch>(branch.front()).kernel);
              if (!kernel)
                throw std::invalid_argument(
                    "Fixed Vulkan entries must share a runtime");
              gfx_runtime = &kernel->runtime();
            }
            recording_workspace = gfx_runtime->create_fixed_graph_workspace();
            payload.branch_workspaces.push_back(recording_workspace);
            const auto begin = payload.recordings.size();
            record_sequence(branch);
            branches.push_back(state_->vulkan_domain->prepare_commands(
                recorded_since(begin)));
          }
          recording_workspace.reset();
          const auto begin = payload.recordings.size();
          record_sequence(std::vector<Operation>(
              operations.begin() + vulkan_parallel_index + 1, operations.end()));
          suffix = recorded_since(begin);
        } else {
          record_sequence(operations);
          compute = recorded_since(0);
        }
        const auto compose = [&](const std::vector<CommandList *> &prefix,
                                 const std::vector<CommandList *> &tail) {
          if (payload.fork_join)
            return state_->vulkan_domain->prepare_fork_join_commands(
                payload.fork_join,
                state_->vulkan_domain->prepare_commands(prefix), branches,
                state_->vulkan_domain->prepare_commands(tail), instance->payload);
          return state_->vulkan_domain->prepare_commands(prefix,
                                                         instance->payload);
        };
        instance->commands = compose(compute, suffix);
        std::unique_ptr<CommandList> initialize;
        if (!vulkan_binding->workspace || !payload.branch_workspaces.empty()) {
          initialize = state_->vulkan_domain->new_command_list();
          if (!vulkan_binding->workspace)
            payload.workspace->record_initialization(*initialize);
          for (const auto &workspace : payload.branch_workspaces)
            workspace->record_initialization(*initialize);
          auto first = compute;
          first.insert(first.begin(), initialize.get());
          instance->first_commands = compose(first, suffix);
        }
        instance->sparse_diagnostics =
            payload.workspace && payload.workspace->has_sparse_diagnostics();
        for (const auto &workspace : payload.branch_workspaces)
          instance->sparse_diagnostics |= workspace->has_sparse_diagnostics();
        if (instance->parameter_count || instance->gpu_timing ||
            instance->sparse_diagnostics) {
          const auto capacity = state_->vulkan_domain->snapshot().capacity;
          const auto parameter_bytes = instance->parameter_count * 8;
          if (parameter_bytes && capacity >
              (std::numeric_limits<std::size_t>::max() - state_->bytes) / parameter_bytes)
            throw std::invalid_argument("Vulkan parameter pool size overflows address space");
          payload.slots.resize(capacity);
          instance->variants.resize(capacity);
          for (std::size_t slot = 0; slot < capacity; ++slot) {
            std::unique_ptr<CommandList> observe;
            if (instance->sparse_diagnostics) {
              observe = state_->vulkan_domain->new_command_list();
              const auto record_snapshot = [&](const auto &workspace) {
                if (auto snapshot =
                        workspace->record_diagnostic_snapshot(*observe)) {
                  state_->workspace_bytes += snapshot->bytes();
                  payload.slots[slot].diagnostics.push_back(
                      std::move(snapshot));
                }
              };
              record_snapshot(payload.workspace);
              for (const auto &workspace : payload.branch_workspaces)
                record_snapshot(workspace);
            }
            std::unique_ptr<CommandList> upload;
            if (parameter_bytes) {
              auto [buffer, status] = device.allocate_memory_unique(
                  {parameter_bytes, true, false, false, AllocUsage::None});
              if (status != RhiResult::success)
                throw std::runtime_error("Cannot allocate Vulkan parameter staging");
              payload.slots[slot].parameters = std::move(buffer);
              upload = state_->vulkan_domain->new_command_list();
              upload->memory_barrier();
              for (const auto &patch : payload.parameter_targets) {
                const auto destination = patch.destination;
                upload->buffer_transition(destination, patch.bytes,
                                          {BufferBarrierStage::Compute,
                                           BufferBarrierAccess::UniformRead,
                                           BufferBarrierStage::Transfer,
                                           BufferBarrierAccess::TransferWrite});
                upload->buffer_copy(
                    destination,
                    payload.slots[slot].parameters->get_ptr(patch.slot * 8),
                    patch.bytes);
                upload->buffer_transition(destination, patch.bytes,
                                          {BufferBarrierStage::Transfer,
                                           BufferBarrierAccess::TransferWrite,
                                           BufferBarrierStage::Compute,
                                           BufferBarrierAccess::UniformRead});
              }
              upload->memory_barrier();
              state_->bytes += parameter_bytes;
            }
            std::vector<CommandList *> sequence;
            if (upload)
              sequence.push_back(upload.get());
            sequence.insert(sequence.end(), compute.begin(), compute.end());
            auto &variants = instance->variants[slot];
            const auto record = [&](const std::vector<CommandList *> &steps,
                                    const std::vector<CommandList *> &tail, bool first) {
              auto commands = steps;
              auto suffix_commands = tail;
              if (first && initialize)
                commands.insert(commands.begin(), initialize.get());
              // Snapshot transfer follows the complete compute interval,
              // including the fork/join suffix, and is outside GPU timing.
              if (observe) {
                if (payload.fork_join)
                  suffix_commands.push_back(observe.get());
                else
                  commands.push_back(observe.get());
              }
              return compose(commands, suffix_commands);
            };
            variants.ordinary = record(sequence, suffix, false);
            variants.first = initialize ? record(sequence, suffix, true)
                                        : variants.ordinary;
            if (instance->gpu_timing) {
              auto begin = state_->vulkan_domain->new_command_list();
              auto end = state_->vulkan_domain->new_command_list();
              auto timing = state_->vulkan_domain->prepare_timing(*begin, *end);
              if (timing) {
                sequence.insert(sequence.begin() + (upload ? 1 : 0), begin.get());
                auto tail = suffix;
                if (payload.fork_join)
                  tail.push_back(end.get());
                else
                  sequence.push_back(end.get());
                variants.sampled = record(sequence, tail, false);
                variants.sampled_first = initialize
                                             ? record(sequence, tail, true)
                                             : variants.sampled;
              } else {
                timing = std::make_shared<State::VulkanInstance::UnsupportedTiming>();
                variants.sampled = variants.ordinary;
                variants.sampled_first = variants.first;
              }
              payload.slots[slot].timing = std::move(timing);
            }
          }
        }
        for (const auto &recording : payload.recordings) {
          for (const auto bytes : recording->args_buffer_sizes)
            state_->bytes += bytes;
          state_->workspace_bytes += recording->structured_control_bytes +
                                     recording->structured_observation_bytes;
        }
        if (!vulkan_binding->workspace)
          state_->workspace_bytes += payload.workspace->bytes();
        for (const auto &workspace : payload.branch_workspaces)
          state_->workspace_bytes += workspace->bytes();
      };
      if (vulkan_binding->retirement_parts) {
        vulkan_binding->retirement_parts->push_back(instance);
        prepare();
      } else {
        state_->vulkan_registration = state_->vulkan_domain->prepare_owned_instance(
            instance, [&](const auto &) { prepare(); });
      }
    } else {
      record_sequence(operations);
    }
    state_->vulkan_runtime = gfx_runtime;
    state_->kind = 2;
    if (sequence_state)
      *sequence_state = std::move(recording_state);
    return;
  }
#endif
  throw std::invalid_argument("Fixed execution requires CPU, CUDA or Vulkan");
}

FixedExecution::~FixedExecution() = default;
void FixedExecution::bind_external_access(
    std::vector<std::shared_ptr<ExternalSynchronizationDomain>> domains) {
#ifdef TI_WITH_VULKAN
  if (state_->vulkan_domain && state_->vulkan_instance) {
    auto &instance = *state_->vulkan_instance;
    std::lock_guard<std::mutex> lock(instance.mutex);
    if (instance.retired || instance.initialized || instance.external_bound)
      throw std::invalid_argument(
          "External access requires an unbound unsubmitted instance");
    std::vector<vulkan::VulkanExternalAccess::Owner> owners;
    owners.reserve(domains.size());
    auto &device = *static_cast<vulkan::VulkanDevice *>(instance.payload->device);
    const auto selected = state_->vulkan_domain->snapshot();
    if (!selected.accepting)
      throw std::invalid_argument("External access requires a live Vulkan domain");
    for (const auto &domain : domains) {
      if (auto owner =
              std::dynamic_pointer_cast<vulkan::VulkanExternalBufferOwner>(domain)) {
        if (owner->buffer()->device != device.vk_device())
          throw std::invalid_argument(
              "External Vulkan binding requires this device's managed owner");
        (void)owner->ndarray_allocation();
        owners.emplace_back(std::move(owner));
      } else if (auto owner =
                     std::dynamic_pointer_cast<vulkan::VulkanDisplayBufferOwner>(domain)) {
        owner->validate_binding(device,
            {selected.owner, selected.identity, selected.queue_index});
        (void)owner->ndarray_allocation();
        owners.emplace_back(std::move(owner));
      } else {
        throw std::invalid_argument(
            "External Vulkan binding requires a qualified managed owner");
      }
    }
    auto access =
        std::make_shared<vulkan::VulkanExternalAccess>(std::move(owners));
    using Commands = vulkan::ExecutionDomain::Commands;
    std::map<const Commands *, std::shared_ptr<const Commands>> wrapped;
    const auto wrap = [&](const std::shared_ptr<const Commands> &body) {
      if (!body)
        return body;
      const auto existing = wrapped.find(body.get());
      if (existing != wrapped.end())
        return existing->second;
      auto result = state_->vulkan_domain->prepare_external_access(body, access);
      wrapped.emplace(body.get(), result);
      return result;
    };
    auto commands = wrap(instance.commands);
    auto first = wrap(instance.first_commands);
    auto variants = instance.variants;
    for (auto &variant : variants) {
      variant.ordinary = wrap(variant.ordinary);
      variant.first = wrap(variant.first);
      variant.sampled = wrap(variant.sampled);
      variant.sampled_first = wrap(variant.sampled_first);
    }
    // Publish only after every variant succeeded. The caller publishes the
    // instance to submitters afterwards; no preparation is done during replay.
    instance.commands = std::move(commands);
    instance.first_commands = std::move(first);
    instance.variants.swap(variants);
    instance.external_bound = true;
    return;
  }
#endif
#ifdef TI_WITH_CUDA
  if (state_->cuda_domain && state_->cuda_instance) {
    auto &instance = *state_->cuda_instance;
    std::lock_guard<std::mutex> lock(instance.retirement_mutex);
    if (instance.retired || instance.retirement_error ||
        instance.external_access)
      throw std::invalid_argument(
          "External access requires an unbound live instance");
    auto plan = std::make_unique<PreparedExternalAccess>(std::move(domains));
    const auto selected = state_->cuda_domain->snapshot();
    if (!selected.accepting)
      throw std::invalid_argument(
          "External access requires a live CUDA domain");
    instance.external_stream =
        ExternalStreamDomain::cuda(selected.owner, selected.identity,
                                   reinterpret_cast<void *>(selected.stream));
    instance.external_access = std::move(plan);
    return;
  }
  if (state_->cuda_graph && !state_->cuda_domain && state_->fault_domain &&
      !state_->cuda_default_external_access) {
    state_->cuda_default_external_access =
        std::make_unique<PreparedExternalAccess>(std::move(domains));
    return;
  }
#endif
  throw std::invalid_argument(
      "Prepared external access requires a flat default CUDA recipe or an independent CUDA/Vulkan instance");
}
RuntimeCompletion FixedExecution::submit(
    const std::vector<RuntimeCompletion> &dependencies,
    const std::vector<SubmissionParameterValue> &parameters,
    bool sample_gpu) {
#ifdef TI_WITH_VULKAN
  if (state_->vulkan_domain && state_->vulkan_instance) {
    const auto instance = state_->vulkan_instance;
    if (parameters.size() != instance->parameter_count)
      throw std::invalid_argument("Submission parameter count does not match preparation");
    if (sample_gpu && !instance->gpu_timing)
      throw std::invalid_argument("GPU timing was not enabled for this Vulkan domain");
    vulkan::ExecutionDomain::CompletionObserver observe;
    if (instance->sparse_diagnostics)
      observe = [payload = instance->payload](std::size_t slot) {
        for (const auto &snapshot : payload->slots.at(slot).diagnostics)
          snapshot->observe();
      };
    return state_->vulkan_domain->submit_instance_selected(
        state_->vulkan_registration,
        [&](std::size_t slot) {
          if (!instance->variants.empty()) {
            const auto &variant = instance->variants.at(slot);
            return sample_gpu
                       ? (instance->initialized ? variant.sampled : variant.sampled_first)
                       : (instance->initialized ? variant.ordinary : variant.first);
          }
          return !instance->initialized && instance->first_commands
                     ? instance->first_commands : instance->commands;
        },
        dependencies, instance,
        [&](std::size_t slot, const RuntimeCompletion &) {
          if (instance->parameter_count) {
            const auto &payload = *instance->payload;
            void *mapped = nullptr;
            if (payload.device->map(*payload.slots.at(slot).parameters, &mapped) != RhiResult::success)
              throw std::runtime_error("Cannot map Vulkan submission parameter staging");
            std::memcpy(mapped, parameters.data(), instance->parameter_count * 8);
            payload.device->unmap(*payload.slots[slot].parameters);
          }
          instance->initialized = true;
        },
        [&](std::size_t slot) -> StreamGpuTiming {
          return sample_gpu ? instance->payload->slots.at(slot).timing : nullptr;
        },
        observe);
  }
#endif
#ifdef TI_WITH_CUDA
  if (state_->cuda_domain && state_->cuda_instance) {
    const auto instance = state_->cuda_instance;
    if (parameters.size() != instance->parameter_count)
      throw std::invalid_argument(
          "Submission parameter count does not match preparation");
    std::unique_lock<std::mutex> parameter_lock(instance->parameter_mutex,
                                                std::defer_lock);
    if (instance->parameter_count)
      parameter_lock.lock();
    std::shared_ptr<cuda::OrderedSubmissionResources> ordered;
    if (state_->cuda_ordered_count)
      ordered = std::make_shared<cuda::OrderedSubmissionResources>(
          state_->cuda_ordered_count, std::atomic_load(&instance->operands));
    std::optional<PreparedExternalAccess::Epoch> external;
    auto completion = state_->cuda_domain->submit_instance(
        state_->cuda_registration, dependencies,
        ordered
            ? ordered
            : std::static_pointer_cast<RuntimeCompletionResources>(instance),
        [&](void *stream) {
          std::size_t index = 0;
          for (const auto &step : instance->steps) {
            if (const auto *graph =
                    std::get_if<std::unique_ptr<cuda::FixedGraph>>(&step))
              (*graph)->enqueue_execution_part(stream);
            else
              ordered->run(index++, stream);
          }
        },
        [&] {
          // All readiness checks precede provider reservations, dependency
          // waits, external semaphore consumption and sequence allocation.
          if (instance->parameter_use.valid()) {
            try {
              if (!instance->parameter_use.done())
                throw cuda::ExecutionDomainBusy();
            } catch (...) {
              // Logical result errors do not keep the completed parameter
              // upload in flight. The old ticket retains its frozen error;
              // real backend failures still prohibit storage reuse.
              if (!instance->parameter_use.result_observation_failed())
                throw;
            }
          }
          if (instance->external_access && !instance->external_access->ready())
            throw cuda::ExecutionDomainBusy();
          if (ordered)
            ordered->reserve(instance->ordered);
          for (const auto &step : instance->steps)
            if (const auto *graph =
                    std::get_if<std::unique_ptr<cuda::FixedGraph>>(&step))
              (*graph)->snapshot_parameters(parameters);
        },
        [&](void *stream) {
          if (instance->external_access) {
            // Admission and exact dependency validation already succeeded.
            // Busy/rejected calls never consume an external binary semaphore.
            auto selected = instance->external_stream;
            selected.native_stream = stream;
            external.emplace(*instance->external_access, selected);
          }
          for (const auto &step : instance->steps)
            if (const auto *graph =
                    std::get_if<std::unique_ptr<cuda::FixedGraph>>(&step))
              (*graph)->enqueue_parameter_upload(stream);
        },
        [&](void *) {
          if (external)
            external->release();
        },
        sample_gpu);
    if (instance->parameter_count)
      instance->parameter_use = completion;
    return completion;
  }
#endif
  throw std::invalid_argument(
      "Fixed execution was not prepared for an independent domain");
}
void FixedExecution::validate_ordinary_parameters(std::size_t count) const {
#ifdef TI_WITH_LLVM
  if (count && state_->cpu_parameter_count == count)
    return;
#endif
#ifdef TI_WITH_VULKAN
  if (state_->vulkan_parameters && state_->vulkan_parameters->size() == count)
    return;
#endif
#ifdef TI_WITH_CUDA
  if (state_->cuda_graph && state_->cuda_graph->parameter_count() == count)
    return;
#endif
  throw std::invalid_argument(
      "Ordinary submission parameters require a matching CPU, CUDA or Vulkan kernel graph");
}

void FixedExecution::run_parameters(
    const std::vector<SubmissionParameterValue> &parameters) {
  validate_ordinary_parameters(parameters.size());
#ifdef TI_WITH_LLVM
  if (state_->cpu_parameter_count) {
    for (const auto &patch : state_->cpu_parameters)
      std::memcpy(patch.destination, &parameters[patch.slot], patch.bytes);
    run();
    return;
  }
#endif
#ifdef TI_WITH_VULKAN
  if (state_->vulkan_parameters) {
    *state_->vulkan_parameters = parameters;
    run();
    return;
  }
#endif
#ifdef TI_WITH_CUDA
  state_->cuda_graph->snapshot_parameters(parameters);
#endif
  run();
}

void FixedExecution::run() {
  if (state_->fault_domain)
    state_->fault_domain->throw_if_submission_disallowed("run fixed execution");
  try {
#ifdef TI_WITH_CUDA
    const auto replay = [&] {
      if (state_->cuda_default_external_access) {
        auto epoch = state_->cuda_default_external_access->acquire(
            ExternalStreamDomain::cuda(state_->fault_domain->program_domain(), 1));
        run_impl();
        epoch.release();
      } else {
        run_impl();
      }
    };
    if (state_->cuda_sparse_access) {
      auto lock = CUDAContext::get_instance().get_submission_lock_guard();
      // Cover copies, native prefixes, all control branches and binding-frame
      // replay as one transaction; a later conflict must execute no prefix.
      state_->cuda_sparse_access->submit(replay);
    } else if (state_->cuda_default_external_access) {
      auto &cuda = CUDAContext::get_instance();
      auto guard = cuda.get_guard();
      auto lock = cuda.get_submission_lock_guard();
      replay();
    } else
#endif
    {
      run_impl();
    }
  } catch (const BackendRuntimeError &error) {
    if (state_->fault_domain)
      state_->fault_domain->report_backend_error(error, 0);
    throw;
  }
}
void FixedExecution::retire_completed_binding(bool backend_safe) {
#ifdef TI_WITH_CUDA
  if (state_->cuda_binding_replay) {
    auto lock = CUDAContext::get_instance().get_submission_lock_guard();
    state_->cuda_binding_replay->release_completed_frame(
        state_->cuda_frame.get(),
        backend_safe && (!state_->fault_domain ||
                         state_->fault_domain->backend_calls_safe()));
  }
#endif
}

void FixedExecution::run_impl() {
#ifdef TI_WITH_VULKAN
  if (state_->vulkan_instance) {
    (void)submit();
    return;
  }
#endif
#ifdef TI_WITH_CUDA
  if (state_->cuda_instance) {
    (void)submit();
    return;
  }
#endif
  if (!state_->storage_frames.empty()) {
    if (state_->storage_ring_failed)
      throw std::runtime_error(
          "Ordered storage ring submission failed; prepare a new instance");
    try {
      state_->storage_frames[state_->next_storage_frame]->run();
      state_->next_storage_frame =
          (state_->next_storage_frame + 1) % state_->storage_frames.size();
    } catch (...) {
      state_->storage_ring_failed = true;
      throw;
    }
    return;
  }
  if (!state_->host_steps.empty()) {
    if (state_->host_failed)
      throw std::runtime_error(
          "Host control execution failed; prepare a new instance");
    try {
#ifdef TI_WITH_CUDA
      if (state_->host_cuda) {
        auto &cuda = CUDAContext::get_instance();
        auto guard = cuda.get_guard();
        auto lock = cuda.get_submission_lock_guard();
        State::run_host_steps(state_->host_steps);
      } else
#endif
      {
        State::run_host_steps(state_->host_steps);
      }
    } catch (...) {
      state_->host_failed = true;
      throw;
    }
    return;
  }
#ifdef TI_WITH_LLVM
  State::run_cpu_steps(state_->cpu_steps);
#endif
#ifdef TI_WITH_CUDA
  if (state_->cuda_binding_replay) {
    auto &cuda = CUDAContext::get_instance();
    auto lock = cuda.get_submission_lock_guard();
    auto guard = cuda.get_guard();
    state_->cuda_binding_replay->run(state_->cuda_frame->binding_source(),
                                     state_->cuda_frame);
  }
  if (state_->cuda_graph)
    state_->cuda_graph->run();
  if (!state_->cuda_steps.empty()) {
    if (state_->cuda_failed)
      throw std::runtime_error(
          "Host-invoked CUDA execution failed; prepare a new instance");
    auto &cuda = CUDAContext::get_instance();
    auto guard = cuda.get_guard();
    auto lock = cuda.get_submission_lock_guard();
    auto &driver = CUDADriver::get_instance();
    bool idle = false;
    if (state_->cuda_ordered)
      state_->cuda_ordered->begin();
    try {
      for (const auto &step : state_->cuda_steps) {
        if (const auto *graph =
                std::get_if<std::unique_ptr<cuda::FixedGraph>>(&step)) {
          (*graph)->run();
          idle = false;
        } else {
          const auto &operation = std::get<std::shared_ptr<NativeOperation>>(step);
          if (operation->execution_mode() == NativeOperationMode::cuda_ordered) {
            state_->cuda_ordered->run(*operation);
            idle = false;
            continue;
          }
          if (!idle)
            driver.context_synchronize();
          try {
            operation->run_cuda_synchronous();
          } catch (...) {
            // A provider can enqueue work before reporting an error. Complete
            // it before allowing owner retirement; preserve the original error.
            driver.context_synchronize.call();
            throw;
          }
          driver.context_synchronize();
          idle = true;
        }
      }
      if (state_->cuda_ordered)
        state_->cuda_ordered->finish();
    } catch (const BackendRuntimeError &error) {
      state_->cuda_failed = true;
      if (state_->cuda_ordered)
        state_->cuda_ordered->finish_after_failure(&error);
      throw;
    } catch (...) {
      state_->cuda_failed = true;
      if (state_->cuda_ordered)
        state_->cuda_ordered->finish_after_failure();
      throw;
    }
  }
#endif
#ifdef TI_WITH_VULKAN
  if (state_->vulkan_graphs.size() > 1) {
    state_->vulkan_runtime->begin_submission_batch();
    try {
      for (const auto &graph : state_->vulkan_graphs)
        graph->launch_prepared();
    } catch (...) {
      try {
        state_->vulkan_runtime->end_submission_batch();
      } catch (...) {
      }
      throw;
    }
    state_->vulkan_runtime->end_submission_batch();
  } else if (!state_->vulkan_graphs.empty()) {
    state_->vulkan_graphs.front()->launch_prepared();
  }
#endif
}
std::uint32_t FixedExecution::execution_kind() const {
  return state_->kind;
}
std::size_t FixedExecution::argument_bytes() const {
  return state_->bytes;
}
std::size_t FixedExecution::workspace_bytes() const {
  return state_->workspace_bytes;
}
}  // namespace taichi::lang
