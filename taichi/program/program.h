// Program  - Taichi program execution context

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <atomic>
#include <deque>
#include <stack>
#include <shared_mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include <taichi/program/runtime_resource_registry.h>
#include <taichi/program/runtime_completion.h>
#include "taichi/runtime/kernel_execution_handle.h"
#include "taichi/runtime/cuda/provider_completion_resource.h"
#include "taichi/runtime/vulkan_ray_query_packet.h"
#include "taichi/runtime/vulkan_ray_types.h"
#include "taichi/runtime/vulkan_graphics_types.h"
#include "taichi/runtime/vulkan_buffer_commands.h"
#include <taichi/program/runtime_fault.h>
#include <taichi/program/runtime_trace.h>
#include <taichi/program/primitive_workspace.h>
#include <taichi/program/prepared_resource_lease.h>

#define TI_RUNTIME_HOST
#include "taichi/aot/module_builder.h"
#include "taichi/ir/frontend_ir.h"
#include "taichi/ir/ir.h"
#include "taichi/ir/type_factory.h"
#include "taichi/ir/snode.h"
#include "taichi/util/lang_util.h"
#include "taichi/program/argpack.h"
#include "taichi/program/program_impl.h"
#include "taichi/program/callable.h"
#include "taichi/program/function.h"
#include "taichi/program/kernel.h"
#include "taichi/program/kernel_profiler.h"
#include "taichi/program/snode_expr_utils.h"
#include "taichi/program/snode_rw_accessors_bank.h"
#include "taichi/program/context.h"
#include "taichi/struct/snode_tree.h"
#include "taichi/system/threading.h"
#include "taichi/program/sparse_matrix.h"
#include "taichi/ir/mesh.h"

namespace taichi::lang {

namespace cuda {
class ExecutionDomainRegistry;
}
namespace vulkan {
class ExecutionDomainRegistry;
}

namespace aot {
class ArgPackLayout;
}

struct HostMemoryPoolStats;

namespace cuda::detail {
enum class CudaAsyncTileAdmissionReason : std::uint8_t;
}

namespace gfx {
class GfxRuntime;
struct AotSNodeTreeResources;
class ExternalGraphCommand;
class FixedGraphRecording;
struct GraphRecordingSource;
}

struct VulkanSparseAssemblyDispatchInfo {
  std::size_t radix_sort_workspace_bytes{0};
  std::size_t scan_workspace_bytes{0};
  bool workspace_growth_synchronized{false};
};

struct CudaSparseAssemblyDispatchInfo {
  std::size_t radix_sort_workspace_bytes{0};
  std::size_t scan_workspace_bytes{0};
  bool workspace_growth_synchronized{false};
};

struct GraphObservationStagingStatistics {
  std::uint64_t persistent_bytes{0};
  std::uint64_t allocations{0};
  std::uint64_t reuses{0};
  std::uint64_t packed_batches{0};
  std::uint64_t direct_batches{0};
  std::uint64_t fallback_batches{0};
  std::uint64_t packed_payload_bytes{0};
  std::uint64_t completion_attached_batches{0};
  std::uint64_t completion_attached_bytes{0};
};

struct SNodeMetadataStatistics {
  std::size_t tree_slots{0};
  std::size_t active_tree_count{0};
  std::size_t retired_tree_shells{0};
  std::size_t free_tree_ids{0};
  std::size_t active_snode_count{0};
  std::size_t retired_snode_count{0};
  std::size_t tree_inline_bytes_lower_bound{0};
  std::size_t snode_inline_bytes_lower_bound{0};
  std::size_t generation_table_bytes{0};
  std::size_t active_table_bytes{0};
  std::size_t global_snode_ids_issued{0};
};

class Ndarray;
class SparseMatrix;
class Program;
class RuntimeClient;
class RuntimeClientRegistry;
namespace storage {
class DenseStorageDescriptor;
}

// A cold-qualified, program-owned byte-range plan. Device pointers are cached
// only together with exact allocation handles and SNodeTree generations.
// Consumers may use them only inside with_prepared_native_storage().
class PreparedNativeStorage {
 public:
  struct Binding {
    DevicePtr pointer;
    std::size_t bytes;
  };
  const Binding &binding(std::size_t index) const {
    return bindings_[index];
  }
  const std::vector<SNodeTreeDependency> &tree_dependencies() const {
    return trees_;
  }

 private:
  friend class Program;
  Program *owner_{nullptr};
  std::uint64_t program_generation_{0};
  std::vector<Binding> bindings_;
  std::vector<RuntimeResourceHandle> ndarray_handles_;
  std::vector<SNodeTreeDependency> trees_;
  // Protected by Program's resource submission mutex, not a per-plan lock.
  mutable std::uint64_t validated_tree_epoch_{0};
};

class PreparedPrimitiveSort;
class PreparedPrimitiveCompact;
class PreparedPrimitiveRecording;

// Cold storage bindings for a Python-owned CUDA C-ABI adapter. No vendor API
// or resource ownership is introduced into Program by this packet.
struct PreparedExternalCudaStorage {
  std::shared_ptr<PreparedNativeStorage> storage;
  std::vector<std::uintptr_t> pointers;
  std::vector<std::uint64_t> texture_objects;
  std::vector<RuntimeResourceHandle> texture_handles;
};

struct VulkanBufferCommand {
  VulkanBufferCommandKind kind{VulkanBufferCommandKind::kMemoryBarrier};
  Ndarray *destination{nullptr};
  Ndarray *source{nullptr};
  const storage::DenseStorageDescriptor *destination_storage{nullptr};
  const storage::DenseStorageDescriptor *source_storage{nullptr};
  std::size_t destination_offset{0};
  std::size_t source_offset{0};
  std::size_t bytes{0};
  std::uint32_t value{0};
};

// Cold-qualified ray bindings. Aligned descriptor ranges and shader offsets
// are derived from PreparedNativeStorage; no per-query layout reconstruction.
class PreparedVulkanRayAccess;
struct VulkanRayQueryCommand {
  std::shared_ptr<PreparedNativeStorage> storage;
  std::shared_ptr<PreparedVulkanRayAccess> access;
  std::uint64_t scene_handle{0};
  bool instance_tlas{false};
  VulkanRayQueryPacket query;
};

struct VulkanRayGeometryCommand {
  std::shared_ptr<PreparedNativeStorage> storage;
  std::shared_ptr<PreparedVulkanRayAccess> access;
  std::uint64_t handle{0};
  bool independent_blas{false};
  bool update{true};
};

struct VulkanTLASTransformCommand {
  std::shared_ptr<PreparedNativeStorage> storage;
  std::shared_ptr<PreparedVulkanRayAccess> access;
  std::uint64_t handle{0};
  PreparedNativeStorage::Binding shader_binding{};
  std::array<std::uint32_t, 2> parameters{};
};

// Layout and byte ranges are frozen at preparation, not rebuilt on replay.
struct PreparedVulkanBufferImageCopy {
  std::shared_ptr<PreparedNativeStorage> storage;
  RuntimeResourceHandle texture_handle;
  DeviceAllocation image;
  DevicePtr buffer;
  BufferImageCopyParams parameters{};
  bool to_image{false};
};

struct PreparedVulkanGraphicsPass {
  struct State;
  std::shared_ptr<State> state;
};
class CudaFftPlan;
class VulkanFftPlan;
class VulkanParallelSortPlan;
class VulkanSpdPlan;
class CudaCudssPlan;
struct CudaCudssPlanSnapshot;
class VulkanTriangleSceneResource;
class NativeResource;
class VulkanRayResource;
class VulkanGraphicsPipelineResource;
class VulkanRayProgramResource;
struct VulkanRayProgramShader;
struct VulkanRayProgramGroup;
struct VulkanRayProgramLaunch;
struct PreparedVulkanRayLaunch;
class ProgramLifetimeToken;
class ExternalSynchronizationDomain;
class ExternalAccessEpoch;
struct ExternalStreamDomain;

struct VulkanGraphicsVertexBinding {
  std::uint32_t binding{0};
  std::size_t stride{0};
  bool instance{false};
};

struct VulkanGraphicsVertexAttribute {
  std::uint32_t location{0};
  std::uint32_t binding{0};
  BufferFormat format{BufferFormat::unknown};
  std::uint32_t offset{0};
};

struct VulkanGraphicsShaderBufferBinding {
  std::uint32_t set_index{0};
  std::uint32_t binding{0};
  Ndarray *array{nullptr};
  std::vector<Ndarray *> array_elements;
  bool storage{false};
};

struct VulkanGraphicsShaderImageBinding {
  std::uint32_t set_index{0};
  std::uint32_t binding{0};
  Texture *texture{nullptr};
};

struct VulkanGraphicsShaderAccelerationStructureBinding {
  std::uint32_t set_index{0};
  std::uint32_t binding{0};
  std::uint64_t handle{0};
  std::uint32_t consumer_stages{0};  // Derived from reflection, not Python.
};

struct VulkanGraphicsIndirectInfo {
  Ndarray *command_buffer{nullptr};
  Ndarray *count_buffer{nullptr};
  std::uint32_t command_offset{0};
  std::uint32_t count_offset{0};
  std::uint32_t max_draw_count{1};
  std::uint32_t stride{0};
  std::uint32_t vertex_record_limit{0};
  std::uint32_t instance_record_limit{0};
  std::uint32_t index_element_limit{0};
  bool first_instance_may_be_nonzero{false};
};

struct VulkanGraphicsDrawCommand {
  std::uint64_t pipeline_handle{0};
  std::vector<std::pair<std::uint32_t, Ndarray *>> vertex_buffers;
  Ndarray *index_buffer{nullptr};
  std::vector<VulkanGraphicsShaderBufferBinding> shader_buffers;
  VulkanGraphicsDrawInfo draw;
  std::optional<VulkanGraphicsIndirectInfo> indirect;
  std::optional<VulkanGraphicsMeshDrawInfo> mesh;
  std::vector<VulkanGraphicsShaderImageBinding> shader_images;
  std::vector<VulkanGraphicsShaderAccelerationStructureBinding>
      shader_acceleration_structures;
};

struct VulkanGraphicsColorAttachment {
  Texture *texture{nullptr};
  bool clear{true};
  // Typed payload matching the Texture format; integer IDs never pass through float32.
  std::array<std::uint32_t, 4> clear_bits{};
};

struct VulkanGraphicsPassInfo {
  float clear_depth{0.0f};
  bool color_clear{true};
  bool depth_clear{true};
  bool retained_replay{false};
  std::array<float, 4> clear_color{0.0f, 0.0f, 0.0f, 1.0f};
  std::array<std::uint32_t, 4> viewport{0, 0, 0, 0};
};
namespace storage {
class DenseStorageDescriptor;
class RuntimeStorageArgument;
struct ResolvedDenseBinding;
struct StorageOwnerRef;
}  // namespace storage
namespace runtime_completion_detail {
Program *&active_runtime_submission_program() noexcept;
}  // namespace runtime_completion_detail

class StructCompiler;

/**
 * Note [Backend-specific ProgramImpl]
 * We're working in progress to keep Program class minimal and move all backend
 * specific logic to their corresponding backend ProgramImpls.

 * If you are thinking about exposing/adding attributes/methods to Program
 class,
 * please first think about if it's general for all backends:
 * - If so, please consider adding it to ProgramImpl class first.
 * - Otherwise please add it to a backend-specific ProgramImpl, e.g.
 * LlvmProgramImpl, MetalProgramImpl..
 */

class TI_DLL_EXPORT Program {
  class ExternalDenseStorageLaunchLeases;

 public:
  using Kernel = taichi::lang::Kernel;

  class SNodeTreeLifecycleReadGuard {
   public:
    SNodeTreeLifecycleReadGuard(const SNodeTreeLifecycleReadGuard &) = delete;
    SNodeTreeLifecycleReadGuard &operator=(
        const SNodeTreeLifecycleReadGuard &) = delete;
    SNodeTreeLifecycleReadGuard(SNodeTreeLifecycleReadGuard &&other) noexcept;
    SNodeTreeLifecycleReadGuard &operator=(
        SNodeTreeLifecycleReadGuard &&other) = delete;
    ~SNodeTreeLifecycleReadGuard();

    std::uint64_t epoch() const {
      return epoch_;
    }

   private:
    friend class Program;
    explicit SNodeTreeLifecycleReadGuard(Program *program);

    Program *program_{nullptr};
    Program *previous_program_{nullptr};
    std::shared_lock<std::shared_mutex> lock_;
    std::uint64_t epoch_{0};
  };

  // Graph owns one resource submission transaction around all dispatches.
  // This scope records that fact thread-locally so nested Program launches can
  // trust the Graph's already retained runtime arguments instead of repeating
  // registry lookups for every dispatch.
  class RuntimeResourceGraphScope {
   public:
    RuntimeResourceGraphScope(const RuntimeResourceGraphScope &) = delete;
    RuntimeResourceGraphScope &operator=(const RuntimeResourceGraphScope &) =
        delete;
    RuntimeResourceGraphScope(RuntimeResourceGraphScope &&other) noexcept;
    RuntimeResourceGraphScope &operator=(RuntimeResourceGraphScope &&) = delete;
    ~RuntimeResourceGraphScope();
    void finish_external_access_epoch();

   private:
    friend class Program;
    explicit RuntimeResourceGraphScope(Program *program);

    Program *program_{nullptr};
    Program *previous_program_{nullptr};
    std::unique_lock<std::recursive_mutex> lock_;
    RuntimeResourceGraphScope *previous_scope_{nullptr};
    // Consumer-retired external storage must stay alive through dispatch,
    // without being pinned to Program-wide GPU completion/retirement.
    std::unique_ptr<ExternalDenseStorageLaunchLeases> external_storage_leases_;
    std::unique_ptr<ExternalAccessEpoch> external_access_epoch_;
  };

  // Shared for ordinary submissions, exclusive for completion recording and
  // Program synchronization. Nested Graph dispatches reuse the outer scope
  // through a thread-local marker, avoiding one shared_mutex operation per
  // segment while preserving a linearizable completion boundary.
  class RuntimeSubmissionScope {
   public:
    RuntimeSubmissionScope(const RuntimeSubmissionScope &) = delete;
    RuntimeSubmissionScope &operator=(const RuntimeSubmissionScope &) = delete;
    RuntimeSubmissionScope(RuntimeSubmissionScope &&other) noexcept;
    RuntimeSubmissionScope &operator=(RuntimeSubmissionScope &&) = delete;
    ~RuntimeSubmissionScope();

   private:
    friend class Program;
    explicit RuntimeSubmissionScope(Program *program);

    Program *program_{nullptr};
    Program *previous_program_{nullptr};
    bool owns_reader_{false};
  };

  // Private F2 bridge used by Graph.submit() plumbing. It keeps one reader
  // boundary around every Python mixed-Graph segment and records exactly one
  // completion after the outer boundary is closed. The object must be
  // finished or destroyed on the thread that created it because the nested
  // submission marker is thread-local.
  class RuntimeSubmissionTransaction {
   public:
    RuntimeSubmissionTransaction(const RuntimeSubmissionTransaction &) =
        delete;
    RuntimeSubmissionTransaction &operator=(
        const RuntimeSubmissionTransaction &) = delete;
    ~RuntimeSubmissionTransaction();

    void mark_submission() noexcept;
    void begin_gpu_region_timing(const std::string &path_id);
    void end_gpu_region_timing(const std::string &path_id);
    void retain_recorded_gpu_timings(
        Program *owner,
        const std::vector<std::pair<std::string, StreamGpuTiming>> &timings);
    void *register_cuda_concurrent_stream(void *stream);
    void abort() noexcept;
    RuntimeCompletion finish();
    RuntimeCompletion finish_with_wait_mode(bool blocking_sync);
    RuntimeSubmissionStatistics submission_statistics() const noexcept {
      return submission_statistics_;
    }

   private:
    friend class Program;
    explicit RuntimeSubmissionTransaction(Program *program,
                                          bool gpu_timing,
                                          bool cuda_concurrent_batch);
    void join_cuda_concurrent_streams();

    Program *program_{nullptr};
    // Keep SNode -> resource -> completion-reader -> backend-batch order across the
    // thread-affine transaction, including its final completion publication.
    std::optional<SNodeTreeLifecycleReadGuard> tree_lifecycle_guard_;
    std::unique_lock<std::recursive_mutex> resource_submission_guard_;
    std::optional<RuntimeSubmissionScope> submission_scope_;
    bool submission_batch_open_{false};
    bool finished_{false};
    bool gpu_timing_requested_{false};
    bool cuda_concurrent_batch_{false};
    RuntimeSubmissionTransaction *previous_telemetry_transaction_{nullptr};
    void *cuda_concurrent_fork_event_{nullptr};
    std::vector<void *> cuda_concurrent_streams_;
    RuntimeSubmissionStatistics submission_statistics_;
    StreamGpuTiming gpu_timing_;
    std::vector<RuntimeGpuRegionTiming> gpu_region_timings_;
    std::vector<std::size_t> active_gpu_region_timings_;
  };

  // Immutable executable binding for repeated ordinary launches. Each
  // invocation owns an exclusive LaunchContextBuilder while arguments are
  // prepared and submitted; callers may pool and reuse builders after backend
  // submission has copied their host-side packet. The plan removes
  // compilation-cache and backend registration lookup from the steady path.
  // SNode-dependent plans are bound to exact tree generations and validate
  // them under the lifecycle read transaction before touching compiled state.
  class RegisteredKernelExecutionPlanLaunchScope;

  class RegisteredKernelExecutionPlan {
   public:
    RegisteredKernelExecutionPlan(const RegisteredKernelExecutionPlan &) =
        delete;
    RegisteredKernelExecutionPlan &operator=(
        const RegisteredKernelExecutionPlan &) = delete;

    void launch(Program &program, LaunchContextBuilder &ctx) const;

    std::unique_ptr<RegisteredKernelExecutionPlanLaunchScope> begin_launch(
        Program &program) const;

    bool has_snode_tree_dependencies() const noexcept {
      return !dependencies_.empty();
    }

   private:
    friend class Program;
    RegisteredKernelExecutionPlan(
        Program *owner,
        std::shared_ptr<KernelExecutionHandle> execution,
        KernelLaunchHandle handle,
        std::vector<SNodeTreeDependency> dependencies,
        std::uint64_t validated_snode_tree_epoch)
        : owner_(owner),
          execution_(std::move(execution)),
          compiled_(&execution_->compiled()),
          handle_(handle),
          dependencies_(std::move(dependencies)),
          validated_snode_tree_epoch_(validated_snode_tree_epoch) {
    }

    Program *owner_{nullptr};
    std::shared_ptr<KernelExecutionHandle> execution_;
    const CompiledKernelData *compiled_{nullptr};
    KernelLaunchHandle handle_;
    std::vector<SNodeTreeDependency> dependencies_;
    // A lifecycle mutation takes the exclusive side of the same mutex held by
    // RegisteredKernelExecutionPlanLaunchScope. Therefore an unchanged epoch
    // proves that a dependency set validated by an earlier reader is still
    // current, without rescanning it on every launch.
    mutable std::atomic<std::uint64_t> validated_snode_tree_epoch_{0};
  };

  // Holds the exact SNode lifecycle read transaction across Python launch
  // context construction, argument binding, and backend submission.
  class RegisteredKernelExecutionPlanLaunchScope {
   public:
    RegisteredKernelExecutionPlanLaunchScope(
        const RegisteredKernelExecutionPlanLaunchScope &) = delete;
    RegisteredKernelExecutionPlanLaunchScope &operator=(
        const RegisteredKernelExecutionPlanLaunchScope &) = delete;

    void launch(LaunchContextBuilder &ctx);

   private:
    friend class RegisteredKernelExecutionPlan;
    RegisteredKernelExecutionPlanLaunchScope(
        Program *program,
        std::shared_ptr<KernelExecutionHandle> execution,
        KernelLaunchHandle handle,
        std::optional<SNodeTreeLifecycleReadGuard> lifecycle_guard)
        : program_(program),
          execution_(std::move(execution)),
          compiled_(&execution_->compiled()),
          handle_(handle),
          lifecycle_guard_(std::move(lifecycle_guard)) {
    }

    Program *program_{nullptr};
    std::shared_ptr<KernelExecutionHandle> execution_;
    const CompiledKernelData *compiled_{nullptr};
    KernelLaunchHandle handle_;
    std::optional<SNodeTreeLifecycleReadGuard> lifecycle_guard_;
    bool launched_{false};
  };

  uint64 *result_buffer{nullptr};  // Note that this result_buffer is used
                                   // only for runtime JIT functions (e.g.
                                   // `runtime_memory_allocate_aligned`)

  std::vector<std::unique_ptr<Kernel>> kernels;

  std::unique_lock<std::mutex> acquire_kernel_definition_lock() const {
    return std::unique_lock<std::mutex>(kernel_definition_mutex_);
  }
  // Returns the resident specialization charges released by this cold sweep.
  std::size_t collect_unused_kernel_definitions(bool force = false);

  std::unique_ptr<KernelProfilerBase> profiler{nullptr};

  // Note: for now we let all Programs share a single TypeFactory for smooth
  // migration. In the future each program should have its own copy.
  static TypeFactory &get_type_factory();

  Program() : Program(default_compile_config.arch) {
  }

  explicit Program(Arch arch);
  // A standalone AOT consumer can compile kernels here and launch them on
  // its existing runtime. Defer LLVM runtime code until materialize_runtime().
  Program(Arch arch, bool compile_only);

  ~Program();

  const CompileConfig &compile_config() const {
    return compile_config_;
  }

  struct KernelProfilerQueryResult {
    int counter{0};
    double min{0.0};
    double max{0.0};
    double avg{0.0};
  };

  KernelProfilerQueryResult query_kernel_profile_info(const std::string &name) {
    KernelProfilerQueryResult query_result;
    profiler->query(name, query_result.counter, query_result.min,
                    query_result.max, query_result.avg);
    return query_result;
  }

  void clear_kernel_profile_info() {
    profiler->clear();
  }

  void profiler_start(const std::string &name) {
    profiler->start(name);
  }

  void profiler_stop() {
    profiler->stop();
  }

  KernelProfilerBase *get_profiler() {
    return profiler.get();
  }

  void synchronize();

  TI_FORCE_INLINE void ensure_runtime_submission_allowed(
      const char *operation) const {
    if (!runtime_fault_domain_->submission_allowed()) {
      runtime_fault_domain_->throw_if_submission_disallowed(operation);
    }
  }
  bool runtime_submission_allowed() const noexcept {
    return runtime_fault_domain_->submission_allowed();
  }
  bool runtime_has_fatal_fault() const noexcept {
    return runtime_fault_domain_->has_fatal_fault();
  }
  RuntimeFaultSnapshot runtime_fault_snapshot() const {
    return runtime_fault_domain_->snapshot();
  }
  // Internal runtime clients share the owner's first-fault and retirement
  // state; a borrower must not create a separate always-healthy domain.
  std::shared_ptr<RuntimeFaultDomain> runtime_fault_domain() const {
    return runtime_fault_domain_;
  }
  // Cold native adapter shared by JIT and borrowed AOT execution. The owner
  // retires all domains before releasing code/storage and the backend.
  std::shared_ptr<cuda::ExecutionDomainRegistry> cuda_execution_domains();
  std::shared_ptr<vulkan::ExecutionDomainRegistry> vulkan_execution_domains();
  // Wait for already submitted independent queues. A borrowed runtime can
  // consume ordinary ndarray operations outside the default queue.
  bool synchronize_execution_domains();
  RuntimeStatisticsSnapshot runtime_statistics_snapshot();
  HostMemoryPoolStats get_host_memory_pool_stats() const;
  PrimitiveWorkspaceSnapshot primitive_workspace_snapshot() const noexcept {
    return primitive_workspace_arena_.snapshot();
  }
  PrimitiveWorkspaceArena &primitive_workspace_arena() noexcept {
    return primitive_workspace_arena_;
  }
  const PrimitiveWorkspaceArena &primitive_workspace_arena() const noexcept {
    return primitive_workspace_arena_;
  }
  void set_primitive_workspace_budget(std::uint64_t bytes) noexcept {
    primitive_workspace_arena_.set_budget_bytes(bytes);
  }
  void clear_primitive_workspaces();
  void clear_primitive_workspaces_for(PrimitiveWorkspaceBackend backend,
                                      PrimitiveWorkspaceFamily family);
  RuntimeStatistics &runtime_statistics() noexcept {
    return runtime_fault_domain_->statistics();
  }
  RuntimeTraceRecorder &runtime_trace() noexcept {
    return runtime_trace_;
  }
  const RuntimeTraceRecorder &runtime_trace() const noexcept {
    return runtime_trace_;
  }
  void report_backend_runtime_error(
      const BackendRuntimeError &error,
      std::uint64_t submission_sequence = 0) noexcept {
    runtime_fault_domain_->report_backend_error(error, submission_sequence);
  }
  void debug_inject_runtime_fault(std::int64_t backend_code,
                                  const std::string &operation,
                                  const std::string &message);

  // F2 internal completion API. Existing kernel calls, Graph.run(), native
  // primitives and ti.sync() retain their public return values.
  RuntimeCompletion record_runtime_completion(
      StreamGpuTiming gpu_timing = nullptr,
      std::vector<RuntimeGpuRegionTiming> gpu_region_timings = {});
  RuntimeCompletion record_runtime_completion_with_wait_mode(
      bool blocking_sync,
      StreamGpuTiming gpu_timing = nullptr,
      std::vector<RuntimeGpuRegionTiming> gpu_region_timings = {});
  std::unique_ptr<RuntimeSubmissionTransaction>
  begin_runtime_submission_transaction(bool gpu_timing = false,
                                       bool cuda_concurrent_batch = false);
  void *register_runtime_cuda_concurrent_stream(void *stream);
  TI_FORCE_INLINE void mark_runtime_submission_pending() noexcept {
    runtime_submission_pending_.store(true, std::memory_order_relaxed);
  }
  TI_FORCE_INLINE void mark_runtime_submission(
      RuntimeSubmissionKind kind = RuntimeSubmissionKind::kKernel) noexcept {
    account_runtime_submission(kind);
    if (runtime_trace_.enabled()) {
      runtime_trace_.record_instant(runtime_trace_kind(kind));
    }
  }
  TI_FORCE_INLINE void account_runtime_submission(
      RuntimeSubmissionKind kind) noexcept {
    // The reader gate supplies ordering once completion tracking is enabled.
    // The dirty publication and schema-v1 telemetry are independent relaxed
    // operations; neither imposes cross-counter event ordering.
    mark_runtime_submission_pending();
    record_runtime_submission_transaction_stat(kind);
    runtime_fault_domain_->statistics().record_submission(kind);
  }
  TI_FORCE_INLINE void record_runtime_submission_stat(
      RuntimeSubmissionKind kind, bool emit_instant = true) noexcept {
    record_runtime_submission_transaction_stat(kind);
    runtime_fault_domain_->statistics().record_submission(kind);
    if (emit_instant && runtime_trace_.enabled()) {
      runtime_trace_.record_instant(runtime_trace_kind(kind));
    }
  }
  TI_FORCE_INLINE void record_runtime_submission_failure() noexcept {
    runtime_fault_domain_->statistics().record_submission_failure();
  }
  std::unordered_map<std::string, std::uint64_t>
  debug_runtime_completion_stats() const;
  void debug_reset_ordinary_launch_attribution() noexcept;
  std::unordered_map<std::string, std::uint64_t>
  debug_ordinary_launch_attribution() const;
  void set_kernel_executable_lifecycle_telemetry_enabled(bool enabled);
  KernelExecutableLifecycleStatistics
  debug_kernel_executable_lifecycle_statistics(bool reset);

  StreamSemaphore flush();
  StreamSemaphore flush_if_pending();
  bool try_submit_pending();
  bool has_pending_gfx_command_list() const;

  /**
   * Materializes the runtime.
   */
  void materialize_runtime();

  int get_snode_tree_size();

  std::vector<int> get_active_snode_tree_ids() const;

  SparseSNodeTreeStatistics debug_sparse_snode_tree_statistics(int tree_id);

  SNodeRuntimeDirectoryStatistics
  debug_snode_runtime_directory_statistics() const;

  SNodeMetadataStatistics debug_snode_metadata_statistics() const;

  void debug_reset_sparse_listgen_statistics();

  SNodeTreeLifecycleReadGuard acquire_snode_tree_lifecycle_read_guard();

  std::vector<SNodeTreeDependency> snapshot_snode_tree_dependencies(
      const std::vector<int> &tree_ids) const;

  std::uint64_t snode_tree_layout_fingerprint_for(int tree_id) const;
  std::string fixed_snode_tree_layout_json(int tree_id) const;
#ifdef TI_WITH_VULKAN
  gfx::AotSNodeTreeResources gfx_aot_tree_resources(int tree_id) const;
#endif

  bool prepare_relocatable_kernel_template(
      const Kernel &kernel_def,
      const std::vector<int> &direct_template_tree_ids);

  bool register_relocatable_kernel_template_candidate(
      const Kernel &kernel_def,
      const std::vector<int> &direct_template_tree_ids);

  std::uint64_t reclaim_relocatable_kernel_templates(
      std::size_t maximum_resident);

  bool snode_executable_reuse_enabled() const noexcept;

  void validate_snode_tree_dependencies(
      const std::vector<SNodeTreeDependency> &dependencies,
      const char *consumer = "Graph") const;

  // Caller holds the SNodeTree lifecycle read guard.
  bool snode_tree_dependencies_are_fixed_dense(
      const std::vector<SNodeTreeDependency> &dependencies) const;

  struct DenseStateSnapshot {
    std::vector<std::vector<uint8_t>> roots;
    std::vector<std::vector<uint8_t>> arrays;
  };

  // One coherent cold snapshot. Root bytes use the compiled backend layout;
  // sparse/runtime-pointer storage is never an initial-data payload.
  DenseStateSnapshot snapshot_dense_state(
      const std::vector<SNodeTreeDependency> &dependencies,
      const std::vector<const Ndarray *> &arrays);

  std::uint64_t snode_tree_mutation_epoch() const {
    return snode_tree_mutation_epoch_.load(std::memory_order_acquire);
  }

  Kernel &kernel(const std::function<void(Kernel *)> &body,
                 const std::string &name = "",
                 AutodiffMode autodiff_mode = AutodiffMode::kNone) {
    // Expr::set_allow_store(true);
    auto func = std::make_unique<Kernel>(*this, body, name, autodiff_mode);
    // Expr::set_allow_store(false);
    auto lock = acquire_kernel_definition_lock();
    kernels.emplace_back(std::move(func));
    ++kernel_definitions_added_since_sweep_;
    return *kernels.back();
  }

  Function *create_function(const FunctionKey &func_key);

  // Use the target compiler's ordinary IR lowering to qualify strided inputs
  // before a prepared invocation chooses its executable.
  std::vector<std::vector<int>> unified_kernel_affine_arguments(
      const CompileConfig &config, const DeviceCapabilityConfig &caps,
      const Kernel &kernel);

  const CompiledKernelData &compile_kernel(const CompileConfig &compile_config,
                                           const DeviceCapabilityConfig &caps,
                                           const Kernel &kernel_def);

  std::shared_ptr<KernelExecutionHandle> compile_kernel_execution_handle(
      const CompileConfig &compile_config,
      const DeviceCapabilityConfig &caps,
      const Kernel &kernel_def);

  std::shared_ptr<KernelExecutionHandle> compile_kernel_execution_handle(
      const CompileConfig &compile_config,
      const DeviceCapabilityConfig &caps,
      const Kernel &declaration,
      const std::function<std::unique_ptr<Kernel>()> &restore_source);

  const CompiledKernelData *find_cached_kernel(
      const CompileConfig &compile_config,
      const std::string &kernel_key,
      const Kernel &kernel_def);

  std::shared_ptr<KernelExecutionHandle> find_cached_kernel_execution_handle(
      const CompileConfig &compile_config,
      const std::string &kernel_key,
      const Kernel &kernel_def);

  // P5.b — parallel batch compilation. Compiles every kernel in `kernels`
  // through the shared KernelCompilationManager, dispatching to
  // `compile_config.num_compile_threads` worker threads. Kernel order is
  // irrelevant: each Kernel is already self-contained C++-level IR, so no
  // inter-kernel dependency exists at this layer. SNode tree lifetime must
  // be stable across this call (do not call destroy_snode_tree concurrently).
  void compile_kernels(const CompileConfig &compile_config,
                       const std::vector<const Kernel *> &kernels);

  // V7 (2026-04-26) — detector used by KernelCodeGen::compile_kernel_to_module
  // to know whether the calling thread is currently acting as a
  // compile_kernels outer worker. When true, the LLVM codegen path skips its
  // own inner compilation_workers pool to avoid double-pool oversubscription
  // (see compile_doc/P5_\u5e76\u884c\u7f16\u8bd1.md and \u4f18\u5316\u603b\u89c4\u5212.md \u00a73.4).
  // Only set when compile_config.compile_dag_scheduler is true.
  static bool in_compile_kernels_worker();

  void launch_kernel(const KernelExecutionHandle &execution,
                     LaunchContextBuilder &ctx);

  void launch_registered_kernel(
      const CompiledKernelData &compiled_kernel_data,
      KernelLaunchHandle handle,
      LaunchContextBuilder &ctx);

  // Python ordinary-kernel fast path. Keep cache lookup/compilation and launch
  // in one SNodeTree lifecycle read transaction so explicit tree destruction
  // cannot retire CompiledKernelData or a backend handle in the call gap.
  void compile_and_launch_kernel(const CompileConfig &compile_config,
                                 const DeviceCapabilityConfig &caps,
                                 const Kernel &kernel_def,
                                 LaunchContextBuilder &ctx);

  std::unique_ptr<RegisteredKernelExecutionPlan>
  register_kernel_execution_plan(const CompileConfig &compile_config,
                                 const DeviceCapabilityConfig &caps,
                                 const Kernel &kernel_def,
                                 bool allow_snode_tree_dependencies = false);

  void check_runtime_error_after_kernel_launch(
      const CompiledKernelData &compiled_kernel_data);

  KernelLauncher &get_kernel_launcher() {
    return program_impl_->get_kernel_launcher();
  }

  DeviceCapabilityConfig get_device_caps() {
    return program_impl_->get_device_caps();
  }

  Kernel &get_snode_reader(SNode *snode);

  Kernel &get_snode_writer(SNode *snode);

  uint64 fetch_result_uint64(int i);

  template <typename T>
  T fetch_result(int i) {
    return taichi_union_cast_with_different_sizes<T>(fetch_result_uint64(i));
  }

  Arch get_host_arch() {
    return host_arch();
  }

  float64 get_total_compilation_time() {
    return total_compilation_time_;
  }

  void finalize();

  static int get_kernel_id() {
    static int id = 0;
    TI_ASSERT(id < 100000);
    return id++;
  }

  static int default_block_dim(const CompileConfig &config);

  // Note this method is specific to LlvmProgramImpl, but we keep it here since
  // it's exposed to python.
  void print_memory_profiler_info();

  // Returns zero if the SNode is statically allocated
  std::size_t get_snode_num_dynamically_allocated(SNode *snode);

  void reset_hash_snode_probe_stats();

  std::vector<int64> get_hash_snode_probe_stats();

  inline SNodeFieldMap *get_snode_to_fields() {
    return &snode_to_fields_;
  }

  inline SNodeRwAccessorsBank &get_snode_rw_accessors_bank() {
    return snode_rw_accessors_bank_;
  }

  /**
   * Destroys a new SNode tree.
   *
   * @param snode_tree The pointer to SNode tree.
   */
  void destroy_snode_tree(SNodeTree *snode_tree);

  /**
   * Adds a new SNode tree.
   *
   * @param root The root of the new SNode tree.
   * @param compile_only Only generates the compiled type
   * @return The pointer to SNode tree.
   *
   * Compile-only LLVM trees have no storage. Before JIT execution, prepare
   * their storage with materialize_compiled_snode_tree().
   */
  SNodeTree *add_snode_tree(std::unique_ptr<SNode> root, bool compile_only);

  // Cold transition from an export-only layout to executable field storage.
  // Idempotent for the same live generation; does not recompile its layout.
  void materialize_compiled_snode_tree(int tree_id, std::uint64_t generation);

  /**
   * Allocates a SNode tree id for a new SNode tree
   *
   * @return The SNode tree id allocated
   *
   * Returns and consumes a free SNode tree id if there is any,
   * Otherwise grows the slot table, skipping IDs reserved by AOT modules.
   */
  int allocate_snode_tree_id();

  /**
   * Gets the root of a SNode tree.
   *
   * @param tree_id Index of the SNode tree
   * @return Root of the tree
   */
  SNode *get_snode_root(int tree_id);

  std::unique_ptr<AotModuleBuilder> make_aot_module_builder(
      Arch arch,
      const std::vector<std::string> &caps);
  std::unique_ptr<AotModuleBuilder> make_aot_module_builder(
      Arch arch,
      const std::vector<std::string> &caps,
      const std::string &artifact_format);

  size_t get_field_in_tree_offset(int tree_id, const SNode *child) {
    return program_impl_->get_field_in_tree_offset(tree_id, child);
  }

  DevicePtr get_snode_tree_device_ptr(int tree_id) {
    return program_impl_->get_snode_tree_device_ptr(tree_id);
  }

  DevicePtr get_dense_field_device_ptr(SNode *snode);

  std::size_t get_dense_field_stride(SNode *snode, std::size_t value_size);

  Device *get_compute_device() {
    return program_impl_->get_compute_device();
  }

  Device *get_graphics_device() {
    return program_impl_->get_graphics_device();
  }

  // Internal CPU-native primitive scheduler. The returned object is owned by
  // this Program's LLVM runtime and is never a process-global worker pool.
  ThreadPool *get_cpu_thread_pool();
  void set_cpu_scheduler_telemetry_enabled(bool enabled);
  std::unordered_map<std::string, std::uint64_t>
  debug_cpu_scheduler_telemetry(bool reset = false);

  // Process-unique identity for this Program lifetime. Unlike the Program
  // address, this token cannot alias a later Program after reset/destruction.
  std::uint64_t runtime_program_generation() const noexcept {
    return runtime_completion_domain_;
  }

  // Internal host-API transaction guard used by native primitives. It does
  // not wait for GPU completion; it only prevents reset/retire from crossing
  // the interval in which a native entry point validates and submits work.
  using RuntimeResourceSubmissionGuard =
      std::unique_lock<std::recursive_mutex>;
  using NdarrayResourceRegistry = RuntimeResourceRegistry<Ndarray>;
  using NdarrayResourceHandle = NdarrayResourceRegistry::Handle;
  using NdarrayResourceLease = NdarrayResourceRegistry::Lease;
  using TextureResourceRegistry = RuntimeResourceRegistry<Texture>;
  using TextureResourceHandle = TextureResourceRegistry::Handle;
  using TextureResourceLease = TextureResourceRegistry::Lease;
  // Holds the same host submission boundary as built-in native primitives
  // while a Python adapter invokes a user-installed CUDA library. The scope
  // must be committed after a call that may have enqueued work; destruction
  // restores the calling thread's CUDA context and releases the lock without
  // waiting for the GPU. Like the submission lock, the scope is thread-affine.
  class ExternalCudaSubmissionScope {
   public:
    ~ExternalCudaSubmissionScope();
    ExternalCudaSubmissionScope(const ExternalCudaSubmissionScope &) = delete;
    ExternalCudaSubmissionScope &operator=(
        const ExternalCudaSubmissionScope &) = delete;
    void commit(const std::vector<const Ndarray *> &ndarrays,
                bool failed = false);

   private:
    friend class Program;
    explicit ExternalCudaSubmissionScope(Program *program);
    struct CurrentContext;

    Program *program_{nullptr};
    RuntimeResourceSubmissionGuard guard_;
    std::unique_ptr<CurrentContext> current_context_;
    bool committed_{false};
  };
  RuntimeResourceSubmissionGuard acquire_runtime_resource_submission_guard() {
    ensure_runtime_submission_allowed("runtime resource submission");
    return RuntimeResourceSubmissionGuard(runtime_resource_submission_mutex_);
  }
  RuntimeResourceGraphScope acquire_runtime_resource_graph_scope() {
    return RuntimeResourceGraphScope(this);
  }
  RuntimeSubmissionScope acquire_runtime_submission_scope() {
    return RuntimeSubmissionScope(this);
  }
  std::unique_ptr<ExternalCudaSubmissionScope>
  begin_external_cuda_submission();
  PreparedExternalCudaStorage prepare_external_cuda_storage(
      const std::vector<const storage::DenseStorageDescriptor *> &descriptors,
      const std::vector<bool> &writable,
      const std::vector<const Texture *> &textures = {});
  void invoke_external_cuda_prepared(const PreparedExternalCudaStorage &packet,
                                     const std::function<void()> &invoke);

  RuntimeResourceHandle capture_argpack_resource_handle(
      const ArgPack *view) const;
  // Internal Graph/native bridge. Callers hold the returned submission guard
  // across backend work, retain runtime arguments once per transaction, and
  // resolve per-dispatch DeviceAllocation placeholders without changing the
  // public Graph API.
  void retain_ndarrays_for_external_submission(
      const std::vector<const Ndarray *> &views);
  void retain_ndarrays_for_external_submission(const Ndarray *const *views,
                                                std::size_t count);
  void retain_runtime_storage_for_graph_submission(
      const storage::RuntimeStorageArgument *const *arguments,
      std::size_t count);
  storage::ResolvedDenseBinding
  resolve_runtime_storage_argument_under_graph_guard(
      const storage::RuntimeStorageArgument &argument);
  void validate_ndarrays_for_external_submission(
      const std::vector<const Ndarray *> &views);
  void validate_ndarrays_for_external_submission(const Ndarray *const *views,
                                                  std::size_t count);
  void resolve_ndarray_launch_context(LaunchContextBuilder &ctx);
  void resolve_ndarray_launch_context_under_guard(LaunchContextBuilder &ctx);
  void resolve_runtime_storage_launch_context_under_guard(
      LaunchContextBuilder &ctx);
  void retain_textures_for_external_submission(
      const std::vector<const Texture *> &views);
  void retain_textures_for_external_submission(const Texture *const *views,
                                                std::size_t count);
  void validate_textures_for_external_submission(
      const std::vector<const Texture *> &views);
  void validate_textures_for_external_submission(const Texture *const *views,
                                                  std::size_t count);
  void resolve_texture_launch_context(LaunchContextBuilder &ctx);
  void resolve_texture_launch_context_under_guard(LaunchContextBuilder &ctx);
  NdarrayResourceLease acquire_ndarray_external_lease(
      RuntimeResourceHandle handle);
  TextureResourceLease acquire_texture_external_lease(const Texture *view);

  // TODO: do we still need result_buffer?
  DeviceAllocation allocate_memory_on_device(std::size_t alloc_size,
                                             uint64 *result_buffer) {
    return program_impl_->allocate_memory_on_device(alloc_size, result_buffer);
  }
  DeviceAllocation allocate_memory_on_device(std::size_t alloc_size,
                                             uint64 *result_buffer,
                                             AllocUsage usage) {
    return program_impl_->allocate_memory_on_device(alloc_size, result_buffer,
                                                   usage);
  }
  DeviceAllocation allocate_memory_on_device(std::size_t alloc_size,
                                             uint64 *result_buffer,
                                             AllocUsage usage,
                                             bool zero_fill) {
    return program_impl_->allocate_memory_on_device(alloc_size, result_buffer,
                                                    usage, zero_fill);
  }
  DeviceAllocation allocate_host_read_memory_on_device(
      std::size_t alloc_size,
      AllocUsage usage);
  DeviceAllocation allocate_texture(const ImageParams &params) {
    return program_impl_->allocate_texture(params);
  }

  Ndarray *create_ndarray(
      const DataType type,
      const std::vector<int> &shape,
      ExternalArrayLayout layout = ExternalArrayLayout::kNull,
      bool zero_fill = false,
      const DebugInfo &dbg_info = DebugInfo(),
      bool host_read = false);

  ArgPack *create_argpack(const DataType dt);

  // Internal materializer hook, not a raw allocation or tuning API. Storage
  // is published as a Program-owned Ndarray with the normal resource ID.
  Ndarray *create_ndarray_with_allocator(
      DataType type,
      const std::vector<int> &shape,
      const std::function<DeviceAllocation(std::size_t)> &allocator);

  std::string get_kernel_return_data_layout() {
    return program_impl_->get_kernel_return_data_layout();
  };

  std::string get_kernel_argument_data_layout() {
    return program_impl_->get_kernel_argument_data_layout();
  };

  std::pair<const StructType *, size_t> get_struct_type_with_data_layout(
      const StructType *old_ty,
      const std::string &layout);

  std::pair<const ArgPackType *, size_t> get_argpack_type_with_data_layout(
      const ArgPackType *old_ty,
      const std::string &layout);

  void delete_ndarray(Ndarray *ndarray);

  RuntimeCompletion submit_vulkan_readback(
      const std::vector<const Ndarray *> &sources,
      Ndarray *staging);

  void delete_argpack(ArgPack *argpack);

  // Cold snapshot of compiled pure-value windows. Never publishes pointer or
  // padding bytes; the caller retains the logical member/resource contract.
  std::map<std::vector<int>, std::vector<std::uint8_t>> snapshot_argpack_values(
      const aot::ArgPackLayout &layout,
      const std::map<std::vector<int>, const ArgPack *> &packs);

  void delete_texture(Texture *texture);

  std::unordered_map<std::string, std::uint64_t>
  debug_argpack_resource_stats() const;
  std::unordered_map<std::string, std::uint64_t>
  debug_argpack_resource_identity(const ArgPack *view) const;

  std::unordered_map<std::string, std::uint64_t>
  debug_ndarray_resource_stats() const;
  std::unordered_map<std::string, std::uint64_t>
  debug_ndarray_resource_identity(const Ndarray *view) const;

  std::unordered_map<std::string, std::uint64_t>
  debug_texture_resource_stats() const;
  std::unordered_map<std::string, std::uint64_t>
  debug_texture_resource_identity(const Texture *view) const;
  std::unordered_map<std::string, std::uint64_t>
  debug_dense_field_staging_stats();
  std::unordered_map<std::string, std::uint64_t>
  debug_dense_storage_binding_stats() const;

  using ExternalDenseStorageRelease = std::function<void()>;
  // Registers a range that is already addressable by this Program's compute
  // Device. This is a lifecycle/binding primitive, not an OS-handle or raw
  // CUDA/Vulkan memory importer. On success, release is invoked exactly once
  // after retirement/finalization and all submission leases have drained. It
  // may run on a completion or teardown thread and should be nonblocking.
  // Failed registration does not transfer ownership or invoke release.
  storage::StorageOwnerRef register_external_dense_storage(
      DeviceAllocation allocation,
      std::uint64_t allocation_bytes,
      ExternalDenseStorageRelease release = {},
      std::shared_ptr<ExternalSynchronizationDomain> synchronization_domain =
          {});
  void retire_external_dense_storage(const storage::StorageOwnerRef &owner);
  bool validate_external_dense_storage_owner(
      const storage::StorageOwnerRef &owner) noexcept;
  std::unordered_map<std::string, std::uint64_t>
  debug_external_dense_storage_stats() const;
  std::weak_ptr<void> weak_lifetime_token() const noexcept {
    return lifetime_token_;
  }
  // Explicit runtime borrowers retire before the backend device is destroyed.
  // Registration does not retain the client or affect ordinary submissions.
  void attach_runtime_client(const std::shared_ptr<RuntimeClient> &client);
  // Explicit borrower ownership, released by detach or finalization. The
  // caller must retire its backend payload before detaching.
  void retain_runtime_client(const std::shared_ptr<RuntimeClient> &client);
  // Live JIT borrowers register their frozen tree closure during preparation.
  // Tree destruction drains only clients which reference that tree.
  void retain_runtime_client(
      const std::shared_ptr<RuntimeClient> &client,
      const std::vector<SNodeTreeDependency> &snode_tree_dependencies);
  // Cold borrowers of a window/external allocation must drain before its
  // owner can release either API's backing device. Registration validates the
  // exact external resource generation; submit performs no registry scan.
  void retain_external_storage_client(
      const std::shared_ptr<RuntimeClient> &client,
      const storage::StorageOwnerRef &owner);
  void detach_runtime_client(RuntimeClient *client);
  gfx::GfxRuntime *get_gfx_runtime_for_borrowing();
  // Delayed resource owners use the typed token and helpers below to
  // serialize reclamation against Program destruction. Once invalidated, the
  // Program registries own final teardown and late callers become no-ops.
  std::weak_ptr<ProgramLifetimeToken> weak_resource_lifetime_token()
      const noexcept {
    return lifetime_token_;
  }
  static void delete_ndarray_if_alive(
      Program *program,
      const std::weak_ptr<ProgramLifetimeToken> &lifetime,
      Ndarray *ndarray) noexcept;
  static storage::StorageOwnerRef register_external_dense_storage_if_alive(
      Program *program,
      const std::weak_ptr<ProgramLifetimeToken> &lifetime,
      DeviceAllocation allocation,
      std::uint64_t allocation_bytes,
      ExternalDenseStorageRelease release = {},
      std::shared_ptr<ExternalSynchronizationDomain> synchronization_domain =
          {});
  static bool retire_external_dense_storage_if_alive(
      Program *program,
      const std::weak_ptr<ProgramLifetimeToken> &lifetime,
      const storage::StorageOwnerRef &owner) noexcept;
  // Explicit close propagates drain failures so callers can retry. A caller
  // must not interpret a failed drain as permission to free backing storage.
  static bool close_external_dense_storage_if_alive(
      Program *program,
      const std::weak_ptr<ProgramLifetimeToken> &lifetime,
      const storage::StorageOwnerRef &owner);

  using DenseStorageBindingCallback = std::function<void(
      const storage::ResolvedDenseBinding *, std::size_t)>;
  struct DenseStorageBorrow {
    DeviceAllocation allocation;
    std::uint64_t byte_offset;
    std::uint64_t byte_size;
    std::shared_ptr<void> lease;
    std::shared_ptr<ExternalSynchronizationDomain> external_access;
  };
  // Cold capability. The caller registers revocation before publishing the
  // handle; unlike launch resolution this owns a durable allocation lease.
  DenseStorageBorrow borrow_dense_storage(
      const storage::DenseStorageDescriptor &descriptor,
      const std::shared_ptr<RuntimeClient> &client);
  void with_resolved_dense_storage_bindings(
      const std::vector<const storage::DenseStorageDescriptor *> &descriptors,
      const DenseStorageBindingCallback &callback);
  void with_resolved_runtime_storage_arguments(
      const std::vector<const storage::RuntimeStorageArgument *> &arguments,
      const DenseStorageBindingCallback &callback);
  std::shared_ptr<PreparedNativeStorage> prepare_native_storage(
      const std::vector<const storage::DenseStorageDescriptor *> &descriptors,
      const std::vector<bool> &writable);
  void with_prepared_native_storage(const PreparedNativeStorage &storage,
                                   const std::function<void()> &submit);
  std::shared_ptr<PreparedPrimitiveSort> prepare_primitive_sort(
      const storage::DenseStorageDescriptor &keys,
      const storage::DenseStorageDescriptor *values,
      int nan_policy, int begin_bit = 0, int end_bit = -1);
  std::size_t execute_primitive_sort(const PreparedPrimitiveSort &plan);
  std::shared_ptr<PreparedPrimitiveRecording> record_primitive_sort(
      const PreparedPrimitiveSort &plan,
      const std::vector<aot::Arg> &arguments,
      const std::vector<std::size_t> &binding_indices);
  std::shared_ptr<PreparedPrimitiveRecording> record_primitive_compact(
      const PreparedPrimitiveCompact &plan,
      const std::vector<aot::Arg> &arguments,
      const std::vector<std::size_t> &binding_indices);
  std::shared_ptr<PreparedPrimitiveCompact> prepare_primitive_compact(
      const std::vector<const storage::DenseStorageDescriptor *> &inputs,
      const storage::DenseStorageDescriptor &flags,
      const std::vector<const storage::DenseStorageDescriptor *> &outputs,
      const storage::DenseStorageDescriptor &count);
  std::size_t execute_primitive_compact(const PreparedPrimitiveCompact &plan);
  // Internal continuation used only by one ordered multi-column submission.
  std::size_t vulkan_compact_ranges(DevicePtr values,
                                    DevicePtr flags,
                                    DevicePtr output,
                                    DevicePtr count,
                                    std::size_t item_bytes,
                                    std::size_t n,
                                    bool reuse_prefix);
  intptr_t get_dense_storage_data_ptr_as_int(
      const storage::ResolvedDenseBinding &binding);

  Texture *create_texture(BufferFormat buffer_format,
                          const std::vector<int> &shape,
                          ImageSamplerConfig sampler_config = {},
                          int mip_levels = 1);

  void vulkan_copy_texture(Texture *destination, Texture *source);

  void vulkan_copy_texture_region(Texture *destination,
                                  Texture *source,
                                  std::vector<int> source_offset,
                                  std::vector<int> destination_offset,
                                  std::vector<int> extent,
                                  std::uint32_t source_mip_level,
                                  std::uint32_t destination_mip_level,
                                  std::uint32_t source_base_layer,
                                  std::uint32_t destination_base_layer,
                                  std::uint32_t layer_count);

  void vulkan_copy_ndarray_to_texture(
      Texture *destination,
      Ndarray *source,
      std::size_t buffer_offset,
      std::uint32_t buffer_row_length,
      std::uint32_t buffer_image_height,
      std::vector<int> image_offset,
      std::vector<int> image_extent,
      std::uint32_t image_mip_level,
      std::uint32_t image_base_layer,
      std::uint32_t image_layer_count);

  PreparedVulkanBufferImageCopy prepare_vulkan_buffer_image_copy(
      Texture *texture,
      const storage::DenseStorageDescriptor &buffer,
      bool to_image,
      std::size_t buffer_offset,
      std::uint32_t buffer_row_length,
      std::uint32_t buffer_image_height,
      std::vector<int> image_offset,
      std::vector<int> image_extent,
      std::uint32_t image_mip_level,
      std::uint32_t image_base_layer,
      std::uint32_t image_layer_count);
  void execute_vulkan_buffer_image_copy(
      const PreparedVulkanBufferImageCopy &command);

  void vulkan_copy_texture_to_ndarray(
      Ndarray *destination,
      Texture *source,
      std::size_t buffer_offset,
      std::uint32_t buffer_row_length,
      std::uint32_t buffer_image_height,
      std::vector<int> image_offset,
      std::vector<int> image_extent,
      std::uint32_t image_mip_level,
      std::uint32_t image_base_layer,
      std::uint32_t image_layer_count);

  void vulkan_blit_texture(Texture *destination,
                           Texture *source,
                           std::vector<int> source_offset,
                           std::vector<int> source_extent,
                           std::vector<int> destination_offset,
                           std::vector<int> destination_extent,
                           std::uint32_t source_mip_level,
                           std::uint32_t destination_mip_level,
                           std::uint32_t source_base_layer,
                           std::uint32_t destination_base_layer,
                           std::uint32_t layer_count,
                           bool linear_filter);

  std::size_t debug_vulkan_image_sampler_cache_size();

  intptr_t get_ndarray_data_ptr_as_int(const Ndarray *ndarray);

  void fill_ndarray_fast_u32(Ndarray *ndarray, uint32_t val);
  void fill_ndarray_fast_u64(Ndarray *ndarray, uint64_t bits);

  void copy_ndarray_fast(Ndarray *dst, Ndarray *src);

  void record_vulkan_buffer_commands(
      const std::vector<VulkanBufferCommand> &commands);
  PreparedVulkanBufferCommands prepare_vulkan_buffer_commands(
      const std::vector<VulkanBufferCommand> &commands);
  void execute_vulkan_buffer_commands(const PreparedVulkanBufferCommands &plan);

  void copy_ndarray_from_host(Ndarray *dst,
                              const void *src,
                              std::size_t bytes);

  void copy_ndarray_to_host(Ndarray *src, void *dst, std::size_t bytes);
  void copy_ndarrays_to_host(const Ndarray *const *srcs,
                             void *const *dsts,
                             const std::size_t *bytes,
                             std::size_t count,
                             bool snapshot = false);
  void copy_graph_observations_to_host(const Ndarray *const *srcs,
                                       void *const *dsts,
                                       const std::size_t *bytes,
                                       std::size_t count);
  void copy_host_readable_graph_observations_to_host(
      const Ndarray *const *srcs,
      void *const *dsts,
      const std::size_t *bytes,
      std::size_t count);
  std::uint64_t create_cuda_graph_observation_readback(std::size_t bytes);
  void destroy_cuda_graph_observation_readback(std::uint64_t handle);
  void enqueue_cuda_graph_observation_readback(
      std::uint64_t handle,
      const Ndarray *const *srcs,
      const std::size_t *bytes,
      std::size_t count);
  void copy_cuda_graph_observation_readback_to_host(
      std::uint64_t handle,
      void *const *dsts,
      const std::size_t *bytes,
      std::size_t count);
  GraphObservationStagingStatistics graph_observation_staging_statistics();

  bool cuda_matrix_mma_f16_f32_available() const;

  bool cuda_async_tile_available() const;

  void record_cuda_async_tile_lowering(std::size_t copy_sites) noexcept;

  void record_cuda_async_tile_candidate(
      cuda::detail::CudaAsyncTileAdmissionReason reason) noexcept;

  std::unordered_map<std::string, std::uint64_t>
  cuda_async_tile_statistics() const;

  std::size_t cuda_matrix_mma_f16_f32(Ndarray *a,
                                      Ndarray *b,
                                      Ndarray *output,
                                      std::size_t batch_count);

  bool vulkan_ray_query_available() const;
  bool vulkan_acceleration_structure_available() const;

  std::unordered_map<std::string, std::uint64_t>
  vulkan_ray_query_properties() const;

  bool vulkan_cooperative_matrix_available() const;

  std::vector<std::unordered_map<std::string, std::uint64_t>>
  vulkan_cooperative_matrix_properties() const;

  bool vulkan_graphics_pipeline_available() const;

  std::unordered_map<std::string, std::uint64_t>
  vulkan_graphics_indirect_capabilities() const;

  std::unordered_map<std::string, std::uint64_t>
  vulkan_bindless_buffer_capabilities() const;

  std::unordered_map<std::string, std::uint64_t>
  vulkan_mesh_shader_capabilities() const;

  std::size_t debug_vulkan_graphics_pipeline_count();

  std::unordered_map<std::string, std::uint64_t>
  debug_vulkan_graphics_resource_stats();

  std::uint64_t create_vulkan_graphics_pipeline(
      const std::vector<std::uint32_t> &vertex_spirv,
      const std::vector<std::uint32_t> &fragment_spirv,
      const std::vector<VulkanGraphicsVertexBinding> &vertex_bindings,
      const std::vector<VulkanGraphicsVertexAttribute> &vertex_attributes,
      int topology,
      int polygon_mode,
      bool front_face_cull,
      bool back_face_cull,
      bool depth_test,
      bool depth_write,
      bool blending,
      const std::string &name,
      const RasterDepthParams &depth_params,
      const std::vector<BlendingParams> &color_targets = {});

  std::uint64_t create_vulkan_mesh_pipeline(
      const std::vector<std::uint32_t> &task_spirv,
      const std::vector<std::uint32_t> &mesh_spirv,
      const std::vector<std::uint32_t> &fragment_spirv,
      int topology,
      int polygon_mode,
      bool front_face_cull,
      bool back_face_cull,
      bool depth_test,
      bool depth_write,
      bool blending,
      const std::string &name,
      const RasterDepthParams &depth_params,
      const std::vector<BlendingParams> &color_targets = {});

  std::size_t vulkan_graphics_draw(
      std::uint64_t handle,
      Texture *color,
      Texture *depth,
      const std::vector<std::pair<std::uint32_t, Ndarray *>> &vertex_buffers,
      Ndarray *index_buffer,
      const VulkanGraphicsDrawInfo &draw);

  std::size_t vulkan_graphics_pass(
      Texture *color,
      Texture *depth,
      const std::vector<VulkanGraphicsDrawCommand> &commands,
      const VulkanGraphicsPassInfo &pass);

  std::shared_ptr<PreparedVulkanGraphicsPass> prepare_vulkan_graphics_pass(
      const std::vector<VulkanGraphicsColorAttachment> &colors,
      Texture *depth,
      const std::vector<VulkanGraphicsDrawCommand> &commands,
      const VulkanGraphicsPassInfo &pass);
  // Keep the original entry and attachment layout for single-level callers.
  std::shared_ptr<PreparedVulkanGraphicsPass> prepare_vulkan_graphics_pass(
      const std::vector<VulkanGraphicsColorAttachment> &colors,
      Texture *depth,
      const std::vector<VulkanGraphicsDrawCommand> &commands,
      const VulkanGraphicsPassInfo &pass,
      const std::vector<std::optional<std::uint32_t>> &color_mips);
  std::size_t execute_vulkan_graphics_pass(
      const std::shared_ptr<PreparedVulkanGraphicsPass> &packet);
  std::shared_ptr<gfx::ExternalGraphCommand> vulkan_graphics_graph_command(
      const std::shared_ptr<PreparedVulkanGraphicsPass> &packet);

  void destroy_vulkan_graphics_pipeline(std::uint64_t handle);

  void vulkan_clear_graphics_pipelines();

  std::uint64_t create_vulkan_triangle_ray_scene(
      const storage::DenseStorageDescriptor &vertices,
      const storage::DenseStorageDescriptor &indices,
      std::size_t vertex_count,
      std::size_t triangle_count);

  std::size_t vulkan_triangle_ray_query(std::uint64_t handle,
                                        Ndarray *rays,
                                        Ndarray *hits,
                                        std::size_t ray_count,
                                        Ndarray *hit_indices = nullptr);

  VulkanRayQueryCommand prepare_vulkan_ray_query(std::uint64_t handle,
                                                 bool instance_tlas,
                                                 Ndarray *rays,
                                                 Ndarray *hits,
                                                 std::size_t ray_count,
                                                 Ndarray *hit_indices);
  VulkanRayQueryCommand prepare_vulkan_ray_query_storage(
      std::uint64_t handle,
      bool instance_tlas,
      const storage::DenseStorageDescriptor &rays,
      const storage::DenseStorageDescriptor &hits,
      std::size_t ray_count,
      const storage::DenseStorageDescriptor *hit_indices);
  std::size_t execute_vulkan_ray_query(const VulkanRayQueryCommand &command);

  VulkanRayGeometryCommand prepare_vulkan_ray_geometry(
      std::uint64_t handle,
      bool independent_blas,
      const storage::DenseStorageDescriptor &vertices,
      const storage::DenseStorageDescriptor *indices,
      std::size_t vertex_count,
      std::size_t triangle_count);
  std::size_t execute_vulkan_ray_geometry(
      const VulkanRayGeometryCommand &command);

  VulkanTLASTransformCommand prepare_vulkan_tlas_transforms(
      std::uint64_t handle,
      const storage::DenseStorageDescriptor &transforms,
      std::size_t instance_count);
  std::size_t execute_vulkan_tlas_transforms(
      const VulkanTLASTransformCommand &command);

  VulkanTriangleRaySceneMemoryStatistics
  vulkan_triangle_ray_scene_memory_statistics(std::uint64_t handle);

  std::unordered_map<std::string, std::uint64_t>
  debug_vulkan_ray_resource_stats();

  void destroy_vulkan_triangle_ray_scene(std::uint64_t handle);

  std::uint64_t vulkan_aabb_blas_build(
      const storage::DenseStorageDescriptor &bounds,
      std::size_t count,
      std::uint64_t handle,
      bool update);
  std::uint64_t create_vulkan_triangle_blas_resource(
      std::size_t vertex_count,
      std::size_t triangle_count);
  std::uint64_t create_vulkan_triangle_blas_resource_with_opacity(
      std::size_t vertex_count, std::size_t triangle_count, bool opaque);

  std::pair<std::uint64_t, std::array<std::size_t, 3>>
  create_vulkan_triangle_blas_micromap_resource(
      std::size_t vertex_count, std::size_t triangle_count,
      const std::string &data, const std::string &descriptors,
      const std::string &indices, bool indexed);

  std::uint64_t create_vulkan_instance_tlas_resource(
      const std::vector<std::uint64_t> &blas_handles);
  std::uint64_t create_vulkan_instance_tlas_resource_with_sbt(
      const std::vector<std::uint64_t> &blas_handles,
      const std::vector<std::uint32_t> &sbt_record_offsets);

  std::size_t vulkan_instance_tlas_build(
      std::uint64_t handle,
      const std::vector<VulkanRayInstanceInfo> &instances,
      bool update);

  std::size_t vulkan_instance_tlas_query(std::uint64_t handle,
                                         Ndarray *rays,
                                         Ndarray *hits,
                                         std::size_t ray_count,
                                         Ndarray *hit_indices = nullptr);

  VulkanTriangleRaySceneMemoryStatistics
  vulkan_ray_resource_memory_statistics(std::uint64_t handle);

  std::unordered_map<std::string, std::uint64_t>
  vulkan_ray_kernel_resource_properties(std::uint64_t handle);

  void vulkan_bind_ray_kernel_resource(std::uint64_t handle,
                                       ShaderResourceSet *bindings,
                                       int binding,
                                       CommandList *command_list);

  void destroy_vulkan_ray_resource(std::uint64_t handle);

  // Cold native view of the original physical owner. This does not create an
  // AS or grant cross-queue access; GFX admission supplies that separate loan.
  std::shared_ptr<NativeResource> acquire_vulkan_ray_native_resource(
      std::uint64_t handle, bool triangle_scene = false);
  std::shared_ptr<PreparedVulkanRayAccess> prepare_vulkan_ray_access(
      const std::vector<std::shared_ptr<NativeResource>> &roots, bool writes = false);

  bool vulkan_ray_program_available() const;
  std::uint64_t create_vulkan_ray_program(
      const std::vector<VulkanRayProgramShader> &shaders,
      const std::vector<VulkanRayProgramGroup> &groups,
      std::uint32_t recursion_depth,
      bool opacity_micromap);
  void destroy_vulkan_ray_program(std::uint64_t handle);
  void vulkan_clear_ray_programs();
  std::shared_ptr<PreparedVulkanRayLaunch> prepare_vulkan_ray_launch(
      std::uint64_t program, const VulkanRayProgramLaunch &launch);
  void initialize_vulkan_ray_launch(const std::shared_ptr<PreparedVulkanRayLaunch> &launch);
  void execute_vulkan_ray_launch(const std::shared_ptr<PreparedVulkanRayLaunch> &launch);
  void close_vulkan_ray_launch(const std::shared_ptr<PreparedVulkanRayLaunch> &launch);
  std::unordered_map<std::string, std::uint64_t> vulkan_ray_launch_info(
      const std::shared_ptr<PreparedVulkanRayLaunch> &launch);
  std::shared_ptr<gfx::ExternalGraphCommand> vulkan_ray_program_graph_command(
      const std::shared_ptr<PreparedVulkanRayLaunch> &launch);

  // Preparation binds descriptors and registers the lease with the AS owner.
  // Recording retains native buffers and establishes the graphics dependency.
  std::function<void(CommandList *)> prepare_vulkan_ray_graphics_binding(
      std::uint64_t handle,
      ShaderResourceSet *bindings,
      int binding,
      const std::shared_ptr<PreparedResourceLease> &lease,
      std::uint32_t consumer_stages);

  // Shared AS descriptor/lease preparation for graphics and compute-queue RT.
  // A distinct graphics queue relies on the runtime's semaphore dependency;
  // a compute-queue consumer always records the AS-build dependency explicitly.
  std::function<void(CommandList *)> prepare_vulkan_ray_shader_binding(
      std::uint64_t handle,
      ShaderResourceSet *bindings,
      int binding,
      const std::shared_ptr<PreparedResourceLease> &lease,
      std::uint32_t consumer_stages,
      bool graphics_queue);

  void vulkan_clear_ray_scenes();

  std::uint64_t create_vulkan_fft_plan(const std::string &adapter_path,
                                      Ndarray *data,
                                      const std::vector<int> &dimensions,
                                      int batches,
                                      int direction,
                                      bool normalize_inverse);
  std::uint64_t create_vulkan_fft_recipe_plan(
      const std::string &adapter_path,
      Ndarray *data,
      const std::vector<int> &dimensions,
      int batches,
      int direction,
      bool normalize_inverse,
      int batch_tile);
  void vulkan_fft_execute(std::uint64_t handle);
  std::unordered_map<std::string, std::uint64_t>
  vulkan_fft_plan_statistics(std::uint64_t handle);
  void destroy_vulkan_fft_plan(std::uint64_t handle);
  void vulkan_clear_fft_plans();

  std::uint64_t create_vulkan_parallel_sort_plan(
      Ndarray *keys, Ndarray *values,
      const std::vector<std::vector<std::uint32_t>> &shaders);
  void vulkan_parallel_sort_execute(std::uint64_t handle);
  std::unordered_map<std::string, std::uint64_t>
  vulkan_parallel_sort_plan_statistics(std::uint64_t handle);
  void destroy_vulkan_parallel_sort_plan(std::uint64_t handle);
  void vulkan_clear_parallel_sort_plans();
  std::uint64_t create_vulkan_spd_plan(
      Texture *source, Texture *output, const std::vector<std::uint32_t> &shader);
  void vulkan_spd_execute(std::uint64_t handle);
  std::unordered_map<std::string, std::uint64_t>
  vulkan_spd_plan_statistics(std::uint64_t handle);
  void destroy_vulkan_spd_plan(std::uint64_t handle);
  void vulkan_clear_spd_plans();
  std::shared_ptr<gfx::ExternalGraphCommand> vulkan_spd_graph_command(
      std::uint64_t handle, const std::string &source, const std::string &output);
  std::shared_ptr<gfx::ExternalGraphCommand> vulkan_fft_graph_command(
      std::uint64_t handle, const std::string &binding_name);
  std::shared_ptr<gfx::FixedGraphRecording> create_vulkan_graph_recording(
      const std::vector<gfx::GraphRecordingSource> &sources,
      const std::unordered_map<std::string, aot::IValue> &args,
      bool independent_graphics = false,
      const std::vector<std::string> &timing_paths = {});
  // Publish one complete prepared recipe without waiting. An enclosing
  // runtime submission transaction still owns its physical batch boundary.
  void publish_vulkan_graph_commands();
  // Instrumented native recordings attach already-recorded queries to the
  // active completion transaction; ordinary submission never calls this.
  void retain_recorded_gpu_timings(
      const std::vector<std::pair<std::string, StreamGpuTiming>> &timings);

  std::uint64_t create_cuda_cufft_plan_1d(std::size_t length,
                                          std::size_t batch_count,
                                          int transform_kind = 0);

  std::uint64_t create_cuda_cufft_plan_many(
      std::vector<int> dimensions,
      std::vector<int> input_embed,
      int input_stride,
      int input_distance,
      std::vector<int> output_embed,
      int output_stride,
      int output_distance,
      int batch_count,
      int transform_kind,
      bool separable = false);

  std::uint64_t create_cuda_cufft_cross_batch_plan(std::vector<int> dimensions,
                                                   int batch_count);
  std::uint64_t create_cuda_cufft_store_callback_plan(
      std::vector<int> dimensions,
      int batch_count,
      const std::string &lto_ir,
      const std::string &symbol);
  std::uint64_t create_cuda_cufft_plan_many_decomposed(
      std::vector<int> dimensions,
      std::vector<int> input_embed,
      int input_stride,
      int input_distance,
      std::vector<int> output_embed,
      int output_stride,
      int output_distance,
      int batch_count,
      int transform_kind,
      bool separable,
      bool cross_batch,
      const std::string &store_callback_ir = {},
      const std::string &store_callback_symbol = {});

  std::size_t cuda_cufft_execute(std::uint64_t handle,
                                 Ndarray *input,
                                 Ndarray *output,
                                 int direction);

  std::size_t cuda_cufft_execute_c2c(std::uint64_t handle,
                                     Ndarray *input,
                                     Ndarray *output,
                                     int direction);

  bool cuda_cufft_capture_plan_available(std::uint64_t handle);
  std::shared_ptr<void> retain_cuda_cufft_capture_plan(std::uint64_t handle);

  std::size_t cuda_cufft_capture_record(std::uint64_t handle,
                                        Ndarray *input,
                                        Ndarray *output,
                                        int direction,
                                        void *stream);

  std::unordered_map<std::string, std::uint64_t>
  cuda_cufft_plan_memory_statistics(std::uint64_t handle);

  std::unordered_map<std::string, std::uint64_t>
  cuda_cufft_plan_cache_statistics();

  void destroy_cuda_cufft_plan(std::uint64_t handle);

  void cuda_clear_cufft_plans();

  std::size_t cuda_cublas_gemm_f32(Ndarray *a,
                                    Ndarray *b,
                                    Ndarray *output,
                                    std::size_t rows,
                                    std::size_t columns,
                                    std::size_t inner,
                                    float alpha,
                                    float beta);

  void cuda_clear_cublas_gemm();

  std::uint64_t create_cuda_cudss_plan(SparseMatrix *matrix,
                                       int matrix_type,
                                       int matrix_view,
                                       const std::string &adapter_path,
                                       const std::string &runtime_library_path);

  void cuda_cudss_analyze(std::uint64_t handle, SparseMatrix *matrix);

  // Private complete-recipe preparation; leaves the original plan ABI intact.
  std::uint64_t create_cuda_cudss_configured_plan(
      SparseMatrix *matrix,
      int matrix_type,
      int matrix_view,
      const std::string &adapter_path,
      const std::string &runtime_library_path,
      const std::vector<int> &configuration,
      bool graph_owned = false);

  std::shared_ptr<CudaCudssPlan> retain_cuda_cudss_capture_plan(
      std::uint64_t handle);

  CudaCudssPlanSnapshot snapshot_cuda_cudss_solve_seed(std::uint64_t handle,
                                                       SparseMatrix *matrix,
                                                       bool transactional = false);

  std::unordered_map<std::string, std::int64_t> cuda_cudss_plan_configuration(
      std::uint64_t handle);

  void cuda_cudss_factorize(std::uint64_t handle,
                            SparseMatrix *matrix,
                            bool refactorize);

  std::size_t cuda_cudss_solve(std::uint64_t handle,
                               SparseMatrix *matrix,
                               Ndarray *rhs,
                               Ndarray *solution);

  std::size_t cuda_cudss_refactor_solve(std::uint64_t handle,
                                        Ndarray *values,
                                        Ndarray *rhs,
                                        Ndarray *solution);

  std::unordered_map<std::string, std::uint64_t>
  cuda_cudss_plan_statistics(std::uint64_t handle);

  void debug_cuda_cudss_fail_next_refactor_solve(std::uint64_t handle);

  void destroy_cuda_cudss_plan(std::uint64_t handle);

  void cuda_clear_cudss_plans();

  bool cuda_device_transform_available() const;

  bool cuda_toolkit_transform_available() const;

  std::size_t cuda_device_transform_affine_ndarray(Ndarray *src,
                                                   Ndarray *dst,
                                                   int value_type,
                                                   double scale,
                                                   double bias);
  std::size_t cuda_device_transform_affine_member_ndarray(Ndarray *src,
                                                          Ndarray *dst,
                                                          int value_type,
                                                          std::size_t offset,
                                                          std::size_t stride,
                                                          double scale,
                                                          double bias);
  std::size_t cuda_device_transform_affine_strided_ndarray(
      Ndarray *src,
      Ndarray *dst,
      int value_type,
      std::size_t src_offset,
      std::size_t src_stride,
      std::size_t dst_offset,
      std::size_t dst_stride,
      double scale,
      double bias);
  std::size_t cuda_device_transform_affine_packed_strided_ndarray(
      Ndarray *src,
      Ndarray *dst,
      int value_type,
      int lane_count,
      std::size_t src_offset,
      std::size_t src_stride,
      std::size_t dst_offset,
      std::size_t dst_stride,
      double scale,
      double bias);

  std::size_t cuda_device_transform_affine_dense_field(SNode *src,
                                                       SNode *dst,
                                                       int value_type,
                                                       std::size_t n,
                                                       double scale,
                                                       double bias);

  std::size_t cuda_device_zero_dense_field(SNode *dst,
                                           int value_type,
                                           std::size_t n);

  bool cuda_device_add_merge_available() const;

  std::size_t cuda_device_add_merge_ndarray(Ndarray *src,
                                            Ndarray *dst,
                                            int value_type);

  std::size_t cuda_device_add_scaled_ndarray(Ndarray *src,
                                             Ndarray *dst,
                                             int value_type,
                                             double scale);

  std::size_t cuda_device_add_scalar_ndarray_to_ndarray(Ndarray *src,
                                                        Ndarray *dst,
                                                        int value_type,
                                                        double scale);

  std::size_t cuda_device_add_merge_strided_ndarray(
      Ndarray *src,
      Ndarray *dst,
      int value_type,
      std::size_t src_offset,
      std::size_t src_stride,
      std::size_t dst_offset,
      std::size_t dst_stride);

  std::size_t cuda_device_add_merge_dense_field(Ndarray *src,
                                                SNode *dst,
                                                int value_type,
                                                std::size_t n);

  std::size_t cuda_device_add_scaled_dense_field(SNode *src,
                                                 SNode *dst,
                                                 int value_type,
                                                 std::size_t n,
                                                 double scale);

  std::size_t cuda_device_add_scalar_field_to_dense_field(SNode *src,
                                                          SNode *dst,
                                                          int value_type,
                                                          std::size_t n);

  bool cuda_device_indexed_copy_available() const;

  bool cuda_device_indexed_copy_payload_available(std::size_t item_bytes) const;

  std::size_t cuda_device_gather_ndarray(Ndarray *src,
                                         Ndarray *indices,
                                         Ndarray *dst);

  std::size_t cuda_device_gather_strided_ndarray(Ndarray *src,
                                                 Ndarray *indices,
                                                 Ndarray *dst,
                                                 std::size_t item_bytes,
                                                 std::size_t src_offset,
                                                 std::size_t src_stride,
                                                 std::size_t dst_offset,
                                                 std::size_t dst_stride);

  std::size_t cuda_device_gather_dense_field(SNode *src,
                                             Ndarray *indices,
                                             SNode *dst,
                                             int value_type,
                                             std::size_t src_n,
                                             std::size_t dst_n);

  std::size_t cuda_device_gather_dense_field_packed(SNode *src,
                                                    Ndarray *indices,
                                                    SNode *dst,
                                                    int value_type,
                                                    std::size_t src_n,
                                                    std::size_t dst_n,
                                                    int lane_count);

  std::size_t cuda_device_gather_dense_field_packed_indices_field(
      SNode *src,
      SNode *indices,
      SNode *dst,
      int value_type,
      std::size_t src_n,
      std::size_t indices_n,
      std::size_t dst_n,
      int lane_count);

  std::size_t cuda_device_gather_dense_field_indices_field(SNode *src,
                                                           SNode *indices,
                                                           SNode *dst,
                                                           int value_type,
                                                           std::size_t src_n,
                                                           std::size_t indices_n,
                                                           std::size_t dst_n);

  std::size_t cuda_device_gather_add_ndarray(Ndarray *src,
                                             Ndarray *indices,
                                             Ndarray *dst,
                                             int value_type);

  std::size_t cuda_device_gather_add_dense_field(SNode *src,
                                                 Ndarray *indices,
                                                 SNode *dst,
                                                 int value_type,
                                                 std::size_t src_n,
                                                 std::size_t dst_n);

  std::size_t cuda_device_gather_add_dense_field_indices_field(
      SNode *src,
      SNode *indices,
      SNode *dst,
      int value_type,
      std::size_t src_n,
      std::size_t indices_n,
      std::size_t dst_n);

  std::size_t cuda_device_scatter_ndarray(Ndarray *src,
                                          Ndarray *indices,
                                          Ndarray *dst);

  std::size_t cuda_device_scatter_strided_ndarray(Ndarray *src,
                                                  Ndarray *indices,
                                                  Ndarray *dst,
                                                  std::size_t item_bytes,
                                                  std::size_t src_offset,
                                                  std::size_t src_stride,
                                                  std::size_t dst_offset,
                                                  std::size_t dst_stride);

  std::size_t cuda_device_scatter_dense_field(SNode *src,
                                              Ndarray *indices,
                                              SNode *dst,
                                              int value_type,
                                              std::size_t src_n,
                                              std::size_t dst_n);

  std::size_t cuda_device_scatter_dense_field_packed(SNode *src,
                                                     Ndarray *indices,
                                                     SNode *dst,
                                                     int value_type,
                                                     std::size_t src_n,
                                                     std::size_t dst_n,
                                                     int lane_count);

  std::size_t cuda_device_scatter_dense_field_packed_indices_field(
      SNode *src,
      SNode *indices,
      SNode *dst,
      int value_type,
      std::size_t src_n,
      std::size_t indices_n,
      std::size_t dst_n,
      int lane_count);

  std::size_t cuda_device_scatter_dense_field_indices_field(SNode *src,
                                                            SNode *indices,
                                                            SNode *dst,
                                                            int value_type,
                                                            std::size_t src_n,
                                                            std::size_t indices_n,
                                                            std::size_t dst_n);

  bool cuda_device_scatter_add_available() const;

  std::size_t cuda_device_scatter_add_ndarray(Ndarray *src,
                                              Ndarray *indices,
                                              Ndarray *dst,
                                              int value_type);

  std::size_t cuda_device_scatter_add_member_ndarray(Ndarray *src,
                                                     Ndarray *indices,
                                                     Ndarray *dst,
                                                     int value_type,
                                                     std::size_t offset,
                                                     std::size_t stride);

  std::size_t cuda_device_scatter_add_strided_ndarray(
      Ndarray *src,
      Ndarray *indices,
      Ndarray *dst,
      int value_type,
      std::size_t src_offset,
      std::size_t src_stride,
      std::size_t dst_offset,
      std::size_t dst_stride);

  std::size_t cuda_device_scatter_add_dense_field(SNode *src,
                                                  Ndarray *indices,
                                                  SNode *dst,
                                                  int value_type,
                                                  std::size_t src_n,
                                                  std::size_t dst_n);

  std::size_t cuda_device_scatter_add_dense_field_indices_field(
      SNode *src,
      SNode *indices,
      SNode *dst,
      int value_type,
      std::size_t src_n,
      std::size_t indices_n,
      std::size_t dst_n);

  bool cuda_device_bucket_builder_available() const;

  std::size_t cuda_device_bucket_builder_i32_ndarray(Ndarray *keys,
                                                     Ndarray *values,
                                                     Ndarray *offsets,
                                                     Ndarray *output,
                                                     Ndarray *cursor);

  std::size_t cuda_device_bucket_builder_ndarray(Ndarray *keys,
                                                 Ndarray *values,
                                                 Ndarray *offsets,
                                                 Ndarray *output,
                                                 Ndarray *cursor,
                                                 int value_type);

  std::size_t cuda_device_bucket_builder_dense_field(SNode *keys,
                                                     SNode *values,
                                                     SNode *offsets,
                                                     SNode *output,
                                                     Ndarray *cursor,
                                                     int value_type,
                                                     std::size_t n,
                                                     std::size_t num_bins);

  bool cuda_device_grouped_reduce_available() const;

  std::size_t cuda_device_grouped_reduce_atomic_ndarray(Ndarray *keys,
                                                        Ndarray *values,
                                                        Ndarray *output,
                                                        int value_type,
                                                        int op);

  std::size_t cuda_device_grouped_reduce_atomic_dense_field(
      SNode *keys,
      SNode *values,
      SNode *output,
      int value_type,
      std::size_t n,
      std::size_t num_groups,
      int op);

  std::size_t cuda_device_grouped_reduce_atomic_member_ndarray(
      Ndarray *keys,
      Ndarray *values,
      Ndarray *output,
      int value_type,
      std::size_t offset,
      std::size_t stride,
      int op);

  std::size_t cuda_device_grouped_reduce_atomic_strided_ndarray(
      Ndarray *keys,
      Ndarray *values,
      Ndarray *output,
      int value_type,
      std::size_t values_offset,
      std::size_t values_stride,
      std::size_t output_offset,
      std::size_t output_stride,
      int op);

  std::size_t cuda_device_grouped_reduce_atomic_strided_keys_ndarray(
      Ndarray *keys,
      Ndarray *values,
      Ndarray *output,
      int value_type,
      std::size_t keys_offset,
      std::size_t keys_stride,
      std::size_t values_offset,
      std::size_t values_stride,
      std::size_t output_offset,
      std::size_t output_stride,
      int op);

  std::size_t cuda_device_grouped_reduce_i32_atomic_ndarray(Ndarray *keys,
                                                            Ndarray *values,
                                                            Ndarray *output,
                                                            int op);

  std::size_t cuda_device_grouped_reduce_i32_ndarray(Ndarray *keys,
                                                     Ndarray *values,
                                                     Ndarray *output,
                                                     Ndarray *offsets,
                                                     Ndarray *scratch,
                                                     Ndarray *cursor,
                                                     int op);

  std::size_t cuda_device_grouped_reduce_ndarray(Ndarray *keys,
                                                 Ndarray *values,
                                                 Ndarray *output,
                                                 Ndarray *offsets,
                                                 Ndarray *scratch,
                                                 Ndarray *cursor,
                                                 int value_type,
                                                 int op);

  std::size_t cuda_device_grouped_reduce_segmented_strided_keys_ndarray(
      Ndarray *keys,
      Ndarray *values,
      Ndarray *output,
      Ndarray *offsets,
      Ndarray *scratch,
      Ndarray *cursor,
      int value_type,
      std::size_t keys_offset,
      std::size_t keys_stride,
      std::size_t values_offset,
      std::size_t values_stride,
      std::size_t output_offset,
      std::size_t output_stride,
      int op);

  bool cuda_sparse_assembly_available() const;

  CudaSparseAssemblyDispatchInfo cuda_sparse_assemble_csr(
      Ndarray *packed_triplets,
      Ndarray *triplet_rows,
      Ndarray *triplet_columns,
      Ndarray *triplet_values,
      Ndarray *sorted_keys,
      Ndarray *sorted_values,
      Ndarray *segment_ids,
      Ndarray *unique_keys,
      Ndarray *segment_offsets,
      Ndarray *unique_values,
      Ndarray *row_offsets,
      Ndarray *column_indices,
      Ndarray *active_count,
      Ndarray *control,
      std::size_t capacity,
      std::size_t rows,
      std::size_t cols);

  bool cuda_device_radix_sort_available() const;

  std::size_t cuda_device_radix_sort_ndarray(Ndarray *keys,
                                             Ndarray *values,
                                             int key_type,
                                             int value_type,
                                             int nan_policy);

  std::size_t cuda_device_radix_sort_dense_field(SNode *keys,
                                                 SNode *values,
                                                 int key_type,
                                                 int value_type,
                                                 std::size_t n,
                                                 int nan_policy);

  void cuda_device_radix_sort_clear_workspace();

  std::size_t cuda_device_radix_sort_workspace_bytes() const;

  bool cuda_cub_radix_sort_available() const;

  std::size_t cuda_cub_radix_sort_ndarray(Ndarray *keys,
                                          Ndarray *values,
                                          int key_type,
                                          int value_type,
                                          int mode,
                                          int nan_policy);

  std::size_t cuda_cub_radix_sort_dense_field(SNode *keys,
                                              SNode *values,
                                              int key_type,
                                              int value_type,
                                              std::size_t n,
                                              int mode,
                                              int nan_policy);

  void cuda_cub_radix_sort_clear_workspace();

  std::size_t cuda_cub_radix_sort_workspace_bytes() const;

  bool cpu_stable_sort_available() const;

  std::size_t cpu_stable_sort_ndarray(Ndarray *keys,
                                      Ndarray *values,
                                      int key_type,
                                      int value_type,
                                      bool descending,
                                      int nan_policy);

  std::size_t cpu_stable_sort_dense_field(SNode *keys,
                                          SNode *values,
                                          int key_type,
                                          int value_type,
                                          std::size_t n,
                                          bool descending,
                                          int nan_policy);

  bool cuda_device_scan_available() const;

  std::size_t cuda_device_inclusive_scan_ndarray(Ndarray *data,
                                                  int value_type);

  std::size_t cuda_device_inclusive_reverse_scan_ndarray(Ndarray *data,
                                                          int value_type);

  std::size_t cuda_device_inclusive_scan_member_ndarray(
      Ndarray *data,
      int value_type,
      std::size_t offset,
      std::size_t stride);

  std::size_t cuda_device_inclusive_reverse_scan_member_ndarray(
      Ndarray *data,
      int value_type,
      std::size_t offset,
      std::size_t stride);

  std::size_t cuda_device_inclusive_scan_dense_field(SNode *data,
                                                      int value_type,
                                                      std::size_t n);

  std::size_t cuda_device_inclusive_reverse_scan_dense_field(
      SNode *data,
      int value_type,
      std::size_t n);

  std::size_t cuda_device_inclusive_scan_dense_field_packed(
      SNode *data,
      int value_type,
      std::size_t n,
      int lane_count);

  std::size_t cuda_device_inclusive_reverse_scan_dense_field_packed(
      SNode *data,
      int value_type,
      std::size_t n,
      int lane_count);

  void cuda_device_scan_clear_workspace();

  std::size_t cuda_device_scan_workspace_bytes() const;

  bool cuda_cub_scan_available() const;

  std::size_t cuda_cub_inclusive_scan_ndarray(Ndarray *data, int value_type);

  std::size_t cuda_cub_inclusive_reverse_scan_ndarray(Ndarray *data,
                                                      int value_type);

  std::size_t cuda_cub_inclusive_scan_member_ndarray(Ndarray *data,
                                                     int value_type,
                                                     std::size_t offset,
                                                     std::size_t stride);

  std::size_t cuda_cub_inclusive_reverse_scan_member_ndarray(
      Ndarray *data,
      int value_type,
      std::size_t offset,
      std::size_t stride);

  std::size_t cuda_cub_inclusive_scan_dense_field(SNode *data,
                                                  int value_type,
                                                  std::size_t n);

  std::size_t cuda_cub_inclusive_reverse_scan_dense_field(SNode *data,
                                                          int value_type,
                                                          std::size_t n);

  std::size_t cuda_cub_inclusive_scan_dense_field_packed(SNode *data,
                                                         int value_type,
                                                         std::size_t n,
                                                         int lane_count);

  std::size_t cuda_cub_inclusive_reverse_scan_dense_field_packed(
      SNode *data,
      int value_type,
      std::size_t n,
      int lane_count);

  void cuda_cub_scan_clear_workspace();

  std::size_t cuda_cub_scan_workspace_bytes() const;

  bool cuda_device_compact_available() const;

  std::size_t cuda_device_compact_ndarray(Ndarray *values,
                                          Ndarray *flags,
                                          Ndarray *output,
                                          Ndarray *count,
                                          int value_type);

  std::size_t cuda_device_compact_dense_field(SNode *values,
                                              SNode *flags,
                                              SNode *output,
                                              SNode *count,
                                              int value_type,
                                              std::size_t n);

  void cuda_device_compact_clear_workspace();

  std::size_t cuda_device_compact_workspace_bytes() const;

  bool cuda_cub_select_available() const;

  std::size_t cuda_cub_select_ndarray(Ndarray *values,
                                      Ndarray *flags,
                                      Ndarray *output,
                                      Ndarray *count,
                                      int value_type);

  std::size_t cuda_cub_select_dense_field(SNode *values,
                                          SNode *flags,
                                          SNode *output,
                                          SNode *count,
                                          int value_type,
                                          std::size_t n);

  std::size_t cuda_cub_select_i32_ndarray(Ndarray *values,
                                          Ndarray *flags,
                                          Ndarray *output,
                                          Ndarray *count);

  void cuda_cub_select_clear_workspace();

  std::size_t cuda_cub_select_workspace_bytes() const;

  bool cuda_device_histogram_available() const;

  std::size_t cuda_device_histogram_ndarray(Ndarray *values,
                                             Ndarray *bins,
                                             int value_type,
                                             int bin_type);

  std::size_t cuda_device_histogram_dense_field(SNode *values,
                                                 SNode *bins,
                                                 int value_type,
                                                 int bin_type,
                                                 std::size_t n,
                                                 std::size_t num_bins);

  void cuda_device_histogram_clear_workspace();

  std::size_t cuda_device_histogram_workspace_bytes() const;

  bool cuda_cub_histogram_available() const;

  std::size_t cuda_cub_histogram_ndarray(Ndarray *values,
                                         Ndarray *bins,
                                         int value_type,
                                         int bin_type);

  std::size_t cuda_cub_histogram_i32_ndarray(Ndarray *values, Ndarray *bins);

  std::size_t cuda_cub_histogram_dense_field(SNode *values,
                                             SNode *bins,
                                             int value_type,
                                             int bin_type,
                                             std::size_t n,
                                             std::size_t num_bins);

  void cuda_cub_histogram_clear_workspace();

  std::size_t cuda_cub_histogram_workspace_bytes() const;

  bool cuda_device_reduce_available() const;

  std::size_t cuda_device_reduce_ndarray(Ndarray *values,
                                          Ndarray *output,
                                          int value_type,
                                          int op);

  std::size_t cuda_device_reduce_member_ndarray(Ndarray *values,
                                                 Ndarray *output,
                                                 int value_type,
                                                 std::size_t offset,
                                                 std::size_t stride,
                                                 int op);

  std::size_t cuda_device_reduce_strided_ndarray(
      Ndarray *values,
      Ndarray *output,
      int value_type,
      std::size_t values_offset,
      std::size_t values_stride,
      std::size_t output_offset,
      std::size_t output_stride,
      int op);

  std::size_t cuda_device_reduce_dense_field(SNode *values,
                                              SNode *output,
                                              int value_type,
                                              std::size_t n,
                                              int op);

  std::size_t cuda_device_reduce_dense_field_packed(SNode *values,
                                                     SNode *output,
                                                     int value_type,
                                                     std::size_t n,
                                                     int lane_count,
                                                     int op);

  void cuda_device_reduce_clear_workspace();

  std::size_t cuda_device_reduce_workspace_bytes() const;

  bool cuda_cub_reduce_available() const;

  std::size_t cuda_cub_reduce_ndarray(Ndarray *values,
                                       Ndarray *output,
                                       int value_type,
                                       int op);

  std::size_t cuda_cub_reduce_member_ndarray(Ndarray *values,
                                             Ndarray *output,
                                             int value_type,
                                             std::size_t offset,
                                             std::size_t stride,
                                             int op);

  std::size_t cuda_cub_reduce_strided_ndarray(Ndarray *values,
                                              Ndarray *output,
                                              int value_type,
                                              std::size_t values_offset,
                                              std::size_t values_stride,
                                              std::size_t output_offset,
                                              std::size_t output_stride,
                                              int op);

  std::size_t cuda_cub_reduce_dense_field(SNode *values,
                                          SNode *output,
                                          int value_type,
                                          std::size_t n,
                                          int op);

  std::size_t cuda_cub_reduce_dense_field_packed(SNode *values,
                                                 SNode *output,
                                                 int value_type,
                                                 std::size_t n,
                                                 int lane_count,
                                                 int op);

  void cuda_cub_reduce_clear_workspace();

  std::size_t cuda_cub_reduce_workspace_bytes() const;

  bool cuda_device_check_count_available() const;

  std::size_t cuda_device_check_count_ndarray(Ndarray *values,
                                           Ndarray *output,
                                           int value_type,
                                           int check_op,
                                           int lower,
                                           int upper);

  std::size_t cuda_device_check_count_strided_ndarray(Ndarray *values,
                                                   Ndarray *output,
                                                   int value_type,
                                                   std::size_t offset,
                                                   std::size_t stride,
                                                   int check_op,
                                                   int lower,
                                                   int upper);

  std::size_t cuda_device_check_count_dense_field(SNode *values,
                                               Ndarray *output,
                                               int value_type,
                                               std::size_t n,
                                               int check_op,
                                               int lower,
                                               int upper);

  void cuda_device_check_count_clear_workspace();

  std::size_t cuda_device_check_count_workspace_bytes() const;

  bool cuda_device_metric_reduce_available() const;

  bool cuda_device_metric_reduce_value_type_available(int value_type) const;

  std::size_t cuda_device_metric_reduce_ndarray(Ndarray *values,
                                             Ndarray *other,
                                             Ndarray *output,
                                             int value_type,
                                             int metric_op);

  std::size_t cuda_device_metric_reduce_strided_ndarray(
      Ndarray *values,
      Ndarray *other,
      Ndarray *output,
      int value_type,
      std::size_t values_offset,
      std::size_t values_stride,
      std::size_t other_offset,
      std::size_t other_stride,
      int metric_op);

  std::size_t cuda_device_metric_reduce_dense_field(SNode *values,
                                                 SNode *other,
                                                 Ndarray *output,
                                                 int value_type,
                                                 std::size_t n,
                                                 int metric_op);

  std::size_t cuda_device_metric_reduce_dense_field_strided_ndarray(
      SNode *field,
      Ndarray *array,
      Ndarray *output,
      int value_type,
      std::size_t n,
      std::size_t array_offset,
      std::size_t array_stride,
      bool field_is_values,
      int metric_op);

  void cuda_device_metric_reduce_clear_workspace();

  std::size_t cuda_device_metric_reduce_workspace_bytes() const;

  bool cuda_cub_check_count_available() const;

  std::size_t cuda_cub_check_count_ndarray(Ndarray *values,
                                           Ndarray *output,
                                           int value_type,
                                           int check_op,
                                           int lower,
                                           int upper);

  std::size_t cuda_cub_check_count_strided_ndarray(Ndarray *values,
                                                   Ndarray *output,
                                                   int value_type,
                                                   std::size_t offset,
                                                   std::size_t stride,
                                                   int check_op,
                                                   int lower,
                                                   int upper);

  std::size_t cuda_cub_check_count_dense_field(SNode *values,
                                               Ndarray *output,
                                               int value_type,
                                               std::size_t n,
                                               int check_op,
                                               int lower,
                                               int upper);

  void cuda_cub_check_count_clear_workspace();

  std::size_t cuda_cub_check_count_workspace_bytes() const;

  bool cuda_cub_metric_reduce_available() const;

  bool cuda_cub_metric_reduce_value_type_available(int value_type) const;

  std::size_t cuda_cub_metric_reduce_ndarray(Ndarray *values,
                                             Ndarray *other,
                                             Ndarray *output,
                                             int value_type,
                                             int metric_op);

  std::size_t cuda_cub_metric_reduce_strided_ndarray(
      Ndarray *values,
      Ndarray *other,
      Ndarray *output,
      int value_type,
      std::size_t values_offset,
      std::size_t values_stride,
      std::size_t other_offset,
      std::size_t other_stride,
      int metric_op);

  std::size_t cuda_cub_metric_reduce_dense_field(SNode *values,
                                                 SNode *other,
                                                 Ndarray *output,
                                                 int value_type,
                                                 std::size_t n,
                                                 int metric_op);

  std::size_t cuda_cub_metric_reduce_dense_field_strided_ndarray(
      SNode *field,
      Ndarray *array,
      Ndarray *output,
      int value_type,
      std::size_t n,
      std::size_t array_offset,
      std::size_t array_stride,
      bool field_is_values,
      int metric_op);

  void cuda_cub_metric_reduce_clear_workspace();

  std::size_t cuda_cub_metric_reduce_workspace_bytes() const;

  bool cpu_scan_available() const;

  std::size_t cpu_inclusive_scan_ndarray(Ndarray *data, int value_type);

  std::size_t cpu_inclusive_reverse_scan_ndarray(Ndarray *data,
                                                 int value_type);

  std::size_t cpu_inclusive_scan_member_ndarray(Ndarray *data,
                                                int value_type,
                                                std::size_t offset,
                                                std::size_t stride);

  std::size_t cpu_inclusive_reverse_scan_member_ndarray(Ndarray *data,
                                                        int value_type,
                                                        std::size_t offset,
                                                        std::size_t stride);

  std::size_t cpu_inclusive_scan_dense_field(SNode *data,
                                             int value_type,
                                             std::size_t n);

  std::size_t cpu_inclusive_reverse_scan_dense_field(SNode *data,
                                                     int value_type,
                                                     std::size_t n);

  std::size_t cpu_inclusive_scan_dense_field_packed(SNode *data,
                                                    int value_type,
                                                    std::size_t n,
                                                    int lane_count);

  std::size_t cpu_inclusive_reverse_scan_dense_field_packed(SNode *data,
                                                            int value_type,
                                                            std::size_t n,
                                                            int lane_count);

  std::size_t cpu_scan_workspace_bytes() const;

  bool cpu_compact_available() const;

  void fill_dense_field(SNode *dst,
                        int value_type,
                        uint64_t value_bits,
                        std::size_t n);

  void fill_dense_field_packed(SNode *dst,
                               int value_type,
                               uint64_t value_bits,
                               std::size_t n,
                               int lane_count);

  std::size_t transform_affine_dense_field_packed(SNode *src,
                                                  SNode *dst,
                                                  int value_type,
                                                  std::size_t n,
                                                  int lane_count,
                                                  double scale,
                                                  double bias);

  void copy_dense_field(SNode *dst,
                        SNode *src,
                        int value_type,
                        std::size_t n);

  void copy_dense_field_packed(SNode *dst,
                               SNode *src,
                               int value_type,
                               std::size_t n,
                               int lane_count);

  void copy_dense_field_to_ndarray(Ndarray *dst,
                                   SNode *src,
                                   int value_type,
                                   std::size_t n,
                                   int lane_count);

  void copy_ndarray_to_dense_field(SNode *dst,
                                   Ndarray *src,
                                   int value_type,
                                   std::size_t n,
                                   int lane_count);

  void copy_dense_field_from_host(SNode *dst,
                                  std::uintptr_t src,
                                  std::size_t src_bytes,
                                  int value_type,
                                  std::size_t n);

  void copy_dense_field_packed_from_host(SNode *dst,
                                         std::uintptr_t src,
                                         std::size_t src_bytes,
                                         int value_type,
                                         std::size_t n,
                                         int lane_count);

  void copy_dense_field_to_host(SNode *src,
                                std::uintptr_t dst,
                                std::size_t dst_bytes,
                                int value_type,
                                std::size_t n);

  bool try_copy_dense_field_planes_to_host(const std::vector<SNode *> &planes,
                                           std::uintptr_t dst,
                                           std::size_t dst_bytes,
                                           std::size_t n);

  void copy_dense_field_packed_to_host(SNode *src,
                                       std::uintptr_t dst,
                                       std::size_t dst_bytes,
                                       int value_type,
                                       std::size_t n,
                                       int lane_count);

  std::size_t add_merge_dense_field_packed(SNode *src,
                                           SNode *dst,
                                           int value_type,
                                           std::size_t n,
                                           int lane_count);

  std::size_t scatter_add_dense_field_packed(SNode *src,
                                             Ndarray *indices,
                                             SNode *dst,
                                             int value_type,
                                             std::size_t src_n,
                                             std::size_t dst_n,
                                             int lane_count);

  std::size_t scatter_add_dense_field_packed_indices_field(
      SNode *src,
      SNode *indices,
      SNode *dst,
      int value_type,
      std::size_t src_n,
      std::size_t indices_n,
      std::size_t dst_n,
      int lane_count);

  std::size_t cpu_compact_ndarray(Ndarray *values,
                                  Ndarray *flags,
                                  Ndarray *output,
                                  Ndarray *count,
                                  int value_type);

  std::size_t cpu_compact_dense_field(SNode *values,
                                      SNode *flags,
                                      SNode *output,
                                      SNode *count,
                                      int value_type,
                                      std::size_t n);

  std::size_t cpu_compact_i32_ndarray(Ndarray *values,
                                      Ndarray *flags,
                                      Ndarray *output,
                                      Ndarray *count);

  std::size_t cpu_compact_workspace_bytes() const;

  bool cpu_histogram_available() const;

  std::size_t cpu_histogram_ndarray(Ndarray *values,
                                    Ndarray *bins,
                                    int value_type,
                                    int bin_type);

  std::size_t cpu_histogram_i32_ndarray(Ndarray *values, Ndarray *bins);

  std::size_t cpu_histogram_dense_field(SNode *values,
                                        SNode *bins,
                                        int value_type,
                                        int bin_type,
                                        std::size_t n,
                                        std::size_t num_bins);

  std::size_t cpu_histogram_workspace_bytes() const;

  bool cpu_reduce_available() const;

  std::size_t cpu_reduce_ndarray(Ndarray *values,
                                 Ndarray *output,
                                 int value_type,
                                 int op);

  std::size_t cpu_reduce_member_ndarray(Ndarray *values,
                                        Ndarray *output,
                                        int value_type,
                                        std::size_t offset,
                                        std::size_t stride,
                                        int op);

  std::size_t cpu_reduce_strided_ndarray(Ndarray *values,
                                         Ndarray *output,
                                         int value_type,
                                         std::size_t values_offset,
                                         std::size_t values_stride,
                                         std::size_t output_offset,
                                         std::size_t output_stride,
                                         int op);

  std::size_t cpu_reduce_dense_field(SNode *values,
                                     SNode *output,
                                     int value_type,
                                     std::size_t n,
                                     int op);

  std::size_t cpu_reduce_dense_field_packed(SNode *values,
                                            SNode *output,
                                            int value_type,
                                            std::size_t n,
                                            int lane_count,
                                            int op);

  std::size_t cpu_reduce_workspace_bytes() const;

  bool cpu_check_count_available() const;

  std::size_t cpu_check_count_ndarray(Ndarray *values,
                                      Ndarray *output,
                                      int value_type,
                                      int check_op,
                                      int lower,
                                      int upper);

  std::size_t cpu_check_count_strided_ndarray(Ndarray *values,
                                              Ndarray *output,
                                              int value_type,
                                              std::size_t offset,
                                              std::size_t stride,
                                              int check_op,
                                              int lower,
                                              int upper);

  std::size_t cpu_check_count_dense_field(SNode *values,
                                          Ndarray *output,
                                          int value_type,
                                          std::size_t n,
                                          int check_op,
                                          int lower,
                                          int upper);

  std::size_t cpu_check_count_workspace_bytes() const;

  bool cpu_metric_reduce_available() const;

  bool cpu_metric_reduce_value_type_available(int value_type) const;

  std::size_t cpu_metric_reduce_ndarray(Ndarray *values,
                                        Ndarray *other,
                                        Ndarray *output,
                                        int value_type,
                                        int metric_op);

  std::size_t cpu_metric_reduce_strided_ndarray(Ndarray *values,
                                                Ndarray *other,
                                                Ndarray *output,
                                                int value_type,
                                                std::size_t values_offset,
                                                std::size_t values_stride,
                                                std::size_t other_offset,
                                                std::size_t other_stride,
                                                int metric_op);

  std::size_t cpu_metric_reduce_dense_field(SNode *values,
                                            SNode *other,
                                            Ndarray *output,
                                            int value_type,
                                            std::size_t n,
                                            int metric_op);

  std::size_t cpu_metric_reduce_dense_field_strided_ndarray(
      SNode *field,
      Ndarray *array,
      Ndarray *output,
      int value_type,
      std::size_t n,
      std::size_t array_offset,
      std::size_t array_stride,
      bool field_is_values,
      int metric_op);

  std::size_t cpu_metric_reduce_workspace_bytes() const;

  bool cpu_transform_available() const;

  std::size_t cpu_transform_affine_ndarray(Ndarray *src,
                                           Ndarray *dst,
                                           int value_type,
                                           double scale,
                                           double bias);
  std::size_t cpu_transform_affine_member_ndarray(Ndarray *src,
                                                  Ndarray *dst,
                                                  int value_type,
                                                  std::size_t offset,
                                                  std::size_t stride,
                                                  double scale,
                                                  double bias);
  std::size_t cpu_transform_affine_strided_ndarray(Ndarray *src,
                                                   Ndarray *dst,
                                                   int value_type,
                                                   std::size_t src_offset,
                                                   std::size_t src_stride,
                                                   std::size_t dst_offset,
                                                   std::size_t dst_stride,
                                                   double scale,
                                                   double bias);
  std::size_t cpu_transform_affine_packed_strided_ndarray(
      Ndarray *src,
      Ndarray *dst,
      int value_type,
      int lane_count,
      std::size_t src_offset,
      std::size_t src_stride,
      std::size_t dst_offset,
      std::size_t dst_stride,
      double scale,
      double bias);

  std::size_t cpu_transform_affine_dense_field(SNode *src,
                                               SNode *dst,
                                               int value_type,
                                               std::size_t n,
                                               double scale,
                                               double bias);

  std::size_t cpu_transform_workspace_bytes() const;

  bool cpu_add_merge_available() const;

  std::size_t cpu_add_merge_ndarray(Ndarray *src,
                                    Ndarray *dst,
                                    int value_type);

  std::size_t cpu_add_scaled_ndarray(Ndarray *src,
                                     Ndarray *dst,
                                     int value_type,
                                     double scale);

  std::size_t cpu_add_scalar_ndarray_to_ndarray(Ndarray *src,
                                                Ndarray *dst,
                                                int value_type,
                                                double scale);

  std::size_t cpu_add_merge_strided_ndarray(Ndarray *src,
                                            Ndarray *dst,
                                            int value_type,
                                            std::size_t src_offset,
                                            std::size_t src_stride,
                                            std::size_t dst_offset,
                                            std::size_t dst_stride);

  std::size_t cpu_add_merge_dense_field(Ndarray *src,
                                        SNode *dst,
                                        int value_type,
                                        std::size_t n);

  std::size_t cpu_add_scaled_dense_field(SNode *src,
                                         SNode *dst,
                                         int value_type,
                                         std::size_t n,
                                         double scale);

  std::size_t cpu_add_scalar_field_to_dense_field(SNode *src,
                                                  SNode *dst,
                                                  int value_type,
                                                  std::size_t n);

  bool cpu_indexed_copy_available() const;

  std::size_t cpu_gather_ndarray(Ndarray *src, Ndarray *indices, Ndarray *dst);

  std::size_t cpu_gather_strided_ndarray(Ndarray *src,
                                         Ndarray *indices,
                                         Ndarray *dst,
                                         std::size_t item_bytes,
                                         std::size_t src_offset,
                                         std::size_t src_stride,
                                         std::size_t dst_offset,
                                         std::size_t dst_stride);

  std::size_t cpu_gather_dense_field(SNode *src,
                                     Ndarray *indices,
                                     SNode *dst,
                                     int value_type,
                                     std::size_t src_n,
                                     std::size_t dst_n);

  std::size_t cpu_gather_dense_field_packed(SNode *src,
                                            Ndarray *indices,
                                            SNode *dst,
                                            int value_type,
                                            std::size_t src_n,
                                            std::size_t dst_n,
                                            int lane_count);

  std::size_t cpu_gather_dense_field_packed_indices_field(
      SNode *src,
      SNode *indices,
      SNode *dst,
      int value_type,
      std::size_t src_n,
      std::size_t indices_n,
      std::size_t dst_n,
      int lane_count);

  std::size_t cpu_gather_dense_field_indices_field(SNode *src,
                                                   SNode *indices,
                                                   SNode *dst,
                                                   int value_type,
                                                   std::size_t src_n,
                                                   std::size_t indices_n,
                                                   std::size_t dst_n);

  std::size_t cpu_gather_add_ndarray(Ndarray *src,
                                     Ndarray *indices,
                                     Ndarray *dst,
                                     int value_type);

  std::size_t cpu_gather_add_dense_field(SNode *src,
                                         Ndarray *indices,
                                         SNode *dst,
                                         int value_type,
                                         std::size_t src_n,
                                         std::size_t dst_n);

  std::size_t cpu_gather_add_dense_field_indices_field(SNode *src,
                                                       SNode *indices,
                                                       SNode *dst,
                                                       int value_type,
                                                       std::size_t src_n,
                                                       std::size_t indices_n,
                                                       std::size_t dst_n);

  std::size_t cpu_scatter_ndarray(Ndarray *src, Ndarray *indices, Ndarray *dst);

  std::size_t cpu_scatter_strided_ndarray(Ndarray *src,
                                          Ndarray *indices,
                                          Ndarray *dst,
                                          std::size_t item_bytes,
                                          std::size_t src_offset,
                                          std::size_t src_stride,
                                          std::size_t dst_offset,
                                          std::size_t dst_stride);

  std::size_t cpu_scatter_dense_field(SNode *src,
                                      Ndarray *indices,
                                      SNode *dst,
                                      int value_type,
                                      std::size_t src_n,
                                      std::size_t dst_n);

  std::size_t cpu_scatter_dense_field_packed(SNode *src,
                                             Ndarray *indices,
                                             SNode *dst,
                                             int value_type,
                                             std::size_t src_n,
                                             std::size_t dst_n,
                                             int lane_count);

  std::size_t cpu_scatter_dense_field_packed_indices_field(
      SNode *src,
      SNode *indices,
      SNode *dst,
      int value_type,
      std::size_t src_n,
      std::size_t indices_n,
      std::size_t dst_n,
      int lane_count);

  std::size_t cpu_scatter_dense_field_indices_field(SNode *src,
                                                    SNode *indices,
                                                    SNode *dst,
                                                    int value_type,
                                                    std::size_t src_n,
                                                    std::size_t indices_n,
                                                    std::size_t dst_n);

  std::size_t cpu_indexed_copy_workspace_bytes() const;

  bool cpu_scatter_add_available() const;

  std::size_t cpu_scatter_add_ndarray(Ndarray *src,
                                      Ndarray *indices,
                                      Ndarray *dst,
                                      int value_type);

  std::size_t cpu_scatter_add_member_ndarray(Ndarray *src,
                                             Ndarray *indices,
                                             Ndarray *dst,
                                             int value_type,
                                             std::size_t offset,
                                             std::size_t stride);

  std::size_t cpu_scatter_add_strided_ndarray(Ndarray *src,
                                              Ndarray *indices,
                                              Ndarray *dst,
                                              int value_type,
                                              std::size_t src_offset,
                                              std::size_t src_stride,
                                              std::size_t dst_offset,
                                              std::size_t dst_stride);

  std::size_t cpu_scatter_add_dense_field(SNode *src,
                                          Ndarray *indices,
                                          SNode *dst,
                                          int value_type,
                                          std::size_t src_n,
                                          std::size_t dst_n);

  std::size_t cpu_scatter_add_dense_field_indices_field(
      SNode *src,
      SNode *indices,
      SNode *dst,
      int value_type,
      std::size_t src_n,
      std::size_t indices_n,
      std::size_t dst_n);

  std::size_t cpu_scatter_add_workspace_bytes() const;

  void cpu_scatter_add_clear_workspace();

  bool cpu_bucket_builder_available() const;

  std::size_t cpu_bucket_builder_i32_ndarray(Ndarray *keys,
                                             Ndarray *values,
                                             Ndarray *offsets,
                                             Ndarray *output);

  std::size_t cpu_bucket_builder_ndarray(Ndarray *keys,
                                         Ndarray *values,
                                         Ndarray *offsets,
                                         Ndarray *output,
                                         int value_type);

  std::size_t cpu_bucket_builder_dense_field(SNode *keys,
                                             SNode *values,
                                             SNode *offsets,
                                             SNode *output,
                                             int value_type,
                                             std::size_t n,
                                             std::size_t num_bins);

  std::size_t cpu_bucket_builder_workspace_bytes() const;

  bool cpu_grouped_reduce_available() const;

  std::size_t cpu_grouped_reduce_ndarray(Ndarray *keys,
                                         Ndarray *values,
                                         Ndarray *output,
                                         int value_type,
                                         int op);

  std::size_t cpu_grouped_reduce_dense_field(SNode *keys,
                                             SNode *values,
                                             SNode *output,
                                             int value_type,
                                             std::size_t n,
                                             std::size_t num_groups,
                                             int op);

  std::size_t cpu_grouped_reduce_member_ndarray(Ndarray *keys,
                                                Ndarray *values,
                                                Ndarray *output,
                                                int value_type,
                                                std::size_t offset,
                                                std::size_t stride,
                                                int op);

  std::size_t cpu_grouped_reduce_strided_ndarray(Ndarray *keys,
                                                 Ndarray *values,
                                                 Ndarray *output,
                                                 int value_type,
                                                 std::size_t values_offset,
                                                 std::size_t values_stride,
                                                 std::size_t output_offset,
                                                 std::size_t output_stride,
                                                 int op);

  std::size_t cpu_grouped_reduce_strided_keys_ndarray(
      Ndarray *keys,
      Ndarray *values,
      Ndarray *output,
      int value_type,
      std::size_t keys_offset,
      std::size_t keys_stride,
      std::size_t values_offset,
      std::size_t values_stride,
      std::size_t output_offset,
      std::size_t output_stride,
      int op);

  std::size_t cpu_grouped_reduce_i32_ndarray(Ndarray *keys,
                                             Ndarray *values,
                                             Ndarray *output,
                                             int op);

  std::size_t cpu_grouped_reduce_workspace_bytes() const;

  void cpu_grouped_reduce_clear_workspace();

  bool vulkan_radix_sort_available() const;

  std::size_t vulkan_radix_sort_u32_ndarray(Ndarray *keys,
                                            Ndarray *values,
                                            int key_type,
                                            int value_type,
                                            std::size_t key_offset = 0,
                                            std::size_t value_offset = 0,
                                            int begin_bit = 0, int end_bit = -1);

  std::size_t vulkan_radix_sort_u32_dense_field(SNode *keys,
                                                SNode *values,
                                                int key_type,
                                                int value_type,
                                                std::size_t n);

  void vulkan_radix_sort_clear_workspace();

  std::size_t vulkan_radix_sort_workspace_bytes() const;

  void vulkan_radix_sort_cpu_profile_clear();

  std::string vulkan_radix_sort_cpu_profile_report() const;

  bool vulkan_scan_available() const;

  bool vulkan_scan_value_type_available(int value_type) const;

  std::size_t vulkan_inclusive_scan_ndarray(Ndarray *data, int value_type);

  std::size_t vulkan_inclusive_reverse_scan_ndarray(Ndarray *data,
                                                    int value_type);

  std::size_t vulkan_inclusive_scan_member_ndarray(Ndarray *data,
                                                   int value_type,
                                                   std::size_t offset,
                                                   std::size_t stride);

  std::size_t vulkan_inclusive_reverse_scan_member_ndarray(
      Ndarray *data,
      int value_type,
      std::size_t offset,
      std::size_t stride);

  std::size_t vulkan_inclusive_scan_dense_field(SNode *data,
                                                int value_type,
                                                std::size_t n);

  std::size_t vulkan_inclusive_reverse_scan_dense_field(SNode *data,
                                                        int value_type,
                                                        std::size_t n);

  std::size_t vulkan_inclusive_scan_dense_field_packed(SNode *data,
                                                       int value_type,
                                                       std::size_t n,
                                                       int lane_count);

  std::size_t vulkan_inclusive_reverse_scan_dense_field_packed(
      SNode *data,
      int value_type,
      std::size_t n,
      int lane_count);

  void vulkan_scan_clear_workspace();

  std::size_t vulkan_scan_workspace_bytes() const;

  bool vulkan_compact_available() const;

  std::size_t vulkan_compact_ndarray(Ndarray *values,
                                     Ndarray *flags,
                                     Ndarray *output,
                                     Ndarray *count,
                                     int value_type);

  std::size_t vulkan_compact_ndarray_bounded(Ndarray *values,
                                             Ndarray *flags,
                                             Ndarray *output,
                                             Ndarray *count,
                                             int value_type,
                                             Ndarray *dispatch_packet,
                                             int block_dim);

  std::size_t vulkan_compact_dense_field(SNode *values,
                                         SNode *flags,
                                         SNode *output,
                                         SNode *count,
                                         int value_type,
                                         std::size_t n);

  std::size_t vulkan_compact_i32_ndarray(Ndarray *values,
                                         Ndarray *flags,
                                         Ndarray *output,
                                         Ndarray *count);

  void vulkan_compact_clear_workspace();

  std::size_t vulkan_compact_workspace_bytes() const;

  bool vulkan_histogram_available() const;

  bool vulkan_histogram_value_type_available(int value_type,
                                             int bin_type) const;

  std::size_t vulkan_histogram_ndarray(Ndarray *values,
                                       Ndarray *bins,
                                       int value_type,
                                       int bin_type);

  std::size_t vulkan_histogram_i32_ndarray(Ndarray *values, Ndarray *bins);

  std::size_t vulkan_histogram_dense_field(SNode *values,
                                           SNode *bins,
                                           int value_type,
                                           int bin_type,
                                           std::size_t n,
                                           std::size_t num_bins);

  void vulkan_histogram_clear_workspace();

  std::size_t vulkan_histogram_workspace_bytes() const;

  bool vulkan_reduce_available() const;

  bool vulkan_reduce_value_type_available(int value_type) const;

  std::size_t vulkan_reduce_ndarray(Ndarray *values,
                                    Ndarray *output,
                                    int value_type,
                                    int op);

  std::size_t vulkan_reduce_member_ndarray(Ndarray *values,
                                           Ndarray *output,
                                           int value_type,
                                           std::size_t offset,
                                           std::size_t stride,
                                           int op);

  std::size_t vulkan_reduce_strided_ndarray(Ndarray *values,
                                            Ndarray *output,
                                            int value_type,
                                            std::size_t values_offset,
                                            std::size_t values_stride,
                                            std::size_t output_offset,
                                            std::size_t output_stride,
                                            int op);

  std::size_t vulkan_reduce_dense_field(SNode *values,
                                        SNode *output,
                                        int value_type,
                                        std::size_t n,
                                        int op);

  std::size_t vulkan_reduce_dense_field_packed(SNode *values,
                                               SNode *output,
                                               int value_type,
                                               std::size_t n,
                                               int lane_count,
                                               int op);

  std::size_t vulkan_reduce_i32_ndarray(Ndarray *values,
                                        Ndarray *output,
                                        int op);

  void vulkan_reduce_clear_workspace();

  std::size_t vulkan_reduce_workspace_bytes() const;

  bool vulkan_check_count_available() const;

  bool vulkan_check_count_value_type_available(int value_type) const;

  std::size_t vulkan_check_count_ndarray(Ndarray *values,
                                         Ndarray *output,
                                         int value_type,
                                         int check_op,
                                         int lower,
                                         int upper);

  std::size_t vulkan_check_count_strided_ndarray(Ndarray *values,
                                                 Ndarray *output,
                                                 int value_type,
                                                 std::size_t offset,
                                                 std::size_t stride,
                                                 int check_op,
                                                 int lower,
                                                 int upper);

  std::size_t vulkan_check_count_dense_field(SNode *values,
                                             Ndarray *output,
                                             int value_type,
                                             std::size_t n,
                                             int check_op,
                                             int lower,
                                             int upper);

  void vulkan_check_count_clear_workspace();

  std::size_t vulkan_check_count_workspace_bytes() const;

  bool vulkan_metric_reduce_available() const;

  bool vulkan_metric_reduce_value_type_available(int value_type) const;

  std::size_t vulkan_metric_reduce_ndarray(Ndarray *values,
                                           Ndarray *other,
                                           Ndarray *output,
                                           int value_type,
                                           int metric_op);

  std::size_t vulkan_metric_reduce_strided_ndarray(
      Ndarray *values,
      Ndarray *other,
      Ndarray *output,
      int value_type,
      std::size_t values_offset,
      std::size_t values_stride,
      std::size_t other_offset,
      std::size_t other_stride,
      int metric_op);

  std::size_t vulkan_metric_reduce_dense_field(SNode *values,
                                               SNode *other,
                                               Ndarray *output,
                                               int value_type,
                                               std::size_t n,
                                               int metric_op);

  std::size_t vulkan_metric_reduce_dense_field_strided_ndarray(
      SNode *field,
      Ndarray *array,
      Ndarray *output,
      int value_type,
      std::size_t n,
      std::size_t array_offset,
      std::size_t array_stride,
      bool field_is_values,
      int metric_op);

  void vulkan_metric_reduce_clear_workspace();

  std::size_t vulkan_metric_reduce_workspace_bytes() const;

  bool vulkan_sparse_algebra_available() const;

  bool vulkan_sparse_assembly_available() const;

  VulkanSparseAssemblyDispatchInfo vulkan_sparse_assemble_csr(
      Ndarray *packed_triplets,
      Ndarray *triplet_rows,
      Ndarray *triplet_columns,
      Ndarray *triplet_values,
      Ndarray *sorted_keys,
      Ndarray *sorted_values,
      Ndarray *segment_ids,
      Ndarray *unique_keys,
      Ndarray *segment_offsets,
      Ndarray *unique_values,
      Ndarray *row_offsets,
      Ndarray *column_indices,
      Ndarray *active_count,
      Ndarray *control,
      std::size_t capacity,
      std::size_t rows,
      std::size_t cols);

  void vulkan_copy_ndarray_prefix(Ndarray *dst,
                                  Ndarray *src,
                                  std::size_t bytes);

  std::size_t vulkan_csr_spmv(Ndarray *row_offsets,
                              Ndarray *column_indices,
                              Ndarray *values,
                              Ndarray *x,
                              Ndarray *y,
                              std::size_t rows,
                              std::size_t cols,
                              std::size_t nnz);

  std::size_t vulkan_bsr_spmv(Ndarray *row_offsets,
                              Ndarray *column_indices,
                              Ndarray *values,
                              Ndarray *x,
                              Ndarray *y,
                              std::size_t block_rows,
                              std::size_t block_cols,
                              std::size_t block_nnz,
                              std::size_t block_size);

  std::size_t vulkan_sparse_axpy(Ndarray *x,
                                 Ndarray *y,
                                 std::size_t n,
                                 float alpha);

  std::size_t vulkan_sparse_diagonal_refresh(Ndarray *values,
                                             Ndarray *diagonal_offsets,
                                             Ndarray *staging_inverse,
                                             Ndarray *status,
                                             std::size_t rows,
                                             std::size_t nnz);

  std::size_t vulkan_sparse_diagonal_apply(Ndarray *inverse_diagonal,
                                           Ndarray *input,
                                           Ndarray *output,
                                           std::size_t n);

  std::size_t vulkan_sparse_block_cholesky_refresh(
      Ndarray *values,
      Ndarray *diagonal_block_offsets,
      Ndarray *staging_factors,
      Ndarray *status,
      std::size_t block_rows,
      std::size_t block_nnz,
      std::size_t block_size);

  std::size_t vulkan_sparse_block_diagonal_apply(
      Ndarray *factor_blocks,
      Ndarray *input,
      Ndarray *output,
      std::size_t block_rows,
      std::size_t block_size);

  std::size_t vulkan_sparse_dot(Ndarray *x,
                                Ndarray *y,
                                Ndarray *output,
                                std::size_t n);

  std::size_t vulkan_sparse_norm(Ndarray *x,
                                 Ndarray *output,
                                 std::size_t n);

  std::size_t vulkan_sparse_scalar_divide(Ndarray *numerator,
                                          Ndarray *denominator,
                                          Ndarray *quotient,
                                          Ndarray *status);

  std::size_t vulkan_sparse_cg_update(Ndarray *direction,
                                      Ndarray *applied_direction,
                                      Ndarray *alpha,
                                      Ndarray *solution,
                                      Ndarray *residual,
                                      std::size_t n);

  std::size_t vulkan_sparse_cg_direction(Ndarray *residual,
                                         Ndarray *beta,
                                         Ndarray *direction,
                                         std::size_t n);

  std::size_t vulkan_sparse_minres_scalar(
      Ndarray *initial_residual_squared,
      Ndarray *rhs_squared,
      Ndarray *dot,
      Ndarray *state,
      float absolute_tolerance,
      float relative_tolerance,
      std::uint32_t stage,
      bool limit_reached,
      bool has_preconditioner,
      bool stop_on_estimate);

  std::size_t vulkan_sparse_minres_vector_state(Ndarray *source,
                                                Ndarray *destination,
                                                Ndarray *state,
                                                std::size_t n,
                                                std::uint32_t coefficient,
                                                bool add);

  std::size_t vulkan_sparse_minres_commit(Ndarray *v,
                                          Ndarray *r1,
                                          Ndarray *r2,
                                          Ndarray *lanczos_residual,
                                          Ndarray *w_older,
                                          Ndarray *w_old,
                                          Ndarray *w,
                                          Ndarray *solution,
                                          Ndarray *state,
                                          std::size_t n);

  std::size_t vulkan_sparse_bicgstab_scalar(
      Ndarray *initial_residual_squared,
      Ndarray *rhs_squared,
      Ndarray *dot0,
      Ndarray *dot1,
      Ndarray *state,
      float absolute_tolerance,
      float relative_tolerance,
      std::uint32_t stage,
      bool limit_reached);

  std::size_t vulkan_sparse_bicgstab_direction(
      Ndarray *residual,
      Ndarray *direction,
      Ndarray *operator_direction,
      Ndarray *state,
      std::size_t n);

  std::size_t vulkan_sparse_bicgstab_intermediate(
      Ndarray *residual,
      Ndarray *operator_direction,
      Ndarray *intermediate,
      Ndarray *state,
      std::size_t n);

  std::size_t vulkan_sparse_bicgstab_commit(
      Ndarray *solution_direction,
      Ndarray *solution_intermediate,
      Ndarray *intermediate,
      Ndarray *operator_intermediate,
      Ndarray *solution,
      Ndarray *residual,
      Ndarray *state,
      std::size_t n);

  std::size_t vulkan_sparse_bicgstab_reconcile(
      Ndarray *true_residual,
      Ndarray *residual,
      Ndarray *shadow_residual,
      Ndarray *direction,
      Ndarray *operator_direction,
      Ndarray *solution,
      Ndarray *state,
      std::size_t n);

  std::size_t vulkan_sparse_gmres_multi_dot(
      Ndarray *basis,
      Ndarray *work,
      Ndarray *partials,
      Ndarray *projection,
      Ndarray *state,
      std::size_t n,
      std::size_t basis_stride,
      std::size_t basis_count,
      std::size_t group_count);

  std::size_t vulkan_sparse_gmres_projection(
      Ndarray *basis,
      Ndarray *work,
      Ndarray *projection,
      Ndarray *hessenberg,
      Ndarray *state,
      std::size_t n,
      std::size_t basis_stride,
      std::size_t restart,
      std::size_t step,
      std::size_t pass);

  std::size_t vulkan_sparse_gmres_basis(Ndarray *source,
                                        Ndarray *basis,
                                        Ndarray *current,
                                        Ndarray *state,
                                        std::size_t n,
                                        std::size_t basis_stride,
                                        std::size_t row,
                                        std::size_t mode);

  std::size_t vulkan_sparse_gmres_combine(
      Ndarray *basis,
      Ndarray *coefficients,
      Ndarray *update,
      Ndarray *state,
      std::size_t n,
      std::size_t basis_stride);

  std::size_t vulkan_sparse_gmres_scalar(
      Ndarray *initial_residual_squared,
      Ndarray *rhs_squared,
      Ndarray *dot0,
      Ndarray *dot1,
      Ndarray *hessenberg,
      Ndarray *cosines,
      Ndarray *sines,
      Ndarray *g,
      Ndarray *coefficients,
      Ndarray *state,
      float absolute_tolerance,
      float relative_tolerance,
      std::size_t restart,
      std::size_t max_iterations,
      std::size_t stage,
      std::size_t step,
      bool limit_reached);

  std::size_t vulkan_sparse_convergence(Ndarray *residual_squared,
                                        Ndarray *status,
                                        Ndarray *completed_iterations,
                                        Ndarray *rhs_squared,
                                        float absolute_tolerance,
                                        float relative_tolerance,
                                        std::uint32_t iteration);

  void vulkan_sparse_algebra_clear_workspace();

  std::size_t vulkan_sparse_algebra_workspace_bytes() const;
  std::uint64_t vulkan_sparse_algebra_replay_generation();

  bool vulkan_transform_available() const;

  bool vulkan_transform_value_type_available(int value_type) const;

  std::size_t vulkan_transform_affine_ndarray(Ndarray *src,
                                              Ndarray *dst,
                                              int value_type,
                                              double scale,
                                              double bias);
  std::size_t vulkan_transform_affine_ndarray_trusted(Ndarray *src,
                                                      Ndarray *dst,
                                                      int value_type,
                                                      double scale,
                                                      double bias);
  std::size_t vulkan_transform_indexed_affine_ndarray(Ndarray *src,
                                                       Ndarray *transformed,
                                                       Ndarray *indices,
                                                       Ndarray *gathered,
                                                       Ndarray *dst,
                                                       int value_type,
                                                       double scale,
                                                       double bias);

  std::size_t vulkan_transform_affine_member_ndarray(Ndarray *src,
                                                     Ndarray *dst,
                                                     int value_type,
                                                     std::size_t offset,
                                                     std::size_t stride,
                                                     double scale,
                                                     double bias);
  std::size_t vulkan_transform_affine_strided_ndarray(
      Ndarray *src,
      Ndarray *dst,
      int value_type,
      std::size_t src_offset,
      std::size_t src_stride,
      std::size_t dst_offset,
      std::size_t dst_stride,
      double scale,
      double bias);
  std::size_t vulkan_transform_affine_strided_ndarray_trusted(
      Ndarray *src,
      Ndarray *dst,
      int value_type,
      std::size_t src_offset,
      std::size_t src_stride,
      std::size_t dst_offset,
      std::size_t dst_stride,
      double scale,
      double bias);
  std::size_t vulkan_transform_affine_packed_strided_ndarray(
      Ndarray *src,
      Ndarray *dst,
      int value_type,
      int lane_count,
      std::size_t src_offset,
      std::size_t src_stride,
      std::size_t dst_offset,
      std::size_t dst_stride,
      double scale,
      double bias);

  std::size_t vulkan_transform_affine_dense_field(SNode *src,
                                                  SNode *dst,
                                                  int value_type,
                                                  std::size_t n,
                                                  double scale,
                                                  double bias);
  std::size_t vulkan_transform_affine_dense_field_trusted(SNode *src,
                                                          SNode *dst,
                                                          int value_type,
                                                          std::size_t n,
                                                          double scale,
                                                          double bias);
  std::size_t vulkan_transform_affine_dense_field_packed(SNode *src,
                                                         SNode *dst,
                                                         int value_type,
                                                         std::size_t n,
                                                         int lane_count,
                                                         double scale,
                                                         double bias);

  std::size_t vulkan_zero_dense_field(SNode *dst,
                                      int value_type,
                                      std::size_t n);

  std::size_t vulkan_zero_dense_fields(
      const std::vector<SNode *> &dsts,
      const std::vector<int> &value_types,
      const std::vector<std::size_t> &ns);

  void vulkan_transform_clear_workspace();

  std::size_t vulkan_transform_workspace_bytes() const;

  bool vulkan_add_merge_available() const;

  bool vulkan_add_merge_value_type_available(int value_type) const;

  std::size_t vulkan_add_merge_ndarray(Ndarray *src,
                                       Ndarray *dst,
                                       int value_type);

  std::size_t vulkan_add_merge_strided_ndarray(Ndarray *src,
                                               Ndarray *dst,
                                               int value_type,
                                               std::size_t src_offset,
                                               std::size_t src_stride,
                                               std::size_t dst_offset,
                                               std::size_t dst_stride);

  std::size_t vulkan_add_merge_dense_field(Ndarray *src,
                                           SNode *dst,
                                           int value_type,
                                           std::size_t n);

  std::size_t vulkan_add_merge_dense_field_packed(SNode *src,
                                                  SNode *dst,
                                                  int value_type,
                                                  std::size_t n,
                                                  int lane_count);

  std::size_t vulkan_add_scalar_field_to_dense_field(SNode *src,
                                                     SNode *dst,
                                                     int value_type,
                                                     std::size_t n);

  void vulkan_add_merge_clear_workspace();

  std::size_t vulkan_add_merge_workspace_bytes() const;

  bool vulkan_indexed_copy_available() const;

  std::size_t vulkan_gather_ndarray(Ndarray *src,
                                    Ndarray *indices,
                                    Ndarray *dst);

  std::size_t vulkan_gather_strided_ndarray(Ndarray *src,
                                            Ndarray *indices,
                                            Ndarray *dst,
                                            std::size_t item_bytes,
                                            std::size_t src_offset,
                                            std::size_t src_stride,
                                            std::size_t dst_offset,
                                            std::size_t dst_stride);

  std::size_t vulkan_gather_dense_field(SNode *src,
                                        Ndarray *indices,
                                        SNode *dst,
                                        int value_type,
                                        std::size_t src_n,
                                        std::size_t dst_n);

  std::size_t vulkan_gather_dense_field_packed(SNode *src,
                                               Ndarray *indices,
                                               SNode *dst,
                                               int value_type,
                                               std::size_t src_n,
                                               std::size_t dst_n,
                                               int lane_count);

  std::size_t vulkan_gather_dense_field_packed_indices_field(
      SNode *src,
      SNode *indices,
      SNode *dst,
      int value_type,
      std::size_t src_n,
      std::size_t indices_n,
      std::size_t dst_n,
      int lane_count);

  std::size_t vulkan_gather_dense_field_indices_field(SNode *src,
                                                      SNode *indices,
                                                      SNode *dst,
                                                      int value_type,
                                                      std::size_t src_n,
                                                      std::size_t indices_n,
                                                      std::size_t dst_n);

  std::size_t vulkan_scatter_ndarray(Ndarray *src,
                                     Ndarray *indices,
                                     Ndarray *dst);

  std::size_t vulkan_scatter_strided_ndarray(Ndarray *src,
                                             Ndarray *indices,
                                             Ndarray *dst,
                                             std::size_t item_bytes,
                                             std::size_t src_offset,
                                             std::size_t src_stride,
                                             std::size_t dst_offset,
                                             std::size_t dst_stride);

  std::size_t vulkan_scatter_dense_field(SNode *src,
                                         Ndarray *indices,
                                         SNode *dst,
                                         int value_type,
                                         std::size_t src_n,
                                         std::size_t dst_n);

  std::size_t vulkan_scatter_dense_field_packed(SNode *src,
                                                Ndarray *indices,
                                                SNode *dst,
                                                int value_type,
                                                std::size_t src_n,
                                                std::size_t dst_n,
                                                int lane_count);

  std::size_t vulkan_scatter_dense_field_packed_indices_field(
      SNode *src,
      SNode *indices,
      SNode *dst,
      int value_type,
      std::size_t src_n,
      std::size_t indices_n,
      std::size_t dst_n,
      int lane_count);

  std::size_t vulkan_scatter_dense_field_indices_field(SNode *src,
                                                       SNode *indices,
                                                       SNode *dst,
                                                       int value_type,
                                                       std::size_t src_n,
                                                       std::size_t indices_n,
                                                       std::size_t dst_n);

  void vulkan_indexed_copy_clear_workspace();

  std::size_t vulkan_indexed_copy_workspace_bytes() const;

  bool vulkan_scatter_add_available() const;

  bool vulkan_scatter_add_value_type_available(int value_type) const;

  std::size_t vulkan_scatter_add_ndarray(Ndarray *src,
                                         Ndarray *indices,
                                         Ndarray *dst,
                                         int value_type);

  std::size_t vulkan_scatter_add_member_ndarray(Ndarray *src,
                                                Ndarray *indices,
                                                Ndarray *dst,
                                                int value_type,
                                                std::size_t offset,
                                                std::size_t stride);

  std::size_t vulkan_scatter_add_strided_ndarray(Ndarray *src,
                                                 Ndarray *indices,
                                                 Ndarray *dst,
                                                 int value_type,
                                                 std::size_t src_offset,
                                                 std::size_t src_stride,
                                                 std::size_t dst_offset,
                                                 std::size_t dst_stride);

  std::size_t vulkan_scatter_add_dense_field(SNode *src,
                                             Ndarray *indices,
                                             SNode *dst,
                                             int value_type,
                                             std::size_t src_n,
                                             std::size_t dst_n);
  std::size_t vulkan_scatter_add_dense_field_packed(SNode *src,
                                                    Ndarray *indices,
                                                    SNode *dst,
                                                    int value_type,
                                                    std::size_t src_n,
                                                    std::size_t dst_n,
                                                    int lane_count);

  std::size_t vulkan_scatter_add_dense_field_packed_indices_field(
      SNode *src,
      SNode *indices,
      SNode *dst,
      int value_type,
      std::size_t src_n,
      std::size_t indices_n,
      std::size_t dst_n,
      int lane_count);

  std::size_t vulkan_scatter_add_dense_field_indices_field(
      SNode *src,
      SNode *indices,
      SNode *dst,
      int value_type,
      std::size_t src_n,
      std::size_t indices_n,
      std::size_t dst_n);

  void vulkan_scatter_add_clear_workspace();

  std::size_t vulkan_scatter_add_workspace_bytes() const;

  bool vulkan_bucket_builder_available() const;

  bool vulkan_bucket_builder_value_type_available(int value_type) const;

  std::size_t vulkan_bucket_builder_i32_ndarray(Ndarray *keys,
                                                Ndarray *values,
                                                Ndarray *offsets,
                                                Ndarray *output,
                                                Ndarray *cursor);

  std::size_t vulkan_bucket_builder_ndarray(Ndarray *keys,
                                            Ndarray *values,
                                            Ndarray *offsets,
                                            Ndarray *output,
                                            Ndarray *cursor,
                                            int value_type);

  std::size_t vulkan_bucket_builder_dense_field(SNode *keys,
                                                SNode *values,
                                                SNode *offsets,
                                                SNode *output,
                                                Ndarray *cursor,
                                                int value_type,
                                                std::size_t n,
                                                std::size_t num_bins);

  void vulkan_bucket_builder_clear_workspace();

  std::size_t vulkan_bucket_builder_workspace_bytes() const;

  bool vulkan_grouped_reduce_available() const;

  bool vulkan_grouped_reduce_value_type_available(int value_type) const;

  bool vulkan_grouped_reduce_atomic_value_type_available(
      int value_type) const;

  std::size_t vulkan_grouped_reduce_atomic_ndarray(Ndarray *keys,
                                                   Ndarray *values,
                                                   Ndarray *output,
                                                   int value_type,
                                                   int op);

  std::size_t vulkan_grouped_reduce_atomic_dense_field(SNode *keys,
                                                       SNode *values,
                                                       SNode *output,
                                                       int value_type,
                                                       std::size_t n,
                                                       std::size_t num_groups,
                                                       int op);

  std::size_t vulkan_grouped_reduce_atomic_member_ndarray(
      Ndarray *keys,
      Ndarray *values,
      Ndarray *output,
      int value_type,
      std::size_t offset,
      std::size_t stride,
      int op);

  std::size_t vulkan_grouped_reduce_atomic_strided_ndarray(
      Ndarray *keys,
      Ndarray *values,
      Ndarray *output,
      int value_type,
      std::size_t values_offset,
      std::size_t values_stride,
      std::size_t output_offset,
      std::size_t output_stride,
      int op);

  std::size_t vulkan_grouped_reduce_atomic_strided_keys_ndarray(
      Ndarray *keys,
      Ndarray *values,
      Ndarray *output,
      int value_type,
      std::size_t keys_offset,
      std::size_t keys_stride,
      std::size_t values_offset,
      std::size_t values_stride,
      std::size_t output_offset,
      std::size_t output_stride,
      int op);

  std::size_t vulkan_grouped_reduce_i32_atomic_ndarray(Ndarray *keys,
                                                       Ndarray *values,
                                                       Ndarray *output,
                                                       int op);

  std::size_t vulkan_grouped_reduce_i32_ndarray(Ndarray *keys,
                                                Ndarray *values,
                                                Ndarray *output,
                                                Ndarray *offsets,
                                                Ndarray *scratch,
                                                Ndarray *cursor,
                                                int op);

  std::size_t vulkan_grouped_reduce_ndarray(Ndarray *keys,
                                            Ndarray *values,
                                            Ndarray *output,
                                            Ndarray *offsets,
                                            Ndarray *scratch,
                                            Ndarray *cursor,
                                            int value_type,
                                            int op);

  void vulkan_grouped_reduce_clear_workspace();

  std::size_t vulkan_grouped_reduce_workspace_bytes() const;

  void vulkan_clear_primitive_caches();

  Identifier get_next_global_id(const std::string &name = "") {
    return Identifier(global_id_counter_++, name);
  }

  /** Enqueue a custom compute op to the current program execution flow.
   *
   *  @params op The lambda that is invoked to construct the custom compute Op
   *  @params image_refs The image resource references used in this compute Op
   */
  void enqueue_compute_op_lambda(
      std::function<void(Device *device, CommandList *cmdlist)> op,
      const std::vector<ComputeOpImageRef> &image_refs);

  /** Enqueue a custom graphics op in the current Program execution flow.
   *
   * Graphics work remains a command-scope operation outside Taichi kernels.
   * The GfxRuntime implementation establishes compute -> graphics -> compute
   * semaphore ordering even when Vulkan uses distinct queue families.
   */
  StreamSemaphore enqueue_graphics_op_lambda(
      std::function<void(GraphicsDevice *device, CommandList *cmdlist)> op,
      const std::vector<ComputeOpImageRef> &image_refs,
      const std::vector<std::uint64_t> &replay_key = {});

  /**
   * TODO(zhanlue): Remove this interface
   *
   * Gets the underlying ProgramImpl object
   *
   * This interface is essentially a hack to temporarily accommodate
   * historical design issues with LLVM backend
   *
   * Please limit its use to LLVM backend only
   */
  ProgramImpl *get_program_impl() {
    TI_ASSERT(arch_uses_llvm(compile_config().arch));
    return program_impl_.get();
  }

  // TODO(zhanlue): Move these members and corresponding interfaces to
  // ProgramImpl Ideally, Program should serve as a pure interface class and all
  // the implementations should fall inside ProgramImpl
  //
  // Once we migrated these implementations to ProgramImpl, lower-level objects
  // could store ProgramImpl rather than Program.

 private:
  std::vector<SNodeTreeDependency>
  snapshot_snode_tree_dependencies_unlocked(
      const std::vector<int> &tree_ids) const;

  Ndarray *create_ndarray_impl(
      DataType type,
      const std::vector<int> &shape,
      ExternalArrayLayout layout,
      bool zero_fill,
      const DebugInfo &dbg_info,
      bool host_read,
      const std::function<DeviceAllocation(std::size_t)> &allocator);

  class RuntimeSubmissionWriteScope {
   public:
    explicit RuntimeSubmissionWriteScope(Program *program);
    RuntimeSubmissionWriteScope(const RuntimeSubmissionWriteScope &) = delete;
    RuntimeSubmissionWriteScope &operator=(
        const RuntimeSubmissionWriteScope &) = delete;
    ~RuntimeSubmissionWriteScope();

   private:
    Program *program_;
  };

  using ArgPackResourceRegistry = RuntimeResourceRegistry<ArgPack>;
  using ArgPackResourceHandle = ArgPackResourceRegistry::Handle;
  using ArgPackResourceLease = ArgPackResourceRegistry::Lease;

  static constexpr ArgPackResourceRegistry::Kind kArgPackResourceKind = 1;
  static constexpr std::size_t kInlineArgPackLaunchLeases = 8;

  class ArgPackLaunchLeases {
   public:
    ArgPackLaunchLeases() = default;
    ArgPackLaunchLeases(const ArgPackLaunchLeases &) = delete;
    ArgPackLaunchLeases &operator=(const ArgPackLaunchLeases &) = delete;
    ArgPackLaunchLeases(ArgPackLaunchLeases &&) noexcept = default;
    ArgPackLaunchLeases &operator=(ArgPackLaunchLeases &&) noexcept = default;

   private:
    friend class Program;
    bool contains(ArgPackResourceHandle handle) const noexcept;
    bool empty() const noexcept;
    void add(ArgPackResourceLease lease);

    std::array<std::optional<ArgPackResourceLease>,
               kInlineArgPackLaunchLeases>
        inline_leases_;
    std::size_t inline_count_{0};
    std::vector<ArgPackResourceLease> overflow_leases_;
  };

  struct ArgPackResourceView {
    ArgPackResourceHandle handle;
    ArgPackResourceLease lease;
  };

  using ArgPackInflightLeaseMap =
      std::unordered_map<std::uint64_t, ArgPackResourceLease>;

  static constexpr NdarrayResourceRegistry::Kind kNdarrayResourceKind = 2;
  static constexpr std::size_t kInlineNdarrayLaunchLeases = 8;

  class NdarrayLaunchLeases {
   public:
    NdarrayLaunchLeases() = default;
    NdarrayLaunchLeases(const NdarrayLaunchLeases &) = delete;
    NdarrayLaunchLeases &operator=(const NdarrayLaunchLeases &) = delete;
    NdarrayLaunchLeases(NdarrayLaunchLeases &&) noexcept = default;
    NdarrayLaunchLeases &operator=(NdarrayLaunchLeases &&) noexcept = default;

   private:
    friend class Program;
    bool contains(NdarrayResourceHandle handle) const noexcept;
    Ndarray *find(NdarrayResourceHandle handle) const noexcept;
    bool empty() const noexcept;
    void add(NdarrayResourceLease lease);

    std::array<std::optional<NdarrayResourceLease>,
               kInlineNdarrayLaunchLeases>
        inline_leases_;
    std::size_t inline_count_{0};
    std::vector<NdarrayResourceLease> overflow_leases_;
  };

  struct NdarrayResourceView {
    NdarrayResourceHandle handle;
    NdarrayResourceLease lease;
  };

  struct NdarrayResourceSlotView {
    const Ndarray *view{nullptr};
    NdarrayResourceHandle handle;
    // unordered_map rehash preserves references and pointers to elements.
    // Create/retire/launch share runtime_resource_submission_mutex_, so this
    // direct binding cannot outlive the map entry while it is dereferenced.
    NdarrayResourceView *resource{nullptr};
  };

  using NdarrayInflightLeaseMap =
      std::unordered_map<std::uint64_t, NdarrayResourceLease>;

  static constexpr TextureResourceRegistry::Kind kTextureResourceKind = 3;
  static constexpr std::size_t kInlineTextureLaunchLeases = 8;

  class TextureLaunchLeases {
   public:
    TextureLaunchLeases() = default;
    TextureLaunchLeases(const TextureLaunchLeases &) = delete;
    TextureLaunchLeases &operator=(const TextureLaunchLeases &) = delete;
    TextureLaunchLeases(TextureLaunchLeases &&) noexcept = default;
    TextureLaunchLeases &operator=(TextureLaunchLeases &&) noexcept = default;

   private:
    friend class Program;
    bool contains(TextureResourceHandle handle) const noexcept;
    bool empty() const noexcept;
    void add(TextureResourceLease lease);

    std::array<std::optional<TextureResourceLease>,
               kInlineTextureLaunchLeases>
        inline_leases_;
    std::size_t inline_count_{0};
    std::vector<TextureResourceLease> overflow_leases_;
  };

  struct TextureResourceView {
    TextureResourceHandle handle;
    TextureResourceLease lease;
  };

  struct TextureResourceSlotView {
    const Texture *view{nullptr};
    TextureResourceHandle handle;
  };

  using TextureInflightLeaseMap =
      std::unordered_map<std::uint64_t, TextureResourceLease>;

  class ExternalDenseStorageResource {
   public:
    ExternalDenseStorageResource(
        DeviceAllocation allocation,
        std::uint64_t allocation_bytes,
        ExternalDenseStorageRelease release,
        std::shared_ptr<ExternalSynchronizationDomain> synchronization_domain)
        : allocation(allocation),
          allocation_bytes(allocation_bytes),
          synchronization_domain(std::move(synchronization_domain)),
          release_(std::move(release)) {
    }
    ExternalDenseStorageResource(const ExternalDenseStorageResource &) = delete;
    ExternalDenseStorageResource &operator=(
        const ExternalDenseStorageResource &) = delete;
    ~ExternalDenseStorageResource() noexcept = default;

    void finalize();

    DeviceAllocation allocation{kDeviceNullAllocation};
    std::uint64_t allocation_bytes{0};
    std::shared_ptr<ExternalSynchronizationDomain> synchronization_domain;

   private:
    ExternalDenseStorageRelease release_;
    bool finalized_{false};
  };

  struct ExternalDenseStorageFinalizer {
    void operator()(ExternalDenseStorageResource &resource) const {
      resource.finalize();
    }
  };

  using ExternalDenseStorageRegistry =
      RuntimeResourceRegistry<ExternalDenseStorageResource,
                              ExternalDenseStorageFinalizer>;
  using ExternalDenseStorageHandle = ExternalDenseStorageRegistry::Handle;
  using ExternalDenseStorageLease = ExternalDenseStorageRegistry::Lease;
  static constexpr ExternalDenseStorageRegistry::Kind
      kExternalDenseStorageResourceKind = 5;
  static constexpr std::size_t kInlineExternalDenseStorageLaunchLeases = 8;

  class ExternalDenseStorageLaunchLeases {
   public:
    ExternalDenseStorageLaunchLeases() = default;
    ExternalDenseStorageLaunchLeases(const ExternalDenseStorageLaunchLeases &) =
        delete;
    ExternalDenseStorageLaunchLeases &operator=(
        const ExternalDenseStorageLaunchLeases &) = delete;
    ExternalDenseStorageLaunchLeases(
        ExternalDenseStorageLaunchLeases &&) noexcept = default;
    ExternalDenseStorageLaunchLeases &operator=(
        ExternalDenseStorageLaunchLeases &&) noexcept = default;

   private:
    friend class Program;
    ExternalDenseStorageResource *find(
        ExternalDenseStorageHandle handle) const noexcept;
    bool empty() const noexcept;
    void add(ExternalDenseStorageLease lease);
    const std::vector<std::shared_ptr<ExternalSynchronizationDomain>> &
    synchronization_domains() const noexcept;
    void track_synchronization_domain(
        const std::shared_ptr<ExternalSynchronizationDomain> &domain);

    std::array<std::optional<ExternalDenseStorageLease>,
               kInlineExternalDenseStorageLaunchLeases>
        inline_leases_;
    std::size_t inline_count_{0};
    std::vector<ExternalDenseStorageLease> overflow_leases_;
    std::vector<std::shared_ptr<ExternalSynchronizationDomain>>
        synchronization_domains_;
  };

  using ExternalDenseStorageInflightLeaseMap =
      std::unordered_map<std::uint64_t, ExternalDenseStorageLease>;
  struct CudaProviderInflightPlan {
    std::shared_ptr<CudaProviderCompletionResource> resource;
    std::uint64_t retirement_token{0};
  };
  using CudaProviderInflightPlanMap =
      std::unordered_map<const void *, CudaProviderInflightPlan>;

  struct RuntimeCompletionResourceBatch final
      : public RuntimeCompletionResources {
    ~RuntimeCompletionResourceBatch() override;
    ArgPackInflightLeaseMap argpacks;
    NdarrayInflightLeaseMap ndarrays;
    TextureInflightLeaseMap textures;
    ExternalDenseStorageInflightLeaseMap external_dense_storage;
    CudaProviderInflightPlanMap cuda_provider_plans;
    std::vector<std::shared_ptr<VulkanGraphicsPipelineResource>>
        vulkan_graphics_pipelines;
    std::vector<std::shared_ptr<VulkanTriangleSceneResource>> vulkan_ray_scenes;
    std::vector<std::shared_ptr<VulkanRayResource>> vulkan_ray_resources;
    std::shared_ptr<RuntimeCompletionCudaEventPool> cuda_event_pool;
    std::vector<void *> cuda_batch_events;

    std::size_t retained_resource_count(
        std::uint32_t kind) const noexcept override;
    bool empty() const noexcept {
      return argpacks.empty() && ndarrays.empty() && textures.empty() &&
             external_dense_storage.empty() && cuda_provider_plans.empty() &&
             vulkan_graphics_pipelines.empty() && vulkan_ray_scenes.empty() &&
             vulkan_ray_resources.empty() && cuda_batch_events.empty();
    }
  };

  static constexpr std::uint32_t kVulkanGraphicsPipelineResourceKind = 6;
  static constexpr std::uint32_t kVulkanRaySceneResourceKind = 7;
  static constexpr std::uint32_t kVulkanRayResourceKind = 8;
  static constexpr std::uint32_t kCudaProviderPlanResourceKind = 9;

  struct DenseFieldHostCopyStagingResource {
    DeviceAllocationUnique upload;
    std::size_t upload_capacity{0};
    DeviceAllocationUnique readback;
    std::size_t readback_capacity{0};
    std::mutex mutex;
  };

  using DenseFieldStagingRegistry =
      RuntimeResourceRegistry<DenseFieldHostCopyStagingResource>;
  using DenseFieldStagingHandle = DenseFieldStagingRegistry::Handle;
  using DenseFieldStagingLease = DenseFieldStagingRegistry::Lease;
  static constexpr DenseFieldStagingRegistry::Kind
      kDenseFieldStagingResourceKind = 4;

  ArgPackLaunchLeases acquire_argpack_launch_leases(
      const LaunchContextBuilder &ctx);
  void pin_argpack_launch_leases(ArgPackLaunchLeases &leases);
  void release_completed_argpack_leases();
  void close_argpack_resources();
  static std::uint64_t argpack_lease_key(ArgPackResourceHandle handle);
  NdarrayLaunchLeases acquire_ndarray_launch_leases(
      LaunchContextBuilder &ctx);
  void resolve_dense_storage_launch_context(
      LaunchContextBuilder &ctx,
      NdarrayLaunchLeases &ndarray_leases,
      ExternalDenseStorageLaunchLeases &external_leases);
  storage::ResolvedDenseBinding resolve_dense_storage_descriptor(
      const storage::DenseStorageDescriptor &descriptor,
      NdarrayLaunchLeases &ndarray_leases,
      ExternalDenseStorageLaunchLeases &external_leases,
      const storage::RuntimeStorageArgument *runtime_argument = nullptr);
  NdarrayLaunchLeases acquire_ndarray_leases(
      std::initializer_list<const Ndarray *> views);
  NdarrayLaunchLeases acquire_ndarray_leases(
      const std::vector<const Ndarray *> &views);
  NdarrayLaunchLeases acquire_ndarray_leases(const Ndarray *const *views,
                                             std::size_t count);
  void launch_kernel_impl(const CompiledKernelData &compiled_kernel_data,
                          LaunchContextBuilder &ctx,
                          const KernelLaunchHandle *registered_handle,
                          const KernelRegistrationState *registration);
  void pin_ndarray_launch_leases(NdarrayLaunchLeases &leases);
  void release_completed_ndarray_leases();
  void close_ndarray_resources();
  static std::uint64_t ndarray_lease_key(NdarrayResourceHandle handle);
  TextureLaunchLeases acquire_texture_launch_leases(
      LaunchContextBuilder &ctx);
  TextureLaunchLeases acquire_texture_leases(
      std::initializer_list<const Texture *> views);
  TextureLaunchLeases acquire_texture_leases(
      const std::vector<const Texture *> &views);
  TextureLaunchLeases acquire_texture_leases(const Texture *const *views,
                                             std::size_t count);
  void pin_texture_launch_leases(TextureLaunchLeases &leases);
  void release_completed_texture_leases();
  void close_texture_resources();
  static std::uint64_t texture_lease_key(TextureResourceHandle handle);
  void pin_external_dense_storage_launch_leases(
      ExternalDenseStorageLaunchLeases &leases);
  void release_completed_external_dense_storage_leases();
  void pin_cuda_provider_plan(
      std::shared_ptr<CudaProviderCompletionResource> plan);
  void pin_runtime_cuda_batch_events(std::vector<void *> events);
  void release_completed_cuda_provider_plans();
  void release_completed_vulkan_native_resources();
  void begin_external_access_epoch(
      ExternalAccessEpoch &epoch,
      const ExternalDenseStorageLaunchLeases &leases);
  void close_external_dense_storage_resources();
  static std::uint64_t external_dense_storage_lease_key(
      ExternalDenseStorageHandle handle);
  ExternalDenseStorageHandle external_dense_storage_handle(
      const storage::StorageOwnerRef &owner) const noexcept;
  void read_dense_device_span_to_host(DevicePtr src,
                                      std::uintptr_t dst,
                                      std::size_t dst_bytes);
  DenseFieldHostCopyStagingResource &dense_field_staging_resource();
  void close_dense_field_staging_resource();
  std::shared_ptr<RuntimeCompletionResourceBatch>
  detach_runtime_completion_resources();
  void track_runtime_completion(const RuntimeCompletion &completion);
  void collect_ready_runtime_completions(std::size_t max_polls);
  void complete_all_runtime_completions() noexcept;
  void fail_all_runtime_completions(const std::string &reason) noexcept;
  void initialize_runtime_backend_telemetry_baseline();
  void attach_runtime_fault_reporter();
  void detach_runtime_fault_reporter() noexcept;
  std::size_t runtime_completion_resource_count(
      std::uint32_t kind) const noexcept;
  void acquire_runtime_submission_reader() noexcept;
  void release_runtime_submission_reader() noexcept;
  void acquire_runtime_submission_writer() noexcept;
  void release_runtime_submission_writer() noexcept;
  static RuntimeSubmissionTransaction *&
  active_runtime_submission_telemetry_transaction() noexcept;
  TI_FORCE_INLINE void record_runtime_submission_transaction_stat(
      RuntimeSubmissionKind kind) noexcept {
    RuntimeSubmissionTransaction *transaction =
        active_runtime_submission_telemetry_transaction();
    if (transaction == nullptr || transaction->program_ != this) {
      return;
    }
    auto &statistics = transaction->submission_statistics_;
    switch (kind) {
      case RuntimeSubmissionKind::kKernel:
        ++statistics.kernel_submissions;
        break;
      case RuntimeSubmissionKind::kGraph:
        ++statistics.graph_submissions;
        break;
      case RuntimeSubmissionKind::kGraphBackendSubmission:
        ++statistics.graph_backend_submissions;
        ++statistics.backend_graph_launches;
        break;
      case RuntimeSubmissionKind::kNative:
        ++statistics.native_submissions;
        break;
    }
  }

  CompileConfig compile_config_;

  uint64 ndarray_writer_counter_{0};
  uint64 ndarray_reader_counter_{0};
  int global_id_counter_{0};

  // SNode information that requires using Program.
  SNodeFieldMap snode_to_fields_;
  SNodeRwAccessorsBank snode_rw_accessors_bank_;

  std::vector<std::unique_ptr<SNodeTree>> snode_trees_;
  std::stack<int> free_snode_tree_ids_;
  std::vector<std::uint64_t> snode_tree_generations_;
  std::vector<std::uint8_t> snode_tree_active_;
  mutable std::shared_mutex snode_tree_lifecycle_mutex_;
  mutable std::mutex kernel_definition_mutex_;
  std::size_t kernel_definitions_added_since_sweep_{0};
  std::atomic<std::uint64_t> snode_tree_mutation_epoch_{1};

  std::vector<std::unique_ptr<Function>> functions_;
  std::unordered_map<FunctionKey, Function *> function_map_;

  std::unique_ptr<ProgramImpl> program_impl_;
  std::shared_ptr<ProgramLifetimeToken> lifetime_token_;
  std::unique_ptr<RuntimeClientRegistry> runtime_clients_;
  const std::uint64_t runtime_completion_domain_;
  std::shared_ptr<RuntimeFaultDomain> runtime_fault_domain_;
  std::shared_ptr<cuda::ExecutionDomainRegistry> cuda_execution_domains_;
  std::shared_ptr<vulkan::ExecutionDomainRegistry> vulkan_execution_domains_;
  RuntimeTraceRecorder runtime_trace_;
  std::shared_ptr<RuntimeCompletionCudaEventPool>
      runtime_completion_cuda_event_pool_;
  PrimitiveWorkspaceArena primitive_workspace_arena_;
  std::mutex vulkan_graphics_pipeline_mutex_;
  std::unordered_map<std::uint64_t,
                     std::shared_ptr<VulkanGraphicsPipelineResource>>
      vulkan_graphics_pipelines_;
  std::vector<std::shared_ptr<VulkanGraphicsPipelineResource>>
      vulkan_graphics_pipeline_retirements_;
  std::uint64_t next_vulkan_graphics_pipeline_handle_{1};
  std::mutex vulkan_ray_scene_mutex_;
  std::unordered_map<std::uint64_t, std::shared_ptr<VulkanTriangleSceneResource>>
      vulkan_ray_scenes_;
  std::vector<std::shared_ptr<VulkanTriangleSceneResource>>
      vulkan_ray_scene_retirements_;
  std::uint64_t next_vulkan_ray_scene_handle_{1};
  std::unordered_map<std::uint64_t, std::shared_ptr<VulkanRayResource>>
      vulkan_ray_resources_;
  std::vector<std::shared_ptr<VulkanRayResource>>
      vulkan_ray_resource_retirements_;
  std::uint64_t next_vulkan_ray_resource_handle_{1};
  // Same ray dependency ID namespace, separate program and AS ownership tables.
  // Recorded commands retain Vulkan objects through existing stream completion.
  std::unordered_map<std::uint64_t, std::shared_ptr<VulkanRayProgramResource>>
      vulkan_ray_programs_;
  std::mutex cuda_cufft_plan_mutex_;
  std::unordered_map<std::uint64_t, std::shared_ptr<VulkanFftPlan>>
      vulkan_fft_plans_;
  std::uint64_t next_vulkan_fft_plan_handle_{1};
  std::unordered_map<std::uint64_t, std::shared_ptr<VulkanParallelSortPlan>>
      vulkan_parallel_sort_plans_;
  std::uint64_t next_vulkan_parallel_sort_plan_handle_{1};
  std::unordered_map<std::uint64_t, std::shared_ptr<VulkanSpdPlan>> vulkan_spd_plans_;
  std::uint64_t next_vulkan_spd_plan_handle_{1};
  std::unordered_map<std::uint64_t, std::shared_ptr<CudaFftPlan>>
      cuda_cufft_plans_;
  std::unordered_map<std::string, std::weak_ptr<CudaFftPlan>>
      cuda_cufft_plan_cache_;
  std::uint64_t cuda_cufft_plan_create_requests_{0};
  std::uint64_t cuda_cufft_plan_cache_hits_{0};
  std::uint64_t cuda_cufft_plan_cache_misses_{0};
  std::uint64_t next_cuda_cufft_plan_handle_{1};
  std::mutex cuda_cublas_gemm_mutex_;
  void *cuda_cublas_gemm_handle_{nullptr};
  std::mutex cuda_cudss_plan_mutex_;
  std::unordered_map<std::uint64_t, std::shared_ptr<CudaCudssPlan>>
      cuda_cudss_plans_;
  // Disjoint ownership: explicit solve/refactor entry points never resolve a
  // Graph-owned snapshot, with no extra check in ordinary provider replay.
  std::unordered_map<std::uint64_t, std::shared_ptr<CudaCudssPlan>>
      cuda_cudss_graph_plans_;
  std::uint64_t next_cuda_cudss_plan_handle_{1};
  std::atomic<std::uint64_t> cuda_async_tile_lowered_specializations_{0};
  std::atomic<std::uint64_t> cuda_async_tile_copy_sites_{0};
  std::atomic<std::uint64_t> cuda_async_tile_candidates_{0};
  std::atomic<std::uint64_t> cuda_async_tile_admitted_{0};
  std::atomic<std::uint64_t> cuda_async_tile_rejected_{0};
  std::array<std::atomic<std::uint64_t>, 8>
      cuda_async_tile_rejection_reasons_{};
  struct RuntimeBackendTelemetryBaseline {
    std::uint64_t backend_waits{0};
    std::uint64_t backend_wait_ns{0};
    std::uint64_t backend_lock_samples{0};
    std::uint64_t backend_lock_contentions{0};
    std::uint64_t backend_lock_sampled_wait_ns{0};
  };
  RuntimeBackendTelemetryBaseline runtime_backend_telemetry_baseline_;
  // Default kernel/Graph execution only publishes a cheap dirty bit. The
  // reader/writer gate is activated permanently by the first completion
  // request, and only temporarily by a legacy Program::synchronize().
  alignas(64) std::atomic<bool> runtime_completion_tracking_enabled_{false};
  std::atomic<bool> runtime_submission_pending_{false};
  std::atomic<std::uint64_t> runtime_submission_gate_{0};
  static constexpr std::uint64_t kRuntimeSubmissionWriterBit =
      std::uint64_t{1} << 63;
  static constexpr std::uint64_t kRuntimeSubmissionReaderMask =
      ~kRuntimeSubmissionWriterBit;
  std::atomic<std::uint64_t> runtime_submission_epoch_{0};
  std::atomic<std::uint64_t> last_runtime_completion_submission_epoch_{0};
  // Protected by RuntimeSubmissionWriteScope. A no-new-work recording must
  // reuse this exact queue prefix, including its pending/error state; a
  // sequence allocated by another domain cannot stand in for this prefix.
  RuntimeCompletion last_default_runtime_completion_;
  mutable std::mutex runtime_completion_mutex_;
  std::deque<RuntimeCompletion> runtime_completions_;
  static constexpr std::size_t kRuntimeCompletionPollBudget = 8;
  // Bounds only the cache of already completed CUDA events. It does not cap
  // in-flight submissions: pending completions are retired incrementally and
  // fully drained by synchronize/reset/finalize.
  static constexpr std::size_t kRuntimeCompletionCudaEventCacheCapacity = 64;
  DenseFieldStagingRegistry dense_field_staging_resources_;
  DenseFieldStagingHandle dense_field_staging_handle_;
  DenseFieldStagingLease dense_field_staging_lease_;
  bool dense_field_staging_open_{true};
  struct GraphObservationStagingState {
    DeviceAllocationUnique readback;
    std::size_t capacity{0};
    std::uint64_t allocations{0};
    std::uint64_t reuses{0};
    std::uint64_t packed_batches{0};
    std::uint64_t direct_batches{0};
    std::uint64_t fallback_batches{0};
    std::uint64_t packed_payload_bytes{0};
    std::uint64_t completion_attached_batches{0};
    std::uint64_t completion_attached_bytes{0};
    struct CudaPinnedReadback {
      void *host_ptr{nullptr};
      std::size_t capacity{0};
    };
    std::unordered_map<std::uint64_t, CudaPinnedReadback> cuda_readbacks;
    std::uint64_t next_cuda_readback_handle{1};
    std::size_t cuda_pinned_bytes{0};
  } graph_observation_staging_;
  std::atomic<std::uint64_t> dense_storage_direct_submissions_{0};
  std::atomic<std::uint64_t> dense_storage_resolved_bindings_{0};
  std::atomic<std::uint64_t> dense_storage_resolved_bytes_{0};
  std::atomic<std::uint64_t> dense_storage_ndarray_bindings_{0};
  std::atomic<std::uint64_t> dense_storage_field_bindings_{0};
  std::atomic<std::uint64_t> dense_storage_external_bindings_{0};
  struct OrdinaryLaunchAttributionCounters {
    bool enabled{false};
    std::atomic<std::uint64_t> launches{0};
    std::atomic<std::uint64_t> no_resource_fast_path{0};
    std::atomic<std::uint64_t> registered_execution_plan_launches{0};
    std::atomic<std::uint64_t> graph_transaction_dispatches{0};
    std::atomic<std::uint64_t> general_resource_launches{0};
    std::atomic<std::uint64_t> owned_ndarray_only_launches{0};
    std::atomic<std::uint64_t> snode_guard_acquisitions{0};
    std::atomic<std::uint64_t> snode_guard_elisions{0};
    std::atomic<std::uint64_t> registered_plan_snode_validation_scans{0};
    std::atomic<std::uint64_t>
        registered_plan_snode_validation_epoch_fast_hits{0};
    std::atomic<std::uint64_t> resource_lock_acquisitions{0};
    std::atomic<std::uint64_t> ndarray_slot_validations{0};
    std::atomic<std::uint64_t> ndarray_map_lookups{0};
    std::atomic<std::uint64_t> ndarray_lease_clones{0};
    std::atomic<std::uint64_t> ndarray_inflight_reuses{0};
    std::atomic<std::uint64_t> ndarray_pins{0};
    std::atomic<std::uint64_t> runtime_error_checks{0};
    std::atomic<std::uint64_t> runtime_error_check_elisions{0};
    std::atomic<std::uint64_t> total_host_ns{0};
    std::atomic<std::uint64_t> compile_lookup_ns{0};
    std::atomic<std::uint64_t> compile_and_launch_total_ns{0};
    std::atomic<std::uint64_t> snode_guard_wait_ns{0};
    std::atomic<std::uint64_t> resource_lock_wait_ns{0};
    std::atomic<std::uint64_t> resource_resolution_ns{0};
    std::atomic<std::uint64_t> backend_submit_ns{0};
    std::atomic<std::uint64_t> completion_accounting_ns{0};
  } ordinary_launch_attribution_;
  bool ordinary_owned_ndarray_fast_path_enabled_{true};
  bool ordinary_snode_guard_elision_enabled_{true};
  float64 total_compilation_time_{0.0};
  mutable std::mutex relocatable_kernel_candidate_mutex_;
  std::unordered_map<const Kernel *, std::vector<int>>
      relocatable_kernel_candidates_;
  static std::atomic<int> num_instances_;
  bool finalized_{false};

  ArgPackResourceRegistry argpack_resources_;
  mutable std::mutex argpack_lifecycle_mutex_;
  // One gate covers a submission containing any combination of high-level
  // resources. Separate per-type gates would require fragile lock ordering.
  std::recursive_mutex runtime_resource_submission_mutex_;
  // Finalization may wait for native borrowers with the Python GIL released.
  // Serialize concurrent finalizers without changing the submission mutex.
  std::recursive_mutex runtime_finalization_mutex_;
  bool runtime_finalization_in_progress_{false};
  bool argpack_resources_open_{true};
  std::unordered_map<const ArgPack *, ArgPackResourceView> argpack_views_;
  ArgPackInflightLeaseMap argpack_inflight_leases_;
  NdarrayResourceRegistry ndarray_resources_;
  mutable std::mutex ndarray_lifecycle_mutex_;
  bool ndarray_resources_open_{true};
  std::unordered_map<const Ndarray *, NdarrayResourceView> ndarray_views_;
  std::vector<NdarrayResourceSlotView> ndarray_view_slots_;
  NdarrayInflightLeaseMap ndarray_inflight_leases_;
  TextureResourceRegistry texture_resources_;
  mutable std::mutex texture_lifecycle_mutex_;
  bool texture_resources_open_{true};
  std::unordered_map<const Texture *, TextureResourceView> texture_views_;
  // Generation-qualified direct index used by ordinary kernel validation.
  // Pointer lookup remains for delete/external callers that do not carry a
  // captured handle.
  std::vector<TextureResourceSlotView> texture_view_slots_;
  TextureInflightLeaseMap texture_inflight_leases_;
  ExternalDenseStorageRegistry external_dense_storage_resources_;
  mutable std::mutex external_dense_storage_lifecycle_mutex_;
  bool external_dense_storage_resources_open_{true};
  ExternalDenseStorageInflightLeaseMap external_dense_storage_inflight_leases_;
  CudaProviderInflightPlanMap cuda_provider_inflight_plans_;
  mutable std::mutex cuda_batch_event_mutex_;
  std::vector<void *> cuda_batch_event_retirements_;
};

TI_FORCE_INLINE Program::RuntimeSubmissionScope::RuntimeSubmissionScope(
    Program *program)
    : program_(program) {
  program_->ensure_runtime_submission_allowed("runtime submission");
  if (!program_->runtime_completion_tracking_enabled_.load(
          std::memory_order_acquire)) {
    // Before the first completion request there is no writer to exclude and
    // no nested scope that needs coalescing. Avoid even the TLS accessor so
    // ordinary kernel/Graph calls pay only the inlined atomic check and dirty
    // publication.
    program_ = nullptr;
    return;
  }
  Program *&active_program =
      runtime_completion_detail::active_runtime_submission_program();
  previous_program_ = active_program;
  TI_ASSERT(previous_program_ == nullptr || previous_program_ == program_);
  if (previous_program_ == nullptr) {
    program_->acquire_runtime_submission_reader();
    owns_reader_ = true;
  }
  active_program = program_;
}

TI_FORCE_INLINE Program::RuntimeSubmissionScope::RuntimeSubmissionScope(
    RuntimeSubmissionScope &&other) noexcept
    : program_(std::exchange(other.program_, nullptr)),
      previous_program_(std::exchange(other.previous_program_, nullptr)),
      owns_reader_(std::exchange(other.owns_reader_, false)) {
}

TI_FORCE_INLINE Program::RuntimeSubmissionScope::~RuntimeSubmissionScope() {
  if (program_ == nullptr) {
    return;
  }
  Program *&active_program =
      runtime_completion_detail::active_runtime_submission_program();
  TI_ASSERT(active_program == program_);
  active_program = previous_program_;
  if (owns_reader_) {
    program_->release_runtime_submission_reader();
  }
}

}  // namespace taichi::lang
