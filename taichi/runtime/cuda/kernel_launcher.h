#pragma once

#include "taichi/runtime/cuda/kernel_launch_abi.h"
#include "taichi/runtime/cuda/persisted_task_launch_policy.h"

#include <atomic>
#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "taichi/codegen/llvm/compiled_kernel_data.h"
#include "taichi/runtime/llvm/kernel_launcher.h"
#include "taichi/runtime/sparse_replay_tracker.h"
#include "taichi/runtime/sparse_tree_admission.h"
#define TI_RUNTIME_HOST
#include "taichi/program/context.h"
#undef TI_RUNTIME_HOST

namespace taichi::lang {
struct CUDAKernelArtifact;
namespace cuda {
class SparseRuntimeView;

constexpr std::size_t kMaxOrdinaryLaunchArgRingSize = 8;

struct RetainedLaunchBufferTelemetrySnapshot {
  std::uint64_t current_bytes{0};
  std::uint64_t peak_bytes{0};
  std::uint64_t allocation_calls{0};
  std::uint64_t release_calls{0};
};

struct GridResidencyTelemetrySnapshot {
  std::uint64_t resolution_calls{0};
  std::uint64_t resolution_failures{0};
  std::uint64_t last_requested_waves{0};
  std::uint64_t last_baseline_grid{0};
  std::uint64_t last_resolved_grid{0};
  std::uint64_t last_active_blocks_per_multiprocessor{0};
  std::uint64_t last_multiprocessor_count{0};
  std::uint64_t coarsening_resolution_calls{0};
  std::uint64_t coarsening_resolution_failures{0};
  std::uint64_t last_work_per_thread_target{0};
  std::uint64_t last_coarsening_baseline_grid{0};
  std::uint64_t last_coarsened_grid{0};
};

struct ArtifactQualificationTelemetrySnapshot {
  std::uint64_t qualification_calls{0};
  std::uint64_t registration_materializations{0};
  std::uint64_t function_attribute_queries{0};
  std::uint64_t occupancy_queries{0};
};

RetainedLaunchBufferTelemetrySnapshot
get_retained_launch_buffer_telemetry_snapshot();
GridResidencyTelemetrySnapshot get_grid_residency_telemetry_snapshot();
ArtifactQualificationTelemetrySnapshot
get_artifact_qualification_telemetry_snapshot();

class KernelLauncher : public LLVM::KernelLauncher {
  using Base = LLVM::KernelLauncher;

  struct RetainedDeviceBuffer {
    RetainedDeviceBuffer() = default;
    RetainedDeviceBuffer(const RetainedDeviceBuffer &) = delete;
    RetainedDeviceBuffer &operator=(const RetainedDeviceBuffer &) = delete;
    ~RetainedDeviceBuffer();

    void *reserve(std::size_t required_bytes) const;
    void release() const;

    mutable void *ptr{nullptr};
    mutable std::size_t capacity{0};
  };

  struct SparseListState {
    int64 dirty_epoch{0};
    int64 clean_epoch{-1};
    int64 clean_parent_version{-1};
    int64 version{0};
    std::uint64_t adaptive_window_bits{0};
    int adaptive_window_size{0};
    int adaptive_hit_count{0};
    bool adaptive_disabled{false};
  };

  struct Context {
    struct ResolvedTaskExecutionPlan {
      std::string identity;
      LaunchContextBuilder::CudaTaskExecutionPlanDigest content_digest{};
      std::vector<std::string> task_kinds;
      std::vector<int> grid_residency_waves;
      std::vector<int> range_work_per_thread_targets;
      std::vector<int> sparse_list_policies;
      std::vector<OffloadedTask> tasks;
    };

    JITModule *jit_module{nullptr};
    std::vector<int> snode_tree_ids;
    mutable std::once_flag sparse_access_once;
    mutable std::shared_ptr<SparseTreeAdmission::Permit> sparse_access;
    std::vector<std::pair<std::vector<int>, Callable::Parameter>> parameters;
    std::vector<OffloadedTask> offloaded_tasks;
    // Consumer-owned default requests. Keep baseline tasks intact so explicit
    // live overrides resolve independently instead of applying a second cap.
    std::optional<PersistedTaskLaunchPolicy> default_task_launch_policy;
    mutable std::once_flag root_binding_once;
    mutable void *root_binding{nullptr};
    mutable std::shared_ptr<void> root_binding_owner;
    mutable std::array<RetainedDeviceBuffer,
                       kMaxOrdinaryLaunchArgRingSize>
        ordinary_arg_buffers;
    mutable std::size_t ordinary_arg_buffer_cursor{0};
    mutable RetainedDeviceBuffer ordinary_result_buffer;
    // Every non-baseline pair of {waves=0,1,2,4} x {work=1,2,4,8}
    // owns one immutable task vector. The bounded cache avoids allocation or
    // occupancy-query cost on warm launches while allowing both launch-only
    // controls to compose without manufacturing another PTX artifact.
    mutable std::array<std::once_flag, 15> grid_policy_once;
    mutable std::array<std::vector<OffloadedTask>, 15> grid_policy_tasks;
    mutable std::mutex task_execution_plan_mutex;
    mutable std::unordered_map<
        std::string,
        std::shared_ptr<const ResolvedTaskExecutionPlan>>
        task_execution_plans;
    mutable std::atomic<const ResolvedTaskExecutionPlan *>
        task_execution_plan_mru{nullptr};
    bool uses_root_binding{false};
    bool uses_bounded_range{false};
    KernelLaunchABI launch_abi{KernelLaunchABI::ordinary};
    unsigned runtime_context_abi{1};
    unsigned sparse_runtime_view_abi{0};
    std::uint32_t runtime_state{0};
    // Accessed under sparse_list_mutex_, only after a cold lease epoch change.
    mutable std::uint64_t sparse_replay_epoch{0};
    mutable bool sparse_replay_intersects{false};
  };

 public:
  explicit KernelLauncher(LLVM::KernelLauncher::Config config);

  // One permit per executor for a complete physical sequence. Cold grouping
  // deduplicates repeated dispatches; submission holds all permits before the
  // callback can upload parameters or execute its first operation.
  class SparseAccess {
   public:
    template <class Submit>
    decltype(auto) submit(Submit &&submit) const {
      using Result = std::invoke_result_t<Submit>;
      auto enter = [&](auto &self, std::size_t index) -> Result {
        if (index == permits_.size())
          return submit();
        auto scope = permits_[index]->submission_scope();
        return self(self, index + 1);
      };
      return enter(enter, 0);
    }

   private:
    friend class KernelLauncher;
    std::vector<std::shared_ptr<SparseTreeAdmission::Permit>> permits_;
  };
  static SparseAccess prepare_sparse_graph_access(
      const std::vector<std::pair<KernelLauncher *, Handle>> &dispatches);

  struct ArtifactQualification {
    std::string entry_point;
    std::uintptr_t function_identity{0};
    int max_threads_per_block{0};
    int static_shared_memory_bytes{0};
    int constant_memory_bytes{0};
    int local_memory_bytes_per_thread{0};
    int registers_per_thread{0};
    int ptx_version{0};
    int binary_version{0};
    int cache_mode_ca{0};
    int max_dynamic_shared_bytes{0};
    int preferred_shared_carveout{0};
    int block_dim{0};
    int dynamic_shared_bytes{0};
    int active_blocks_per_multiprocessor{0};
    int multiprocessor_count{0};
  };

  struct GraphLaunchPacket {
    Handle handle;
    RuntimeContext context;
    void *device_arg_buffer{nullptr};
    std::size_t arg_buffer_size{0};
    std::size_t device_arg_buffer_size{0};
    std::size_t arg_buffer_prefix_size{0};
    std::vector<std::uint8_t> argument_prefix;
    std::uintptr_t bounded_extent{0};
    std::uint32_t bounded_capacity{0};
    bool bounded_range{false};
    KernelLaunchABI launch_abi{KernelLaunchABI::ordinary};
    std::string dispatch_label;
    std::string task_execution_plan_identity;
    std::vector<OffloadedTask> offloaded_tasks;
    std::shared_ptr<void> sparse_replay_lease;
    // Cold qualification supplied by the enclosing preparation owner. It does
    // not enter the device ABI or grant ordinary Graphs a global capability.
    const SparseRuntimeView *runtime_view{nullptr};
  };

  // Cold AOT qualification, before registering any kernels. Old persisted
  // sparse code and ordinary JIT launchers retain their existing admission.
  void enable_sparse_graph_replay();

  // Cold instance preparation, shared by JIT and AOT capture. Storage remains
  // owned by the execution instance until its exact completion retires.
  void bind_execution_temporaries(GraphLaunchPacket &packet,
                                  void *buffer,
                                  std::size_t bytes);
  // Ordinary recordings explicitly bind the executor's existing fallback;
  // this does not allocate, query the device, or transfer workspace ownership.
  void bind_runtime_temporaries(GraphLaunchPacket &packet);
  void bind_sparse_runtime_view(GraphLaunchPacket &packet,
                                const SparseRuntimeView &view);
  struct ExecutionDomainRequirements {
    LlvmRuntimeExecutor *executor{nullptr};
    bool runtime_view{false};
    std::vector<int> trees;
  };
  // Qualification is cold and does not grant execution permission. Actual
  // capture must bind a matching owner for the complete selected closure.
  ExecutionDomainRequirements execution_domain_requirements(Handle handle);
  void validate_execution_domain(Handle handle,
                                 const SparseRuntimeView *view = nullptr);
  bool has_field_dependencies(Handle handle);

  void launch_llvm_kernel(Handle handle, LaunchContextBuilder &ctx) override;
  Handle register_llvm_kernel(
      const LLVM::CompiledKernelData &compiled,
      const KernelRegistrationState &registration) override;
  // Register already-generated code with its persisted call contract. This
  // overload does not insert gates or otherwise regenerate a code variant.
  Handle register_llvm_kernel(const LLVM::CompiledKernelData &compiled,
                              const KernelRegistrationState &registration,
                              KernelLaunchABI launch_abi);
  Handle register_cuda_artifact_kernel(
      const LLVM::CompiledKernelData::InternalData &metadata,
      const CUDAKernelArtifact &artifact,
      const std::map<int, int> &tree_bindings = {},
      KernelLaunchABI launch_abi = KernelLaunchABI::ordinary,
      unsigned runtime_context_abi = 1,
      std::uint32_t runtime_state = 0,
      unsigned sparse_runtime_view_abi = 0);
  // Register a private variant whose offloaded task entries uniformly test a
  // device gate before executing. The source kernel and ordinary registration
  // remain untouched, so only internal masked CUDA Graph replay pays the
  // branch cost.
  Handle register_llvm_kernel_graph_gated(
      const LLVM::CompiledKernelData &compiled,
      const KernelRegistrationState &registration);
  void retire_snode_tree(int tree_id) override;
  void retire_all_kernels() override;
  std::size_t debug_registered_kernel_count() override;
  std::vector<ArtifactQualification> qualify_llvm_kernel_artifacts(
      const LLVM::CompiledKernelData &compiled,
      const KernelRegistrationState &registration);
  void debug_reset_sparse_listgen_statistics() override;
  SparseSNodeTreeListgenStatistics debug_sparse_listgen_statistics(
      const std::vector<int> &snode_ids, int tree_id = -1) override;
  bool prepare_cuda_graph_launch(Handle handle,
                                 LaunchContextBuilder &ctx,
                                 GraphLaunchPacket &packet,
                                 void *stream);
  // Cold-only packet preparation without allocating or uploading arguments.
  // The caller must publish device argument storage before capture.
  bool prepare_cuda_graph_launch_packet(Handle handle,
                                        LaunchContextBuilder &ctx,
                                        GraphLaunchPacket &packet,
                                        bool retain_sparse_replay = false);
  bool prepare_cuda_graph_bounded_packet(Handle handle,
                                         LaunchContextBuilder &ctx,
                                         GraphLaunchPacket &packet,
                                         void *extent,
                                         std::uint32_t capacity,
                                         bool retain_sparse_replay = false);
  // Resolved on the consumer executor/device, never from a producer address.
  std::uint32_t bounded_graph_grid_limit();
  bool prepare_cuda_graph_bounded_range(Handle handle,
                                        LaunchContextBuilder &ctx,
                                        GraphLaunchPacket &packet,
                                        void *extent,
                                        std::uint32_t capacity,
                                        void *stream);
  bool prepare_cuda_graph_gated_launch(Handle handle,
                                       LaunchContextBuilder &ctx,
                                       GraphLaunchPacket &packet,
                                       void *gate,
                                       std::uint32_t expected,
                                       void *stream,
                                       bool direct_predicate = false);
  bool prepare_cuda_graph_gated_packet(Handle handle,
                                       LaunchContextBuilder &ctx,
                                       GraphLaunchPacket &packet,
                                       void *gate,
                                       std::uint32_t expected,
                                       bool retain_sparse_replay = false);
  bool update_cuda_graph_launch(const GraphLaunchPacket &packet,
                                LaunchContextBuilder &ctx,
                                std::vector<uint8_t> &host_arg_buffer,
                                void *stream);
  bool update_cuda_graph_bounded_range(
      GraphLaunchPacket &packet,
      void *extent,
      std::uint32_t capacity,
      std::vector<uint8_t> &host_binding,
      void *stream);
  void capture_cuda_graph_launch(const GraphLaunchPacket &packet,
                                 void *stream);
  bool capture_cuda_graph_bounded_launch(const GraphLaunchPacket &packet,
                                         void *stream,
                                         void **device_node,
                                         std::uint32_t *driver_error);
  bool capture_cuda_graph_updatable_launch(const GraphLaunchPacket &packet,
                                           void *stream,
                                           std::vector<void *> *device_nodes,
                                           std::uint32_t *driver_error);

 private:
  bool prepare_cuda_graph_context(
      Handle handle,
      LaunchContextBuilder &ctx,
      RuntimeContext &context,
      std::vector<OffloadedTask> *offloaded_tasks = nullptr,
      std::string *task_execution_plan_identity = nullptr,
      std::size_t *offloaded_task_count = nullptr,
      KernelLaunchABI launch_abi = KernelLaunchABI::ordinary,
      bool allow_sparse_replay = false,
      std::shared_ptr<void> *sparse_lease = nullptr,
      const SparseRuntimeView *runtime_view = nullptr,
      const std::vector<OffloadedTask> *recorded_tasks = nullptr);
  bool on_cuda_device(void *ptr);
  int64 get_sparse_list_version(int snode_id) const;
  void record_sparse_list_reuse_sample(SparseListState &state,
                                       bool would_skip) const;
  bool sparse_list_task_is_current(const OffloadedTask &task,
                                  bool device_replay = false);
  void mark_sparse_list_task_launched(const OffloadedTask &task);
  void invalidate_sparse_list_cache(int sparse_mutation_snode_id);
  void launch_ordinary_context(const Context &selected,
                               LaunchContextBuilder &ctx);
  void configure_launch_bindings(
      const LLVM::CompiledKernelData::InternalData &compiled,
      Context &context);
  void ensure_root_binding(const Context &context);
  const std::vector<OffloadedTask> &resolve_grid_policy_tasks(
      const Context &context,
      std::int32_t waves,
      std::int32_t range_work_per_thread_target);
  const Context::ResolvedTaskExecutionPlan *resolve_task_execution_plan(
      const Context &context,
      const LaunchContextBuilder &launch_context);
  const Context::ResolvedTaskExecutionPlan *resolve_selected_task_execution_plan(
      const Context &context,
      const LaunchContextBuilder &launch_context);

  bool listgen_reuse_adaptive_{false};
  // Sparse-list reuse metadata describes one CUDA runtime, not one launch.
  // Dense kernels never take this lock. Sparse list generation/mutation holds
  // it only while checking state and enqueueing the corresponding task so
  // async host callers preserve submission order without a global launch lock.
  std::mutex sparse_list_mutex_;
  std::unordered_map<int, SparseListState> sparse_list_states_;
  SparseReplayTracker sparse_replay_tracker_;
  std::uint64_t sparse_replay_epoch_{0};
  bool sparse_graph_contract_{false};
  bool sparse_listgen_telemetry_enabled_{false};
  std::unordered_map<int, SparseListgenNodeStatistics>
      sparse_listgen_telemetry_;
  std::unordered_map<int, std::shared_ptr<const Context>> contexts_;
  const bool retain_ordinary_launch_buffers_;
  const std::size_t ordinary_launch_arg_ring_size_;
};

}  // namespace cuda
}  // namespace taichi::lang
