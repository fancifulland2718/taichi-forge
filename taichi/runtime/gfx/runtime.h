#pragma once
#include "taichi/runtime/snode_tree_id_registry.h"
#include "taichi/runtime/sparse_tree_admission.h"
#include "taichi/runtime/gfx/snode_tree_resources.h"
#include "taichi/runtime/gfx/shared_image_admission.h"
#include "taichi/runtime/native_ray_admission.h"
#include "taichi/runtime/native_resource.h"
#include "taichi/runtime/gfx/range_dispatch.h"
#include "taichi/runtime/submission_parameters.h"
#include "taichi/program/runtime_completion.h"
#include "taichi/util/lang_util.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <chrono>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "taichi/rhi/device.h"
#include "taichi/codegen/spirv/snode_struct_compiler.h"
#include "taichi/codegen/spirv/kernel_utils.h"
#include "taichi/program/compile_config.h"
#include "taichi/struct/snode_tree.h"
#include "taichi/program/snode_expr_utils.h"
#include "taichi/program/program_impl.h"
#include "taichi/program/kernel_launcher.h"
#include "taichi/runtime/vulkan_control_recipe.h"
#if defined(TI_WITH_VULKAN_POINTER)
#include "taichi/runtime/gfx/snode_allocator.h"
#endif

namespace taichi::lang {
class RuntimeStatistics;
class NativeAccelerationStructure;
namespace gfx {

inline constexpr size_t kGtmpBufferSize = 1024 * 1024;

using namespace taichi::lang::spirv;

using BufferType = TaskAttributes::BufferType;
using BufferInfo = TaskAttributes::BufferInfo;
using BufferBind = TaskAttributes::BufferBind;
using BufferInfoHasher = TaskAttributes::BufferInfoHasher;

using high_res_clock = std::chrono::high_resolution_clock;

// TODO: In the future this isn't necessarily a pointer, since DeviceAllocation
// is already a pretty cheap handle>
using InputBuffersMap =
    std::unordered_map<BufferInfo, DeviceAllocation *, BufferInfoHasher>;

class SNodeTreeManager;
class GfxRuntime;
class GraphReplayRegistry;
class KernelLauncher;

using ::taichi::lang::SparseTreeAdmission;
using ::taichi::lang::SparseTreeRegistration;
using SparseDiagnosticTreeMap = std::unordered_map<int, int>;
class SparseDiagnosticCollector;

TI_DLL_EXPORT uint64_t get_graph_replay_slot_saturation_fallbacks();

enum class GraphReplayLastPath : uint8_t {
  none,
  fallback,
  record,
  replay,
  patched_replay,
};

enum class GraphReplayFallbackReason : uint8_t {
  none,
  runtime_mode,
  insufficient_tasks,
  structural_unsupported,
  slot_saturated,
};

struct GraphReplayStats {
  uint64_t attempts{0};
  uint64_t recorded{0};
  uint64_t replayed{0};
  uint64_t patched{0};
  uint64_t fallbacks{0};
  uint64_t structural_fallbacks{0};
  uint64_t runtime_mode_fallbacks{0};
  uint64_t slot_saturation_fallbacks{0};
  uint64_t known_persistent_argument_bytes{0};
  uint64_t effect_reads{0};
  uint64_t effect_writes{0};
  uint64_t dependency_barriers{0};
  uint64_t exit_barriers{0};
  uint64_t barrier_deferrals{0};
  uint64_t rar_elisions{0};
  GraphReplayLastPath last_path{GraphReplayLastPath::none};
  GraphReplayFallbackReason last_fallback_reason{
      GraphReplayFallbackReason::none};
  bool fixed_secondary{false};
  uint64_t known_persistent_control_bytes{0};
};

class TI_DLL_EXPORT GraphReplayRegistration {
 public:
  ~GraphReplayRegistration();
  GraphReplayRegistration(const GraphReplayRegistration &) = delete;
  GraphReplayRegistration &operator=(const GraphReplayRegistration &) = delete;
  GraphReplayRegistration(GraphReplayRegistration &&) = delete;
  GraphReplayRegistration &operator=(GraphReplayRegistration &&) = delete;
  uint64_t replay_key() const noexcept {
    return replay_key_;
  }
  GraphReplayStats debug_stats() const;
  GraphReplayStats snapshot_stats() const;
  // Only fixed preparations expose this private native entry. Their command
  // and argument images are immutable until retirement.
  void launch_prepared() const;

 private:
  friend class GfxRuntime;
  GraphReplayRegistration(std::shared_ptr<GraphReplayRegistry> registry,
                          uint64_t replay_key);

  std::shared_ptr<GraphReplayRegistry> registry_;
  uint64_t replay_key_{0};
};

class CompiledTaichiKernel {
 public:
  struct RuntimeArrayArg {
    std::vector<int> indices;
    std::vector<int> data_ptr_indices;
    std::vector<int> grad_ptr_indices;
    uint32_t access{0};
    uint32_t grad_access{0};
  };

  enum class BufferBindingKind : uint8_t {
    Skip,
    ExtArrRw,
    Args,
    ArgPack,
    RetsRw,
    StaticRw,
    StaticLookupRw,
    ChunkedRwArray,
  };

  struct BufferBindingPlan {
    BufferBindingKind kind{BufferBindingKind::Skip};
    BufferInfo buffer;
    int binding{-1};
    uint32_t chunk_count{0};
    DeviceAllocation *static_alloc{nullptr};
    const std::vector<DeviceAllocation> *chunk_array{nullptr};
  };

  struct Params {
    const TaichiKernelAttributes *ti_kernel_attribs{nullptr};
    // Borrowed only during synchronous pipeline construction.
    const std::vector<std::vector<uint32_t>> *spirv_bins{nullptr};
    Device *device{nullptr};
    // Only referenced roots, keyed by the task's local root index. Unrelated
    // producer layouts need not exist when an offline kernel is loaded.
    std::vector<std::pair<int, DeviceAllocation *>> root_buffers;
    DeviceAllocation *global_tmps_buffer{nullptr};
    DeviceAllocation *hash_overflow_buffer{nullptr};
    std::shared_ptr<const SparseDiagnosticTreeMap> diagnostic_trees;
    DeviceAllocation *listgen_buffer{nullptr};
    size_t bound_listgen_entries{0};
    std::vector<SparseTaskResources> sparse_task_resources;
    std::vector<SparseTreeAdmission::PinnedUse> sparse_tree_uses;
    std::shared_ptr<SparseTreeAdmission::Permit> sparse_tree_permit;
#if defined(TI_WITH_VULKAN_POINTER)
    // B-3.b (2026-05): 路线 B 阶段开启 vulkan_pointer_independent_pool 后，
    // 每个走独立池的 pointer SNode 对应一块独立 DeviceAllocation；在这里打
    // 包传入，CompiledTaichiKernel 构造时按 sid 注册到 input_buffers_ 以供
    // descriptor set fallback 路径绑定。key = SNode id。默认 (OFF) 为空。
    std::vector<std::pair<int, DeviceAllocation *>> node_allocator_pool_buffers;
    // C-2.5 (2026-05): chunked allocator 的全部 chunk DeviceAllocation 列表。
    // key = SNode id；value = {chunk[0], chunk[1], ..., chunk[N-1]}。
    // 只在 max_chunks > 1 时填充；单 chunk allocator（含 Bump）走上面的
    // node_allocator_pool_buffers 单 buffer 路径。CompiledTaichiKernel 在
    // dispatch 时按 BufferBind.chunk_count>0 调 rw_buffer_array(N)。
    std::vector<std::pair<int, std::vector<DeviceAllocation>>>
        node_allocator_chunk_arrays;
#endif

    PipelineCache *backend_cache{nullptr};
    // Private resource views reuse immutable executable pipelines. Their
    // descriptor sets and buffer binding plans are always rebuilt separately.
    const CompiledTaichiKernel *shared_code{nullptr};
  };

  explicit CompiledTaichiKernel(const Params &ti_params);

  const TaichiKernelAttributes &ti_kernel_attribs() const;

  size_t num_pipelines() const;

  size_t get_args_buffer_size() const;
  size_t get_ret_buffer_size() const;

  Pipeline *bound_pipeline(int i, LaunchContextBuilder &context);
  std::vector<Pipeline *> bind_model_pipelines(LaunchContextBuilder &context);
  void collect_pipelines(std::set<Pipeline *> &out) const;
  ShaderResourceSet *get_cached_resource_set(int i);
  const std::vector<RuntimeArrayArg> &runtime_array_args() const {
    return runtime_array_args_;
  }
  const std::vector<std::vector<int>> &runtime_argpack_args() const {
    return runtime_argpack_args_;
  }
  const std::vector<BufferBindingPlan> &buffer_binding_plan(int i) const {
    return buffer_binding_plans_[i];
  }

  size_t required_listgen_capacity_entries() const noexcept {
    return required_listgen_capacity_entries_;
  }

  bool task_uses_listgen_buffer(int i) const noexcept {
    return task_uses_listgen_buffer_[i];
  }

  const SparseTaskResources &sparse_task_resources(int i) const {
    static const SparseTaskResources empty;
    return sparse_task_resources_.empty() ? empty : sparse_task_resources_[i];
  }

  const auto &sparse_tree_uses() const {
    return sparse_tree_uses_;
  }
  const auto &diagnostic_trees() const {
    return diagnostic_trees_;
  }
  void require_sparse_tree_access() const {
    if (sparse_tree_permit_)
      sparse_tree_permit_->submit([] {});
  }

  void set_listgen_buffer(DeviceAllocation *listgen_buffer) {
    input_buffers_[BufferInfo(BufferType::ListGen)] = listgen_buffer;
  }

  DeviceAllocation *get_buffer_bind(const BufferInfo &bind) {
    return input_buffers_[bind];
  }
  DeviceAllocation *get_buffer_bind(const BufferInfo &bind) const {
    const auto found = input_buffers_.find(bind);
    return found == input_buffers_.end() ? nullptr : found->second;
  }

  // C-2.5 (2026-05): retrieve all chunk DeviceAllocations for a chunked
  // NodeAllocatorPool binding. Returns nullptr if `bind` is not a chunked
  // pool. Key = sid stored in bind.root_id.
  const std::vector<DeviceAllocation> *get_chunk_array(
      const BufferInfo &bind) const {
    auto it = chunk_arrays_.find(bind);
    if (it == chunk_arrays_.end()) {
      return nullptr;
    }
    return &it->second;
  }

 private:
  TaichiKernelAttributes ti_kernel_attribs_;
  std::vector<TaskAttributes> tasks_attribs_;

  Device *device_;

  InputBuffersMap input_buffers_;
  // C-2.5 (2026-05): per-binding chunk DeviceAllocation lists for chunked
  // NodeAllocatorPool bindings. Empty when no SNode uses chunked allocator.
  std::unordered_map<BufferInfo, std::vector<DeviceAllocation>, BufferInfoHasher>
      chunk_arrays_;

  size_t args_buffer_size_{0};
  size_t ret_buffer_size_{0};
  std::vector<RuntimeArrayArg> runtime_array_args_;
  std::vector<std::vector<int>> runtime_argpack_args_;
  std::vector<std::vector<BufferBindingPlan>> buffer_binding_plans_;
  size_t required_listgen_capacity_entries_{0};
  std::vector<bool> task_uses_listgen_buffer_;
  std::vector<SparseTaskResources> sparse_task_resources_;
  std::vector<SparseTreeAdmission::PinnedUse> sparse_tree_uses_;
  std::shared_ptr<SparseTreeAdmission::Permit> sparse_tree_permit_;
  std::shared_ptr<const SparseDiagnosticTreeMap> diagnostic_trees_;
  std::vector<std::shared_ptr<Pipeline>> pipelines_;
  struct ModelPipelines {
    std::vector<uint32_t> spirv;
    std::map<std::vector<uint32_t>, std::unique_ptr<Pipeline>> variants;
  };
  std::vector<std::shared_ptr<ModelPipelines>> model_pipelines_;
  PipelineCache *backend_cache_;
  std::vector<std::unique_ptr<ShaderResourceSet>> cached_resource_sets_;
};

class TI_DLL_EXPORT GfxRuntime {
 public:
  struct Params {
    Device *device{nullptr};
    KernelProfilerBase *profiler{nullptr};
    // VS-1: Vulkan listgen scratch sizing. Defaults keep legacy 32 MiB.
    bool listgen_dynamic_size{false};
    int listgen_buffer_MB{0};
    // VS-2: opt-in descriptor cache plus deferred shader-buffer barriers.
    bool dispatch_cache{false};
    // VS-3: opt-in host-side current-list skip for Vulkan listgen tasks.
    bool listgen_reuse{false};
    // G-4: opt-in per-SNode adaptive downgrade for listgen reuse.
    bool listgen_reuse_adaptive{false};
    // G-1: opt-in ctx args/ret buffer ring with conservative fence-safe
    // recycling. Default OFF preserves legacy allocation behavior.
    bool ctx_buffer_ring{false};
    int ctx_buffer_ring_size{8};
    // G-2: opt-in command-list lazy submit. Default OFF preserves legacy
    // timeout behavior; debug mode can force launch-boundary submits when ON.
    bool cmdlist_lazy_submit{false};
    int cmdlist_max_dispatches{8};
    bool debug{false};
    uint32_t random_seed{0};
  };

  explicit GfxRuntime(const Params &params);
  // To make Pimpl + std::unique_ptr work
  ~GfxRuntime();

  using KernelHandle = lang::KernelLauncher::Handle;

  struct RegisterParams {
    TaichiKernelAttributes kernel_attribs;
    std::vector<std::vector<uint32_t>> task_spirv_source_codes;
    std::size_t num_snode_trees{0};
    std::vector<int> snode_tree_ids;
    // AOT-local root index -> this runtime's physical tree id. Empty keeps
    // the JIT/legacy identity mapping. Dependencies above use physical ids.
    std::vector<int> root_buffer_bindings;
    // Explicit module diagnostic domain; -1 retains the JIT global domain.
    int sparse_diagnostic_domain{-1};
    // AOT modules and loaded kernels share immutable host code storage.
    std::shared_ptr<const std::vector<std::vector<uint32_t>>>
        shared_task_spirv_source_codes;

    const std::vector<std::vector<uint32_t>> &spirv_codes() const {
      TI_ASSERT(!shared_task_spirv_source_codes ||
                task_spirv_source_codes.empty());
      return shared_task_spirv_source_codes ? *shared_task_spirv_source_codes
                                            : task_spirv_source_codes;
    }
  };

  KernelHandle register_taichi_kernel(RegisterParams params);
  KernelHandle register_taichi_kernel_resource_view(RegisterParams params,
                                                   KernelHandle code);
  std::size_t debug_unique_pipeline_count();

  // Called only after an explicit Program-side synchronize. Releases compiled
  // pipelines that statically bind the destroyed root allocation. Existing
  // replay registrations survive and can record again for unrelated graphs.
  void retire_snode_tree_kernels(int tree_id);
  std::size_t debug_registered_kernel_count();
  void debug_reset_sparse_listgen_statistics();
  SparseSNodeTreeListgenStatistics debug_sparse_listgen_statistics(
      const std::vector<int> &snode_ids, int tree_id = -1);

  void launch_kernel(KernelHandle handle, LaunchContextBuilder &host_ctx);

  struct GraphDispatch {
    KernelHandle handle;
    LaunchContextBuilder *host_ctx{nullptr};
    DevicePtr indirect_dispatch{kDeviceNullPtr};
    std::uint32_t source_dispatch_count{1};
    // Explicit physical task selection; distinct from a call-wide packet.
    std::vector<uint32_t> device_range_tasks;
    std::vector<NativeResourceUse> stateful_resources;
  };

  struct GraphRecordingOperation {
    GraphDispatch dispatch;
    // Cold-only append of an already-owned external command. Empty for kernels.
    std::function<void(Device *, CommandList *)> external;
    bool inline_recording{false};
    std::vector<std::pair<DeviceAllocation, ImageLayout>> images;
    bool graphics_queue{false};
    std::vector<std::uint64_t> graphics_pipelines;
    std::optional<std::vector<DeviceAllocation>> buffers;
    std::vector<std::uint64_t> ray_resources;
    std::string timing_path;
    // Actual accesses certified by a described native operation. true denotes
    // sampled-only access; absent metadata cannot authorize a borrowed image.
    std::optional<std::vector<std::pair<DeviceAllocation, bool>>> image_uses;
    std::vector<NativeResourceUse> stateful_resources;
  };

  using GraphStructuredStrategy = VulkanControlStrategy;

  struct GraphStructuredControl {
    DevicePtr predicate{kDeviceNullPtr};
    DevicePtr counter{kDeviceNullPtr};
    DevicePtr status{kDeviceNullPtr};
    std::size_t initial_dispatch_count{0};
    std::uint32_t max_iterations{0};
    bool has_status{false};
    bool execute_initial_dispatches{true};
    GraphStructuredStrategy strategy{GraphStructuredStrategy::automatic};
  };

  struct GraphStructuredResult {
    bool submitted{false};
    GraphStructuredStrategy strategy{GraphStructuredStrategy::automatic};
    std::uint32_t logical_iterations{0};
    std::int32_t predicate{0};
    std::int32_t counter{0};
    std::int32_t status{0};
    std::int32_t initial_status{0};
    std::uint32_t encoded_iterations{0};
    std::uint32_t indirect_dispatches{0};
    std::uint32_t controller_dispatches{0};
    std::uint32_t controller_invocations{0};
    std::uint32_t zero_dispatches{0};
    std::uint32_t control_bytes{0};
    std::uint32_t observation_bytes{0};
  };

  // Strict depth-2 while -> while replay descriptor. Dispatch boundaries are
  // cumulative indices in one flattened CompiledGraph:
  //
  //   [outer condition)
  //   [outer prefix)
  //   [inner initial condition)
  //   [inner body + condition)
  //   [outer suffix + next outer condition)
  //
  // The Vulkan implementation prepares every static dispatch once, records
  // one bounded command buffer, gates each outer iteration with conditional
  // rendering, and masks the inner loop with compact indirect dispatch.
  struct GraphNestedStructuredInnerControl {
    DevicePtr inner_predicate{kDeviceNullPtr};
    DevicePtr inner_counter{kDeviceNullPtr};
    DevicePtr inner_status{kDeviceNullPtr};
    std::size_t inner_condition_dispatch_begin{0};
    std::size_t inner_body_dispatch_begin{0};
    std::size_t inner_dispatch_end{0};
    std::uint32_t inner_max_iterations{0};
    std::uint32_t inner_chunk_size{0};
    bool inner_has_status{false};
  };

  struct GraphNestedStructuredControl {
    DevicePtr outer_predicate{kDeviceNullPtr};
    DevicePtr outer_counter{kDeviceNullPtr};
    DevicePtr outer_status{kDeviceNullPtr};
    std::size_t outer_condition_dispatch_count{0};
    std::uint32_t outer_max_iterations{0};
    bool outer_has_status{false};
    std::vector<GraphNestedStructuredInnerControl> inner_controls;
  };

  struct GraphNestedStructuredResult {
    bool submitted{false};
    std::uint32_t inner_region_count{0};
    std::uint32_t outer_logical_iterations{0};
    std::uint32_t outer_encoded_iterations{0};
    std::int32_t outer_initial_predicate{0};
    std::int32_t outer_final_predicate{0};
    std::int32_t outer_initial_counter{0};
    std::int32_t outer_final_counter{0};
    std::int32_t outer_initial_status{0};
    std::int32_t outer_final_status{0};
    std::vector<std::uint32_t> inner_logical_iterations;
    std::vector<std::uint32_t> inner_encoded_iterations;
    std::vector<std::int32_t> inner_initial_counters;
    std::vector<std::int32_t> inner_final_counters;
    std::vector<std::int32_t> inner_final_predicates;
    std::vector<std::int32_t> inner_initial_statuses;
    std::vector<std::int32_t> inner_final_statuses;
    std::uint32_t indirect_dispatches{0};
    std::uint32_t controller_dispatches{0};
    std::uint32_t controller_invocations{0};
    std::uint32_t zero_dispatches{0};
    std::uint32_t control_bytes{0};
    std::uint32_t observation_bytes{0};
  };

  struct GraphReplayExecutable {
    using AllocationMap =
        std::unordered_map<std::vector<int>,
                           DeviceAllocation,
                           hashing::Hasher<std::vector<int>>>;

    struct PreparedDispatch {
      CompiledTaichiKernel *kernel{nullptr};
      LaunchContextBuilder *host_ctx{nullptr};
      DeviceAllocation *args_buffer{nullptr};
      const AllocationMap *any_arrays{nullptr};
      DevicePtr indirect_dispatch{kDeviceNullPtr};
      std::vector<uint32_t> device_range_tasks;
    };

    struct CachedPreparedDispatch {
      AllocationMap any_arrays;
    };

    struct Slot {
      std::vector<std::unique_ptr<DeviceAllocationGuard>> args_buffers;
      std::vector<size_t> args_buffer_sizes;
      std::vector<std::unique_ptr<ShaderResourceSet>> resource_sets;
      std::vector<std::shared_ptr<void>> retained_owners;
      std::vector<std::unique_ptr<RangeDispatch>> range_dispatches;
      std::unique_ptr<DeviceAllocationGuard> structured_control_buffer;
      std::unique_ptr<DeviceAllocationGuard> structured_observation_buffer;
      std::size_t structured_control_bytes{0};
      std::size_t structured_observation_bytes{0};
      std::unique_ptr<ShaderResourceSet> structured_controller_resources;
      std::unique_ptr<ShaderResourceSet> structured_gate_resources;
      std::unique_ptr<ShaderResourceSet> structured_terminal_resources;
      std::unique_ptr<ShaderResourceSet> nested_outer_initial_resources;
      std::vector<std::unique_ptr<ShaderResourceSet>>
          nested_inner_controller_resources;
      std::vector<std::unique_ptr<ShaderResourceSet>>
          nested_inner_initial_resources;
      std::vector<std::unique_ptr<ShaderResourceSet>>
          nested_inner_terminal_resources;
      std::unique_ptr<ShaderResourceSet> nested_outer_terminal_resources;
      std::unique_ptr<Pipeline> structured_controller_pipeline;
      std::unique_ptr<Pipeline> structured_gate_pipeline;
      std::unique_ptr<Pipeline> structured_terminal_pipeline;
      std::unique_ptr<Pipeline> nested_outer_initial_pipeline;
      std::vector<std::unique_ptr<Pipeline>>
          nested_inner_controller_pipelines;
      std::vector<std::unique_ptr<Pipeline>> nested_inner_initial_pipelines;
      std::vector<std::unique_ptr<Pipeline>> nested_inner_terminal_pipelines;
      std::unique_ptr<Pipeline> nested_outer_terminal_pipeline;
      std::vector<std::array<uint32_t, 3>> structured_scalar_word_offsets;
      std::vector<uint32_t> structured_group_counts;
      std::vector<std::vector<uint32_t>> nested_group_counts;
      std::vector<bool> nested_has_status;
      bool structured_has_status{false};
      bool structured_nested{false};
      bool structured_outer_has_status{false};
      GraphStructuredStrategy structured_strategy{
          GraphStructuredStrategy::automatic};
      std::unique_ptr<CommandList> cmdlist;
      StreamSemaphore completion;
      std::vector<uint64_t> key;
      std::vector<uint64_t> structure_key;
      bool recorded{false};
    };

    // O4.3: keep this fixed. Bounded elastic growth removed rare fallbacks
    // without a repeatable throughput gain and caused a multi-GiB Vulkan
    // driver-memory high-water mark during graph churn.
    static constexpr size_t kReplaySlots = 8;

    Device *device{nullptr};
    std::vector<CachedPreparedDispatch> cached_prepared;
    std::vector<uint64_t> cached_prepare_key;
    std::vector<Slot> slots;
    size_t next_slot{0};

    void bind_device(Device *new_device);
    bool refresh_prepared_cache(const std::vector<uint64_t> &key,
                                std::vector<PreparedDispatch> &prepared);
    Slot *acquire_ready_slot(const std::vector<uint64_t> &key,
                             const std::vector<uint64_t> &structure_key,
                             bool wait_on_saturation);
    bool ready_for_retirement() const;
    uint64_t known_persistent_argument_bytes() const;
    uint64_t known_persistent_control_bytes() const;
    void reset();
  };

  struct GraphReplayState {
    GraphReplayExecutable executable;
    std::function<void()> fixed_submit;
    std::shared_ptr<std::vector<std::pair<std::string, StreamGpuTiming>>> fixed_gpu_timings;
    // Cold invalidation index. These roots are pinned by the command payload;
    // replay never revalidates or traverses the tree list.
    std::vector<int> fixed_snode_tree_ids;
    std::vector<std::uint64_t> fixed_graphics_pipelines;
    std::vector<std::uint64_t> fixed_ray_resources;
    std::uint64_t fixed_argument_bytes{0};
    std::uint64_t fixed_control_bytes{0};
    bool fixed_secondary{false};
    uint64_t attempts{0};
    uint64_t recorded{0};
    uint64_t replayed{0};
    uint64_t patched{0};
    uint64_t fallbacks{0};
    uint64_t structural_fallbacks{0};
    uint64_t runtime_mode_fallbacks{0};
    uint64_t slot_saturation_fallbacks{0};
    uint64_t effect_reads{0};
    uint64_t effect_writes{0};
    uint64_t dependency_barriers{0};
    uint64_t exit_barriers{0};
    uint64_t barrier_deferrals{0};
    uint64_t rar_elisions{0};
    GraphReplayLastPath last_path{GraphReplayLastPath::none};
    GraphReplayFallbackReason last_fallback_reason{
        GraphReplayFallbackReason::none};
    bool diagnostics_enabled{false};
    bool retirement_requested{false};
    uint64_t retirement_next{0};

    void reset();
  };

  bool try_launch_graph(const std::vector<GraphDispatch> &dispatches,
                        uint64_t replay_key,
                        RuntimeStatistics *statistics,
                        const GraphStructuredControl *structured_control =
                            nullptr,
                        GraphStructuredResult *structured_result = nullptr,
                        const GraphNestedStructuredControl *nested_control =
                            nullptr,
                        GraphNestedStructuredResult *nested_result = nullptr);
  std::unique_ptr<GraphReplayRegistration> register_graph_replay(
      uint64_t replay_token);
  bool owns_graph_replay_registration(
      const GraphReplayRegistration &registration) const;
  std::unique_ptr<GraphReplayRegistration> prepare_fixed_graph(
      const std::vector<GraphRecordingOperation> &operations,
      std::vector<std::shared_ptr<void>> owners,
      std::vector<int> snode_tree_ids = {},
      bool independent_graphics = false,
      std::shared_ptr<std::vector<std::pair<std::string, StreamGpuTiming>>> *timings = nullptr);
  // Scalar bits are embedded in each ordinary queue submission. The recorded
  // kernels, resource bindings and workspace remain owned by the Graph.
  struct FixedGraphParameters {
    std::vector<std::vector<SubmissionParameterPatch>> patches;
    std::shared_ptr<std::vector<SubmissionParameterValue>> values;
  };
  std::unique_ptr<GraphReplayRegistration> prepare_parameterized_graph(
      const std::vector<GraphRecordingOperation> &operations,
      const std::shared_ptr<FixedGraphParameters> &parameters);
  // Cold per-instance state shared by the instance's initialization/replay
  // segments. Allocation is lazy; initialization is recorded once, after all
  // segments are prepared, and must precede their first execution.
  class FixedGraphWorkspace;
  class SparseDiagnosticSnapshot {
   public:
    // Called after its exact completion, before its slot is reused. Mapping
    // host-visible memory submits no work and never reads the live tree/pool.
    void observe();
    std::size_t bytes() const;

   private:
    friend class FixedGraphWorkspace;
    DeviceAllocationUnique storage_;
    struct Source {
      std::shared_ptr<const SparseDiagnosticTreeMap> trees;
      int root{-1};
      int snode{-1};
    };
    std::vector<Source> sources_;
    std::shared_ptr<SparseDiagnosticCollector> collector_;
  };
  class FixedGraphWorkspace {
   public:
    void record_initialization(CommandList &commands);
    std::size_t bytes() const;
    bool has_sparse_diagnostics() const {
      return !diagnostics_.empty() || !hash_watches_.empty();
    }
    std::shared_ptr<SparseDiagnosticSnapshot> record_diagnostic_snapshot(
        CommandList &commands) const;
    std::vector<RuntimeCompletion> shared_resource_dependencies() const;
    bool has_field_dependencies() const {
      return has_field_dependencies_;
    }
    // Called only after the owning instance's exact prefix and recordings
    // retire. Resource storage may remain referenced by released C API handles.
    void retire_shared_image_loans();
    void retire_shared_ray_loans(const RuntimeCompletion &prefix);
    void retire_shared_sparse_loans(const RuntimeCompletion &prefix);

   private:
    friend class GfxRuntime;
    FixedGraphWorkspace(Device *device,
                        uint32_t random_seed,
                        std::shared_ptr<SparseDiagnosticCollector> collector)
        : device_(device),
          random_seed_(random_seed),
          diagnostic_collector_(std::move(collector)) {
    }
    Device *device_;
    uint32_t random_seed_;
    std::shared_ptr<DeviceAllocationGuard> global_tmps_;
    struct PrivateDiagnostic {
      DeviceAllocationUnique buffer;
      std::shared_ptr<const SparseDiagnosticTreeMap> trees;
    };
    std::unordered_map<DeviceAllocationId, PrivateDiagnostic> diagnostics_;
    struct PrivateHashWatch {
      int root;
      int snode;
      DevicePtr count;
      DevicePtr active;
      DevicePtr tombstone;
    };
    std::vector<PrivateHashWatch> hash_watches_;
    std::shared_ptr<SparseDiagnosticCollector> diagnostic_collector_;
    DeviceAllocation *diagnostic_buffer(
        const CompiledTaichiKernel &kernel) const;
    struct PrivateImage {
      DeviceAllocation allocation;
      ImageLayout initial;
      ImageLayout boundary;
      std::shared_ptr<void> owner;
    };
    std::unordered_map<DeviceAllocationId, PrivateImage> private_images_;
    std::unordered_map<const NativeAccelerationStructure *,
                       std::shared_ptr<NativeAccelerationStructure>> qualified_as_;
    // Command payloads retain this workspace until their exact final prefix
    // retires. Entries in the admission index only have weak reverse edges.
    std::shared_ptr<SharedImageAdmission<RuntimeCompletion>::Loan> shared_images_;
    std::unordered_map<DeviceAllocationId, SharedImageUse> shared_image_uses_;
    std::shared_ptr<NativeRayAdmission::Loan> shared_rays_;
    std::shared_ptr<SparseTreeAdmission::Loan> shared_sparse_;
    std::vector<RuntimeResourceHandle> shared_sparse_identities_;
    std::vector<int> shared_sparse_tree_ids_;
    std::unordered_map<const NativeRayResourceRegistration *, SharedResourceUse>
        shared_ray_uses_;
    std::shared_ptr<GraphReplayRegistry> shared_resource_bridge_;
    std::shared_ptr<RuntimeFaultDomain> shared_resource_fault_;
    bool initialization_recorded_{false};
    bool has_field_dependencies_{false};
  };
  std::shared_ptr<FixedGraphWorkspace> create_fixed_graph_workspace();
  // Cold reservation of the complete selected kernel storage closure. Sparse
  // payload effects are not inferred from listgen: every tree is exclusive.
  void prepare_fixed_shared_sparse_resources(
      const std::shared_ptr<FixedGraphWorkspace> &workspace,
      const std::vector<KernelHandle> &kernels,
      const std::shared_ptr<RuntimeFaultDomain> &owner);
  struct SharedImage {
    RuntimeResourceHandle handle;
    DeviceAllocation allocation;
    std::shared_ptr<void> owner;  // Existing Texture registry lease facade.
    // Explicit whole-image subresource contract for the first consumer.
    bool depth_aspect{false};
    std::uint32_t base_mip{0}, mip_count{1};
    std::uint32_t base_layer{0}, layer_count{1};
    SharedImageUse access{SharedImageUse::read};
  };
  void register_managed_image(DeviceAllocation image, RuntimeResourceHandle handle);
  void prepare_fixed_shared_images(
      const std::shared_ptr<FixedGraphWorkspace> &workspace,
      const std::vector<SharedImage> &images,
      const std::shared_ptr<RuntimeFaultDomain> &owner);
  std::shared_ptr<NativeRayResourceRegistration> register_ray_resource(
      const std::shared_ptr<RuntimeFaultDomain> &owner);
  NativeRayAdmission::OrdinaryScope ordinary_ray_scope() {
    return shared_ray_admission_->ordinary_scope();
  }
  void require_ray_uses(const std::vector<NativeResourceUse> &uses);
  std::shared_ptr<NativeRayAdmission::Permit> prepare_ray_uses(
      const std::vector<NativeResourceUse> &uses);
  void prepare_fixed_shared_ray_resources(
      const std::shared_ptr<FixedGraphWorkspace> &workspace,
      const std::vector<NativeResourceUse> &uses,
      const std::shared_ptr<RuntimeFaultDomain> &owner);
  bool has_fixed_shared_ray_access(
      const std::shared_ptr<FixedGraphWorkspace> &workspace,
      const NativeResourceUse &use) const;

  // Cold-only admission of an allocation owned exclusively by this instance.
  // The caller proves privacy; external/borrowed image objects are not eligible.
  // All phases use one boundary layout without consulting the default queue.
  void prepare_fixed_private_image(
      const std::shared_ptr<FixedGraphWorkspace> &workspace,
      DeviceAllocation image,
      ImageLayout boundary,
      std::shared_ptr<void> owner);
  // Caller proves the full TLAS/BLAS closure is private or has qualified live
  // admission. The workspace retains exactly that cold binding identity.
  void prepare_fixed_acceleration_structure(
      const std::shared_ptr<FixedGraphWorkspace> &workspace,
      std::shared_ptr<NativeAccelerationStructure> resource);
  // Produce immutable commands for a caller-owned compute queue. Images must
  // be registered as private resources with this workspace before recording.
  // No default-queue submit, registration or replay closure is created. The
  // caller owns code/runtime retirement and must retain the returned payload
  // through every use of its primary command list.
  std::shared_ptr<GraphReplayExecutable::Slot> prepare_fixed_commands(
      const std::vector<GraphRecordingOperation> &operations,
      std::unique_ptr<CommandList> commands,
      const std::shared_ptr<FixedGraphWorkspace> &workspace,
      std::vector<std::shared_ptr<void>> owners,
      std::vector<int> snode_tree_ids = {});
  // The same selected controller, recorded into a caller-owned primary list.
  // Exactly one control description must be present. No registration or submit
  // touches the default queue; workspace and payload belong to the caller.
  std::shared_ptr<GraphReplayExecutable::Slot> prepare_fixed_control_commands(
      const std::vector<GraphDispatch> &dispatches,
      const GraphStructuredControl *control,
      const GraphNestedStructuredControl *nested_control,
      std::unique_ptr<CommandList> commands,
      const std::shared_ptr<FixedGraphWorkspace> &workspace,
      std::vector<std::shared_ptr<void>> owners,
      std::vector<int> snode_tree_ids = {});
  // Record the existing GPU-controlled strategy without executing it. Contexts
  // are cold-only; owners retain code and external storage through retirement.
  std::unique_ptr<GraphReplayRegistration> prepare_fixed_structured_graph(
      const std::vector<GraphDispatch> &dispatches,
      const GraphStructuredControl &control,
      std::vector<std::shared_ptr<void>> owners,
      std::vector<int> snode_tree_ids = {});
  std::unique_ptr<GraphReplayRegistration>
  prepare_fixed_nested_structured_graph(
      const std::vector<GraphDispatch> &dispatches,
      const GraphNestedStructuredControl &control,
      std::vector<std::shared_ptr<void>> owners,
      std::vector<int> snode_tree_ids = {});
  void launch_prepared_graph(std::uint64_t replay_key);
  void retire_graphics_pipeline_recordings(std::uint64_t pipeline);
  void retire_ray_resource_recordings(std::uint64_t resource);

  void buffer_copy(DevicePtr dst, DevicePtr src, size_t size);
  void copy_image(DeviceAllocation dst,
                  DeviceAllocation src,
                  const ImageCopyParams &params);

  DeviceAllocation create_image(const ImageParams &params);
  void track_image(DeviceAllocation image, ImageLayout layout);
  void untrack_image(DeviceAllocation image);
  void transition_image(DeviceAllocation image, ImageLayout layout);

  void synchronize();

  StreamSemaphore flush();
  StreamSemaphore record_completion_semaphore();
  StreamSemaphore flush_if_pending();
  bool try_submit_pending();
  void begin_submission_batch();
  StreamSemaphore end_submission_batch();
  StreamGpuTiming begin_gpu_timing();
  void end_gpu_timing(const StreamGpuTiming &timing);
  bool has_pending_command_list() const {
    std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
    return current_cmdlist_ != nullptr;
  }

  Device *get_ti_device() const;

  PipelineCache *get_backend_cache() const;
  const std::map<std::string, std::string> &pipeline_cache_diagnostics() const {
    return pipeline_cache_diagnostics_;
  }

  void add_root_buffer(size_t root_buffer_size);

  std::vector<int> allocate_aot_root_buffers(const std::vector<size_t> &sizes);
  std::vector<int> allocate_aot_snode_trees(
      const std::vector<SNodeTreeResourceSource> &sources);

  SNodeTreeIdRegistry &snode_tree_id_registry() {
    return snode_tree_id_registry_;
  }
  // Ordinary AOT modules own these registrations and roots. Synchronizes
  // their submitted work before retirement; not a native Graph ownership API.
  void release_aot_resources(const std::vector<KernelHandle> &kernels,
                             const std::vector<int> &roots);

  // Install a root buffer at the generation-safe Program SNodeTree id. The
  // indexed overload permits an explicitly destroyed slot to be reused
  // without changing the root binding seen by compiled kernels.
  void add_root_buffer(int root_id, size_t root_buffer_size);

  void remove_root_buffer(int root_id);

  void materialize_snode_tree_resources(int root_id,
                                        const SNodeTreeResources &resources);

  void update_listgen_buffer_for_snode_tree(
      const CompiledSNodeStructs &compiled_structs);

  DeviceAllocation *get_root_buffer(int id) const;

  size_t get_root_buffer_size(int id) const;

  void enqueue_compute_op_lambda(
      std::function<void(Device *device, CommandList *cmdlist)> op,
      const std::vector<ComputeOpImageRef> &image_refs);

  // Submit one graphics command list between two compute-stream completion
  // points. Vulkan may select a compute-only queue family, so graphics work
  // must never be recorded into current_cmdlist_. The next compute submission
  // carries the graphics dependency, keeping kernels, RuntimeCompletion, and
  // resource retirement ordered without a bridge-only submit or host wait.
  StreamSemaphore enqueue_graphics_op_lambda(
      std::function<void(GraphicsDevice *device, CommandList *cmdlist)> op,
      const std::vector<ComputeOpImageRef> &image_refs,
      const std::vector<std::uint64_t> &replay_key = {});

  void invalidate_graphics_command_replay();

  std::unordered_map<std::string, std::uint64_t>
  debug_graphics_command_replay_stats() const;

  bool used_in_kernel(DeviceAllocationId id) {
    std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
    return ndarrays_in_use_.count(id) > 0 || argpacks_in_use_.count(id) > 0;
  }

  static std::pair<const lang::StructType *, size_t>
  get_struct_type_with_data_layout(const lang::StructType *old_ty,
                                   const std::string &layout);

  static std::tuple<const lang::StructType *, size_t, size_t>
  get_struct_type_with_data_layout_impl(const lang::StructType *old_ty,
                                        const std::string &layout);

 private:
  friend class taichi::lang::gfx::SNodeTreeManager;
  friend class GraphReplayRegistry;
  friend class KernelLauncher;

  // GfxRuntime owns a single mutable command-recording state (command list,
  // barriers, descriptor caches, temporary buffers, image layouts, and graph
  // replay tables). Public host API calls may arrive from different Python
  // threads, so they must not mutate that state concurrently. Recursive
  // locking is intentional: public operations compose other public operations
  // (for example copy_image -> transition_image and synchronize -> flush).
  // Replay registrations can outlive the runtime. Share this one gate with
  // their registry, rather than nesting registry -> runtime locks against an
  // open submission batch (runtime -> registry).
  std::shared_ptr<std::recursive_mutex> host_api_mutex_owner_{
      std::make_shared<std::recursive_mutex>()};
  std::recursive_mutex &host_api_mutex_{*host_api_mutex_owner_};
  SharedImageAdmission<RuntimeCompletion> shared_image_admission_{host_api_mutex_owner_};
  std::shared_ptr<NativeRayAdmission> shared_ray_admission_{
      std::make_shared<NativeRayAdmission>(host_api_mutex_owner_)};
  std::shared_ptr<NativeRayResourceRegistration::Registry> ray_identities_;
  std::shared_ptr<SparseTreeAdmission> shared_sparse_admission_{
      std::make_shared<SparseTreeAdmission>(host_api_mutex_owner_)};
  // These IDs never leave this runtime's admission table. Public imports
  // resolve actual kernel owners rather than accepting a caller-supplied ID.
  std::shared_ptr<SparseTreeRegistration::Registry> sparse_identities_{
      std::make_shared<SparseTreeRegistration::Registry>(1)};
  struct SparseTreeStorage {
    size_t listgen_entries{0};
    std::shared_ptr<SparseTreeRegistration> registration;
    std::shared_ptr<DeviceAllocationGuard> root;
#if defined(TI_WITH_VULKAN_POINTER)
    std::unordered_map<int, std::unique_ptr<DeviceNodeAllocator>> allocators;
#endif
  };
  std::unordered_map<int, std::shared_ptr<SparseTreeStorage>>
      sparse_tree_storage_;
  std::vector<SparseTreeAdmission::PinnedUse> bind_sparse_trees(
      const std::vector<int> &trees) const;
  void require_sparse_tree_access(int tree) const;
  void restore_shared_sparse_access(
      const RuntimeCompletion &prefix,
      const std::shared_ptr<RuntimeFaultDomain> &owner,
      const std::vector<int> &trees);
  void restore_shared_ray_access(const RuntimeCompletion &prefix,
                                const std::shared_ptr<RuntimeFaultDomain> &owner);
  std::vector<NativeRayAdmission::PinnedUse> bind_ray_uses(
      const std::vector<NativeResourceUse> &uses) const;
  std::vector<NativeResourceUse> collect_kernel_ray_uses(
      const CompiledTaichiKernel &kernel, const LaunchContextBuilder &context);
  void preflight_kernel_ray_resources(const CompiledTaichiKernel &kernel,
                                       const LaunchContextBuilder &context);
  // No lifetime owners here. Texture destruction removes its immutable
  // registry identity, after the last ordinary/domain payload releases it.
  std::unordered_map<DeviceAllocationId, RuntimeResourceHandle> managed_images_;
  // Raw VkImage aliases are disallowed while shared, and pre-existing aliases
  // exclude admission. This is a cold tracker, not a second generation clock.
  std::unordered_map<DeviceAllocationId, std::uint64_t> image_storage_keys_;
  std::uint64_t image_storage_key(DeviceAllocation image) const;
  void require_image_access(DeviceAllocation image, SharedImageUse use);
  void preflight_kernel_images(const CompiledTaichiKernel &kernel,
                               const LaunchContextBuilder &context);


  // A graphics submission consumes the compute tail. Its signal is carried
  // by the next real compute submission (or an explicit completion marker),
  // rather than a separate bridge-only queue submission.
  StreamSemaphore latest_compute_completion_;
  StreamSemaphore pending_graphics_completion_;
  StreamSemaphore submit_compute_commands(CommandList *commands);
  StreamSemaphore submit_graphics_commands(
      GraphicsDevice *device,
      CommandList *commands,
      const StreamSemaphore *fork_predecessor = nullptr);
  bool graphics_submission_used_{false};

  // Feasibility proof for an exact-binding graphics command-list set. The set
  // is intentionally fixed at two: this covers the qualified two-packet
  // fixed-binding burst without allowing binding churn to grow driver-owned
  // command buffers without bound. Compute/graphics dependency signals remain
  // per submission and are never retained as part of the recorded commands.
  struct RetainedGraphicsCommandReplay {
    static constexpr std::size_t kSlotCapacity = 2;
    struct Slot {
      std::unique_ptr<CommandList> command_list;
      StreamSemaphore completion;
    };
    std::vector<std::uint64_t> key;
    std::vector<DeviceAllocation> images;
    std::array<Slot, kSlotCapacity> slots;
    std::size_t next_slot{0};
    bool prewarmed{false};
    std::uint64_t attempts{0};
    std::uint64_t prewarms{0};
    std::uint64_t records{0};
    std::uint64_t replays{0};
    std::uint64_t fallbacks{0};
    std::uint64_t busy_fallbacks{0};
    std::uint64_t binding_misses{0};
    std::uint64_t layout_misses{0};
    std::uint64_t graphics_submissions{0};
    std::uint64_t bridge_submissions{0};
    std::uint64_t bridge_failures{0};
    std::uint64_t submit_failures{0};
    std::uint64_t invalidations{0};
    std::uint64_t peak_slots{0};
    std::uint64_t last_path{0};
  } retained_graphics_replay_;

  void invalidate_graphics_command_replay_locked(
      DeviceAllocation image = kDeviceNullAllocation);

  void ensure_current_cmdlist();
  void submit_current_cmdlist_if_timeout();

  void init_nonroot_buffers();
  KernelHandle register_taichi_kernel_impl(RegisterParams params,
                                          const CompiledTaichiKernel *shared_code);
  void ensure_listgen_buffer_bytes(size_t requested_bytes,
                                   const char *reason);
  void ensure_listgen_capacity_entries(size_t requested_entries,
                                       const char *reason);
  void ensure_listgen_capacity_for_kernel(const CompiledTaichiKernel &kernel);
  void insert_pending_dispatch_barriers();
  void add_pending_dispatch_barrier(DeviceAllocation alloc);
  void clear_pending_dispatch_barriers();
  int64 get_sparse_list_version(SNodeResourceId snode_id) const;
  struct SparseListState;
  void record_sparse_list_reuse_sample(SparseListState &state,
                                       bool would_skip) const;
  bool sparse_list_task_is_current(const TaskAttributes &attribs,
                                   const SparseTaskResources &resources);
  void mark_sparse_list_task_launched(const TaskAttributes &attribs,
                                      const SparseTaskResources &resources);
  void invalidate_sparse_list_cache(SNodeResourceId mutation);
  void retire_sparse_tree_state(int tree_id);
  void clear_sparse_list_cache_resident();
  void check_hash_overflow_counters();
  void synchronize_impl(bool check_hash_overflow);
  void retire_graph_replay(uint64_t replay_token);
  GraphReplayStats debug_graph_replay_stats(uint64_t replay_token);
  GraphReplayStats snapshot_graph_replay_stats(uint64_t replay_token);
  void collect_ready_graph_replays(std::size_t max_polls);
  struct FixedSparseReplayResources;
  GraphReplayState record_fixed_graph(
      const std::vector<GraphRecordingOperation> &operations,
      std::vector<std::shared_ptr<void>> owners,
      std::vector<int> snode_tree_ids,
      bool independent_graphics,
      bool timings,
      std::shared_ptr<GraphReplayExecutable::Slot> detached = {},
      std::unique_ptr<CommandList> commands = {},
      const std::shared_ptr<FixedGraphWorkspace> &workspace = {},
      const std::shared_ptr<FixedGraphParameters> &parameters = {});
  void prepare_fixed_sparse_resources(
      FixedSparseReplayResources &resources,
      std::vector<std::shared_ptr<void>> &owners);
  void prepare_detached_kernel_workspace(
      const CompiledTaichiKernel &kernel,
      const LaunchContextBuilder &context,
      const std::shared_ptr<FixedGraphWorkspace> &workspace);
  void bind_graph_task_images(
      const GraphReplayExecutable::PreparedDispatch &dispatch,
      int task_index,
      ShaderResourceSet *resources,
      const std::function<void(DeviceAllocation, ImageLayout)> &record_image_use);
  void attach_fixed_sparse_resources(GraphReplayState &state,
                                     FixedSparseReplayResources resources);
  std::unique_ptr<GraphReplayRegistration> prepare_fixed_control_graph(
      const std::vector<GraphDispatch> &dispatches,
      const GraphStructuredControl *control,
      const GraphNestedStructuredControl *nested_control,
      std::vector<std::shared_ptr<void>> owners,
      std::vector<int> snode_tree_ids);
  bool launch_graph_impl(const std::vector<GraphDispatch> &dispatches,
                         uint64_t replay_key,
                         RuntimeStatistics *statistics,
                         const GraphStructuredControl *structured_control,
                         GraphStructuredResult *structured_result,
                         const GraphNestedStructuredControl *nested_control,
                         GraphNestedStructuredResult *nested_result,
                         bool prepare_only,
                         DeviceAllocation *fixed_listgen = nullptr,
                         GraphReplayState *detached_state = nullptr,
                         std::unique_ptr<CommandList> commands = {},
                         const std::shared_ptr<FixedGraphWorkspace> &workspace = {});

  struct HashOverflowWatch {
    int root_id{-1};
    int snode_id{-1};
    size_t overflow_byte_offset{0};
    size_t active_byte_offset{0};
    size_t tombstone_byte_offset{static_cast<size_t>(-1)};
  };

  Device *device_{nullptr};
  KernelProfilerBase *profiler_;

  std::unique_ptr<PipelineCache> backend_cache_{nullptr};
  std::string pipeline_cache_path_;
  std::map<std::string, std::string> pipeline_cache_diagnostics_;

  // Fixed Graph command payloads share root allocations until their last
  // parent command retires, independently of the active tree table.
  std::vector<std::shared_ptr<DeviceAllocationGuard>> root_buffers_;
  SNodeTreeIdRegistry snode_tree_id_registry_;
  std::unique_ptr<DeviceAllocationGuard> global_tmps_buffer_;
  std::unique_ptr<DeviceAllocationGuard> hash_overflow_buffer_;
  struct SparseDiagnosticDomain {
    std::unique_ptr<DeviceAllocationGuard> buffer;
    std::shared_ptr<SparseDiagnosticTreeMap> source_to_runtime_tree;
  };
  std::shared_ptr<SparseDiagnosticCollector> sparse_diagnostic_collector_;
  // Keyed by the first reserved module root. Ordinary execution only uses
  // the cold-bound buffer; synchronization reads all records in one batch.
  std::unordered_map<int, SparseDiagnosticDomain> sparse_diagnostic_domains_;
  // Fixed recordings retain the version they bind. Growth publishes a new
  // version without invalidating commands that still own the old allocation.
  std::shared_ptr<DeviceAllocationGuard> listgen_buffer_;
  bool listgen_dynamic_size_{false};
  bool listgen_explicit_size_{false};
  size_t listgen_initial_buffer_size_{0};
  size_t listgen_buffer_size_{0};
  size_t listgen_capacity_entries_{0};
  bool listgen_buffer_used_{false};
  bool dispatch_cache_{false};
  bool listgen_reuse_{false};
  struct SparseListState {
    int64 dirty_epoch{0};
    int64 clean_epoch{-1};
    int64 global_dirty_seen{-1};
    int64 version{0};
    int64 clean_parent_version{-1};
    SNodeResourceId parent_snode_id;
    std::uint64_t adaptive_window_bits{0};
    int adaptive_window_size{0};
    int adaptive_hit_count{0};
    bool adaptive_disabled{false};
  };
  bool listgen_reuse_adaptive_{false};
  SNodeResourceTreeMap snode_resource_trees_;
  std::unordered_map<SNodeResourceId, SparseListState, SNodeResourceIdHash>
      sparse_list_states_;
  bool sparse_listgen_telemetry_enabled_{false};
  std::unordered_map<SNodeResourceId, SparseListgenNodeStatistics, SNodeResourceIdHash>
      sparse_listgen_telemetry_;
  std::unordered_map<SNodeResourceId,
                     std::unordered_set<SNodeResourceId, SNodeResourceIdHash>,
                     SNodeResourceIdHash> child_lists_by_parent_;
  int64 sparse_list_global_dirty_epoch_{0};
  SNodeResourceId resident_sparse_list_snode_id_;
  std::vector<HashOverflowWatch> hash_overflow_watches_;
  bool hash_overflow_buffer_bound_{false};
  bool hash_overflow_error_reported_{false};
  std::unordered_map<uint64_t, GraphReplayState> graph_replay_states_;
  // Intrusive retirement queue: registration destruction must not allocate or
  // impose a synthetic cap while releasing potentially large replay state.
  uint64_t graph_replay_retirement_head_{0};
  uint64_t graph_replay_retirement_tail_{0};
  std::size_t graph_replay_retirement_count_{0};
  std::shared_ptr<GraphReplayRegistry> graph_replay_registry_;
  uint64_t next_graph_replay_registration_id_{1};
  bool pending_dispatch_global_barrier_{false};
  std::vector<DeviceAllocation> pending_dispatch_barrier_buffers_;
  std::unordered_set<DeviceAllocationId> pending_dispatch_barrier_buffer_ids_;

  std::vector<std::unique_ptr<DeviceAllocationGuard>> ctx_buffers_;

  // G-1: ctx args/ret buffer ring. Three-stage to be GPU-safe:
  //   pending_pool_   : in-flight on current_cmdlist_ (recording)
  //   submitted_pool_ : submitted to stream, GPU may still be using; entries
  //                     carry an optional completion token when backend exposes
  //                     one (Vulkan submit fence)
  //   free_pool_      : safe to reuse (filled after token completion or sync)
  // Each entry is keyed by (size, usage). Pool cap drops oldest free entries.
  struct PooledBuffer {
    std::unique_ptr<DeviceAllocationGuard> guard;
    size_t size{0};
    AllocUsage usage{AllocUsage::None};
    StreamSemaphore completion;
  };
  size_t buffer_pool_capacity_{64};
  bool ctx_buffer_ring_enabled_{false};
  size_t ctx_buffer_ring_size_{8};
  std::vector<PooledBuffer> pending_pool_;
  std::vector<PooledBuffer> submitted_pool_;
  std::vector<PooledBuffer> free_pool_;

  // Try to take a buffer from free_pool_ matching (size, usage). Returns
  // nullptr if pool disabled or no match.
  std::unique_ptr<DeviceAllocationGuard> try_take_pooled_buffer(
      size_t size,
      AllocUsage usage);
  std::unique_ptr<DeviceAllocationGuard> acquire_ctx_buffer(size_t size,
                                                            AllocUsage usage);
  size_t count_pooled_buffers(size_t size, AllocUsage usage) const;
  bool ctx_buffer_pool_enabled() const;
  // Move pending_pool_ -> submitted_pool_ (called on flush), tagging all
  // entries with the submission completion token returned by Stream::submit().
  void flush_pending_pool_to_submitted(StreamSemaphore completion);
  // Move already completed submitted entries to free_pool_ without blocking.
  size_t recycle_completed_pools_to_free();
  // Wait only for the oldest submitted buffer of the requested size/usage if
  // the backend exposes a completion token. Returns false if unsupported.
  bool wait_for_oldest_submitted_buffer(size_t size, AllocUsage usage);
  // Move submitted_pool_ + pending_pool_ -> free_pool_ (called after wait_idle).
  void recycle_pools_to_free();

  std::unique_ptr<CommandList> current_cmdlist_{nullptr};
  high_res_clock::time_point current_cmdlist_pending_since_;
  size_t current_cmdlist_dispatch_count_{0};
  size_t submission_batch_depth_{0};  // Protected by host_api_mutex_.
  bool cmdlist_lazy_submit_enabled_{false};
  size_t cmdlist_lazy_submit_min_dispatches_{8};
  bool debug_mode_{false};
  uint32_t random_seed_{0};

  std::unordered_map<int, std::unique_ptr<CompiledTaichiKernel>> ti_kernels_;
  std::unordered_map<int, std::vector<int>> ti_kernel_snode_tree_ids_;
  int next_ti_kernel_id_{0};

  std::unordered_map<DeviceAllocation *, size_t> root_buffers_size_map_;
  std::unordered_map<DeviceAllocationId, ImageLayout> last_image_layouts_;
  // Invalidate recorded entry-layout preparation only on a real layout change.
  // Stable secondary replay never scans its image bindings.
  std::uint64_t image_layout_epoch_{1};
  void set_tracked_image_layout(DeviceAllocationId image, ImageLayout layout);
  std::unordered_map<DeviceAllocationId, ImageSamplerConfig>
      image_sampler_configs_;
  // [Note] Why do we need to track ndarrays that are in use?
  // Since we separate cmdlist is async, taichi needs a way to know whether
  // ndarrays are still used by pending kernels to be executed. So we use
  // ndarray_in_use_ to track this so that we can free memory allocated for
  // ndarray whenever it's safe to do so.
  std::unordered_set<DeviceAllocationId> ndarrays_in_use_;
  std::unordered_set<DeviceAllocationId> argpacks_in_use_;
};

GfxRuntime::RegisterParams run_codegen(
    Kernel *kernel,
    Arch arch,
    const DeviceCapabilityConfig &caps,
    const std::vector<CompiledSNodeStructs> &compiled_structs,
    const CompileConfig &compile_config);

}  // namespace gfx
}  // namespace taichi::lang
