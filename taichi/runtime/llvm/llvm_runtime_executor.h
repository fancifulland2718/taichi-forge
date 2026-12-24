#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <vector>

#ifdef TI_WITH_LLVM

#include "taichi/rhi/llvm/llvm_device.h"
#include "taichi/runtime/llvm/snode_tree_layout.h"
#include "taichi/runtime/llvm/snode_tree_buffer_manager.h"
#include "taichi/runtime/snode_tree_id_registry.h"
#include "taichi/runtime/sparse_tree_admission.h"
#include "taichi/runtime/llvm/sparse_runtime_view.h"
#include "taichi/runtime/llvm/llvm_context.h"
#include "taichi/struct/snode_tree.h"
#include "taichi/program/compile_config.h"
#include "taichi/program/sparse_runtime_statistics.h"

#include "taichi/system/threading.h"

#define TI_RUNTIME_HOST
#include "taichi/program/context.h"
#undef TI_RUNTIME_HOST

namespace taichi::lang {

struct CUDAKernelArtifact;
class HostMemoryPool;
struct HostMemoryPoolStats;

namespace cuda {
class CudaDevice;
}  // namespace cuda

namespace amdgpu {
class AmdgpuDevice;
}  // namespace amdgpu

namespace cpu {
class CpuDevice;
}  // namespace cpu

class LlvmRuntimeExecutor {
 public:
  struct CpuSparseListgenWork {
    bool available{false};
    std::uint64_t scanned_elements{0};
    std::uint64_t emitted_elements{0};
    bool parallel{false};
    bool reused{false};
  };

  LlvmRuntimeExecutor(CompileConfig &config, KernelProfilerBase *profiler);
  LlvmRuntimeExecutor(CompileConfig &config,
                      KernelProfilerBase *profiler,
                      bool compile_only);
  virtual ~LlvmRuntimeExecutor();
  /**
   * Initializes the runtime system for LLVM based backends.
   */
  void materialize_runtime(KernelProfilerBase *profiler,
                           uint64 **result_buffer_ptr);
  // Cold executable registration only. CUDA random state is prepared once,
  // before a launch/capture can consume it; ordinary replay does not call this.
  void prepare_runtime_state(std::uint32_t state);
  // Explicit cold retirement lets an unpublished owner's caller preserve its
  // first initialization error if cleanup also fails. Destruction after a
  // successful finalize does not repeat backend retirement.
  void finalize();

  // SNodeTree Allocation
  bool has_snode_tree_runtime_state(int tree_id) const;
  bool has_snode_tree_binding(int tree_id) const;
  SNodeTreeIdRegistry &snode_tree_id_registry() {
    return snode_tree_id_registry_;
  }
  std::vector<int> reserve_aot_snode_tree_ids(std::size_t count);
  void reserve_aot_snode_tree_ids(const std::vector<int> &ids);
  void release_aot_snode_tree_ids(const std::vector<int> &ids);

  void initialize_llvm_runtime_snodes(
      const LLVM::SNodeTreeLayout &field_cache_data,
      uint64 *result_buffer,
      std::optional<bool> element_lists = std::nullopt);

  // Retire tree-local runtime allocations after its launches have completed.
  // Shared by JIT and AOT; compiler-side struct modules remain caller-owned.
  void destroy_snode_tree_runtime(const LLVM::SNodeTreeLayout &field);

  // Cold, empty-state instantiation from the exact existing construction
  // recipe. The caller owns the reserved target id and retires the returned
  // tree normally. Values, activation and allocator cursors are never copied.
  LLVM::SNodeTreeLayout clone_snode_tree_runtime(
      const LlvmSparseRuntimeViewTree &prototype,
      int target_tree_id,
      uint64 *result_buffer);
  void validate_snode_tree_instance_bindings(
      const std::vector<LlvmSparseRuntimeViewBinding> &bindings) const;

  // Ndarray and ArgPack Allocation
  DeviceAllocation allocate_memory_on_device(std::size_t alloc_size,
                                             uint64 *result_buffer,
                                             bool zero_fill = true);

  void deallocate_memory_on_device(DeviceAllocation handle);

  void check_runtime_error(uint64 *result_buffer);

  uint64_t *get_device_alloc_info_ptr(const DeviceAllocation &alloc);

  // Returns the already-materialized root allocation after validating the
  // tree id against the live host directory. CUDA uses this only while
  // registering a generation-owned compact kernel binding.
  void *get_snode_tree_root_ptr(int tree_id);

  // Non-owning RHI view for cold JIT snapshots and AOT state initialization.
  DevicePtr get_snode_tree_device_ptr(int tree_id);

  // Cold CUDA binding. Permits cache the complete selected tree closure;
  // replay checks counters rather than looking up trees or acquiring owners.
  // Loans are internal preparation transactions, not permission to execute:
  // the consumer must also bind a qualified runtime view, publish/wait the
  // producer prefix, and return managers before releasing the loan.
  std::shared_ptr<SparseTreeAdmission::Permit> prepare_cuda_sparse_access(
      const std::vector<int> &tree_ids);
  std::shared_ptr<SparseTreeAdmission::Loan> reserve_cuda_sparse_trees(
      const std::vector<LlvmSparseRuntimeViewTree> &trees);
  std::shared_ptr<SparseTreeAdmission::Loan> reserve_cpu_sparse_trees(
      const std::vector<LlvmSparseRuntimeViewTree> &trees);
  std::vector<LlvmSparseRuntimeViewTree> runtime_view_trees(
      const std::vector<int> &tree_ids);

  const CompileConfig &get_config() const {
    return config_;
  }

  TaichiLLVMContext *get_llvm_context();

  JITModule *create_jit_module(std::unique_ptr<llvm::Module> module,
                               int cuda_max_registers = -1);

  bool remove_jit_module(JITModule *module);

  JITModule *create_cuda_artifact_module(const CUDAKernelArtifact &artifact);

  JITModule *get_runtime_jit_module();

  LLVMRuntime *get_llvm_runtime();

  // Cold, borrowed view of this runtime's ordinary temporary workspace.
  // Valid only while the executor is materialized and not retired. Independent
  // executions must continue to bind their own storage instead.
  void *get_runtime_temporary_ptr() const;

  Device *get_compute_device();

#ifdef TI_WITH_CUDA
  // Under the Program submission guard. The alias keeps the allocation
  // generation and its CUDA device alive independently of this executor.
  std::shared_ptr<void> retain_cuda_array(DeviceAllocation allocation,
                                          std::size_t bytes);
#endif

  HostMemoryPoolStats get_host_memory_pool_stats() const;

  // Lazily creates the host scheduler for CPU execution. CUDA/AMDGPU callers
  // receive nullptr and therefore never create unrelated CPU worker threads.
  ThreadPool *get_cpu_thread_pool();

  // Debug-only CPU helpers. KernelLauncher calls begin immediately before a
  // serial listgen offloaded task and reads the task-local sample immediately
  // afterwards. CUDA/AMDGPU never call these host-pointer APIs.
  void begin_cpu_sparse_listgen_work();
  CpuSparseListgenWork read_cpu_sparse_listgen_work();

  LlvmDevice *llvm_device();

  void synchronize();

  bool use_device_memory_pool() {
    return use_device_memory_pool_;
  }

 private:
  /* ----------------------- */
  /* ------ Allocation ----- */
  /* ----------------------- */
  template <typename T>
  T fetch_result(int i, uint64 *result_buffer) {
    return taichi_union_cast_with_different_sizes<T>(
        fetch_result_uint64(i, result_buffer));
  }

  template <typename T>
  T fetch_result(char *result_buffer, int offset) {
    return *(T *)(result_buffer + offset);
  }

  void fill_ndarray(const DeviceAllocation &alloc,
                    std::size_t size,
                    uint32_t data);

  void *preallocate_memory(std::size_t prealloc_size,
                           DeviceAllocationUnique &devalloc);
  // P-Sparse-Mem-2-A: when override_size > 0, use it as the lazy sparse pool
  // size instead of the device_memory_GB / cuda_sparse_pool_size_GB knobs.
  // Used by initialize_llvm_runtime_snodes() to feed an auto-computed size
  // derived from snode_metas. Default 0 keeps the legacy P-Sparse-Mem-1
  // behavior intact for callers that don't pass an override.
  void preallocate_runtime_memory(std::size_t override_size = 0);
  void ensure_snode_tree_runtime_directory_capacity(std::size_t required);
  void zero_device_memory(void *ptr, std::size_t size);
  std::vector<SparseTreeAdmission::PinnedUse> bind_cuda_sparse_trees(
      const std::vector<LlvmSparseRuntimeViewTree> &trees,
      bool include_dense = false);
  void require_no_cuda_sparse_loans() const;

  /* ------------------------- */
  /* ---- Runtime Helpers ---- */
  /* ------------------------- */
  void print_list_manager_info(void *list_manager, uint64 *result_buffer);
  void print_memory_profiler_info(
      std::vector<std::unique_ptr<SNodeTree>> &snode_trees_,
      uint64 *result_buffer);

  template <typename T, typename... Args>
  T runtime_query(const std::string &key,
                  uint64 *result_buffer,
                  Args &&...args) {
    TI_ASSERT(arch_uses_llvm(config_.arch));

    auto runtime = get_runtime_jit_module();
    runtime->call<void *>("runtime_" + key, llvm_runtime_,
                          std::forward<Args>(args)...);
    return taichi_union_cast_with_different_sizes<T>(fetch_result_uint64(
        taichi_result_buffer_runtime_query_id, result_buffer));
  }

  /* -------------------------- */
  /* ------ Member Access ----- */
  /* -------------------------- */

  uint64 fetch_result_uint64(int i, uint64 *result_buffer);
  void fetch_result_bytes(void *destination, const void *source,
                          std::size_t bytes);
  void destroy_snode_tree(SNodeTree *snode_tree);
  std::size_t get_snode_num_dynamically_allocated(SNode *snode,
                                                  uint64 *result_buffer);
  SparseSNodeTreeMemoryStatistics get_snode_tree_memory_statistics(
      SNodeTree *snode_tree,
      uint64 *result_buffer);
  SNodeRuntimeDirectoryStatistics get_snode_runtime_directory_statistics()
      const;
  void reset_hash_snode_probe_stats(uint64 *result_buffer);
  std::vector<int64> get_hash_snode_probe_stats(uint64 *result_buffer);

  void init_runtime_jit_module(std::unique_ptr<llvm::Module> module);

 private:
  CompileConfig &config_;

  // All host runtime callbacks and CPU device allocations share this owner.
  // Its lifetime is independent of any other JIT or standalone AOT executor.
  std::shared_ptr<HostMemoryPool> host_memory_pool_;

  std::unique_ptr<TaichiLLVMContext> llvm_context_{nullptr};
  std::unique_ptr<JITSession> jit_session_{nullptr};
  JITModule *runtime_jit_module_{nullptr};
  void *llvm_runtime_{nullptr};
  void *runtime_temporaries_{nullptr};

  std::unique_ptr<ThreadPool> thread_pool_{nullptr};
  std::shared_ptr<Device> device_{nullptr};

  std::unique_ptr<SNodeTreeBufferManager> snode_tree_buffer_manager_{nullptr};
  std::unordered_map<int, DeviceAllocation> snode_tree_allocs_;
  struct ActiveSNodeTreeRuntimeState {
    void *ptr{nullptr};
    std::uint64_t generation{0};
    // Allocation, accounting and retirement use this same immutable fact.
    bool element_lists{false};
    std::shared_ptr<SparseTreeRegistration> registration;
    // Shared only by instances created from this exact recipe, never inferred
    // by comparing incomplete runtime layout metadata or equal root sizes.
    std::shared_ptr<const LLVM::SNodeTreeLayout> construction;
  };
  DeviceAllocationUnique snode_tree_runtime_directory_alloc_{nullptr};
  std::vector<void *> snode_tree_runtime_host_directory_;
  std::size_t snode_tree_runtime_directory_capacity_{0};
  std::uint64_t snode_tree_runtime_directory_growth_events_{0};
  std::unordered_map<int, ActiveSNodeTreeRuntimeState>
      active_snode_tree_runtime_states_;
  SNodeTreeIdRegistry snode_tree_id_registry_;
  std::shared_ptr<std::recursive_mutex> sparse_access_gate_{
      std::make_shared<std::recursive_mutex>()};
  std::shared_ptr<SparseTreeAdmission> sparse_admission_{
      std::make_shared<SparseTreeAdmission>(sparse_access_gate_)};
  std::shared_ptr<SparseTreeRegistration::Registry> sparse_identities_{
      std::make_shared<SparseTreeRegistration::Registry>(1)};
  DeviceAllocationUnique preallocated_runtime_objects_allocs_ = nullptr;
  DeviceAllocationUnique preallocated_random_states_ = nullptr;
  int random_state_grid_dim_{0};
  int random_state_block_dim_{0};
  int random_state_seed_{0};
  bool random_states_prepared_{false};
  DeviceAllocationUnique preallocated_runtime_memory_allocs_ = nullptr;
  std::unordered_map<DeviceAllocationId, DeviceAllocation>
      allocated_runtime_memory_allocs_;

  // Auto-sized per-SNode CUDA pools are owned by their SNodeTree. Runtime
  // NodeManagers and element lists keep addresses into these buffers while
  // the tree is active; explicit tree destruction releases the matching
  // allocation after Program has synchronized outstanding work.
  std::unordered_map<int, DeviceAllocationUnique> sparse_tree_pool_allocs_;
  std::unordered_map<int, std::size_t> sparse_tree_pool_sizes_;
  int sparse_runtime_backing_tree_{-1};

  // good buddy
  friend LlvmProgramImpl;
  friend SNodeTreeBufferManager;

  bool use_device_memory_pool_ = false;
  bool finalized_{false};
  KernelProfilerBase *profiler_ = nullptr;
};

}  // namespace taichi::lang

#endif  // TI_WITH_LLVM
