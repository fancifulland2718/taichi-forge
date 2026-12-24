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

namespace {
void advance_snode_tree_epoch(std::atomic<std::uint64_t> &epoch) {
  const std::uint64_t current = epoch.load(std::memory_order_relaxed);
  TI_ASSERT(current != std::numeric_limits<std::uint64_t>::max());
  epoch.store(current + 1, std::memory_order_release);
}
}  // namespace

Program::SNodeTreeLifecycleReadGuard::SNodeTreeLifecycleReadGuard(
    Program *program)
    : program_(program),
      previous_program_(active_snode_tree_lifecycle_program),
      lock_(program->snode_tree_lifecycle_mutex_, std::defer_lock) {
  if (previous_program_ != program_) {
    lock_.lock();
  }
  epoch_ = program->snode_tree_mutation_epoch();
  active_snode_tree_lifecycle_program = program_;
}

Program::SNodeTreeLifecycleReadGuard::SNodeTreeLifecycleReadGuard(
    SNodeTreeLifecycleReadGuard &&other) noexcept
    : program_(std::exchange(other.program_, nullptr)),
      previous_program_(std::exchange(other.previous_program_, nullptr)),
      lock_(std::move(other.lock_)),
      epoch_(other.epoch_) {
}

Program::SNodeTreeLifecycleReadGuard::~SNodeTreeLifecycleReadGuard() {
  if (program_ == nullptr) {
    return;
  }
  TI_ASSERT(active_snode_tree_lifecycle_program == program_);
  active_snode_tree_lifecycle_program = previous_program_;
}

Program::SNodeTreeLifecycleReadGuard
Program::acquire_snode_tree_lifecycle_read_guard() {
  return SNodeTreeLifecycleReadGuard(this);
}

std::vector<SNodeTreeDependency> Program::snapshot_snode_tree_dependencies(
    const std::vector<int> &tree_ids) const {
  std::optional<std::shared_lock<std::shared_mutex>> lock;
  if (active_snode_tree_lifecycle_program != this) {
    lock.emplace(snode_tree_lifecycle_mutex_);
  }
  return snapshot_snode_tree_dependencies_unlocked(tree_ids);
}

std::vector<SNodeTreeDependency>
Program::snapshot_snode_tree_dependencies_unlocked(
    const std::vector<int> &tree_ids) const {
  std::vector<SNodeTreeDependency> dependencies;
  dependencies.reserve(tree_ids.size());
  for (const int tree_id : tree_ids) {
    TI_ERROR_IF(tree_id < 0 ||
                    static_cast<std::size_t>(tree_id) >=
                        snode_tree_active_.size() ||
                    !snode_tree_active_[tree_id],
                "Cannot compile a graph that references destroyed SNodeTree "
                "id={}.",
                tree_id);
    TI_ASSERT(static_cast<std::size_t>(tree_id) < snode_trees_.size());
    TI_ASSERT(snode_trees_[tree_id] != nullptr);
    dependencies.push_back(
        {tree_id, snode_tree_generations_[tree_id],
         snode_tree_layout_fingerprint(*snode_trees_[tree_id])});
  }
  return dependencies;
}

std::uint64_t Program::snode_tree_layout_fingerprint_for(int tree_id) const {
  return snapshot_snode_tree_dependencies({tree_id})[0].layout_fingerprint;
}

#ifdef TI_WITH_VULKAN
gfx::AotSNodeTreeResources Program::gfx_aot_tree_resources(int tree_id) const {
  const auto &backend = dynamic_cast<const GfxProgramImpl &>(*program_impl_);
  return gfx::AotSNodeTreeResources::from_compiled(tree_id, backend.compiled_snode_layout(tree_id));
}
#endif

std::string Program::fixed_snode_tree_layout_json(int tree_id) const {
  snapshot_snode_tree_dependencies({tree_id});
#ifdef TI_WITH_LLVM
  auto *llvm = dynamic_cast<LlvmProgramImpl *>(program_impl_.get());
  if (llvm && (arch_is_cpu(compile_config_.arch) || compile_config_.arch == Arch::cuda)) {
    // Query the exact StructCompiler result also serialized into fixed AOT
    // and consumed by runtime cloning. Only binding identities are normalized.
    const auto layout = llvm->get_cached_field(tree_id).normalized();
    return liong::json::print(liong::json::serialize(layout));
  }
#endif
#ifdef TI_WITH_VULKAN
  if (compile_config_.arch == Arch::vulkan) {
    auto *gfx = dynamic_cast<GfxProgramImpl *>(program_impl_.get());
    if (gfx)
      return gfx->fixed_snode_tree_layout_json(tree_id);
  }
#endif
  throw std::invalid_argument("Fixed component SNode layouts require CPU/CUDA/Vulkan");
}

void Program::validate_snode_tree_dependencies(
    const std::vector<SNodeTreeDependency> &dependencies,
    const char *consumer) const {
  TI_ASSERT(active_snode_tree_lifecycle_program == this);
  TI_ASSERT(consumer != nullptr);
  const bool graph_consumer = std::strcmp(consumer, "Graph") == 0;
  for (const auto &dependency : dependencies) {
    const int tree_id = dependency.tree_id;
    const bool destroyed =
        tree_id < 0 ||
        static_cast<std::size_t>(tree_id) >= snode_tree_active_.size() ||
        !snode_tree_active_[tree_id];
    if (graph_consumer) {
      TI_ERROR_IF(destroyed,
                  "Graph references destroyed SNodeTree id={} generation={}; "
                  "rebuild the Graph.",
                  tree_id, dependency.generation);
    } else {
      TI_ERROR_IF(destroyed,
                  "{} references destroyed SNodeTree id={} generation={}; "
                  "rebuild it.",
                  consumer, tree_id, dependency.generation);
    }
    const std::uint64_t current_generation =
        snode_tree_generations_[tree_id];
    if (graph_consumer) {
      TI_ERROR_IF(
          current_generation != dependency.generation,
          "Graph references stale SNodeTree id={} generation={}, but the "
          "current generation is {}; rebuild the Graph.",
          tree_id, dependency.generation, current_generation);
    } else {
      TI_ERROR_IF(
          current_generation != dependency.generation,
          "{} references stale SNodeTree id={} generation={}, but the current "
          "generation is {}; rebuild it.",
          consumer, tree_id, dependency.generation, current_generation);
    }
  }
}

static void remove_snode_frontend_caches(
    SNode *parent_snode,
    SNodeRwAccessorsBank *snode_rw_accessors_bank,
    SNodeFieldMap *snode_to_fields,
    std::unordered_set<Kernel *> *retired_accessor_kernels,
    std::vector<std::shared_ptr<FieldExpression>> *retired_fields) {
  for (int i = 0; i < (int)parent_snode->ch.size(); i++) {
    auto child_snode = parent_snode->ch[i].get();
    if (child_snode->type == SNodeType::place) {
      auto [reader, writer] =
          snode_rw_accessors_bank->remove_cached_kernels(child_snode);
      if (reader != nullptr) {
        retired_accessor_kernels->insert(reader);
      }
      if (writer != nullptr) {
        retired_accessor_kernels->insert(writer);
      }
      const auto found = snode_to_fields->find(child_snode);
      if (found != snode_to_fields->end()) {
        retired_fields->push_back(found->second);
        snode_to_fields->erase(found);
      }
    }
    remove_snode_frontend_caches(child_snode, snode_rw_accessors_bank,
                                 snode_to_fields, retired_accessor_kernels,
                                 retired_fields);
  }
}

void Program::destroy_snode_tree(SNodeTree *snode_tree) {
  TI_COMPILE_PROFILER("cpp.snode.destroy.total");
  if (active_snode_tree_lifecycle_program == this)
    throw std::logic_error(fmt::format(
        "Cannot destroy SNode tree {} while this thread holds its field layout for submission",
        snode_tree ? snode_tree->id() : -1));
  if (active_runtime_storage_retirement_program)
    throw std::logic_error("Reentrant runtime storage destruction");
  // Both destructive operations can retire borrowed clients. Serialize them
  // before taking tree/resource locks, so finalization cannot hold a client
  // retirement transaction while tree destruction waits for that transaction
  // with a borrower blocked behind its resource lock.
  std::lock_guard<std::recursive_mutex> finalization_lock(
      runtime_finalization_mutex_);
  if (finalized_ || runtime_finalization_in_progress_)
    throw std::runtime_error(
        "Cannot destroy an SNode tree after runtime retirement");
  active_runtime_storage_retirement_program = this;
  struct DestructionScope {
    ~DestructionScope() {
      active_runtime_storage_retirement_program = nullptr;
    }
  } destruction_scope;
  TI_ASSERT(arch_uses_llvm(compile_config().arch) ||
            compile_config().arch == Arch::vulkan ||
            compile_config().arch == Arch::dx11 ||
            compile_config().arch == Arch::dx12);

  std::unique_lock<std::shared_mutex> lifecycle_lock;
  {
    TI_COMPILE_PROFILER("cpp.snode.destroy.lifecycle_lock");
    lifecycle_lock =
        std::unique_lock<std::shared_mutex>(snode_tree_lifecycle_mutex_);
  }
  TI_ERROR_IF(snode_tree == nullptr, "Cannot destroy a null SNodeTree.");
  auto submission_guard = acquire_runtime_resource_submission_guard();
  const int tree_id = snode_tree->id();
  TI_ERROR_IF(tree_id < 0 ||
                  static_cast<std::size_t>(tree_id) >= snode_trees_.size() ||
                  static_cast<std::size_t>(tree_id) >=
                      snode_tree_active_.size() ||
                  !snode_tree_active_[tree_id] ||
                  snode_trees_[tree_id].get() != snode_tree ||
                  snode_tree_generations_[tree_id] !=
                      snode_tree->generation(),
              "SNodeTree id={} generation={} is no longer active.", tree_id,
              snode_tree->generation());

  // The exclusive lifecycle transaction prevents new graph/kernel enqueue
  // sections and waits for current host submissions to finish. Explicit tree
  // destruction is a cold path, so complete outstanding device work before
  // releasing the root allocation.
  if (runtime_clients_) {
    TI_COMPILE_PROFILER("cpp.snode.destroy.runtime_clients");
    runtime_clients_->retire_snode_tree(tree_id);
  }
  {
    TI_COMPILE_PROFILER("cpp.snode.destroy.backend_sync");
    program_impl_->synchronize();
  }

  // When accessing a ti.field at Python scope, SNodeRwAccessorsBank creates
  // a Taichi Kernel to read/write the field in a JIT manner, which caches the
  // compiled JIT Kernel so as to avoid recompilation when accessing the same
  // field.

  // This cache uses the place-SNode's address (SNode*) as the key,
  // which becomes unsafe once the SNodeTree gets destroyed and that
  // place-SNode's address gets reused by another SNode. We have to remove all
  // cached kernels upon SNodeTree destruction.
  SNode *root = snode_tree->root();
  std::vector<int> active_tree_ids;
  active_tree_ids.reserve(snode_tree_active_.size());
  for (std::size_t i = 0; i < snode_tree_active_.size(); ++i) {
    if (snode_tree_active_[i]) {
      active_tree_ids.push_back(static_cast<int>(i));
    }
  }
  // Snapshot every active layout while the exclusive lifecycle transaction
  // still owns all roots. Relocatable templates retain only these immutable
  // fingerprints; no root pointer or generation allocation escapes.
  auto active_dependencies =
      snapshot_snode_tree_dependencies_unlocked(active_tree_ids);

  std::unordered_set<Kernel *> retired_accessor_kernels;
  auto definitions_lock = acquire_kernel_definition_lock();
  std::vector<std::shared_ptr<FieldExpression>> retired_fields;
  // Remove frontend state keyed by SNode pointers before destroying the root.
  {
    TI_COMPILE_PROFILER("cpp.snode.destroy.frontend_caches");
    remove_snode_frontend_caches(root, &snode_rw_accessors_bank_,
                                 &snode_to_fields_, &retired_accessor_kernels,
                                 &retired_fields);
  }

  // Destroy the root before retiring executable state so an exceptional
  // backend teardown can still leave the old Graph/kernel artifacts intact
  // for the Python transaction's cancellation path.
  {
    TI_COMPILE_PROFILER("cpp.snode.destroy.backend_resources");
    program_impl_->destroy_snode_tree(snode_tree);
  }

  // Compiled Graph/kernel artifacts contain static root bindings. Python Graph
  // retirement already drained host invocation sections; the Program lifecycle
  // lock and device synchronize above make backend module/pipeline unload safe.
  {
    TI_COMPILE_PROFILER("cpp.snode.destroy.executables");
    // Candidate publication happens at frontend materialization, before a
    // backend key necessarily exists. Resolve stable Kernel pointers to their
    // final compiled keys at the destruction boundary, after all launches or
    // Graph builds have completed compilation and before cache invalidation.
    {
      std::lock_guard<std::mutex> candidate_lock(
          relocatable_kernel_candidate_mutex_);
      auto &manager =
          program_impl_->get_kernel_compilation_manager();
      for (const auto &kernel : kernels) {
        const auto candidate =
            relocatable_kernel_candidates_.find(kernel.get());
        if (candidate == relocatable_kernel_candidates_.end() ||
            candidate->second != kernel->snode_tree_dependencies() ||
            kernel->get_cached_kernel_key().empty()) {
          continue;
        }
        const auto &dependencies = kernel->snode_tree_dependencies();
        if (std::binary_search(dependencies.begin(), dependencies.end(),
                               tree_id)) {
          manager.register_relocatable_template_candidate(
              kernel->get_cached_kernel_key());
        }
      }
    }
    program_impl_->get_kernel_compilation_manager().invalidate_snode_tree(
        tree_id, active_dependencies);
    program_impl_->get_kernel_launcher().retire_snode_tree(tree_id);
  }

  // CompiledGraph keeps ordinary Kernel pointers stable for its whole Python
  // lifetime, so retain those definitions as small retired shells. Accessor
  // kernels are private to SNodeRwAccessorsBank, whose entries were removed
  // above; after backend cache retirement they have no remaining observer and
  // can be deleted instead of accumulating one shell per historical field.
  {
    TI_COMPILE_PROFILER("cpp.snode.destroy.kernel_definitions");
    for (auto iter = kernels.begin(); iter != kernels.end();) {
      auto &kernel = *iter;
      if (retired_accessor_kernels.erase(kernel.get()) != 0) {
        {
          std::lock_guard<std::mutex> candidate_lock(
              relocatable_kernel_candidate_mutex_);
          relocatable_kernel_candidates_.erase(kernel.get());
        }
        iter = kernels.erase(iter);
        continue;
      }
      if (kernel->definition_retired()) {
        ++iter;
        continue;
      }
      const auto &dependencies = kernel->snode_tree_dependencies();
      const bool executable_uses_tree =
          std::binary_search(dependencies.begin(), dependencies.end(), tree_id);
      const auto source_dependencies = kernel->source_snode_tree_dependencies();
      if (executable_uses_tree ||
          std::binary_search(source_dependencies.begin(),
                             source_dependencies.end(), tree_id)) {
        const bool preserve_relocatable_abi =
            (!executable_uses_tree &&
             kernel->snode_tree_dependencies_known()) ||
            program_impl_->get_kernel_compilation_manager()
                .has_relocatable_template(kernel->get_cached_kernel_key());
        kernel->retire_definition(preserve_relocatable_abi);
        if (!preserve_relocatable_abi) {
          std::lock_guard<std::mutex> candidate_lock(
              relocatable_kernel_candidate_mutex_);
          relocatable_kernel_candidates_.erase(kernel.get());
        }
      }
      ++iter;
    }
  }
  TI_ASSERT(retired_accessor_kernels.empty());
  // real_func definitions are Program-owned and may outlive every caller.
  // Keep their pointer-free signatures for diagnostics, never their stale IR.
  for (auto &function : functions_) {
    const auto &dependencies = function->source_snode_tree_dependencies();
    if (!function->definition_retired() &&
        std::binary_search(dependencies.begin(), dependencies.end(), tree_id)) {
      function->retire_definition();
    }
  }
  // Retire source expressions only after every definition has recorded its
  // original roots. Python may still retain these Fields and request a new
  // specialization after this tree's slot or SNode addresses are reused.
  for (auto &field : retired_fields) {
    field->snode = nullptr;
    field->snode_retired = true;
  }
  snode_tree_active_[tree_id] = 0;
  if (auto *registry = program_impl_->get_snode_tree_id_registry())
    registry->release(tree_id);
  free_snode_tree_ids_.push(tree_id);
  advance_snode_tree_epoch(snode_tree_mutation_epoch_);
}

SNodeTree *Program::add_snode_tree(std::unique_ptr<SNode> root,
                                   bool compile_only) {
  TI_COMPILE_PROFILER("cpp.snode.add.total");
  if (active_snode_tree_lifecycle_program == this)
    throw std::logic_error(
        "Cannot add an SNode tree while this thread holds its field layout for submission");
  std::unique_lock<std::shared_mutex> lifecycle_lock;
  {
    TI_COMPILE_PROFILER("cpp.snode.add.lifecycle_lock");
    lifecycle_lock =
        std::unique_lock<std::shared_mutex>(snode_tree_lifecycle_mutex_);
  }
  auto submission_guard = acquire_runtime_resource_submission_guard();
  const int id = allocate_snode_tree_id();
  if (static_cast<std::size_t>(id) == snode_tree_generations_.size()) {
    snode_tree_generations_.push_back(1);
    snode_tree_active_.push_back(0);
  } else {
    TI_ASSERT(id >= 0 &&
              static_cast<std::size_t>(id) < snode_tree_generations_.size());
    TI_ASSERT(!snode_tree_active_[id]);
    TI_ASSERT(snode_tree_generations_[id] !=
              std::numeric_limits<std::uint64_t>::max());
    ++snode_tree_generations_[id];
  }
  const std::uint64_t generation = snode_tree_generations_[id];
  auto tree =
      std::make_unique<SNodeTree>(id, generation, std::move(root));
  tree->root()->set_snode_tree_id(id);
  try {
    {
      TI_COMPILE_PROFILER("cpp.snode.add.backend_materialize");
      if (compile_only) {
        program_impl_->compile_snode_tree_types(tree.get());
      } else {
        program_impl_->materialize_snode_tree(tree.get(), result_buffer);
      }
    }
    // Layout compilation has now finalized cell sizes, offsets and backend-
    // neutral structural metadata. Cache the diagnostic fingerprint once;
    // Graph dispatch collection remains O(number of referenced trees).
    {
      TI_COMPILE_PROFILER("cpp.snode.add.layout_fingerprint");
      tree->refresh_layout_fingerprint();
    }
  } catch (...) {
    if (auto *registry = program_impl_->get_snode_tree_id_registry())
      registry->release(id);
    free_snode_tree_ids_.push(id);
    throw;
  }
  if (id < snode_trees_.size()) {
    snode_trees_[id] = std::move(tree);
  } else {
    TI_ASSERT(id == snode_trees_.size());
    snode_trees_.push_back(std::move(tree));
  }
  snode_tree_active_[id] = 1;
  advance_snode_tree_epoch(snode_tree_mutation_epoch_);
  return snode_trees_[id].get();
}

void Program::materialize_compiled_snode_tree(int tree_id,
                                              std::uint64_t generation) {
  std::unique_lock<std::shared_mutex> lifecycle_lock(
      snode_tree_lifecycle_mutex_);
  auto submission_guard = acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(tree_id < 0 ||
                  static_cast<std::size_t>(tree_id) >= snode_trees_.size() ||
                  !snode_tree_active_[tree_id] ||
                  snode_tree_generations_[tree_id] != generation,
              "Cannot materialize inactive SNodeTree id={} generation={}",
              tree_id, generation);
  program_impl_->materialize_snode_tree(snode_trees_[tree_id].get(),
                                        result_buffer);
}

std::vector<int> Program::get_active_snode_tree_ids() const {
  std::shared_lock<std::shared_mutex> lifecycle_lock(
      snode_tree_lifecycle_mutex_);
  TI_ASSERT(snode_tree_active_.size() == snode_trees_.size());
  std::vector<int> active_ids;
  active_ids.reserve(snode_trees_.size() - free_snode_tree_ids_.size());
  for (std::size_t tree_id = 0; tree_id < snode_trees_.size(); ++tree_id) {
    if (snode_tree_active_[tree_id]) {
      active_ids.push_back(static_cast<int>(tree_id));
    }
  }
  return active_ids;
}

SNodeMetadataStatistics Program::debug_snode_metadata_statistics() const {
  std::shared_lock<std::shared_mutex> lifecycle_lock(
      snode_tree_lifecycle_mutex_);
  SNodeMetadataStatistics result;
  result.tree_slots = snode_trees_.size();
  result.free_tree_ids = free_snode_tree_ids_.size();
  result.generation_table_bytes =
      snode_tree_generations_.capacity() * sizeof(std::uint64_t);
  result.active_table_bytes =
      snode_tree_active_.capacity() * sizeof(std::uint8_t);
  result.global_snode_ids_issued =
      static_cast<std::size_t>(std::max(global_id_counter_, 0));
  std::function<std::size_t(const SNode *)> count_snodes =
      [&](const SNode *snode) -> std::size_t {
    if (snode == nullptr) {
      return 0;
    }
    std::size_t count = 1;
    for (const auto &child : snode->ch) {
      count += count_snodes(child.get());
    }
    return count;
  };
  for (std::size_t tree_id = 0; tree_id < snode_trees_.size(); ++tree_id) {
    const auto &tree = snode_trees_[tree_id];
    if (tree == nullptr) {
      continue;
    }
    const auto count = count_snodes(tree->root());
    if (tree_id < snode_tree_active_.size() &&
        snode_tree_active_[tree_id]) {
      ++result.active_tree_count;
      result.active_snode_count += count;
    } else {
      ++result.retired_tree_shells;
      result.retired_snode_count += count;
    }
  }
  result.tree_inline_bytes_lower_bound =
      (result.active_tree_count + result.retired_tree_shells) *
      sizeof(SNodeTree);
  result.snode_inline_bytes_lower_bound =
      (result.active_snode_count + result.retired_snode_count) * sizeof(SNode);
  return result;
}

SparseSNodeTreeStatistics Program::debug_sparse_snode_tree_statistics(
    int tree_id) {
  std::shared_lock<std::shared_mutex> lifecycle_lock(
      snode_tree_lifecycle_mutex_);
  TI_ERROR_IF(tree_id < 0 ||
                  static_cast<std::size_t>(tree_id) >= snode_trees_.size() ||
                  static_cast<std::size_t>(tree_id) >=
                      snode_tree_active_.size() ||
                  !snode_tree_active_[tree_id] ||
                  snode_trees_[tree_id] == nullptr,
              "SNodeTree id={} is no longer active.", tree_id);

  SNodeTree *tree = snode_trees_[tree_id].get();
  SparseSNodeTreeStatistics result;
  result.tree_id = tree_id;
  result.generation = tree->generation();
  result.layout_fingerprint = tree->layout_fingerprint();
  result.backend = compile_config().arch;
  result.memory = program_impl_->get_snode_tree_memory_statistics(
      tree, result_buffer);
  std::vector<int> snode_ids;
  std::function<void(SNode *)> collect_snode_ids = [&](SNode *snode) {
    snode_ids.push_back(snode->id);
    for (const auto &child : snode->ch) {
      collect_snode_ids(child.get());
    }
  };
  collect_snode_ids(tree->root());
  std::sort(snode_ids.begin(), snode_ids.end());
  result.listgen = program_impl_->get_kernel_launcher()
                       .debug_sparse_listgen_statistics(snode_ids, tree_id);
  return result;
}

void Program::debug_reset_sparse_listgen_statistics() {
  program_impl_->get_kernel_launcher().debug_reset_sparse_listgen_statistics();
}

SNode *Program::get_snode_root(int tree_id) {
  std::shared_lock<std::shared_mutex> lifecycle_lock(
      snode_tree_lifecycle_mutex_);
  TI_ERROR_IF(tree_id < 0 ||
                  static_cast<std::size_t>(tree_id) >= snode_trees_.size() ||
                  !snode_tree_active_[tree_id],
              "SNodeTree id={} is no longer active.", tree_id);
  TI_ASSERT(snode_trees_[tree_id] != nullptr);
  return snode_trees_[tree_id]->root();
}

int Program::get_snode_tree_size() {
  return snode_trees_.size();
}

Kernel &Program::get_snode_reader(SNode *snode) {
  TI_ASSERT(snode->type == SNodeType::place);
  auto kernel_name = fmt::format("snode_reader_{}", snode->id);
  auto &ker = kernel([snode, this](Kernel *kernel) {
    ExprGroup indices;
    for (int i = 0; i < snode->num_active_indices; i++) {
      auto argload_expr = Expr::make<ArgLoadExpression>(std::vector<int>{i},
                                                        PrimitiveType::i32);
      argload_expr->type_check(&this->compile_config());
      indices.push_back(std::move(argload_expr));
    }
    ASTBuilder &builder = kernel->context->builder();
    auto ret = Stmt::make<FrontendReturnStmt>(ExprGroup(
        builder.expr_subscript(Expr(snode_to_fields_.at(snode)), indices)));
    builder.insert(std::move(ret));
  });
  ker.name = kernel_name;
  ker.is_accessor = true;
  for (int i = 0; i < snode->num_active_indices; i++)
    ker.insert_scalar_param(PrimitiveType::i32);
  ker.insert_ret(snode->dt);
  ker.finalize_params();
  ker.finalize_rets();
  return ker;
}

Kernel &Program::get_snode_writer(SNode *snode) {
  TI_ASSERT(snode->type == SNodeType::place);
  auto kernel_name = fmt::format("snode_writer_{}", snode->id);
  auto &ker = kernel([snode, this](Kernel *kernel) {
    ExprGroup indices;
    for (int i = 0; i < snode->num_active_indices; i++) {
      auto argload_expr = Expr::make<ArgLoadExpression>(std::vector<int>{i},
                                                        PrimitiveType::i32);
      argload_expr->type_check(&this->compile_config());
      indices.push_back(std::move(argload_expr));
    }
    ASTBuilder &builder = kernel->context->builder();
    auto expr =
        builder.expr_subscript(Expr(snode_to_fields_.at(snode)), indices);
    expr.type_check(&this->compile_config());
    auto argload_expr = Expr::make<ArgLoadExpression>(
        std::vector<int>{snode->num_active_indices},
        snode->dt->get_compute_type());
    argload_expr->type_check(&this->compile_config());
    builder.insert_assignment(expr, argload_expr, expr->dbg_info);
  });
  ker.name = kernel_name;
  ker.is_accessor = true;
  for (int i = 0; i < snode->num_active_indices; i++)
    ker.insert_scalar_param(PrimitiveType::i32);
  ker.insert_scalar_param(snode->dt);
  ker.finalize_params();
  ker.finalize_rets();
  return ker;
}

SNodeRuntimeDirectoryStatistics
Program::debug_snode_runtime_directory_statistics() const {
  std::shared_lock<std::shared_mutex> lifecycle_lock(
      snode_tree_lifecycle_mutex_);
  return program_impl_->get_snode_runtime_directory_statistics();
}

}  // namespace taichi::lang
