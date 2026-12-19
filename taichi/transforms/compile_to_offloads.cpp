#include "taichi/ir/ir.h"
#include "taichi/analysis/graph_kernel_metadata.h"
#include "taichi/analysis/default_gpu_block_size.h"
#include "taichi/analysis/dense_struct_for.h"
#include "taichi/common/exceptions.h"
#include "taichi/ir/frontend_ir.h"
#include "taichi/system/profiler.h"
#include "taichi/ir/transforms.h"
#include "taichi/ir/analysis.h"
#include "taichi/ir/pass.h"
#include "taichi/ir/visitors.h"
#include "taichi/program/compile_config.h"
#include "taichi/program/extension.h"
#include "taichi/program/function.h"
#include "taichi/program/kernel.h"
#include "taichi/transforms/cpu_workgroup.h"
#include "taichi/transforms/make_external_shared_staged.h"
#include "taichi/transforms/parallelize_dense_grid.h"
#include "taichi/transforms/promote_dense_loop_accumulator.h"
#include "taichi/util/lang_util.h"

// Keep the private M0 recipe in one reviewable unit while compiling it from
// the established split-runtime link-closure root.
#include "taichi/transforms/make_external_shared_staged.inc"

#include <string>
#include <unordered_set>
#include <vector>

namespace taichi::lang {

namespace irpass {

namespace {

// Only reverse-mode bodies with outer loops need this check. These local
// copies are initialized outside the independent blocks and cannot carry a
// differentiable state between loops without an explicit primal recording.
std::vector<Identifier> loop_parameter_copies(IRNode *ir,
                                             AutodiffMode autodiff_mode) {
  if (autodiff_mode != AutodiffMode::kReverse)
    return {};
  auto *root = ir->as<Block>();
  const auto *callable = root->parent_callable();
  if (!callable || callable->argument_initialization_size == 0)
    return {};
  const auto prefix = callable->argument_initialization_size;
  TI_ASSERT(prefix <= root->size());
  bool has_loop = false;
  for (size_t i = prefix; i < root->size(); ++i)
    has_loop |= root->statements[i]->is<FrontendForStmt>();
  if (!has_loop)
    return {};
  std::vector<Identifier> ids;
  for (size_t i = 0; i < prefix; ++i)
    if (auto *allocation = root->statements[i]->cast<FrontendAllocaStmt>())
      ids.push_back(allocation->ident);
  return ids;
}

class CheckLoopParameterCopies : public BasicStmtVisitor {
 public:
  using BasicStmtVisitor::visit;

  CheckLoopParameterCopies(Block *root, const std::vector<Identifier> &ids)
      : root_(root) {
    invoke_default_visitor = true;
    for (const auto &id : ids)
      copies_.insert(root->lookup_var(id));
  }

  void visit(Stmt *stmt) override {
    if (stmt->parent == root_)
      return;
    for (auto *destination : analysis::get_store_destination(stmt, true)) {
      while (auto *element = destination->cast<MatrixPtrStmt>())
        destination = element->origin;
      TI_ERROR_IF(copies_.count(destination),
                  "Reverse-mode autodiff treats structure parameters as "
                  "constants across loops. Copy the parameter to a local "
                  "variable inside the loop before modifying its members.");
    }
  }

  static void run(IRNode *ir, const std::vector<Identifier> &ids) {
    if (ids.empty())
      return;
    CheckLoopParameterCopies check(ir->as<Block>(), ids);
    ir->accept(&check);
  }

 private:
  Block *root_;
  std::unordered_set<Stmt *> copies_;
};

struct TaskLaunchPolicyApplication {
  bool active{false};
  bool changed_block_dim{false};
};

TaskLaunchPolicyApplication apply_task_launch_policy(
    IRNode *ir,
    const CompileConfig &config,
    const Kernel *kernel,
    bool start_from_ast) {
  const auto &policy = kernel->get_task_launch_policy();
  if (!policy.has_value()) {
    return {};
  }

  TI_ERROR_IF(!start_from_ast,
              "TaskLaunchPolicy is supported only for direct JIT kernels");
  TI_ERROR_IF(config.arch != Arch::cuda && config.arch != Arch::vulkan,
              "TaskLaunchPolicy block control is unavailable on backend {}",
              arch_name(config.arch));
  TI_ERROR_IF(!ir->is<Block>(),
              "TaskLaunchPolicy expected a frontend kernel block");

  std::vector<FrontendForStmt *> parallel_loops;
  for (const auto &stmt : ir->as<Block>()->statements) {
    if (auto *loop = stmt->cast<FrontendForStmt>();
        loop != nullptr && !loop->strictly_serialized) {
      parallel_loops.push_back(loop);
    }
  }
  TI_ERROR_IF(
      parallel_loops.empty(),
      "TaskLaunchPolicy requires at least one top-level parallel range-for");

  TaskLaunchPolicyApplication result;
  result.active = true;
  for (auto *loop : parallel_loops) {
    TI_ERROR_IF(
        loop->mesh != nullptr ||
            (loop->snode != nullptr &&
             !(config.demote_dense_struct_fors && loop->snode->is_path_all_dense)),
        "TaskLaunchPolicy supports range, ndarray and demotable dense Field "
        "loops; sparse and mesh traversal retain their own geometry");
    // The source contract belongs to each loop, not a kernel-wide AST flag.
    if (loop->block_dim == 0) {
      loop->block_dim = policy->block_dim;
      result.changed_block_dim = true;
    } else if (loop->block_dim != policy->block_dim &&
               policy->mode == Kernel::TaskLaunchPolicyMode::require) {
      TI_ERROR("TaskLaunchPolicy require(block_dim={}) conflicts with the "
               "kernel's explicit ti.loop_config(block_dim={})",
               policy->block_dim, loop->block_dim);
    }
  }
  // A hint never overrides an explicit source-level loop_config. This keeps
  // SharedArray indexing and block-collective assumptions owned by the kernel.
  return result;
}

class BlockSensitiveOperationFinder final : public BasicStmtVisitor {
 public:
  BlockSensitiveOperationFinder() {
    allow_undefined_visitor = true;
    invoke_default_visitor = true;
  }

  using BasicStmtVisitor::visit;

  void visit(AllocaStmt *stmt) override {
    if (stmt->is_shared && reason_.empty()) {
      reason_ = "block-local SharedArray storage";
    }
  }

  void visit(InternalFuncStmt *stmt) override {
    const auto &name = stmt->func_name;
    const bool sensitive =
        name == "linear_thread_idx" || name == "grid_memfence" ||
        name.rfind("block_barrier", 0) == 0 ||
        name.rfind("workgroup", 0) == 0 ||
        name.rfind("localInvocation", 0) == 0 ||
        name.rfind("globalInvocation", 0) == 0 || name.rfind("cuda_", 0) == 0 ||
        name.rfind("warp_", 0) == 0 || name.rfind("subgroup", 0) == 0;
    if (sensitive && reason_.empty()) {
      reason_ = "block-sensitive intrinsic " + name;
    }
  }

  static std::string run(IRNode *ir) {
    BlockSensitiveOperationFinder finder;
    ir->accept(&finder);
    return finder.reason_;
  }

 private:
  std::string reason_;
};

Stmt *offload_phase_pointer_origin(Stmt *stmt) {
  while (auto *matrix = stmt ? stmt->cast<MatrixPtrStmt>() : nullptr) {
    stmt = matrix->origin;
  }
  return stmt;
}

bool offload_phase_thread_private_pointer(Stmt *stmt) {
  auto *origin = offload_phase_pointer_origin(stmt);
  auto *allocation = origin ? origin->cast<AllocaStmt>() : nullptr;
  return allocation != nullptr && !allocation->is_shared;
}

class ExactPointwiseOffloadChecker final : public BasicStmtVisitor {
 public:
  explicit ExactPointwiseOffloadChecker(OffloadedStmt *task,
                                       bool initialization_only = false)
      : task_(task), initialization_only_(initialization_only) {
    allow_undefined_visitor = true;
    invoke_default_visitor = true;
  }

  using BasicStmtVisitor::visit;

  void visit(GlobalLoadStmt *stmt) override {
    if (initialization_only_ &&
        !offload_phase_thread_private_pointer(stmt->src)) {
      reject("unequal ranges require independent dense field initialization; "
             "global reads are not supported");
    }
    check_pointer(stmt->src, "read");
  }

  void visit(GlobalStoreStmt *stmt) override {
    if (initialization_only_) {
      auto *origin = offload_phase_pointer_origin(stmt->dest);
      if (auto *field = origin ? origin->cast<GlobalPtrStmt>() : nullptr) {
        written_fields_.insert(field->snode);
      }
    }
    check_pointer(stmt->dest, "write");
  }

  void visit(GlobalPtrStmt *stmt) override {
    // Dense field stores retain an activation flag in this pre-lowering IR,
    // but an all-dense path cannot allocate or change an active set. Apply
    // the same exact-index proof instead of treating it as an opaque effect.
    check_pointer(stmt, "address");
  }

  void visit(AtomicOpStmt *stmt) override {
    if (!offload_phase_thread_private_pointer(stmt->dest)) {
      reject("atomic or cross-thread read-modify-write effect");
    }
  }

  void visit(Stmt *stmt) override {
    if (stmt->has_global_side_effect()) {
      reject("unsupported global side effect");
    }
  }

  void preprocess_container_stmt(Stmt *stmt) override {
    if (!stmt->is<IfStmt>()) {
      reject("nested control flow");
    }
  }

  bool qualified() const {
    return reason_.empty();
  }

  const std::string &reason() const {
    return reason_;
  }

  bool accesses_external() const {
    return accesses_external_;
  }

  bool accesses_field() const {
    return accesses_field_;
  }

  const std::unordered_set<SNode *> &written_fields() const {
    return written_fields_;
  }

 private:
  bool exact_leading_index(const std::vector<Stmt *> &indices, int ndim) const {
    if (ndim < 1 || indices.size() < static_cast<std::size_t>(ndim)) {
      return false;
    }
    auto *index = indices.front()->cast<LoopIndexStmt>();
    return index != nullptr && index->loop == task_ && index->index == 0;
  }

  void check_pointer(Stmt *pointer, const char *access) {
    pointer = offload_phase_pointer_origin(pointer);
    if (auto *external = pointer ? pointer->cast<ExternalPtrStmt>() : nullptr) {
      accesses_external_ = true;
      if (initialization_only_) {
        reject("unequal ranges require independent dense fields; external "
               "memory needs an alias contract");
      }
      if (!exact_leading_index(external->indices, external->ndim)) {
        reject(fmt::format("non-pointwise external access (access={}, rank={})",
                           access, external->ndim));
      }
      return;
    }
    if (auto *global = pointer ? pointer->cast<GlobalPtrStmt>() : nullptr) {
      accesses_field_ = true;
      auto *index = global->indices.size() == 1
                        ? global->indices.front()->cast<LoopIndexStmt>()
                        : nullptr;
      if (global->snode == nullptr) {
        reject("field access has no SNode");
      } else if (initialization_only_ && global->snode->is_bit_level) {
        reject("unequal range initialization does not support packed fields");
      } else if (!global->snode->is_path_all_dense) {
        reject(fmt::format("sparse field access (field={}, access={}, rank={})",
                           global->snode->name, access, global->indices.size()));
      } else if (index == nullptr || index->loop != task_ || index->index != 0) {
        reject(fmt::format(
            "non-pointwise dense field access (field={}, access={}, rank={}, "
            "index={}); exact per-lane indexing is required",
            global->snode->name, access, global->indices.size(),
            global->indices.empty()
                ? "scalar"
                : global->indices.front()->type()));
      }
      return;
    }
    if (!offload_phase_thread_private_pointer(pointer)) {
      reject("unsupported pointer origin");
    }
  }

  void reject(const std::string &reason) {
    if (reason_.empty()) {
      reason_ = reason;
    }
  }

  OffloadedStmt *task_{nullptr};
  std::string reason_;
  bool accesses_external_{false};
  bool accesses_field_{false};
  bool initialization_only_{false};
  std::unordered_set<SNode *> written_fields_;
};

class OffloadLoopIndexRebaser final : public BasicStmtVisitor {
 public:
  OffloadLoopIndexRebaser(OffloadedStmt *source, OffloadedStmt *destination)
      : source_(source), destination_(destination) {
    allow_undefined_visitor = true;
  }

  using BasicStmtVisitor::visit;

  void visit(LoopIndexStmt *stmt) override {
    if (stmt->loop == source_) {
      stmt->loop = destination_;
    }
  }

 private:
  OffloadedStmt *source_{nullptr};
  OffloadedStmt *destination_{nullptr};
};

bool empty_offload_auxiliary_blocks(const OffloadedStmt *task) {
  auto empty = [](const std::unique_ptr<Block> &block) {
    return block == nullptr || block->statements.empty();
  };
  return empty(task->tls_prologue) && empty(task->tls_epilogue) &&
         empty(task->bls_prologue) && empty(task->bls_epilogue) &&
         empty(task->mesh_prologue);
}

std::string offload_phase_fusion_blocker(
    const std::vector<OffloadedStmt *> &tasks,
    const std::vector<int> &group) {
  const auto *first = tasks[group.front()];
  const bool unequal_ranges = std::any_of(
      group.begin(), group.end(), [&](int index) {
        return tasks[index]->begin_value != first->begin_value ||
               tasks[index]->end_value != first->end_value;
      });
  bool accesses_external = false;
  bool accesses_field = false;
  std::unordered_set<SNode *> written_fields;
  for (const int index : group) {
    const auto *task = tasks[index];
    if (task->task_type != OffloadedStmt::TaskType::range_for) {
      return "source task is not range_for";
    }
    if (!task->const_begin || !task->const_end || task->begin_stmt != nullptr ||
        task->end_stmt != nullptr ||
        task->reversed || task->is_bit_vectorized || task->one_to_one ||
        task->external_shared_staged) {
      return "source task has an unsupported range execution mode";
    }
    if (task->block_dim != first->block_dim ||
        (!unequal_ranges && task->grid_dim != first->grid_dim) ||
        !empty_offload_auxiliary_blocks(task)) {
      return fmt::format(
          "source tasks do not share one physical constant range: task {} "
          "block={}, grid={}; task {} block={}, grid={}, auxiliary_blocks={}",
          group.front(), first->block_dim, first->grid_dim, index,
          task->block_dim, task->grid_dim,
          !empty_offload_auxiliary_blocks(task));
    }
    const std::string sensitive =
        BlockSensitiveOperationFinder::run(const_cast<OffloadedStmt *>(task));
    if (!sensitive.empty()) {
      return sensitive;
    }
    ExactPointwiseOffloadChecker checker(const_cast<OffloadedStmt *>(task),
                                        unequal_ranges);
    task->body->accept(&checker);
    if (!checker.qualified()) {
      return fmt::format("{} (source_task={})", checker.reason(), index);
    }
    accesses_external |= checker.accesses_external();
    accesses_field |= checker.accesses_field();
    for (auto *field : checker.written_fields()) {
      if (!written_fields.insert(field).second) {
        return "unequal range initialization writes the same field in multiple "
               "phases";
      }
    }
  }
  // A runtime ndarray may be a zero-copy view into a captured field at a
  // different offset. Pointwise indices alone do not prove cross-lane freedom
  // across these two address spaces. Keep this decision at compilation, until
  // Graph can supply an exact external-to-field disjointness contract.
  if (accesses_external && accesses_field) {
    return "mixed field and external memory requires a Graph alias contract";
  }
  return "";
}

void apply_bounded_pointwise_offload_fusion(
    Block *root,
    const CompileConfig &config,
    const Kernel::OffloadExecutionPlan &plan,
    const std::vector<OffloadedStmt *> &source_tasks) {
  for (const auto &group : plan.fusion_groups) {
    const std::string blocker =
        offload_phase_fusion_blocker(source_tasks, group);
    if (!blocker.empty()) {
      // Inapplicable candidates are normal during Graph recipe discovery.
      // Keep the complete reason in the exception consumed by the structured
      // report, without emitting an ERROR for a search that can still finish.
      // Structural/compiler invariants above retain their TI_ERROR checks.
      throw TaichiRuntimeError(fmt::format(
          "offload phase fusion rejected source tasks {}..{}: {}",
          group.front(), group.back(), blocker));
    }
  }

  for (auto group_it = plan.fusion_groups.rbegin();
       group_it != plan.fusion_groups.rend(); ++group_it) {
    const auto &group = *group_it;
    auto *destination = source_tasks[group.front()];
    int begin = destination->begin_value;
    int end = destination->end_value;
    int grid = destination->grid_dim;
    bool unequal_ranges = false;
    for (int index : group) {
      const auto *source = source_tasks[index];
      unequal_ranges |= source->begin_value != destination->begin_value ||
                        source->end_value != destination->end_value;
      begin = std::min(begin, source->begin_value);
      end = std::max(end, source->end_value);
      grid = std::max(grid, source->grid_dim);
    }
    if (unequal_ranges) {
      // Guard the entire original body, including pointer construction. Never
      // replicate a serial preamble or execute a short phase outside its range.
      auto body = std::make_unique<Block>();
      auto *lane = body->push_back<LoopIndexStmt>(destination, 0);
      for (int index : group) {
        auto *source = source_tasks[index];
        OffloadLoopIndexRebaser rebaser(source, destination);
        source->body->accept(&rebaser);
        Stmt *predicate = nullptr;
        if (source->begin_value != begin) {
          auto *lower =
              body->push_back<ConstStmt>(TypedConstant(source->begin_value));
          predicate =
              body->push_back<BinaryOpStmt>(BinaryOpType::cmp_ge, lane, lower);
        }
        if (source->end_value != end) {
          auto *upper =
              body->push_back<ConstStmt>(TypedConstant(source->end_value));
          auto *lt =
              body->push_back<BinaryOpStmt>(BinaryOpType::cmp_lt, lane, upper);
          predicate = predicate ? body->push_back<BinaryOpStmt>(
                                      BinaryOpType::bit_and, predicate, lt)
                                : lt;
        }
        if (predicate) {
          auto *guard = body->push_back<IfStmt>(predicate)->as<IfStmt>();
          guard->set_true_statements(std::move(source->body));
        } else {
          // The union loop already enforces both bounds for a full-span phase.
          while (!source->body->statements.empty()) {
            body->insert(source->body->extract(0));
          }
        }
      }
      destination->body = std::move(body);
      destination->body->set_parent_stmt(destination);
      destination->begin_value = begin;
      destination->end_value = end;
      destination->host_launch_range.reset();
      destination->grid_dim = grid;
      for (std::size_t member = 1; member < group.size(); ++member) {
        root->extract(source_tasks[group[member]]);
      }
      // New predicates need concrete scalar types before IR verification.
      irpass::type_check(destination, config);
      continue;
    }
    for (std::size_t member = 1; member < group.size(); ++member) {
      auto *source = source_tasks[group[member]];
      OffloadLoopIndexRebaser rebaser(source, destination);
      source->body->accept(&rebaser);
      while (!source->body->statements.empty()) {
        destination->body->insert(source->body->extract(0));
      }
      root->extract(source);
    }
  }
}

void validate_task_launch_policy_body(
    IRNode *ir,
    const TaskLaunchPolicyApplication &application) {
  if (!application.changed_block_dim) {
    return;
  }
  const std::string reason = BlockSensitiveOperationFinder::run(ir);
  TI_ERROR_IF(
      !reason.empty(),
      "TaskLaunchPolicy cannot change block_dim for a kernel containing {}; "
      "keep ti.loop_config(block_dim=...) in the kernel source instead",
      reason);
}

void validate_task_launch_policy_offloads(
    IRNode *ir,
    const TaskLaunchPolicyApplication &application) {
  if (!application.active) {
    return;
  }
  TI_ERROR_IF(!ir->is<Block>(),
              "TaskLaunchPolicy expected an offloaded kernel block");
  std::vector<OffloadedStmt *> tasks;
  for (const auto &stmt : ir->as<Block>()->statements) {
    if (auto *task = stmt->cast<OffloadedStmt>(); task != nullptr) {
      tasks.push_back(task);
    }
  }
  std::string task_types;
  std::size_t range_tasks = 0;
  bool safe_task_shape = true;
  for (const auto *task : tasks) {
    if (!task_types.empty()) {
      task_types += ",";
    }
    task_types +=
        fmt::format("{}[{}]", OffloadedStmt::task_type_name(task->task_type),
                    task->body->statements.size());
    if (task->task_type == OffloadedStmt::TaskType::range_for ||
        (task->task_type == OffloadedStmt::TaskType::struct_for &&
         task->snode->is_path_all_dense)) {
      range_tasks += 1;
    } else if (task->task_type != OffloadedStmt::TaskType::serial) {
      safe_task_shape = false;
    }
  }
  TI_ERROR_IF(
      range_tasks == 0 || !safe_task_shape,
      "TaskLaunchPolicy requires parallel range tasks and unchanged serial "
      "tasks; the compiled kernel produced "
      "{} offloaded task(s): {}",
      tasks.size(), task_types);
}

void apply_offload_execution_plan(IRNode *ir,
                                  const CompileConfig &config,
                                  const Kernel *kernel,
                                  bool start_from_ast) {
  const auto &plan = kernel->get_offload_execution_plan();
  if (!plan.has_value()) {
    return;
  }
  TI_ERROR_IF(!start_from_ast,
              "offload execution plans support direct JIT kernels only");
  TI_ERROR_IF(config.arch != Arch::cuda && config.arch != Arch::vulkan,
              "offload execution plans require CUDA or Vulkan, got {}", arch_name(config.arch));
  if (config.arch == Arch::vulkan) {
    TI_ERROR_IF(!plan->fusion_groups.empty(), "Vulkan task plans do not support fusion");
    for (const auto &spec : plan->source_tasks) {
      TI_ERROR_IF(spec.thread_local_mode != Kernel::TaskLaunchThreadLocalMode::automatic ||
                      spec.cuda_min_blocks_per_sm != 2 || spec.cuda_max_registers != -1 ||
                      spec.grid_residency_waves != 0 || spec.range_work_per_thread_target != 1 ||
                      spec.sparse_list_policy != "saturating" || spec.memory_strategy != "direct",
                  "Vulkan task plans only support workgroup and range dispatch selection");
    }
  }
  TI_ERROR_IF(!ir->is<Block>(),
              "offload execution plan expected an offloaded kernel block");

  std::vector<OffloadedStmt *> tasks;
  for (const auto &stmt : ir->as<Block>()->statements) {
    if (auto *task = stmt->cast<OffloadedStmt>(); task != nullptr) {
      tasks.push_back(task);
    }
  }
  TI_ERROR_IF(tasks.size() != plan->source_tasks.size(),
              "offload execution plan topology mismatch: expected {} task(s), "
              "lowering produced {}",
              plan->source_tasks.size(), tasks.size());
  for (std::size_t index = 0; index < tasks.size(); ++index) {
    auto *task = tasks[index];
    const auto &spec = plan->source_tasks[index];
    const auto physical_type =
        task_type_after_dense_demotion(*task, config.demote_dense_struct_fors);
    const auto actual_kind = OffloadedStmt::task_type_name(physical_type);
    // Plans describe final physical tasks. All-dense struct-fors are still
    // present here, before offload_to_executable performs their established
    // one-task-to-one-task range demotion. Match only that proven transition.
    TI_ERROR_IF(spec.task_index != index || spec.task_kind != actual_kind,
                "offload execution plan source topology mismatch at task {}: "
                "expected {}, got {}",
                index, spec.task_kind, actual_kind);
    if (spec.workgroup_size == 0 ||
        spec.workgroup_size == task->block_dim) {
      continue;
    }
    TI_ERROR_IF(physical_type != OffloadedStmt::TaskType::range_for,
                "offload execution plan workgroup control applies only to "
                "range_for tasks");
    TI_ERROR_IF(task->source_block_dim_explicit,
                "offload execution plan cannot replace the source-owned "
                "block_dim={} contract on task {} with {}",
                task->block_dim, index, spec.workgroup_size);
    const std::string reason = BlockSensitiveOperationFinder::run(task);
    TI_ERROR_IF(!reason.empty(),
                "offload execution plan cannot change block_dim for task {} "
                "containing {}",
                index, reason);
    task->block_dim = spec.workgroup_size;
  }
  if (!plan->fusion_groups.empty()) {
    apply_bounded_pointwise_offload_fusion(ir->as<Block>(), config, *plan, tasks);
  }
}

}  // namespace

void lower_portable_reverse_ast(IRNode *root) {
  // Segment boundaries and the unpacked parameter prefix exist only on
  // the producer. The target still owns differentiation and scheduling.
  const auto copies = loop_parameter_copies(root, AutodiffMode::kReverse);
  reverse_segments(root);
  frontend_type_check(root);
  lower_ast(root, /*portable_schedule=*/true);
  CheckLoopParameterCopies::run(root, copies);
}

void compile_to_offloads(IRNode *ir,
                         const CompileConfig &config,
                         const Kernel *kernel,
                         bool verbose,
                         AutodiffMode autodiff_mode,
                         bool ad_use_stack,
                         bool start_from_ast,
                         GraphKernelMetadata *graph_metadata,
                         bool stop_before_offload) {
  TI_AUTO_PROF;
  TI_COMPILE_PROFILER("cpp.ir.compile_to_offloads");

  const auto task_launch_policy =
      apply_task_launch_policy(ir, config, kernel, start_from_ast);

  auto print = make_pass_printer(verbose, config.print_ir_dbg_info,
                                 kernel->get_name(), ir);
  print("Initial IR");

  if (!verbose && config.print_preprocessed_ir && start_from_ast) {
    TI_INFO("[{}] {}:", kernel->get_name(), "Preprocessed IR");
    std::cout << std::flush;
    irpass::re_id(ir);
    irpass::print(ir);
    std::cout << std::flush;
  }

  const auto parameter_copies = loop_parameter_copies(ir, autodiff_mode);
  if (autodiff_mode == AutodiffMode::kReverse) {
    irpass::reverse_segments(ir);
    print("Segment reversed (for autodiff)");
  }

  if (start_from_ast) {
    {
      TI_COMPILE_PROFILER("cpp.ir.frontend_type_check");
      irpass::frontend_type_check(ir);
    }
    {
      TI_COMPILE_PROFILER("cpp.ir.lower_ast");
      irpass::lower_ast(ir);
    }
    print("Lowered");
  }

  {
    TI_COMPILE_PROFILER("cpp.ir.compile_functions");
    irpass::compile_taichi_functions(ir, config,
                                     Function::IRStage::BeforeLowerAccess);
    irpass::analysis::gather_func_store_dests(ir);
    irpass::compile_taichi_functions(ir, config,
                                     Function::IRStage::OptimizedIR);
    irpass::analysis::gather_func_store_dests(ir);
  }
  validate_task_launch_policy_body(ir, task_launch_policy);
  CheckLoopParameterCopies::run(ir, parameter_copies);

  auto cpu_workgroups = [&] {
    TI_COMPILE_PROFILER("cpp.ir.validate_shared_array_scope");
    return irpass::validate_shared_array_scope(ir, config.arch);
  }();

  {
    TI_COMPILE_PROFILER("cpp.ir.eliminate_immutable_local_vars");
    irpass::eliminate_immutable_local_vars(ir);
  }
  print("Immutable local vars eliminated");

  {
    TI_COMPILE_PROFILER("cpp.ir.type_check.initial");
    irpass::type_check(ir, config);
    if (!cpu_workgroups.empty()) {
      for (auto *range : cpu_workgroups)
        materialize_cpu_workgroup(*range, config, false);
      irpass::type_check(ir, config);
    }
  }
  print("Typechecked");
  irpass::analysis::verify(ir);

  // P9.A-3 (F3): IR-level reverse fallback for auto_real_function-promoted
  // @ti.func calls. Default budget=0 -> visitor short-circuits (no IR walk
  // overhead beyond a single accept()); positive budget enables selective
  // inline-back of small callees so frequent-call hot-paths don't pay a
  // perma-FuncCallStmt cost. LLVM-only by gate (FuncCallStmt visitor lives
  // only in codegen_llvm.cpp; non-LLVM auto_real_function is rejected at
  // F2's _can_auto_promote, so no FuncCallStmt should reach here for them).
  if (config.auto_real_function_inline_budget != 0 &&
      arch_uses_llvm(config.arch)) {
    TI_COMPILE_PROFILER("cpp.ir.auto_real_function_inline");
    InliningPass::Args inl_args;
    inl_args.budget = config.auto_real_function_inline_budget;
    if (irpass::inlining(ir, config, inl_args)) {
      irpass::type_check(ir, config);
      print("Auto-real-function partial inlined back");
      irpass::analysis::verify(ir);
    }
  }

  // TODO: strictly enforce bit vectorization for x86 cpu and CUDA now
  //       create a separate CompileConfig flag for the new pass
  if (arch_is_cpu(config.arch) || config.arch == Arch::cuda ||
      config.arch == Arch::amdgpu) {
    TI_COMPILE_PROFILER("cpp.ir.bit_loop_vectorize");
    irpass::bit_loop_vectorize(ir);
    irpass::type_check(ir, config);
    print("Bit Loop Vectorized");
    irpass::analysis::verify(ir);
  }

  // Removes MatrixOfMatrixPtrStmt & MatrixOfGlobalPtrStmt
  {
    TI_COMPILE_PROFILER("cpp.ir.lower_matrix_ptr");
    irpass::lower_matrix_ptr(ir, config.force_scalarize_matrix);
  }
  print("Matrix ptr lowered");

  if (config.force_scalarize_matrix) {
    TI_COMPILE_PROFILER("cpp.ir.scalarize.force_matrix");
    irpass::scalarize(ir, false /*half2_optimization_enabled*/, false,
                     arch_is_cpu(config.arch));

    irpass::die(ir);
    print("Scalarized");
  }

  {
    TI_COMPILE_PROFILER("cpp.ir.full_simplify.I");
    irpass::full_simplify(
        ir, config,
        {false, /*autodiff_enabled*/ autodiff_mode != AutodiffMode::kNone,
         kernel->get_name(), verbose});
  }
  print("Simplified I");
  irpass::analysis::verify(ir);

  // Track whether any IR-mutating pass has run since "Simplified I". If not,
  // "Simplified II" below is a no-op (full_simplify on an already-simplified
  // IR converges in one round) and can be skipped — saving one full pass over
  // every kernel that has no external arrays / no autodiff / no debug checks.
  // (P2.a: full_simplify dirty-flag dedupe.)
  bool dirty_since_simplify_i = [&]() {
    TI_COMPILE_PROFILER("cpp.ir.external_ptr_boundary");
    return irpass::handle_external_ptr_boundary(ir, config);
  }();
  if ((config.arch == Arch::cuda || config.arch == Arch::vulkan) &&
      config.opt_level > 0 && !config.debug &&
      !task_launch_policy.active) {
    auto *root = ir->as<Block>();
    // Walk backwards: flattening inserts constant bounds before the loop.
    for (int i = int(root->size()) - 1; i >= 0; --i) {
      if (auto *loop = (*root)[i]->cast<RangeForStmt>()) {
        if (dense_grid::parallelize(loop)) {
          dirty_since_simplify_i = true;
          print("Parallelized dense grid");
        }
      }
    }
  }
  print("External ptr boundary processed");

  if (is_extension_supported(config.arch, Extension::mesh)) {
    irpass::analysis::gather_meshfor_relation_types(ir);
  }

  if (config.debug && autodiff_mode == AutodiffMode::kCheckAutodiffValid) {
    // Check whether the kernel obeys the autodiff limitation e.g., gloabl data
    // access rule
    // This check should be performed in the forward kernel i.e., autodiff_mode
    // == AutodiffMode::kCheckAutodiffValid
    {
      TI_COMPILE_PROFILER("cpp.ir.autodiff.validation");
      irpass::demote_atomics(ir, config);
      irpass::differentiation_validation_check(ir, config, kernel->get_name());
    }
    irpass::analysis::verify(ir);
    // demote_atomics + differentiation_validation_check both mutate IR.
    dirty_since_simplify_i = true;
  }

  if (autodiff_mode == AutodiffMode::kReverse ||
      autodiff_mode == AutodiffMode::kForward) {
    // Remove local atomics here so that we don't have to handle their gradients
    {
      TI_COMPILE_PROFILER("cpp.ir.autodiff.transform");
      irpass::demote_atomics(ir, config);

      irpass::full_simplify(
          ir, config,
          {false, /*autodiff_enabled*/ true, kernel->get_name(), verbose});
      // Nested reverse loops turn surviving local control state into AD
      // stacks. Clean that state before differentiation even in the fast
      // tier. On CPU and Vulkan, simplifying repeated reads before AD also
      // avoids generating separate gradient atomics for equivalent reads.
      if (!config.advanced_optimization && config.cfg_optimization &&
          autodiff_mode == AutodiffMode::kReverse &&
          irpass::analysis::any_statement(ir, [](Stmt *stmt) {
            // any_statement visits non-container statements. Inspect a local
            // allocation's ancestors instead of querying loop containers.
            if (!stmt->is<AllocaStmt>())
              return false;
            int loops = 0;
            for (auto *block = stmt->parent; block && block->parent_stmt();
                 block = block->parent_stmt()->parent) {
              auto *parent = block->parent_stmt();
              if ((parent->is<RangeForStmt>() ||
                   parent->is<StructForStmt>()) &&
                  ++loops == 2)
                return true;
            }
            return false;
          })) {
        if (config.arch == Arch::vulkan ||
            (arch_is_cpu(config.arch) && config.opt_level > 0 &&
             config.fast_math && !config.debug)) {
          // Keep this preparation bounded to one global pass batch and to
          // this pre-AD phase. Retain the AD memory guards and fast_math;
          // primal kernels and later lowering keep the requested tier.
          auto pre_ad_config = config;
          pre_ad_config.advanced_optimization = true;
          pre_ad_config.full_simplify_global_iter_cap = 1;
          irpass::full_simplify(ir, pre_ad_config,
                              {false, true, kernel->get_name(), verbose});
        }
        irpass::cfg_optimization(ir, true, true,
                                !config.real_matrix_scalarize &&
                                    !config.force_scalarize_matrix);
        irpass::alg_simp(ir, config);
        irpass::die(ir);
      }
      irpass::auto_diff(ir, config, autodiff_mode, ad_use_stack);
      // TODO: Be carefull with the full_simplify when do high-order autodiff
      irpass::full_simplify(
          ir, config,
          {false, /*autodiff_enabled*/ false, kernel->get_name(), verbose});
    }
    print("Gradient");
    irpass::analysis::verify(ir);
    // The two full_simplify calls above already left the IR in a fixed-point
    // state, so the post-flag_access full_simplify below is also redundant
    // for this branch. Keep the dirty flag false.
    dirty_since_simplify_i = false;
  }

  if (config.check_out_of_bound) {
    {
      TI_COMPILE_PROFILER("cpp.ir.check_out_of_bound");
      irpass::check_out_of_bound(ir, config, {kernel->get_name()});
    }
    print("Bound checked");
    irpass::analysis::verify(ir);
    dirty_since_simplify_i = true;
  }

  irpass::flag_access(ir);
  print("Access flagged I");
  irpass::analysis::verify(ir);
  // flag_access only mutates GlobalPtrStmt::activate metadata; full_simplify
  // ignores that field entirely. So flag_access does NOT make the IR dirty
  // for the purposes of simplification.

  if (dirty_since_simplify_i) {
    {
      TI_COMPILE_PROFILER("cpp.ir.full_simplify.II");
      irpass::full_simplify(ir, config,
                            {false, /*autodiff_enabled*/ false,
                             kernel->get_name(), verbose});
    }
    print("Simplified II");
    irpass::analysis::verify(ir);
  } else {
    print("Simplified II (skipped: IR unchanged since Simplified I)");
  }

  if (graph_metadata != nullptr) {
    TI_COMPILE_PROFILER("cpp.analysis.graph_kernel_metadata");
    *graph_metadata = analyze_graph_kernel_metadata(ir, kernel);
  }
  if (stop_before_offload) {
    return;
  }

  {
    TI_COMPILE_PROFILER("cpp.ir.offload");
    irpass::offload(ir, config);
  }
  validate_task_launch_policy_offloads(ir, task_launch_policy);
  print("Offloaded");
  irpass::analysis::verify(ir);
  // NOTE: There was an additional CFG pass here, removed in
  // https://github.com/taichi-dev/taichi/pull/8691
  irpass::flag_access(ir);
  print("Access flagged II");

  {
    TI_COMPILE_PROFILER("cpp.ir.full_simplify.III");
    irpass::full_simplify(
        ir, config,
        {false, /*autodiff_enabled*/ false, kernel->get_name(), verbose});
  }
  print("Simplified III");
  irpass::analysis::verify(ir);

  // The execution-plan topology is defined over physical tasks that survive
  // post-offload simplification.  Offloading may emit an empty serial bound
  // preamble which Simplified III removes; binding before this point would
  // make a plan reconstructed from the compiled task manifest stale by
  // construction.  Applying the plan here is still before TLS/BLS and LLVM
  // lowering, so task-owned compilation controls remain effective.
  apply_offload_execution_plan(ir, config, kernel, start_from_ast);
  print("Offload execution plan applied");
  irpass::analysis::verify(ir);
}

void offload_to_executable(IRNode *ir,
                           const CompileConfig &config,
                           const Kernel *kernel,
                           bool verbose,
                           bool determine_ad_stack_size,
                           bool lower_global_access,
                           bool make_thread_local,
                           bool make_block_local,
                           std::size_t first_task_index) {
  TI_AUTO_PROF;
  TI_COMPILE_PROFILER("cpp.ir.offload_to_executable");

  auto print = make_pass_printer(verbose, config.print_ir_dbg_info,
                                 kernel->get_name(), ir);

  // TODO: This is just a proof that we can demote struct-fors after offloading.
  // Eventually we might want the order to be TLS/BLS -> demote struct-for.
  // For now, putting this after TLS will disable TLS, because it can only
  // handle range-fors at this point.

  auto amgr = std::make_unique<AnalysisManager>();

  print("Start offload_to_executable");
  irpass::analysis::verify(ir);

  // P-Compile-1 cleanup (2026-05): the old driver-level full_simplify skip
  // path is retired. Current measurements show zero skip hits on the heavy
  // worker and no compile-time benefit, while the always-run path is the
  // stable behavior. Passes below may still return `bool` for their own local
  // contracts (e.g. conditional type_check), but offload_to_executable no
  // longer uses a dirty flag to skip simplifies.

  if (config.detect_read_only) {
    TI_COMPILE_PROFILER("cpp.ir.exec.detect_read_only");
    irpass::detect_read_only(ir);
    print("Detect read-only accesses");
    // detect_read_only is a pure analysis pass — no IR mutation.
  }

  {
    TI_COMPILE_PROFILER("cpp.ir.exec.demote_atomics.I");
    if ((config.arch == Arch::cuda || config.arch == Arch::vulkan) &&
        config.opt_level > 0 && config.fast_math && !config.debug) {
      if (auto *block = ir->cast<Block>()) {
        for (auto &stmt : block->statements) {
          if (auto *task = stmt->cast<OffloadedStmt>())
            promote_dense_loop_accumulator(task);
        }
      } else if (auto *task = ir->cast<OffloadedStmt>()) {
        promote_dense_loop_accumulator(task);
      }
    }
    irpass::demote_atomics(ir, config);
  }
  print("Atomics demoted I");
  irpass::analysis::verify(ir);

  const auto &offload_plan = kernel->get_offload_execution_plan();
  const bool has_shared_staged_task =
      offload_plan.has_value() &&
      std::any_of(offload_plan->tasks.begin(), offload_plan->tasks.end(),
                  [](const auto &task) {
                    return task.memory_strategy == "shared_staged_1d" ||
                           task.memory_strategy == "shared_staged_2d";
                  });
  if (has_shared_staged_task) {
    TI_COMPILE_PROFILER("cpp.ir.exec.make_external_shared_staged");
    irpass::make_external_shared_staged(ir, config, kernel);
    irpass::type_check(ir, config);
    print("Make external shared-staged range");
    irpass::analysis::verify(ir);
  }

  if (config.cache_loop_invariant_global_vars) {
    TI_COMPILE_PROFILER("cpp.ir.exec.cache_loop_invariant");
    irpass::cache_loop_invariant_global_vars(ir, config);
    print("Cache loop-invariant global vars");
  }

  if (config.demote_dense_struct_fors) {
    TI_COMPILE_PROFILER("cpp.ir.exec.demote_dense_struct_fors");
    if (irpass::demote_dense_struct_fors(ir)) {
      irpass::type_check(ir, config);
    }
    print("Dense struct-for demoted");
    irpass::analysis::verify(ir);
  }

  if (config.make_cpu_multithreading_loop && arch_is_cpu(config.arch)) {
    TI_COMPILE_PROFILER("cpp.ir.exec.cpu_multithread_range_for");
    irpass::make_cpu_multithreaded_range_for(ir, config);
    irpass::type_check(ir, config);
    print("Make CPU multithreaded range-for");
    irpass::analysis::verify(ir);
  }

  if (is_extension_supported(config.arch, Extension::mesh) &&
      config.demote_no_access_mesh_fors) {
    irpass::demote_no_access_mesh_fors(ir);
    irpass::type_check(ir, config);
    print("No-access mesh-for demoted");
    irpass::analysis::verify(ir);
  }

  if (make_thread_local) {
    TI_COMPILE_PROFILER("cpp.ir.exec.make_thread_local");
    irpass::make_thread_local(ir, config);
    print("Make thread local");
  }

  if (is_extension_supported(config.arch, Extension::mesh)) {
    TI_COMPILE_PROFILER("cpp.ir.exec.make_mesh_thread_local");
    irpass::make_mesh_thread_local(ir, config, {kernel->get_name()});
    print("Make mesh thread local");
    if (config.make_mesh_block_local && config.arch == Arch::cuda) {
      irpass::make_mesh_block_local(ir, config, {kernel->get_name()});
      irpass::full_simplify(
          ir, config,
          {false, /*autodiff_enabled*/ false, kernel->get_name(), verbose});
      print("Simplified X");
    }
  }

  if (make_block_local) {
    TI_COMPILE_PROFILER("cpp.ir.exec.make_block_local");
    irpass::make_block_local(
        ir, config, {kernel->get_name(), verbose, kernel->program});
    print("Make block local");
  }

  if (is_extension_supported(config.arch, Extension::mesh)) {
    irpass::demote_mesh_statements(ir, config, {kernel->get_name()});
    print("Demote mesh statements");
  }

  {
    TI_COMPILE_PROFILER("cpp.ir.exec.demote_atomics.II");
    irpass::demote_atomics(ir, config);
  }
  print("Atomics demoted II");
  irpass::analysis::verify(ir);

  if (is_extension_supported(config.arch, Extension::quant) &&
      config.quant_opt_atomic_demotion) {
    irpass::analysis::gather_uniquely_accessed_bit_structs(ir, amgr.get());
  }

  irpass::remove_range_assumption(ir);
  print("Remove range assumption");

  irpass::remove_loop_unique(ir);
  print("Remove loop_unique");
  irpass::analysis::verify(ir);

  if (lower_global_access) {
    {
      TI_COMPILE_PROFILER("cpp.ir.exec.full_simplify.before_lower_access");
      irpass::full_simplify(
          ir, config,
          {false, /*autodiff_enabled*/ false, kernel->get_name(), verbose});
    }
    print("Simplified before lower access");

    {
      TI_COMPILE_PROFILER("cpp.ir.exec.lower_access");
      irpass::lower_access(ir, config, {kernel->no_activate, true});
    }
    print("Access lowered");
    irpass::analysis::verify(ir);

    irpass::die(ir);
    print("DIE");
    irpass::analysis::verify(ir);

    irpass::flag_access(ir);
    // flag_access mutates GlobalPtrStmt::activate. The downstream
    // "Simplified IV" pass is always run after the fused-pass cleanup.
    print("Access flagged III");
    irpass::analysis::verify(ir);
  }

  {
    TI_COMPILE_PROFILER("cpp.ir.exec.demote_operations");
    irpass::demote_operations(ir, config);
  }
  print("Operations demoted");

  {
    TI_COMPILE_PROFILER("cpp.ir.exec.full_simplify.IV");
    irpass::full_simplify(
        ir, config,
        {lower_global_access, /*autodiff_enabled*/ false, kernel->get_name(),
         verbose});
  }
  print("Simplified IV");

  if (determine_ad_stack_size) {
    irpass::determine_ad_stack_size(ir, config);
    print("Autodiff stack size determined");
  }

  if (is_extension_supported(config.arch, Extension::quant)) {
    irpass::optimize_bit_struct_stores(ir, config, amgr.get());
    print("Bit struct stores optimized");
  }

  bool half2_optimization_enabled =
      (config.arch == Arch::cuda && config.half2_vectorization &&
       !get_custom_cuda_library_path().empty());
  if (config.real_matrix_scalarize) {
    TI_COMPILE_PROFILER("cpp.ir.exec.scalarize.real_matrix");
    if (irpass::scalarize(ir, half2_optimization_enabled, config.fast_math,
                         arch_is_cpu(config.arch))) {
      irpass::die(ir);
      print("DIE");

      // Remove redundant MatrixInitStmt inserted during scalarization
      irpass::full_simplify(
          ir, config,
          {false, /*autodiff_enabled*/ false, kernel->get_name(), verbose});
      print("Scalarized");
    }
  }

  // Resolve only the ordinary default, after TLS/BLS and dense-loop lowering
  // expose the final safety facts, and before either backend emits code and
  // launch metadata. Only an owned block axis prevents default selection;
  // compile-tier/register/TLS requests do not own unrelated launch geometry.
  // Final TLS/BLS proofs still reject unsafe changes. The same compiler path
  // serves JIT, Graph and AOT; frozen compiled dispatches are never rewritten.
  if (config.arch == Arch::cuda || config.arch == Arch::vulkan) {
    TI_COMPILE_PROFILER("cpp.ir.exec.select_default_gpu_block_size");
    auto task_index = first_task_index;
    const auto select = [&](OffloadedStmt *task) {
      const auto index = task_index++;
      if (task->host_block_dim)
        return;  // prepare owns the actual block; the stored value is an upper bound.
      const char *owner = task->source_block_dim_explicit ? "source loop/launch policy" : nullptr;
      if (offload_plan) {
        TI_ASSERT(index < offload_plan->tasks.size());
        if (offload_plan->tasks[index].workgroup_size != 0)
          owner = "task execution plan";
      }
      if (!owner && config.default_gpu_block_dim != CompileConfig{}.default_gpu_block_dim)
        owner = "global default_gpu_block_dim";
      if (owner) {
        // A different heuristic preference is not itself a problem. Advise
        // only when all possible work fits one subgroup but the explicit
        // block reserves more lanes. No inferred occupancy/performance claim.
        const auto bound = proven_range_iteration_upper_bound(*task);
        const auto subgroup = config.gpu_subgroup_size ? config.gpu_subgroup_size : 32;
        if (!bound || *bound <= 0 || *bound > subgroup || task->block_dim <= subgroup)
          return;
        const int suggested = select_default_gpu_block_size(
            *task, config.gpu_compute_unit_count, config.gpu_subgroup_size,
            /*respect_source_block=*/false);
        if (suggested != task->block_dim) {
          TI_WARN("[block-advice] Kernel '{}' task {}: keeping block_dim={} "
                  "from {}. At most {} independent iterations fit one "
                  "{}-lane subgroup; this block reserves additional idle lanes. "
                  "Consider {} after measurement. This is a heuristic, not a "
                  "measured speedup. For multi-task kernels, inspect each "
                  "loop's workload separately.",
                  kernel->get_name(), index, task->block_dim, owner, *bound,
                  subgroup, suggested);
        }
        return;
      }
      if (kernel->get_task_launch_policy())
        return;
      task->block_dim = select_default_gpu_block_size(
          *task, config.gpu_compute_unit_count, config.gpu_subgroup_size);
    };
    if (auto *task = ir->cast<OffloadedStmt>()) {
      select(task);  // LLVM lowers one task at a time.
    } else if (auto *block = ir->cast<Block>()) {
      for (const auto &statement : block->statements)
        if (auto *task = statement->cast<OffloadedStmt>())
          select(task);
    }
  }

  // Final field registration correctness & type checking
  {
    TI_COMPILE_PROFILER("cpp.ir.exec.type_check.final");
    irpass::type_check(ir, config);
  }
  irpass::analysis::verify(ir);
}

void compile_to_executable(IRNode *ir,
                           const CompileConfig &config,
                           const Kernel *kernel,
                           AutodiffMode autodiff_mode,
                           bool ad_use_stack,
                           bool verbose,
                           bool lower_global_access,
                           bool make_thread_local,
                           bool make_block_local,
                           bool start_from_ast,
                           GraphKernelMetadata *graph_metadata) {
  TI_AUTO_PROF;
  TI_COMPILE_PROFILER("cpp.ir.compile_to_executable");

  compile_to_offloads(ir, config, kernel, verbose, autodiff_mode, ad_use_stack,
                      start_from_ast, graph_metadata);

  offload_to_executable(
      ir, config, kernel, verbose,
      /*determine_ad_stack_size=*/autodiff_mode == AutodiffMode::kReverse &&
          ad_use_stack,
      lower_global_access, make_thread_local, make_block_local);
}

void compile_function(IRNode *ir,
                      const CompileConfig &config,
                      Function *func,
                      AutodiffMode autodiff_mode,
                      bool verbose,
                      Function::IRStage target_stage) {
  TI_AUTO_PROF;

  auto current_stage = func->ir_stage();
  auto print = make_pass_printer(verbose, config.print_ir_dbg_info,
                                 func->get_name(), ir);
  print("Initial IR");

  if (target_stage >= Function::IRStage::BeforeLowerAccess &&
      current_stage < Function::IRStage::BeforeLowerAccess) {
    func->preserve_source_ir();
    const auto parameter_copies = loop_parameter_copies(ir, autodiff_mode);
    if (autodiff_mode == AutodiffMode::kReverse) {
      irpass::reverse_segments(ir);
      print("Segment reversed (for autodiff)");
    }

    if (current_stage < Function::IRStage::InitialIR) {
      irpass::frontend_type_check(ir);
      irpass::lower_ast(ir);
      print("Lowered");
    }
    CheckLoopParameterCopies::run(ir, parameter_copies);

    // Removes MatrixOfMatrixPtrStmt & MatrixOfGlobalPtrStmt
    irpass::lower_matrix_ptr(ir, config.force_scalarize_matrix);
    print("Matrix ptr lowered");

    irpass::demote_atomics(ir, config);
    print("Atomics demoted");
    irpass::associate_continue_scope(ir, config);
    print("Associated continue scope");
    func->set_ir_stage(Function::IRStage::BeforeLowerAccess);
  }

  if (config.force_scalarize_matrix) {
    irpass::scalarize(ir, false /*half2_optimization_enabled*/, false,
                     arch_is_cpu(config.arch));
  }

  if (target_stage >= Function::IRStage::OptimizedIR &&
      current_stage < Function::IRStage::OptimizedIR) {
    irpass::lower_access(ir, config, {{}, true});
    print("Access lowered");
    irpass::analysis::verify(ir);

    irpass::die(ir);
    print("DIE");
    irpass::analysis::verify(ir);

    irpass::flag_access(ir);
    print("Access flagged III");
    irpass::analysis::verify(ir);

    irpass::type_check(ir, config);
    print("Typechecked");

    irpass::demote_operations(ir, config);
    print("Operations demoted");

    if (config.real_matrix_scalarize) {
      if (irpass::scalarize(ir, false /*half2_optimization_enabled*/,
                            config.fast_math, arch_is_cpu(config.arch))) {
        // Remove redundant MatrixInitStmt inserted during scalarization
        irpass::die(ir);
        print("Scalarized");
      }
    }

    irpass::full_simplify(ir, config,
                          {true, autodiff_mode != AutodiffMode::kNone,
                           func->get_name(), verbose});
    print("Simplified");
    irpass::analysis::verify(ir);
    func->set_ir_stage(Function::IRStage::OptimizedIR);
  }
}

}  // namespace irpass

}  // namespace taichi::lang
