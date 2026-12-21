#include "taichi/ir/ir.h"
#include "taichi/ir/statements.h"
#include "taichi/ir/range_bound_uses.h"
#include "taichi/ir/transforms.h"
#include "taichi/ir/analysis.h"
#include "taichi/ir/visitors.h"
#include "taichi/ir/stmt_use_index.h"
#include "taichi/transforms/simplify.h"
#include "taichi/program/kernel.h"
#include "taichi/program/program.h"
#include "taichi/transforms/utils.h"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <map>
#include <set>
#include <typeindex>
#include <unordered_set>
#include <utility>

namespace taichi::lang {

// P-Compile-1 phase 2-A inner profiling counters. Updated by `full_simplify`.
namespace {
std::atomic<uint64_t> g_fs_entries{0};
std::atomic<uint64_t> g_fs_noop{0};
std::atomic<uint64_t> g_fs_iters{0};
}  // namespace

namespace irpass {
void get_fs_inner_stats(uint64_t *entries,
                        uint64_t *noop_returns,
                        uint64_t *total_iterations) {
  if (entries) *entries = g_fs_entries.load(std::memory_order_relaxed);
  if (noop_returns) *noop_returns = g_fs_noop.load(std::memory_order_relaxed);
  if (total_iterations)
    *total_iterations = g_fs_iters.load(std::memory_order_relaxed);
}
void reset_fs_inner_stats() {
  g_fs_entries.store(0, std::memory_order_relaxed);
  g_fs_noop.store(0, std::memory_order_relaxed);
  g_fs_iters.store(0, std::memory_order_relaxed);
}
}  // namespace irpass

// Common subexpression elimination, store forwarding, useless local store
// elimination; Simplify if statements into conditional stores.
class BasicBlockSimplify : public IRVisitor {
 public:
  Block *block;

  int current_stmt_id;
  std::set<int> &visited;
  StructForStmt *current_struct_for;
  CompileConfig config;
  DelayedIRModifier modifier;
  StmtUseIndex uses_;
  bool linearized_block_{false};
  struct LoadCandidate {
    GlobalLoadStmt *load;
    int checked_through;
  };
  // One still-valid representative per address and result type. An intervening
  // write invalidates all older representatives of that address as well.
  std::unordered_map<Stmt *, std::vector<LoadCandidate>> global_loads_;
  std::map<std::vector<int>, GlobalPtrStmt *> dense_read_keys_;

  BasicBlockSimplify(Block *block,
                     std::set<int> &visited,
                     StructForStmt *current_struct_for,
                     const CompileConfig &config)
      : block(block),
        visited(visited),
        current_struct_for(current_struct_for),
        config(config) {
    allow_undefined_visitor = true;
    invoke_default_visitor = false;
  }

  bool is_done(Stmt *stmt) {
    return visited.find(stmt->instance_id) != visited.end();
  }

  void set_done(Stmt *stmt) {
    visited.insert(stmt->instance_id);
  }

  void prepare_use_index() {
    TI_AUTO_PROF;
    uses_.rebuild(block, block);
    // Match the existing replacement scope: descendants plus registered
    // operands in ancestor blocks, without walking sibling subtrees.
    for (auto *parent = block->parent_block(); parent;
         parent = parent->parent_block()) {
      for (auto &ancestor_stmt : parent->statements)
        uses_.add_user(ancestor_stmt.get());
    }
  }

  void replace_usages(Stmt *stmt, Stmt *replacement) {
    if (!uses_.valid())
      prepare_use_index();
    uses_.replace_uses(stmt, replacement);
  }

  template <typename Mutation>
  void change_operands(Stmt *stmt, Mutation mutation) {
    if (uses_.valid())
      uses_.remove_user(stmt);
    mutation();
    if (uses_.valid())
      uses_.add_user(stmt);
  }

  void accept_block() {
    // Delayed insertions/deletions and type checks became visible together.
    // A no-op iteration does not need to rebuild any use information.
    uses_.invalidate();
    global_loads_.clear();
    dense_read_keys_.clear();
    linearized_block_ = false;
    for (int i = 0; i < (int)block->statements.size(); i++) {
      current_stmt_id = i;
      block->statements[i]->accept(this);
    }
    // All delayed edits become visible together. Checking this same block
    // once per lowered index would repeatedly visit the identical final IR.
    // Keep the individual load/select checks queued by if simplification.
    if (linearized_block_)
      modifier.type_check(block, config);
  }

  static bool run(Block *block,
                  std::set<int> &visited,
                  StructForStmt *current_struct_for,
                  const CompileConfig &config) {
    BasicBlockSimplify simplifier(block, visited, current_struct_for, config);
    bool ir_modified = false;
    while (true) {
      simplifier.accept_block();
      if (simplifier.modifier.modify_ir()) {
        ir_modified = true;
      } else {
        break;
      }
    }
    return ir_modified;
  }

  // Fast Vulkan skips AlgSimp. Apply its fast-math zero-product rule
  // before scalarization, while a whole field read can still be removed.
  // Keep strict arithmetic and the evaluation of effectful operands intact.
  void visit(BinaryOpStmt *stmt) override {
    if (stmt->op_type != BinaryOpType::mul || config.arch != Arch::vulkan ||
        config.advanced_optimization || !config.fast_math || config.debug ||
        config.opt_level == 0 || !stmt->ret_type->is<TensorType>() ||
        stmt->ret_type.get_element_type() != PrimitiveType::f32)
      return;
    auto *load = stmt->lhs->cast<GlobalLoadStmt>();
    auto *zero = stmt->rhs->cast<MatrixInitStmt>();
    if (!load) {
      load = stmt->rhs->cast<GlobalLoadStmt>();
      zero = stmt->lhs->cast<MatrixInitStmt>();
    }
    auto *ptr = load ? load->src->cast<GlobalPtrStmt>() : nullptr;
    if (!ptr || !ptr->snode->is_place() || !ptr->snode->is_path_all_dense ||
        ptr->is_cell_access || ptr->is_bit_vectorized || ptr->snode->is_bit_level ||
        ptr->snode->dt != PrimitiveType::f32 || load->ret_type != stmt->ret_type ||
        !zero || zero->ret_type != stmt->ret_type || zero->values.empty())
      return;
    if (std::all_of(zero->values.begin(), zero->values.end(), [](Stmt *s) {
          auto *c = s->cast<ConstStmt>();
          return c && c->val.equal_value(0);
        })) {
      replace_usages(stmt, zero);
      modifier.erase(stmt);
    }
  }

  // Forward a whole dense tensor only after an in-place update. On
  // Vulkan, forwarding a plain overwrite also removes the last read
  // from the binding and can make the resulting store-only shader slower.
  Stmt *updated_dense_tensor(GlobalLoadStmt *load) {
    if (config.arch != Arch::vulkan || config.advanced_optimization ||
        config.debug || config.opt_level == 0 ||
        !load->ret_type->is<TensorType>() || !block->parent_stmt() ||
        !block->parent_stmt()->is<OffloadedStmt>())
      return nullptr;
    auto *ptr = load->src->cast<GlobalPtrStmt>();
    if (!ptr || !ptr->snode->is_place() || !ptr->snode->is_path_all_dense ||
        ptr->snode->is_bit_level || ptr->is_bit_vectorized ||
        ptr->is_cell_access || ptr->ret_type.ptr_removed() != load->ret_type)
      return nullptr;
    const auto dt = ptr->snode->dt;
    if (dt != load->ret_type.get_element_type() ||
        (dt != PrimitiveType::f32 && dt != PrimitiveType::i32 &&
         dt != PrimitiveType::u32))
      return nullptr;

    auto same_cell = [ptr](Stmt *addr) {
      auto *p = addr->cast<GlobalPtrStmt>();
      return p && p->snode == ptr->snode && p->ret_type == ptr->ret_type &&
             !p->is_cell_access && !p->is_bit_vectorized &&
             p->indices == ptr->indices;
    };
    // Stop at the first possible effect, including any branch, atomic,
    // component write or call. The search never crosses another load.
    for (int j = current_stmt_id - 1; j >= 0; --j) {
      auto *s = block->statements[j].get();
      if (s->is<ConstStmt>() || s->is<MatrixInitStmt>() ||
          s->is<BinaryOpStmt>() || s->is<UnaryOpStmt>() ||
          (s->is<GlobalPtrStmt>() && !s->as<GlobalPtrStmt>()->activate))
        continue;
      auto *store = s->cast<GlobalStoreStmt>();
      if (!store || !same_cell(store->dest))
        break;
      auto *op = store->val->cast<BinaryOpStmt>();
      if (!op || op->ret_type != load->ret_type)
        break;
      for (auto *input : {op->lhs, op->rhs}) {
        auto *read = input->cast<GlobalLoadStmt>();
        if (read && same_cell(read->src))
          return op;
      }
      break;
    }
    return nullptr;
  }

  static GlobalPtrStmt *direct_dense_ptr(Stmt *addr) {
    auto *ptr = addr->cast<GlobalPtrStmt>();
    if (!ptr || !ptr->snode->is_place() || !ptr->snode->is_path_all_dense ||
        ptr->snode->is_bit_level || ptr->is_cell_access ||
        ptr->is_bit_vectorized || !ptr->snode->parent)
      return nullptr;
    auto dt = ptr->ret_type.ptr_removed();
    if (dt->is<TensorType>())
      dt = dt.get_element_type();
    if (dt != ptr->snode->dt || (dt != PrimitiveType::f32 &&
                                 dt != PrimitiveType::i32 &&
                                 dt != PrimitiveType::u32))
      return nullptr;
    return ptr;
  }

  // Unrolling creates fresh GlobalPtrStmts for the same field and SSA
  // indices. Share only the lookup key, never rewrite an activating pointer.
  GlobalPtrStmt *dense_read_key(GlobalLoadStmt *load) {
    if (config.arch != Arch::vulkan || config.advanced_optimization ||
        config.debug || config.opt_level == 0 || !block->parent_stmt() ||
        !block->parent_stmt()->is<OffloadedStmt>())
      return nullptr;
    auto *ptr = direct_dense_ptr(load->src);
    if (!ptr || ptr->ret_type.ptr_removed() != load->ret_type)
      return nullptr;
    std::vector<int> key{ptr->snode->id};
    for (auto *index : ptr->indices)
      key.push_back(index->instance_id);
    return dense_read_keys_.emplace(std::move(key), ptr).first->second;
  }

  static bool independent_dense_write(GlobalPtrStmt *read, Stmt *stmt) {
    Stmt *dest = nullptr;
    if (auto *atomic = stmt->cast<AtomicOpStmt>())
      dest = atomic->dest;
    else if (auto *store = stmt->cast<GlobalStoreStmt>())
      dest = store->dest;
    auto *write = dest ? direct_dense_ptr(dest) : nullptr;
    // A whole tensor can span sibling places. Keep every write within
    // the same parent, including writes to individual components, a fence.
    return write && write->snode->parent != read->snode->parent;
  }

  void visit(GlobalLoadStmt *stmt) override {
    if (auto *value = updated_dense_tensor(stmt)) {
      replace_usages(stmt, value);
      modifier.erase(stmt);
      return;
    }
    auto *dense = dense_read_key(stmt);
    auto &candidates = global_loads_[dense ? dense : stmt->src];
    for (auto &candidate : candidates) {
      if (candidate.load->ret_type != stmt->ret_type) {
        continue;
      }
      bool has_store = is_done(stmt) ||
                       (!dense && candidate.load->src != stmt->src);
      // Reused loads extend the checked interval. Never rescan its prefix on
      // the next load; this state is discarded after every delayed IR edit.
      for (int j = candidate.checked_through + 1;
           !has_store && j < current_stmt_id; ++j) {
        auto *intervening = block->statements[j].get();
        if (!config.advanced_optimization) {
          const bool abstract_pointer = intervening->is<GlobalPtrStmt>() ||
                                        intervening->is<MatrixOfGlobalPtrStmt>();
          has_store = intervening->is_container_statement() ||
                      (intervening->has_global_side_effect() &&
                       !abstract_pointer &&
                       !(dense && independent_dense_write(dense, intervening)));
        } else {
          has_store = irpass::analysis::any_statement(intervening, [&](Stmt *s) {
            if (auto store = s->cast<GlobalStoreStmt>())
              return irpass::analysis::maybe_same_address(store->dest, stmt->src);
            if (auto atomic = s->cast<AtomicOpStmt>())
              return irpass::analysis::maybe_same_address(atomic->dest, stmt->src);
            // Preserve unknown effects and inspect container bodies. Abstract
            // pointers carry activation intent; lower_access emits the effect.
            return s->has_global_side_effect() && !s->is_container_statement() &&
                   !s->is<GlobalPtrStmt>() && !s->is<MatrixOfGlobalPtrStmt>();
          });
        }
      }
      candidate.checked_through = current_stmt_id;
      if (!has_store) {
        replace_usages(stmt, candidate.load);
        modifier.erase(stmt);
        return;
      }
      candidate.load = stmt;
      set_done(stmt);
      return;
    }
    candidates.push_back({stmt, current_stmt_id});
    set_done(stmt);
  }

  void visit(IntegerOffsetStmt *stmt) override {
    if (stmt->offset == 0) {
      replace_usages(stmt, stmt->input);
      modifier.erase(stmt);
    }
  }

  void visit(UnaryOpStmt *stmt) override {
    if (stmt->op_type == UnaryOpType::abs) {
      auto operand_type = stmt->operand->ret_type;
      if (is_integral(operand_type) && is_unsigned(operand_type)) {
        // abs(u) -> u
        replace_usages(stmt, stmt->operand);
        modifier.erase(stmt);
      }
    }
  }
  template <typename T>
  static bool identical_vectors(const std::vector<T> &a,
                                const std::vector<T> &b) {
    if (a.size() != b.size()) {
      return false;
    } else {
      for (int i = 0; i < (int)a.size(); i++) {
        if (a[i] != b[i])
          return false;
      }
    }
    return true;
  }

  void visit(LinearizeStmt *stmt) override {
    if (!stmt->inputs.empty() && stmt->inputs.back()->is<IntegerOffsetStmt>()) {
      auto previous_offset = stmt->inputs.back()->as<IntegerOffsetStmt>();
      // push forward offset
      auto offset_stmt =
          Stmt::make<IntegerOffsetStmt>(stmt, previous_offset->offset);

      change_operands(stmt, [&] { stmt->inputs.back() = previous_offset->input; });
      replace_usages(stmt, offset_stmt.get());
      offset_stmt->as<IntegerOffsetStmt>()->input = stmt;
      modifier.insert_after(stmt, std::move(offset_stmt));
      return;
    }

    // Lower into a series of adds and muls.
    auto sum = Stmt::make<ConstStmt>(TypedConstant(0));
    auto stride_product = 1;
    for (int i = (int)stmt->inputs.size() - 1; i >= 0; i--) {
      auto stride_stmt = Stmt::make<ConstStmt>(TypedConstant(stride_product));
      auto mul = Stmt::make<BinaryOpStmt>(BinaryOpType::mul, stmt->inputs[i],
                                          stride_stmt.get());
      auto newsum =
          Stmt::make<BinaryOpStmt>(BinaryOpType::add, sum.get(), mul.get());
      modifier.insert_before(stmt, std::move(sum));
      sum = std::move(newsum);
      modifier.insert_before(stmt, std::move(stride_stmt));
      modifier.insert_before(stmt, std::move(mul));
      stride_product *= stmt->strides[i];
    }
    // Compare the result with 0 to make sure no overflow occurs under Debug
    // Mode.
    bool debug = config.debug;
    if (debug) {
      auto zero = Stmt::make<ConstStmt>(TypedConstant(0));
      auto check_sum =
          Stmt::make<BinaryOpStmt>(BinaryOpType::cmp_ge, sum.get(), zero.get());
      auto assert = Stmt::make<AssertStmt>(
          check_sum.get(),
          "The indices provided are too big!\n" + stmt->get_tb(),
          std::vector<Stmt *>());
      // Because Taichi's assertion is checked only after the execution of the
      // kernel, when the linear index overflows and goes negative, we have to
      // replace that with 0 to make sure that the rest of the kernel can still
      // complete. Otherwise, Taichi would crash due to illegal mem address.
      auto select = Stmt::make<TernaryOpStmt>(
          TernaryOpType::select, check_sum.get(), sum.get(), zero.get());

      modifier.insert_before(stmt, std::move(zero));
      modifier.insert_before(stmt, std::move(sum));
      modifier.insert_before(stmt, std::move(check_sum));
      modifier.insert_before(stmt, std::move(assert));
      replace_usages(stmt, select.get());
      modifier.insert_before(stmt, std::move(select));
    } else {
      replace_usages(stmt, sum.get());
      modifier.insert_before(stmt, std::move(sum));
    }
    modifier.erase(stmt);
    // get types of adds and muls
    linearized_block_ = true;
  }

  void visit(SNodeLookupStmt *stmt) override {
    if (is_done(stmt))
      return;

    if (stmt->input_index->is<IntegerOffsetStmt>()) {
      auto previous_offset = stmt->input_index->as<IntegerOffsetStmt>();
      // push forward offset

      auto snode = stmt->snode;
      // compute offset...
      for (int i = 0; i < (int)snode->ch.size(); i++) {
        TI_ASSERT(snode->ch[i]->type == SNodeType::place);
        TI_ASSERT(snode->ch[i]->dt->is_primitive(PrimitiveTypeID::i32) ||
                  snode->ch[i]->dt->is_primitive(PrimitiveTypeID::f32));
      }

      auto offset_stmt = Stmt::make<IntegerOffsetStmt>(
          stmt, previous_offset->offset * sizeof(int32) * (snode->ch.size()));

      change_operands(stmt, [&] { stmt->input_index = previous_offset->input; });
      replace_usages(stmt, offset_stmt.get());
      offset_stmt->as<IntegerOffsetStmt>()->input = stmt;
      modifier.insert_after(stmt, std::move(offset_stmt));
      return;
    }

    set_done(stmt);
  }

  void visit(GetChStmt *stmt) override {
    if (is_done(stmt))
      return;

    if (stmt->input_ptr->is<IntegerOffsetStmt>()) {
      auto previous_offset = stmt->input_ptr->as<IntegerOffsetStmt>();
      // push forward offset

      // auto snode = stmt->input_snode;
      auto offset_stmt = Stmt::make<IntegerOffsetStmt>(
          stmt, stmt->chid * sizeof(int32) + previous_offset->offset);

      change_operands(stmt, [&] { stmt->input_ptr = previous_offset->input; });
      replace_usages(stmt, offset_stmt.get());
      stmt->chid = 0;
      stmt->output_snode = stmt->input_snode->ch[stmt->chid].get();
      offset_stmt->as<IntegerOffsetStmt>()->input = stmt;
      modifier.insert_after(stmt, std::move(offset_stmt));
      return;
    }

    set_done(stmt);
  }

  void visit(WhileControlStmt *stmt) override {
    if (stmt->mask) {
      change_operands(stmt, [&] { stmt->mask = nullptr; });
      modifier.mark_as_modified();
      return;
    }
  }

  static bool is_global_write(Stmt *stmt) {
    return stmt->is<GlobalStoreStmt>() || stmt->is<AtomicOpStmt>();
  }

  static bool is_atomic_value_used(const stmt_vector &clause,
                                   int atomic_stmt_i) {
    // Cast type to check precondition
    const auto *stmt = clause[atomic_stmt_i]->as<AtomicOpStmt>();
    auto alloca = stmt->dest;

    for (std::size_t i = atomic_stmt_i + 1; i < clause.size(); ++i) {
      for (const auto &op : clause[i]->get_operands()) {
        if (op && (op->instance_id == stmt->instance_id ||
                   op->instance_id == alloca->instance_id)) {
          return true;
        }
      }
    }
    return false;
  }

  void visit(IfStmt *if_stmt) override {
    auto flatten = [&](stmt_vector &clause, bool true_branch) {
      bool plain_clause = true;  // no global store, no container

      // Here we try to move statements outside the clause;
      // Keep only global atomics/store, and other statements that have no
      // global side effects. LocalStore is kept and specially treated later.

      bool global_state_changed = false;
      for (int i = 0; i < (int)clause.size() && plain_clause; i++) {
        bool has_side_effects = clause[i]->is_container_statement() ||
                                clause[i]->has_global_side_effect();

        if (global_state_changed && clause[i]->is<GlobalLoadStmt>()) {
          // This clause cannot be trivially simplified, since there's a global
          // load after store and they must be kept in order
          plain_clause = false;
        }

        if (clause[i]->is<GlobalStoreStmt>() ||
            clause[i]->is<LocalStoreStmt>() || !has_side_effects) {
          // This stmt can be kept.
        } else if (clause[i]->is<AtomicOpStmt>()) {
          plain_clause = plain_clause && !is_atomic_value_used(clause, i);
        } else {
          plain_clause = false;
        }
        if (is_global_write(clause[i].get()) || has_side_effects) {
          global_state_changed = true;
        }
      }
      if (plain_clause) {
        for (int i = 0; i < (int)clause.size(); i++) {
          if (is_global_write(clause[i].get())) {
            // do nothing. Keep the statement.
            continue;
          }
          // Moving this user to the delayed insertion queue removes it from
          // the currently visited IR. Reindex it when the edits are committed.
          if (uses_.valid())
            uses_.remove_user(clause[i].get());
          if (clause[i]->is<LocalStoreStmt>()) {
            auto store = clause[i]->as<LocalStoreStmt>();
            auto load = Stmt::make<LocalLoadStmt>(store->dest);
            modifier.type_check(load.get(), config);
            auto select = Stmt::make<TernaryOpStmt>(
                TernaryOpType::select, if_stmt->cond,
                true_branch ? store->val : load.get(),
                true_branch ? load.get() : store->val);
            modifier.type_check(select.get(), config);
            store->val = select.get();
            modifier.insert_before(if_stmt, std::move(load));
            modifier.insert_before(if_stmt, std::move(select));
            modifier.insert_before(if_stmt, std::move(clause[i]));
          } else {
            modifier.insert_before(if_stmt, std::move(clause[i]));
          }
        }
        auto clean_clause = stmt_vector();
        bool reduced = false;
        for (auto &&stmt : clause) {
          if (stmt != nullptr) {
            clean_clause.push_back(std::move(stmt));
          } else {
            reduced = true;
          }
        }
        clause = std::move(clean_clause);
        return reduced;
      }
      return false;
    };

    if (config.flatten_if) {
      if (if_stmt->true_statements &&
          flatten(if_stmt->true_statements->statements, true)) {
        modifier.mark_as_modified();
        return;
      }
      if (if_stmt->false_statements &&
          flatten(if_stmt->false_statements->statements, false)) {
        modifier.mark_as_modified();
        return;
      }
    }

    if (if_stmt->true_statements) {
      if (if_stmt->true_statements->statements.empty()) {
        if_stmt->set_true_statements(nullptr);
        modifier.mark_as_modified();
        return;
      }
    }

    if (if_stmt->false_statements) {
      if (if_stmt->false_statements->statements.empty()) {
        if_stmt->set_false_statements(nullptr);
        modifier.mark_as_modified();
        return;
      }
    }

    if (!if_stmt->true_statements && !if_stmt->false_statements) {
      modifier.erase(if_stmt);
      return;
    }

    if (config.advanced_optimization) {
      // Merge adjacent if's with the identical condition.
      // TODO: What about IfStmt::true_mask and IfStmt::false_mask?
      if (current_stmt_id < block->size() - 1 &&
          block->statements[current_stmt_id + 1]->is<IfStmt>()) {
        auto bstmt = block->statements[current_stmt_id + 1]->as<IfStmt>();
        if (bstmt->cond == if_stmt->cond) {
          auto concatenate = [](std::unique_ptr<Block> &clause1,
                                std::unique_ptr<Block> &clause2) {
            if (clause1 == nullptr) {
              clause1 = std::move(clause2);
              return;
            }
            if (clause2 != nullptr)
              clause1->insert(VecStatement(std::move(clause2->statements)), 0);
          };
          concatenate(bstmt->true_statements, if_stmt->true_statements);
          concatenate(bstmt->false_statements, if_stmt->false_statements);
          // An empty destination clause takes ownership of the source block.
          // Rebind it before the source IfStmt is erased.
          if (bstmt->true_statements)
            bstmt->true_statements->set_parent_stmt(bstmt);
          if (bstmt->false_statements)
            bstmt->false_statements->set_parent_stmt(bstmt);
          modifier.erase(if_stmt);
          return;
        }
      }
    }
  }

  void visit(OffloadedStmt *stmt) override {
    if (stmt->has_body() && stmt->body->statements.empty()) {
      modifier.erase(stmt);
      return;
    }
  }

  void visit(WhileStmt *stmt) override {
    if (stmt->mask) {
      change_operands(stmt, [&] { stmt->mask = nullptr; });
      modifier.mark_as_modified();
      return;
    }
  }
};

class Simplify : public IRVisitor {
 public:
  StructForStmt *current_struct_for;
  bool modified;
  const CompileConfig &config;

  Simplify(IRNode *node, const CompileConfig &config) : config(config) {
    modified = false;
    allow_undefined_visitor = true;
    invoke_default_visitor = true;
    current_struct_for = nullptr;
    node->accept(this);
  }

  void visit(Block *block) override {
    std::set<int> visited;
    if (BasicBlockSimplify::run(block, visited, current_struct_for, config)) {
      modified = true;
    }
    for (auto &stmt : block->statements) {
      stmt->accept(this);
    }
  }

  void visit(IfStmt *if_stmt) override {
    if (if_stmt->true_statements)
      if_stmt->true_statements->accept(this);
    if (if_stmt->false_statements)
      if_stmt->false_statements->accept(this);
  }

  void visit(RangeForStmt *for_stmt) override {
    for_stmt->body->accept(this);
  }

  void visit(StructForStmt *for_stmt) override {
    TI_ASSERT_INFO(current_struct_for == nullptr,
                   "Nested struct-fors are not supported for now. "
                   "Please try to use range-fors for inner loops.");
    current_struct_for = for_stmt;
    for_stmt->body->accept(this);
    current_struct_for = nullptr;
  }

  void visit(MeshForStmt *for_stmt) override {
    for_stmt->body->accept(this);
  }

  void visit(WhileStmt *stmt) override {
    stmt->body->accept(this);
  }

  void visit(OffloadedStmt *stmt) override {
    stmt->all_blocks_accept(this);
  }
};

const PassID FullSimplifyPass::id = "FullSimplifyPass";

// Cheap value numbering after access lowering in the non-advanced pipeline.
// Access lowering emits the same address/activation chain for each component.
// Leaving those copies to LLVM also leaves repeated activation code for the
// CUDA driver to compile. Rewrite operands as we walk the SSA def-use order,
// rather than searching the whole IR for every eliminated statement.
class LocalCSE : public BasicStmtVisitor {
 private:
  bool vulkan_;

  static uint64 constant_bits(const ConstStmt *stmt) {
    uint64 bits = 0;
    // f16 constants are stored as f32; narrower integer constructors need not
    // initialize the unused upper bytes of TypedConstant's union.
    auto bytes = stmt->val.dt == PrimitiveType::f16
                     ? sizeof(float32)
                     : data_type_size(stmt->val.dt);
    std::memcpy(&bits, &stmt->val.value_bits, bytes);
    return bits;
  }

  struct Hash {
    size_t operator()(Stmt *stmt) const {
      size_t hash = std::hash<std::type_index>{}(std::type_index(typeid(*stmt)));
      // This table is local to one pass, and DataType equality compares the
      // Type pointers. Use the same identity: structural hashing recursively
      // walks aggregates and does not support every quantized address type.
      hash = hash * 33 ^ std::hash<const Type *>{}(stmt->ret_type);
      for (int i = 0; i < stmt->num_operands(); ++i)
        hash = hash * 33 ^ std::hash<Stmt *>{}(stmt->operand(i));
      if (auto c = stmt->cast<ConstStmt>()) {
        hash ^= std::hash<uint64>{}(constant_bits(c));
      }
      return hash;
    }
  };

  struct Equal {
    bool operator()(Stmt *a, Stmt *b) const {
      if (a->type() != b->type() || a->ret_type != b->ret_type ||
          a->num_operands() != b->num_operands())
        return false;
      if (auto c = a->cast<ConstStmt>()) {
        auto other = b->as<ConstStmt>();
        return c->val.dt == other->val.dt &&
               constant_bits(c) == constant_bits(other);
      }
      for (int i = 0; i < a->num_operands(); ++i) {
        if (a->operand(i) != b->operand(i))
          return false;
      }
      return a->field_manager.equal(b->field_manager);
    }
  };

  using Available = std::unordered_set<Stmt *, Hash, Equal>;
  std::vector<Available> available_;
  std::unordered_map<Stmt *, Stmt *> replacements_;
  std::unordered_map<Block *, std::unordered_set<Stmt *>> erased_;

  void rewrite_operands(Stmt *stmt) {
    for (int i = 0; i < stmt->num_operands(); ++i) {
      auto it = replacements_.find(stmt->operand(i));
      if (it != replacements_.end())
        stmt->set_operand(i, it->second);
    }
  }

  // Limit Vulkan sharing to dense address formation, a small set of index
  // arithmetic and common scalar literals. Avoid lengthening the live ranges
  // of floating-point computations or merging sparse activation operations.
  static bool vulkan_eligible(Stmt *stmt) {
    if (auto *lookup = stmt->cast<SNodeLookupStmt>())
      return lookup->snode->is_path_all_dense && !lookup->snode->is_bit_level;
    if (auto *ch = stmt->cast<GetChStmt>())
      return ch->output_snode && ch->output_snode->is_path_all_dense &&
             !ch->output_snode->is_bit_level && !ch->is_bit_vectorized;
    if (stmt->is<GetRootStmt>() || stmt->is<LinearizeStmt>())
      return true;
    const bool index = stmt->ret_type == PrimitiveType::i32 ||
                       stmt->ret_type == PrimitiveType::u32;
    if (stmt->is<ConstStmt>())
      return index || stmt->ret_type == PrimitiveType::f32;
    auto *binary = stmt->cast<BinaryOpStmt>();
    if (!index || !binary)
      return false;
    switch (binary->op_type) {
      case BinaryOpType::add:
      case BinaryOpType::sub:
      case BinaryOpType::mul:
      case BinaryOpType::bit_and:
      case BinaryOpType::bit_shl:
      case BinaryOpType::bit_shr:
      case BinaryOpType::bit_sar:
        return true;
      default:
        return false;
    }
  }

  bool eligible(Stmt *stmt) const {
    if (vulkan_)
      return vulkan_eligible(stmt);
    if (auto lookup = stmt->cast<SNodeLookupStmt>()) {
      // A read of an inactive sparse node can return a different pointer after
      // activation. Only activating (idempotent) or dense lookups are reusable.
      return lookup->activate || !lookup->snode->need_activation();
    }
    return stmt->is<ConstStmt>() || stmt->is<UnaryOpStmt>() ||
           stmt->is<BinaryOpStmt>() || stmt->is<TernaryOpStmt>() ||
           stmt->is<LinearizeStmt>() || stmt->is<IntegerOffsetStmt>() ||
           stmt->is<GetRootStmt>() ||
           stmt->is<GetChStmt>() || stmt->is<GlobalPtrStmt>() ||
           stmt->is<ExternalPtrStmt>() || stmt->is<MatrixInitStmt>() ||
           (stmt->is<MatrixPtrStmt>() && stmt->common_statement_eliminable());
  }

 public:
  explicit LocalCSE(bool vulkan) : vulkan_(vulkan) {
    invoke_default_visitor = true;
  }

  void visit(Block *block) override {
    available_.emplace_back();
    for (auto &stmt : block->statements)
      stmt->accept(this);
    available_.pop_back();
  }

  void preprocess_container_stmt(Stmt *stmt) override {
    rewrite_operands(stmt);
    // Stay within a basic block: no hoisting, no reuse across branches, loop
    // iterations, offloads, or a possible sparse deactivation in a child.
    if (!available_.empty())
      available_.back().clear();
  }

  void visit(Stmt *stmt) override {
    rewrite_operands(stmt);
    if (eligible(stmt)) {
      auto [it, inserted] = available_.back().insert(stmt);
      if (!inserted) {
        replace_direct_range_bound_uses(stmt, *it);
        replacements_[stmt] = *it;
        erased_[stmt->parent].insert(stmt);
      }
    } else if (stmt->has_global_side_effect() &&
               !stmt->is<GlobalStoreStmt>() && !stmt->is<AtomicOpStmt>() &&
               !stmt->is<LocalStoreStmt>()) {
      // Calls, SNode operations, and unknown effects may invalidate lookups.
      available_.back().clear();
    }
  }

  static bool run(IRNode *root, bool vulkan) {
    TI_AUTO_PROF;
    // Sharing can change invocation timing and the order in which random
    // counters are claimed. Keep stochastic kernels on their original path.
    if (vulkan && irpass::analysis::any_statement(
                      root, [](Stmt *s) { return s->is<RandStmt>(); }))
      return false;
    LocalCSE pass(vulkan);
    // full_simplify can also receive a single offloaded statement.
    pass.available_.emplace_back();
    root->accept(&pass);
    // Compact each affected block once instead of shifting its statement
    // vector after every duplicate in a large static expansion.
    for (auto &[block, statements] : pass.erased_)
      block->erase(std::move(statements));
    return !pass.erased_.empty();
  }
};

namespace irpass {

bool simplify(IRNode *root, const CompileConfig &config) {
  TI_AUTO_PROF;
  bool modified = false;
  while (true) {
    Simplify pass(root, config);
    if (pass.modified)
      modified = true;
    else
      break;
  }
  return modified;
}

static bool full_simplify_impl(IRNode *root,
                               const CompileConfig &config,
                               const FullSimplifyPass::Args &args) {
  auto print = make_pass_printer(args.verbose, config.print_ir_dbg_info,
                                 args.kernel_name + ".simplify", root);
  g_fs_entries.fetch_add(1, std::memory_order_relaxed);
  // Aggregated across all outer-loop iterations. Returned to the caller so
  // that compile_to_offloads.cpp can short-circuit the next full_simplify
  // when nothing dirty has happened since (P-Compile-1 phase 1).
  bool any_modified = false;
  if (config.advanced_optimization) {
    // P-Compile-1 phase 2-B (post-revert): the previous P2.b/P2.c
    // `first_iteration` guards on loop_invariant_code_motion /
    // whole_kernel_cse / cfg_optimization were removed because they
    // traded runtime performance for compile-time performance, which
    // violates the project's optimization priority order
    // (correctness >= stability > runtime perf > compile perf).
    // Specifically, alg_simp / constant_fold / binary_op_simplify in
    // iteration N can expose brand-new loop-invariant expressions or
    // CSE candidates that LICM / whole_kernel_cse would only see on
    // iteration N+1; skipping them on iter 2+ produced silently less-
    // optimized IR. We now run all sub-passes every outer iteration
    // until the standard fixed-point break (`if (!modified) break;`).
    // The `compile_tier` flag is preserved for future use but no longer
    // gates these passes.
    //
    // P9.D (2026-04-27): when `tiered_full_simplify` is on, sub-passes are
    // partitioned into local (cheap, O(N)) and global (expensive, O(N*log)
    // or higher) tiers. We run local passes to local-fixpoint, then run
    // global passes once; if global modifies the IR we go back to local.
    // This is semantically equivalent to the un-tiered loop (every global
    // pass still sees a fully simplified IR; every IR change still gets a
    // global pass) but skips repeated global runs that would observe no
    // candidates beyond what the previous global run already saw.
    if (config.tiered_full_simplify) {
      // P9.E (2026-04-28): cap the number of global-pass batches per
      // full_simplify call. See CompileConfig::full_simplify_global_iter_cap.
      const int global_iter_cap = config.full_simplify_global_iter_cap;
      int global_iters_done = 0;
      while (true) {
        // local fixed-point
        while (true) {
          bool local_modified = false;
          if (extract_constant(root, config))
            local_modified = true;
          print("extract_constant");
          if (unreachable_code_elimination(root))
            local_modified = true;
          print("unreachable_code_elimination");
          if (binary_op_simplify(root, config))
            local_modified = true;
          print("binary_op_simplify");
          if (config.constant_folding && constant_fold(root))
            local_modified = true;
          print("constant_fold");
          if (die(root))
            local_modified = true;
          print("die");
          if (alg_simp(root, config))
            local_modified = true;
          print("alg_simp");
          if (simplify(root, config))
            local_modified = true;
          print("simplify");
          if (die(root))
            local_modified = true;
          print("die");
          if (local_modified) {
            any_modified = true;
          } else {
            break;
          }
        }
        // global pass batch — gated by cap.
        const bool globals_allowed =
            (global_iter_cap == 0) || (global_iters_done < global_iter_cap);
        if (!globals_allowed) {
          break;
        }
        bool global_modified = false;
        if (loop_invariant_code_motion(root, config))
          global_modified = true;
        print("loop_invariant_code_motion");
        if (die(root))
          global_modified = true;
        print("die");
        if (config.opt_level > 0 && whole_kernel_cse(root))
          global_modified = true;
        if (config.opt_level > 0 && config.cfg_optimization &&
            cfg_optimization(
                root, args.after_lower_access, args.autodiff_enabled,
                !config.real_matrix_scalarize &&
                    !config.force_scalarize_matrix))
          global_modified = true;
        print("cfg_optimization");
        g_fs_iters.fetch_add(1, std::memory_order_relaxed);
        ++global_iters_done;
        if (global_modified) {
          any_modified = true;
        } else {
          break;
        }
      }
      if (!any_modified)
        g_fs_noop.fetch_add(1, std::memory_order_relaxed);
      return any_modified;
    }
    // P9.E (2026-04-28): same global-iter cap for the un-tiered path.
    const int global_iter_cap = config.full_simplify_global_iter_cap;
    int global_iters_done = 0;
    while (true) {
      bool modified = false;
      if (extract_constant(root, config))
        modified = true;
      print("extract_constant");
      if (unreachable_code_elimination(root))
        modified = true;
      print("unreachable_code_elimination");
      if (binary_op_simplify(root, config))
        modified = true;
      print("binary_op_simplify");
      if (config.constant_folding && constant_fold(root))
        modified = true;
      print("constant_fold");
      if (die(root))
        modified = true;
      print("die");
      if (alg_simp(root, config))
        modified = true;
      print("alg_simp");
      const bool globals_allowed =
          (global_iter_cap == 0) || (global_iters_done < global_iter_cap);
      if (globals_allowed) {
        if (loop_invariant_code_motion(root, config))
          modified = true;
      }
      print("loop_invariant_code_motion");
      if (die(root))
        modified = true;
      print("die");
      if (simplify(root, config))
        modified = true;
      print("simplify");
      if (die(root))
        modified = true;
      print("die");
      if (globals_allowed && config.opt_level > 0 && whole_kernel_cse(root))
        modified = true;
      if (globals_allowed && config.opt_level > 0 && config.cfg_optimization &&
          cfg_optimization(
              root, args.after_lower_access, args.autodiff_enabled,
              !config.real_matrix_scalarize && !config.force_scalarize_matrix))
        modified = true;
      print("cfg_optimization");
      g_fs_iters.fetch_add(1, std::memory_order_relaxed);
      if (globals_allowed)
        ++global_iters_done;
      if (modified)
        any_modified = true;
      if (!modified)
        break;
    }
    if (!any_modified)
      g_fs_noop.fetch_add(1, std::memory_order_relaxed);
    return any_modified;
  }
  if (config.constant_folding) {
    if (constant_fold(root))
      any_modified = true;
    print("constant_fold");
    if (die(root))
      any_modified = true;
    print("die");
  }
  if (simplify(root, config))
    any_modified = true;
  print("simplify");
  // General early CSE increased SPIR-V pipeline creation cost. Use only
  // the restricted post-lowering subset for non-debug Vulkan kernels.
  const bool vulkan = config.arch == Arch::vulkan && !config.debug;
  if (args.after_lower_access && config.opt_level > 0 &&
      (arch_uses_llvm(config.arch) || vulkan) && LocalCSE::run(root, vulkan))
    any_modified = true;
  print("local_cse");
  if (die(root))
    any_modified = true;
  print("die");
  if (!any_modified)
    g_fs_noop.fetch_add(1, std::memory_order_relaxed);
  return any_modified;
}

bool full_simplify(IRNode *root,
                   const CompileConfig &config,
                   const FullSimplifyPass::Args &args) {
  TI_AUTO_PROF;
  // Predicating the primal before AD evaluates both branch derivatives.
  // A zero adjoint cannot cancel e.g. sqrt(-1) or 1/0. Keep control flow
  // through differentiation, then let the usual post-AD passes flatten it.
  if (args.autodiff_enabled && config.flatten_if) {
    auto pre_ad = config;
    pre_ad.flatten_if = false;
    return full_simplify_impl(root, pre_ad, args);
  }
  return full_simplify_impl(root, config, args);
}

}  // namespace irpass

}  // namespace taichi::lang
