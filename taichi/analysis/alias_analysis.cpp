#include "taichi/ir/ir.h"
#include "taichi/ir/analysis.h"
#include "taichi/ir/statements.h"
#include "taichi/program/callable.h"

namespace taichi::lang {

namespace irpass::analysis {

namespace {
bool cpu_array_arguments_may_alias(Stmt *pointer) {
  // Task codegen clones offloads into a temporary block without a Callable.
  // The offload still owns its target, including during late CFG optimization.
  for (auto *node = static_cast<IRNode *>(pointer); node;
       node = node->get_parent()) {
    if (const auto *offload = node->cast<OffloadedStmt>())
      return arch_is_cpu(offload->device);
    if (const auto *block = node->cast<Block>()) {
      if (const auto *callable = block->parent_callable())
        return arch_is_cpu(callable->arch);
    }
  }
  return false;
}
}  // namespace

AliasResult alias_analysis(Stmt *var1, Stmt *var2) {
  // If both stmts are allocas, they have the same address iff var1 == var2.
  // If only one of them is an alloca, they can never share the same address.
  if (var1 == var2)
    return AliasResult::same;
  if (!var1 || !var2)
    return AliasResult::different;

  if (var1->is<ExternalTensorBasePtrStmt>() ||
      var2->is<ExternalTensorBasePtrStmt>()) {
    auto *base = var1->cast<ExternalTensorBasePtrStmt>();
    Stmt *other = var2;
    if (!base) {
      base = var2->cast<ExternalTensorBasePtrStmt>();
      other = var1;
    }
    auto *external_ptr = other->cast<ExternalPtrStmt>();
    if (!external_ptr) {
      if (auto *matrix_ptr = other->cast<MatrixPtrStmt>()) {
        external_ptr = matrix_ptr->origin->cast<ExternalPtrStmt>();
      }
      if (!external_ptr)
        return AliasResult::different;
    }
    if (base->arg_id != external_ptr->base_ptr->as<ArgLoadStmt>()->arg_id &&
        cpu_array_arguments_may_alias(external_ptr)) {
      return AliasResult::uncertain;
    }
    if (base->is_grad != external_ptr->is_grad)
      return AliasResult::different;
    if (base->arg_id == external_ptr->base_ptr->as<ArgLoadStmt>()->arg_id) {
      return AliasResult::uncertain;
    }
    return AliasResult::different;
  }

  // An element index does not imply local storage: ndarray and nested tensor
  // pointers use it too. Compare their origins before comparing components,
  // and preserve uncertainty (including a component versus its whole tensor).
  auto indexed_matrix = [](Stmt *var) -> MatrixPtrStmt * {
    auto *ptr = var->cast<MatrixPtrStmt>();
    return ptr && ptr->offset_used_as_index() ? ptr : nullptr;
  };
  auto *matrix1 = indexed_matrix(var1);
  auto *matrix2 = indexed_matrix(var2);
  if (matrix1 || matrix2) {
    const auto origins = alias_analysis(matrix1 ? matrix1->origin : var1,
                                        matrix2 ? matrix2->origin : var2);
    if (origins == AliasResult::different)
      return AliasResult::different;
    if (origins == AliasResult::same && matrix1 && matrix2) {
      const auto diff = value_diff_ptr_index(matrix1->offset, matrix2->offset);
      if (diff.is_diff_certain)
        return diff.diff_range == 0 ? AliasResult::same : AliasResult::different;
    }
    return AliasResult::uncertain;
  }
  if (var1->is<AllocaStmt>() || var2->is<AllocaStmt>()) {
    return AliasResult::different;
  }

  if (var1->is<AdStackAllocaStmt>() || var2->is<AdStackAllocaStmt>())
    return AliasResult::different;

  // TODO(xumingkuan): Put GlobalTemporaryStmt, ThreadLocalPtrStmt and
  //  BlockLocalPtrStmt into GlobalPtrStmt.
  // If both statements are global temps, they have the same address iff they
  // have the same offset. If only one of them is a global temp, they can never
  // share the same address.
  if (var1->is<GlobalTemporaryStmt>() || var2->is<GlobalTemporaryStmt>()) {
    if (!var1->is<GlobalTemporaryStmt>() || !var2->is<GlobalTemporaryStmt>())
      return AliasResult::different;
    return var1->as<GlobalTemporaryStmt>()->offset ==
                   var2->as<GlobalTemporaryStmt>()->offset
               ? AliasResult::same
               : AliasResult::different;
  }

  if (var1->is<ThreadLocalPtrStmt>() || var2->is<ThreadLocalPtrStmt>()) {
    if (!var1->is<ThreadLocalPtrStmt>() || !var2->is<ThreadLocalPtrStmt>())
      return AliasResult::different;
    return var1->as<ThreadLocalPtrStmt>()->offset ==
                   var2->as<ThreadLocalPtrStmt>()->offset
               ? AliasResult::same
               : AliasResult::different;
  }

  if (var1->is<BlockLocalPtrStmt>() || var2->is<BlockLocalPtrStmt>()) {
    if (!var1->is<BlockLocalPtrStmt>() || !var2->is<BlockLocalPtrStmt>())
      return AliasResult::different;
    return irpass::analysis::same_statements(
               var1->as<BlockLocalPtrStmt>()->offset,
               var2->as<BlockLocalPtrStmt>()->offset)
               ? AliasResult::same
               : AliasResult::uncertain;
  }

  if (var1->is<ExternalPtrStmt>() || var2->is<ExternalPtrStmt>()) {
    if (!var1->is<ExternalPtrStmt>() || !var2->is<ExternalPtrStmt>())
      return AliasResult::different;
    auto ptr1 = var1->as<ExternalPtrStmt>();
    auto ptr2 = var2->as<ExternalPtrStmt>();
    if (ptr1->base_ptr != ptr2->base_ptr) {
      auto base1 = ptr1->base_ptr->as<ArgLoadStmt>();
      auto base2 = ptr2->base_ptr->as<ArgLoadStmt>();
      // CPU array parameters may bind overlapping NumPy views or the same
      // allocation. An argument id identifies a descriptor, not storage.
      // Keep exact same-argument reasoning, but require a fresh read across
      // a potentially aliased parameter store (including whole tensors).
      if (base1->arg_id != base2->arg_id &&
          cpu_array_arguments_may_alias(ptr1)) {
        return AliasResult::uncertain;
      }
      if (base1->arg_id != base2->arg_id || ptr1->is_grad != ptr2->is_grad) {
        return AliasResult::different;
      }
    } else if (ptr1->is_grad != ptr2->is_grad) {
      return AliasResult::different;
    }
    // Struct ndarray member views reuse the same external tensor base pointer
    // but carry a byte address transform. Treating only base/index equality as
    // identity lets CSE merge distinct fields such as vec[0] and vec[1].
    if (ptr1->byte_offset != ptr2->byte_offset ||
        ptr1->byte_stride != ptr2->byte_stride ||
        ptr1->runtime_affine != ptr2->runtime_affine ||
        ptr1->boundary != ptr2->boundary) {
      return AliasResult::uncertain;
    }
    TI_ASSERT(ptr1->indices.size() == ptr2->indices.size());
    bool uncertain = false;
    for (int i = 0; i < (int)ptr1->indices.size(); i++) {
      auto diff = value_diff_ptr_index(ptr1->indices[i], ptr2->indices[i]);
      if (!diff.is_diff_certain) {
        uncertain = true;
      } else if (diff.diff_range != 0) {
        return AliasResult::different;
      }
    }
    return uncertain ? AliasResult::uncertain : AliasResult::same;
  }

  // If both statements are GlobalPtrStmts or GetChStmts, we can check by
  // SNode::id.
  auto get_snode_id = [](Stmt *s) {
    if (auto ptr = s->cast<GlobalPtrStmt>()) {
      return ptr->snode->id;
    } else if (auto get_child = s->cast<GetChStmt>()) {
      return get_child->output_snode->id;
    }
    return -1;
  };
  int snode1 = get_snode_id(var1);
  int snode2 = get_snode_id(var2);
  if (snode1 != -1 && snode2 != -1 && snode1 != snode2) {
    return AliasResult::different;
  }

  // GlobalPtrStmts with guaranteed different indices cannot share the same
  // address.
  if (var1->is<GlobalPtrStmt>() && var2->is<GlobalPtrStmt>()) {
    auto ptr1 = var1->as<GlobalPtrStmt>();
    auto ptr2 = var2->as<GlobalPtrStmt>();
    auto snode = ptr1->snode;
    TI_ASSERT(snode == ptr2->snode);
    TI_ASSERT(ptr1->indices.size() == ptr2->indices.size());
    bool uncertain = false;
    for (int i = 0; i < (int)ptr1->indices.size(); i++) {
      auto diff = value_diff_ptr_index(ptr1->indices[i], ptr2->indices[i]);
      if (!diff.is_diff_certain || (diff.diff_range != 0)) {
        uncertain = true;
      }
      if (std::abs(diff.diff_range) >= 1) {
        return AliasResult::different;
      }
    }
    return uncertain ? AliasResult::uncertain : AliasResult::same;
  }

  // In other cases (probably after lower_access), we don't know if the two
  // statements share the same address.
  return AliasResult::uncertain;
}

bool definitely_same_address(Stmt *var1, Stmt *var2) {
  return alias_analysis(var1, var2) == AliasResult::same;
}

bool maybe_same_address(Stmt *var1, Stmt *var2) {
  return alias_analysis(var1, var2) != AliasResult::different;
}

}  // namespace irpass::analysis

}  // namespace taichi::lang
