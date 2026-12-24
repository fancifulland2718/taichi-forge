#pragma once

#include "taichi/codegen/llvm/forward_private_values.h"
#include "llvm/Transforms/Utils/SSAUpdater.h"

namespace taichi::lang::LLVM {

// Only a lowered task has ordinary serial LLVM control flow. Build the
// remaining joins from each slot's accesses, without a per-slot walk of
// the entire task. Leave addressable storage and synchronization intact.
// Keep floating-point joins on the original path. Their earlier promotion
// can change contraction choices in the linked optimizer.
inline void promote_task_locals(llvm::Function &fn) {
  llvm::SmallVector<llvm::AllocaInst *, 64> slots;
  for (auto &inst : fn.getEntryBlock()) {
    auto *slot = llvm::dyn_cast<llvm::AllocaInst>(&inst);
    if (slot && !slot->isArrayAllocation() && !slot->use_empty() &&
        slot->getAllocatedType()->isIntOrIntVectorTy())
      slots.push_back(slot);
  }
  llvm::SmallVector<llvm::Instruction *, 8> accesses;
  for (auto *slot : slots) {
    accesses.clear();
    if (!collect_private_accesses(slot, accesses))
      continue;
    llvm::SSAUpdater updater;
    llvm::LoadAndStorePromoter promoter(accesses, updater);
    promoter.run(accesses);
    slot->eraseFromParent();
  }
}

}  // namespace taichi::lang::LLVM
