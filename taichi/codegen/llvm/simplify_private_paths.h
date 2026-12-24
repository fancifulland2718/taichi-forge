#pragma once

#include "taichi/codegen/llvm/forward_private_values.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallPtrSet.h"

namespace taichi::lang::LLVM {

// Both arms must assign values already computed at the split. In particular,
// never hoist a guarded device load, division or call. No new PHI is needed
// in the portable range or in the structured reader.
inline void fold_private_assignments(
    llvm::BranchInst *split,
    const llvm::SmallPtrSetImpl<llvm::Value *> &slots) {
  auto *head = split->getParent();
  auto *yes = split->getSuccessor(0);
  auto *no = split->getSuccessor(1);
  auto target = [&](llvm::BasicBlock *arm) -> llvm::BasicBlock * {
    if (arm->getSinglePredecessor() != head || arm->hasAddressTaken())
      return nullptr;
    auto *exit = llvm::dyn_cast<llvm::BranchInst>(arm->getTerminator());
    return exit && exit->isUnconditional() ? exit->getSuccessor(0) : nullptr;
  };
  auto *left = target(yes);
  auto *right = target(no);
  auto *join = left == right ? left : nullptr;
  if (left == no)
    join = no;
  if (right == yes)
    join = yes;
  if (!join || join == head || yes == no || !join->hasNPredecessors(2) ||
      llvm::isa<llvm::PHINode>(join->front()))
    return;

  struct Choice {
    llvm::Value *on_true{};
    llvm::Value *on_false{};
  };
  llvm::SmallMapVector<llvm::Value *, Choice, 4> choices;
  for (auto *arm : {yes, no}) {
    if (arm == join)
      continue;
    for (auto &inst : *arm) {
      if (inst.isTerminator())
        continue;
      auto *write = llvm::dyn_cast<llvm::StoreInst>(&inst);
      if (!write || !slots.contains(write->getPointerOperand()))
        return;
      auto &choice = choices[write->getPointerOperand()];
      (arm == yes ? choice.on_true : choice.on_false) = write->getValueOperand();
    }
  }

  // A missing assignment keeps the incoming value. Resolve every destination
  // before changing the CFG, including simultaneous assignments such as swaps.
  for (auto &[dest, choice] : choices) {
    if (choice.on_true && choice.on_false)
      continue;
    llvm::StoreInst *initial = nullptr;
    for (auto *use : dest->users()) {
      auto *write = llvm::dyn_cast<llvm::StoreInst>(use);
      if (write && write->getParent() == head &&
          (!initial || initial->comesBefore(write)))
        initial = write;
    }
    if (!initial)
      return;
    (choice.on_true ? choice.on_false : choice.on_true) = initial->getValueOperand();
  }
  for (auto &[dest, choice] : choices) {
    auto *value = choice.on_true;
    if (value != choice.on_false)
      value = llvm::SelectInst::Create(split->getCondition(), value,
                                       choice.on_false, "", split->getIterator());
    new llvm::StoreInst(value, dest, split->getIterator());
  }
  llvm::BranchInst::Create(join, split->getIterator());
  split->eraseFromParent();
  if (yes != join)
    yes->eraseFromParent();
  if (no != join)
    no->eraseFromParent();
}

// Even when a loop or a conditional write needs real storage, a local read
// only depends on the last write in its block. No aliases or atomics qualify.
inline void simplify_private_paths(llvm::Function &fn) {
  llvm::SmallPtrSet<llvm::Value *, 32> slots;
  llvm::SmallVector<llvm::Instruction *, 8> uses;
  for (auto &inst : fn.getEntryBlock()) {
    auto *slot = llvm::dyn_cast<llvm::AllocaInst>(&inst);
    if (!slot || slot->isArrayAllocation() || slot->use_empty())
      continue;
    auto *type = slot->getAllocatedType();
    if (!type->isIntOrIntVectorTy() && !type->isFPOrFPVectorTy())
      continue;
    uses.clear();
    if (!collect_private_accesses(slot, uses))
      continue;
    slots.insert(slot);
    order_private_accesses(uses);
    llvm::BasicBlock *block = nullptr;
    llvm::StoreInst *last = nullptr;
    llvm::Value *value = nullptr;
    for (auto *use : uses) {
      if (block != use->getParent()) {
        block = use->getParent();
        last = nullptr;
        value = nullptr;
      }
      if (auto *store = llvm::dyn_cast<llvm::StoreInst>(use)) {
        if (last)
          last->eraseFromParent();
        last = store;
        value = store->getValueOperand();
      } else if (value) {
        use->replaceAllUsesWith(value);
        use->eraseFromParent();
      } else {
        value = use;
      }
    }
  }
  if (slots.empty())
    return;
  llvm::SmallVector<llvm::BranchInst *, 16> splits;
  for (auto &bb : fn) {
    auto *br = llvm::dyn_cast<llvm::BranchInst>(bb.getTerminator());
    if (br && br->isConditional() && !br->getMetadata("forge.range"))
      splits.push_back(br);
  }
  for (auto *split : splits)
    fold_private_assignments(split, slots);
  forward_private_values(fn);
}

}  // namespace taichi::lang::LLVM
