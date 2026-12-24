#pragma once

#include "taichi/codegen/llvm/forward_private_values.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Local.h"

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
    // A private value written before a split is also the incoming value
    // inside either guarded arm. Never carry a value over a join or range.
    llvm::SmallDenseMap<llvm::BasicBlock *, llvm::StoreInst *, 4> outgoing;
    llvm::SmallVector<llvm::LoadInst *, 4> incoming;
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
        outgoing[block] = store;
        value = store->getValueOperand();
      } else if (value) {
        use->replaceAllUsesWith(value);
        use->eraseFromParent();
      } else {
        value = use;
        incoming.push_back(llvm::cast<llvm::LoadInst>(use));
      }
    }
    for (auto *load : incoming) {
      auto *pred = load->getParent()->getSinglePredecessor();
      if (!pred || pred == load->getParent() ||
          pred->getTerminator()->getMetadata("forge.range"))
        continue;
      if (auto *store = outgoing.lookup(pred)) {
        load->replaceAllUsesWith(store->getValueOperand());
        load->eraseFromParent();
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
  for (auto *split : splits) {
    // A short-circuit flag often starts with a constant guard. If the
    // guarded block always runs and reaches the other successor, drop
    // just the bypass edge. This keeps every operation in its own block
    // and exposes the single reaching write before publishing any PHI.
    if (auto *test = llvm::dyn_cast<llvm::ConstantInt>(split->getCondition())) {
      auto *taken = split->getSuccessor(test->isZero());
      if (taken->getSinglePredecessor() == split->getParent() &&
          taken->getSingleSuccessor() == split->getSuccessor(!test->isZero())) {
        llvm::ConstantFoldTerminator(split->getParent());
        continue;
      }
    }
    fold_private_assignments(split, slots);
  }
  forward_private_values(fn);
}

// Follow only straight-line edges. Keep loop headers, marked range
// boundaries and real merges intact for the structured reader.
inline void compact_private_paths(llvm::Function &fn) {
  for (auto &block : llvm::make_early_inc_range(fn)) {
    auto *pred = block.getSinglePredecessor();
    if (!pred || pred == &block || pred->getSingleSuccessor() != &block ||
        llvm::isa<llvm::PHINode>(block.front()) ||
        block.getTerminator()->getMetadata("forge.range"))
      continue;
    llvm::MergeBlockIntoPredecessor(&block);
  }

  // A guarded computation may leave an empty sibling after forwarding.
  // Redirect that arm only when both sides fall through to the same join.
  for (auto &block : llvm::make_early_inc_range(fn)) {
    if (block.size() != 1 || block.hasAddressTaken())
      continue;
    auto *head = block.getSinglePredecessor();
    auto *join = block.getSingleSuccessor();
    if (!head || !join || head == join || !join->hasNPredecessors(2) ||
        join->getTerminator()->getMetadata("forge.range"))
      continue;
    auto *branch = llvm::dyn_cast<llvm::BranchInst>(head->getTerminator());
    if (!branch || !branch->isConditional() || branch->getMetadata("forge.range"))
      continue;
    const unsigned arm = branch->getSuccessor(0) == &block ? 0 : 1;
    auto *other = branch->getSuccessor(1 - arm);
    if (other == join || other->getSinglePredecessor() != head ||
        other->getSingleSuccessor() != join)
      continue;
    join->replacePhiUsesWith(&block, head);
    branch->setSuccessor(arm, join);
    block.eraseFromParent();
  }
}

// Publish one value for a private scalar assigned by a structured if.
// Both arms may contain arbitrary guarded work. Keep that work in place:
// only the value that crosses the join is shared. Do not treat loop state
// or an outer variable captured by a parallel range as a serial merge.
inline void publish_private_joins(llvm::Function &fn) {
  llvm::SmallVector<llvm::Instruction *, 8> accesses;
  llvm::SmallVector<llvm::AllocaInst *, 64> slots;
  for (auto &inst : fn.getEntryBlock())
    if (auto *slot = llvm::dyn_cast<llvm::AllocaInst>(&inst))
      slots.push_back(slot);
  for (auto *slot : slots) {
    if (slot->isArrayAllocation())
      continue;
    auto *type = slot->getAllocatedType();
    if (!type->isIntegerTy() && !type->isFloatingPointTy())
      continue;
    accesses.clear();
    if (!collect_private_accesses(slot, accesses))
      continue;
    llvm::BasicBlock *join = nullptr;
    bool simple = true;
    for (auto *use : accesses) {
      if (!llvm::isa<llvm::LoadInst>(use))
        continue;
      if (join && join != use->getParent()) {
        simple = false;
        break;
      }
      join = use->getParent();
    }
    if (!simple || !join || !join->hasNPredecessors(2) ||
        join->getTerminator()->getMetadata("forge.range"))
      continue;

    auto pred = llvm::pred_begin(join);
    auto *left = *pred++;
    auto *right = *pred;
    // An omitted arm reaches the merge directly from the split.
    auto split = [&](llvm::BasicBlock *arm) {
      return arm->getSingleSuccessor() == join ? arm->getSinglePredecessor()
                                               : arm;
    };
    auto *head = split(left);
    if (!head || head == join || left == right || split(right) != head)
      continue;
    auto *branch = llvm::dyn_cast<llvm::BranchInst>(head->getTerminator());
    if (!branch || !branch->isConditional() || branch->getMetadata("forge.range"))
      continue;
    llvm::Value *a = nullptr, *b = nullptr, *initial = nullptr;
    for (auto *use : accesses) {
      auto *store = llvm::dyn_cast<llvm::StoreInst>(use);
      if (!store)
        continue;
      auto *block = store->getParent();
      auto **dest = block == head    ? &initial
                    : block == left  ? &a
                    : block == right ? &b
                                     : nullptr;
      if (!dest || *dest) {
        simple = false;
        break;
      }
      *dest = store->getValueOperand();
    }
    if (!simple || (!a && !initial) || (!b && !initial))
      continue;
    auto *phi = llvm::PHINode::Create(type, 2, "", join->begin());
    phi->addIncoming(a ? a : initial, left);
    phi->addIncoming(b ? b : initial, right);
    phi->setMetadata("forge.join", llvm::MDNode::get(fn.getContext(), {}));
    for (auto *use : accesses) {
      if (llvm::isa<llvm::LoadInst>(use))
        use->replaceAllUsesWith(phi);
      use->eraseFromParent();
    }
    slot->eraseFromParent();
  }
}

}  // namespace taichi::lang::LLVM
