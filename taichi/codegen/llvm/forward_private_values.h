#pragma once

#include <functional>
#include <optional>
#include <utility>

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Instructions.h"

namespace taichi::lang::LLVM {

// Collect only direct, type-matched accesses. A single escape, atomic,
// volatile or subobject access disqualifies the entire allocation.
inline bool collect_private_accesses(
    llvm::AllocaInst *address,
    llvm::SmallVectorImpl<llvm::Instruction *> &accesses) {
  for (auto *user : address->users()) {
    if (auto *load = llvm::dyn_cast<llvm::LoadInst>(user)) {
      if (!load->isSimple() || load->getType() != address->getAllocatedType())
        return false;
      accesses.push_back(load);
    } else {
      auto *store = llvm::dyn_cast<llvm::StoreInst>(user);
      if (!store || !store->isSimple() ||
          store->getPointerOperand() != address ||
          store->getValueOperand() == address ||
          store->getValueOperand()->getType() != address->getAllocatedType())
        return false;
      accesses.push_back(store);
    }
  }
  return true;
}

inline void order_private_accesses(
    llvm::SmallVectorImpl<llvm::Instruction *> &accesses) {
  llvm::sort(accesses, [](llvm::Instruction *a, llvm::Instruction *b) {
    if (a->getParent() != b->getParent())
      return std::less<llvm::BasicBlock *>()(a->getParent(), b->getParent());
    return a->comesBefore(b);
  });
}

// After inlining, a helper's argument and return records can be private.
// Resolve complete numeric fields before the reader allocates their lanes.
// A remaining call, unsupported address calculation or observable access
// leaves the whole record alone, including its descriptor identity.
inline void forward_private_frame(llvm::AllocaInst *frame,
                                  llvm::StructType *type,
                                  std::optional<llvm::DominatorTree> &dom) {
  struct Field {
    llvm::StoreInst *store{};
    bool multiple{};
    llvm::SmallVector<llvm::LoadInst *, 2> loads;
  };
  if (type->isOpaque() || !type->getNumElements())
    return;
  llvm::SmallVector<Field, 8> fields(type->getNumElements());
  llvm::SmallVector<llvm::GetElementPtrInst *, 8> geps;
  // Validate every address before changing any member of this frame.
  auto record = [&](llvm::User *user, unsigned i, llvm::Value *address) {
    auto *ty = type->getElementType(i);
    auto &field = fields[i];
    if (auto *load = llvm::dyn_cast<llvm::LoadInst>(user)) {
      if (!load->isSimple() || load->getType() != ty)
        return false;
      field.loads.push_back(load);
      return true;
    }
    auto *store = llvm::dyn_cast<llvm::StoreInst>(user);
    if (!store || !store->isSimple() || store->getPointerOperand() != address ||
        store->getValueOperand() == address ||
        store->getValueOperand()->getType() != ty)
      return false;
    if (field.store)
      field.multiple = true;
    field.store = store;
    return true;
  };
  for (auto *use : frame->users()) {
    auto *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(use);
    if (!gep) {
      // LLVM can fold a zero-offset GEP into its base.
      if (!record(use, 0, frame))
        return;
      continue;
    }
    if (gep->getSourceElementType() != type || gep->getNumIndices() != 2)
      return;
    auto *base = llvm::dyn_cast<llvm::ConstantInt>(gep->getOperand(1));
    auto *index = llvm::dyn_cast<llvm::ConstantInt>(gep->getOperand(2));
    if (!base || !base->isZero() || !index ||
        index->getLimitedValue() >= fields.size())
      return;
    geps.push_back(gep);
    for (auto *user : gep->users())
      if (!record(user, index->getZExtValue(), gep))
        return;
  }
  for (unsigned i = 0; i < fields.size(); i++) {
    auto &field = fields[i];
    auto *ty = type->getElementType(i);
    if (!field.store || field.multiple ||
        !(ty->isIntegerTy(32) || ty->isIntegerTy(64) || ty->isFloatTy() ||
          ty->isDoubleTy()))
      continue;
    if (!llvm::all_of(field.loads, [&](llvm::LoadInst *load) {
          if (field.store->getParent() == load->getParent())
            return field.store->comesBefore(load);
          if (!dom)
            dom.emplace(*frame->getFunction());
          return dom->isReachableFromEntry(load->getParent()) &&
                 dom->dominates(field.store, load);
        }))
      continue;
    for (auto *load : field.loads) {
      load->replaceAllUsesWith(field.store->getValueOperand());
      load->eraseFromParent();
    }
    field.store->eraseFromParent();
  }
  for (auto *gep : geps)
    if (gep->use_empty())
      gep->eraseFromParent();
  if (frame->use_empty())
    frame->eraseFromParent();
}

// Follow the slot's users instead of scanning unrelated arithmetic after
// every import and lowering. Only order within a block is significant.
inline void forward_private_values(llvm::Function &fn,
                                   bool inline_frames = false) {
  llvm::SmallVector<llvm::AllocaInst *, 64> slots;
  // A rewrite can delete the instruction immediately following an alloca.
  for (auto &inst : fn.getEntryBlock()) {
    auto *slot = llvm::dyn_cast<llvm::AllocaInst>(&inst);
    if (slot && !slot->isArrayAllocation() && !slot->use_empty())
      slots.push_back(slot);
  }

  std::optional<llvm::DominatorTree> dom;
  llvm::SmallVector<llvm::Instruction *, 8> accesses;
  for (auto *slot : slots) {
    if (inline_frames) {
      if (auto *type =
              llvm::dyn_cast<llvm::StructType>(slot->getAllocatedType())) {
        forward_private_frame(slot, type, dom);
        continue;
      }
    }
    accesses.clear();
    if (!collect_private_accesses(slot, accesses))
      continue;
    // Group by block. The dominance checks below do not depend on block order.
    order_private_accesses(accesses);

    bool nonlocal = false;
    unsigned writes = 0;
    llvm::StoreInst *first = nullptr, *last = nullptr;
    llvm::Instruction *prev = nullptr;
    for (auto *use : accesses) {
      if (auto *store = llvm::dyn_cast<llvm::StoreInst>(use)) {
        // Scalarization can add an initializer immediately overwritten
        // before any read. Only the final store of such a run can reach
        // a load, including loads in successor blocks.
        if (!prev || prev->getParent() != use->getParent() ||
            !llvm::isa<llvm::StoreInst>(prev))
          ++writes;
        if (writes == 1)
          first = store;
        last = store;
      } else if (!last || last->getParent() != use->getParent()) {
        nonlocal = true;
      }
      prev = use;
    }

    if (nonlocal) {
      // The initializer and the definition must be ordered. Leave joins
      // and loop-carried state requiring PHIs to the existing pipeline.
      if (!writes || writes > 2)
        continue;
      if (!dom)
        dom.emplace(fn);
      if (writes == 2) {
        if (dom->dominates(last, first))
          std::swap(first, last);
        if (!dom->dominates(first, last))
          continue;
      }
      if (!llvm::all_of(accesses, [&](llvm::Instruction *i) {
            return !llvm::isa<llvm::LoadInst>(i) ||
                   (dom->isReachableFromEntry(i->getParent()) &&
                    dom->dominates(last, i));
          }))
        continue;
    }
    llvm::StoreInst *local = nullptr;
    for (auto *use : accesses) {
      if (auto *store = llvm::dyn_cast<llvm::StoreInst>(use)) {
        local = store;
      } else {
        use->replaceAllUsesWith((nonlocal ? last : local)->getValueOperand());
        use->eraseFromParent();
      }
    }
    while (!slot->use_empty())
      llvm::cast<llvm::StoreInst>(*slot->user_begin())->eraseFromParent();
    slot->eraseFromParent();
  }
}

}  // namespace taichi::lang::LLVM
