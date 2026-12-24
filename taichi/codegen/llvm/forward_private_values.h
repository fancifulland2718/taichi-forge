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

// Inlining makes a helper's argument and return records private. Follow
// logical members, not byte offsets: the portable layout need not match
// the host. An escaping address invalidates the whole proof.
inline void forward_private_frame(llvm::AllocaInst *frame,
                                  llvm::StructType *type,
                                  std::optional<llvm::DominatorTree> &dom) {
  if (type->isOpaque() || !type->getNumElements())
    return;
  struct Field {
    llvm::Type *type{};
    size_t first_child{};
    llvm::StoreInst *store{};
    bool multiple{};
    llvm::SmallVector<llvm::LoadInst *, 2> loads;
  };
  llvm::SmallVector<Field, 16> fields(1);
  fields.front().type = type;
  // Index zero is the frame itself. Every child has a positive index,
  // including member zero. Grow the table only for visited records.
  auto child = [&](size_t parent, unsigned member) -> size_t {
    auto *record = llvm::dyn_cast<llvm::StructType>(fields[parent].type);
    if (!record || record->isOpaque() || member >= record->getNumElements())
      return 0;
    if (!fields[parent].first_child) {
      auto start = fields.size();
      fields[parent].first_child = start;
      fields.resize(start + record->getNumElements());
      for (unsigned i = 0; i < record->getNumElements(); ++i)
        fields[start + i].type = record->getElementType(i);
    }
    return fields[parent].first_child + member;
  };

  // LLVM may fold any number of zero-offset GEPs into the base address.
  // Canonicalize both the producer's chained GEPs and a consumer's
  // multi-index GEP to the same field before checking its writes.
  llvm::SmallVector<std::pair<llvm::Instruction *, size_t>, 16> addresses;
  addresses.emplace_back(frame, 0);
  for (size_t n = 0; n < addresses.size(); ++n) {
    auto [address, parent] = addresses[n];
    for (auto *user : address->users()) {
      auto *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(user);
      auto *load = llvm::dyn_cast<llvm::LoadInst>(user);
      auto *store = llvm::dyn_cast<llvm::StoreInst>(user);
      llvm::Type *access;
      if (gep) {
        auto *base = gep->getNumIndices()
                         ? llvm::dyn_cast<llvm::ConstantInt>(gep->getOperand(1))
                         : nullptr;
        if (!base || !base->isZero())
          return;
        access = gep->getSourceElementType();
      } else if (load && load->isSimple()) {
        access = load->getType();
      } else if (store && store->isSimple() &&
                 store->getPointerOperand() == address &&
                 store->getValueOperand() != address) {
        access = store->getValueOperand()->getType();
      } else {
        return;
      }
      size_t index = parent;
      while (fields[index].type != access) {
        index = child(index, 0);
        if (!index)
          return;
      }
      if (gep) {
        for (unsigned i = 2; i < gep->getNumOperands(); ++i) {
          auto *member = llvm::dyn_cast<llvm::ConstantInt>(gep->getOperand(i));
          if (!member || !member->getType()->isIntegerTy(32))
            return;
          index = child(index, member->getZExtValue());
          if (!index)
            return;
        }
        addresses.emplace_back(gep, index);
      } else if (access->isStructTy()) {
        return;  // Whole-record access can overlap any nested field.
      } else if (load) {
        fields[index].loads.push_back(load);
      } else {
        auto &field = fields[index];
        field.multiple |= field.store != nullptr;
        field.store = store;
      }
    }
  }

  for (auto &field : fields) {
    auto *ty = field.type;
    // A descriptor is an SSA reference. Forward its identity, never
    // the contents of the resource it points at.
    if (!field.store || field.multiple ||
        !(ty->isIntegerTy(32) || ty->isIntegerTy(64) || ty->isFloatTy() ||
          ty->isDoubleTy() || ty->isPointerTy()))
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
  for (auto &item : llvm::reverse(addresses))
    if (item.first->use_empty())
      item.first->eraseFromParent();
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
