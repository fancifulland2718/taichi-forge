#pragma once

#include <algorithm>
#include <optional>

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/VectorUtils.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Instructions.h"

namespace taichi::lang::LLVM {

// A portable matrix temporary is often written as a vector, then read back
// through scalar addresses. Keep the original SSA lanes when possible,
// otherwise project each used lane once per definition. The vector producer
// (including any device read) stays exactly where it was.
inline void forward_private_vector_lanes(llvm::Function &fn) {
  struct Read {
    llvm::LoadInst *load;
    unsigned index;
    unsigned definition = 0;
  };
  std::optional<llvm::DominatorTree> dom;
  llvm::SmallVector<llvm::AllocaInst *, 32> slots;
  for (auto &inst : fn.getEntryBlock()) {
    auto *slot = llvm::dyn_cast<llvm::AllocaInst>(&inst);
    if (slot && !slot->isArrayAllocation() &&
        llvm::isa<llvm::FixedVectorType>(slot->getAllocatedType()))
      slots.push_back(slot);
  }
  // UnitWriter prepends allocations. Visit definitions before consumers.
  while (!slots.empty()) {
    auto *slot = slots.pop_back_val();
    auto *type = llvm::cast<llvm::FixedVectorType>(slot->getAllocatedType());
    auto *element = type->getElementType();
    if (!element->isFloatTy() && !element->isDoubleTy() &&
        !element->isIntegerTy(8) && !element->isIntegerTy(16) &&
        !element->isIntegerTy(32) && !element->isIntegerTy(64))
      continue;
    llvm::SmallVector<llvm::GetElementPtrInst *, 4> addresses;
    llvm::SmallVector<Read, 4> reads;
    llvm::SmallVector<llvm::StoreInst *, 2> stores;
    bool indexed = false;
    auto collect = [&](llvm::User *user) {
      if (auto *write = llvm::dyn_cast<llvm::StoreInst>(user)) {
        if (!write->isSimple() || write->getPointerOperand() != slot ||
            write->getValueOperand()->getType() != type ||
            llvm::isa<llvm::UndefValue>(write->getValueOperand()) ||
            (!stores.empty() &&
             stores.front()->getParent() != write->getParent()))
          return false;
        stores.push_back(write);
        return true;
      }
      if (auto *read = llvm::dyn_cast<llvm::LoadInst>(user)) {
        // LLVM can fold the address of lane zero to the allocation.
        if (!read->isSimple() ||
            (read->getType() != element && read->getType() != type))
          return false;
        reads.push_back({read, 0});
        return true;
      }
      auto *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(user);
      if (!gep)
        return false;
      // Accept both scalar addressing and the equivalent vector GEP [0, i].
      if (gep->getSourceElementType() == type && gep->getNumIndices() == 2) {
        auto *base = llvm::dyn_cast<llvm::ConstantInt>(gep->getOperand(1));
        if (!base || !base->isZero())
          return false;
      } else if (gep->getSourceElementType() != element ||
                 gep->getNumIndices() != 1) {
        return false;
      }
      auto *index = llvm::dyn_cast<llvm::ConstantInt>(
          gep->getOperand(gep->getNumIndices()));
      if (index && (index->isNegative() ||
                    index->getLimitedValue() >= type->getNumElements()))
        return false;
      for (auto *use : gep->users()) {
        auto *read = llvm::dyn_cast<llvm::LoadInst>(use);
        if (!read || !read->isSimple() || read->getType() != element)
          return false;
        if (index)
          reads.push_back({read, static_cast<unsigned>(index->getZExtValue())});
        else
          indexed = true;
      }
      // A dynamic address may be dead already. Drop it with the slot.
      addresses.push_back(gep);
      return true;
    };
    if (!llvm::all_of(slot->users(), collect) || stores.empty())
      continue;

    // All writes are in one block. Its last definition reaches every
    // dominated successor. Within the block, find the last preceding write.
    // Validate all reads before changing any user, including loop-carried
    // reads that precede the first write and would require a phi.
    llvm::sort(stores, [](auto *a, auto *b) { return a->comesBefore(b); });
    auto available = [&](Read &read) {
      auto *load = read.load;
      if (load->getParent() == stores.front()->getParent()) {
        auto next = std::lower_bound(stores.begin(), stores.end(), load,
                                     [](auto *write, auto *use) {
                                       return write->comesBefore(use);
                                     });
        if (next == stores.begin())
          return false;
        read.definition = static_cast<unsigned>(next - stores.begin() - 1);
        return true;
      }
      if (!dom)
        dom.emplace(fn);
      read.definition = static_cast<unsigned>(stores.size() - 1);
      return dom->isReachableFromEntry(load->getParent()) &&
             dom->dominates(stores.back(), load);
    };
    bool valid = true;
    for (auto &read : reads) {
      if (!available(read)) {
        valid = false;
        break;
      }
    }
    if (!valid)
      continue;
    llvm::sort(reads, [](const Read &a, const Read &b) {
      if (a.definition != b.definition)
        return a.definition < b.definition;
      return a.index < b.index;
    });
    auto *i32 = llvm::Type::getInt32Ty(fn.getContext());
    llvm::Value *scalar = nullptr;
    llvm::StoreInst *previous = nullptr;
    unsigned current = 0;
    for (auto [load, index, definition] : reads) {
      // An earlier whole-vector read may itself feed this store.
      auto *store = stores[definition];
      auto *source = store->getValueOperand();
      if (load->getType() == type) {
        load->replaceAllUsesWith(source);
      } else {
        if (store != previous || index != current) {
          previous = store;
          current = index;
          scalar = llvm::findScalarElement(source, index);
          if (!scalar || llvm::isa<llvm::UndefValue>(scalar)) {
            // A dynamic read still requires the original storage. Only
            // substitute lanes already available as values in this case.
            scalar = nullptr;
            if (!indexed)
              scalar = llvm::ExtractElementInst::Create(
                  source, llvm::ConstantInt::get(i32, index), "",
                  store->getIterator());
          }
        }
        if (!scalar)
          continue;
        load->replaceAllUsesWith(scalar);
      }
      load->eraseFromParent();
    }
    for (auto *gep : addresses)
      if (gep->use_empty())
        gep->eraseFromParent();
    if (indexed)
      continue;
    for (auto *store : stores) {
      auto *source = store->getValueOperand();
      store->eraseFromParent();
      while (auto *insert = llvm::dyn_cast<llvm::InsertElementInst>(source)) {
        if (!insert->use_empty())
          break;
        source = insert->getOperand(0);
        insert->eraseFromParent();
      }
    }
    slot->eraseFromParent();
  }
}

}  // namespace taichi::lang::LLVM
