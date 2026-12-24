#pragma once

#include <optional>
#include <utility>

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/VectorUtils.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Instructions.h"

namespace taichi::lang::LLVM {

// A portable matrix temporary is often written as a vector, then read back
// through scalar addresses. Keep the original SSA lanes when possible,
// otherwise project each used lane once at the store. The vector producer
// (including any device read) stays exactly where it was.
inline void forward_private_vector_lanes(llvm::Function &fn) {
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
    llvm::SmallVector<std::pair<llvm::LoadInst *, unsigned>, 4> reads;
    llvm::StoreInst *store = nullptr;
    auto collect = [&](llvm::User *user) {
      if (auto *write = llvm::dyn_cast<llvm::StoreInst>(user)) {
        if (store || !write->isSimple() || write->getPointerOperand() != slot ||
            write->getValueOperand()->getType() != type)
          return false;
        store = write;
        return true;
      }
      if (auto *read = llvm::dyn_cast<llvm::LoadInst>(user)) {
        // LLVM can fold the address of lane zero to the allocation.
        if (!read->isSimple() ||
            (read->getType() != element && read->getType() != type))
          return false;
        reads.emplace_back(read, 0);
        return true;
      }
      auto *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(user);
      if (!gep || gep->getSourceElementType() != element ||
          gep->getNumIndices() != 1)
        return false;
      auto *index = llvm::dyn_cast<llvm::ConstantInt>(gep->getOperand(1));
      if (!index || index->isNegative() ||
          index->getLimitedValue() >= type->getNumElements())
        return false;
      for (auto *use : gep->users()) {
        auto *read = llvm::dyn_cast<llvm::LoadInst>(use);
        if (!read || !read->isSimple() || read->getType() != element)
          return false;
        reads.emplace_back(read, index->getZExtValue());
      }
      addresses.push_back(gep);
      return true;
    };
    if (!llvm::all_of(slot->users(), collect) || !store)
      continue;

    // Validate the entire slot before changing any user. A branch-local
    // definition cannot supply a load after the join.
    auto *source = store->getValueOperand();
    auto available = [&](const auto &read) {
      auto *load = read.first;
      if (load->getParent() == store->getParent())
        return store->comesBefore(load);
      if (!dom)
        dom.emplace(fn);
      return dom->isReachableFromEntry(load->getParent()) &&
             dom->dominates(store, load);
    };
    if (llvm::isa<llvm::UndefValue>(source) ||
        !llvm::all_of(reads, available))
      continue;
    llvm::sort(reads, [](const auto &a, const auto &b) {
      return a.second < b.second;
    });
    auto *i32 = llvm::Type::getInt32Ty(fn.getContext());
    llvm::Value *scalar = nullptr;
    unsigned current = 0;
    for (auto [load, index] : reads) {
      if (load->getType() == type) {
        load->replaceAllUsesWith(source);
      } else {
        if (!scalar || index != current) {
          current = index;
          scalar = llvm::findScalarElement(source, index);
          if (!scalar || llvm::isa<llvm::UndefValue>(scalar))
            scalar = llvm::ExtractElementInst::Create(
                source, llvm::ConstantInt::get(i32, index), "",
                store->getIterator());
        }
        load->replaceAllUsesWith(scalar);
      }
      load->eraseFromParent();
    }
    for (auto *gep : addresses)
      gep->eraseFromParent();
    store->eraseFromParent();
    slot->eraseFromParent();
    while (auto *insert = llvm::dyn_cast<llvm::InsertElementInst>(source)) {
      if (!insert->use_empty())
        break;
      source = insert->getOperand(0);
      insert->eraseFromParent();
    }
  }
}

}  // namespace taichi::lang::LLVM
