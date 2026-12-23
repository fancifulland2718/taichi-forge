#pragma once

#include <optional>
#include <utility>

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Instructions.h"

namespace taichi::lang::LLVM {

// Keep private values in SSA when every read has a known reaching write.
// No new PHIs: the portable reader still owns structured control flow.
// Only direct, type-matched accesses qualify. In particular, passing the
// address to a callee, taking a subobject address or using an atomic leaves
// the complete slot untouched.
inline void forward_private_values(llvm::Function &fn) {
  struct Slot {
    llvm::StoreInst *first{};
    llvm::StoreInst *last{};
    unsigned writes{};
    bool needs_dominance{};
    llvm::SmallVector<std::pair<llvm::LoadInst *, llvm::StoreInst *>, 2> reads;
  };
  llvm::MapVector<llvm::AllocaInst *, Slot> slots;
  for (auto &inst : fn.getEntryBlock()) {
    auto *slot = llvm::dyn_cast<llvm::AllocaInst>(&inst);
    if (!slot || slot->isArrayAllocation() || slot->use_empty())
      continue;
    auto direct = [&](llvm::User *user) {
      if (auto *read = llvm::dyn_cast<llvm::LoadInst>(user))
        return read->isSimple() && read->getType() == slot->getAllocatedType();
      auto *write = llvm::dyn_cast<llvm::StoreInst>(user);
      return write && write->isSimple() && write->getPointerOperand() == slot &&
             write->getValueOperand() != slot &&
             write->getValueOperand()->getType() == slot->getAllocatedType();
    };
    if (llvm::all_of(slot->users(), direct))
      slots.try_emplace(slot);
  }
  if (slots.empty())
    return;

  // Visit instructions in program order, never the unordered use-list.
  // A slot can have many blocks of uses with no value flowing between them.
  for (auto &block : fn) {
    for (auto &inst : block) {
      if (auto *write = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
        auto it = slots.find(
            llvm::dyn_cast<llvm::AllocaInst>(write->getPointerOperand()));
        if (it == slots.end())
          continue;
        auto &slot = it->second;
        if (++slot.writes == 1)
          slot.first = write;
        slot.last = write;
      } else if (auto *read = llvm::dyn_cast<llvm::LoadInst>(&inst)) {
        auto it = slots.find(
            llvm::dyn_cast<llvm::AllocaInst>(read->getPointerOperand()));
        if (it == slots.end())
          continue;
        auto &slot = it->second;
        if (!slot.last || slot.last->getParent() != &block)
          slot.needs_dominance = true;
        slot.reads.emplace_back(read, slot.last);
      }
    }
  }

  std::optional<llvm::DominatorTree> dom;
  for (auto &[address, slot] : slots) {
    if (slot.needs_dominance) {
      // A common pattern is a zero initializer followed by a definition
      // used in nested blocks. Never guess the value at a merge or latch.
      if (!slot.writes || slot.writes > 2)
        continue;
      if (!dom)
        dom.emplace(fn);
      if (slot.writes == 2) {
        if (dom->dominates(slot.last, slot.first))
          std::swap(slot.first, slot.last);
        if (!dom->dominates(slot.first, slot.last))
          continue;
      }
      auto *last = slot.last;
      if (!llvm::all_of(slot.reads, [&](const auto &use) {
            return dom->isReachableFromEntry(use.first->getParent()) &&
                   dom->dominates(last, use.first);
          }))
        continue;
    }
    for (auto [read, local] : slot.reads) {
      auto *write = slot.needs_dominance ? slot.last : local;
      read->replaceAllUsesWith(write->getValueOperand());
      read->eraseFromParent();
    }
    while (!address->use_empty())
      llvm::cast<llvm::StoreInst>(*address->user_begin())->eraseFromParent();
    address->eraseFromParent();
  }
}

}  // namespace taichi::lang::LLVM
