#include "gtest/gtest.h"

#ifdef TI_WITH_LLVM
#include <iterator>
#include "llvm/AsmParser/Parser.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/SourceMgr.h"
#include "taichi/codegen/llvm/forward_private_values.h"

namespace taichi::lang::LLVM {

TEST(ForwardPrivateValues, PreservesReachingWritesAcrossBlocks) {
  llvm::LLVMContext context;
  llvm::SMDiagnostic error;
  auto module = llvm::parseAssemblyString(R"(
    define i32 @entry(i1 %branch, i32 %x, i32 %y) {
      %local = alloca i32
      %outer = alloca i32
      %dead = alloca i32
      store i32 0, ptr %outer
      store i32 1, ptr %dead
      br label %init
    left:
      store i32 %x, ptr %local
      %a = load i32, ptr %local
      store i32 %y, ptr %local
      %b = load i32, ptr %local
      %diff = sub i32 %a, %b
      ret i32 %diff
    right:
      %v = load i32, ptr %outer
      store i32 %v, ptr %local
      %c = load i32, ptr %local
      ret i32 %c
    init:
      store i32 %y, ptr %outer
      br i1 %branch, label %left, label %right
    }
  )",
                                          error, context);
  ASSERT_NE(module, nullptr);
  auto &fn = *module->getFunction("entry");
  forward_private_values(fn);
  ASSERT_FALSE(llvm::verifyModule(*module));
  EXPECT_EQ(fn.getInstructionCount(), 5u);
  auto &left = *std::next(fn.begin());
  ASSERT_EQ(left.front().getOpcode(), llvm::Instruction::Sub);
  EXPECT_EQ(left.front().getOperand(0), fn.getArg(1));
  EXPECT_EQ(left.front().getOperand(1), fn.getArg(2));
  auto &right = *std::next(fn.begin(), 2);
  EXPECT_EQ(right.getTerminator()->getOperand(0), fn.getArg(2));
}

TEST(ForwardPrivateValues, KeepsJoinsLoopsAndObservableStorage) {
  llvm::LLVMContext context;
  llvm::SMDiagnostic error;
  auto module = llvm::parseAssemblyString(R"(
    declare void @escape(ptr)
    define i32 @entry(i1 %cond) {
      %join = alloca i32
      %acc = alloca i32
      %escaped = alloca i32
      %observed = alloca i32
      %atomic = alloca i32
      store i32 0, ptr %acc
      store i32 1, ptr %escaped
      call void @escape(ptr %escaped)
      store volatile i32 2, ptr %observed
      store atomic i32 3, ptr %atomic monotonic, align 4
      br i1 %cond, label %l, label %r
    l:
      store i32 10, ptr %join
      br label %loop
    r:
      store i32 20, ptr %join
      br label %loop
    loop:
      %delta = load i32, ptr %join
      %old = load i32, ptr %acc
      %next = add i32 %old, %delta
      store i32 %next, ptr %acc
      %again = icmp slt i32 %next, 100
      br i1 %again, label %loop, label %done
    done:
      ret i32 %next
    }
  )",
                                          error, context);
  ASSERT_NE(module, nullptr);
  ASSERT_FALSE(llvm::verifyModule(*module));
  auto &fn = *module->getFunction("entry");
  auto count = fn.getInstructionCount();
  forward_private_values(fn);
  EXPECT_FALSE(llvm::verifyModule(*module));
  EXPECT_EQ(fn.getInstructionCount(), count);
}

TEST(ForwardPrivateValues, IgnoresOverwrittenInitializersOnlyBeforeReads) {
  llvm::LLVMContext context;
  llvm::SMDiagnostic error;
  auto module = llvm::parseAssemblyString(R"(
    define i32 @entry(i32 %x, i32 %y) {
      %slot = alloca i32
      store i32 0, ptr %slot
      store i32 %x, ptr %slot
      br label %update
    update:
      store i32 %y, ptr %slot
      br label %finish
    finish:
      %v = load i32, ptr %slot
      ret i32 %v
    }
    define i32 @early(i32 %x, i32 %y) {
      %slot = alloca i32
      store i32 0, ptr %slot
      store i32 %x, ptr %slot
      %a = load i32, ptr %slot
      store i32 %y, ptr %slot
      br label %finish
    finish:
      %b = load i32, ptr %slot
      %v = sub i32 %a, %b
      ret i32 %v
    }
  )",
                                          error, context);
  ASSERT_NE(module, nullptr);
  auto &fn = *module->getFunction("entry");
  forward_private_values(fn);
  ASSERT_EQ(fn.getInstructionCount(), 3u);
  EXPECT_EQ(fn.back().getTerminator()->getOperand(0), fn.getArg(1));
  auto &early = *module->getFunction("early");
  auto count = early.getInstructionCount();
  forward_private_values(early);
  EXPECT_EQ(early.getInstructionCount(), count);
  EXPECT_FALSE(llvm::verifyModule(*module));
}

TEST(ForwardPrivateValues, ForwardsOnlyProvenPrivateFrameMembers) {
  llvm::LLVMContext context;
  llvm::SMDiagnostic error;
  auto module = llvm::parseAssemblyString(R"(
    %Pair = type {i32, i32}
    declare void @escape(ptr)
    define i32 @entry(i32 %x, i32 %y) {
      %arg = alloca %Pair
      %a = getelementptr %Pair, ptr %arg, i32 0, i32 0
      %b = getelementptr %Pair, ptr %arg, i32 0, i32 1
      store i32 %x, ptr %arg
      store i32 %y, ptr %b
      br label %body
    body:
      %second = getelementptr %Pair, ptr %arg, i32 0, i32 1
      %v1 = load i32, ptr %a
      %v2 = load i32, ptr %second
      %result = sub i32 %v1, %v2
      ret i32 %result
    }
    define i32 @guard(i1 %cond, i32 %x) {
      %arg = alloca %Pair
      %escaped = alloca %Pair
      store i32 %x, ptr %escaped
      call void @escape(ptr %escaped)
      %res = load i32, ptr %escaped
      %b = getelementptr %Pair, ptr %arg, i32 0, i32 1
      store volatile i32 %x, ptr %b
      %r = load i32, ptr %b
      %other = alloca %Pair
      br i1 %cond, label %left, label %right
    left:
      store i32 %res, ptr %other
      br label %end
    right:
      store i32 %r, ptr %other
      br label %end
    end:
      %v = load i32, ptr %other
      ret i32 %v
    }
  )",
                                          error, context);
  ASSERT_NE(module, nullptr);
  ASSERT_FALSE(llvm::verifyModule(*module));
  auto &fn = *module->getFunction("entry");
  auto count = fn.getInstructionCount();
  forward_private_values(fn);
  EXPECT_EQ(fn.getInstructionCount(), count);
  forward_private_values(fn, true);
  ASSERT_EQ(fn.getInstructionCount(), 3u);
  auto *sub = fn.back().getTerminator()->getOperand(0);
  ASSERT_TRUE(llvm::isa<llvm::BinaryOperator>(sub));
  auto *op = llvm::cast<llvm::BinaryOperator>(sub);
  EXPECT_EQ(op->getOperand(0), fn.getArg(0));
  EXPECT_EQ(op->getOperand(1), fn.getArg(1));
  auto &guard = *module->getFunction("guard");
  count = guard.getInstructionCount();
  forward_private_values(guard, true);
  EXPECT_EQ(guard.getInstructionCount(), count);
  EXPECT_FALSE(llvm::verifyModule(*module));
}

}  // namespace taichi::lang::LLVM
#endif
