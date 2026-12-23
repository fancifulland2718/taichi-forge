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
  )", error, context);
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
  )", error, context);
  ASSERT_NE(module, nullptr);
  ASSERT_FALSE(llvm::verifyModule(*module));
  auto &fn = *module->getFunction("entry");
  auto count = fn.getInstructionCount();
  forward_private_values(fn);
  EXPECT_FALSE(llvm::verifyModule(*module));
  EXPECT_EQ(fn.getInstructionCount(), count);
}

}  // namespace taichi::lang::LLVM
#endif
