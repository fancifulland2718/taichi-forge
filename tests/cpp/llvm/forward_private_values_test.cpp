#include "gtest/gtest.h"

#ifdef TI_WITH_LLVM
#include <iterator>
#include "llvm/AsmParser/Parser.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/SourceMgr.h"
#include "taichi/codegen/llvm/forward_private_values.h"
#include "taichi/codegen/llvm/promote_task_locals.h"
#include "taichi/codegen/llvm/forward_private_vector_lanes.h"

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

TEST(ForwardPrivateValues, PublishesVectorLanesWithoutPrivateMemory) {
  llvm::LLVMContext context;
  llvm::SMDiagnostic error;
  auto module = llvm::parseAssemblyString(R"(
    define float @constructed(float %x, float %y, i1 %take) {
      %v = alloca <2 x float>
      %a = insertelement <2 x float> poison, float %x, i32 0
      %b = insertelement <2 x float> %a, float %y, i32 1
      store <2 x float> %b, ptr %v
      br i1 %take, label %left, label %right
    left:
      %first = load float, ptr %v
      ret float %first
    right:
      %p = getelementptr float, ptr %v, i32 1
      %second = load float, ptr %p
      ret float %second
    }
    define i32 @computed(ptr %data) {
      %v = alloca <3 x i32>
      %input = load <3 x i32>, ptr %data
      store <3 x i32> %input, ptr %v
      store <3 x i32> zeroinitializer, ptr %data
      %p = getelementptr i32, ptr %v, i32 2
      %a = load i32, ptr %p
      %b = load i32, ptr %p
      %c = add i32 %a, %b
      ret i32 %c
    }
  )", error, context);
  ASSERT_NE(module, nullptr);
  auto &constructed = *module->getFunction("constructed");
  forward_private_vector_lanes(constructed);
  ASSERT_EQ(constructed.getInstructionCount(), 3u);
  EXPECT_EQ(std::next(constructed.begin())->getTerminator()->getOperand(0),
            constructed.getArg(0));
  EXPECT_EQ(constructed.back().getTerminator()->getOperand(0),
            constructed.getArg(1));
  auto &computed = *module->getFunction("computed");
  forward_private_vector_lanes(computed);
  ASSERT_FALSE(llvm::verifyModule(*module));
  ASSERT_EQ(computed.getInstructionCount(), 5u);
  auto &block = computed.getEntryBlock();
  auto *sum = llvm::cast<llvm::BinaryOperator>(block.getTerminator()->getOperand(0));
  auto *lane = llvm::cast<llvm::ExtractElementInst>(sum->getOperand(0));
  EXPECT_EQ(lane, sum->getOperand(1));
  EXPECT_EQ(lane->getVectorOperand(), &block.front());
  EXPECT_EQ(llvm::cast<llvm::ConstantInt>(lane->getIndexOperand())->getZExtValue(), 2u);
}

TEST(ForwardPrivateValues, RejectsPartialOrObservableVectorPromotion) {
  llvm::LLVMContext context;
  llvm::SMDiagnostic error;
  auto module = llvm::parseAssemblyString(R"(
    declare void @escape(ptr)
    define i32 @guard(i32 %i, i1 %cond) {
      %dynamic = alloca <2 x i32>
      %escaped = alloca <2 x i32>
      %volatile = alloca <2 x i32>
      %atomic = alloca <2 x i32>
      %partial = alloca <2 x i32>
      %join = alloca <2 x i32>
      store <2 x i32> zeroinitializer, ptr %dynamic
      store <2 x i32> zeroinitializer, ptr %escaped
      store <2 x i32> zeroinitializer, ptr %volatile
      store <2 x i32> zeroinitializer, ptr %atomic
      store <2 x i32> zeroinitializer, ptr %partial
      %d = getelementptr i32, ptr %dynamic, i32 %i
      %u = load i32, ptr %dynamic
      %v = load i32, ptr %d
      %p = getelementptr i32, ptr %escaped, i32 1
      call void @escape(ptr %p)
      %w = load volatile i32, ptr %volatile
      %a = load atomic i32, ptr %atomic monotonic, align 4
      store i32 %i, ptr %partial
      br i1 %cond, label %write, label %merge
    write:
      store <2 x i32> zeroinitializer, ptr %join
      br label %merge
    merge:
      %r = load i32, ptr %join
      ret i32 %r
    }
  )", error, context);
  ASSERT_NE(module, nullptr);
  auto &fn = *module->getFunction("guard");
  auto count = fn.getInstructionCount();
  forward_private_vector_lanes(fn);
  EXPECT_EQ(fn.getInstructionCount(), count);
  EXPECT_FALSE(llvm::verifyModule(*module));
}

TEST(ForwardPrivateValues, PromotesOnlyTaskPrivateJoinsAndLoopState) {
  llvm::LLVMContext context;
  llvm::SMDiagnostic error;
  auto module = llvm::parseAssemblyString(R"(
    declare void @escape(ptr)
    define i32 @entry(i1 %cond, i32 %x, i32 %y) {
    start:
      %value = alloca i32
      %escaped = alloca i32
      %observed = alloca i32
      %atomic = alloca i32
      call void @escape(ptr %escaped)
      store volatile i32 %x, ptr %observed
      store atomic i32 %y, ptr %atomic monotonic, align 4
      store i32 %x, ptr %value
      br i1 %cond, label %update, label %join
    update:
      %a = load i32, ptr %value
      store i32 %y, ptr %value
      %b = load i32, ptr %value
      %sum = add i32 %a, %b
      store i32 %sum, ptr %value
      br label %join
    join:
      br label %loop
    loop:
      %prev = load i32, ptr %value
      %next = add i32 %prev, 1
      store i32 %next, ptr %value
      %again = icmp slt i32 %next, 10
      br i1 %again, label %loop, label %done
    done:
      %out = load i32, ptr %value
      ret i32 %out
    }
  )", error, context);
  ASSERT_NE(module, nullptr);
  auto &fn = *module->getFunction("entry");
  forward_private_values(fn);
  promote_task_locals(fn);
  ASSERT_FALSE(llvm::verifyModule(*module));
  auto &start = fn.getEntryBlock();
  EXPECT_EQ(llvm::count_if(start, [](auto &i) {
              return llvm::isa<llvm::AllocaInst>(i);
            }), 3);
  auto &update = *std::next(fn.begin());
  auto &join = *std::next(fn.begin(), 2);
  auto &loop = *std::next(fn.begin(), 3);
  EXPECT_EQ(update.front().getOperand(0), fn.getArg(1));
  EXPECT_EQ(update.front().getOperand(1), fn.getArg(2));
  auto *initial = llvm::dyn_cast<llvm::PHINode>(&join.front());
  auto *iter = llvm::dyn_cast<llvm::PHINode>(&loop.front());
  ASSERT_TRUE(initial && iter);
  EXPECT_EQ(initial->getIncomingValueForBlock(&start), fn.getArg(1));
  EXPECT_EQ(initial->getIncomingValueForBlock(&update), &update.front());
  EXPECT_EQ(iter->getIncomingValueForBlock(&join), initial);
  auto *next = fn.back().getTerminator()->getOperand(0);
  EXPECT_EQ(iter->getIncomingValueForBlock(&loop), next);
  EXPECT_EQ(llvm::cast<llvm::Instruction>(next)->getOperand(0), iter);
}

}  // namespace taichi::lang::LLVM
#endif
