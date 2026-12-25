#include "gtest/gtest.h"

#ifdef TI_WITH_LLVM
#include "llvm/IR/IRBuilder.h"
#include "taichi/runtime/llvm/aot_cpu_pipeline.h"

namespace taichi::lang {
namespace {

// Size before IPO drives the AOT policy. Build a chain of blocks so the
// number of blocks and the amount of arithmetic vary independently.
llvm::Function *make_body(llvm::Module &module, int blocks, int adds) {
  llvm::IRBuilder<> ir(module.getContext());
  auto *type =
      llvm::FunctionType::get(ir.getInt32Ty(), {ir.getInt32Ty()}, false);
  auto *fn = llvm::Function::Create(type, llvm::Function::ExternalLinkage,
                                    "body", module);
  llvm::Value *value = fn->getArg(0);
  for (int block = 0; block < blocks; ++block) {
    auto *next = llvm::BasicBlock::Create(module.getContext(), "", fn);
    if (block)
      ir.CreateBr(next);
    ir.SetInsertPoint(next);
    for (int i = 0; i < adds; ++i)
      value = ir.CreateAdd(value, ir.getInt32(1));
  }
  ir.CreateRet(value);
  return fn;
}

TEST(AotCpuPipeline, BoundsGrowthOnlyForLargeControlFlowAtO3) {
  llvm::LLVMContext context;
  llvm::Module module("cpu", context);
  auto *large = make_body(module, 1024, 7);
  auto *straight = make_body(module, 512, 16);
  auto *small = make_body(module, 1024, 6);
  auto *disabled = make_body(module, 1024, 7);
  disabled->addFnAttr(llvm::Attribute::NoInline);
  disabled->addFnAttr(llvm::Attribute::OptimizeNone);

  LLVMOptPipelineOptions options;
  options.opt_level = llvm::OptimizationLevel::O2;
  tune_cpu_aot_imports(module, options);
  EXPECT_FALSE(options.skip_slp_for_min_size);
  EXPECT_FALSE(large->hasMinSize());

  options.opt_level = llvm::OptimizationLevel::O3;
  tune_cpu_aot_imports(module, options);
  EXPECT_TRUE(large->hasMinSize());
  EXPECT_TRUE(large->hasFnAttribute(llvm::Attribute::OptimizeForSize));
  EXPECT_TRUE(options.skip_slp_for_min_size);
  EXPECT_TRUE(options.slp_vectorize);
  EXPECT_TRUE(options.loop_vectorize);
  for (auto *other : {straight, small, disabled}) {
    EXPECT_FALSE(other->hasMinSize());
    EXPECT_FALSE(other->hasFnAttribute(llvm::Attribute::OptimizeForSize));
  }
}

}  // namespace
}  // namespace taichi::lang
#endif
