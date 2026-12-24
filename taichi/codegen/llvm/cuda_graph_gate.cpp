#include "taichi/codegen/llvm/cuda_graph_gate.h"

#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Verifier.h"
#include "taichi/codegen/llvm/llvm_compiled_data.h"
#include "taichi/program/context.h"

namespace taichi::lang::LLVM {
namespace {
constexpr const char *kGateModuleFlag = "taichi.cuda.graph_gate_abi";
}

bool has_cuda_graph_gate(const llvm::Module &module) {
  const auto *flag = module.getModuleFlag(kGateModuleFlag);
  if (!flag)
    return false;
  const auto *value = llvm::mdconst::dyn_extract<llvm::ConstantInt>(flag);
  TI_ERROR_IF(value == nullptr || !value->equalsInt(1),
              "Unsupported CUDA Graph gate LLVM code ABI");
  return true;
}

LLVMCompiledKernel make_cuda_graph_gated_kernel(
    const LLVMCompiledKernel &source, bool jit_predicate_mode) {
  TI_ERROR_IF(source.module == nullptr,
              "CUDA Graph gate requires lowered LLVM code");
  TI_ERROR_IF(has_cuda_graph_gate(*source.module),
              "CUDA Graph gate code is already generated");
  for (const auto &task : source.tasks) {
    const auto *function = source.module->getFunction(task.name);
    TI_ERROR_IF(function == nullptr || function->empty() ||
                    !function->getReturnType()->isVoidTy() ||
                    function->arg_size() != 1 || function->isVarArg() ||
                    !function->getArg(0)->getType()->isPointerTy(),
                "CUDA Graph gate requires a void task with one context "
                "pointer: {}", task.name);
  }
  auto compiled = source.clone();
  auto &module = *compiled.module;
  module.addModuleFlag(llvm::Module::Error, kGateModuleFlag, 1);
  auto &llvm_context = module.getContext();
  auto *pointer_type = llvm::PointerType::get(llvm_context, 0);
  auto *i8_type = llvm::Type::getInt8Ty(llvm_context);
  auto *i32_type = llvm::Type::getInt32Ty(llvm_context);
  auto *i64_type = llvm::Type::getInt64Ty(llvm_context);

  for (const auto &task : compiled.tasks) {
    auto *function = module.getFunction(task.name);
    auto *original_entry = &function->getEntryBlock();
    auto *gate_entry = llvm::BasicBlock::Create(
        llvm_context, "graph_execution_gate", function, original_entry);
    auto *masked_exit = llvm::BasicBlock::Create(
        llvm_context, "graph_execution_masked_exit", function, original_entry);
    llvm::IRBuilder<> builder(gate_entry);
    // RuntimeContext::arg_buffer is its first member. The private gated launch
    // allocation stores GraphExecutionGateBinding immediately before that
    // pointer, without adding a runtime symbol or changing RuntimeContext.
    auto *arg_buffer = builder.CreateAlignedLoad(
        pointer_type, function->getArg(0), llvm::Align(8), "graph_args");
    auto *binding = builder.CreateInBoundsGEP(
        i8_type, arg_buffer,
        llvm::ConstantInt::getSigned(
            i64_type,
            -static_cast<std::int64_t>(sizeof(GraphExecutionGateBinding))),
        "graph_gate_binding");
    auto *gate_bits = builder.CreateAlignedLoad(
        i64_type, binding, llvm::Align(8), "graph_gate_address");
    auto *expected_address = builder.CreateInBoundsGEP(
        i8_type, binding,
        llvm::ConstantInt::get(i64_type,
                               offsetof(GraphExecutionGateBinding, expected)));
    auto *expected = builder.CreateAlignedLoad(
        i32_type, expected_address, llvm::Align(4), "graph_gate_expected");
    auto *gate = builder.CreateIntToPtr(gate_bits, pointer_type);
    auto *value = builder.CreateAlignedLoad(i32_type, gate, llvm::Align(4),
                                            "graph_gate_value");
    auto *execute = builder.CreateICmpEQ(value, expected);
    if (jit_predicate_mode) {
      // A stable WHILE predicate is an arbitrary signed i32. Only private
      // JIT packets opt in. Exported gate-v1 code keeps ordinal equality.
      auto *mode_address = builder.CreateInBoundsGEP(
          i8_type, binding,
          llvm::ConstantInt::get(i64_type,
                                 offsetof(GraphExecutionGateBinding, reserved)));
      auto *mode = builder.CreateAlignedLoad(i32_type, mode_address,
                                             llvm::Align(4));
      execute = builder.CreateSelect(
          builder.CreateICmpNE(mode, builder.getInt32(0)),
          builder.CreateICmpNE(value, builder.getInt32(0)), execute);
    }
    builder.CreateCondBr(execute, original_entry, masked_exit);
    builder.SetInsertPoint(masked_exit);
    builder.CreateRetVoid();
  }
  TI_ASSERT(!llvm::verifyModule(module, &llvm::errs()));
  return compiled;
}

}  // namespace taichi::lang::LLVM
