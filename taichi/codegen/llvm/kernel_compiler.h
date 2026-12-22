#pragma once

#include "taichi/codegen/kernel_compiler.h"
#include "taichi/codegen/compiled_kernel_data.h"
#include "taichi/runtime/llvm/llvm_context.h"

namespace taichi::lang {
namespace LLVM {

class FunctionCodeCache;
class DenseJitCache;

class KernelCompiler : public lang::KernelCompiler {
 public:
  struct Config {
    TaichiLLVMContext *tlctx{nullptr};
  };

  explicit KernelCompiler(Config config);

  IRNodePtr compile(const KernelCompileRequest &request,
                    const Kernel &kernel_def,
                    GraphKernelMetadata *graph_metadata) const override;

  CKDPtr compile(const KernelCompileRequest &request,
                 const Kernel &kernel_def,
                 IRNode &chi_ir) const override;

 private:
  Config config_;
  // Program-owned JIT reuse; no disk artifacts or executable resource leases.
  std::shared_ptr<FunctionCodeCache> function_code_cache_;
  std::shared_ptr<DenseJitCache> dense_cache_;
};

}  // namespace LLVM
}  // namespace taichi::lang
