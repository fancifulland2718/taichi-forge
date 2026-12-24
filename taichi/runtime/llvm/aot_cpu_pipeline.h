#pragma once

#include "taichi/runtime/llvm/llvm_opt_pipeline.h"

namespace taichi::lang {

// Keep the scheduler and ordinary helpers on the full pipeline. On very
// large branch-heavy imports, unrolling grows code and SLP searches many
// short paths with little opportunity. Apply the same rule at either
// materialization site, before IPO can replace the imported functions.
inline void tune_cpu_aot_imports(llvm::Module &module,
                                 LLVMOptPipelineOptions &opts) {
  if (opts.opt_level != llvm::OptimizationLevel::O3)
    return;
  for (auto &fn : module) {
    if (fn.size() >= 4096 && fn.getInstructionCount() >= 32768 &&
        !fn.hasOptNone()) {
      fn.addFnAttr(llvm::Attribute::OptimizeForSize);
      fn.addFnAttr(llvm::Attribute::MinSize);
      opts.skip_slp_for_min_size = true;
    }
  }
}

}  // namespace taichi::lang
