#pragma once

#include "taichi/aot/graph_data.h"

namespace taichi::lang::aot {

// Prepare only immutable JIT kernels. Capture commands and launch packets
// require actual bindings. A masked control region uses the gated launch ABI.
TI_DLL_EXPORT void prepare_cuda_graph_kernels(const CompiledGraph &graph,
                                               Program &program,
                                               std::size_t gated_begin,
                                               std::size_t gated_end);

// Current JIT Graph bindings publish primal storage only. AOT's explicit
// gradient binding extension is separate: never capture an adjoint with a null
// gradient pointer while admitting a different JIT execution strategy.
inline void validate_jit_graph_gradients(const CallableBase &callable) {
  for (const auto &entry : callable.nested_parameters) {
    TI_ERROR_IF(entry.second.needs_grad,
                "JIT Graph ndarray gradients require explicit AOT C API "
                "bindings; use direct kernel calls for Python autodiff");
  }
}

}  // namespace taichi::lang::aot
