#pragma once

#include <memory>

#include "taichi/analysis/graph_kernel_metadata.h"

namespace taichi::lang {

class Function;

// A successful producer proof either certifies a value-only call or
// supplies its lowered body for ordinary argument and resource analysis.
using CallProof = bool (*)(Function &, std::unique_ptr<IRNode> &);

GraphKernelMetadata analyze_graph_kernel_calls(IRNode *root,
                                               AutodiffMode autodiff_mode,
                                               bool has_returns,
                                               bool analyze_cpu_autodiff,
                                               CallProof call_proof);

}  // namespace taichi::lang
