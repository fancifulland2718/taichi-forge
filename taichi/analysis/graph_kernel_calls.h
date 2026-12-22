#pragma once

#include "taichi/analysis/graph_kernel_metadata.h"

namespace taichi::lang {

class Function;

// A producer which owns pre-device function bodies can prove a call uses
// values only. The proof never removes the call's scheduling boundary.
using ValueCallProof = bool (*)(Function &);

GraphKernelMetadata analyze_graph_kernel_calls(IRNode *root,
                                               AutodiffMode autodiff_mode,
                                               bool has_returns,
                                               bool analyze_cpu_autodiff,
                                               ValueCallProof value_call);

}  // namespace taichi::lang
