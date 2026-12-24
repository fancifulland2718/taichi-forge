#pragma once

#include "taichi/program/program.h"

// Storage lives in program.cpp. Launch, resource retirement and lifecycle
// guards must all see the same active scope on a given thread.
namespace taichi::lang::program_detail {
extern thread_local Program *active_snode_tree_lifecycle_program;
extern thread_local Program *active_runtime_storage_retirement_program;
extern thread_local Program *active_runtime_resource_graph_program;
extern thread_local Program::RuntimeResourceGraphScope *active_runtime_resource_graph_scope;
}  // namespace taichi::lang::program_detail
