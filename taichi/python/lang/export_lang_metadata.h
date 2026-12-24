#pragma once

#include "taichi/python/lang/export_lang_bindings.h"
#include "taichi/aot/graph_data.h"
#include "taichi/program/kernel_compile_request.h"

namespace taichi::lang_bindings {

py::dict offloaded_task_manifest_to_python(
    const lang::OffloadedTaskManifest &task);

lang::OffloadedTaskManifest overlay_execution_plan_launch_requests(
    const lang::OffloadedTaskManifest &compiled_task,
    const lang::Kernel *kernel);

py::dict graph_kernel_metadata_to_python(
    const lang::GraphKernelMetadata &metadata,
    bool include_footprints = true);

py::list graph_dispatch_metadata_to_python(const lang::aot::CompiledGraph &graph,
                                           bool for_ir);

py::dict compiled_kernel_gpu_semantics_to_python(
    const lang::KernelExecutionHandle &execution,
    AutodiffMode autodiff_mode,
    const lang::Kernel *kernel,
    const lang::aot::CompiledDispatch *graph_dispatch = nullptr,
    std::size_t graph_dispatch_index = 0);

py::dict runtime_fault_snapshot_to_dict(const lang::RuntimeFaultSnapshot &snapshot);

}  // namespace taichi::lang_bindings
