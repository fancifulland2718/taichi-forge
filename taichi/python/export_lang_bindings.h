#pragma once

#include "taichi/python/export.h"
#include "taichi/program/program.h"

namespace taichi::lang_bindings {

using ProgramBinding = py::class_<lang::Program>;

void bind_runtime_clients(py::module &m);
void bind_language_types(py::module &m);
void bind_compiler_types(py::module &m);
void bind_submission_types(py::module &m);
void bind_native_handles(py::module &m);

void bind_program_compiler(ProgramBinding &program);
void bind_program_statistics(ProgramBinding &program);
void bind_program_completion(ProgramBinding &program);
void bind_program_lifecycle(ProgramBinding &program);
void bind_program_sparse(ProgramBinding &program);
void bind_program_storage(ProgramBinding &program);
void bind_program_graphics(ProgramBinding &program);
void bind_program_devices(ProgramBinding &program);
void bind_program_libraries(ProgramBinding &program);
void bind_program_readback(ProgramBinding &program);
void bind_cuda_data_movement(ProgramBinding &program);
void bind_device_sort_scan(ProgramBinding &program);
void bind_cuda_histogram(ProgramBinding &program);
void bind_cuda_reductions(ProgramBinding &program);
void bind_cpu_scan_and_transfer(ProgramBinding &program);
void bind_cpu_histogram(ProgramBinding &program);
void bind_cpu_reductions(ProgramBinding &program);
void bind_cpu_data_movement(ProgramBinding &program);
void bind_vulkan_sort_scan(ProgramBinding &program);
void bind_vulkan_histogram(ProgramBinding &program);
void bind_vulkan_reductions(ProgramBinding &program);
void bind_vulkan_data_movement(ProgramBinding &program);
void bind_vulkan_radix_sort(ProgramBinding &program);
void bind_program_launch(ProgramBinding &program);

void bind_aot(py::module &m);
void bind_storage(py::module &m);
void bind_graph_builder(py::module &m);
void bind_graph_execution(py::module &m);
void bind_kernel(py::module &m);
void bind_expressions(py::module &m);
void bind_frontend(py::module &m);
void bind_type_factory(py::module &m);
void bind_sparse_matrices(py::module &m);
void bind_sparse_solvers(py::module &m);
void bind_iterative_solvers(py::module &m);
void bind_mesh_and_operations(py::module &m);

}  // namespace taichi::lang_bindings
