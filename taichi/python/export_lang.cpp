// Registration order is significant for pybind types and overloads.
#include "taichi/python/lang/export_lang_bindings.h"

namespace taichi {

void export_lang(py::module &m) {
  using namespace lang_bindings;
  bind_runtime_clients(m);
  bind_language_types(m);
  bind_compiler_types(m);
  bind_submission_types(m);
  bind_native_handles(m);

  {
    ProgramBinding program(m, "Program");
    bind_program_compiler(program);
    bind_program_statistics(program);
    bind_program_completion(program);
    bind_program_lifecycle(program);
    bind_program_sparse(program);
    bind_program_storage(program);
    bind_program_graphics(program);
    bind_program_devices(program);
    bind_program_libraries(program);
    bind_program_readback(program);
    bind_cuda_data_movement(program);
    bind_device_sort_scan(program);
    bind_cuda_histogram(program);
    bind_cuda_reductions(program);
    bind_cpu_scan_and_transfer(program);
    bind_cpu_histogram(program);
    bind_cpu_reductions(program);
    bind_cpu_data_movement(program);
    bind_vulkan_sort_scan(program);
    bind_vulkan_histogram(program);
    bind_vulkan_reductions(program);
    bind_vulkan_data_movement(program);
    bind_vulkan_radix_sort(program);
    bind_program_launch(program);
  }

  bind_aot(m);
  bind_storage(m);
  bind_graph_builder(m);
  bind_graph_execution(m);
  bind_kernel(m);
  bind_expressions(m);
  bind_frontend(m);
  bind_type_factory(m);
  bind_sparse_matrices(m);
  bind_sparse_solvers(m);
  bind_iterative_solvers(m);
  bind_mesh_and_operations(m);
}

}  // namespace taichi
