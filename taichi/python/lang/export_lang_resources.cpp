#include <cstddef>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include "taichi/ir/snode.h"
#include "taichi/struct/dense_snode_schema.h"
#include "taichi/common/commit_hash.h"
#include "taichi/common/runtime_contract.h"
#include "taichi/aot/argpack_layout.h"
#include "taichi/rhi/cuda/cuda_capability.h"
#include "pybind11/functional.h"
#include "pybind11/pybind11.h"
#include "pybind11/eigen.h"
#include "pybind11/numpy.h"
#include "fp16.h"

#include "taichi/ir/expression_ops.h"
#include "taichi/ir/frontend_ir.h"
#include "taichi/ir/statements.h"
#include "taichi/analysis/offline_cache_util.h"
#include "taichi/program/graph_builder.h"
#include "taichi/program/graph_kernel_composer.h"
#include "taichi/program/graph_value_program.h"
#include "taichi/program/graph_value_fusion.h"
#include "taichi/program/cuda_scan_capture.h"
#include "taichi/program/cuda_cublaslt_capture.h"
#include "taichi/program/cuda_cutensor_capture.h"
#include "taichi/program/cuda_cusparselt_capture.h"
#include "taichi/program/cuda_cudss_capture.h"
#include "taichi/runtime/cuda/cudss_plan.h"
#include "taichi/program/extension.h"
#include "taichi/program/kernel_compile_request.h"
#include "taichi/program/ndarray.h"
#include "taichi/program/prepared_primitive.h"
#include "taichi/runtime/native_operation_registry.h"
#include "taichi/program/matrix.h"
#include "taichi/program/runtime_statistics.h"
#include "taichi/program/storage_view.h"
#include "taichi/python/export_storage_view.h"
#include "taichi/python/export_vulkan_ray_program.h"
#include "taichi/python/export_torch_cuda.h"
#include "taichi/python/export_torch_vulkan.h"
#include "taichi/python/export_external_cuda_call.h"
#include "taichi/program/vulkan_ray_program.h"
#include "taichi/python/export.h"
#include "taichi/math/svd.h"
#include "taichi/system/timeline.h"
#include "taichi/system/profiler_annotation.h"
#include "taichi/util/environ_config.h"
#include "taichi/codegen/spirv/spv_stats.h"
#include "taichi/python/snode_registry.h"
#include "taichi/aot/graph_data.h"
#include "taichi/runtime/gfx/runtime.h"
#include "taichi/runtime/gfx/graph_recording.h"
#include "taichi/ir/mesh.h"

#include "taichi/program/kernel_profiler.h"
#include "taichi/python/lang/export_lang_bindings.h"
#include "taichi/python/lang/export_lang_tracking.h"

namespace taichi::lang_bindings {
using namespace taichi::lang;

void bind_native_handles(py::module &m) {
  export_vulkan_ray_program(m);
  export_torch_cuda(m);
  export_torch_vulkan(m);
  export_external_cuda_call(m);
  py::class_<VulkanRayInstanceInfo>(m, "VulkanRayInstanceInfo")
      .def(py::init<>())
      .def_readwrite("transform", &VulkanRayInstanceInfo::transform)
      .def_readwrite("mask", &VulkanRayInstanceInfo::mask)
      .def_readwrite("custom_index", &VulkanRayInstanceInfo::custom_index);

  py::class_<VulkanRayQueryCommand>(m, "_VulkanRayQueryCommand");
  py::class_<VulkanRayGeometryCommand>(m, "_VulkanRayGeometryCommand");
  py::class_<VulkanTLASTransformCommand>(m, "_VulkanTLASTransformCommand");
  py::class_<PreparedVulkanBufferCommands>(m, "_PreparedVulkanBufferCommands");
  py::class_<PreparedVulkanBufferImageCopy>(m, "_PreparedVulkanBufferImageCopy");
  py::class_<PreparedPrimitiveSort, std::shared_ptr<PreparedPrimitiveSort>>(
      m, "_PreparedPrimitiveSort");
  py::class_<PreparedPrimitiveCompact, std::shared_ptr<PreparedPrimitiveCompact>>(
      m, "_PreparedPrimitiveCompact");
  py::class_<aot::CudaGraphCaptureCommand, std::shared_ptr<aot::CudaGraphCaptureCommand>>(
      m, "_CudaGraphCaptureCommand");
  py::class_<PreparedPrimitiveRecording, std::shared_ptr<PreparedPrimitiveRecording>>(
      m, "_PreparedPrimitiveRecording")
      .def("cuda_command", &PreparedPrimitiveRecording::cuda_command)
      .def("vulkan_command", &PreparedPrimitiveRecording::vulkan_command)
      .def("workspace_bytes", &PreparedPrimitiveRecording::workspace_bytes);
  py::class_<PreparedExternalCudaStorage>(m, "_PreparedExternalCudaStorage")
      .def_readonly("pointers", &PreparedExternalCudaStorage::pointers)
      .def_readonly("texture_objects",
                    &PreparedExternalCudaStorage::texture_objects);

  py::class_<PreparedVulkanGraphicsPass, std::shared_ptr<PreparedVulkanGraphicsPass>>(
      m, "_PreparedVulkanGraphicsPass");
}

void bind_program_storage(ProgramBinding &program) {
  program
      .def("make_id_expr",
           [](Program *program, const std::string &name) {
             return Expr::make<IdExpression>(program->get_next_global_id(name));
           })
      .def(
          "create_ndarray",
          [&](Program *program, const DataType &dt,
              const std::vector<int> &shape, ExternalArrayLayout layout,
              bool zero_fill, DebugInfo dbg_info) -> Ndarray * {
            return program->create_ndarray(dt, shape, layout, zero_fill,
                                           dbg_info);
          },
          py::arg("dt"), py::arg("shape"),
          py::arg("layout") = ExternalArrayLayout::kNull,
          py::arg("zero_fill") = false, py::arg("dbg_info") = DebugInfo(),
          py::return_value_policy::reference,
          py::call_guard<py::gil_scoped_release>())
      .def(
          "_create_graph_observation_ndarray",
          [&](Program *program, const DataType &dt,
              const std::vector<int> &shape,
              ExternalArrayLayout layout) -> Ndarray * {
            return program->create_ndarray(dt, shape, layout,
                                           /*zero_fill=*/false, DebugInfo(),
                                           /*host_read=*/true);
          },
          py::arg("dt"), py::arg("shape"),
          py::arg("layout") = ExternalArrayLayout::kNull,
          py::return_value_policy::reference,
          py::call_guard<py::gil_scoped_release>())
      .def("_submit_vulkan_readback", &Program::submit_vulkan_readback,
           py::call_guard<py::gil_scoped_release>())
      .def("delete_ndarray", &Program::delete_ndarray,
           py::call_guard<py::gil_scoped_release>())
      .def(
          "create_argpack",
          [&](Program *program, const DataType &dt) -> ArgPack * {
            return program->create_argpack(dt);
          },
          py::arg("dt"), py::return_value_policy::reference,
          py::call_guard<py::gil_scoped_release>())
      .def("delete_argpack", &Program::delete_argpack,
           py::call_guard<py::gil_scoped_release>())
      .def("delete_texture", &Program::delete_texture,
           py::call_guard<py::gil_scoped_release>())
      .def("_debug_argpack_resource_stats",
           &Program::debug_argpack_resource_stats)
      .def("_debug_argpack_resource_identity",
           &Program::debug_argpack_resource_identity)
      .def("_debug_ndarray_resource_stats",
           &Program::debug_ndarray_resource_stats)
      .def("_debug_ndarray_resource_identity",
           &Program::debug_ndarray_resource_identity)
      .def("_debug_texture_resource_stats",
           &Program::debug_texture_resource_stats)
      .def("_debug_texture_resource_identity",
           &Program::debug_texture_resource_identity)
      .def("_debug_vulkan_image_sampler_cache_size",
           &Program::debug_vulkan_image_sampler_cache_size)
      .def("_debug_vulkan_graphics_pipeline_count",
           &Program::debug_vulkan_graphics_pipeline_count)
      .def("_debug_vulkan_graphics_resource_stats",
           &Program::debug_vulkan_graphics_resource_stats)
      .def("_debug_vulkan_ray_resource_stats",
           &Program::debug_vulkan_ray_resource_stats)
      .def("_debug_dense_field_staging_stats",
           &Program::debug_dense_field_staging_stats)
      .def("_debug_dense_storage_binding_stats",
           &Program::debug_dense_storage_binding_stats)
      .def("_debug_external_dense_storage_stats",
           &Program::debug_external_dense_storage_stats)
      .def(
          "create_texture",
          [&](Program *program, BufferFormat fmt,
              const std::vector<int> &shape,
              ImageSamplerConfig sampler_config, int mip_levels) -> Texture * {
            // Convert/copy Python inputs before waiting on the resource gate.
            // An active submission may need the GIL to finish its transaction.
            py::gil_scoped_release release;
            return program->create_texture(fmt, shape, sampler_config, mip_levels);
          },
          py::arg("fmt"), py::arg("shape"), py::arg("sampler_config"),
          py::arg("mip_levels") = 1,
          py::return_value_policy::reference)
      .def("get_ndarray_data_ptr_as_int",
           [](Program *program, Ndarray *ndarray) {
             return program->get_ndarray_data_ptr_as_int(ndarray);
           },
           py::call_guard<py::gil_scoped_release>())
      .def("_synchronize_execution_domains", &Program::synchronize_execution_domains,
           py::call_guard<py::gil_scoped_release>())
      .def("fill_float",
           [](Program *program, Ndarray *ndarray, float val) {
             uint32_t bits;
             static_assert(sizeof(bits) == sizeof(val));
             std::memcpy(&bits, &val, sizeof(bits));
             program->fill_ndarray_fast_u32(ndarray, bits);
           },
           py::call_guard<py::gil_scoped_release>())
      .def("fill_int",
           [](Program *program, Ndarray *ndarray, int32_t val) {
             program->fill_ndarray_fast_u32(ndarray,
                                           static_cast<uint32_t>(val));
           },
           py::call_guard<py::gil_scoped_release>())
      .def("fill_uint",
           [](Program *program, Ndarray *ndarray, uint32_t val) {
             program->fill_ndarray_fast_u32(ndarray, val);
           },
           py::call_guard<py::gil_scoped_release>())
      .def("fill_uint64", &Program::fill_ndarray_fast_u64,
           py::call_guard<py::gil_scoped_release>())
      .def("copy_ndarray",
           [](Program *program, Ndarray *dst, Ndarray *src) {
             program->copy_ndarray_fast(dst, src);
           },
           py::call_guard<py::gil_scoped_release>())
      .def("_vulkan_copy_texture",
           tracked_native_program_method(&Program::vulkan_copy_texture),
           py::arg("destination"), py::arg("source"),
           py::call_guard<py::gil_scoped_release>())
      .def("_vulkan_copy_texture_region",
           tracked_native_program_method(
               &Program::vulkan_copy_texture_region),
           py::arg("destination"), py::arg("source"),
           py::arg("source_offset"), py::arg("destination_offset"),
           py::arg("extent"), py::arg("source_mip_level"),
           py::arg("destination_mip_level"), py::arg("source_base_layer"),
           py::arg("destination_base_layer"), py::arg("layer_count"),
           py::call_guard<py::gil_scoped_release>())
      .def("_vulkan_copy_ndarray_to_texture",
           tracked_native_program_method(
               &Program::vulkan_copy_ndarray_to_texture),
           py::arg("destination"), py::arg("source"),
           py::arg("buffer_offset"), py::arg("buffer_row_length"),
           py::arg("buffer_image_height"), py::arg("image_offset"),
           py::arg("image_extent"), py::arg("image_mip_level"),
           py::arg("image_base_layer"), py::arg("image_layer_count"),
           py::call_guard<py::gil_scoped_release>())
      .def("_prepare_vulkan_buffer_image_copy",
           &Program::prepare_vulkan_buffer_image_copy,
           py::arg("texture"), py::arg("buffer"), py::arg("to_image"),
           py::arg("buffer_offset"), py::arg("buffer_row_length"),
           py::arg("buffer_image_height"), py::arg("image_offset"),
           py::arg("image_extent"), py::arg("image_mip_level"),
           py::arg("image_base_layer"), py::arg("image_layer_count"),
           py::call_guard<py::gil_scoped_release>())
      .def("_execute_vulkan_buffer_image_copy",
           tracked_native_program_method(
               &Program::execute_vulkan_buffer_image_copy),
           py::arg("command"), py::call_guard<py::gil_scoped_release>())
      .def("_vulkan_copy_texture_to_ndarray",
           tracked_native_program_method(
               &Program::vulkan_copy_texture_to_ndarray),
           py::arg("destination"), py::arg("source"),
           py::arg("buffer_offset"), py::arg("buffer_row_length"),
           py::arg("buffer_image_height"), py::arg("image_offset"),
           py::arg("image_extent"), py::arg("image_mip_level"),
           py::arg("image_base_layer"), py::arg("image_layer_count"),
           py::call_guard<py::gil_scoped_release>())
      .def("_vulkan_blit_texture",
           tracked_native_program_method(&Program::vulkan_blit_texture),
           py::arg("destination"), py::arg("source"),
           py::arg("source_offset"), py::arg("source_extent"),
           py::arg("destination_offset"), py::arg("destination_extent"),
           py::arg("source_mip_level"),
           py::arg("destination_mip_level"), py::arg("source_base_layer"),
           py::arg("destination_base_layer"), py::arg("layer_count"),
           py::arg("linear_filter"),
           py::call_guard<py::gil_scoped_release>())
      .def(
          "_prepare_vulkan_buffer_commands",
          [](Program *program, const py::sequence &raw_commands) {
            std::vector<VulkanBufferCommand> commands;
            commands.reserve(raw_commands.size());
            for (const py::handle raw : raw_commands) {
              const py::tuple item = py::cast<py::tuple>(raw);
              TI_ERROR_IF(item.size() != 7,
                          "Vulkan buffer commands require seven fields.");
              const std::string kind = py::cast<std::string>(item[0]);
              VulkanBufferCommand command;
              if (kind == "fill_u32") {
                command.kind = VulkanBufferCommandKind::kFillU32;
              } else if (kind == "copy") {
                command.kind = VulkanBufferCommandKind::kCopy;
              } else if (kind == "buffer_barrier") {
                command.kind = VulkanBufferCommandKind::kBufferBarrier;
              } else if (kind == "memory_barrier") {
                command.kind = VulkanBufferCommandKind::kMemoryBarrier;
              } else {
                TI_ERROR("Unsupported Vulkan buffer command kind: {}", kind);
              }
              if (!item[1].is_none()) {
                command.destination_storage =
                    py::cast<const storage::DenseStorageDescriptor *>(item[1]);
              }
              if (!item[2].is_none()) {
                command.source_storage =
                    py::cast<const storage::DenseStorageDescriptor *>(item[2]);
              }
              command.destination_offset = py::cast<std::size_t>(item[3]);
              command.source_offset = py::cast<std::size_t>(item[4]);
              command.bytes = py::cast<std::size_t>(item[5]);
              command.value = py::cast<std::uint32_t>(item[6]);
              commands.push_back(command);
            }
            py::gil_scoped_release release;
            return program->prepare_vulkan_buffer_commands(commands);
          },
          py::arg("commands"))
      .def("_execute_vulkan_buffer_commands",
           tracked_native_program_method(&Program::execute_vulkan_buffer_commands),
           py::call_guard<py::gil_scoped_release>())
      .def("_prepare_primitive_sort", &Program::prepare_primitive_sort,
           py::arg("keys"), py::arg("values") = nullptr,
           py::arg("nan_policy") = 0, py::arg("begin_bit") = 0, py::arg("end_bit") = -1,
           py::call_guard<py::gil_scoped_release>())
      .def("_record_primitive_sort", &Program::record_primitive_sort,
             py::call_guard<py::gil_scoped_release>())
      .def("_record_primitive_compact", &Program::record_primitive_compact,
             py::call_guard<py::gil_scoped_release>())
      .def("_execute_primitive_sort",
           tracked_native_program_method(&Program::execute_primitive_sort),
           py::call_guard<py::gil_scoped_release>())
      .def("_prepare_primitive_compact", &Program::prepare_primitive_compact,
           py::call_guard<py::gil_scoped_release>())
      .def("_execute_primitive_compact",
           tracked_native_program_method(&Program::execute_primitive_compact),
           py::call_guard<py::gil_scoped_release>());
}

}  // namespace taichi::lang_bindings
