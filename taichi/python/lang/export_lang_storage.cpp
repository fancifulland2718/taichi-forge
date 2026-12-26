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

namespace taichi::lang_bindings {
using namespace taichi::lang;

void bind_storage(py::module &m) {
  py::class_<Axis>(m, "Axis").def(py::init<int>());
  py::class_<SNode>(m, "SNode")
      .def(py::init<>())
      .def_readwrite("parent", &SNode::parent)
      .def_readonly("type", &SNode::type)
      .def_readonly("id", &SNode::id)
      .def_readonly("runtime_local_id", &SNode::runtime_local_id)
      .def("_declare_vulkan_runtime_axes", [](SNode &node, uint32_t axes) {
        const bool grid = node.type == SNodeType::pointer && node.depth == 1;
        const bool block = node.type == SNodeType::bitmasked && node.depth >= 2;
        TI_ERROR_IF(!(grid || block) || !axes || (axes >> 4),
                    "Expected Vulkan grid or block axes from i through l");
        for (int axis = 0; axis < 4; ++axis)
          TI_ERROR_IF((axes & (1u << axis)) && !node.extractors[axis].active,
                      "Vulkan runtime axis is absent from this SNode");
        node.vulkan_runtime_axes = static_cast<uint8_t>(axes);
      })
      .def("get_snode_tree_id", &SNode::get_snode_tree_id)
      .def_readonly("offset", &SNode::index_offsets)
      .def("dense",
           (SNode & (SNode::*)(const std::vector<Axis> &,
                               const std::vector<int> &,
                               const DebugInfo &))(&SNode::dense),
           py::return_value_policy::reference)
      .def("pointer",
           (SNode & (SNode::*)(const std::vector<Axis> &,
                               const std::vector<int> &,
                               const DebugInfo &))(&SNode::pointer),
           py::return_value_policy::reference)
      // C-1 (2026-05): pointer + per-SNode pool capacity hint。后端在
      // SNodeTree finalize 时读取 vk_max_active_hint 决议池容量，绕过 worst-
      // case 与全局 fraction（详见 SNode_Vulkan_规划.md §11.1）。
      .def(
          "pointer_with_hint",
          [](SNode &self, const std::vector<Axis> &axes,
             const std::vector<int> &sizes, int64_t vk_max_active,
             const DebugInfo &dbg_info) -> SNode & {
            SNode &child = self.pointer(axes, sizes, dbg_info);
            child.vk_max_active_hint = vk_max_active;
            return child;
          },
          py::return_value_policy::reference)
      .def("hash",
           (SNode & (SNode::*)(const std::vector<Axis> &,
                               const std::vector<int> &,
                               const DebugInfo &))(&SNode::hash),
           py::return_value_policy::reference)
      .def(
          "hash_with_capacity",
          [](SNode &self, const std::vector<Axis> &axes,
             const std::vector<int> &sizes, int64_t table_capacity,
             const DebugInfo &dbg_info) -> SNode & {
            SNode &child = self.hash(axes, sizes, dbg_info);
            child.vk_max_active_hint = table_capacity;
            return child;
          },
          py::return_value_policy::reference)
      .def(
          "hash_with_capacity_and_active_hint",
          [](SNode &self, const std::vector<Axis> &axes,
             const std::vector<int> &sizes, int64_t table_capacity,
             int64_t expected_active, const DebugInfo &dbg_info) -> SNode & {
            SNode &child = self.hash(axes, sizes, dbg_info);
            child.vk_max_active_hint = table_capacity;
            child.hash_expected_active_hint = expected_active;
            return child;
          },
          py::return_value_policy::reference)
      .def("dynamic", &SNode::dynamic, py::return_value_policy::reference)
      .def("bitmasked",
           (SNode & (SNode::*)(const std::vector<Axis> &,
                               const std::vector<int> &,
                               const DebugInfo &))(&SNode::bitmasked),
           py::return_value_policy::reference)
      .def("bit_struct", &SNode::bit_struct, py::return_value_policy::reference)
      .def("quant_array", &SNode::quant_array,
           py::return_value_policy::reference)
      .def("place", &SNode::place)
      .def("data_type", [](SNode *snode) { return snode->dt; })
      .def("name", [](SNode *snode) { return snode->name; })
      .def("get_num_ch",
           [](SNode *snode) -> int { return (int)snode->ch.size(); })
      .def(
          "get_ch",
          [](SNode *snode, int i) -> SNode * { return snode->ch[i].get(); },
          py::return_value_policy::reference)
      .def("lazy_grad", &SNode::lazy_grad)
      .def("lazy_dual", &SNode::lazy_dual)
      .def("allocate_adjoint_checkbit", &SNode::allocate_adjoint_checkbit)
      .def("read_int", &SNode::read_int)
      .def("read_uint", &SNode::read_uint)
      .def("read_float", &SNode::read_float)
      .def("has_adjoint", &SNode::has_adjoint)
      .def("has_adjoint_checkbit", &SNode::has_adjoint_checkbit)
      .def("get_snode_grad_type", &SNode::get_snode_grad_type)
      .def("has_dual", &SNode::has_dual)
      .def("is_primal", &SNode::is_primal)
      .def("is_place", &SNode::is_place)
      .def("get_expr", &SNode::get_expr)
      .def("write_int", &SNode::write_int)
      .def("write_uint", &SNode::write_uint)
      .def("write_float", &SNode::write_float)
      .def("get_shape_along_axis", &SNode::shape_along_axis)
      .def("get_physical_index_position",
           [](SNode *snode) {
             return std::vector<int>(
                 snode->physical_index_position,
                 snode->physical_index_position + taichi_max_num_indices);
           })
      .def("num_active_indices",
           [](SNode *snode) { return snode->num_active_indices; })
      .def("get_local_dense_axes", [](SNode *snode) {
        std::vector<int> axes;
        if (snode->type == SNodeType::dense) {
          for (int axis = 0; axis < taichi_max_num_indices; ++axis)
            if (snode->extractors[axis].active)
              axes.push_back(axis);
        }
        return axes;
      })
      .def_readonly("cell_size_bytes", &SNode::cell_size_bytes)
      .def_readonly("offset_bytes_in_parent_cell",
                    &SNode::offset_bytes_in_parent_cell);

  py::class_<SNodeTree>(m, "SNodeTree")
      .def("id", &SNodeTree::id)
      .def("generation", &SNodeTree::generation)
      .def("root", [](SNodeTree &tree) { return tree.root(); },
           py::return_value_policy::reference_internal)
      .def(
          "destroy_snode_tree",
          [](SNodeTree *snode_tree, Program *program) {
            program->destroy_snode_tree(snode_tree);
          },
          py::arg("program"), py::call_guard<py::gil_scoped_release>());

  py::class_<DeviceAllocation>(m, "DeviceAllocation")
      .def(py::init([](uint64_t device, uint64_t alloc_id) -> DeviceAllocation {
             DeviceAllocation alloc;
             alloc.device = (Device *)device;
             alloc.alloc_id = (DeviceAllocationId)alloc_id;
             return alloc;
           }),
           py::arg("device"), py::arg("alloc_id"))
      .def_readonly("device", &DeviceAllocation::device)
      .def_readonly("alloc_id", &DeviceAllocation::alloc_id);

  py::class_<Ndarray>(m, "Ndarray")
      .def("device_allocation_ptr", &Ndarray::get_device_allocation_ptr_as_int)
      .def("device_allocation", &Ndarray::get_device_allocation)
      .def("element_size", &Ndarray::get_element_size)
      .def("nelement", &Ndarray::get_nelement)
      .def("read_int", &Ndarray::read_int)
      .def("read_uint", &Ndarray::read_uint)
      .def("read_float", &Ndarray::read_float)
      .def("write_int", &Ndarray::write_int)
      .def("write_uint", &Ndarray::write_uint)
      .def("write_float", &Ndarray::write_float)
      .def("_write_element",
           [](const Ndarray &array, const std::vector<int> &indices,
              const py::array &value) {
             if (!(value.flags() & py::array::c_style))
               throw py::value_error("Expected a contiguous packed element");
             array.write_element(indices, value.data(), value.nbytes());
           })
      .def("total_shape", &Ndarray::total_shape)
      .def("element_shape", &Ndarray::get_element_shape)
      .def("element_data_type", &Ndarray::get_element_data_type)
      .def_readonly("dtype", &Ndarray::dtype)
      .def_readonly("shape", &Ndarray::shape);

  export_storage_view(m);

  py::class_<ArgPack>(m, "ArgPack")
      .def("device_allocation_ptr", &ArgPack::get_device_allocation_ptr_as_int)
      .def("device_allocation", &ArgPack::get_device_allocation)
      .def("nelement", &ArgPack::get_nelement)
      .def("data_type", &ArgPack::get_data_type)
      .def("set_arg_float", &ArgPack::set_arg_float)
      .def("set_arg_int", &ArgPack::set_arg_int)
      .def("set_arg_uint", &ArgPack::set_arg_uint)
      .def("set_arg_nested_argpack", &ArgPack::set_arg_nested_argpack)
      .def_readonly("dtype", &ArgPack::dtype);

  py::enum_<BufferFormat>(m, "Format")
#define PER_BUFFER_FORMAT(x) .value(#x, BufferFormat::x)
#include "taichi/inc/rhi_constants.inc.h"
#undef PER_EXTENSION
      ;

  py::enum_<ImageFilter>(m, "ImageFilter")
      .value("nearest", ImageFilter::nearest)
      .value("linear", ImageFilter::linear);

  py::enum_<ImageAddressMode>(m, "ImageAddressMode")
      .value("repeat", ImageAddressMode::repeat)
      .value("mirrored_repeat", ImageAddressMode::mirrored_repeat)
      .value("clamp_to_edge", ImageAddressMode::clamp_to_edge);

  py::class_<ImageSamplerConfig>(m, "ImageSamplerConfig")
      .def(py::init<>())
      .def_readwrite("min_filter", &ImageSamplerConfig::min_filter)
      .def_readwrite("mag_filter", &ImageSamplerConfig::mag_filter)
      .def_readwrite("address_mode_u", &ImageSamplerConfig::address_mode_u)
      .def_readwrite("address_mode_v", &ImageSamplerConfig::address_mode_v)
      .def_readwrite("address_mode_w", &ImageSamplerConfig::address_mode_w)
      .def_readwrite("mip_filter", &ImageSamplerConfig::mip_filter)
      .def_readwrite("lod_bias", &ImageSamplerConfig::lod_bias)
      .def_readwrite("min_lod", &ImageSamplerConfig::min_lod)
      .def_readwrite("max_lod", &ImageSamplerConfig::max_lod)
      .def_readwrite("max_anisotropy", &ImageSamplerConfig::max_anisotropy)
      .def_readwrite("compare_op", &ImageSamplerConfig::compare_op)
      .def_readwrite("reduction_mode", &ImageSamplerConfig::reduction_mode);

  py::class_<Texture>(m, "Texture")
      .def("device_allocation_ptr", &Texture::get_device_allocation_ptr_as_int)
      .def("from_ndarray", &Texture::from_ndarray)
      .def("from_ndarray_level", &Texture::from_ndarray_level)
      .def("_has_complete_cuda_uploads", &Texture::has_complete_cuda_uploads)
      .def("_validate_cuda_rw_texture", [](const Texture &image) {
        image.cuda_surface_object_address();
      })
      .def("_has_uploaded_prefix", &Texture::has_uploaded_prefix)
      .def("_upload_generated_mips", &Texture::upload_generated_mips)
      .def("from_snode", &Texture::from_snode);

  py::class_<TextureCollection>(m, "TextureCollection")
      .def(py::init<const std::vector<Texture *> &>())
      .def("owning_program", &TextureCollection::owning_program,
           py::return_value_policy::reference)
      .def("num_dimensions", &TextureCollection::num_dimensions)
      .def("capacity", &TextureCollection::capacity)
      .def("snapshot_id", &TextureCollection::snapshot_id);
}

}  // namespace taichi::lang_bindings
