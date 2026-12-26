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
#if defined(TI_WITH_CUDA)
#include "taichi/rhi/cuda/cuda_context.h"
#include "taichi/runtime/cuda/cuda_artifact_provider.h"
#include "taichi/runtime/cuda/cuda_compileiq_protocol.h"
#include "taichi/runtime/cuda/graph_binding_frame.h"
#include "taichi/runtime/cuda/graph_memory_pool.h"
#include "taichi/runtime/cuda/kernel_launcher.h"
#endif
#if defined(TI_WITH_VULKAN)
#include "taichi/codegen/spirv/compiled_kernel_data.h"
#include "taichi/rhi/vulkan/vulkan_device.h"
#include "taichi/rhi/vulkan/vulkan_pipeline_diagnostics.h"
#endif
#include "taichi/python/lang/export_lang_bindings.h"

namespace taichi::lang_bindings {
using namespace taichi::lang;

void bind_program_graphics(ProgramBinding &program) {
  auto parse_graphics_color_targets = [](const py::sequence &raw) {
    std::vector<BlendingParams> targets;
    for (const auto item_handle : raw) {
      const auto item = py::cast<py::tuple>(item_handle);
      TI_ERROR_IF(item.size() != 2 && item.size() != 8,
                  "Color target requires enable, mask and optional RGB/alpha blend functions");
      BlendingParams target;
      target.enable = py::cast<bool>(item[0]);
      target.write_mask = py::cast<std::uint32_t>(item[1]);
      TI_ERROR_IF(target.write_mask > 15, "Invalid graphics color write mask");
      if (item.size() == 8) {
        auto factor = [](const py::handle &value) {
          const auto raw = py::cast<std::uint32_t>(value);
          TI_ERROR_IF(raw > static_cast<std::uint32_t>(BlendFactor::one_minus_dst_alpha),
                      "Invalid graphics blend factor");
          return static_cast<BlendFactor>(raw);
        };
        auto op = [](const py::handle &value) {
          const auto raw = py::cast<std::uint32_t>(value);
          TI_ERROR_IF(raw > static_cast<std::uint32_t>(BlendOp::max),
                      "Invalid graphics blend operation");
          return static_cast<BlendOp>(raw);
        };
        target.color = {op(item[4]), factor(item[2]), factor(item[3])};
        target.alpha = {op(item[7]), factor(item[5]), factor(item[6])};
      }
      targets.push_back(target);
    }
    return targets;
  };
  auto parse_graphics_colors = [](const py::sequence &raw,
                                  std::vector<std::optional<uint32_t>> &mips) {
    std::vector<VulkanGraphicsColorAttachment> colors;
    for (const auto item_handle : raw) {
      const auto item = py::cast<py::tuple>(item_handle);
      TI_ERROR_IF(item.size() != 3 && item.size() != 4,
                  "Color attachment requires texture, load operation, clear values and optional mip level");
      mips.push_back(item.size() == 4 ? py::cast<std::optional<uint32_t>>(item[3]) : std::nullopt);
      VulkanGraphicsColorAttachment color;
      color.texture = py::cast<Texture *>(item[0]);
      color.clear = py::cast<bool>(item[1]);
      TI_ERROR_IF(!color.texture, "Color attachment texture is null");
      const auto values = py::cast<py::tuple>(item[2]);
      TI_ERROR_IF(values.size() != 4, "Color clear requires four values");
      const auto format = color.texture->get_buffer_format();
      const auto [type, channels] = buffer_format2type_channels(format);
      for (std::size_t i = 0; i < 4; ++i) {
        if (is_float_sampled_texture_format(format)) {
          const float value = py::cast<float>(values[i]);
          TI_ERROR_IF(!std::isfinite(value), "Floating color clear must be finite float32");
          std::memcpy(&color.clear_bits[i], &value, sizeof(value));
        } else {
          TI_ERROR_IF(!py::isinstance<py::int_>(values[i]), "Integer texture clear requires integer values");
          const std::int64_t value = py::cast<std::int64_t>(values[i]);
          const auto bits = data_type_size(type) * 8;
          const std::int64_t low = is_signed(type) ? -(std::int64_t(1) << (bits - 1)) : 0;
          const std::int64_t high = (std::int64_t(1) << (bits - (is_signed(type) ? 1 : 0))) - 1;
          TI_ERROR_IF(value < low || value > high, "Integer clear is outside the texture component range");
          color.clear_bits[i] = static_cast<std::uint32_t>(value);
        }
      }
      colors.push_back(color);
    }
    return colors;
  };
  auto parse_vulkan_graphics_draws = [](const py::sequence &raw_draws) {
  std::vector<VulkanGraphicsDrawCommand> commands;
  commands.reserve(raw_draws.size());
  for (const py::handle raw : raw_draws) {
    const py::tuple item = py::cast<py::tuple>(raw);
    const bool mesh = item.size() == 8 || item.size() == 9;
    const bool indirect = item.size() == 15 || item.size() == 16;
    TI_ERROR_IF(item.size() != 13 && item.size() != 14 && !indirect && !mesh,
                "Vulkan graphics pass draws require either the "
                "13-field direct, 15-field indirect, or 8-field "
                "mesh ABI.");
    VulkanGraphicsDrawCommand command;
    command.pipeline_handle = py::cast<std::uint64_t>(item[0]);
    const py::sequence raw_vertex_buffers =
        py::cast<py::sequence>(item[1]);
    command.vertex_buffers.reserve(raw_vertex_buffers.size());
    for (const py::handle raw_vertex : raw_vertex_buffers) {
      const py::tuple vertex = py::cast<py::tuple>(raw_vertex);
      TI_ERROR_IF(
          vertex.size() != 2,
          "Vulkan graphics vertex-buffer bindings require binding "
          "and ndarray fields.");
      command.vertex_buffers.emplace_back(
          py::cast<std::uint32_t>(vertex[0]),
          py::cast<Ndarray *>(vertex[1]));
    }
    command.index_buffer = py::cast<Ndarray *>(item[2]);
    const py::sequence raw_shader_buffers =
        py::cast<py::sequence>(item[3]);
    command.shader_buffers.reserve(raw_shader_buffers.size());
    for (const py::handle raw_shader : raw_shader_buffers) {
      const py::tuple shader = py::cast<py::tuple>(raw_shader);
      TI_ERROR_IF(
          shader.size() != 4 && shader.size() != 5,
          "Vulkan graphics shader-buffer bindings require either "
          "the scalar or fixed-array descriptor ABI.");
      VulkanGraphicsShaderBufferBinding shader_binding;
      shader_binding.set_index =
          py::cast<std::uint32_t>(shader[0]);
      shader_binding.binding =
          py::cast<std::uint32_t>(shader[1]);
      shader_binding.storage = py::cast<bool>(shader[3]);
      if (shader.size() == 5) {
        TI_ERROR_IF(!py::cast<bool>(shader[4]),
                    "Vulkan graphics fixed-array descriptor ABI "
                    "requires its array marker.");
        const py::sequence elements =
            py::cast<py::sequence>(shader[2]);
        shader_binding.array_elements.reserve(elements.size());
        for (const py::handle element : elements) {
          shader_binding.array_elements.push_back(
              py::cast<Ndarray *>(element));
        }
      } else {
        shader_binding.array = py::cast<Ndarray *>(shader[2]);
      }
      command.shader_buffers.push_back(
          std::move(shader_binding));
    }
    if (mesh) {
      TI_ERROR_IF(!py::cast<bool>(item[7]),
                  "Vulkan graphics mesh ABI requires its mesh "
                  "marker.");
      command.mesh = VulkanGraphicsMeshDrawInfo{
          py::cast<std::uint32_t>(item[4]),
          py::cast<std::uint32_t>(item[5]),
          py::cast<std::uint32_t>(item[6])};
    } else if (indirect) {
      VulkanGraphicsIndirectInfo indirect_info;
      indirect_info.command_buffer = py::cast<Ndarray *>(item[4]);
      indirect_info.count_buffer = py::cast<Ndarray *>(item[5]);
      indirect_info.command_offset =
          py::cast<std::uint32_t>(item[6]);
      indirect_info.count_offset =
          py::cast<std::uint32_t>(item[7]);
      indirect_info.max_draw_count =
          py::cast<std::uint32_t>(item[8]);
      indirect_info.stride = py::cast<std::uint32_t>(item[9]);
      indirect_info.vertex_record_limit =
          py::cast<std::uint32_t>(item[10]);
      indirect_info.instance_record_limit =
          py::cast<std::uint32_t>(item[11]);
      indirect_info.index_element_limit =
          py::cast<std::uint32_t>(item[12]);
      indirect_info.first_instance_may_be_nonzero =
          py::cast<bool>(item[13]);
      command.draw.indexed = py::cast<bool>(item[14]);
      command.indirect = indirect_info;
    } else {
      command.draw.element_count =
          py::cast<std::uint32_t>(item[4]);
      command.draw.instance_count =
          py::cast<std::uint32_t>(item[5]);
      command.draw.first_vertex =
          py::cast<std::uint32_t>(item[6]);
      command.draw.first_index =
          py::cast<std::uint32_t>(item[7]);
      command.draw.first_instance =
          py::cast<std::uint32_t>(item[8]);
      command.draw.vertex_offset =
          py::cast<std::int32_t>(item[9]);
      command.draw.index_min =
          py::cast<std::uint32_t>(item[10]);
      command.draw.index_max =
          py::cast<std::uint32_t>(item[11]);
      command.draw.indexed = py::cast<bool>(item[12]);
    }
    const std::size_t payload_size = mesh ? 8 : (indirect ? 15 : 13);
    if (item.size() == payload_size + 1) {
      py::object images = py::reinterpret_borrow<py::object>(item[payload_size]);
      if (py::isinstance<py::dict>(images)) {
        const auto descriptors = py::cast<py::dict>(images);
        for (const auto entry : descriptors) {
          const auto key = py::cast<std::string>(entry.first);
          TI_ERROR_IF(key != "images" && key != "acceleration_structures",
                      "Unknown graphics descriptor category: {}", key);
        }
        images = descriptors["images"];
        for (const auto raw_as : py::cast<py::sequence>(descriptors["acceleration_structures"])) {
          const auto as = py::cast<py::tuple>(raw_as);
          TI_ERROR_IF(as.size() != 3,
                      "Graphics AS binding requires set, binding and TLAS handle");
          command.shader_acceleration_structures.push_back(
              {py::cast<std::uint32_t>(as[0]), py::cast<std::uint32_t>(as[1]),
               py::cast<std::uint64_t>(as[2])});
        }
      }
      for (const py::handle raw_image : py::cast<py::sequence>(images)) {
        const auto image = py::cast<py::tuple>(raw_image);
        TI_ERROR_IF(image.size() != 3,
                    "Graphics sampled-image binding requires set, binding and Texture");
        command.shader_images.push_back({py::cast<std::uint32_t>(image[0]),
                                         py::cast<std::uint32_t>(image[1]),
                                         py::cast<Texture *>(image[2])});
      }
    }
    commands.push_back(std::move(command));
  }
  return commands;
  };

  program
      .def("vulkan_graphics_pipeline_available",
           &Program::vulkan_graphics_pipeline_available)
      .def("vulkan_graphics_indirect_capabilities",
           &Program::vulkan_graphics_indirect_capabilities)
      .def("vulkan_bindless_buffer_capabilities",
           &Program::vulkan_bindless_buffer_capabilities)
      .def("vulkan_mesh_shader_capabilities",
           &Program::vulkan_mesh_shader_capabilities)
      .def(
          "_create_vulkan_graphics_pipeline",
          [parse_graphics_color_targets](Program *program, py::bytes vertex_bytes,
             py::bytes fragment_bytes, const py::sequence &raw_bindings,
             const py::sequence &raw_attributes, int topology,
             int polygon_mode, bool front_face_cull, bool back_face_cull,
             bool depth_test, bool depth_write, bool blending,
             const std::string &name, int depth_compare,
             float depth_bias_constant, float depth_bias_slope,
             const py::sequence &raw_color_targets) {
            auto decode_spirv = [](py::bytes value, const char *stage) {
              const std::string bytes = py::cast<std::string>(value);
              TI_ERROR_IF(bytes.empty() ||
                              bytes.size() % sizeof(std::uint32_t) != 0,
                          "Vulkan graphics {} SPIR-V must be nonempty and "
                          "four-byte aligned.",
                          stage);
              std::vector<std::uint32_t> words(
                  bytes.size() / sizeof(std::uint32_t));
              std::memcpy(words.data(), bytes.data(), bytes.size());
              return words;
            };
            std::vector<VulkanGraphicsVertexBinding> bindings;
            bindings.reserve(raw_bindings.size());
            for (const py::handle raw : raw_bindings) {
              const py::tuple item = py::cast<py::tuple>(raw);
              TI_ERROR_IF(item.size() != 3,
                          "Vulkan graphics vertex bindings require binding, "
                          "stride, and instance fields.");
              bindings.push_back({py::cast<std::uint32_t>(item[0]),
                                  py::cast<std::size_t>(item[1]),
                                  py::cast<bool>(item[2])});
            }
            std::vector<VulkanGraphicsVertexAttribute> attributes;
            attributes.reserve(raw_attributes.size());
            for (const py::handle raw : raw_attributes) {
              const py::tuple item = py::cast<py::tuple>(raw);
              TI_ERROR_IF(item.size() != 4,
                          "Vulkan graphics vertex attributes require "
                          "location, binding, format, and offset fields.");
              attributes.push_back(
                  {py::cast<std::uint32_t>(item[0]),
                   py::cast<std::uint32_t>(item[1]),
                   py::cast<BufferFormat>(item[2]),
                   py::cast<std::uint32_t>(item[3])});
            }
            auto vertex_spirv = decode_spirv(vertex_bytes, "vertex");
            auto fragment_spirv = decode_spirv(fragment_bytes, "fragment");
            auto color_targets = parse_graphics_color_targets(raw_color_targets);
            py::gil_scoped_release release;
            return program->create_vulkan_graphics_pipeline(
                vertex_spirv, fragment_spirv, bindings, attributes, topology,
                polygon_mode, front_face_cull, back_face_cull, depth_test,
                depth_write, blending, name,
                {static_cast<DepthCompareOp>(depth_compare),
                 depth_bias_constant, depth_bias_slope}, color_targets);
          },
          py::arg("vertex_spirv"), py::arg("fragment_spirv"),
          py::arg("vertex_bindings"), py::arg("vertex_attributes"),
          py::arg("topology"), py::arg("polygon_mode"),
          py::arg("front_face_cull"), py::arg("back_face_cull"),
          py::arg("depth_test"), py::arg("depth_write"),
          py::arg("blending"), py::arg("name"),
          py::arg("depth_compare") = 6, py::arg("depth_bias_constant") = 0.0f,
          py::arg("depth_bias_slope") = 0.0f, py::arg("color_targets") = py::tuple())
      .def(
          "_create_vulkan_mesh_pipeline",
          [parse_graphics_color_targets](Program *program, py::bytes task_bytes, py::bytes mesh_bytes,
             py::bytes fragment_bytes, int topology, int polygon_mode,
             bool front_face_cull, bool back_face_cull, bool depth_test,
             bool depth_write, bool blending, const std::string &name,
             int depth_compare, float depth_bias_constant, float depth_bias_slope,
             const py::sequence &raw_color_targets) {
            auto decode_spirv = [](py::bytes value, const char *stage,
                                   bool optional) {
              const std::string bytes = py::cast<std::string>(value);
              TI_ERROR_IF((!optional && bytes.empty()) ||
                              bytes.size() % sizeof(std::uint32_t) != 0,
                          "Vulkan mesh pipeline {} SPIR-V must be {}and "
                          "four-byte aligned.",
                          stage, optional ? "optional " : "nonempty ");
              std::vector<std::uint32_t> words(
                  bytes.size() / sizeof(std::uint32_t));
              if (!bytes.empty()) {
                std::memcpy(words.data(), bytes.data(), bytes.size());
              }
              return words;
            };
            auto task_spirv = decode_spirv(task_bytes, "task", true);
            auto mesh_spirv = decode_spirv(mesh_bytes, "mesh", false);
            auto fragment_spirv =
                decode_spirv(fragment_bytes, "fragment", false);
            auto color_targets = parse_graphics_color_targets(raw_color_targets);
            py::gil_scoped_release release;
            return program->create_vulkan_mesh_pipeline(
                task_spirv, mesh_spirv, fragment_spirv, topology,
                polygon_mode, front_face_cull, back_face_cull, depth_test,
                depth_write, blending, name,
                {static_cast<DepthCompareOp>(depth_compare),
                 depth_bias_constant, depth_bias_slope}, color_targets);
          },
          py::arg("task_spirv"), py::arg("mesh_spirv"),
          py::arg("fragment_spirv"), py::arg("topology"),
          py::arg("polygon_mode"), py::arg("front_face_cull"),
          py::arg("back_face_cull"), py::arg("depth_test"),
          py::arg("depth_write"), py::arg("blending"), py::arg("name"),
          py::arg("depth_compare") = 6, py::arg("depth_bias_constant") = 0.0f,
          py::arg("depth_bias_slope") = 0.0f, py::arg("color_targets") = py::tuple())
      .def(
          "_vulkan_graphics_draw",
          [](Program *program, std::uint64_t handle, Texture *color,
             Texture *depth, const py::sequence &raw_vertex_buffers,
             Ndarray *index_buffer, std::uint32_t element_count,
             std::uint32_t instance_count, std::uint32_t first_vertex,
             std::uint32_t first_index, std::uint32_t first_instance,
             std::int32_t vertex_offset, std::uint32_t index_min,
             std::uint32_t index_max,
             bool indexed, const std::array<float, 4> &clear_color,
             const std::array<std::uint32_t, 4> &viewport, float clear_depth) {
            std::vector<std::pair<std::uint32_t, Ndarray *>> vertex_buffers;
            vertex_buffers.reserve(raw_vertex_buffers.size());
            for (const py::handle raw : raw_vertex_buffers) {
              const py::tuple item = py::cast<py::tuple>(raw);
              TI_ERROR_IF(item.size() != 2,
                          "Vulkan graphics vertex-buffer bindings require "
                          "binding and ndarray fields.");
              vertex_buffers.emplace_back(
                  py::cast<std::uint32_t>(item[0]),
                  py::cast<Ndarray *>(item[1]));
            }
            VulkanGraphicsDrawInfo draw;
            draw.element_count = element_count;
            draw.instance_count = instance_count;
            draw.first_vertex = first_vertex;
            draw.first_index = first_index;
            draw.first_instance = first_instance;
            draw.vertex_offset = vertex_offset;
            draw.index_min = index_min;
            draw.index_max = index_max;
            draw.indexed = indexed;
            draw.clear_color = clear_color;
            draw.clear_depth = clear_depth;
            draw.viewport = viewport;
            try {
              py::gil_scoped_release release;
              const auto result = program->vulkan_graphics_draw(
                  handle, color, depth, vertex_buffers, index_buffer, draw);
              program->record_runtime_submission_stat(
                  RuntimeSubmissionKind::kNative);
              return result;
            } catch (...) {
              program->record_runtime_submission_failure();
              throw;
            }
          },
          py::arg("handle"), py::arg("color"), py::arg("depth"),
          py::arg("vertex_buffers"), py::arg("index_buffer"),
          py::arg("element_count"), py::arg("instance_count"),
          py::arg("first_vertex"), py::arg("first_index"),
          py::arg("first_instance"), py::arg("vertex_offset"),
          py::arg("index_min"), py::arg("index_max"), py::arg("indexed"),
          py::arg("clear_color"), py::arg("viewport"), py::arg("clear_depth") = 0.0f)
      .def(
          "_vulkan_graphics_pass",
          [parse_vulkan_graphics_draws](Program *program, Texture *color, Texture *depth,
             const py::sequence &raw_draws, bool color_clear,
             bool depth_clear, const std::array<float, 4> &clear_color,
             const std::array<std::uint32_t, 4> &viewport, bool retained_replay,
             float clear_depth) {
            auto commands = parse_vulkan_graphics_draws(raw_draws);
            VulkanGraphicsPassInfo pass;
            pass.color_clear = color_clear;
            pass.depth_clear = depth_clear;
            pass.clear_depth = clear_depth;
            pass.retained_replay = retained_replay;
            pass.clear_color = clear_color;
            pass.viewport = viewport;
            py::gil_scoped_release release;
            try {
              const auto result = program->vulkan_graphics_pass(color, depth, commands, pass);
              program->record_runtime_submission_stat(RuntimeSubmissionKind::kNative);
              return result;
            } catch (...) {
              program->record_runtime_submission_failure();
              throw;
            }
          },
          py::arg("color"), py::arg("depth"), py::arg("draws"),
          py::arg("color_clear"), py::arg("depth_clear"),
          py::arg("clear_color"), py::arg("viewport"),
          py::arg("retained_replay") = false, py::arg("clear_depth") = 0.0f)
      .def(
          "_prepare_vulkan_graphics_pass",
          [parse_vulkan_graphics_draws, parse_graphics_colors](Program *program, const py::sequence &raw_colors, Texture *depth,
             const py::sequence &raw_draws, bool depth_clear,
             const std::array<std::uint32_t, 4> &viewport, bool retained_replay,
             float clear_depth) {
            auto commands = parse_vulkan_graphics_draws(raw_draws);
            std::vector<std::optional<uint32_t>> mips;
            auto colors = parse_graphics_colors(raw_colors, mips);
            VulkanGraphicsPassInfo pass;
            pass.depth_clear = depth_clear;
            pass.clear_depth = clear_depth;
            pass.retained_replay = retained_replay;
            pass.viewport = viewport;
            py::gil_scoped_release release;
            return program->prepare_vulkan_graphics_pass(colors, depth, commands, pass, mips);
          },
          py::arg("colors"), py::arg("depth"), py::arg("draws"),
          py::arg("depth_clear"), py::arg("viewport"),
          py::arg("retained_replay") = false, py::arg("clear_depth") = 0.0f)
      .def("_vulkan_ray_program_available", &Program::vulkan_ray_program_available)
      .def("_create_vulkan_ray_program", &Program::create_vulkan_ray_program,
           py::call_guard<py::gil_scoped_release>())
      .def("_destroy_vulkan_ray_program", &Program::destroy_vulkan_ray_program,
           py::call_guard<py::gil_scoped_release>())
      .def("_prepare_vulkan_ray_launch", &Program::prepare_vulkan_ray_launch,
           py::call_guard<py::gil_scoped_release>())
      .def("_initialize_vulkan_ray_launch", &Program::initialize_vulkan_ray_launch,
           py::call_guard<py::gil_scoped_release>())
      .def("_execute_vulkan_ray_launch", &Program::execute_vulkan_ray_launch,
           py::call_guard<py::gil_scoped_release>())
      .def("_close_vulkan_ray_launch", &Program::close_vulkan_ray_launch,
           py::call_guard<py::gil_scoped_release>())
      .def("_vulkan_ray_launch_info", &Program::vulkan_ray_launch_info)
      .def("_vulkan_ray_program_graph_command", &Program::vulkan_ray_program_graph_command,
           py::call_guard<py::gil_scoped_release>())
      .def("_vulkan_graphics_graph_command", &Program::vulkan_graphics_graph_command,
           py::call_guard<py::gil_scoped_release>())
      .def("_execute_vulkan_graphics_pass",
           [](Program *program, const std::shared_ptr<PreparedVulkanGraphicsPass> &packet) {
             py::gil_scoped_release release;
             try {
               const auto result = program->execute_vulkan_graphics_pass(packet);
               program->record_runtime_submission_stat(RuntimeSubmissionKind::kNative);
               return result;
             } catch (...) {
               program->record_runtime_submission_failure();
               throw;
             }
           }, py::arg("packet"))
      .def("_destroy_vulkan_graphics_pipeline",
           &Program::destroy_vulkan_graphics_pipeline, py::arg("handle"),
           py::call_guard<py::gil_scoped_release>());
}

}  // namespace taichi::lang_bindings
