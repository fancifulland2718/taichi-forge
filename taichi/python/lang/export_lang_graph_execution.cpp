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
#include "taichi/aot/jit_graph_binding.h"
#include "taichi/rhi/cuda/cuda_capability.h"
#ifdef TI_WITH_VULKAN
#include "taichi/runtime/gfx/aot_module_builder_impl.h"
#endif

#if TI_WITH_LLVM
#include "taichi/runtime/llvm/llvm_aot_module_builder.h"
#include "taichi/runtime/llvm/unified_aot_module_builder.h"
#include "taichi/codegen/llvm/unified_kernel_reader.h"
#include "taichi/codegen/llvm/unified_bitcode.h"
#include "llvm/Config/llvm-config.h"
#endif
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
#include "taichi/python/lang/export_lang_metadata.h"

namespace taichi::lang_bindings {
using namespace taichi::lang;

void bind_graph_execution(py::module &m) {
  struct VulkanNestedGraphRequest {
    Ndarray *outer_predicate{nullptr};
    Ndarray *outer_counter{nullptr};
    Ndarray *outer_status{nullptr};
    std::vector<aot::CompiledGraphNestedInnerControl> inner_controls;
    std::size_t outer_condition_dispatch_count{0};
    std::int64_t outer_max_iterations{0};
    bool wait_for_result{true};
    aot::CompiledGraphNestedStructuredResult *result{nullptr};
  };

  struct CudaNestedGraphRequest {
    Ndarray *outer_predicate{nullptr};
    Ndarray *outer_counter{nullptr};
    Ndarray *outer_status{nullptr};
    std::vector<aot::CompiledGraphNestedInnerControl> inner_controls;
    std::size_t outer_condition_dispatch_count{0};
    std::int64_t outer_max_iterations{0};
    bool allow_device_update{true};
    aot::CompiledGraphNestedCudaRoute route{
        aot::CompiledGraphNestedCudaRoute::automatic};
  };

  auto make_nested_graph_controls = [](
                                        const py::sequence &predicates,
                                        const py::sequence &counters,
                                        const py::sequence &boundaries,
                                        const py::sequence &max_iterations,
                                        const py::sequence &statuses,
                                        const py::object &chunk_sizes) {
    const py::ssize_t count = py::len(predicates);
    TI_ERROR_IF(count == 0,
                "Nested Graph execution requires ordered inner regions");
    TI_ERROR_IF(py::len(counters) != count || py::len(boundaries) != count ||
                    py::len(max_iterations) != count ||
                    py::len(statuses) != count,
                "Nested Graph inner control sequences must have equal "
                "lengths");
    py::sequence chunks;
    if (!chunk_sizes.is_none()) {
      chunks = chunk_sizes.cast<py::sequence>();
      TI_ERROR_IF(py::len(chunks) != count,
                  "Nested Graph inner chunk sizes must match the number of "
                  "inner regions");
    }
    std::vector<aot::CompiledGraphNestedInnerControl> controls;
    controls.reserve(static_cast<std::size_t>(count));
    for (py::ssize_t i = 0; i < count; ++i) {
      auto boundary = boundaries[i].cast<py::sequence>();
      TI_ERROR_IF(py::len(boundary) != 3,
                  "Nested Graph inner boundaries must contain condition, "
                  "body and end dispatch indices");
      Ndarray *status = nullptr;
      if (!statuses[i].is_none()) {
        status = &statuses[i].cast<Ndarray &>();
      }
      controls.push_back(
          {&predicates[i].cast<Ndarray &>(),
           &counters[i].cast<Ndarray &>(), status,
           boundary[0].cast<std::size_t>(),
           boundary[1].cast<std::size_t>(),
           boundary[2].cast<std::size_t>(),
           max_iterations[i].cast<std::int64_t>(),
           chunk_sizes.is_none() ? 1 : chunks[i].cast<std::int64_t>()});
    }
    return controls;
  };

  auto encode_nested_graph_result = [](
                                        const aot::CompiledGraphNestedStructuredResult &result,
                                        bool wait_for_result) {
    py::dict encoded;
    encoded["submitted"] = wait_for_result ? result.submitted : true;
    encoded["inner_region_count"] = result.inner_region_count;
    encoded["outer_logical_iterations"] = result.outer_logical_iterations;
    encoded["outer_encoded_iterations"] = result.outer_encoded_iterations;
    encoded["outer_initial_predicate"] = result.outer_initial_predicate;
    encoded["outer_final_predicate"] = result.outer_final_predicate;
    encoded["outer_initial_counter"] = result.outer_initial_counter;
    encoded["outer_final_counter"] = result.outer_final_counter;
    encoded["outer_initial_status"] = result.outer_initial_status;
    encoded["outer_final_status"] = result.outer_final_status;
    encoded["inner_logical_iterations"] = result.inner_logical_iterations;
    encoded["inner_encoded_iterations"] = result.inner_encoded_iterations;
    encoded["inner_initial_counters"] = result.inner_initial_counters;
    encoded["inner_final_counters"] = result.inner_final_counters;
    encoded["inner_final_predicates"] = result.inner_final_predicates;
    encoded["inner_initial_statuses"] = result.inner_initial_statuses;
    encoded["inner_final_statuses"] = result.inner_final_statuses;
    encoded["indirect_dispatches"] = result.indirect_dispatches;
    encoded["controller_dispatches"] = result.controller_dispatches;
    encoded["controller_invocations"] = result.controller_invocations;
    encoded["zero_dispatches"] = result.zero_dispatches;
    encoded["control_bytes"] = result.control_bytes;
    encoded["observation_bytes"] = result.observation_bytes;
    return encoded;
  };

  auto with_graph_arguments = [](const aot::CompiledGraph *self,
                                 const py::dict &pyargs, auto &&action) {
        std::unordered_map<std::string, aot::IValue> args;
        auto scalar_arg = [](DataType expected_dtype, py::object pyarg) -> aot::IValue {
          auto type_id = expected_dtype->as<PrimitiveType>()->type;
          switch (type_id) {
#define PER_C_TYPE(type, ctype)                                           \
  case PrimitiveTypeID::type:                                             \
    return aot::IValue::create(py::cast<ctype>(pyarg)); \
    break;
#include "taichi/inc/data_type_with_c_type.inc.h"
#undef PER_C_TYPE
            default:
              TI_ERROR("Unsupported scalar type {}",
                       expected_dtype->to_string());
          }
        };

        std::vector<std::unique_ptr<char[]>> matrix_buffers;
        matrix_buffers.reserve(self->args.size());
        std::vector<Matrix> matrices;
        // Reserve to avoid changes in element addresses
        matrices.reserve(self->args.size());
        auto matrix_dimensions = [](const py::buffer_info &buffer_info) {
          TI_ERROR_IF(buffer_info.ndim < 1 || buffer_info.ndim > 2,
                      "Graph Matrix runtime arguments must have rank 1 or 2, "
                      "but got rank {}",
                      buffer_info.ndim);
          return std::array<uint32_t, 3>{
              static_cast<uint32_t>(buffer_info.ndim),
              static_cast<uint32_t>(buffer_info.shape[0]),
              buffer_info.ndim == 2
                  ? static_cast<uint32_t>(buffer_info.shape[1])
                  : 0};
        };
        auto convert = [&](auto &&self, const aot::Arg &arg,
                           py::object pyarg) -> aot::IValue {
          const auto &arg_name = arg.name;
          auto tag = arg.tag;
          if (tag == aot::ArgKind::kArgPack) {
            auto binding = pyarg.cast<py::tuple>();
            TI_ERROR_IF(binding.size() != 3 ||
                            binding[1].cast<DataType>() != arg.dtype(),
                        "Graph ArgPack {} value type does not match", arg_name);
            auto &pack = binding[0].cast<ArgPack &>();
            auto children = binding[2].cast<py::dict>();
            std::vector<aot::IValue> members;
            members.reserve(arg.members.size());
            std::size_t resources = 0;
            for (const auto &member : arg.members) {
              if (member.tag == aot::ArgKind::kScalar ||
                  member.tag == aot::ArgKind::kMatrix ||
                  member.tag == aot::ArgKind::kStruct) {
                members.push_back(aot::IValue::create(0));
              } else {
                TI_ERROR_IF(!children.contains(member.name.c_str()),
                            "Graph ArgPack {} is missing member {}", arg_name, member.name);
                members.push_back(self(self, member, children[member.name.c_str()]));
                ++resources;
              }
            }
            TI_ERROR_IF(children.size() != resources,
                        "Graph ArgPack {} has unexpected resource members", arg_name);
            return aot::IValue::argpack(pack, std::move(members));
          }
          if (tag == aot::ArgKind::kNdarray) {
            if (py::isinstance<py::tuple>(pyarg)) {
              auto runtime_pair = pyarg.template cast<py::tuple>();
              TI_ERROR_IF(runtime_pair.size() != 2 && runtime_pair.size() != 3,
                          "Graph ndarray runtime storage tuple must contain "
                          "the owner and argument");
              auto &runtime_argument =
                  runtime_pair[1]
                      .template cast<storage::RuntimeStorageArgument &>();
              if (py::isinstance<Ndarray>(runtime_pair[0])) {
                auto &val = runtime_pair[0].template cast<Ndarray &>();
                auto value = aot::IValue::create(val, runtime_argument);
                if (runtime_pair.size() == 3 && !runtime_pair[2].is_none())
                  value.gradient = &runtime_pair[2].template cast<Ndarray &>();
                return value;
              } else {
                TI_ERROR_IF(runtime_pair.size() != 2,
                            "Graph view gradients require an explicit qualified binding");
                // The first tuple item is a Python keepalive for a dense
                // Field/view. Its immutable descriptor is the complete C++
                // runtime value; no owning Ndarray is fabricated.
                return aot::IValue::create(runtime_argument);
              }
            } else {
              auto &val = pyarg.template cast<Ndarray &>();
              return aot::IValue::create(val);
            }
          } else if (tag == aot::ArgKind::kAccelerationStructure) {
            auto binding = pyarg.template cast<py::tuple>();
            TI_ERROR_IF(
                binding.size() != 2,
                "Graph acceleration structure requires its Program and handle");
            auto &owner = binding[0].template cast<Program &>();
            auto handle = binding[1].template cast<std::uint64_t>();
            return aot::IValue::acceleration_structure(owner, handle);
          } else if (tag == aot::ArgKind::kTextureCollection) {
            auto &val = pyarg.template cast<TextureCollection &>();
            return aot::IValue::create(val);
          } else if (tag == aot::ArgKind::kTexture ||
                     tag == aot::ArgKind::kRWTexture) {
            auto &val = pyarg.template cast<Texture &>();
            return aot::IValue::create(val);
          } else if (tag == aot::ArgKind::kScalar) {
            auto expected_dtype = arg.dtype();
            return scalar_arg(expected_dtype, pyarg);
          } else if (tag == aot::ArgKind::kMatrix) {
            auto type_id = arg.dtype()->template as<PrimitiveType>()->type;
            switch (type_id) {
              case PrimitiveTypeID::f16: {
                auto arr = pyarg.template cast<py::array_t<
                    float32, py::array::c_style | py::array::forcecast>>();
                py::buffer_info buffer_info = arr.request();
                auto length = buffer_info.size;
                auto ptr = reinterpret_cast<intptr_t>(buffer_info.ptr);
                auto dimensions = matrix_dimensions(buffer_info);
                auto byte_size = sizeof(uint16) * length;
                TI_ERROR_IF(byte_size > 128,
                            "Graph Matrix runtime argument {} uses {} bytes; "
                            "the limit is 128 bytes",
                            arg_name, byte_size);

                std::unique_ptr<char[]> data(new char[byte_size]);
                for (uint32_t i = 0; i < length; i++) {
                  uint16 half = fp16_ieee_from_fp32_value(
                      reinterpret_cast<float32 *>(ptr)[i]);
                  reinterpret_cast<uint16 *>(data.get())[i] = half;
                }
                matrix_buffers.emplace_back(std::move(data));

                matrices.emplace_back(Matrix(
                    length, arg.dtype(),
                    reinterpret_cast<intptr_t>(matrix_buffers.back().get()),
                    dimensions[0], dimensions[1], dimensions[2]));
                return aot::IValue::create(matrices.back());
                break;
              }
#define PER_C_TYPE(type, ctype)                                           \
  case PrimitiveTypeID::type: {                                           \
    auto arr = pyarg.template cast<py::array_t<                          \
        ctype, py::array::c_style | py::array::forcecast>>();            \
    py::buffer_info buffer_info = arr.request();                          \
    auto length = buffer_info.size;                                       \
    auto ptr = reinterpret_cast<intptr_t>(buffer_info.ptr);               \
    auto dimensions = matrix_dimensions(buffer_info);                     \
    auto byte_size = sizeof(ctype) * length;                              \
    TI_ERROR_IF(byte_size > 128,                                          \
                "Graph Matrix runtime argument {} uses {} bytes; the "    \
                "limit is 128 bytes",                                    \
                arg_name, byte_size);                                     \
                                                                           \
    std::unique_ptr<char[]> data(new char[byte_size]);                    \
    std::memcpy(data.get(), reinterpret_cast<char *>(ptr),                \
                byte_size);                                               \
    matrix_buffers.emplace_back(std::move(data));                         \
                                                                          \
    matrices.emplace_back(                                                \
        Matrix(length, arg.dtype(),                                       \
               reinterpret_cast<intptr_t>(matrix_buffers.back().get()),   \
               dimensions[0], dimensions[1], dimensions[2]));            \
    return aot::IValue::create(matrices.back());        \
    break;                                                                \
  }
#include "taichi/inc/data_type_with_c_type.inc.h"
#undef PER_C_TYPE
              default:
                TI_ERROR("Unsupported scalar type {}",
                         arg.dtype()->to_string());
            }
          } else {
            TI_NOT_IMPLEMENTED;
          }
        };
        for (const auto &[arg_name, arg] : self->args) {
          TI_ERROR_IF(!pyargs.contains(arg_name.c_str()), "Missing Graph argument {}", arg_name);
          args.emplace(arg_name, convert(convert, arg, pyargs[arg_name.c_str()]));
        }
        // Argument conversion above touches Python objects and must keep the
        // GIL. Once it is complete, graph execution is entirely native. In
        // particular, releasing the GIL here lets independent Python callers
        // reach CompiledGraphJITCache::run_mutex instead of being accidentally
        // serialized by Python. The cache owns the C++ transaction boundary;
        // Python objects passed in pyargs remain alive for this call.
        py::gil_scoped_release release;
        return action(args);
      };

  auto jit_run_graph =
      [with_graph_arguments](
          aot::CompiledGraph *self, const CompileConfig &compile_config,
          const py::dict &pyargs, aot::CompiledGraphJITCache *cache,
          Ndarray *bounded_predicate = nullptr, int bounded_max_iterations = 0,
          bool continue_while_nonzero = true,
          Ndarray *conditional_selector = nullptr,
          const std::vector<int> *branch_dispatch_counts = nullptr,
          int conditional_type = -1, int default_branch = -1,
          Ndarray *vulkan_predicate = nullptr,
          Ndarray *vulkan_counter = nullptr, Ndarray *vulkan_status = nullptr,
          std::size_t vulkan_initial_dispatch_count = 0,
          bool vulkan_execute_initial_dispatches = true,
          std::uint32_t vulkan_strategy = 0,
          aot::CompiledGraphStructuredResult *vulkan_result = nullptr,
          bool vulkan_wait_for_result = true,
          const std::vector<int> *vulkan_chunk_iterations = nullptr,
          const std::vector<std::uint32_t> *vulkan_chunk_strategies = nullptr,
          const VulkanNestedGraphRequest *vulkan_nested = nullptr,
          bool cuda_masked_control = false,
          const CudaNestedGraphRequest *cuda_nested = nullptr,
          bool cuda_concurrent_batch_lane = false) -> bool {
    return with_graph_arguments(self, pyargs, [&](const auto &args) -> bool {
      if (vulkan_nested != nullptr) {
        TI_ASSERT(cache != nullptr);
        auto result = self->jit_run_bounded_vulkan_nested_sequence_cached(
            compile_config, args, *cache, vulkan_nested->outer_predicate,
            vulkan_nested->outer_counter, vulkan_nested->outer_status,
            vulkan_nested->inner_controls,
            vulkan_nested->outer_condition_dispatch_count,
            vulkan_nested->outer_max_iterations,
            vulkan_nested->wait_for_result);
        if (vulkan_nested->result != nullptr) {
          *vulkan_nested->result = std::move(result);
          return vulkan_nested->result->submitted;
        }
        return result.submitted;
      }
      if (cuda_nested != nullptr) {
        TI_ASSERT(cache != nullptr);
        return self->jit_submit_bounded_cuda_nested_sequence_cached(
            compile_config, args, *cache, cuda_nested->outer_predicate,
            cuda_nested->outer_counter, cuda_nested->outer_status,
            cuda_nested->inner_controls,
            cuda_nested->outer_condition_dispatch_count,
            cuda_nested->outer_max_iterations,
            cuda_nested->route == aot::CompiledGraphNestedCudaRoute::automatic &&
                    !cuda_nested->allow_device_update
                ? aot::CompiledGraphNestedCudaRoute::masked
                : cuda_nested->route);
      }
      if (vulkan_chunk_iterations != nullptr) {
        TI_ASSERT(cache != nullptr);
        TI_ASSERT(vulkan_chunk_strategies != nullptr);
        return self->jit_submit_bounded_vulkan_compound_cached(
            compile_config, args, *cache, vulkan_predicate, vulkan_counter,
            vulkan_status, vulkan_initial_dispatch_count,
            *vulkan_chunk_iterations, *vulkan_chunk_strategies);
      }
      if (bounded_predicate != nullptr) {
        TI_ASSERT(cache != nullptr);
        return cuda_masked_control
                   ? self->jit_run_bounded_cuda_masked_cached(
                         compile_config, args, *cache, bounded_predicate,
                         bounded_max_iterations, continue_while_nonzero)
                   : self->jit_run_bounded_cuda_cached(
                         compile_config, args, *cache, bounded_predicate,
                         bounded_max_iterations, continue_while_nonzero);
      }
      if (conditional_selector != nullptr) {
        TI_ASSERT(cache != nullptr);
        TI_ASSERT(branch_dispatch_counts != nullptr);
        return cuda_masked_control
                   ? self->jit_run_conditional_cuda_masked_cached(
                         compile_config, args, *cache, conditional_selector,
                         *branch_dispatch_counts, conditional_type,
                         default_branch)
                   : self->jit_run_conditional_cuda_cached(
                         compile_config, args, *cache, conditional_selector,
                         *branch_dispatch_counts, conditional_type,
                         default_branch);
      }
      if (vulkan_predicate != nullptr) {
        TI_ASSERT(cache != nullptr);
        TI_ASSERT(vulkan_counter != nullptr);
        auto result = self->jit_run_bounded_vulkan_cached(
            compile_config, args, *cache, vulkan_predicate, vulkan_counter,
            vulkan_status, vulkan_initial_dispatch_count,
            bounded_max_iterations, vulkan_execute_initial_dispatches,
            vulkan_strategy, vulkan_wait_for_result);
        if (vulkan_result != nullptr) {
          *vulkan_result = result;
        }
        return result.submitted;
      }
      if (cache) {
        self->jit_run_cached(compile_config, args, *cache,
                             cuda_concurrent_batch_lane);
      } else {
        self->jit_run(compile_config, args);
      }
      return true;
    });
  };

#if defined(TI_WITH_VULKAN)
  py::class_<gfx::ExternalGraphCommand, std::shared_ptr<gfx::ExternalGraphCommand>>(
      m, "_GfxExternalGraphCommand");
  py::class_<gfx::FixedGraphRecording, std::shared_ptr<gfx::FixedGraphRecording>>(
      m, "_VulkanFixedGraphRecording", py::release_gil_before_calling_cpp_dtor())
      .def_static("supports_texture_bindings", [] { return true; })
      .def_static("supports_program_ndarray_views", [] { return true; })
      .def_static("supports_graphics_queue", &gfx::FixedGraphRecording::supports_graphics_queue,
                  py::call_guard<py::gil_scoped_release>())
      .def("uses_graphics_queue", &gfx::FixedGraphRecording::uses_graphics_queue)
      .def("uses_independent_graphics", &gfx::FixedGraphRecording::uses_independent_graphics)
      .def_static("supports_acceleration_structure_bindings",
                  [] { return true; })
      .def_static("supports_snode_tree_dependencies",
                  &gfx::FixedGraphRecording::supports_snode_tree_dependencies,
                  py::call_guard<py::gil_scoped_release>())
      .def("run", &gfx::FixedGraphRecording::run, py::call_guard<py::gil_scoped_release>())
      .def("run_with_gpu_timing", &gfx::FixedGraphRecording::run_with_gpu_timing,
           py::call_guard<py::gil_scoped_release>())
      .def("timing_slot_available", &gfx::FixedGraphRecording::timing_slot_available,
           py::call_guard<py::gil_scoped_release>())
      .def("close", &gfx::FixedGraphRecording::close, py::call_guard<py::gil_scoped_release>())
      .def("argument_bytes", &gfx::FixedGraphRecording::argument_bytes,
           py::call_guard<py::gil_scoped_release>())
      .def("uses_secondary_commands", &gfx::FixedGraphRecording::uses_secondary_commands,
           py::call_guard<py::gil_scoped_release>());
  m.def("_prepare_vulkan_graph_recording",
        [with_graph_arguments](Program &program, const py::list &sources, const py::dict &args,
                              bool independent_graphics, const std::vector<std::string> &timing_paths) {
          std::vector<gfx::GraphRecordingSource> native_sources;
          for (const auto &source : sources) {
            if (py::isinstance<aot::CompiledGraph>(source)) {
              native_sources.push_back({source.cast<aot::CompiledGraph *>()});
            } else {
              native_sources.push_back({source.cast<std::shared_ptr<gfx::ExternalGraphCommand>>()});
            }
          }
          auto schema = gfx::graph_recording_argument_schema(native_sources);
          return with_graph_arguments(&schema, args, [&](const auto &converted) {
            return program.create_vulkan_graph_recording(native_sources, converted, independent_graphics, timing_paths);
          });
        }, py::arg("program"), py::arg("sources"), py::arg("args"),
        py::arg("independent_graphics") = false, py::arg("timing_paths") = std::vector<std::string>{},
        py::keep_alive<0, 1>());
  m.def("_publish_vulkan_graph_commands",
        &Program::publish_vulkan_graph_commands,
        py::call_guard<py::gil_scoped_release>());
#endif

#if defined(TI_WITH_CUDA)
  py::class_<cuda::GraphBindingFrame, std::shared_ptr<cuda::GraphBindingFrame>>(
      m, "_CudaGraphBindingFrame");
  py::class_<cuda::GraphBindingExecutor>(m, "_CudaGraphBindingExecutor")
      .def_static("available", &cuda::GraphBindingExecutor::available)
      .def_static("supports_capture_commands", [] { return true; })
      .def_static("supports_sampled_texture_bindings", [] { return true; })
      .def_static("retains_completion_events_until_close", [] { return true; })
      .def(py::init<const aot::CompiledGraph &, const CompileConfig &,
                    Program &>(),
           py::keep_alive<1, 2>(), py::keep_alive<1, 4>())
      .def("prepare",
           [with_graph_arguments](cuda::GraphBindingExecutor &self,
                                  const py::dict &args) {
             return with_graph_arguments(&self.graph(), args,
                                         [&](const auto &converted) {
                                           return self.prepare(converted);
                                         });
           })
      .def("run", &cuda::GraphBindingExecutor::run,
           py::call_guard<py::gil_scoped_release>())
      .def("close", &cuda::GraphBindingExecutor::close,
           py::call_guard<py::gil_scoped_release>())
      .def("snapshot", &cuda::GraphBindingExecutor::snapshot,
           py::call_guard<py::gil_scoped_release>());

  py::class_<cuda::GraphMemoryPool>(m, "_CudaGraphMemoryPool")
      .def_static("available", &cuda::GraphMemoryPool::available)
      .def(py::init<Program &, std::uint64_t>(), py::keep_alive<1, 2>())
      .def("create_ndarray", &cuda::GraphMemoryPool::create_ndarray,
           py::return_value_policy::reference,
           py::call_guard<py::gil_scoped_release>())
      .def("trim", &cuda::GraphMemoryPool::trim,
           py::call_guard<py::gil_scoped_release>())
      .def("close", &cuda::GraphMemoryPool::close,
           py::call_guard<py::gil_scoped_release>())
      .def("snapshot", &cuda::GraphMemoryPool::snapshot,
           py::call_guard<py::gil_scoped_release>());
#endif

  // Retirement can wait for a native batch whose owner must re-enter Python
  // to finish it. Both explicit close/reset and last-owner destruction must
  // release the GIL; the cache contains only native state.
  py::class_<aot::CompiledGraphJITCache>(m, "CompiledGraphJITCache",
                                      py::release_gil_before_calling_cpp_dtor())
      .def(py::init<>())
      .def_static("_supports_conditional_loop_choice", [] { return true; })
      .def_static("_for_masked_loop_choice",
                  [](std::string selector, std::size_t before_arms,
                     std::vector<int> counts, int kind, int fallback) {
                    using Cache = aot::CompiledGraphJITCache;
                    auto cache = std::make_unique<Cache>();
                    cache->terminal_choice =
                        std::make_unique<const Cache::TerminalChoice>(
                            Cache::TerminalChoice{std::move(selector), before_arms,
                                                  std::move(counts), kind, fallback});
                    return cache;
                  })
      .def_static("_for_adaptive_arms", [] {
        auto cache = std::make_unique<aot::CompiledGraphJITCache>();
        cache->share_cuda_arm_kernels = true;
        return cache;
      })
      .def("clear_runtime_state",
           &aot::CompiledGraphJITCache::clear_runtime_state,
           py::call_guard<py::gil_scoped_release>())
      .def("retire_snode_tree_runtime_state",
           &aot::CompiledGraphJITCache::retire_snode_tree_runtime_state,
           py::call_guard<py::gil_scoped_release>())
      .def("_set_stable_replay_optimization",
           [](aot::CompiledGraphJITCache &cache, bool enabled) {
             const bool previous =
                 cache.stable_replay_optimization_enabled.exchange(
                     enabled, std::memory_order_relaxed);
             if (previous != enabled) {
               cache.clear_runtime_state();
             }
           }, py::call_guard<py::gil_scoped_release>())
      .def("_debug_graph_stats", [](aot::CompiledGraphJITCache &cache,
                                     bool enable_diagnostics) {
        const auto snapshot = [&] {
          py::gil_scoped_release release;
          if (enable_diagnostics && !cache.graph_diagnostics_enabled) {
            const auto previous = cache.debug_graph_stats();
            if (previous.stats.last_path !=
                    aot::CompiledGraphExecutionPath::none ||
                previous.stats.last_fallback_reason !=
                    aot::CompiledGraphFallbackReason::none) {
              cache.graph_diagnostics_counters_complete = false;
            }
            // Private debug opt-in only; public execution_stats() passes false.
            cache.graph_diagnostics_enabled = true;
          }
          return cache.debug_graph_stats();
        }();
        const auto &stats = snapshot.stats;
        auto backend_name = [](aot::CompiledGraphBackend backend) {
          switch (backend) {
            case aot::CompiledGraphBackend::cuda:
              return "cuda";
            case aot::CompiledGraphBackend::vulkan:
              return "vulkan";
            case aot::CompiledGraphBackend::none:
              return "none";
          }
          return "unknown";
        };
        auto path_name = [](aot::CompiledGraphExecutionPath path) {
          switch (path) {
            case aot::CompiledGraphExecutionPath::ordinary_fallback:
              return "ordinary_fallback";
            case aot::CompiledGraphExecutionPath::cuda_capture:
              return "cuda_capture";
            case aot::CompiledGraphExecutionPath::cuda_exact_replay:
              return "cuda_exact_replay";
            case aot::CompiledGraphExecutionPath::cuda_patched_replay:
              return "cuda_patched_replay";
            case aot::CompiledGraphExecutionPath::cuda_masked_capture:
              return "cuda_masked_capture";
            case aot::CompiledGraphExecutionPath::cuda_masked_replay:
              return "cuda_masked_replay";
            case aot::CompiledGraphExecutionPath::cuda_masked_patched_replay:
              return "cuda_masked_patched_replay";
            case aot::CompiledGraphExecutionPath::
                cuda_device_update_nested_capture:
              return "cuda_device_update_nested_capture";
            case aot::CompiledGraphExecutionPath::
                cuda_device_update_nested_replay:
              return "cuda_device_update_nested_replay";
            case aot::CompiledGraphExecutionPath::
                cuda_device_update_nested_patched_replay:
              return "cuda_device_update_nested_patched_replay";
            case aot::CompiledGraphExecutionPath::cuda_conditional_nested_capture:
              return "cuda_conditional_nested_capture";
            case aot::CompiledGraphExecutionPath::cuda_conditional_nested_replay:
              return "cuda_conditional_nested_replay";
            case aot::CompiledGraphExecutionPath::
                cuda_conditional_nested_patched_replay:
              return "cuda_conditional_nested_patched_replay";
            case aot::CompiledGraphExecutionPath::vulkan_record:
              return "vulkan_record";
            case aot::CompiledGraphExecutionPath::vulkan_replay:
              return "vulkan_replay";
            case aot::CompiledGraphExecutionPath::vulkan_patched_replay:
              return "vulkan_patched_replay";
            case aot::CompiledGraphExecutionPath::none:
              return "none";
          }
          return "unknown";
        };
        auto fallback_name = [](aot::CompiledGraphFallbackReason reason) {
          switch (reason) {
            case aot::CompiledGraphFallbackReason::debug_mode:
              return "debug_mode";
            case aot::CompiledGraphFallbackReason::insufficient_dispatches:
              return "insufficient_dispatches";
            case aot::CompiledGraphFallbackReason::unsupported_arguments:
              return "unsupported_arguments";
            case aot::CompiledGraphFallbackReason::resource_unavailable:
              return "resource_unavailable";
            case aot::CompiledGraphFallbackReason::structural_unsupported:
              return "structural_unsupported";
            case aot::CompiledGraphFallbackReason::transient_driver_failure:
              return "transient_driver_failure";
            case aot::CompiledGraphFallbackReason::fatal_driver_failure:
              return "fatal_driver_failure";
            case aot::CompiledGraphFallbackReason::retry_backoff:
              return "retry_backoff";
            case aot::CompiledGraphFallbackReason::runtime_mode:
              return "runtime_mode";
            case aot::CompiledGraphFallbackReason::replay_slot_saturated:
              return "replay_slot_saturated";
            case aot::CompiledGraphFallbackReason::none:
              return "none";
          }
          return "unknown";
        };
        py::dict result;
        result["backend"] = backend_name(stats.backend);
        result["last_path"] = path_name(stats.last_path);
        result["last_fallback_reason"] =
            fallback_name(stats.last_fallback_reason);
        result["attempts"] = stats.attempts;
        result["ordinary_fallbacks"] = stats.ordinary_fallbacks;
        result["capture_attempts"] = stats.capture_attempts;
        result["captures"] = stats.captures;
        result["exact_replays"] = stats.exact_replays;
        result["patched_replays"] = stats.patched_replays;
        result["masked_captures"] = stats.masked_captures;
        result["masked_direct_predicate"] = snapshot.masked_direct_predicate;
        result["masked_replays"] = stats.masked_replays;
        result["masked_patched_replays"] = stats.masked_patched_replays;
        result["recaptures"] = stats.recaptures;
        result["records"] = stats.records;
        result["replays"] = stats.replays;
        result["structural_fallbacks"] = stats.structural_fallbacks;
        result["transient_failures"] = stats.transient_failures;
        result["retry_backoff_fallbacks"] =
            stats.retry_backoff_fallbacks;
        result["replay_slot_saturation_fallbacks"] =
            stats.replay_slot_saturation_fallbacks;
        result["capture_exceptions"] = stats.capture_exceptions;
        result["zero_arg_captures"] = stats.zero_arg_captures;
        result["asynchronous_control_updates"] =
            stats.asynchronous_control_updates;
        result["deferred_replay_waits"] = stats.deferred_replay_waits;
        result["peak_deferred_replay_batches"] =
            stats.peak_deferred_replay_batches;
        result["zero_arg_eligible"] = stats.zero_arg_eligible;
        result["known_persistent_argument_bytes"] =
            stats.known_persistent_argument_bytes;
        result["known_deferred_host_argument_bytes"] =
            snapshot.known_deferred_host_argument_bytes;
        result["known_bounded_control_bytes"] =
            stats.known_bounded_control_bytes;
        result["known_bounded_update_groups"] =
            stats.known_bounded_update_groups;
        result["known_bounded_updater_dispatches"] =
            stats.known_bounded_updater_dispatches;
        result["known_bounded_grouped_payloads"] =
            stats.known_bounded_grouped_payloads;
        result["known_bounded_producer_fused_groups"] =
            stats.known_bounded_producer_fused_groups;
        result["known_bounded_payloads"] = stats.known_bounded_payloads;
        result["last_bounded_useful_lanes"] =
            stats.last_bounded_useful_lanes;
        result["last_bounded_physical_blocks"] =
            stats.last_bounded_physical_blocks;
        result["last_bounded_physical_threads"] =
            stats.last_bounded_physical_threads;
        result["last_bounded_baseline_blocks"] =
            stats.last_bounded_baseline_blocks;
        result["last_bounded_zero_payloads"] =
            stats.last_bounded_zero_payloads;
        result["bounded_physical_observation_available"] =
            stats.bounded_physical_observation_available;
        result["bounded_update_replays"] =
            stats.bounded_update_replays;
        result["bounded_update_state_changes"] =
            stats.bounded_update_state_changes;
        result["bounded_update_cache_hits"] =
            stats.bounded_update_cache_hits;
        result["bounded_node_api_calls"] =
            stats.bounded_node_api_calls;
        result["known_bounded_max_group_size"] =
            stats.known_bounded_max_group_size;
        result["known_compiled_tasks"] =
            snapshot.known_compiled_tasks;
        result["known_compiled_dispatches"] =
            snapshot.known_compiled_dispatches;
        result["runtime_binding_plan_slots"] =
            snapshot.runtime_binding_plan_slots;
        result["backend_replay_signature_slots"] =
            snapshot.backend_replay_signature_slots;
        result["backend_replay_signature_slot_capacity"] =
            snapshot.backend_replay_signature_slot_capacity;
        result["last_driver_error"] = stats.last_driver_error;
        result["retry_backoff_remaining"] =
            stats.retry_backoff_remaining;
        result["effect_reads"] = stats.effect_reads;
        result["effect_writes"] = stats.effect_writes;
        result["dependency_barriers"] = stats.dependency_barriers;
        result["exit_barriers"] = stats.exit_barriers;
        result["barrier_deferrals"] = stats.barrier_deferrals;
        result["rar_elisions"] = stats.rar_elisions;
        result["consecutive_transient_failures"] =
            stats.consecutive_transient_failures;
        result["diagnostics_previously_enabled"] =
            snapshot.diagnostics_previously_enabled;
        result["diagnostics_counters_complete"] =
            snapshot.diagnostics_counters_complete;
        result["replay_attribution_enabled"] =
            snapshot.replay_attribution_enabled;
        result["replay_calls"] = snapshot.replay_calls;
        result["replay_total_ns"] = snapshot.replay_total_ns;
        result["replay_snode_guard_wait_ns"] =
            snapshot.replay_snode_guard_ns;
        result["replay_resource_guard_wait_ns"] =
            snapshot.replay_resource_guard_ns;
        result["replay_cuda_submission_wait_ns"] =
            snapshot.replay_cuda_submission_lock_ns;
        result["replay_cache_wait_ns"] = snapshot.replay_cache_wait_ns;
        result["replay_binding_plan_ns"] =
            snapshot.replay_binding_plan_ns;
        result["replay_resource_retain_ns"] =
            snapshot.replay_resource_retain_ns;
        result["replay_snode_validation_ns"] =
            snapshot.replay_snode_validation_ns;
        result["replay_backend_ns"] = snapshot.replay_backend_ns;
        result["replay_signature_ns"] = snapshot.replay_signature_ns;
        result["replay_binding_plan_hits"] =
            snapshot.replay_binding_plan_hits;
        result["replay_binding_plan_misses"] =
            snapshot.replay_binding_plan_misses;
        result["replay_signature_fast_hits"] =
            snapshot.replay_signature_hits;
        result["replay_signature_fast_misses"] =
            snapshot.replay_signature_misses;
        result["replay_snode_guard_acquisitions"] =
            snapshot.replay_snode_guard_acquisitions;
        result["replay_snode_guard_elisions"] =
            snapshot.replay_snode_guard_elisions;
        return result;
      }, py::arg("enable_diagnostics") = true);

  auto physical_graph_sources = [](const py::object &owner,
                                    bool include_commands,
                                    bool include_launch,
                                    bool include_parallel = false) {
    const auto &graph = owner.cast<const aot::CompiledGraph &>();
    TI_ERROR_IF(!include_parallel && !graph.parallel_dispatch_groups.empty(),
                "Parallel Graph dispatch requires an execution recipe");
    py::list sources;
    size_t native_ordinal = 0;
    for (const auto &dispatch : graph.dispatches) {
      TI_ERROR_IF((!include_launch &&
                   (dispatch.indirect_dispatch_arg || dispatch.cuda_bounded_dispatch ||
                    dispatch.cpu_bounded_dispatch)),
                  "Graph dispatch requires a non-kernel execution recipe");
      if (dispatch.cuda_capture_command && include_commands) {
        TI_ERROR_IF(dispatch.ti_kernel,
                    "Graph dispatch has conflicting execution sources");
        // Capture commands are composition barriers. Their ordinal matches
        // the retained recording sequence, even when adjacent maps fuse.
        sources.append(py::make_tuple("native", native_ordinal++));
        continue;
      }
      TI_ERROR_IF(!dispatch.ti_kernel || dispatch.cuda_capture_command,
                  "Graph dispatch requires a non-kernel execution recipe");
      // Retain the graph so selected synthetic IR survives producer close.
      auto kernel = py::cast(dispatch.ti_kernel,
                             py::return_value_policy::reference_internal,
                             owner);
      if (include_commands) {
        if (include_launch) {
          py::object launch = py::none();
          if (dispatch.indirect_dispatch_arg) {
            py::dict recipe;
            recipe["kind"] = "vulkan_indirect";
            recipe["packet"] = dispatch.indirect_dispatch_arg->name;
            launch = std::move(recipe);
          } else if (dispatch.cuda_bounded_dispatch || dispatch.cpu_bounded_dispatch) {
            py::dict recipe;
            if (dispatch.cuda_bounded_dispatch) {
              const auto &bounded = *dispatch.cuda_bounded_dispatch;
              recipe["kind"] = bounded.adaptive_grid ? "cuda_adaptive" : "cuda_logical_exact";
              recipe["extent"] = bounded.extent_arg.name;
              recipe["capacity"] = bounded.capacity;
              if (bounded.adaptive_grid) {
                recipe["block_dim"] = bounded.block_dim;
                recipe["update_policy"] = bounded.grouped_update ? "grouped_stateful" : "per_node";
              }
            } else {
              recipe["kind"] = "cpu_exact";
              recipe["extent"] = dispatch.cpu_bounded_dispatch->extent_arg.name;
              recipe["capacity"] = dispatch.cpu_bounded_dispatch->capacity;
            }
            launch = std::move(recipe);
          }
          sources.append(py::make_tuple("dispatch", kernel,
                                        dispatch.symbolic_args,
                                        dispatch.dispatch_label, launch));
        } else {
          sources.append(py::make_tuple("dispatch", kernel,
                                        dispatch.symbolic_args,
                                        dispatch.dispatch_label));
        }
      } else {
        sources.append(py::make_tuple(kernel, dispatch.symbolic_args,
                                      dispatch.dispatch_label));
      }
    }
    return sources;
  };

  // A published binding owns one immutable set of Python values. Keep
  // the borrowed storage descriptors alive, but never keep an executable
  // alive through a retired binding. No device addresses are resolved here.
  struct CudaLoopArguments {
    py::weakref graph;
    py::dict owners;
    std::unordered_map<std::string, aot::IValue> values;
  };
  py::class_<CudaLoopArguments>(m, "_CudaLoopArguments");

  py::class_<aot::CompiledGraph>(m, "CompiledGraph")
      .def("_prepare_cuda_loop_arguments",
           [with_graph_arguments](aot::CompiledGraph *self,
                                  const py::dict &pyargs)
               -> std::unique_ptr<CudaLoopArguments> {
             // Matrices and aggregate arguments can borrow per-call buffers.
             for (const auto &[name, arg] : self->args) {
               if (arg.tag != aot::ArgKind::kNdarray &&
                   arg.tag != aot::ArgKind::kScalar)
                 return nullptr;
             }
             auto frame = std::make_unique<CudaLoopArguments>();
             frame->graph = py::weakref(
                 py::cast(self, py::return_value_policy::reference));
             frame->owners = pyargs.attr("copy")();
             with_graph_arguments(self, frame->owners, [&](auto &args) {
               frame->values = std::move(args);
             });
             return frame;
           })
      .def("_logical_argument_bindings", [](const aot::CompiledGraph &graph,
                                            std::size_t index) {
        const auto &dispatch = graph.dispatches.at(index);
        py::list result;
        for (const auto &binding : dispatch.argument_bindings)
          result.append(py::make_tuple(binding.logical, binding.physical));
        return result;
      })
      .def("_snapshot_argpack", [](const aot::CompiledGraph &graph,
                                   std::size_t index, int argument,
                                   const std::map<std::vector<int>, const ArgPack *> &packs) {
        const auto &dispatch = graph.dispatches.at(index);
        const auto &execution = dispatch.jit_execution_handle();
        TI_ERROR_IF(!dispatch.ti_kernel || !execution || !execution->active() || argument < 0,
                    "ArgPack snapshot requires live selected Graph code");
        auto *program = dispatch.ti_kernel->program;
        auto guard = program->acquire_snode_tree_lifecycle_read_guard();
        const auto arch = program->compile_config().arch;
        TI_ERROR_IF(!arch_is_cpu(arch) && arch != Arch::cuda && arch != Arch::vulkan,
                    "ArgPack snapshot requires CPU, CUDA or Vulkan");
        const auto data_layout = program->get_kernel_argument_data_layout();
        const aot::ArgPackLayout layout(
            *dispatch.jit_callable(), {argument},
            arch == Arch::vulkan ? aot::ValueStorage::Gfx : aot::ValueStorage::Host,
            [program, data_layout](const StructType *type) {
              return program->get_struct_type_with_data_layout(type, data_layout);
            });
        auto values = program->snapshot_argpack_values(layout, packs);
        py::list payloads;
        for (const auto &[path, bytes] : values)
          payloads.append(py::make_tuple(
              path, py::bytes(reinterpret_cast<const char *>(bytes.data()), bytes.size())));
        return py::make_tuple(layout.to_json(), payloads);
      })
      .def_property_readonly(
          "_physical_jit_parallel_execution_sources",
          [physical_graph_sources](const py::object &owner) {
            const auto &graph = owner.cast<const aot::CompiledGraph &>();
            return py::make_tuple(
                physical_graph_sources(owner, true, true, true),
                graph.parallel_dispatch_groups);
          })
      .def_property_readonly(
          "_physical_jit_dispatch_sources",
          [physical_graph_sources](const py::object &owner) {
            return physical_graph_sources(owner, false, false);
          })
      .def_property_readonly(
          "_physical_jit_recording_sources",
          [physical_graph_sources](const py::object &owner) {
            return physical_graph_sources(owner, true, false);
          })
      .def_property_readonly(
          "_physical_jit_execution_sources",
          [physical_graph_sources](const py::object &owner) {
            return physical_graph_sources(owner, true, true);
          })
      .def_property_readonly(
          "_owned_jit_dispatch_sources", [](const py::object &owner) {
            const auto &graph = owner.cast<const aot::CompiledGraph &>();
            py::list sources;
            for (const auto &dispatch : graph.dispatches) {
              const bool owned = std::any_of(
                  graph.owned_jit_kernels.begin(), graph.owned_jit_kernels.end(),
                  [&](const auto &kernel) { return kernel.get() == dispatch.ti_kernel; });
              TI_ERROR_IF(!owned, "Graph dispatch does not own a synthetic JIT kernel");
              // Recording handles retain the original CompiledGraph, which
              // owns the synthetic IR. No executable/Python deserialization.
              sources.append(py::make_tuple(
                  py::cast(dispatch.ti_kernel,
                           py::return_value_policy::reference_internal, owner),
                  dispatch.symbolic_args));
            }
            return sources;
          })
      .def_property_readonly(
          "_has_dispatch_labels",
          [](const aot::CompiledGraph &graph) {
            return graph.has_dispatch_labels();
          })
      .def_property_readonly(
          "_dispatch_metadata",
          [](const aot::CompiledGraph &graph) {
            return graph_dispatch_metadata_to_python(graph, false);
          })
      .def_property_readonly(
          "_dispatch_ir_metadata",
          [](const aot::CompiledGraph &graph) {
            return graph_dispatch_metadata_to_python(graph, true);
          })
      .def_property_readonly(
          "_composer_stats",
          [](const aot::CompiledGraph &graph) {
            py::dict result;
            std::uint32_t source_dispatches = 0;
            std::uint32_t applied_groups = 0;
            std::uint64_t compiled_tasks = 0;
            std::unordered_set<const aot::CompiledGraphKernelInvocation *>
                invocations;
            bool tasks_known = true;
            py::list source_groups;
            for (const auto &dispatch : graph.dispatches) {
              if (dispatch.jit_invocation) {
                invocations.insert(dispatch.jit_invocation.get());
              }
              const auto source_count = static_cast<std::uint32_t>(
                  std::max<std::size_t>(1,
                      dispatch.source_dispatches.size()));
              source_dispatches += source_count;
              applied_groups += source_count > 1 ? 1 : 0;
              if (source_count > 1) {
                py::list group;
                for (const auto &source : dispatch.source_dispatches) {
                  if (source.logical_dispatch_id ==
                      std::numeric_limits<std::uint64_t>::max()) {
                    group.append(py::none());
                  } else {
                    group.append(source.logical_dispatch_id);
                  }
                }
                source_groups.append(std::move(group));
              }
              if (dispatch.compiled_task_count ==
                  std::numeric_limits<std::uint32_t>::max()) {
                tasks_known = false;
              } else {
                compiled_tasks += dispatch.compiled_task_count;
              }
            }
            result["source_dispatches"] = source_dispatches;
            result["physical_dispatches"] = graph.dispatches.size();
            result["unique_jit_invocations"] = invocations.size();
            result["applied_groups"] = applied_groups;
            result["source_groups"] = std::move(source_groups);
            result["compiled_tasks"] =
                tasks_known ? py::cast(compiled_tasks) : py::none();
            result["lowering_available"] = true;
            return result;
          })
      .def_property_readonly(
          "_snode_tree_dependencies",
          [](const aot::CompiledGraph &graph) {
            py::list dependencies;
            for (const auto &dependency : graph.snode_tree_dependencies) {
              dependencies.append(
                  py::make_tuple(dependency.tree_id, dependency.generation));
            }
            return dependencies;
          })
      .def_property_readonly(
          "_snode_tree_dependency_info",
          [](const aot::CompiledGraph &graph) {
            py::list dependencies;
            for (const auto &dependency : graph.snode_tree_dependencies) {
              dependencies.append(py::make_tuple(
                  dependency.tree_id, dependency.generation,
                  dependency.layout_fingerprint));
            }
            return dependencies;
          })
      .def("_prepare_cuda_kernels", &aot::prepare_cuda_graph_kernels,
           py::arg("program"), py::arg("gated_begin") = 0,
           py::arg("gated_end") = 0, py::call_guard<py::gil_scoped_release>())
      .def("jit_run",
           [jit_run_graph](aot::CompiledGraph *self,
                           const CompileConfig &compile_config,
                           const py::dict &pyargs) {
             jit_run_graph(self, compile_config, pyargs, nullptr);
           })
      .def("jit_run_cached",
           [jit_run_graph](aot::CompiledGraph *self,
                           const CompileConfig &compile_config,
                           const py::dict &pyargs,
                           aot::CompiledGraphJITCache &cache) {
             jit_run_graph(self, compile_config, pyargs, &cache);
           })
      .def("jit_run_cached_cuda_concurrent_batch",
           [jit_run_graph](aot::CompiledGraph *self,
                           const CompileConfig &compile_config,
                           const py::dict &pyargs,
                           aot::CompiledGraphJITCache &cache) {
             jit_run_graph(self, compile_config, pyargs, &cache,
                           /*predicate=*/nullptr,
                           /*max_iterations=*/0,
                           /*continue_while_nonzero=*/true,
                           /*conditional_selector=*/nullptr,
                           /*branch_dispatch_counts=*/nullptr,
                           /*conditional_type=*/-1,
                           /*default_branch=*/-1,
                           /*vulkan_predicate=*/nullptr,
                           /*vulkan_counter=*/nullptr,
                           /*vulkan_status=*/nullptr,
                           /*vulkan_initial_dispatch_count=*/0,
                           /*vulkan_execute_initial_dispatches=*/true,
                           /*vulkan_strategy=*/0,
                           /*vulkan_result=*/nullptr,
                           /*vulkan_wait_for_result=*/true,
                           /*vulkan_chunk_iterations=*/nullptr,
                           /*vulkan_chunk_strategies=*/nullptr,
                           /*vulkan_nested=*/nullptr,
                           /*cuda_masked_control=*/false,
                           /*cuda_nested=*/nullptr,
                           /*cuda_concurrent_batch_lane=*/true);
           })
      .def("jit_run_bounded_cuda_cached",
           [jit_run_graph](aot::CompiledGraph *self,
                           const CompileConfig &compile_config,
                           const py::dict &pyargs,
                           aot::CompiledGraphJITCache &cache,
                           Ndarray &predicate, int max_iterations,
                           bool continue_while_nonzero) {
             return jit_run_graph(
                 self, compile_config, pyargs, &cache, &predicate,
                 max_iterations, continue_while_nonzero);
           },
           py::arg("compile_config"), py::arg("args"),
           py::arg("cache"), py::arg("predicate"),
           py::arg("max_iterations"),
           py::arg("continue_while_nonzero"))
      .def("jit_submit_bounded_cuda_region_cached",
           [with_graph_arguments](aot::CompiledGraph *self,
                           const CompileConfig &compile_config,
                           const py::dict &pyargs,
                           aot::CompiledGraphJITCache &cache,
                           Ndarray &predicate, int max_iterations,
                           std::size_t prefix_dispatch_count,
                           std::size_t suffix_dispatch_count) {
             return with_graph_arguments(self, pyargs, [&](const auto &args) {
               return self->jit_run_bounded_cuda_cached(
                   compile_config, args, cache, &predicate, max_iterations, true,
                   prefix_dispatch_count, suffix_dispatch_count);
             });
           },
           py::arg("compile_config"), py::arg("args"), py::arg("cache"),
           py::arg("predicate"), py::arg("max_iterations"),
           py::arg("prefix_dispatch_count"), py::arg("suffix_dispatch_count"))
      .def("jit_submit_masked_cuda_region_cached",
           [with_graph_arguments](aot::CompiledGraph *self,
                           const CompileConfig &compile_config,
                           const py::dict &pyargs,
                           aot::CompiledGraphJITCache &cache,
                           Ndarray &predicate, int max_iterations,
                           std::size_t prefix_dispatch_count,
                           std::size_t suffix_dispatch_count) {
             return with_graph_arguments(self, pyargs, [&](const auto &args) {
               return self->jit_submit_bounded_cuda_region_cached(
                   compile_config, args, cache, &predicate, max_iterations, true,
                   prefix_dispatch_count, suffix_dispatch_count,
                   /*shared_condition_count=*/0, /*masked=*/true);
             });
           },
           py::arg("compile_config"), py::arg("args"), py::arg("cache"),
           py::arg("predicate"), py::arg("max_iterations"),
           py::arg("prefix_dispatch_count"), py::arg("suffix_dispatch_count"))
      .def("jit_submit_adaptive_cuda_region_cached",
           [](aot::CompiledGraph *self, const CompileConfig &compile_config,
              const CudaLoopArguments &frame, aot::CompiledGraphJITCache &cache,
              Ndarray &predicate, int max_iterations, std::size_t prefix,
              std::size_t suffix, std::size_t condition_count, bool masked) {
             TI_ERROR_IF(!frame.graph().is(
                             py::cast(self, py::return_value_policy::reference)),
                         "CUDA loop arguments belong to another Graph");
             // Re-enter the normal resource guards and validate the current
             // allocation signature on every launch, including exact replays.
             py::gil_scoped_release release;
             return self->jit_submit_bounded_cuda_region_cached(
                 compile_config, frame.values, cache, &predicate, max_iterations,
                 true, prefix, suffix, condition_count, masked);
           })
      .def("jit_submit_adaptive_cuda_region_cached",
           [with_graph_arguments](aot::CompiledGraph *self,
                                  const CompileConfig &compile_config,
                                  const py::dict &pyargs,
                                  aot::CompiledGraphJITCache &cache,
                                  Ndarray &predicate, int max_iterations,
                                  std::size_t prefix, std::size_t suffix,
                                  std::size_t condition_count, bool masked) {
             return with_graph_arguments(self, pyargs, [&](const auto &args) {
               return self->jit_submit_bounded_cuda_region_cached(
                   compile_config, args, cache, &predicate, max_iterations,
                   true, prefix, suffix, condition_count, masked);
             });
           })
      .def("jit_run_bounded_cuda_masked_cached",
           [jit_run_graph](aot::CompiledGraph *self,
                           const CompileConfig &compile_config,
                           const py::dict &pyargs,
                           aot::CompiledGraphJITCache &cache,
                           Ndarray &predicate, int max_iterations,
                           bool continue_while_nonzero) {
             return jit_run_graph(
                 self, compile_config, pyargs, &cache, &predicate,
                 max_iterations, continue_while_nonzero, nullptr, nullptr,
                 -1, -1, nullptr, nullptr, nullptr, 0, true, 0, nullptr,
                 true, nullptr, nullptr, nullptr,
                 /*cuda_masked_control=*/true);
           },
           py::arg("compile_config"), py::arg("args"),
           py::arg("cache"), py::arg("predicate"),
           py::arg("max_iterations"),
           py::arg("continue_while_nonzero"))
      .def("jit_run_bounded_vulkan_cached",
           [jit_run_graph](aot::CompiledGraph *self,
                           const CompileConfig &compile_config,
                           const py::dict &pyargs,
                           aot::CompiledGraphJITCache &cache,
                           Ndarray &predicate, Ndarray &counter,
                           std::size_t initial_dispatch_count,
                           int max_iterations, Ndarray *status,
                           bool execute_initial_dispatches,
                           std::uint32_t strategy) {
             aot::CompiledGraphStructuredResult result;
             jit_run_graph(
                 self, compile_config, pyargs, &cache, nullptr,
                 max_iterations, true, nullptr, nullptr, -1, -1,
                 &predicate, &counter, status,
                 initial_dispatch_count, execute_initial_dispatches,
                 strategy, &result);
             py::dict encoded;
             encoded["submitted"] = result.submitted;
             encoded["strategy"] = result.strategy;
             encoded["logical_iterations"] = result.logical_iterations;
             encoded["predicate"] = result.predicate;
             encoded["counter"] = result.counter;
             encoded["status"] = result.status;
             encoded["initial_status"] = result.initial_status;
             encoded["encoded_iterations"] = result.encoded_iterations;
             encoded["indirect_dispatches"] =
                 result.indirect_dispatches;
             encoded["controller_dispatches"] =
                 result.controller_dispatches;
             encoded["controller_invocations"] =
                 result.controller_invocations;
             encoded["zero_dispatches"] = result.zero_dispatches;
             encoded["control_bytes"] = result.control_bytes;
             encoded["observation_bytes"] = result.observation_bytes;
             return encoded;
           },
           py::arg("compile_config"), py::arg("args"), py::arg("cache"),
           py::arg("predicate"), py::arg("counter"),
           py::arg("initial_dispatch_count"),
           py::arg("max_iterations"), py::arg("status") = nullptr,
           py::arg("execute_initial_dispatches") = true,
           py::arg("strategy") = 0)
      .def("jit_submit_bounded_vulkan_cached",
           [jit_run_graph](aot::CompiledGraph *self,
                           const CompileConfig &compile_config,
                           const py::dict &pyargs,
                           aot::CompiledGraphJITCache &cache,
                           Ndarray &predicate, Ndarray &counter,
                           std::size_t initial_dispatch_count,
                           int max_iterations, Ndarray *status,
                           bool execute_initial_dispatches,
                           std::uint32_t strategy) {
             return jit_run_graph(
                 self, compile_config, pyargs, &cache, nullptr,
                 max_iterations, true, nullptr, nullptr, -1, -1,
                 &predicate, &counter, status,
                 initial_dispatch_count, execute_initial_dispatches,
                 strategy, nullptr, false);
           },
           py::arg("compile_config"), py::arg("args"), py::arg("cache"),
           py::arg("predicate"), py::arg("counter"),
           py::arg("initial_dispatch_count"),
           py::arg("max_iterations"), py::arg("status") = nullptr,
           py::arg("execute_initial_dispatches") = true,
           py::arg("strategy") = 0)
      .def("jit_submit_bounded_vulkan_compound_cached",
           [jit_run_graph](
               aot::CompiledGraph *self,
               const CompileConfig &compile_config,
               const py::dict &pyargs,
               aot::CompiledGraphJITCache &cache,
               Ndarray &predicate, Ndarray &counter,
               std::size_t initial_dispatch_count,
               const std::vector<int> &chunk_iterations,
               Ndarray *status,
               const std::vector<std::uint32_t> &strategies) {
             TI_ERROR_IF(
                 chunk_iterations.empty() ||
                     chunk_iterations.size() != strategies.size(),
                 "Vulkan structured compound submission requires one "
                 "strategy for every non-empty chunk");
             if (get_environ_config(
                     "TI_VULKAN_COMPOUND_SINGLE_PREPARATION", 1) == 0) {
               bool execute_initial_dispatches = true;
               for (std::size_t chunk = 0;
                    chunk < chunk_iterations.size(); ++chunk) {
                 TI_ERROR_IF(
                     chunk_iterations[chunk] <= 0,
                     "Vulkan structured compound chunk sizes must be "
                     "positive");
                 if (!jit_run_graph(
                         self, compile_config, pyargs, &cache, nullptr,
                         chunk_iterations[chunk], true, nullptr, nullptr,
                         -1, -1, &predicate, &counter, status,
                         initial_dispatch_count,
                         execute_initial_dispatches, strategies[chunk],
                         nullptr, false)) {
                   return false;
                 }
                 execute_initial_dispatches = false;
               }
               return true;
             }
             return jit_run_graph(
                 self, compile_config, pyargs, &cache, nullptr, 0, true,
                 nullptr, nullptr, -1, -1, &predicate, &counter, status,
                 initial_dispatch_count,
                 /*vulkan_execute_initial_dispatches=*/true,
                 /*vulkan_strategy=*/0, nullptr,
                 /*vulkan_wait_for_result=*/false, &chunk_iterations,
                 &strategies);
           },
           py::arg("compile_config"), py::arg("args"), py::arg("cache"),
           py::arg("predicate"), py::arg("counter"),
           py::arg("initial_dispatch_count"),
           py::arg("chunk_iterations"), py::arg("status"),
           py::arg("strategies"))
      .def(
          "jit_run_bounded_vulkan_nested_cached",
          [jit_run_graph](
              aot::CompiledGraph *self,
              const CompileConfig &compile_config,
              const py::dict &pyargs,
              aot::CompiledGraphJITCache &cache,
              Ndarray &outer_predicate, Ndarray &outer_counter,
              Ndarray &inner_predicate, Ndarray &inner_counter,
              std::size_t outer_condition_dispatch_count,
              std::size_t inner_condition_dispatch_begin,
              std::size_t inner_body_dispatch_begin,
              std::size_t outer_suffix_dispatch_begin,
              std::int64_t outer_max_iterations, std::int64_t inner_max_iterations,
              std::int64_t inner_chunk_size, Ndarray *outer_status,
              Ndarray *inner_status,
              bool wait_for_result) {
            aot::CompiledGraphNestedStructuredResult result;
            VulkanNestedGraphRequest request;
            request.outer_predicate = &outer_predicate;
            request.outer_counter = &outer_counter;
            request.outer_status = outer_status;
            request.outer_condition_dispatch_count =
                outer_condition_dispatch_count;
            request.outer_max_iterations = outer_max_iterations;
            request.inner_controls.push_back(
                {&inner_predicate, &inner_counter, inner_status,
                 inner_condition_dispatch_begin, inner_body_dispatch_begin,
                 outer_suffix_dispatch_begin, inner_max_iterations,
                 inner_chunk_size});
            request.wait_for_result = wait_for_result;
            request.result = wait_for_result ? &result : nullptr;
            jit_run_graph(
                self, compile_config, pyargs, &cache, nullptr, 0,
                true, nullptr, nullptr, -1, -1, nullptr, nullptr,
                nullptr, 0, true, 0, nullptr, true, nullptr,
                nullptr, &request);
            py::dict encoded;
            encoded["submitted"] = wait_for_result ? result.submitted : true;
            encoded["inner_region_count"] = result.inner_region_count;
            encoded["outer_logical_iterations"] =
                result.outer_logical_iterations;
            encoded["outer_encoded_iterations"] =
                result.outer_encoded_iterations;
            encoded["outer_initial_predicate"] =
                result.outer_initial_predicate;
            encoded["outer_final_predicate"] =
                result.outer_final_predicate;
            encoded["outer_initial_counter"] =
                result.outer_initial_counter;
            encoded["outer_final_counter"] =
                result.outer_final_counter;
            encoded["outer_initial_status"] =
                result.outer_initial_status;
            encoded["outer_final_status"] =
                result.outer_final_status;
            encoded["inner_logical_iterations"] =
                result.inner_logical_iterations;
            encoded["inner_encoded_iterations"] =
                result.inner_encoded_iterations;
            encoded["inner_initial_counters"] =
                result.inner_initial_counters;
            encoded["inner_final_counters"] =
                result.inner_final_counters;
            encoded["inner_final_predicates"] =
                result.inner_final_predicates;
            encoded["inner_initial_statuses"] =
                result.inner_initial_statuses;
            encoded["inner_final_statuses"] =
                result.inner_final_statuses;
            encoded["indirect_dispatches"] =
                result.indirect_dispatches;
            encoded["controller_dispatches"] =
                result.controller_dispatches;
            encoded["controller_invocations"] =
                result.controller_invocations;
            encoded["zero_dispatches"] = result.zero_dispatches;
            encoded["control_bytes"] = result.control_bytes;
            encoded["observation_bytes"] =
                result.observation_bytes;
            return encoded;
          },
          py::arg("compile_config"), py::arg("args"),
          py::arg("cache"), py::arg("outer_predicate"),
          py::arg("outer_counter"), py::arg("inner_predicate"),
          py::arg("inner_counter"),
          py::arg("outer_condition_dispatch_count"),
          py::arg("inner_condition_dispatch_begin"),
          py::arg("inner_body_dispatch_begin"),
          py::arg("outer_suffix_dispatch_begin"),
          py::arg("outer_max_iterations"),
          py::arg("inner_max_iterations"),
          py::arg("inner_chunk_size"),
          py::arg("outer_status") = nullptr,
          py::arg("inner_status") = nullptr, py::arg("wait_for_result") = true)
      .def(
          "jit_run_bounded_vulkan_nested_sequence_cached",
          [jit_run_graph, make_nested_graph_controls,
           encode_nested_graph_result](
              aot::CompiledGraph *self,
              const CompileConfig &compile_config, const py::dict &pyargs,
              aot::CompiledGraphJITCache &cache,
              Ndarray &outer_predicate, Ndarray &outer_counter,
              const py::sequence &inner_predicates,
              const py::sequence &inner_counters,
              std::size_t outer_condition_dispatch_count,
              const py::sequence &inner_boundaries,
              std::int64_t outer_max_iterations,
              const py::sequence &inner_max_iterations,
              const py::sequence &inner_chunk_sizes,
              Ndarray *outer_status, const py::sequence &inner_statuses,
              bool wait_for_result) {
            aot::CompiledGraphNestedStructuredResult result;
            VulkanNestedGraphRequest request;
            request.outer_predicate = &outer_predicate;
            request.outer_counter = &outer_counter;
            request.outer_status = outer_status;
            request.inner_controls = make_nested_graph_controls(
                inner_predicates, inner_counters, inner_boundaries,
                inner_max_iterations, inner_statuses, inner_chunk_sizes);
            request.outer_condition_dispatch_count =
                outer_condition_dispatch_count;
            request.outer_max_iterations = outer_max_iterations;
            request.wait_for_result = wait_for_result;
            request.result = wait_for_result ? &result : nullptr;
            jit_run_graph(self, compile_config, pyargs, &cache, nullptr, 0,
                          true, nullptr, nullptr, -1, -1, nullptr, nullptr,
                          nullptr, 0, true, 0, nullptr, true, nullptr, nullptr,
                          &request);
            return encode_nested_graph_result(result, wait_for_result);
          },
          py::arg("compile_config"), py::arg("args"), py::arg("cache"),
          py::arg("outer_predicate"), py::arg("outer_counter"),
          py::arg("inner_predicates"), py::arg("inner_counters"),
          py::arg("outer_condition_dispatch_count"),
          py::arg("inner_boundaries"), py::arg("outer_max_iterations"),
          py::arg("inner_max_iterations"), py::arg("inner_chunk_sizes"),
          py::arg("outer_status"), py::arg("inner_statuses"),
          py::arg("wait_for_result") = true)
      .def(
          "jit_submit_bounded_cuda_nested_cached",
          [jit_run_graph](
              aot::CompiledGraph *self, const CompileConfig &compile_config,
              const py::dict &pyargs, aot::CompiledGraphJITCache &cache,
              Ndarray &outer_predicate, Ndarray &outer_counter,
              Ndarray &inner_predicate, Ndarray &inner_counter,
              std::size_t outer_condition_dispatch_count,
              std::size_t inner_condition_dispatch_begin,
              std::size_t inner_body_dispatch_begin,
              std::size_t outer_suffix_dispatch_begin, int outer_max_iterations,
              int inner_max_iterations, Ndarray *outer_status,
              Ndarray *inner_status, bool allow_device_update) {
            CudaNestedGraphRequest request;
            request.outer_predicate = &outer_predicate;
            request.outer_counter = &outer_counter;
            request.outer_status = outer_status;
            request.outer_condition_dispatch_count =
                outer_condition_dispatch_count;
            request.outer_max_iterations = outer_max_iterations;
            request.inner_controls.push_back(
                {&inner_predicate, &inner_counter, inner_status,
                 inner_condition_dispatch_begin, inner_body_dispatch_begin,
                 outer_suffix_dispatch_begin, inner_max_iterations, 1});
            request.allow_device_update = allow_device_update;
            return jit_run_graph(self, compile_config, pyargs, &cache, nullptr,
                                 0, true, nullptr, nullptr, -1, -1, nullptr,
                                 nullptr, nullptr, 0, true, 0, nullptr, true,
                                 nullptr, nullptr, nullptr, false, &request);
          },
          py::arg("compile_config"), py::arg("args"), py::arg("cache"),
          py::arg("outer_predicate"), py::arg("outer_counter"),
          py::arg("inner_predicate"), py::arg("inner_counter"),
          py::arg("outer_condition_dispatch_count"),
          py::arg("inner_condition_dispatch_begin"),
          py::arg("inner_body_dispatch_begin"),
          py::arg("outer_suffix_dispatch_begin"),
          py::arg("outer_max_iterations"), py::arg("inner_max_iterations"),
          py::arg("outer_status") = nullptr, py::arg("inner_status") = nullptr,
          py::arg("allow_device_update") = true)
      .def(
          "jit_submit_bounded_cuda_nested_sequence_cached",
          [jit_run_graph, make_nested_graph_controls](
              aot::CompiledGraph *self,
              const CompileConfig &compile_config, const py::dict &pyargs,
              aot::CompiledGraphJITCache &cache,
              Ndarray &outer_predicate, Ndarray &outer_counter,
              const py::sequence &inner_predicates,
              const py::sequence &inner_counters,
              std::size_t outer_condition_dispatch_count,
              const py::sequence &inner_boundaries,
              std::int64_t outer_max_iterations,
              const py::sequence &inner_max_iterations,
              Ndarray *outer_status, const py::sequence &inner_statuses,
              bool allow_device_update, const std::string &execution_route) {
            CudaNestedGraphRequest request;
            request.outer_predicate = &outer_predicate;
            request.outer_counter = &outer_counter;
            request.outer_status = outer_status;
            request.inner_controls = make_nested_graph_controls(
                inner_predicates, inner_counters, inner_boundaries,
                inner_max_iterations, inner_statuses, py::none());
            request.outer_condition_dispatch_count =
                outer_condition_dispatch_count;
            request.outer_max_iterations = outer_max_iterations;
            request.allow_device_update = allow_device_update;
            if (execution_route == "conditional") {
              request.route = aot::CompiledGraphNestedCudaRoute::conditional;
            } else if (execution_route == "device_update") {
              request.route = aot::CompiledGraphNestedCudaRoute::device_update;
            } else if (execution_route == "masked") {
              request.route = aot::CompiledGraphNestedCudaRoute::masked;
            } else if (execution_route != "auto") {
              throw py::value_error("unknown nested CUDA execution route");
            }
            return jit_run_graph(
                self, compile_config, pyargs, &cache, nullptr, 0, true,
                nullptr, nullptr, -1, -1, nullptr, nullptr, nullptr, 0, true,
                0, nullptr, true, nullptr, nullptr, nullptr, false, &request);
          },
          py::arg("compile_config"), py::arg("args"), py::arg("cache"),
          py::arg("outer_predicate"), py::arg("outer_counter"),
          py::arg("inner_predicates"), py::arg("inner_counters"),
          py::arg("outer_condition_dispatch_count"),
          py::arg("inner_boundaries"), py::arg("outer_max_iterations"),
          py::arg("inner_max_iterations"), py::arg("outer_status"),
          py::arg("inner_statuses"),
          py::arg("allow_device_update") = true,
          py::arg("execution_route") = "auto")
      .def("_cuda_conditional_body_eligible",
           &aot::CompiledGraph::cuda_conditional_body_eligible)
      .def("jit_run_conditional_cuda_cached",
           [jit_run_graph](aot::CompiledGraph *self,
                           const CompileConfig &compile_config,
                           const py::dict &pyargs,
                           aot::CompiledGraphJITCache &cache,
                           Ndarray &selector,
                           const std::vector<int> &branch_dispatch_counts,
                           int conditional_type, int default_branch) {
             return jit_run_graph(
                 self, compile_config, pyargs, &cache, nullptr, 0, true,
                 &selector, &branch_dispatch_counts, conditional_type,
                 default_branch);
           },
           py::arg("compile_config"), py::arg("args"), py::arg("cache"),
           py::arg("selector"), py::arg("branch_dispatch_counts"),
           py::arg("conditional_type"), py::arg("default_branch") = -1)
      .def("jit_run_conditional_cuda_masked_cached",
           [jit_run_graph](aot::CompiledGraph *self,
                           const CompileConfig &compile_config,
                           const py::dict &pyargs,
                           aot::CompiledGraphJITCache &cache,
                           Ndarray &selector,
                           const std::vector<int> &branch_dispatch_counts,
                           int conditional_type, int default_branch) {
             return jit_run_graph(
                 self, compile_config, pyargs, &cache, nullptr, 0, true,
                 &selector, &branch_dispatch_counts, conditional_type,
                 default_branch, nullptr, nullptr, nullptr, 0, true, 0,
                 nullptr, true, nullptr, nullptr, nullptr,
                 /*cuda_masked_control=*/true);
           },
           py::arg("compile_config"), py::arg("args"), py::arg("cache"),
           py::arg("selector"), py::arg("branch_dispatch_counts"),
           py::arg("conditional_type"), py::arg("default_branch") = -1);
}

}  // namespace taichi::lang_bindings
