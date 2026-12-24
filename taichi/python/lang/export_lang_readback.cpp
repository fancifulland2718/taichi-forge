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

void bind_program_readback(ProgramBinding &program) {
  program
      .def("copy_ndarrays_to_host",
           [](Program *program, const std::vector<Ndarray *> &srcs,
              const py::sequence &dsts, bool snapshot) {
             TI_ERROR_IF(
                 srcs.size() != static_cast<std::size_t>(py::len(dsts)),
                 "copy_ndarrays_to_host received {} sources and {} "
                 "destinations.",
                 srcs.size(), py::len(dsts));
             std::vector<const Ndarray *> const_srcs(srcs.begin(), srcs.end());
             std::vector<py::buffer_info> infos;
             std::vector<void *> host_ptrs;
             std::vector<std::size_t> bytes;
             infos.reserve(srcs.size());
             host_ptrs.reserve(srcs.size());
             bytes.reserve(srcs.size());
             for (std::size_t i = 0; i < srcs.size(); ++i) {
               py::buffer dst =
                   py::reinterpret_borrow<py::buffer>(dsts[py::int_(i)]);
               infos.push_back(dst.request());
               const py::buffer_info &info = infos.back();
               TI_ERROR_IF(
                   info.readonly,
                   "copy_ndarrays_to_host received a read-only buffer at "
                   "index {}.",
                   i);
               TI_ERROR_IF(
                   info.size < 0 || info.itemsize < 0,
                   "copy_ndarrays_to_host received an invalid buffer at "
                   "index {}.",
                   i);
               host_ptrs.push_back(info.ptr);
               bytes.push_back(static_cast<std::size_t>(info.size) *
                               static_cast<std::size_t>(info.itemsize));
             }
             py::gil_scoped_release release;
             program->copy_ndarrays_to_host(
                 const_srcs.data(), host_ptrs.data(), bytes.data(),
                 const_srcs.size(), snapshot);
           },
           py::arg("sources"), py::arg("destinations"), py::kw_only(),
           py::arg("snapshot") = false)
      .def(
          "_snapshot_dense_state",
          [](Program *program,
             const std::vector<std::tuple<int, uint64_t, uint64_t>> &roots,
             const std::vector<Ndarray *> &arrays) {
            std::vector<SNodeTreeDependency> dependencies;
            for (const auto &[id, generation, layout] : roots) {
              dependencies.push_back({id, generation, layout});
            }
            Program::DenseStateSnapshot snapshot;
            {
              py::gil_scoped_release release;
              snapshot = program->snapshot_dense_state(
                  dependencies,
                  std::vector<const Ndarray *>(arrays.begin(), arrays.end()));
            }
            auto payloads = [](const auto &data) {
              py::list result;
              for (const auto &bytes : data) {
                result.append(
                    py::bytes(reinterpret_cast<const char *>(bytes.data()),
                              bytes.size()));
              }
              return result;
            };
            py::dict result;
            result["roots"] = payloads(snapshot.roots);
            result["arrays"] = payloads(snapshot.arrays);
            return result;
          },
          py::arg("roots"), py::arg("arrays"))
      .def("_snapshot_snode_tree_dependencies",
           [](Program *program, const std::vector<int> &ids) {
             py::list result;
             for (const auto &dependency :
                  program->snapshot_snode_tree_dependencies(ids)) {
               result.append(py::make_tuple(dependency.tree_id,
                                            dependency.generation,
                                            dependency.layout_fingerprint));
             }
             return result;
           })
      .def("copy_graph_observations_to_host",
           [](Program *program, const std::vector<Ndarray *> &srcs,
              const py::sequence &dsts) {
             TI_ERROR_IF(
                 srcs.size() != static_cast<std::size_t>(py::len(dsts)),
                 "copy_graph_observations_to_host received {} sources and {} "
                 "destinations.",
                 srcs.size(), py::len(dsts));
             std::vector<const Ndarray *> const_srcs(srcs.begin(), srcs.end());
             std::vector<py::buffer_info> infos;
             std::vector<void *> host_ptrs;
             std::vector<std::size_t> bytes;
             infos.reserve(srcs.size());
             host_ptrs.reserve(srcs.size());
             bytes.reserve(srcs.size());
             for (std::size_t i = 0; i < srcs.size(); ++i) {
               py::buffer dst =
                   py::reinterpret_borrow<py::buffer>(dsts[py::int_(i)]);
               infos.push_back(dst.request());
               const py::buffer_info &info = infos.back();
               TI_ERROR_IF(
                   info.readonly,
                   "copy_graph_observations_to_host received a read-only "
                   "buffer at index {}.",
                   i);
               TI_ERROR_IF(
                   info.size < 0 || info.itemsize < 0,
                   "copy_graph_observations_to_host received an invalid "
                   "buffer at index {}.",
                   i);
               host_ptrs.push_back(info.ptr);
               bytes.push_back(static_cast<std::size_t>(info.size) *
                               static_cast<std::size_t>(info.itemsize));
             }
             py::gil_scoped_release release;
             program->copy_graph_observations_to_host(
                 const_srcs.data(), host_ptrs.data(), bytes.data(),
                 const_srcs.size());
           })
      .def("_copy_host_readable_graph_observations_to_host",
           [](Program *program, const std::vector<Ndarray *> &srcs,
              const py::sequence &dsts) {
             TI_ERROR_IF(
                 srcs.size() != static_cast<std::size_t>(py::len(dsts)),
                 "Host-readable Graph observation received {} sources and {} "
                 "destinations.",
                 srcs.size(), py::len(dsts));
             std::vector<const Ndarray *> const_srcs(srcs.begin(), srcs.end());
             std::vector<py::buffer_info> infos;
             std::vector<void *> host_ptrs;
             std::vector<std::size_t> bytes;
             infos.reserve(srcs.size());
             host_ptrs.reserve(srcs.size());
             bytes.reserve(srcs.size());
             for (std::size_t i = 0; i < srcs.size(); ++i) {
               py::buffer dst =
                   py::reinterpret_borrow<py::buffer>(dsts[py::int_(i)]);
               infos.push_back(dst.request());
               const py::buffer_info &info = infos.back();
               TI_ERROR_IF(
                   info.readonly,
                   "Host-readable Graph observation received a read-only "
                   "buffer at index {}.",
                   i);
               TI_ERROR_IF(
                   info.size < 0 || info.itemsize < 0,
                   "Host-readable Graph observation received an invalid "
                   "buffer at index {}.",
                   i);
               host_ptrs.push_back(info.ptr);
               bytes.push_back(static_cast<std::size_t>(info.size) *
                               static_cast<std::size_t>(info.itemsize));
             }
             py::gil_scoped_release release;
             program->copy_host_readable_graph_observations_to_host(
                 const_srcs.data(), host_ptrs.data(), bytes.data(),
                 const_srcs.size());
           })
      .def("_create_cuda_graph_observation_readback",
           &Program::create_cuda_graph_observation_readback,
           py::arg("bytes"))
      .def("_destroy_cuda_graph_observation_readback",
           &Program::destroy_cuda_graph_observation_readback,
           py::arg("handle"))
      .def(
          "_enqueue_cuda_graph_observation_readback",
          [](Program *program, std::uint64_t handle,
             const std::vector<Ndarray *> &srcs) {
            std::vector<const Ndarray *> const_srcs(srcs.begin(), srcs.end());
            std::vector<std::size_t> bytes;
            bytes.reserve(srcs.size());
            for (const Ndarray *src : srcs) {
              TI_ERROR_IF(!src,
                          "CUDA Graph observation received a null source.");
              bytes.push_back(src->get_nelement() * src->get_element_size());
            }
            py::gil_scoped_release release;
            program->enqueue_cuda_graph_observation_readback(
                handle, const_srcs.data(), bytes.data(), const_srcs.size());
          },
          py::arg("handle"), py::arg("sources"))
      .def(
          "_copy_cuda_graph_observation_readback_to_host",
          [](Program *program, std::uint64_t handle,
             const py::sequence &dsts) {
            std::vector<py::buffer_info> infos;
            std::vector<void *> host_ptrs;
            std::vector<std::size_t> bytes;
            const std::size_t count = static_cast<std::size_t>(py::len(dsts));
            infos.reserve(count);
            host_ptrs.reserve(count);
            bytes.reserve(count);
            for (std::size_t i = 0; i < count; ++i) {
              py::buffer dst =
                  py::reinterpret_borrow<py::buffer>(dsts[py::int_(i)]);
              infos.push_back(dst.request());
              const py::buffer_info &info = infos.back();
              TI_ERROR_IF(info.readonly,
                          "CUDA Graph observation received a read-only "
                          "destination at index {}.",
                          i);
              TI_ERROR_IF(info.size < 0 || info.itemsize < 0,
                          "CUDA Graph observation received an invalid "
                          "destination at index {}.",
                          i);
              host_ptrs.push_back(info.ptr);
              bytes.push_back(static_cast<std::size_t>(info.size) *
                              static_cast<std::size_t>(info.itemsize));
            }
            py::gil_scoped_release release;
            program->copy_cuda_graph_observation_readback_to_host(
                handle, host_ptrs.data(), bytes.data(), count);
          },
          py::arg("handle"), py::arg("destinations"))
      .def("_graph_observation_staging_stats", [](Program *program) {
        const auto stats = program->graph_observation_staging_statistics();
        py::dict result;
        result["persistent_bytes"] = stats.persistent_bytes;
        result["allocations"] = stats.allocations;
        result["reuses"] = stats.reuses;
        result["packed_batches"] = stats.packed_batches;
        result["direct_batches"] = stats.direct_batches;
        result["fallback_batches"] = stats.fallback_batches;
        result["packed_payload_bytes"] = stats.packed_payload_bytes;
        result["completion_attached_batches"] =
            stats.completion_attached_batches;
        result["completion_attached_bytes"] =
            stats.completion_attached_bytes;
        return result;
      });
}

}  // namespace taichi::lang_bindings
