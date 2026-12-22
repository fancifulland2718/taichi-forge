#include "taichi/python/export_torch_cuda.h"

#ifdef TI_WITH_CUDA
#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>

#include "taichi/analysis/graph_kernel_metadata.h"
#include "taichi/analysis/range_dispatch.h"
#include "taichi/ir/transforms.h"
#include "taichi/program/kernel.h"
#include "taichi/program/launch_context_builder.h"
#define TI_RUNTIME_HOST
#include "taichi/program/context.h"
#undef TI_RUNTIME_HOST
#include "taichi/program/program.h"
#include "taichi/python/dlpack_compat.h"
#include "taichi/rhi/cuda/cuda_context.h"
#include "taichi/rhi/cuda/cuda_device.h"
#include "taichi/rhi/cuda/cuda_driver.h"
#include "taichi/runtime/program_impls/llvm/llvm_program.h"

namespace taichi {
namespace {
using namespace lang;
namespace dl = python::dlpack_abi;

// No Python objects, Program pointer, or borrowed shape metadata may escape
// into a Tensor storage deleter. It can run after reset on a different thread.
struct CudaTensorLease {
  std::shared_ptr<void> storage;
  std::vector<std::int64_t> shape;
  dl::ManagedTensor tensor{};
};

// Some ordinary CUDA kernels use block barriers or warp shuffles. These
// rightly block Graph transformations, but cannot write an array argument.
// Reuse the whole-array analysis on a private, non-executable IR copy. Only
// a flat write set can escape this query, never a scheduling/fusion proof.
py::object collective_write_slots(Program &program, Kernel &kernel) {
  auto guard = program.acquire_snode_tree_lifecycle_read_guard();
  if (kernel.program != &program || kernel.arch != Arch::cuda ||
      kernel.autodiff_mode != AutodiffMode::kNone || !kernel.ir ||
      !kernel.ir_is_ast() || !kernel.rets.empty())
    return py::none();
  auto ir = irpass::analysis::clone(kernel.ir.get());
  irpass::compile_to_offloads(ir.get(), program.compile_config(), &kernel,
                              /*verbose=*/false, AutodiffMode::kNone,
                              /*ad_use_stack=*/true, /*start_from_ast=*/true,
                              /*graph_metadata=*/nullptr,
                              /*stop_before_offload=*/true);
  auto calls = irpass::analysis::gather_statements(ir.get(), [](Stmt *stmt) {
    auto *call = stmt->cast<InternalFuncStmt>();
    if (!call)
      return false;
    // The warp vote takes a scalar mask and predicate and cannot access
    // arrays. This is only a write-set proof, independent of eligibility
    // for empty-block elision or any other scheduling decision.
    return is_cuda_local_collective(*call) ||
           (!call->with_runtime_context &&
            call->func_name == "cuda_any_sync_i32" &&
            call->ret_type == PrimitiveType::i32);
  });
  if (calls.empty())
    return py::none();
  // No simplification, pruning or codegen after substitution. All producers,
  // branches, loads, stores and atomics remain visible to the visitor.
  for (auto *call : calls) {
    if (call->ret_type != PrimitiveType::i32 &&
        call->ret_type != PrimitiveType::f32)
      return py::none();
    call->parent->replace_with(
        call, Stmt::make<ConstStmt>(TypedConstant(call->ret_type)));
  }
  auto summary = analyze_graph_kernel_metadata(ir.get(), &kernel);
  if (!summary.available || summary.opaque)
    return py::none();
  py::list writes;
  for (const auto &effect : summary.effects) {
    if (effect.resource_kind != "argument" || effect.arg_id.size() != 1 ||
        effect.is_grad)
      return py::none();
    if (effect.access != "read")
      writes.append(effect.arg_id[0]);
  }
  return writes;
}

// Keep address-free layouts for alternating frame sizes. A single kernel
// can also cycle through different compiled specializations as Forge and
// Torch exchange input and output roles.
// Always create a fresh context with its own definition lease. The ordinary
// setter generates the template with null pointers, before scalar binding.
// This object never retains a Tensor, device address, context or Kernel.
class TorchCudaArrayLayout {
 public:
  explicit TorchCudaArrayLayout(std::vector<int> slots) {
    for (int index : slots) {
      slots_.push_back({index});
      data_.push_back({index, TypeFactory::DATA_PTR_POS_IN_NDARRAY});
      grad_.push_back({index, TypeFactory::GRAD_PTR_POS_IN_NDARRAY});
    }
  }

  using Binding = std::tuple<uintptr_t, uint64, std::vector<int64>>;

  LaunchContextBuilder bind(py::object compiled,
                            const std::vector<Binding> &arrays) {
    return bind_arrays(compiled, arrays, {});
  }

  LaunchContextBuilder bind_mixed(py::object compiled, py::list inputs) {
    std::vector<Binding> arrays;
    std::vector<const Ndarray *> native;
    arrays.reserve(inputs.size());
    native.reserve(inputs.size());
    for (auto item : inputs) {
      if (py::isinstance<py::tuple>(item)) {
        arrays.push_back(item.cast<Binding>());
        native.push_back(nullptr);
      } else {
        auto &array = item.cast<const Ndarray &>();
        arrays.emplace_back(
            array.get_device_allocation_ptr_as_int(), array.get_nelement(),
            std::vector<int64>(array.shape.begin(), array.shape.end()));
        native.push_back(&array);
      }
    }
    return bind_arrays(compiled, arrays, native);
  }

  uint64 hits() const {
    return hits_;
  }

 private:
  LaunchContextBuilder bind_arrays(const py::object &compiled,
                                   const std::vector<Binding> &arrays,
                                   const std::vector<const Ndarray *> &native) {
    if (arrays.size() != slots_.size() || arrays.empty())
      throw py::value_error("Unexpected number of CUDA array arguments");
    auto &kernel = compiled.cast<Kernel &>();
    auto ctx = kernel.make_launch_context();
    auto *buffer = ctx.get_context().arg_buffer;
    const auto matches = [&](const Entry &entry) {
      if (!entry.kernel || !entry.kernel().is(compiled) ||
          entry.bytes.size() != ctx.arg_buffer_size)
        return false;
      for (size_t i = 0; i < arrays.size(); ++i) {
        if (entry.shapes[i] != std::get<2>(arrays[i]))
          return false;
      }
      return true;
    };
    // Keep the original two Torch layouts independent. For mixed calls
    // bound the working set by the Python signature cache size.
    auto &entries = native.empty() ? torch_ : mixed_;
    const size_t limit = native.empty() ? 2 : 8;
    auto found = std::find_if(entries.begin(), entries.end(), matches);
    if (found != entries.end()) {
      if (found != entries.begin())
        std::rotate(entries.begin(), found, found + 1);
      const auto &bytes = entries.front().bytes;
      std::memcpy(buffer, bytes.data(), bytes.size());
      ++hits_;
    } else {
      std::vector<std::vector<int64>> shapes;
      std::vector<int> offsets;
      for (size_t i = 0; i < arrays.size(); ++i) {
        const auto &shape = std::get<2>(arrays[i]);
        ctx.set_arg_external_array_with_shape(slots_[i], 0,
                                              std::get<1>(arrays[i]), shape);
        shapes.push_back(shape);
        offsets.push_back(ctx.args_type->get_element_offset(slots_[i]));
      }
      // Publish only after all ranks and indexing limits were checked.
      Entry next{py::weakref(compiled), std::move(shapes), std::move(offsets),
                 std::vector<char>(buffer, buffer + ctx.arg_buffer_size)};
      if (entries.size() == limit)
        entries.pop_back();
      entries.insert(entries.begin(), std::move(next));
    }
    for (size_t i = 0; i < arrays.size(); ++i) {
      const auto ptr = std::get<0>(arrays[i]);
      ctx.array_ptrs[data_[i]] = reinterpret_cast<void *>(ptr);
      ctx.array_ptrs[grad_[i]] = nullptr;
      ctx.set_array_runtime_size(slots_[i], std::get<1>(arrays[i]));
      // Both kinds use the same compact shape ABI. Rebind the storage
      // kind, size and generation even when the shape bytes were reused.
      // A Forge slot carries an opaque DeviceAllocation address and an
      // element count, never the Torch device pointer and byte count.
      const auto *array = native.empty() ? nullptr : native[i];
      using Allocation = LaunchContextBuilder::DevAllocType;
      const auto kind = array ? Allocation::kNdarray
                              : Allocation::kCudaDevicePointer;
      ctx.set_array_device_allocation_type(slots_[i], kind);
      if (array && array->owning_program()) {
        LaunchContextBuilder::NdarrayResourceRef ref;
        ref.arg_offset = entries.front().offsets[i];
        ref.owner = array->owning_program();
        ref.data = array;
        ref.data_handle = array->runtime_resource_handle();
        if (ref.owner != kernel.program || !ref.data_handle)
          throw py::value_error("Expected a live ndarray of this CUDA Program");
        // Each slot occurs once. Program validates these references at
        // submission just as it does for set_arg_ndarray().
        ctx.ndarray_ptrs.push_back(std::move(ref));
      }
    }
    return ctx;
  }

  uint64 hits_{0};
  std::vector<std::vector<int>> slots_, data_, grad_;
  struct Entry {
    py::object kernel;  // Weak reference to the exact compiled specialization.
    std::vector<std::vector<int64>> shapes;
    std::vector<int> offsets;
    std::vector<char> bytes;
  };
  std::vector<Entry> torch_, mixed_;
};

void check_torch_context(int ordinal) {
  void *current = nullptr;
  CUDADriver::get_instance().context_get_current(&current);
  auto &context = CUDAContext::get_instance();
  if (!current || current != context.get_context() ||
      ordinal != context.get_device() || context.is_vulkan_cig()) {
    throw py::value_error("Torch and Forge must share the CUDA primary context");
  }
}

py::capsule cuda_array_capsule(Program &program, Ndarray &array, int ordinal) {
  auto guard = program.acquire_runtime_resource_submission_guard();
  if (program.compile_config().arch != Arch::cuda) {
    throw py::value_error("Expected an ndarray of the current CUDA Program");
  }
  const Ndarray *view = &array;
  program.validate_ndarrays_for_external_submission(&view, 1);
  if (array.is_host_readable())
    throw py::value_error("Host readback storage cannot be exported to Torch");
  check_torch_context(ordinal);
  const auto type = array.get_element_data_type();
  if (type != PrimitiveType::f16 && type != PrimitiveType::f32 &&
      type != PrimitiveType::f64 && type != PrimitiveType::i8 &&
      type != PrimitiveType::i16 && type != PrimitiveType::i32 &&
      type != PrimitiveType::i64 && type != PrimitiveType::u8) {
    throw py::type_error("Unsupported Torch CUDA view scalar type");
  }
  auto lease = std::make_unique<CudaTensorLease>();
  lease->shape.assign(array.total_shape().begin(), array.total_shape().end());
  std::size_t bytes = data_type_size(type);
  for (auto extent : lease->shape) {
    if (extent <= 0 || bytes > std::numeric_limits<std::size_t>::max() / extent)
      throw py::value_error("Expected nonempty, representable CUDA dimensions");
    bytes *= extent;
  }
  if (bytes != array.get_element_size() * array.get_nelement())
    throw py::buffer_error("Torch CUDA views require compact ndarray storage");

  auto *executor = static_cast<LlvmProgramImpl *>(program.get_program_impl())
                       ->get_runtime_executor();
  lease->storage =
      executor->retain_cuda_array(array.get_device_allocation(), bytes);
  auto &tensor = lease->tensor;
  const auto code =
      is_real(type) ? dl::kFloat : (is_signed(type) ? dl::kInt : dl::kUInt);
  tensor.dl_tensor = {lease->storage.get(),
                      {dl::kCuda, ordinal},
                      static_cast<int32_t>(lease->shape.size()),
                      {static_cast<uint8_t>(code),
                       static_cast<uint8_t>(data_type_size(type) * 8), 1},
                      lease->shape.data(), nullptr, 0};
  tensor.manager_ctx = lease.get();
  tensor.deleter = [](dl::ManagedTensor *self) {
    delete static_cast<CudaTensorLease *>(self->manager_ctx);
  };
  py::capsule result(&tensor, "dltensor", [](PyObject *capsule) {
    if (PyCapsule_IsValid(capsule, "dltensor")) {
      auto *t = static_cast<dl::ManagedTensor *>(
          PyCapsule_GetPointer(capsule, "dltensor"));
      t->deleter(t);
    }
  });
  lease.release();
  return result;
}
}  // namespace

void export_torch_cuda(py::module &m) {
  py::class_<TorchCudaArrayLayout>(m, "_TorchCudaArrayLayout")
      .def(py::init<std::vector<int>>())
      .def("bind", &TorchCudaArrayLayout::bind)
      .def("bind_mixed", &TorchCudaArrayLayout::bind_mixed)
      .def_property_readonly("hits", &TorchCudaArrayLayout::hits);
  m.def("_torch_cuda_collective_write_slots", &collective_write_slots);
  m.def("_check_torch_cuda_context", &check_torch_context);
  m.def("_torch_cuda_array_capsule", &cuda_array_capsule);
  // Scheduling only. The ordinary batch retains the array for submission.
  m.def("_cuda_ndarray_span", [](lang::Program &program, lang::Ndarray &array) {
    auto guard = program.acquire_runtime_resource_submission_guard();
    if (program.compile_config().arch != Arch::cuda)
      throw py::value_error("Expected a CUDA Program");
    const lang::Ndarray *view = &array;
    program.validate_ndarrays_for_external_submission(&view, 1);
    const auto allocation = array.get_device_allocation();
    auto *device = dynamic_cast<lang::cuda::CudaDevice *>(allocation.device);
    if (!device)
      throw py::value_error("Expected CUDA device storage");
    auto *ptr = device->get_memory_addr(allocation);
    const auto size = array.get_element_size() * array.get_nelement();
    if (!ptr && size)
      throw py::value_error("Missing CUDA ndarray allocation");
    return py::make_tuple(reinterpret_cast<std::uintptr_t>(ptr), size);
  });
}
}  // namespace taichi
#else
void taichi::export_torch_cuda(py::module &) {
}
#endif
