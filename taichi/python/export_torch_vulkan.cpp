#include "taichi/python/export_torch_vulkan.h"

#if defined(TI_WITH_VULKAN) && defined(TI_WITH_CUDA)
#include <algorithm>
#include <unordered_set>

#include "pybind11/stl.h"
#include "taichi/program/program.h"
#include "taichi/python/dlpack_compat.h"
#include "taichi/rhi/cuda/cuda_context.h"
#include "taichi/rhi/cuda/cuda_device.h"
#include "taichi/rhi/cuda/cuda_driver.h"
#include "taichi/rhi/interop/cuda_external_interop.h"
#include "taichi/rhi/interop/vulkan_cuda_interop.h"
#include "taichi/rhi/vulkan/vulkan_device.h"
#include "taichi/rhi/vulkan/vulkan_external_buffer.h"

namespace taichi {
namespace {
using namespace lang;
namespace dl = python::dlpack_abi;

// PyTorch's storage deleter may run after the Vulkan Program was reset.
// Its closure contains CUDA objects only, in reverse destruction order.
struct TensorLease {
  std::shared_ptr<cuda::CudaDevice> device;
  std::shared_ptr<CudaExternalAllocation> mapping;
  std::vector<int64_t> shape;
  dl::ManagedTensor tensor{};
};

class TorchVulkanBuffer
    : public std::enable_shared_from_this<TorchVulkanBuffer> {
 public:
  TorchVulkanBuffer(Program &program, Ndarray &array, int ordinal)
      : program_(program), device_(std::make_shared<cuda::CudaDevice>()) {
    auto guard = program.acquire_runtime_resource_submission_guard();
    vk_ = dynamic_cast<vulkan::VulkanDevice *>(program.get_compute_device());
    TI_ERROR_IF(
        !vk_ || array.owning_program() != &program,
        "Torch sharing requires an ndarray of the current Vulkan Program");
    void *torch_context = nullptr;
    CUDADriver::get_instance().context_get_current(&torch_context);
    auto &context = CUDAContext::get_instance();
    TI_ERROR_IF(!torch_context || torch_context != context.get_context() ||
                    ordinal != context.get_device(),
                "Torch and Forge must share the same CUDA primary context");
    // A Program's ordinary stream wrapper is retired on thread exit. Keep a
    // command pool on the same VkQueue for buffers shared across host threads.
    stream_ = std::make_unique<vulkan::VulkanStream>(
        *vk_, vk_->compute_queue(), vk_->compute_queue_family_index());
    storage_ =
        program.acquire_ndarray_external_lease(array.runtime_resource_handle());
    alloc_ = array.get_device_allocation();
    graphics_ = int(vk_->allocation_usage(alloc_) & AllocUsage::Vertex) != 0;
    interop_ = VulkanCudaExternalAllocation::create(vk_, device_.get(), alloc_);
    shape_.assign(array.total_shape().begin(), array.total_shape().end());
    const auto type = array.get_element_data_type();
    dtype_.code =
        is_real(type) ? dl::kFloat : (is_signed(type) ? dl::kInt : dl::kUInt);
    dtype_.bits = static_cast<uint8_t>(data_type_size(type) * 8);
    dtype_.lanes = 1;
  }

  py::capsule capsule() {
    TI_ERROR_IF(!interop_, "Shared buffer is closed");
    auto lease = std::make_unique<TensorLease>();
    lease->device = device_;
    lease->mapping = interop_->retain_cuda_mapping();
    lease->shape = shape_;
    auto &tensor = lease->tensor;
    tensor.dl_tensor = {
        device_->get_memory_addr(lease->mapping->cuda_allocation()),
        {dl::kCuda, lease->mapping->device_ordinal()},
        static_cast<int32_t>(shape_.size()),
        dtype_,
        lease->shape.data(),
        nullptr,
        0};
    tensor.manager_ctx = lease.get();
    tensor.deleter = [](dl::ManagedTensor *self) {
      delete static_cast<TensorLease *>(self->manager_ctx);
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

  py::bytes device_uuid() const {
    TI_ERROR_IF(!interop_, "Shared buffer is closed");
    const auto uuid = interop_->retain_cuda_mapping()->device_uuid();
    return py::bytes(reinterpret_cast<const char *>(uuid.data()), uuid.size());
  }

  void begin(uintptr_t stream_id) {
    begin_group(stream_id, {});
  }

  // All members use the same physical VkQueue. The first member lends its
  // binary semaphore pair to the epoch; the other mappings stay independent.
  void begin_group(uintptr_t stream_id,
                   std::vector<std::shared_ptr<TorchVulkanBuffer>> others) {
    TI_ERROR_IF(!interop_ || !group_leader_.expired() ||
                    interop_->access_state() !=
                        VulkanCudaExternalAllocation::AccessState::kVulkanOwned,
                "Shared buffer is closed or already acquired");
    auto guard = program_.acquire_runtime_resource_submission_guard();
    std::unordered_set<TorchVulkanBuffer *> unique;
    for (const auto &member : others) {
      TI_ERROR_IF(
          !member || member.get() == this ||
              !unique.insert(member.get()).second ||
              !member->group_leader_.expired() ||
              &member->program_ != &program_ || !member->interop_ ||
              member->interop_->access_state() !=
                  VulkanCudaExternalAllocation::AccessState::kVulkanOwned,
          "Grouped buffers must be distinct Vulkan-owned mappings of one "
          "Program");
    }
    const bool graphics = graphics_ || std::any_of(
        others.begin(), others.end(), [](const auto &b) { return b->graphics_; });
    // A graphics-only submission may still be pending without a compute list.
    // Bridge its completion onto the compute queue before signaling CUDA.
    if (graphics)
      program_.flush();
    else
      program_.flush_if_pending();
    // Publish even a deferred Forge batch before this stream signals CUDA.
    vk_->get_compute_stream()->flush_submission_batch();
    auto commands = transfer(false, others);
    auto self = weak_from_this();
    release_ = interop_->release_vulkan_to_cuda(*stream_, commands.get());
    members_ = std::move(others);
    for (const auto &member : members_) {
      member->group_leader_ = self;
    }
    cuda_stream_ = ExternalStreamDomain::cuda(
        interop_->identity(), stream_id ? stream_id : 1,
        reinterpret_cast<void *>(stream_id));
    try {
      interop_->acquire_for_consumer(cuda_stream_);
    } catch (...) {
      // No consumer work was admitted. Drain the published release on the
      // default stream and restore the whole group before reporting failure.
      cuda_stream_ =
          ExternalStreamDomain::cuda(interop_->identity(), 1, nullptr);
      interop_->acquire_for_consumer(cuda_stream_);
      end();
      throw;
    }
  }

  void end() {
    using State = VulkanCudaExternalAllocation::AccessState;
    TI_ERROR_IF(!interop_ ||
                    (interop_->access_state() != State::kCudaOwned &&
                     interop_->access_state() != State::kAwaitingVulkanAcquire),
                "CUDA access must end on its acquiring buffer");
    auto guard = program_.acquire_runtime_resource_submission_guard();
    auto commands = transfer(true, members_);
    if (interop_->access_state() == State::kCudaOwned)
      interop_->release_from_consumer(cuda_stream_);
    interop_->acquire_vulkan_from_cuda(*stream_, commands.get());
    if (graphics_ || std::any_of(members_.begin(), members_.end(),
                                 [](const auto &b) { return b->graphics_; })) {
      // The external acquire lives on a separate wrapper of the compute queue.
      // Give an immediately following graphics pass a tracked predecessor.
      program_.enqueue_compute_op_lambda(
          [](Device *, CommandList *list) { list->memory_barrier(); }, {});
    }
    program_.mark_runtime_submission_pending();
    for (const auto &member : members_) {
      member->group_leader_.reset();
    }
    members_.clear();
  }

  void close() {
    if (!interop_)
      return;
    // Program reset can invalidate any member first. Submit the acquire of
    // every member before retiring its first allocation or command pool.
    if (auto leader = group_leader_.lock())
      leader->end();
    if (!members_.empty())
      end();
    // Escaped Torch slices become the sole users after close. Publish even
    // Vulkan writes queued since the last Torch scope before retiring its
    // final CUDA wait and the binary semaphore pair.
    if (interop_->access_state() ==
        VulkanCudaExternalAllocation::AccessState::kVulkanOwned)
      begin(0);
    interop_->close();
    TI_ERROR_IF(release_ && !release_->wait(),
                "Could not retire the shared Vulkan command pool");
    release_.reset();
    interop_.reset();
    stream_.reset();
    storage_ = {};
  }

 private:
  std::unique_ptr<CommandList> transfer(
      bool acquire,
      const std::vector<std::shared_ptr<TorchVulkanBuffer>> &others) {
    auto [list, status] = stream_->new_command_list_unique();
    TI_ERROR_IF(status != RhiResult::success || !list,
                "Cannot record external queue-family transfer");
    auto &commands = static_cast<vulkan::VulkanCommandList &>(*list);
    auto barrier = [&](const TorchVulkanBuffer &buffer) {
      const bool concurrent = buffer.graphics_ &&
          vk_->compute_queue_family_index() != vk_->graphics_queue_family_index();
      vulkan::record_external_buffer_ownership(
          commands, vk_->get_vkbuffer(buffer.alloc_), VK_WHOLE_SIZE, acquire,
          concurrent ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE);
    };
    barrier(*this);
    for (const auto &member : others) {
      barrier(*member);
    }
    return std::move(list);
  }
  Program &program_;
  bool graphics_{false};
  vulkan::VulkanDevice *vk_;
  std::unique_ptr<vulkan::VulkanStream> stream_;
  StreamSemaphore release_;
  std::vector<std::shared_ptr<TorchVulkanBuffer>> members_;
  std::weak_ptr<TorchVulkanBuffer> group_leader_;
  std::shared_ptr<cuda::CudaDevice> device_;
  Program::NdarrayResourceLease storage_;
  DeviceAllocation alloc_{};
  std::shared_ptr<VulkanCudaExternalAllocation> interop_;
  ExternalStreamDomain cuda_stream_{};
  std::vector<int64_t> shape_;
  dl::DataType dtype_{};
};
}  // namespace

void export_torch_vulkan(py::module &m) {
  m.def("_torch_vulkan_device_caps", [](Program &program) {
    auto *device =
        dynamic_cast<vulkan::VulkanDevice *>(program.get_compute_device());
    if (!device)
      throw std::invalid_argument(
          "Torch Vulkan capabilities require a Vulkan Program");
    const auto &props = device->get_vk_physical_device_props();
    py::dict result;
    result["vendor_id"] = props.vendorID;
    result["device_name"] = props.deviceName;
    result["external_memory"] = device->vk_caps().external_memory;
    result["external_semaphore"] = device->vk_caps().external_semaphore;
    result["graphics_buffers"] = props.vendorID == 0x10de &&
                                 device->graphics_queue() != VK_NULL_HANDLE &&
                                 device->vk_caps().external_memory &&
                                 device->vk_caps().external_semaphore;
    return result;
  });
  m.def(
      "_allocate_vulkan_shared_ndarray",
      [](Program &program, DataType dtype, const std::vector<int> &shape,
         bool graphics) {
        auto *device =
            dynamic_cast<vulkan::VulkanDevice *>(program.get_compute_device());
        TI_ERROR_IF(!device || !device->vk_caps().external_memory ||
                        !device->vk_caps().external_semaphore,
                    "Vulkan external memory and semaphore support required");
        TI_ERROR_IF(graphics && !device->graphics_queue(),
                    "Shared graphics buffers require a Vulkan graphics queue");
        return program.create_ndarray_with_allocator(
            dtype, shape, [&](size_t bytes) {
              DeviceAllocation alloc;
              const auto usage = graphics ? AllocUsage::Storage | AllocUsage::Vertex |
                                                AllocUsage::Index | AllocUsage::Uniform |
                                                AllocUsage::Indirect
                                          : AllocUsage::Storage;
              auto status = device->allocate_buffer(
                  {bytes, false, false, true, usage}, &alloc, !graphics);
              TI_ERROR_IF(status != RhiResult::success,
                          "Vulkan shared allocation failed");
              return alloc;
            });
      },
      py::arg("program"), py::arg("dtype"), py::arg("shape"),
      py::arg("graphics") = false, py::return_value_policy::reference);
  py::class_<TorchVulkanBuffer, std::shared_ptr<TorchVulkanBuffer>>(
      m, "_TorchVulkanBuffer")
      .def(py::init<Program &, Ndarray &, int>())
      .def("capsule", &TorchVulkanBuffer::capsule)
      .def_property_readonly("device_uuid", &TorchVulkanBuffer::device_uuid)
      .def("begin", &TorchVulkanBuffer::begin)
      .def("end", &TorchVulkanBuffer::end)
      .def("begin_group", &TorchVulkanBuffer::begin_group)
      .def("close", &TorchVulkanBuffer::close,
           py::call_guard<py::gil_scoped_release>());
}
}  // namespace taichi
#else
void taichi::export_torch_vulkan(py::module &) {
}
#endif
