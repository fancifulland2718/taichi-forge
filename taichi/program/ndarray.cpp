#include <cmath>
#include <numeric>

#include "taichi/program/ndarray.h"
#include "taichi/program/program.h"
#include "fp16.h"

#ifdef TI_WITH_LLVM
#include "taichi/runtime/llvm/llvm_context.h"
#include "taichi/runtime/program_impls/llvm/llvm_program.h"
#endif

namespace taichi::lang {

namespace {

size_t flatten_index(const std::vector<int> &shapes,
                     const std::vector<int> &indices) {
  size_t ind = 0;
  for (int i = 0; i < indices.size(); i++) {
    ind = ind * shapes[i] + indices[i];
  }
  return ind;
}
}  // namespace

Ndarray::Ndarray(Program *prog,
                 const DataType type,
                 const std::vector<int> &shape,
                 ExternalArrayLayout layout,
                 const DebugInfo &dbg_info,
                 bool host_read)
    : Ndarray(prog, type, shape, layout, dbg_info, host_read, {}) {
}

Ndarray::Ndarray(Program *prog,
                 const DataType type,
                 const std::vector<int> &shape_,
                 ExternalArrayLayout layout_,
                 const DebugInfo &dbg_info_,
                 bool host_read,
                 const std::function<DeviceAllocation(std::size_t)> &allocator)
    : Ndarray(prog, type, shape_, layout_, dbg_info_, host_read, allocator,
              /*zero_fill=*/true) {
}

Ndarray::Ndarray(Program *prog,
                 const DataType type,
                 const std::vector<int> &shape_,
                 ExternalArrayLayout layout_,
                 const DebugInfo &dbg_info_,
                 bool host_read,
                 const std::function<DeviceAllocation(std::size_t)> &allocator,
                 bool zero_fill)
    : dtype(type),
      shape(shape_),
      layout(layout_),
      dbg_info(dbg_info_),
      nelement_(std::accumulate(std::begin(shape_),
                                std::end(shape_),
                                1,
                                std::multiplies<>())),
      element_size_(data_type_size(dtype)),
      prog_(prog),
      host_readable_(host_read) {
  // Now that we have two shapes which may be concatenated differently
  // depending on layout, total_shape_ comes handy.
  total_shape_ = shape;
  auto element_shape = data_type_shape(dtype);
  if (layout == ExternalArrayLayout::kAOS) {
    total_shape_.insert(total_shape_.end(), element_shape.begin(),
                        element_shape.end());
  } else if (layout == ExternalArrayLayout::kSOA) {
    total_shape_.insert(total_shape_.begin(), element_shape.begin(),
                        element_shape.end());
  }
  auto total_num_scalar =
      std::accumulate(std::begin(total_shape_), std::end(total_shape_), 1LL,
                      std::multiplies<>());
  if (total_num_scalar > std::numeric_limits<int>::max()) {
    ErrorEmitter(
        TaichiIndexWarning(), &dbg_info,
        "Ndarray index might be out of int32 boundary but int64 indexing is "
        "not supported yet.");
  }
  AllocUsage usage = AllocUsage::Storage;
  if (prog->compile_config().arch == Arch::vulkan) {
    // Vulkan ndarrays are the common zero-copy storage exchanged between
    // kernels and low-level native commands. Vertex/index capability changes
    // only VkBuffer usage flags, not allocation size or the ndarray ABI, and
    // avoids provider-owned staging buffers for graphics draws.
    usage = usage | AllocUsage::Indirect | AllocUsage::Vertex |
            AllocUsage::Index | AllocUsage::Uniform;
  }
  std::size_t allocation_bytes = element_size_ * nelement_;
  if (zero_fill && prog->compile_config().arch == Arch::vulkan) {
    // vkCmdFillBuffer writes whole words. Pad only the backing allocation;
    // the ndarray's shape and accessible byte range remain the logical size.
    TI_ERROR_IF(allocation_bytes > std::numeric_limits<std::size_t>::max() - 3,
                "Vulkan ndarray allocation size overflow");
    allocation_bytes = (allocation_bytes + 3) & ~std::size_t(3);
  }
  if (allocator) {
    TI_ERROR_IF(host_read,
                "Graph storage allocator cannot supply host readback storage");
    ndarray_alloc_ = allocator(allocation_bytes);
  } else if (host_read) {
    ndarray_alloc_ = prog->allocate_host_read_memory_on_device(
        nelement_ * element_size_, usage);
  } else {
    ndarray_alloc_ = prog->allocate_memory_on_device(
        allocation_bytes, prog->result_buffer, usage, zero_fill);
  }
}

Ndarray::Ndarray(DeviceAllocation &devalloc,
                 const DataType type,
                 const std::vector<int> &shape,
                 ExternalArrayLayout layout,
                 const DebugInfo &dbg_info)
    : ndarray_alloc_(devalloc),
      dtype(type),
      shape(shape),
      layout(layout),
      dbg_info(dbg_info),
      nelement_(std::accumulate(std::begin(shape),
                                std::end(shape),
                                1,
                                std::multiplies<>())),
      element_size_(data_type_size(dtype)) {
  // When element_shape is specified but layout is not, default layout is AOS.
  auto element_shape = data_type_shape(dtype);
  if (!element_shape.empty() && layout == ExternalArrayLayout::kNull) {
    layout = ExternalArrayLayout::kAOS;
  }
  // Now that we have two shapes which may be concatenated differently
  // depending on layout, total_shape_ comes handy.
  total_shape_ = shape;
  if (layout == ExternalArrayLayout::kAOS) {
    total_shape_.insert(total_shape_.end(), element_shape.begin(),
                        element_shape.end());
  } else if (layout == ExternalArrayLayout::kSOA) {
    total_shape_.insert(total_shape_.begin(), element_shape.begin(),
                        element_shape.end());
  }
  auto total_num_scalar =
      std::accumulate(std::begin(total_shape_), std::end(total_shape_), 1LL,
                      std::multiplies<>());
  if (total_num_scalar > std::numeric_limits<int>::max()) {
    ErrorEmitter(
        TaichiIndexWarning(), &dbg_info,
        "Ndarray index might be out of int32 boundary but int64 indexing is "
        "not supported yet.");
  }
}

Ndarray::Ndarray(DeviceAllocation &devalloc,
                 const DataType type,
                 const std::vector<int> &shape,
                 const std::vector<int> &element_shape,
                 ExternalArrayLayout layout,
                 const DebugInfo &dbg_info)
    : Ndarray(devalloc,
              TypeFactory::create_tensor_type(element_shape, type),
              shape,
              layout,
              dbg_info) {
  TI_ASSERT(type->is<PrimitiveType>());
}

Ndarray::~Ndarray() {
  if (prog_) {
    // prog_->flush();
    ndarray_alloc_.device->dealloc_memory(ndarray_alloc_);
  }
}

intptr_t Ndarray::get_device_allocation_ptr_as_int() const {
  // taichi's own ndarray's ptr points to its |DeviceAllocation| on the
  // specified device. Note that torch-based ndarray's ptr is a raw ptr but
  // we'll get rid of it soon.
  return reinterpret_cast<intptr_t>(&ndarray_alloc_);
}

DeviceAllocation Ndarray::get_device_allocation() const {
  return ndarray_alloc_;
}

std::vector<int> Ndarray::get_element_shape() const {
  return data_type_shape(dtype);
}

DataType Ndarray::get_element_data_type() const {
  if (dtype->is<TensorType>()) {
    return dtype->cast<TensorType>()->get_element_type();
  }
  return dtype;
}

std::size_t Ndarray::get_element_size() const {
  return element_size_;
}

std::size_t Ndarray::get_nelement() const {
  return nelement_;
}

TypedConstant Ndarray::read(const std::vector<int> &I) const {
  prog_->synchronize();
  size_t index = flatten_index(total_shape_, I);
  size_t size = data_type_size(get_element_data_type());
  TypedConstant data(get_element_data_type());
  const auto arch = prog_->compile_config().arch;
  if (arch_is_cpu(arch) || arch == Arch::cuda) {
    auto src = ndarray_alloc_.get_ptr(index * size);
    void *dst = &data.value_bits;
    const auto res = src.device->readback_data(&src, &dst, &size);
    TI_ERROR_IF(res != RhiResult::success, "{} ndarray read failed: {}",
                arch == Arch::cuda ? "CUDA" : "CPU", res);
  } else {
    taichi::lang::Device::AllocParams alloc_params;
    alloc_params.host_write = false;
    alloc_params.host_read = true;
    alloc_params.size = size;
    alloc_params.usage = AllocUsage::Storage;
    auto [staging_buf_, res] =
        this->ndarray_alloc_.device->allocate_memory_unique(alloc_params);
    TI_ASSERT(res == RhiResult::success);
    staging_buf_->device->memcpy_internal(
        staging_buf_->get_ptr(),
        this->ndarray_alloc_.get_ptr(/*offset=*/index * size), size);

    void *device_arr_ptr{nullptr};
    TI_ASSERT(staging_buf_->device->map(*staging_buf_, &device_arr_ptr) ==
              RhiResult::success);

    std::memcpy(&data.value_bits, device_arr_ptr, size);
    staging_buf_->device->unmap(*staging_buf_);
  }

  if (get_element_data_type()->is_primitive(PrimitiveTypeID::f16)) {
    float float32 = fp16_ieee_to_fp32_value(data.val_u16);
    data.val_f32 = float32;
  }
  return data;
}

void Ndarray::write(const std::vector<int> &I, TypedConstant val) const {
  if (get_element_data_type()->is_primitive(PrimitiveTypeID::f16)) {
    uint16_t float16 = fp16_ieee_from_fp32_value(val.val_f32);
    val.value_bits = float16;
  }

  const size_t bytes = data_type_size(get_element_data_type());
  write_bytes(flatten_index(total_shape_, I) * bytes, &val.value_bits, bytes);
}

void Ndarray::write_element(const std::vector<int> &indices,
                            const void *data,
                            std::size_t bytes) const {
  TI_ERROR_IF(layout != ExternalArrayLayout::kAOS || !data ||
                  bytes != element_size_ || indices.size() != shape.size(),
              "Expected one complete packed ndarray element");
  for (size_t i = 0; i < indices.size(); ++i) {
    TI_ERROR_IF(indices[i] < 0 || indices[i] >= shape[i],
                "Ndarray index {} outside dimension {} of size {}",
                indices[i], i, shape[i]);
  }
  write_bytes(flatten_index(shape, indices) * bytes, data, bytes);
}

void Ndarray::write_bytes(std::size_t offset,
                          const void *data,
                          std::size_t bytes) const {
  const auto arch = prog_->compile_config().arch;
  if (arch_is_cpu(arch) || arch == Arch::cuda) {
    // Order the host overwrite after pending work on all execution domains.
    // CUDA upload_data waits for its own copy, including pageable sources.
    prog_->synchronize();
    auto dst = ndarray_alloc_.get_ptr(offset);
    const auto res = dst.device->upload_data(&dst, &data, &bytes);
    TI_ERROR_IF(res != RhiResult::success, "{} ndarray write failed: {}",
                arch == Arch::cuda ? "CUDA" : "CPU", res);
    return;
  }

  if (arch == Arch::vulkan && bytes == sizeof(uint32_t) &&
      offset % sizeof(uint32_t) == 0) {
    // A single aligned word can be recorded inline, with no staging buffer.
    uint32_t word;
    std::memcpy(&word, data, sizeof(word));
    const auto dst = ndarray_alloc_.get_ptr(offset);
    prog_->enqueue_compute_op_lambda(
        [dst, word](Device *, CommandList *cmd) {
          cmd->buffer_fill(dst, sizeof(word), word);
          cmd->buffer_barrier(dst, sizeof(word));
        },
        {});
    prog_->synchronize();
    return;
  }

  taichi::lang::Device::AllocParams alloc_params;
  alloc_params.host_write = true;
  alloc_params.host_read = false;
  alloc_params.size = bytes;
  alloc_params.usage = AllocUsage::Storage;
  auto [staging_buf_, res] =
      this->ndarray_alloc_.device->allocate_memory_unique(alloc_params);
  TI_ASSERT(res == RhiResult::success);

  char *device_arr_ptr{nullptr};
  TI_ASSERT(staging_buf_->device->map(
                *staging_buf_, (void **)&device_arr_ptr) == RhiResult::success);

  TI_ASSERT(device_arr_ptr);
  std::memcpy(device_arr_ptr, data, bytes);

  staging_buf_->device->unmap(*staging_buf_);
  const DevicePtr dst = ndarray_alloc_.get_ptr(offset);
  const DevicePtr src = staging_buf_->get_ptr();
  if (arch == Arch::vulkan) {
    // Record after pending kernels and copies before making this host write
    // visible. An immediate RHI submission could overtake the open list.
    prog_->enqueue_compute_op_lambda(
        [dst, src, bytes](Device *, CommandList *cmd) {
          cmd->buffer_copy(dst, src, bytes);
          cmd->buffer_barrier(dst, bytes);
        },
        {});
  } else {
    staging_buf_->device->memcpy_internal(dst, src, bytes);
  }

  prog_->synchronize();
}

int64 Ndarray::read_int(const std::vector<int> &i) {
  return read(i).val_int();
}

uint64 Ndarray::read_uint(const std::vector<int> &i) {
  return read(i).val_uint();
}

float64 Ndarray::read_float(const std::vector<int> &i) {
  return read(i).val_float();
}

void Ndarray::write_int(const std::vector<int> &i, int64 val) {
  write(i, TypedConstant(get_element_data_type(), val));
}

void Ndarray::write_uint(const std::vector<int> &i, uint64 val) {
  write(i, TypedConstant(get_element_data_type(), val));
}

void Ndarray::write_float(const std::vector<int> &i, float64 val) {
  const auto dtype = get_element_data_type();
  if (dtype->is_primitive(PrimitiveTypeID::f32) && std::abs(val) < 0x1p-126) {
    // Program enables flush-to-zero for arithmetic. A narrowing cast here
    // would lose subnormal inputs before the device sees the stored bytes.
    // Round in units of the f32 spacing below the normal range. A carry
    // to 1 << 23 already encodes the smallest normal.
    const auto units = std::nearbyint(val * 0x1p149);
    TypedConstant stored(dtype);
    stored.val_u32 = static_cast<uint32>(std::abs(units)) |
                     (std::signbit(val) ? 0x80000000u : 0u);
    write(i, stored);
    return;
  }
  write(i, TypedConstant(dtype, val));
}

}  // namespace taichi::lang
