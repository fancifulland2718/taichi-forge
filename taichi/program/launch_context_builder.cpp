#include <algorithm>
#include <cstring>
#include <limits>

#include <taichi/program/launch_context_builder.h>
#include "taichi/program/program.h"
#include "taichi/runtime/texture_storage.h"
#include "taichi/runtime/texture_collection.h"
#define TI_RUNTIME_HOST
#include <taichi/program/context.h>
#undef TI_RUNTIME_HOST
#include "taichi/system/profiler.h"
#include "taichi/system/profiler_annotation.h"
#include "fp16.h"

namespace taichi::lang {

namespace {
template <typename T>
inline std::vector<T> concatenate_vector(const std::vector<T> &lhs,
                                         const std::vector<T> &rhs) {
  std::vector<T> result;
  result.assign(lhs.begin(), lhs.end());
  result.insert(result.end(), rhs.begin(), rhs.end());
  return result;
}
}  // namespace

LaunchContextBuilder::LaunchContextBuilder(CallableBase *kernel,
                                           bool cpu_bounded_range)
    : kernel_(kernel),
      owned_ctx_(std::make_unique<RuntimeContext>()),
      ctx_(owned_ctx_.get()),
      arg_buffer_(std::make_unique<char[]>(
          (cpu_bounded_range ? sizeof(CpuBoundedRangeBinding) : 0) +
          kernel->args_size)),
      result_buffer_(std::make_unique<char[]>(kernel->ret_size)),
      ret_type_(kernel->ret_type),
      has_cpu_bounded_range_binding_(cpu_bounded_range),
      arg_buffer_size(kernel->args_size),
      args_type(kernel->args_type),
      result_buffer_size(kernel->ret_size) {
  TI_COMPILE_PROFILER("launch_context_builder_ctor");
  ctx_->result_buffer = (uint64 *)result_buffer_.get();
  ctx_->arg_buffer = arg_buffer_.get() +
                     (cpu_bounded_range ? sizeof(CpuBoundedRangeBinding) : 0);
  if (const auto *label = current_dispatch_label()) {
    dispatch_label_ = *label;
  }
}

void LaunchContextBuilder::bind_cuda_task_execution_plan(
    const std::string &identity,
    const CudaTaskExecutionPlanDigest &content_digest,
    const std::vector<std::string> &task_kinds,
    const std::vector<int> &grid_residency_waves,
    const std::vector<int> &range_work_per_thread_targets,
    const std::vector<int> &sparse_list_policies) {
  cuda_task_execution_plan_identity_ = &identity;
  cuda_task_execution_plan_content_digest_ = &content_digest;
  cuda_task_execution_plan_kinds_ = &task_kinds;
  cuda_task_grid_residency_waves_ = &grid_residency_waves;
  cuda_task_range_work_per_thread_targets_ =
      &range_work_per_thread_targets;
  cuda_task_sparse_list_policies_ = &sparse_list_policies;
}

void LaunchContextBuilder::set_cpu_bounded_range(void *extent,
                                                 std::int32_t capacity) {
  TI_ASSERT(has_cpu_bounded_range_binding_);
  TI_ASSERT(extent != nullptr);
  TI_ASSERT(capacity > 0);
  auto *binding = reinterpret_cast<CpuBoundedRangeBinding *>(
      ctx_->arg_buffer - sizeof(CpuBoundedRangeBinding));
  binding->extent = reinterpret_cast<std::uintptr_t>(extent);
  binding->capacity = capacity;
  binding->reserved = 0;
}

std::size_t LaunchContextBuilder::arg_buffer_prefix_size() const noexcept {
  return has_cpu_bounded_range_binding_ ? sizeof(CpuBoundedRangeBinding) : 0;
}

void LaunchContextBuilder::set_cuda_bounded_range(
    const std::vector<int> &extent_arg_id,
    std::int32_t capacity) {
  TI_ASSERT(!extent_arg_id.empty());
  TI_ASSERT(capacity > 0);
  has_cuda_bounded_range_binding_ = true;
  cuda_bounded_extent_arg_id_ = extent_arg_id;
  cuda_bounded_capacity_ = capacity;
}

void LaunchContextBuilder::append_dispatch_label(const std::string &label) {
  if (label.empty()) {
    return;
  }
  validate_dispatch_label(label);
  if (!dispatch_label_.empty()) {
    dispatch_label_.push_back('/');
  }
  dispatch_label_ += label;
}

void LaunchContextBuilder::set_arg_float(const std::vector<int> &arg_id,
                                         float64 d) {
  auto dt = kernel_->args_type->get_element_type(arg_id);
  TI_ASSERT_INFO(dt->is<PrimitiveType>(),
                 "Assigning scalar value to external (numpy) array argument is "
                 "not allowed.");

  PrimitiveTypeID typeId = dt->as<PrimitiveType>()->type;

  switch (typeId) {
#define PER_C_TYPE(tp, ctype)  \
  case PrimitiveTypeID::tp:    \
    set_arg(arg_id, (ctype)d); \
    break;
#include "taichi/inc/data_type_with_c_type.inc.h"
#undef PER_C_TYPE
    case PrimitiveTypeID::f16: {
      uint16 half = fp16_ieee_from_fp32_value((float32)d);
      set_arg(arg_id, half);
      break;
    }
    default:
      TI_NOT_IMPLEMENTED
  }
}

namespace {
template <typename T>
void write_pointer_slot(char *buffer,
                        size_t capacity,
                        size_t offset,
                        const std::string &layout,
                        T value) {
  auto store = [&](auto address) {
    TI_ERROR_IF(offset > capacity || sizeof(address) > capacity - offset,
                "Pointer slot exceeds the argument buffer");
    std::memcpy(buffer + offset, &address, sizeof(address));
  };
  if (layout == "1-" || layout == "4-")
    store(static_cast<uint32>(value));
  else
    store(static_cast<uint64>(value));
}
}  // namespace

template <typename T>
void LaunchContextBuilder::set_struct_arg(std::vector<int> arg_indices, T d) {
  auto dt = kernel_->args_type->get_element_type(arg_indices);

  TI_ASSERT(dt->is<PrimitiveType>() || dt->is<PointerType>());
  if (dt->is<PointerType>()) {
    write_pointer_slot(ctx_->arg_buffer, arg_buffer_size,
                       args_type->get_element_offset(arg_indices),
                       args_type->get_layout(), d);
    return;
  }
  PrimitiveTypeID typeId = dt->as<PrimitiveType>()->type;

  switch (typeId) {
#define PER_C_TYPE(tp, ctype)                   \
  case PrimitiveTypeID::tp:                     \
    set_struct_arg_impl(arg_indices, (ctype)d); \
    break;
#include "taichi/inc/data_type_with_c_type.inc.h"
#undef PER_C_TYPE
    case PrimitiveTypeID::f16: {
      uint16 half = fp16_ieee_from_fp32_value((float32)d);
      set_struct_arg_impl(arg_indices, half);
      break;
    }
    default:
      TI_NOT_IMPLEMENTED
  }
}

void LaunchContextBuilder::set_ndarray_ptrs(const std::vector<int> &arg_id,
                                            uint64 data_ptr,
                                            uint64 grad_ptr) {
  // Resolve the array once. Pointer members use declared offsets even
  // when zero. Only the slots are shared; addresses belong to this launch.
  const auto *array = args_type->get_element_type(arg_id)->cast<StructType>();
  const auto base = args_type->get_element_offset(arg_id);
  auto write = [&](int slot, uint64 address) {
    if (array && array->elements().at(slot).type->is<PointerType>()) {
      TI_ERROR_IF(base > arg_buffer_size,
                  "Array argument exceeds the argument buffer");
      write_pointer_slot(ctx_->arg_buffer + base, arg_buffer_size - base,
                         array->elements()[slot].offset, args_type->get_layout(),
                         address);
    } else {
      // Keep the general conversion for non-pointer representations.
      set_struct_arg(concatenate_vector<int>(arg_id, {slot}), address);
    }
  };
  write(TypeFactory::DATA_PTR_POS_IN_NDARRAY, data_ptr);
  if (kernel_->nested_parameters.at(arg_id).needs_grad)
    write(TypeFactory::GRAD_PTR_POS_IN_NDARRAY, grad_ptr);
}

void LaunchContextBuilder::set_argpack_ptr(const std::vector<int> &arg_id,
                                           uint64 data_ptr) {
  auto param_indices = arg_id;
  param_indices.push_back(TypeFactory::DATA_PTR_POS_IN_ARGPACK);
  set_struct_arg(param_indices, data_ptr);
}

template void LaunchContextBuilder::set_struct_arg(std::vector<int> arg_indices,
                                                   uint64 v);
template void LaunchContextBuilder::set_struct_arg(std::vector<int> arg_indices,
                                                   int64 v);
template void LaunchContextBuilder::set_struct_arg(std::vector<int> arg_indices,
                                                   float64 v);

void LaunchContextBuilder::set_arg_int(const std::vector<int> &arg_id,
                                       int64 d) {
  auto dt = kernel_->args_type->get_element_type(arg_id);

  TI_ASSERT_INFO(dt->is<PrimitiveType>(),
                 "Assigning scalar value to external (numpy) array argument is "
                 "not allowed.");

  if (dt->is_primitive(PrimitiveTypeID::i32)) {
    set_arg(arg_id, (int32)d);
  } else if (dt->is_primitive(PrimitiveTypeID::i64)) {
    set_arg(arg_id, (int64)d);
  } else if (dt->is_primitive(PrimitiveTypeID::i8)) {
    set_arg(arg_id, (int8)d);
  } else if (dt->is_primitive(PrimitiveTypeID::i16)) {
    set_arg(arg_id, (int16)d);
  } else if (dt->is_primitive(PrimitiveTypeID::u1)) {
    set_arg(arg_id, (uint1)d);
  } else if (dt->is_primitive(PrimitiveTypeID::u8)) {
    set_arg(arg_id, (uint8)d);
  } else if (dt->is_primitive(PrimitiveTypeID::u16)) {
    set_arg(arg_id, (uint16)d);
  } else if (dt->is_primitive(PrimitiveTypeID::u32)) {
    set_arg(arg_id, (uint32)d);
  } else if (dt->is_primitive(PrimitiveTypeID::u64)) {
    set_arg(arg_id, (uint64)d);
  } else {
    TI_INFO(dt->to_string());
    TI_NOT_IMPLEMENTED
  }
}

void LaunchContextBuilder::set_arg_uint(const std::vector<int> &arg_id,
                                        uint64 d) {
  set_arg_int(arg_id, d);
}

template <>
void LaunchContextBuilder::set_arg<TypedConstant>(const std::vector<int> &i,
                                                  TypedConstant d) {
  if (is_real(d.dt)) {
    set_arg_float(i, d.val_float());
  } else {
    if (is_signed(d.dt)) {
      set_arg_int(i, d.val_int());
    } else {
      set_arg_uint(i, d.val_uint());
    }
  }
}

template <typename T>
void LaunchContextBuilder::set_struct_arg_impl(std::vector<int> arg_indices,
                                               T v) {
  int offset = args_type->get_element_offset(arg_indices);
  TI_ASSERT(offset + sizeof(T) <= arg_buffer_size);
  *(T *)(ctx_->arg_buffer + offset) = v;
}

template <typename T>
T LaunchContextBuilder::get_arg(const std::vector<int> &i) {
  return get_struct_arg<T>(i);
}

template <typename T>
T LaunchContextBuilder::get_struct_arg(std::vector<int> arg_indices) {
  int offset = args_type->get_element_offset(arg_indices);
  TI_ASSERT(offset + sizeof(T) <= arg_buffer_size);
  return *(T *)(ctx_->arg_buffer + offset);
}

template <typename T>
void LaunchContextBuilder::set_arg(const std::vector<int> &i, T v) {
  set_struct_arg_impl(i, v);
  set_array_device_allocation_type(i, DevAllocType::kNone);
}

template <typename T>
T LaunchContextBuilder::get_ret(int i) {
  TI_ERROR_IF(!return_values_requested(),
              "Kernel return values were discarded by this launch");
  return taichi_union_cast_with_different_sizes<T>(ctx_->result_buffer[i]);
}

#define PER_C_TYPE(type, ctype)                                            \
  template void LaunchContextBuilder::set_struct_arg_impl(                 \
      std::vector<int> arg_indices, ctype v);                              \
  template ctype LaunchContextBuilder::get_arg(const std::vector<int> &i); \
  template ctype LaunchContextBuilder::get_struct_arg(                     \
      std::vector<int> arg_indices);                                       \
  template void LaunchContextBuilder::set_arg(const std::vector<int> &i,   \
                                              ctype v);                    \
  template ctype LaunchContextBuilder::get_ret(int i);
#include "taichi/inc/data_type_with_c_type.inc.h"
PER_C_TYPE(gen, void *)  // Register void* as a valid type
#undef PER_C_TYPE

void LaunchContextBuilder::set_array_runtime_size(const std::vector<int> &i,
                                                  uint64 size) {
  array_runtime_sizes[i] = size;
}

void LaunchContextBuilder::set_array_device_allocation_type(
    const std::vector<int> &i,
    DevAllocType usage) {
  device_allocation_type[i] = usage;
}

void LaunchContextBuilder::set_array_shape_and_strides(
    const std::vector<int> &arg_id,
    const std::vector<std::int64_t> &shape,
    const std::vector<std::int64_t> *strides_bytes,
    int32 layout_mode) {
  const auto parameter = kernel_->nested_parameters.find(arg_id);
  TI_ASSERT(parameter != kernel_->nested_parameters.end());
  const std::size_t index_rank =
      parameter->second.total_dim - parameter->second.element_shape.size();
  TI_ERROR_IF(shape.size() != index_rank,
              "Array shape rank does not match the kernel argument");
  TI_ERROR_IF(strides_bytes != nullptr && strides_bytes->size() != index_rank,
              "Array stride rank does not match the kernel argument");

  const auto *array_type =
      args_type->get_element_type(arg_id)->as<StructType>();
  std::vector<std::int64_t> canonical_strides;
  if (strides_bytes == nullptr) {
    canonical_strides.resize(index_rank);
    const auto scalar_type =
        array_type->get_element_type({TypeFactory::DATA_PTR_POS_IN_NDARRAY})
            ->as<PointerType>()
            ->get_pointee_type();
    std::int64_t stride = data_type_size(scalar_type);
    for (int extent : parameter->second.element_shape) {
      TI_ERROR_IF(extent < 0 ||
                      (extent > 0 &&
                       stride > (std::numeric_limits<std::int32_t>::max)() /
                                    extent),
                  "Array element shape exceeds the int32 indexing ABI");
      stride *= extent;
    }
    for (std::size_t reverse = 0; reverse < index_rank; ++reverse) {
      const std::size_t axis = index_rank - reverse - 1;
      canonical_strides[axis] = stride;
      TI_ERROR_IF(shape[axis] < 0 ||
                      (shape[axis] > 0 &&
                       stride > (std::numeric_limits<std::int32_t>::max)() /
                                    shape[axis]),
                  "Array shape exceeds the int32 indexing ABI");
      stride *= shape[axis];
    }
    strides_bytes = &canonical_strides;
  }

  // The compiled header already describes the slots shared by all
  // bindings. Resolve its base once, but write this argument's own values.
  // An implicit or non-i32 member still needs the generic ABI conversion.
  const auto &header = array_type->elements().at(0);
  const auto *fields = header.type->cast<StructType>();
  const auto array_offset = args_type->get_element_offset(arg_id);
  TI_ERROR_IF(array_offset > arg_buffer_size ||
                  header.offset > arg_buffer_size - array_offset,
              "Array header exceeds the argument buffer");
  const auto base = array_offset + header.offset;
  const auto available = arg_buffer_size - base;
  auto write = [&](int slot, int32 value) {
    if (fields) {
      const auto &field = fields->elements().at(slot);
      if ((slot == 0 || field.offset != 0) &&
          field.type->is_primitive(PrimitiveTypeID::i32)) {
        TI_ERROR_IF(field.offset > available ||
                        sizeof(value) > available - field.offset,
                    "Array metadata exceeds the argument buffer");
        std::memcpy(ctx_->arg_buffer + base + field.offset, &value,
                    sizeof(value));
        return;
      }
    }
    set_struct_arg(concatenate_vector<int>(arg_id, {0, slot}), value);
  };
  for (std::size_t axis = 0; axis < index_rank; ++axis) {
    TI_ERROR_IF(shape[axis] < 0 ||
                    shape[axis] > (std::numeric_limits<std::int32_t>::max)(),
                "Array shape exceeds the int32 indexing ABI");
    const std::int64_t stride = (*strides_bytes)[axis];
    TI_ERROR_IF(stride < 0 ||
                    stride > (std::numeric_limits<std::int32_t>::max)(),
                "Array byte stride exceeds the positive int32 affine ABI");
    write(static_cast<int>(axis), static_cast<int32>(shape[axis]));
    write(TypeFactory::stride_pos_in_ndarray(static_cast<int>(index_rank),
                                            static_cast<int>(axis)),
          static_cast<int32>(stride));
  }
  write(TypeFactory::affine_mode_pos_in_ndarray(static_cast<int>(index_rank)),
        layout_mode);
}
void LaunchContextBuilder::set_arg_external_array_with_shape(
    const std::vector<int> &arg_id,
    uintptr_t ptr,
    uint64 size,
    const std::vector<int64> &shape,
    uintptr_t grad_ptr) {
  TI_ASSERT_INFO(
      kernel_->nested_parameters.at(arg_id).is_array,
      "Assigning external (numpy) array to scalar argument is not allowed.");

  TI_ASSERT_INFO(shape.size() <= taichi_max_num_indices,
                 "External array cannot have > {max_num_indices} indices");
  array_ptrs[concatenate_vector<int>(
      arg_id, {TypeFactory::DATA_PTR_POS_IN_NDARRAY})] = (void *)ptr;
  array_ptrs[concatenate_vector<int>(
      arg_id, {TypeFactory::GRAD_PTR_POS_IN_NDARRAY})] = (void *)grad_ptr;
  set_array_runtime_size(arg_id, size);
  set_array_device_allocation_type(arg_id, DevAllocType::kNone);
  set_array_shape_and_strides(arg_id, shape, nullptr, false);
}

void LaunchContextBuilder::set_arg_external_array_fortran(
    const std::vector<int> &arg_id,
    uintptr_t ptr,
    uint64 size,
    const std::vector<int64> &shape) {
  TI_ERROR_IF(!arch_is_cpu(kernel_->arch),
              "Direct Fortran external-array binding requires a CPU backend");
  const auto &parameter = kernel_->nested_parameters.at(arg_id);
  TI_ERROR_IF(!parameter.is_array ||
                  shape.size() != parameter.total_dim -
                                      parameter.element_shape.size(),
              "Fortran array shape rank does not match the kernel argument");
  const auto *array_type = args_type->get_element_type(arg_id)->as<StructType>();
  auto scalar_type =
      array_type->get_element_type({TypeFactory::DATA_PTR_POS_IN_NDARRAY})
          ->as<PointerType>()->get_pointee_type();
  if (auto *tensor = scalar_type->cast<TensorType>()) {
    scalar_type = tensor->get_element_type();
  }
  std::int64_t bytes = data_type_size(scalar_type);
  auto extend = [&](std::int64_t extent) {
    TI_ERROR_IF(extent < 0 ||
                    (extent > 0 &&
                     bytes > (std::numeric_limits<std::int32_t>::max)() /
                                 extent),
                "Fortran array shape exceeds the int32 indexing ABI");
    bytes *= extent;
  };
  std::vector<std::int64_t> strides;
  strides.reserve(shape.size());
  for (auto extent : shape) {
    strides.push_back(bytes);
    extend(extent);
  }
  for (auto extent : parameter.element_shape) {
    extend(extent);
  }
  TI_ERROR_IF(static_cast<std::uint64_t>(bytes) > size,
              "Fortran array shape exceeds its external buffer");
  set_arg_external_array_with_shape(arg_id, ptr, size, shape, 0);
  set_array_shape_and_strides(arg_id, shape, &strides,
                              TypeFactory::NDARRAY_LAYOUT_FORTRAN_CPU);
}

void LaunchContextBuilder::set_arg_ndarray(const std::vector<int> &arg_id,
                                           const Ndarray &arr) {
  Program *owner = arr.owning_program();
  const bool registry_owned = owner != nullptr;
  if (registry_owned) {
    NdarrayResourceRef ref;
    ref.arg_offset = args_type->get_element_offset(arg_id);
    ref.owner = owner;
    ref.data = &arr;
    ref.data_handle = arr.runtime_resource_handle();
    TI_ERROR_IF(!ref.data_handle,
                "Cannot bind an unregistered Ndarray runtime resource");
    bind_ndarray_resource_ref(std::move(ref));
  }
  TI_ASSERT_INFO(arr.shape.size() <= taichi_max_num_indices,
                 "External array cannot have > {max_num_indices} indices");
  // Store the address as an opaque context value, but never dereference it
  // before Program validates the captured generation and owns the view. This
  // avoids rebuilding and rehashing the same array_ptrs keys at submission.
  set_arg_ndarray_impl(arg_id, arr.get_device_allocation_ptr_as_int(), arr.shape);
}

void LaunchContextBuilder::set_arg_argpack(const std::vector<int> &arg_id,
                                           const ArgPack &argpack) {
  Program *owner = argpack.owning_program();
  TI_ERROR_IF(owner == nullptr,
              "Program-owned ArgPack is missing its owning Program");
  auto submission_guard = owner->acquire_runtime_resource_submission_guard();
  argpack_ptrs[arg_id] = &argpack;
  argpack_resource_handles[arg_id] =
      owner->capture_argpack_resource_handle(&argpack);
  if (arg_id.size() == 1) {
    // Program resolves and leases this non-owning view immediately before the
    // backend first dereferences it. Keep only a placeholder here so a retire
    // racing the gap between context construction and launch cannot turn this
    // method into a use-after-free.
    set_argpack_ptr(arg_id, 0);
  }
  // TODO: Consider renaming this method to `set_device_allocation_type`
  set_array_device_allocation_type(arg_id, DevAllocType::kArgPack);
}

void LaunchContextBuilder::set_arg_argpack_impl(
    const std::vector<int> &arg_id,
    const DeviceAllocation *allocation,
    std::uint64_t address) {
  const auto parameter = kernel_->nested_parameters.find(arg_id);
  if (parameter == kernel_->nested_parameters.end() ||
      !parameter->second.is_argpack || !allocation || !allocation->device ||
      argpack_ptrs.count(arg_id))
    throw std::invalid_argument("Invalid independent ArgPack binding");
  array_ptrs[arg_id] = const_cast<DeviceAllocation *>(allocation);
  set_array_device_allocation_type(arg_id, DevAllocType::kResolvedArgPack);
  if (arg_id.size() == 1)
    set_argpack_ptr(arg_id, address);
}

void LaunchContextBuilder::debug_set_argpack_resource_handle(
    const std::vector<int> &arg_id,
    RuntimeResourceHandle handle) {
  const auto found = argpack_resource_handles.find(arg_id);
  TI_ERROR_IF(found == argpack_resource_handles.end(),
              "Cannot override an unbound ArgPack resource handle");
  found->second = handle;
}

void LaunchContextBuilder::set_arg_ndarray_with_grad(
    const std::vector<int> &arg_id,
    const Ndarray &arr,
    const Ndarray &arr_grad) {
  Program *owner = arr.owning_program();
  Program *grad_owner = arr_grad.owning_program();
  const bool registry_owned = owner != nullptr;
  const bool grad_registry_owned = grad_owner != nullptr;
  TI_ERROR_IF(registry_owned != grad_registry_owned,
              "Ndarray primal and grad must share the same ownership model");
  TI_ERROR_IF(registry_owned && owner != grad_owner,
              "Ndarray primal and grad must belong to the same Program");
  if (registry_owned) {
    NdarrayResourceRef ref;
    ref.arg_offset = args_type->get_element_offset(arg_id);
    ref.owner = owner;
    ref.data = &arr;
    ref.grad = &arr_grad;
    ref.data_handle = arr.runtime_resource_handle();
    ref.grad_handle = arr_grad.runtime_resource_handle();
    TI_ERROR_IF(!ref.data_handle || !ref.grad_handle,
                "Cannot bind an unregistered Ndarray runtime resource");
    bind_ndarray_resource_ref(std::move(ref));
  }
  TI_ASSERT_INFO(arr.shape.size() <= taichi_max_num_indices,
                 "External array cannot have > {max_num_indices} indices");
  set_arg_ndarray_impl(arg_id, arr.get_device_allocation_ptr_as_int(), arr.shape,
                       arr_grad.get_device_allocation_ptr_as_int());
}

void LaunchContextBuilder::set_arg_dense_storage(
    const std::vector<int> &arg_id,
    const storage::DenseStorageDescriptor &descriptor) {
  TI_ASSERT_INFO(
      kernel_->nested_parameters.at(arg_id).is_array,
      "Assigning a dense storage view to a scalar argument is not allowed.");
  const auto &properties = descriptor.properties();
  const bool safe_positive_affine =
      !properties.has_negative_stride && properties.element_contiguous &&
      properties.uniqueness ==
          storage::StorageMappingUniqueness::kProvenUnique;
  TI_ERROR_IF(!properties.ndarray_abi_compatible && !safe_positive_affine,
              "Dense storage kernel binding requires a unique, positive, "
              "element-contiguous affine layout");
  TI_ERROR_IF(descriptor.access() != storage::StorageAccess::kReadWrite,
              "Dense storage kernel binding currently requires read-write "
              "access");
  // SPIR-V forms the relative byte offset in signed i32 even when the final
  // storage pointer is 64-bit. Checking each stride alone misses overflow in
  // index * stride and the sum across axes. Keep LLVM's wider addressing.
  TI_ERROR_IF(kernel_->arch == Arch::vulkan && properties.item_count &&
                  properties.reachable_end - properties.reachable_begin - 1 >
                      (std::numeric_limits<std::int32_t>::max)(),
              "Vulkan dense view exceeds the signed int32 byte-offset ABI");

  const int arg_offset = args_type->get_element_offset(arg_id);
  const auto found = std::find_if(
      dense_storage_ptrs.begin(), dense_storage_ptrs.end(),
      [arg_offset](const auto &ref) { return ref.arg_offset == arg_offset; });
  if (found == dense_storage_ptrs.end()) {
    dense_storage_ptrs.push_back(
        DenseStorageResourceRef{arg_offset, &descriptor, nullptr, {}});
  } else {
    auto &ref = *found;
    ref.descriptor = &descriptor;
    ref.runtime_argument = nullptr;
    ref.resolved = {};
    ref.resolved_gradient = {};
  }

  const std::size_t index_rank = descriptor.index_rank();
  TI_ASSERT_INFO(index_rank <= taichi_max_num_indices,
                 "Dense storage view cannot have too many indices");
  const auto shape = descriptor.index_shape();
  const auto strides = descriptor.index_strides_bytes();
  set_array_shape_and_strides(arg_id, shape, &strides,
                              !properties.ndarray_abi_compatible);
  set_array_runtime_size(arg_id, properties.item_count);
  set_array_device_allocation_type(arg_id, DevAllocType::kDenseStorage);
}

void LaunchContextBuilder::set_arg_runtime_storage(
    const std::vector<int> &arg_id,
    const storage::RuntimeStorageArgument &argument) {
  const auto &qualification = argument.qualification();
  TI_ERROR_IF(!qualification.capabilities.bindable ||
                  !qualification.capabilities.zero_copy_qualified,
              "Runtime storage argument is not directly bindable: {}",
              storage::to_string(qualification.reason));
  set_arg_dense_storage(arg_id, argument.descriptor());
  const int arg_offset = args_type->get_element_offset(arg_id);
  const auto found = std::find_if(
      dense_storage_ptrs.begin(), dense_storage_ptrs.end(),
      [arg_offset](const auto &ref) { return ref.arg_offset == arg_offset; });
  TI_ASSERT(found != dense_storage_ptrs.end());
  found->runtime_argument = &argument;
}

void LaunchContextBuilder::set_resolved_dense_storage(
    std::size_t resource_index,
    const storage::ResolvedDenseBinding &binding) {
  TI_ERROR_IF(resource_index >= dense_storage_ptrs.size() || !binding.valid,
              "Cannot install an invalid resolved dense storage binding");
  dense_storage_ptrs[resource_index].resolved = binding;
}

void LaunchContextBuilder::set_arg_resolved_dense_storage(
    const std::vector<int> &arg_id,
    const storage::DenseStorageDescriptor &descriptor,
    const storage::ResolvedDenseBinding &binding,
    const storage::ResolvedDenseBinding *gradient) {
  set_arg_dense_storage(arg_id, descriptor);
  const int arg_offset = args_type->get_element_offset(arg_id);
  const auto found = std::find_if(
      dense_storage_ptrs.begin(), dense_storage_ptrs.end(),
      [arg_offset](const auto &ref) { return ref.arg_offset == arg_offset; });
  TI_ASSERT(found != dense_storage_ptrs.end());
  set_resolved_dense_storage(
      static_cast<std::size_t>(found - dense_storage_ptrs.begin()), binding);
  found->resolved_gradient =
      gradient ? *gradient : storage::ResolvedDenseBinding{};
}

const storage::ResolvedDenseBinding *
LaunchContextBuilder::get_resolved_dense_storage_gradient(
    const std::vector<int> &arg_id) const {
  const int arg_offset = args_type->get_element_offset(arg_id);
  for (const auto &ref : dense_storage_ptrs)
    if (ref.arg_offset == arg_offset)
      return ref.resolved_gradient.valid ? &ref.resolved_gradient : nullptr;
  return nullptr;
}

const storage::ResolvedDenseBinding *
LaunchContextBuilder::find_resolved_dense_storage_buffer(
    const std::vector<int> &buffer_id) const {
  if (dense_storage_ptrs.empty())
    return nullptr;
  auto arg_id = buffer_id;
  bool gradient = false;
  auto parameter = kernel_->nested_parameters.find(arg_id);
  if (parameter == kernel_->nested_parameters.end()) {
    if (arg_id.empty())
      return nullptr;
    const auto component = arg_id.back();
    if (component != TypeFactory::DATA_PTR_POS_IN_NDARRAY &&
        component != TypeFactory::GRAD_PTR_POS_IN_NDARRAY)
      return nullptr;
    gradient = component == TypeFactory::GRAD_PTR_POS_IN_NDARRAY;
    arg_id.pop_back();
    parameter = kernel_->nested_parameters.find(arg_id);
  }
  const auto allocation = device_allocation_type.find(arg_id);
  if (parameter == kernel_->nested_parameters.end() ||
      !parameter->second.is_array ||
      allocation == device_allocation_type.end() ||
      allocation->second != DevAllocType::kDenseStorage)
    return nullptr;
  return gradient ? get_resolved_dense_storage_gradient(arg_id)
                  : &get_resolved_dense_storage(arg_id);
}

const storage::ResolvedDenseBinding &
LaunchContextBuilder::get_resolved_dense_storage(
    const std::vector<int> &arg_id) const {
  const int arg_offset = args_type->get_element_offset(arg_id);
  const auto found = std::find_if(
      dense_storage_ptrs.begin(), dense_storage_ptrs.end(),
      [arg_offset](const auto &ref) { return ref.arg_offset == arg_offset; });
  TI_ERROR_IF(found == dense_storage_ptrs.end() || !found->resolved.valid,
              "Dense storage binding was not resolved for this submission");
  return found->resolved;
}

void LaunchContextBuilder::clear_resolved_dense_storage() noexcept {
  for (auto &ref : dense_storage_ptrs) {
    ref.resolved = {};
    ref.resolved_gradient = {};
  }
}

void LaunchContextBuilder::bind_ndarray_resource_ref(
    NdarrayResourceRef ref) {
  const auto found = std::find_if(
      ndarray_ptrs.begin(), ndarray_ptrs.end(), [&](const auto &current) {
        return current.arg_offset == ref.arg_offset;
      });
  if (found == ndarray_ptrs.end()) {
    ndarray_ptrs.push_back(std::move(ref));
  } else {
    *found = std::move(ref);
  }
}

void LaunchContextBuilder::debug_set_ndarray_resource_handle(
    const std::vector<int> &arg_id,
    RuntimeResourceHandle handle) {
  const int arg_offset = args_type->get_element_offset(arg_id);
  const auto found = std::find_if(
      ndarray_ptrs.begin(), ndarray_ptrs.end(), [&](const auto &ref) {
        return ref.arg_offset == arg_offset;
      });
  TI_ERROR_IF(found == ndarray_ptrs.end(),
              "Cannot override an unbound Ndarray resource handle");
  found->data_handle = handle;
}

void bind_cuda_texture_metadata(LaunchContextBuilder &context,
                                const std::vector<int> &argument,
                                std::uint64_t fetch_object,
                                uint32_t levels) {
  auto write = [&](CudaTextureWord word, uint32_t value) {
    const auto slot = TypeFactory::stride_pos_in_ndarray(3, int(word));
    context.set_struct_arg(concatenate_vector<int>(
                               argument, {TypeFactory::SHAPE_POS_IN_NDARRAY, slot}),
                           value);
  };
  write(CudaTextureWord::fetch_lo, uint32_t(fetch_object));
  write(CudaTextureWord::fetch_hi, uint32_t(fetch_object >> 32));
  write(CudaTextureWord::levels, levels);
}

namespace {
// Require ordered launches for conflicting views of a single-level image.
// Vulkan also supports disjoint views of different mip levels.
void check_image_alias(const LaunchContextBuilder &ctx,
                       const Texture &tex,
                       bool writable) {
  if (tex.get_mip_levels() == 1) {
    for (const auto &ref : ctx.texture_ptrs)
      TI_ERROR_IF(ref.texture == &tex && (writable || ref.writable),
                  "RWTexture cannot alias another argument in the same "
                  "dispatch");
  }
}
}  // namespace

void LaunchContextBuilder::set_arg_texture(const std::vector<int> &arg_id,
                                           const Texture &tex) {
  if (arch_is_cpu(kernel_->arch)) {
    const auto &parameter = kernel_->nested_parameters.at(arg_id);
    TI_ERROR_IF(!tex.owning_program() ||
                    parameter.ptype != ParameterType::kTexture ||
                    parameter.total_dim !=
                        (tex.get_dimension() == ImageDimension::d3D ? 3 : 2),
                "CPU Texture requires a managed image with matching dimensions");
  }
  check_image_alias(*this, tex, false);
  if (Program *owner = tex.owning_program()) {
    TextureResourceRef ref;
    ref.arg_offset = args_type->get_element_offset(arg_id);
    ref.owner = owner;
    ref.texture = &tex;
    ref.handle = tex.runtime_resource_handle();
    TI_ERROR_IF(!ref.handle,
                "Cannot bind an unregistered Texture runtime resource");
    texture_ptrs.push_back(std::move(ref));
  }
  intptr_t ptr = tex.get_device_allocation_ptr_as_int();
  set_arg_texture_impl(arg_id, ptr);
  if (tex.is_cuda_texture()) {
    bind_cuda_texture_metadata(*this, arg_id, tex.get_cuda_fetch_object(),
                               tex.get_mip_levels());
  }
  const auto shape = tex.get_size();
  for (int i = 0; i < static_cast<int>(shape.size()); ++i) {
    set_struct_arg(concatenate_vector<int>(
                       arg_id, {TypeFactory::SHAPE_POS_IN_NDARRAY, i}),
                   shape[i]);
  }
}

void LaunchContextBuilder::set_arg_rw_texture(const std::vector<int> &arg_id,
                                              const Texture &tex) {
  const auto &parameter = kernel_->nested_parameters.at(arg_id);
  const auto shape = tex.get_mip_size(parameter.texture_lod);
  intptr_t ptr = tex.get_device_allocation_ptr_as_int();
  TI_ERROR_IF(arch_is_cpu(kernel_->arch) &&
                  (!tex.owning_program() || tex.get_mip_levels() != 1),
              "CPU RWTexture requires a managed single-level image");
  if (tex.is_cuda_texture() || arch_is_cpu(kernel_->arch)) {
    TI_ERROR_IF(parameter.ptype != ParameterType::kRWTexture ||
                    parameter.format != tex.get_buffer_format() ||
                    parameter.total_dim !=
                        (tex.get_dimension() == ImageDimension::d3D ? 3 : 2) ||
                    parameter.texture_lod != 0,
                "CPU/CUDA RWTexture requires matching dimensions and format at level zero");
  }
  if (tex.is_cuda_texture()) {
    ptr = reinterpret_cast<intptr_t>(tex.cuda_surface_object_address());
  }
  check_image_alias(*this, tex, true);
  if (Program *owner = tex.owning_program()) {
    TextureResourceRef ref;
    ref.writable = true;
    ref.arg_offset = args_type->get_element_offset(arg_id);
    ref.owner = owner;
    ref.texture = &tex;
    ref.handle = tex.runtime_resource_handle();
    TI_ERROR_IF(!ref.handle,
                "Cannot bind an unregistered Texture runtime resource");
    texture_ptrs.push_back(std::move(ref));
  }
  set_arg_rw_texture_impl(arg_id, ptr, shape);
}

void LaunchContextBuilder::set_arg_texture_collection(
    const std::vector<int> &arg_id,
    const TextureCollection &collection) {
  const int offset = args_type->get_element_offset(arg_id);
  if (const auto &table = collection.cuda_table()) {
    // Graph compilation and AOT export may use uninitialized placeholders.
    // Require complete uploads only for an actual JIT binding.
    for (const auto &member : collection.members()) {
      const auto lease = collection.owning_program()->acquire_texture_external_lease(
          member.texture);
      TI_ERROR_IF(lease.handle() != member.handle,
                  "CUDA TextureCollection member has been replaced");
      check_image_alias(*this, *member.texture, false);
      TI_ERROR_IF(!lease->has_complete_cuda_uploads(),
                  "CUDA TextureCollection requires all mip levels to be "
                  "initialized before sampling");
    }
    set_arg_cuda_texture_collection(arg_id, collection.members().size(),
                                    collection.snapshot_id(), table->address());
  } else {
    std::vector<DeviceAllocation> allocations;
    allocations.reserve(collection.members().size());
    for (const auto &member : collection.members()) {
      for (const auto &ref : texture_ptrs) {
        if (ref.writable && ref.texture == member.texture) {
          const auto lease = collection.owning_program()->acquire_texture_external_lease(
              member.texture);
          TI_ERROR_IF(lease.handle() != member.handle || lease->get_mip_levels() == 1,
                      "RWTexture cannot alias a sampled collection member");
        }
      }
      allocations.push_back(member.allocation);
    }
    set_arg_texture_collection_impl(arg_id, collection.num_dimensions(),
                                    std::move(allocations),
                                    collection.snapshot_id());
  }
  // Program resolves these copied registry handles under its submission guard.
  for (const auto &member : collection.members()) {
    texture_ptrs.push_back(
        {offset, collection.owning_program(), member.texture, member.handle});
  }
}

void LaunchContextBuilder::set_arg_cuda_texture_collection(
    const std::vector<int> &arg_id,
    std::size_t capacity,
    std::uint64_t snapshot_id,
    std::uint64_t address) {
  const auto &param = kernel_->nested_parameters.at(arg_id);
  TI_ERROR_IF(param.ptype != ParameterType::kTextureCollection ||
                  param.total_dim != 2 || param.element_shape.size() != 1 ||
                  param.element_shape[0] <= 0 ||
                  size_t(param.element_shape[0]) != capacity || !snapshot_id ||
                  !address,
              "Invalid CUDA TextureCollection dimension/capacity or snapshot");
  const int offset = args_type->get_element_offset(arg_id);
  texture_ptrs.erase(std::remove_if(texture_ptrs.begin(), texture_ptrs.end(),
                                    [offset](const auto &ref) {
                                      return ref.arg_offset == offset;
                                    }),
                     texture_ptrs.end());
  texture_collection_snapshot_ids[arg_id] = snapshot_id;
  set_array_device_allocation_type(arg_id, DevAllocType::kTextureCollection);
  set_struct_arg<std::uint64_t>(
      concatenate_vector<int>(arg_id, {TypeFactory::DATA_PTR_POS_IN_NDARRAY}),
      address);
}

void LaunchContextBuilder::set_arg_texture_collection_impl(
    const std::vector<int> &arg_id,
    int dimensions,
    std::vector<DeviceAllocation> allocations,
    std::uint64_t snapshot_id) {
  const auto &param = kernel_->nested_parameters.at(arg_id);
  TI_ERROR_IF(param.ptype != ParameterType::kTextureCollection ||
                  param.element_shape.size() != 1 ||
                  param.element_shape[0] <= 0 ||
                  size_t(param.element_shape[0]) != allocations.size() ||
                  param.total_dim != dimensions || !snapshot_id,
              "TextureCollection does not match the kernel dimension/capacity "
              "or snapshot identity");
  const int offset = args_type->get_element_offset(arg_id);
  texture_ptrs.erase(std::remove_if(texture_ptrs.begin(), texture_ptrs.end(),
                                    [offset](const auto &ref) {
                                      return ref.arg_offset == offset;
                                    }),
                     texture_ptrs.end());
  texture_collections[arg_id] = std::move(allocations);
  texture_collection_snapshot_ids[arg_id] = snapshot_id;
  set_array_device_allocation_type(arg_id, DevAllocType::kTextureCollection);
}

void LaunchContextBuilder::set_arg_acceleration_structure(
    const std::vector<int> &arg_id,
    Program *owner,
    std::uint64_t handle) {
  TI_ERROR_IF(owner == nullptr || handle == 0,
              "Cannot bind a null acceleration-structure resource");
  AccelerationStructureResourceRef ref;
  ref.arg_offset = args_type->get_element_offset(arg_id);
  ref.owner = owner;
  ref.handle = handle;
  const auto found = std::find_if(
      acceleration_structure_ptrs.begin(), acceleration_structure_ptrs.end(),
      [offset = ref.arg_offset](const auto &current) {
        return current.arg_offset == offset;
      });
  if (found == acceleration_structure_ptrs.end()) {
    acceleration_structure_ptrs.push_back(ref);
  } else {
    *found = ref;
  }
  set_array_device_allocation_type(
      arg_id, DevAllocType::kAccelerationStructure);
}

void LaunchContextBuilder::set_arg_native_acceleration_structure(
    const std::vector<int> &arg_id, NativeAccelerationStructure *resource) {
  TI_ERROR_IF(!resource, "Cannot bind a null native acceleration structure");
  AccelerationStructureResourceRef ref;
  ref.arg_offset = args_type->get_element_offset(arg_id);
  ref.native_resource = resource;
  const auto found = std::find_if(
      acceleration_structure_ptrs.begin(), acceleration_structure_ptrs.end(),
      [offset = ref.arg_offset](const auto &current) {
        return current.arg_offset == offset;
      });
  if (found == acceleration_structure_ptrs.end())
    acceleration_structure_ptrs.push_back(ref);
  else
    *found = ref;
  set_array_device_allocation_type(arg_id,
                                   DevAllocType::kAccelerationStructure);
}

void LaunchContextBuilder::debug_set_texture_resource_handle(
    const std::vector<int> &arg_id,
    RuntimeResourceHandle handle) {
  const int arg_offset = args_type->get_element_offset(arg_id);
  const auto found = std::find_if(
      texture_ptrs.begin(), texture_ptrs.end(),
      [&](const auto &ref) { return ref.arg_offset == arg_offset; });
  TI_ERROR_IF(found == texture_ptrs.end(),
              "Cannot override an unbound Texture resource handle");
  found->handle = handle;
}

RuntimeContext &LaunchContextBuilder::get_context() {
  return *ctx_;
}

void LaunchContextBuilder::set_arg_texture_impl(const std::vector<int> &arg_id,
                                                intptr_t alloc_ptr) {
  array_ptrs[arg_id] = (void *)alloc_ptr;
  set_array_device_allocation_type(arg_id, DevAllocType::kTexture);
}

void LaunchContextBuilder::set_arg_rw_texture_impl(
    const std::vector<int> &arg_id,
    intptr_t alloc_ptr,
    const std::array<int, 3> &shape) {
  array_ptrs[arg_id] = (void *)alloc_ptr;
  set_array_device_allocation_type(arg_id, DevAllocType::kRWTexture);
  TI_ASSERT(shape.size() <= taichi_max_num_indices);
  for (int i = 0; i < shape.size(); ++i) {
    set_struct_arg(concatenate_vector<int>(arg_id, {0, i}), shape[i]);
  }
}

void LaunchContextBuilder::set_arg_ndarray_impl(const std::vector<int> &arg_id,
                                                intptr_t devalloc_ptr,
                                                const std::vector<int> &shape,
                                                intptr_t devalloc_ptr_grad) {
  // Set array ptr
  array_ptrs[concatenate_vector<int>(
      arg_id, {TypeFactory::DATA_PTR_POS_IN_NDARRAY})] = (void *)devalloc_ptr;
  if (devalloc_ptr != 0) {
    array_ptrs[concatenate_vector<int>(
        arg_id, {TypeFactory::GRAD_PTR_POS_IN_NDARRAY})] =
        (void *)devalloc_ptr_grad;
  }
  // Set device allocation type and runtime size
  set_array_device_allocation_type(arg_id, DevAllocType::kNdarray);
  TI_ASSERT(shape.size() <= taichi_max_num_indices);
  size_t total_size = 1;
  std::vector<std::int64_t> runtime_shape;
  runtime_shape.reserve(shape.size());
  for (int extent : shape) {
    runtime_shape.push_back(extent);
    total_size *= extent;
  }
  set_array_shape_and_strides(arg_id, runtime_shape, nullptr, false);
  set_array_runtime_size(arg_id, total_size);
}

void LaunchContextBuilder::set_arg_matrix(int arg_id, const Matrix &matrix) {
  int type_size = data_type_size(matrix.dtype());
  for (uint32_t i = 0; i < matrix.length(); i++) {
    switch (type_size) {
      case 1:
        set_struct_arg_impl({arg_id, (int32)i},
                            taichi_union_cast_with_different_sizes<int8>(
                                reinterpret_cast<uint8_t *>(matrix.data())[i]));
        break;
      case 2:
        set_struct_arg_impl(
            {arg_id, (int32)i},
            taichi_union_cast_with_different_sizes<int16>(
                reinterpret_cast<uint16_t *>(matrix.data())[i]));
        break;
      case 4:
        set_struct_arg_impl(
            {arg_id, (int32)i},
            taichi_union_cast_with_different_sizes<int32>(
                reinterpret_cast<uint32_t *>(matrix.data())[i]));
        break;
      case 8:
        set_struct_arg_impl(
            {arg_id, (int32)i},
            taichi_union_cast_with_different_sizes<int64>(
                reinterpret_cast<uint64_t *>(matrix.data())[i]));
        break;
      default:
        TI_ERROR("Unsupported type size {}", type_size);
    }
  }
}

TypedConstant LaunchContextBuilder::fetch_ret(const std::vector<int> &index) {
  TI_ERROR_IF(!return_values_requested(),
              "Kernel return values were discarded by this launch");
  const Type *dt = ret_type_->get_element_type(index);
  int offset = ret_type_->get_element_offset(index);
  return fetch_ret_impl(offset, dt);
}

float64 LaunchContextBuilder::get_struct_ret_float(
    const std::vector<int> &index) {
  return fetch_ret(index).val_float();
}

int64 LaunchContextBuilder::get_struct_ret_int(const std::vector<int> &index) {
  return fetch_ret(index).val_int();
}

uint64 LaunchContextBuilder::get_struct_ret_uint(
    const std::vector<int> &index) {
  return fetch_ret(index).val_uint();
}

TypedConstant LaunchContextBuilder::fetch_ret_impl(int offset, const Type *dt) {
  TI_ASSERT(dt->is<PrimitiveType>());
  auto primitive_type = dt->as<PrimitiveType>();
  char *ptr = result_buffer_.get() + offset;
  switch (primitive_type->type) {
#define PER_C_TYPE(type, ctype) \
  case PrimitiveTypeID::type:   \
    return TypedConstant(*(ctype *)ptr);
#include "taichi/inc/data_type_with_c_type.inc.h"
#undef PER_C_TYPE
    case PrimitiveTypeID::f16: {
      // first fetch the data as u16, and then convert it to f32
      uint16 half = *(uint16 *)ptr;
      return TypedConstant(fp16_ieee_to_fp32_value(half));
    }
    default:
      TI_NOT_IMPLEMENTED
  }
}

}  // namespace taichi::lang
