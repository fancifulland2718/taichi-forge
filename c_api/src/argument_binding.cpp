#include "argument_binding.h"
#ifdef TI_WITH_RUNTIME_C_API
#include "jit_module.h"
#endif
#include "native_resource_registry.h"
#include "argpack_resource.h"

#include <algorithm>
#include <limits>
#include <optional>
#include <unordered_set>
#include "fp16.h"
#include "taichi/runtime/native_acceleration_structure.h"
#include "taichi/runtime/native_image.h"
#include "taichi/runtime/native_kernel_resource.h"
#include "taichi/runtime/native_operation.h"
#include "taichi/runtime/native_array_contract.h"

namespace {
constexpr uint32_t kTiNdShapeDimensionCapacity =
    sizeof(((TiNdShape *)nullptr)->dims) / sizeof(uint32_t);

// Kernel and Graph entrypoints must decode the same public scalar ABI. Copy
// bytes to preserve signed integers and avoid aliasing-dependent union reads.
template <typename F>
bool with_scalar_value(const TiScalar &scalar, F &&consume) {
  switch (scalar.type) {
#define SCALAR_CASE(id, type, field)                         \
  case TI_DATA_TYPE_##id: {                                  \
    type value;                                              \
    std::memcpy(&value, &scalar.value.field, sizeof(value)); \
    consume(value);                                          \
    return true;                                             \
  }
    SCALAR_CASE(I8, int8_t, x8);
    SCALAR_CASE(I16, int16_t, x16);
    SCALAR_CASE(I32, int32_t, x32);
    SCALAR_CASE(I64, int64_t, x64);
    SCALAR_CASE(U8, uint8_t, x8);
    SCALAR_CASE(U16, uint16_t, x16);
    SCALAR_CASE(U32, uint32_t, x32);
    SCALAR_CASE(U64, uint64_t, x64);
    // Preserve the legacy C API convention: f16 scalars use float32 storage.
    SCALAR_CASE(F16, float, x32);
    SCALAR_CASE(F32, float, x32);
    SCALAR_CASE(F64, double, x64);
#undef SCALAR_CASE
    default:
      return false;
  }
}

uint32_t ti_tensor_value_capacity(TiDataType type) {
  switch (type) {
    case TI_DATA_TYPE_I8:
    case TI_DATA_TYPE_U8:
      return sizeof(((TiTensorValue *)nullptr)->x8) / sizeof(uint8_t);
    case TI_DATA_TYPE_I16:
    case TI_DATA_TYPE_U16:
    case TI_DATA_TYPE_F16:
      return sizeof(((TiTensorValue *)nullptr)->x16) / sizeof(uint16_t);
    case TI_DATA_TYPE_I32:
    case TI_DATA_TYPE_U32:
    case TI_DATA_TYPE_F32:
      return sizeof(((TiTensorValue *)nullptr)->x32) / sizeof(uint32_t);
    case TI_DATA_TYPE_I64:
    case TI_DATA_TYPE_U64:
    case TI_DATA_TYPE_F64:
      return sizeof(((TiTensorValue *)nullptr)->x64) / sizeof(uint64_t);
    default:
      return 0;
  }
}

}  // namespace

namespace {
bool gradient_error(const std::string &message) {
  ti_set_last_error(TI_ERROR_INVALID_ARGUMENT, message.c_str());
  return false;
}

void validate_struct_argument(Runtime &runtime,
                              const TiArgument &argument,
                              TiNdArrayLayout provided,
                              TiNdArrayLayout expected,
                              uint32_t version,
                              size_t ndim,
                              bool prepared_external_access = false) {
  const auto &layout = runtime.get_layout(provided);
  const auto &required = runtime.get_layout(expected);
  if (version != taichi::lang::aot::StructLayout::kVersion ||
      layout.type != required.type || layout.stride != required.stride) {
    throw MemoryBindingError(
        "Structure layout/version does not match exported ABI");
  }
  if (argument.type != TI_ARGUMENT_TYPE_NDARRAY) {
    throw MemoryBindingError("Structure binding requires an ndarray argument");
  }
  const auto &array = argument.value.ndarray;
  if (array.shape.dim_count != ndim) {
    throw MemoryBindingError(
        "Structure ndarray type or rank does not match exported ABI");
  }
  capi::validated_struct_ndarray_bytes(runtime, array, provided, version,
                                       prepared_external_access);
}

bool same_ndarray_shape(const TiNdShape &a, const TiNdShape &b) {
  return a.dim_count <= kTiNdShapeDimensionCapacity &&
         b.dim_count == a.dim_count &&
         std::equal(a.dims, a.dims + a.dim_count, b.dims);
}

taichi::lang::DataType primitive_type(TiDataType type) {
  using taichi::lang::PrimitiveType;
  switch (type) {
#define ARRAY_TYPE(c, native) \
  case TI_DATA_TYPE_##c:      \
    return PrimitiveType::native
    ARRAY_TYPE(F16, f16);
    ARRAY_TYPE(F32, f32);
    ARRAY_TYPE(F64, f64);
    ARRAY_TYPE(I8, i8);
    ARRAY_TYPE(I16, i16);
    ARRAY_TYPE(I32, i32);
    ARRAY_TYPE(I64, i64);
    ARRAY_TYPE(U8, u8);
    ARRAY_TYPE(U16, u16);
    ARRAY_TYPE(U32, u32);
    ARRAY_TYPE(U64, u64);
#undef ARRAY_TYPE
    default:
      throw MemoryBindingError("Unsupported ndarray scalar type");
  }
}

capi::NdArrayStorageLayout array_storage_layout(const TiNdArray &array) {
  if (array.shape.dim_count > kTiNdShapeDimensionCapacity ||
      array.elem_shape.dim_count > kTiNdShapeDimensionCapacity) {
    throw MemoryBindingError("Ndarray rank exceeds the C API shape capacity");
  }
  const auto type = primitive_type(array.elem_type);
  const auto scalar_bytes = taichi::lang::data_type_size(type);
  uint64_t bytes = scalar_bytes;
  uint64_t element_bytes = scalar_bytes;
  // Check element shape even for an empty logical array. Zero element extents
  // are not valid tensor types; zero array extents are valid empty ndarrays.
  for (const auto *shape : {&array.elem_shape, &array.shape}) {
    for (uint32_t i = 0; i < shape->dim_count; ++i) {
      const auto extent = shape->dims[i];
      if ((shape == &array.elem_shape && extent == 0) ||
          extent > std::numeric_limits<int>::max() ||
          (extent && bytes > std::numeric_limits<uint64_t>::max() / extent)) {
        throw MemoryBindingError("Ndarray shape overflows native indexing");
      }
      bytes *= extent;
    }
    if (shape == &array.elem_shape)
      element_bytes = bytes;
  }
  return {bytes, element_bytes, static_cast<uint32_t>(scalar_bytes)};
}

// A storage snapshot belongs to this argument of this binding only. Never
// use it to admit a later argument, a new owner, or a different projection.
struct CheckedArray {
  Runtime::MemoryAllocation memory;
  capi::NdArrayStorageLayout layout;
};

CheckedArray validate_array_storage(Runtime &runtime,
                                    const TiNdArray &array,
                                    bool shader_storage,
                                    bool prepared_external_access = false) {
  const auto layout = array_storage_layout(array);
  auto memory = runtime.get_memory(array.memory, prepared_external_access);
  if (shader_storage)
    taichi::lang::validate_native_shader_storage(runtime.arch, memory.allocation);
  if (memory.size < layout.bytes)
    throw MemoryBindingError(
        "Ndarray buffer is smaller than its declared shape");
  if (memory.base_offset % layout.alignment)
    throw MemoryBindingError("Imported ndarray memory is not scalar aligned");
  if (memory.dense_layout) {
    const auto &view = *memory.dense_layout;
    if (view.scalar_type != primitive_type(array.elem_type) ||
        view.index_shape != std::vector<int64_t>(array.shape.dims, array.shape.dims + array.shape.dim_count) ||
        view.element_shape != std::vector<int64_t>(array.elem_shape.dims, array.elem_shape.dims + array.elem_shape.dim_count))
      throw MemoryBindingError("Ndarray descriptor differs from its strided storage view");
    const auto analysis = taichi::lang::storage::analyze_dense_storage_layout(view);
    if (!analysis || analysis.properties.reachable_begin < 0 ||
        uint64_t(analysis.properties.reachable_end) > memory.size)
      throw MemoryBindingError("Strided ndarray exceeds its retained storage window");
  }
  return {std::move(memory), layout};
}

CheckedArray validate_kernel_array(Runtime &runtime,
                                   taichi::lang::aot::Kernel &kernel,
                                   const std::string &export_name,
                                   const std::vector<int> &path,
                                   const TiNdArray &array,
                                   bool prepared_external_access = false) {
  using namespace taichi::lang;
  const auto index = path.front();
  auto parameter = kernel.nested_parameters.find(path);
  if (parameter == kernel.nested_parameters.end() ||
      parameter->second.ptype != ParameterType::kNdarray) {
    throw MemoryBindingError(
        "Ndarray argument does not match the exported ABI");
  }
  auto checked =
      validate_array_storage(runtime, array, true, prepared_external_access);
  if (checked.memory.dense_layout) {
    auto *deferred = dynamic_cast<capi::DeferredArrayLayouts *>(&kernel);
    const auto &arrays = kernel.runtime_affine_arrays;
    const bool supported = deferred ? deferred->supports_affine_array(path)
                                    : std::find(arrays.begin(), arrays.end(), path) != arrays.end();
    if (!supported)
      throw MemoryBindingError("Kernel lacks compiler-proven runtime stride support; rebuild with an affine declaration");
  }
  const auto &param = parameter->second;
  // These are direct members of the exported argument and array structs.
  // Use their compiled types without constructing two more index paths.
  const auto *abi = kernel.args_type->elements().at(index).type->as<StructType>();
  const auto payload =
      DataType(abi->elements().at(TypeFactory::DATA_PTR_POS_IN_NDARRAY).type)
          .ptr_removed()
          .get_element_type();
  const auto actual = primitive_type(array.elem_type);
  if (payload != actual ||
      param.element_shape.size() != array.elem_shape.dim_count ||
      !std::equal(param.element_shape.begin(), param.element_shape.end(),
                  array.elem_shape.dims) ||
      array.shape.dim_count + array.elem_shape.dim_count != param.total_dim) {
    throw MemoryBindingError(fmt::format(
        "Kernel '{}', argument {}: Ndarray dtype or shape does not match the "
        "exported kernel ABI. Expected dtype={}, rank={}, element shape=[{}]; "
        "got dtype={}, rank={}, element shape=[{}]",
        export_name, index, payload.to_string(),
        param.total_dim - static_cast<int>(param.element_shape.size()),
        fmt::join(param.element_shape, ", "), actual.to_string(),
        array.shape.dim_count,
        fmt::join(array.elem_shape.dims,
                  array.elem_shape.dims + array.elem_shape.dim_count, ", ")));
  }
  return checked;
}

bool validate_gradient_pair(const TiArgument &argument,
                            const TiNdArray &gradient) {
  if (argument.type != TI_ARGUMENT_TYPE_NDARRAY)
    return gradient_error("Gradient target must be an ndarray");
  const auto &primal = argument.value.ndarray;
  if (!primal.memory || !gradient.memory)
    return gradient_error("Primal and gradient memory must be non-null");
  if (primal.elem_type != gradient.elem_type ||
      !same_ndarray_shape(primal.shape, gradient.shape) ||
      !same_ndarray_shape(primal.elem_shape, gradient.elem_shape))
    return gradient_error("Gradient dtype and shape must match the primal");
  return true;
}

bool validate_gradient_parameter(
    const taichi::lang::CallableBase::Parameter &param,
    const TiArgument *argument,
    const TiNdArray *gradient) {
  if (!param.needs_grad)
    return true;
  if (!argument || !gradient)
    return gradient_error(
        "Missing ndarray gradient binding for needs_grad argument");
  if (!validate_gradient_pair(*argument, *gradient))
    return false;
  const auto &array = argument->value.ndarray;
  auto type = param.get_element_type();
  // LLVM keeps the full ndarray ABI struct; GFX reconstructs scalar/tensor
  // parameter metadata from the serialized argument attributes.
  if (auto *array_type = type->cast<taichi::lang::StructType>()) {
    type = taichi::lang::DataType(
               array_type->get_element_type(
                   {taichi::lang::TypeFactory::DATA_PTR_POS_IN_NDARRAY}))
               .ptr_removed();
  }
  using taichi::lang::PrimitiveType;
  bool dtype_matches =
      (array.elem_type == TI_DATA_TYPE_F16 && type == PrimitiveType::f16) ||
      (array.elem_type == TI_DATA_TYPE_F32 && type == PrimitiveType::f32) ||
      (array.elem_type == TI_DATA_TYPE_F64 && type == PrimitiveType::f64);
  const auto &element_shape = param.element_shape;
  if (!dtype_matches || element_shape.size() != array.elem_shape.dim_count ||
      !std::equal(element_shape.begin(), element_shape.end(),
                  array.elem_shape.dims) ||
      array.shape.dim_count + element_shape.size() != param.total_dim)
    return gradient_error(
        "Primal ndarray does not match the exported gradient ABI");
  return true;
}
}  // namespace

namespace capi {
void BoundKernelArguments::specialize(
    Runtime &runtime, const std::vector<uint32_t> &constant_args) {
  using taichi::lang::NativeAccelerationStructureKernelBinding;
  using taichi::lang::NativeImageKernelBinding;
  for (const auto &binding : kernel_resources) {
    const auto *image = dynamic_cast<const NativeImageKernelBinding *>(binding.get());
    const auto *acceleration =
        dynamic_cast<const NativeAccelerationStructureKernelBinding *>(binding.get());
    if (runtime.arch != taichi::Arch::vulkan ||
        (!acceleration && (!image || !image->sampled_only())))
      throw MemoryBindingError("Managed kernel specialization requires Vulkan sampled images or acceleration structures");
  }
  auto *selected = owner->get().specialize_kernel(
      *kernel, *context, constant_args, private_workspaces);
  if (selected == kernel)
    return;
  // Managed descriptors belong to the prepared invocation and reference the
  // exact callable they were checked against. Rebind once during prepare.
  for (auto &binding : kernel_resources) {
    if (const auto *image = dynamic_cast<const NativeImageKernelBinding *>(binding.get())) {
      binding = std::make_shared<NativeImageKernelBinding>(
          image->image(), image->argument(), runtime.arch, runtime.get(), *selected, *context);
    } else {
      const auto &acceleration = static_cast<const NativeAccelerationStructureKernelBinding &>(*binding);
      binding = std::make_shared<NativeAccelerationStructureKernelBinding>(
          acceleration.resource(), acceleration.argument(), runtime.arch, runtime.get(), *selected, *context);
    }
  }
  kernel = selected;
}

void validate_kernel_ndarray_binding(Runtime &runtime,
                                     const Runtime::KernelBinding &kernel,
                                     uint32_t index,
                                     const TiArgument &argument,
                                     const TiNdArrayBinding *binding) {
  if (argument.type != TI_ARGUMENT_TYPE_NDARRAY)
    throw MemoryBindingError("ArgPack array member requires an ndarray");
  const auto parameter = kernel.kernel->nested_parameters.find({int(index)});
  if (parameter == kernel.kernel->nested_parameters.end() ||
      parameter->second.ptype != ParameterType::kNdarray)
    throw MemoryBindingError("ArgPack member is not a compiled ndarray");
  const auto expected = kernel.layouts.find(index);
  const auto *gradient = binding ? binding->gradient : nullptr;
  if (expected != kernel.layouts.end()) {
    if (!binding || gradient)
      throw MemoryBindingError("Structure array needs its layout and no gradient");
    validate_struct_argument(runtime, argument, binding->layout, expected->second,
                              binding->layout_version, parameter->second.total_dim);
  } else {
    if (binding && (binding->layout || binding->layout_version || !gradient))
      throw MemoryBindingError("Unexpected structure layout binding");
    validate_kernel_array(runtime, *kernel.kernel, kernel.export_name,
                          parameter->first, argument.value.ndarray);
  }
  if (gradient && (!parameter->second.needs_grad ||
                   !validate_gradient_pair(argument, *gradient)))
    throw MemoryBindingError("Invalid ArgPack ndarray gradient");
  if (!validate_gradient_parameter(parameter->second, &argument, gradient))
    throw MemoryBindingError("Missing or incompatible ArgPack ndarray gradient");
  if (gradient)
    validate_array_storage(runtime, *gradient, true);
}

taichi::lang::DataType ndarray_scalar_type(TiDataType type) {
  return primitive_type(type);
}

uint64_t validated_ndarray_bytes(Runtime &runtime,
                                 const TiNdArray &array,
                                 uint64_t *element_bytes,
                                 bool prepared_external_access) {
  const auto checked =
      validate_array_storage(runtime, array, false, prepared_external_access);
  if (element_bytes)
    *element_bytes = checked.layout.element_bytes;
  return checked.layout.bytes;
}

NdArrayStorageLayout ndarray_storage_layout(const TiNdArray &array) {
  return array_storage_layout(array);
}

NdArrayStorageLayout struct_ndarray_storage_layout(
    const TiNdArray &array, const taichi::lang::aot::StructLayout &layout) {
  if (array.elem_type != TI_DATA_TYPE_UNKNOWN ||
      array.elem_shape.dim_count != 0 ||
      array.shape.dim_count > kTiNdShapeDimensionCapacity)
    throw MemoryBindingError("Structure ndarray type or rank is invalid");
  uint64_t bytes = layout.stride;
  for (uint32_t i = 0; i < array.shape.dim_count; ++i) {
    const auto extent = array.shape.dims[i];
    if (extent > std::numeric_limits<int>::max() ||
        (extent && bytes > std::numeric_limits<uint64_t>::max() / extent))
      throw MemoryBindingError("Structure ndarray shape overflows native indexing");
    bytes *= extent;
  }
  return {bytes, layout.stride, static_cast<uint32_t>(layout.alignment)};
}

uint64_t validated_struct_ndarray_bytes(Runtime &runtime,
                                        const TiNdArray &array,
                                        TiNdArrayLayout handle,
                                        uint32_t version,
                                        bool prepared_external_access) {
  if (version != taichi::lang::aot::StructLayout::kVersion)
    throw MemoryBindingError("Unsupported structure ndarray layout version");
  const auto layout = struct_ndarray_storage_layout(array, runtime.get_layout(handle));
  const auto memory = runtime.get_memory(array.memory, prepared_external_access);
  if (memory.dense_layout)
    throw MemoryBindingError("Structure ndarray cannot reinterpret a strided member view");
  taichi::lang::validate_native_shader_storage(runtime.arch, memory.allocation);
  if (memory.size < layout.bytes)
    throw MemoryBindingError("Structure ndarray buffer is smaller than its declared shape");
  if (memory.base_offset % layout.alignment)
    throw MemoryBindingError("Imported memory does not satisfy structure alignment");
  return layout.bytes;
}

taichi::lang::NativeArrayBinding project_struct_ndarray_member(
    const TiNdArray &array,
    const taichi::lang::aot::StructLayout &layout,
    const std::string &path,
    const std::vector<std::uint32_t> &component) {
  using namespace taichi::lang;
  const auto parent = struct_ndarray_storage_layout(array, layout);
  const auto member = std::find_if(layout.members.begin(), layout.members.end(),
                                   [&](const auto &m) { return m.path == path; });
  if (member == layout.members.end())
    throw MemoryBindingError("Unknown structure ndarray member: " + path);
  NativeArrayBinding result;
  result.bytes = parent.bytes;
  result.scalar_type = member->scalar_type;
  result.shape.assign(array.shape.dims, array.shape.dims + array.shape.dim_count);
  result.element_shape.assign(member->shape.begin(), member->shape.end());
  auto strides = std::make_shared<NativeArrayStrides>();
  auto packed_strides = [](const auto &shape, std::uint64_t stride) {
    std::vector<std::int64_t> result(shape.size());
    for (std::size_t i = shape.size(); i > 0; --i) {
      if (stride > std::uint64_t(std::numeric_limits<std::int64_t>::max()) ||
          (shape[i - 1] &&
           stride > std::uint64_t(std::numeric_limits<std::int64_t>::max()) /
                        shape[i - 1]))
        throw MemoryBindingError("Structure member strides overflow address space");
      result[i - 1] = stride;
      stride *= shape[i - 1];
    }
    return result;
  };
  strides->index_bytes = packed_strides(result.shape, layout.stride);
  strides->element_bytes =
      packed_strides(result.element_shape, data_type_size(result.scalar_type));
  std::uint64_t offset = member->offset;
  if (offset > std::uint64_t(std::numeric_limits<std::int64_t>::max()))
    throw MemoryBindingError("Structure member offset overflows address space");
  if (!component.empty()) {
    if (component.size() != result.element_shape.size())
      throw MemoryBindingError("Structure member component rank does not match its tensor shape");
    for (std::size_t axis = 0; axis < component.size(); ++axis) {
      if (component[axis] >= result.element_shape[axis])
        throw MemoryBindingError("Structure member component index is out of bounds");
      // packed_strides proved the full tensor size fits int64; an in-bounds
      // component's product and sum therefore fit within that same tensor.
      const auto delta = component[axis] *
                         static_cast<std::uint64_t>(strides->element_bytes[axis]);
      if (delta > std::uint64_t(std::numeric_limits<std::int64_t>::max()) - offset)
        throw MemoryBindingError("Structure member component offset overflows address space");
      offset += delta;
    }
    result.element_shape.clear();
    strides->element_bytes.clear();
  }
  // Empty arrays have no member address. Keep their logical extent zero even
  // when the selected member has a nonzero offset in a populated record.
  strides->byte_offset = parent.bytes ? offset : 0;
  result.strides = std::move(strides);
  validate_native_dense_array_layout(result);
  return result;
}

taichi::lang::NativeArrayBinding bind_native_array(
    Runtime &runtime,
    const TiNdArray &array,
    bool prepared_external_access) {
  const auto bytes = validated_ndarray_bytes(runtime, array, nullptr,
                                             prepared_external_access);
  const auto memory =
      runtime.get_memory(array.memory, prepared_external_access);
  taichi::lang::NativeArrayBinding result{memory.allocation.get_ptr(memory.byte_offset), bytes,
          ndarray_scalar_type(array.elem_type),
          {array.shape.dims, array.shape.dims + array.shape.dim_count},
          {array.elem_shape.dims, array.elem_shape.dims + array.elem_shape.dim_count},
          memory.base_offset};
  if (memory.dense_layout) {
    const auto &layout = *memory.dense_layout;
    result.bytes = memory.size;
    result.strides = std::make_shared<const taichi::lang::NativeArrayStrides>(
        taichi::lang::NativeArrayStrides{layout.index_strides_bytes,
                                       layout.element_strides_bytes,
                                       layout.byte_offset});
  }
  return result;
}

static const taichi::lang::storage::DenseStorageDescriptor &bind_dense_view(
    BoundKernelArguments &packet,
    PlanArrayViews *views,
    const TiNdArray &ndarray,
    const Runtime::MemoryAllocation &memory,
    const NdArrayStorageLayout &layout) {
  namespace storage = taichi::lang::storage;
  // The runtime lock fixes the offset and strides of a live memory handle.
  // A packed allocation can still be passed with different logical shapes
  // and types. Never infer those from the handle or the device address.
  const auto scalar = ndarray_scalar_type(ndarray.elem_type);
  if (views) {
    const auto it = views->find(ndarray.memory);
    if (it != views->end()) {
      const auto &view = *it->second;
      if (view.scalar_type() == scalar &&
          view.index_rank() == ndarray.shape.dim_count &&
          view.element_rank() == ndarray.elem_shape.dim_count) {
        bool same = true;
        for (std::size_t i = 0; i < view.index_rank(); ++i)
          same &= view.index_extent(i) == ndarray.shape.dims[i];
        for (std::size_t i = 0; i < view.element_rank(); ++i)
          same &= view.element_extent(i) == ndarray.elem_shape.dims[i];
        if (same)
          return view;
      }
    }
  }
  if (memory.byte_offset > std::numeric_limits<int64_t>::max())
    throw MemoryBindingError(
        "Execution view offset exceeds dense indexing");
  storage::DenseStorageLayoutSpec spec = memory.dense_layout
      ? *memory.dense_layout : storage::DenseStorageLayoutSpec{};
  spec.scalar_type = scalar;
  spec.byte_offset = static_cast<int64_t>(memory.byte_offset);
  spec.index_shape.assign(ndarray.shape.dims,
                          ndarray.shape.dims + ndarray.shape.dim_count);
  spec.element_shape.assign(
      ndarray.elem_shape.dims,
      ndarray.elem_shape.dims + ndarray.elem_shape.dim_count);
  auto strides = [](const std::vector<int64_t> &shape, uint64_t bytes) {
    std::vector<int64_t> result(shape.size());
    for (std::size_t axis = shape.size(); axis-- > 0;) {
      if (bytes > std::numeric_limits<int64_t>::max())
        throw MemoryBindingError(
            "Execution view stride exceeds dense indexing");
      result[axis] = static_cast<int64_t>(bytes);
      if (shape[axis] && bytes > std::numeric_limits<uint64_t>::max() /
                                     static_cast<uint64_t>(shape[axis]))
        throw MemoryBindingError(
            "Execution view stride overflows address space");
      bytes *= static_cast<uint64_t>(shape[axis]);
    }
    return result;
  };
  if (!memory.dense_layout) {
    spec.index_strides_bytes = strides(spec.index_shape, layout.element_bytes);
    spec.element_strides_bytes = strides(
        spec.element_shape, taichi::lang::data_type_size(spec.scalar_type));
  }
  auto built = storage::build_dense_storage_descriptor(
      storage::StorageOwnerRef::external_managed(
          reinterpret_cast<std::uintptr_t>(ndarray.memory), 1, 1),
      storage::StorageSourceKind::kExternalDense, spec);
  if (!built)
    throw MemoryBindingError(
        "Execution view has an unsupported dense layout");
  auto descriptor = std::make_unique<storage::DenseStorageDescriptor>(
      std::move(*built.descriptor));
  const auto *result = descriptor.get();
  packet.views.emplace_back(std::move(descriptor));
  if (views)
    views->insert_or_assign(ndarray.memory, result);
  return *result;
}

std::unique_ptr<BoundKernelArguments> bind_kernel_arguments(
    Runtime &runtime2,
    TiKernel kernel,
    uint32_t arg_count,
    const TiArgument *args,
    uint32_t binding_count,
    const TiNdArrayBinding *bindings,
    bool cpu_bounded_range,
    const std::map<uint32_t, std::shared_ptr<taichi::lang::NativeResource>>
        &resources,
    bool prepared_external_access,
    taichi::lang::aot::Kernel *instance_kernel,
    PlanArrayViews *views) {
  TI_CAPI_ARGUMENT_NULL_RV(kernel);
  if (arg_count > 0) {
    TI_CAPI_ARGUMENT_NULL_RV(args);
  }
  // Both LLVM and GFX use the exported callable's sized argument buffer.
  // Validate against that ABI after ArgPack expansion below; the historical
  // 64-slot limit does not describe either backend's argument storage.

  const auto &kernel_binding = runtime2.get_kernel(kernel);
  // A validated SNode instance supplies an ABI-identical resource view. The
  // original public handle still owns layout reflection and admission; no
  // module entry or shared pointer is changed to select the instance.
  auto ti_kernel = instance_kernel ? instance_kernel : kernel_binding.kernel;
  for (const auto &[index, resource] : resources) {
    if (index >= arg_count || !resource)
      throw MemoryBindingError("Invalid managed kernel resource argument");
    if (args[index].type == TI_ARGUMENT_TYPE_NATIVE_RESOURCE_EXT)
      throw MemoryBindingError("Kernel resource has both public and private owners");
  }
  auto expanded = expand_argpack_arguments(runtime2, kernel_binding, arg_count,
                                           args, binding_count, bindings, resources);
  if (expanded.expanded) {
    arg_count = static_cast<uint32_t>(expanded.arguments.size());
    args = expanded.arguments.data();
    binding_count = static_cast<uint32_t>(expanded.bindings.size());
    bindings = expanded.bindings.data();
  }
  if (arg_count != ti_kernel->args_type->elements().size()) {
    throw MemoryBindingError(
        "Argument count does not match the exported kernel ABI");
  }
  const auto &managed = expanded.expanded ? expanded.resources : resources;

  if (binding_count)
    TI_CAPI_ARGUMENT_NULL_RV(bindings);
  if (binding_count > arg_count) {
    gradient_error("Too many ndarray bindings");
    return nullptr;
  }
  // Layout and gradient slots are disjoint and use the same checked index.
  // The input descriptors live through this call, including expanded packs.
  std::vector<const TiNdArrayBinding *> bound_args(
      binding_count ? arg_count : 0, nullptr);
  auto gradient_at = [&](uint32_t index) -> const TiNdArray * {
    return index < bound_args.size() && bound_args[index]
               ? bound_args[index]->gradient
               : nullptr;
  };
  for (uint32_t i = 0; i < binding_count; ++i) {
    const auto &binding = bindings[i];
    const auto index = binding.argument_index;
    if (index >= arg_count || bound_args[index]) {
      throw MemoryBindingError("Duplicate or out-of-range ndarray binding");
    }
    bound_args[index] = &binding;
    auto expected = kernel_binding.layouts.find(index);
    if (expected == kernel_binding.layouts.end()) {
      if (binding.layout || binding.layout_version != 0 || !binding.gradient) {
        throw MemoryBindingError("Unexpected structure layout binding");
      }
    } else if (binding.gradient) {
      throw MemoryBindingError("Structure ndarray gradients are not supported");
    }
  }
  for (const auto &[index, expected] : kernel_binding.layouts) {
    if (index >= bound_args.size() || !bound_args[index]) {
      throw MemoryBindingError("Missing structure ndarray layout binding");
    }
    const auto &binding = *bound_args[index];
    validate_struct_argument(
        runtime2, args[index], binding.layout, expected, binding.layout_version,
        ti_kernel->nested_parameters.at({int(index)}).total_dim,
        prepared_external_access);
  }
  for (uint32_t i = 0; i < binding_count; ++i) {
    const auto &binding = bindings[i];
    if (!binding.gradient)
      continue;
    const auto index = binding.argument_index;
    auto param = ti_kernel->nested_parameters.find({static_cast<int>(index)});
    if (param == ti_kernel->nested_parameters.end() ||
        !param->second.needs_grad) {
      gradient_error("Gradient target was not exported with needs_grad");
      return nullptr;
    }
    if (!validate_gradient_pair(args[index], *binding.gradient))
      return nullptr;
  }
  for (const auto &entry : ti_kernel->nested_parameters) {
    const auto type = entry.second.ptype;
    const bool cpu_image = taichi::arch_is_cpu(runtime2.arch) &&
                           (type == ParameterType::kTexture || type == ParameterType::kRWTexture);
    if ((cpu_image || (runtime2.arch == taichi::Arch::cuda &&
                       type == ParameterType::kRWTexture)) &&
        entry.first.size() == 1) {
      const auto index = static_cast<uint32_t>(entry.first.front());
      if (index >= arg_count ||
          (!managed.count(index) &&
           args[index].type != TI_ARGUMENT_TYPE_NATIVE_RESOURCE_EXT))
        throw MemoryBindingError(cpu_image ? "CPU textures require a managed image"
                                           : "CUDA RWTexture requires a managed image");
    }
    if (!entry.second.needs_grad)
      continue;
    if (entry.first.size() != 1) {
      gradient_error(
          "Nested gradient arguments are not supported by this extension");
      return nullptr;
    }
    auto index = static_cast<uint32_t>(entry.first[0]);
    if (!validate_gradient_parameter(
            entry.second, index < arg_count ? &args[index] : nullptr,
            gradient_at(index)))
      return nullptr;
  }

  auto result = std::make_unique<BoundKernelArguments>();
  result->owner = kernel_binding.owner;
  result->kernel = ti_kernel;
#ifdef TI_WITH_RUNTIME_C_API
  result->context = make_borrowed_launch_context(ti_kernel, cpu_bounded_range);
#else
  result->context =
      std::make_unique<taichi::lang::LaunchContextBuilder>(ti_kernel, cpu_bounded_range);
#endif
  auto &builder = *result->context;
  auto &devallocs = result->allocations;

  // Top-level slots share a one-index scratch path. The builder copies
  // retained keys, while allocation and ABI checks stay per argument.
  std::vector<int> path(arg_count ? 1 : 0);
  for (uint32_t i = 0; i < arg_count; ++i) {
    path.front() = static_cast<int>(i);
    if (args[i].type == TI_ARGUMENT_TYPE_NATIVE_RESOURCE_EXT) {
      auto resource = runtime2.native_resource_registry().get(
          args[i].value.native_resource);
      if (auto pack = std::dynamic_pointer_cast<ArgPackResource>(resource))
        resource = pack->storage;
      try {
        auto binding = taichi::lang::prepare_native_kernel_resource(
            std::move(resource), std::vector<int>{int(i)}, runtime2.arch,
            runtime2.get(), *ti_kernel, builder);
        binding->validate(runtime2.arch, runtime2.get(), *ti_kernel, builder,
                          {});
        result->kernel_resources.push_back(std::move(binding));
        result->native_resources.push_back(args[i].value.native_resource);
      } catch (const std::invalid_argument &error) {
        throw MemoryBindingError(error.what());
      }
      continue;
    }
    if (const auto resource = managed.find(i); resource != managed.end()) {
      auto owner = resource->second;
      if (auto pack = std::dynamic_pointer_cast<ArgPackResource>(owner))
        owner = pack->storage;
      try {
        result->kernel_resources.push_back(
            taichi::lang::prepare_native_kernel_resource(
                std::move(owner), std::vector<int>{int(i)}, runtime2.arch,
                runtime2.get(), *ti_kernel, builder));
      } catch (const std::invalid_argument &error) {
        throw MemoryBindingError(error.what());
      }
      continue;
    }
    const auto &arg = args[i];
    switch (arg.type) {
      case TI_ARGUMENT_TYPE_SCALAR: {
        if (!with_scalar_value(arg.value.scalar, [&](auto value) {
              const auto type =
                  arg.value.scalar.type == TI_DATA_TYPE_F16
                      ? taichi::lang::PrimitiveType::f16
                      : taichi::lang::get_data_type<decltype(value)>();
              if (type !=
                  taichi::lang::DataType(
                      ti_kernel->args_type->elements()[i].type)) {
                throw MemoryBindingError(
                    "Scalar type does not match the exported kernel ABI");
              }
              if (arg.value.scalar.type == TI_DATA_TYPE_F16)
                builder.set_arg_float(path, value);
              else
                builder.set_arg(path, value);
            })) {
          ti_set_last_error(
              TI_ERROR_ARGUMENT_OUT_OF_RANGE,
              ("args[" + std::to_string(i) + "].value.scalar.type").c_str());
          return nullptr;
        }
        break;
      }

      case TI_ARGUMENT_TYPE_I32: {
        builder.set_arg(path, arg.value.i32);
        break;
      }
      case TI_ARGUMENT_TYPE_F32: {
        builder.set_arg(path, arg.value.f32);
        break;
      }
      case TI_ARGUMENT_TYPE_NDARRAY: {
        const TiNdArray &ndarray = arg.value.ndarray;
        // Structure bindings already passed their own ABI validation. Only
        // scalar/tensor arrays carry the corresponding logical byte layout.
        const bool structure = kernel_binding.layouts.count(i) != 0;
        const auto checked = structure
            ? CheckedArray{runtime2.get_memory(ndarray.memory,
                                               prepared_external_access), {}}
            : validate_kernel_array(runtime2, *ti_kernel,
                                    kernel_binding.export_name, path, ndarray,
                                    prepared_external_access);
        TI_CAPI_ARGUMENT_NULL_RV(args[i].value.ndarray.memory);
        const auto &memory = checked.memory;
        result->memories.push_back(ndarray.memory);
        const auto *grad = gradient_at(i);
        if (memory.local_tensor_workspace && !grad)
          result->private_workspaces.push_back(i);
        std::optional<Runtime::MemoryAllocation> gradient_memory;
        if (grad) {
          gradient_memory = validate_array_storage(
              runtime2, *grad, true, prepared_external_access).memory;
          result->memories.push_back(grad->memory);
        }
        if (memory.dense_layout || (gradient_memory && gradient_memory->dense_layout)) {
          if (grad)
            throw MemoryBindingError("Strided storage view gradients are not qualified");
        }
        if (memory.dense_layout || memory.byte_offset ||
            (gradient_memory && gradient_memory->byte_offset)) {
          namespace storage = taichi::lang::storage;
          const auto layout =
              structure ? ndarray_storage_layout(ndarray) : checked.layout;
          const auto &descriptor =
              bind_dense_view(*result, views, ndarray, memory, layout);
          storage::ResolvedDenseBinding resolved;
          resolved.allocation = memory.allocation;
          resolved.byte_offset = memory.byte_offset;
          resolved.byte_size = memory.dense_layout ? memory.size : layout.bytes;
          resolved.runtime_signature =
              reinterpret_cast<std::uintptr_t>(ndarray.memory);
          resolved.valid = true;
          storage::ResolvedDenseBinding gradient;
          if (grad) {
            const auto &grad_memory = *gradient_memory;
            gradient.allocation = grad_memory.allocation;
            gradient.byte_offset = grad_memory.byte_offset;
            gradient.byte_size = layout.bytes;
            gradient.runtime_signature =
                reinterpret_cast<std::uintptr_t>(grad->memory);
            gradient.valid = true;
          }
          builder.set_arg_resolved_dense_storage(
              path, descriptor, resolved,
              gradient.valid ? &gradient : nullptr);
          break;
        }

        if (ndarray.shape.dim_count > kTiNdShapeDimensionCapacity) {
          ti_set_last_error(
              TI_ERROR_ARGUMENT_OUT_OF_RANGE,
              ("args[" + std::to_string(i) + "].value.ndarray.shape.dim_count")
                  .c_str());
          return nullptr;
        }
        if (ndarray.elem_shape.dim_count > kTiNdShapeDimensionCapacity) {
          ti_set_last_error(TI_ERROR_ARGUMENT_OUT_OF_RANGE,
                            ("args[" + std::to_string(i) +
                             "].value.ndarray.elem_shape.dim_count")
                                .c_str());
          return nullptr;
        }

        std::vector<int> shape(ndarray.shape.dims,
                               ndarray.shape.dims + ndarray.shape.dim_count);

        // GFX launch contexts retain these allocation descriptors until cold
        // recording completes. Offset views use the dense descriptor above.
        auto devalloc =
            std::make_unique<taichi::lang::DeviceAllocation>(memory.allocation);
        std::unique_ptr<taichi::lang::DeviceAllocation> gradalloc;
        if (gradient_memory) {
          gradalloc = std::make_unique<taichi::lang::DeviceAllocation>(
              gradient_memory->allocation);
        }
        builder.set_arg_ndarray_impl(path, (intptr_t)devalloc.get(), shape,
                                     (intptr_t)gradalloc.get());
        if (gradalloc)
          devallocs.emplace_back(std::move(gradalloc));

        devallocs.emplace_back(std::move(devalloc));
        break;
      }
      case TI_ARGUMENT_TYPE_TEXTURE: {
        TI_CAPI_ARGUMENT_NULL_RV(args[i].value.texture.image);
        std::unique_ptr<taichi::lang::DeviceAllocation> devalloc =
            std::make_unique<taichi::lang::DeviceAllocation>(
                runtime2.bind_image(arg.value.texture));
        result->images.push_back(arg.value.texture.image);
        int width = arg.value.texture.extent.width;
        int height = arg.value.texture.extent.height;
        int depth = arg.value.texture.extent.depth;
        builder.set_arg_rw_texture_impl(path, (intptr_t)devalloc.get(),
                                        {width, height, depth});
        devallocs.emplace_back(std::move(devalloc));
        break;
      }
      case TI_ARGUMENT_TYPE_VALUE_EXT: {
        const auto &values = runtime2.get_kernel_value_arguments(kernel).value_arguments;
        const auto found = values.find(i);
        if (found == values.end())
          throw MemoryBindingError("Argument has no exported pure value layout");
        const auto &window = found->second;
        const auto &value = arg.value.value;
        // Existing C clients may still supply the complete compiled window.
        // New reflection excludes only trailing padding, never member slots.
        if ((value.size != window.payload_size && value.size != window.size) ||
            (value.size && !value.data))
          throw MemoryBindingError("Value storage must match the compiled argument size");
        if (window.size > value.size)
          std::memset(builder.get_context().arg_buffer + window.offset + value.size,
                      0, window.size - value.size);
        if (value.size)
          std::memcpy(builder.get_context().arg_buffer + window.offset,
                      value.data, value.size);
        break;
      }
      case TI_ARGUMENT_TYPE_TENSOR: {
        auto &tensor = arg.value.tensor;
        const uint32_t capacity = ti_tensor_value_capacity(tensor.type);
        if (capacity != 0 && tensor.contents.length > capacity) {
          ti_set_last_error(
              TI_ERROR_ARGUMENT_OUT_OF_RANGE,
              ("args[" + std::to_string(i) + "].value.tensor.contents.length")
                  .c_str());
          return nullptr;
        }
        if (tensor.type == TI_DATA_TYPE_I16 ||
            tensor.type == TI_DATA_TYPE_U16 ||
            tensor.type == TI_DATA_TYPE_F16) {
          for (int j = 0; j < tensor.contents.length; j++) {
            builder.set_struct_arg_impl({(int)i, j},
                                        tensor.contents.data.x16[j]);
          }
        } else if (tensor.type == TI_DATA_TYPE_I32 ||
                   tensor.type == TI_DATA_TYPE_U32 ||
                   tensor.type == TI_DATA_TYPE_F32) {
          for (int j = 0; j < tensor.contents.length; j++) {
            builder.set_struct_arg_impl({(int)i, j},
                                        tensor.contents.data.x32[j]);
          }
        } else {
          ti_set_last_error(TI_ERROR_NOT_SUPPORTED,
                            ("args[" + std::to_string(i) + "].type").c_str());
          return nullptr;
        }
        break;
      }
      default: {
        ti_set_last_error(TI_ERROR_ARGUMENT_OUT_OF_RANGE,
                          ("args[" + std::to_string(i) + "].type").c_str());
        return nullptr;
      }
    }
  }
  // Direct launches and prepared dispatches share this binding boundary.
  // Conflicting single-level views need an ordered dispatch boundary.
  if (!result->kernel_resources.empty()) {
    try {
      taichi::lang::validate_image_aliases(result->kernel_resources);
    } catch (const std::invalid_argument &error) {
      throw MemoryBindingError(error.what());
    }
  }
  return result;
}

std::unique_ptr<BoundGraphArguments> bind_graph_arguments(
    Runtime &runtime2,
    TiComputeGraph compute_graph,
    uint32_t arg_count,
    const TiNamedArgument *args,
    uint32_t binding_count,
    const TiNamedNdArrayBinding *bindings) {
  TI_CAPI_ARGUMENT_NULL_RV(compute_graph);
  if (arg_count > 0) {
    TI_CAPI_ARGUMENT_NULL_RV(args);
  }
  // Named Graph inputs are a map shared by its dispatches, not a fixed-size
  // kernel argument array. Each dispatch retains its exported ABI validation.

  const auto &graph_binding = runtime2.get_graph(compute_graph);
  auto &graph = *graph_binding.graph;
  std::unordered_map<std::string, const TiArgument *> named_args;
  // Native image owners and encoded values need the compiled parameter
  // layouts. Use the same dispatch binder as ArgPacks, not legacy IValues.
  bool has_kernel_arguments = false;
  for (uint32_t i = 0; i < arg_count; ++i) {
    TI_CAPI_ARGUMENT_NULL_RV(args[i].name);
    has_kernel_arguments |= args[i].argument.type == TI_ARGUMENT_TYPE_NATIVE_RESOURCE_EXT ||
                            args[i].argument.type == TI_ARGUMENT_TYPE_VALUE_EXT;
    if (!named_args.emplace(args[i].name, &args[i].argument).second) {
      gradient_error("Duplicate Graph argument name");
      return nullptr;
    }
  }
  if (has_kernel_arguments ||
      std::any_of(graph.args.begin(), graph.args.end(), [&](const auto &entry) {
        return entry.second.tag == taichi::lang::aot::ArgKind::kArgPack ||
               entry.second.tag == taichi::lang::aot::ArgKind::kTextureCollection ||
               (taichi::arch_is_cpu(runtime2.arch) &&
                (entry.second.tag == taichi::lang::aot::ArgKind::kTexture ||
                 entry.second.tag == taichi::lang::aot::ArgKind::kRWTexture)) ||
               (runtime2.arch == taichi::Arch::cuda &&
                entry.second.tag == taichi::lang::aot::ArgKind::kRWTexture);
      })) {
    if (named_args.size() != graph.args.size())
      throw MemoryBindingError("Argument names do not match the exported Graph ABI");
    for (const auto &[name, symbol] : graph.args) {
      const auto found = named_args.find(name);
      if (found == named_args.end())
        throw MemoryBindingError("Missing Graph argument: " + name);
      if (symbol.tag == taichi::lang::aot::ArgKind::kTextureCollection &&
          found->second->type != TI_ARGUMENT_TYPE_NATIVE_RESOURCE_EXT)
        throw MemoryBindingError("Graph TextureCollection requires a native image collection");
    }
    if (binding_count)
      TI_CAPI_ARGUMENT_NULL_RV(bindings);
    std::unordered_map<std::string, const TiNamedNdArrayBinding *> named_bindings;
    for (uint32_t i = 0; i < binding_count; ++i) {
      TI_CAPI_ARGUMENT_NULL_RV(bindings[i].name);
      const auto symbol = graph.args.find(bindings[i].name);
      if (symbol == graph.args.end() ||
          symbol->second.tag != taichi::lang::aot::ArgKind::kNdarray ||
          !named_bindings.emplace(bindings[i].name, &bindings[i]).second)
        throw MemoryBindingError("Unknown or duplicate Graph ndarray binding");
    }
    auto result = std::make_unique<BoundGraphArguments>();
    result->owner = graph_binding.owner;
    result->graph = &graph;
    std::unordered_set<std::string> used_gradients;
    for (const auto &dispatch : graph.dispatches) {
      if (!dispatch.compiled_kernel)
        throw MemoryBindingError("AOT Graph contains an unresolved kernel");
      std::vector<TiArgument> values;
      std::vector<TiNdArrayBinding> descriptors;
      for (uint32_t i = 0; i < dispatch.symbolic_args.size(); ++i) {
        const auto &symbol = dispatch.symbolic_args[i];
        values.push_back(*named_args.at(symbol.name));
        const auto found = named_bindings.find(symbol.name);
        if (found == named_bindings.end())
          continue;
        const auto &source = *found->second;
        auto *gradient = source.gradient;
        if (gradient) {
          auto physical = std::vector<int>{int(i)};
          for (const auto &binding : dispatch.argument_bindings)
            if (binding.logical == physical) {
              physical = binding.physical;
              break;
            }
          const auto parameter = dispatch.compiled_kernel->nested_parameters.find(physical);
          if (parameter != dispatch.compiled_kernel->nested_parameters.end() &&
              parameter->second.needs_grad)
            used_gradients.insert(symbol.name);
          else
            gradient = nullptr;
        }
        if (source.layout || source.layout_version || gradient)
          descriptors.push_back({i, source.layout_version, source.layout, gradient});
      }
      auto bound = bind_kernel_arguments(
          runtime2, graph_binding.owner->get_kernel_handle(dispatch.kernel_name),
          static_cast<uint32_t>(values.size()), values.data(),
          static_cast<uint32_t>(descriptors.size()), descriptors.data());
      if (!bound)
        return nullptr;
      result->images.insert(result->images.end(), bound->images.begin(), bound->images.end());
      result->memories.insert(result->memories.end(), bound->memories.begin(), bound->memories.end());
      result->native_resources.insert(result->native_resources.end(),
                                       bound->native_resources.begin(), bound->native_resources.end());
      result->dispatch_arguments.push_back(std::move(bound));
    }
    for (const auto &[name, binding] : named_bindings)
      if (binding->gradient && !used_gradients.count(name))
        throw MemoryBindingError("Graph gradient target was not exported with needs_grad");
    return result;
  }
  if (binding_count)
    TI_CAPI_ARGUMENT_NULL_RV(bindings);
  if (binding_count > arg_count) {
    gradient_error("Too many Graph ndarray bindings");
    return nullptr;
  }
  std::unordered_map<std::string, const TiNamedNdArrayBinding *> bound_args;
  std::vector<TiNamedNdArrayGradientBinding> gradient_bindings;
  gradient_bindings.reserve(binding_count);
  for (uint32_t i = 0; i < binding_count; ++i) {
    const auto &binding = bindings[i];
    TI_CAPI_ARGUMENT_NULL_RV(binding.name);
    auto arg = named_args.find(binding.name);
    if (arg == named_args.end() ||
        !bound_args.emplace(binding.name, &binding).second) {
      throw MemoryBindingError("Unknown or duplicate Graph ndarray binding");
    }
    auto expected = graph_binding.layouts.find(binding.name);
    if (expected == graph_binding.layouts.end()) {
      if (binding.layout || binding.layout_version != 0 || !binding.gradient) {
        throw MemoryBindingError("Unexpected Graph structure layout binding");
      }
    } else if (binding.gradient) {
      throw MemoryBindingError("Structure ndarray gradients are not supported");
    }
    if (binding.gradient)
      gradient_bindings.push_back({binding.name, *binding.gradient});
  }
  for (const auto &[name, expected] : graph_binding.layouts) {
    auto arg = named_args.find(name);
    auto bound = bound_args.find(name);
    if (arg == named_args.end() || bound == bound_args.end()) {
      throw MemoryBindingError(
          "Missing Graph structure ndarray layout binding");
    }
    const auto &binding = *bound->second;
    validate_struct_argument(runtime2, *arg->second, binding.layout, expected,
                             binding.layout_version,
                             graph.args.at(name).field_dim);
  }
  const auto gradient_count = gradient_bindings.size();
  const auto *gradients = gradient_bindings.data();
  std::unordered_map<std::string, const TiNdArray *> gradient_args;
  for (uint32_t i = 0; i < gradient_count; ++i) {
    TI_CAPI_ARGUMENT_NULL_RV(gradients[i].name);
    const auto &binding = gradients[i];
    auto arg = named_args.find(binding.name);
    if (arg == named_args.end() ||
        !gradient_args.emplace(binding.name, &binding.gradient).second) {
      gradient_error("Unknown or duplicate Graph gradient name");
      return nullptr;
    }
    if (!validate_gradient_pair(*arg->second, binding.gradient))
      return nullptr;
  }
  std::unordered_set<std::string> required_gradients;
  // Validate every dispatch before executing any of them, including a reverse
  // dispatch that appears after otherwise valid forward work.
  for (const auto &dispatch : graph.dispatches) {
    if (dispatch.compiled_kernel == nullptr) {
      ti_set_last_error(TI_ERROR_CORRUPTED_DATA,
                        "AOT Graph contains an unresolved kernel");
      return nullptr;
    }
    for (const auto &entry : dispatch.compiled_kernel->nested_parameters) {
      if (!entry.second.needs_grad)
        continue;
      if (entry.first.size() != 1 || entry.first[0] < 0 ||
          entry.first[0] >= dispatch.symbolic_args.size()) {
        gradient_error("Unsupported Graph gradient argument metadata");
        return nullptr;
      }
      const auto &name = dispatch.symbolic_args[entry.first[0]].name;
      required_gradients.insert(name);
      auto arg = named_args.find(name);
      auto grad = gradient_args.find(name);
      if (!validate_gradient_parameter(
              entry.second, arg == named_args.end() ? nullptr : arg->second,
              grad == gradient_args.end() ? nullptr : grad->second))
        return nullptr;
    }
  }
  for (const auto &entry : gradient_args) {
    if (!required_gradients.count(entry.first)) {
      gradient_error("Graph gradient target was not exported with needs_grad");
      return nullptr;
    }
  }
  auto result = std::make_unique<BoundGraphArguments>();
  result->owner = graph_binding.owner;
  result->graph = &graph;
  auto &gradient_arrays = result->gradient_arrays;
  auto &gradient_views = result->gradients;
  auto &arg_map = result->arguments;
  auto &ndarrays = result->arrays;
  auto &textures = result->textures;
  auto &matrices = result->matrices;
  gradient_arrays.reserve(gradient_count);
  ndarrays.reserve(arg_count);
  textures.reserve(arg_count);
  matrices.reserve(arg_count);

  for (uint32_t i = 0; i < arg_count; ++i) {
    TI_CAPI_ARGUMENT_NULL_RV(args[i].name);

    const auto &arg = args[i];
    if (arg.argument.type == TI_ARGUMENT_TYPE_NDARRAY) {
      const auto &array = arg.argument.value.ndarray;
      // Legacy CGraph IValues carry an allocation, not a resolved finite view.
      // Reject before any dispatch; complete execution plans and kernels use
      // the resolved dense binder and preserve offsets on every backend.
      if (runtime2.get_memory(array.memory).dense_layout)
        throw MemoryBindingError(
            "Strided views require a kernel or complete execution plan; "
            "legacy AOT Graph arguments cannot represent the strides");
      if (runtime2.get_memory(array.memory).byte_offset)
        throw MemoryBindingError(
            "Offset views require a kernel or complete execution plan; "
            "legacy AOT Graph arguments cannot represent the offset");
      if (!graph_binding.layouts.count(arg.name)) {
        validate_array_storage(runtime2, array, true);
        const auto found = graph.args.find(arg.name);
        if (found == graph.args.end() ||
            found->second.tag != taichi::lang::aot::ArgKind::kNdarray ||
            found->second.dtype().get_element_type() !=
                primitive_type(array.elem_type) ||
            found->second.field_dim != array.shape.dim_count ||
            found->second.element_shape.size() != array.elem_shape.dim_count ||
            !std::equal(found->second.element_shape.begin(),
                        found->second.element_shape.end(),
                        array.elem_shape.dims)) {
          throw MemoryBindingError(
              "Ndarray dtype or shape does not match the exported Graph ABI");
        }
      }
      result->memories.push_back(array.memory);
      const auto grad = gradient_args.find(arg.name);
      if (grad != gradient_args.end()) {
        validate_array_storage(runtime2, *grad->second, true);
        const auto gradient_memory = runtime2.get_memory(grad->second->memory);
        if (gradient_memory.byte_offset || gradient_memory.dense_layout)
          throw MemoryBindingError(
              "Offset gradient views require a kernel or complete execution "
              "plan");
        result->memories.push_back(grad->second->memory);
      }
    }
    switch (arg.argument.type) {
      case TI_ARGUMENT_TYPE_SCALAR: {
        if (!with_scalar_value(arg.argument.value.scalar, [&](auto value) {
              const bool half =
                  arg.argument.value.scalar.type == TI_DATA_TYPE_F16;
              const auto type =
                  half ? taichi::lang::PrimitiveType::f16
                       : taichi::lang::get_data_type<decltype(value)>();
              const auto expected = graph.args.find(arg.name);
              if (expected == graph.args.end() ||
                  expected->second.tag != taichi::lang::aot::ArgKind::kScalar ||
                  expected->second.dtype() != type) {
                throw MemoryBindingError(
                    "Scalar type or name does not match the exported Graph "
                    "ABI");
              }
              // Graph IValues carry raw bits, unlike the C API's legacy f16
              // scalar representation. Convert before the shared Graph binder.
              if (half)
                arg_map.emplace(
                    arg.name,
                    taichi::lang::aot::IValue::create(
                        fp16_ieee_from_fp32_value(static_cast<float>(value))));
              else
                arg_map.emplace(arg.name,
                                taichi::lang::aot::IValue::create(value));
            })) {
          ti_set_last_error(
              TI_ERROR_ARGUMENT_OUT_OF_RANGE,
              ("args[" + std::to_string(i) + "].value.scalar.type").c_str());
          return nullptr;
        }
        break;
      }
      case TI_ARGUMENT_TYPE_I32: {
        arg_map.emplace(
            std::make_pair(arg.name, taichi::lang::aot::IValue::create<int32_t>(
                                         arg.argument.value.i32)));
        break;
      }
      case TI_ARGUMENT_TYPE_F32: {
        arg_map.emplace(std::make_pair(
            arg.name,
            taichi::lang::aot::IValue::create<float>(arg.argument.value.f32)));
        break;
      }
      case TI_ARGUMENT_TYPE_NDARRAY: {
        TI_CAPI_ARGUMENT_NULL_RV(args[i].argument.value.ndarray.memory);

        taichi::lang::DeviceAllocation devalloc =
            devmem2devalloc(runtime2, arg.argument.value.ndarray.memory);
        const TiNdArray &ndarray = arg.argument.value.ndarray;

        if (ndarray.shape.dim_count > kTiNdShapeDimensionCapacity) {
          ti_set_last_error(TI_ERROR_ARGUMENT_OUT_OF_RANGE,
                            ("args[" + std::to_string(i) +
                             "].argument.value.ndarray.shape.dim_count")
                                .c_str());
          return nullptr;
        }
        if (ndarray.elem_shape.dim_count > kTiNdShapeDimensionCapacity) {
          ti_set_last_error(TI_ERROR_ARGUMENT_OUT_OF_RANGE,
                            ("args[" + std::to_string(i) +
                             "].argument.value.ndarray.elem_shape.dim_count")
                                .c_str());
          return nullptr;
        }

        std::vector<int> shape(ndarray.shape.dims,
                               ndarray.shape.dims + ndarray.shape.dim_count);

        std::vector<int> elem_shape(
            ndarray.elem_shape.dims,
            ndarray.elem_shape.dims + ndarray.elem_shape.dim_count);

        auto structure = graph_binding.layouts.find(arg.name);
        if (structure != graph_binding.layouts.end()) {
          ndarrays.emplace_back(devalloc,
                                runtime2.get_layout(structure->second).type,
                                shape, ExternalArrayLayout::kAOS);
          arg_map.emplace(arg.name,
                          taichi::lang::aot::IValue::create(ndarrays.back()));
          break;
        }

        const taichi::lang::DataType *prim_ty;
        switch (ndarray.elem_type) {
          case TI_DATA_TYPE_F16:
            prim_ty = &taichi::lang::PrimitiveType::f16;
            break;
          case TI_DATA_TYPE_F32:
            prim_ty = &taichi::lang::PrimitiveType::f32;
            break;
          case TI_DATA_TYPE_F64:
            prim_ty = &taichi::lang::PrimitiveType::f64;
            break;
          case TI_DATA_TYPE_I8:
            prim_ty = &taichi::lang::PrimitiveType::i8;
            break;
          case TI_DATA_TYPE_I16:
            prim_ty = &taichi::lang::PrimitiveType::i16;
            break;
          case TI_DATA_TYPE_I32:
            prim_ty = &taichi::lang::PrimitiveType::i32;
            break;
          case TI_DATA_TYPE_I64:
            prim_ty = &taichi::lang::PrimitiveType::i64;
            break;
          case TI_DATA_TYPE_U8:
            prim_ty = &taichi::lang::PrimitiveType::u8;
            break;
          case TI_DATA_TYPE_U16:
            prim_ty = &taichi::lang::PrimitiveType::u16;
            break;
          case TI_DATA_TYPE_U32:
            prim_ty = &taichi::lang::PrimitiveType::u32;
            break;
          case TI_DATA_TYPE_U64:
            prim_ty = &taichi::lang::PrimitiveType::u64;
            break;
          case TI_DATA_TYPE_GEN:
            prim_ty = &taichi::lang::PrimitiveType::gen;
            break;
          default: {
            ti_set_last_error(TI_ERROR_ARGUMENT_OUT_OF_RANGE,
                              ("args[" + std::to_string(i) +
                               "].argument.value.ndarray.elem_type")
                                  .c_str());
            return nullptr;
          }
        }

        taichi::lang::DataType dtype = *prim_ty;
        if (elem_shape.size() > 0) {
          dtype = taichi::lang::TypeFactory::get_instance().get_tensor_type(
              elem_shape, dtype);
        }
        ndarrays.emplace_back(taichi::lang::Ndarray(devalloc, dtype, shape));
        auto grad = gradient_args.find(arg.name);
        if (grad != gradient_args.end()) {
          auto gradient_allocation =
              devmem2devalloc(runtime2, grad->second->memory);
          gradient_arrays.emplace_back(gradient_allocation, dtype, shape);
          gradient_views.emplace(arg.name, &gradient_arrays.back());
        }
        arg_map.emplace(std::make_pair(
            arg.name, taichi::lang::aot::IValue::create(ndarrays.back())));
        break;
      }
      case TI_ARGUMENT_TYPE_TEXTURE: {
        TI_CAPI_ARGUMENT_NULL_RV(args[i].argument.value.texture.image);

        taichi::lang::DeviceAllocation devalloc =
            runtime2.bind_image(arg.argument.value.texture);
        result->images.push_back(arg.argument.value.texture.image);
        taichi::lang::BufferFormat format =
            (taichi::lang::BufferFormat)arg.argument.value.texture.format;
        uint32_t width = arg.argument.value.texture.extent.width;
        uint32_t height = arg.argument.value.texture.extent.height;
        uint32_t depth = arg.argument.value.texture.extent.depth;

        textures.push_back(std::make_unique<taichi::lang::Texture>(
            devalloc, format, width, height, depth));
        arg_map.emplace(std::make_pair(
            arg.name, taichi::lang::aot::IValue::create(*textures.back())));
        break;
      }
      case TI_ARGUMENT_TYPE_TENSOR: {
        TI_CAPI_ARGUMENT_NULL_RV(
            args[i].argument.value.tensor.contents.data.x8);

        uint32_t length = arg.argument.value.tensor.contents.length;
        const uint32_t capacity =
            ti_tensor_value_capacity(arg.argument.value.tensor.type);
        if (capacity != 0 && length > capacity) {
          ti_set_last_error(TI_ERROR_ARGUMENT_OUT_OF_RANGE,
                            ("args[" + std::to_string(i) +
                             "].argument.value.tensor.contents.length")
                                .c_str());
          return nullptr;
        }
        const taichi::lang::DataType *prim_ty;
        switch (arg.argument.value.tensor.type) {
          case TI_DATA_TYPE_F16:
            prim_ty = &taichi::lang::PrimitiveType::f16;
            break;
          case TI_DATA_TYPE_F32:
            prim_ty = &taichi::lang::PrimitiveType::f32;
            break;
          case TI_DATA_TYPE_F64:
            prim_ty = &taichi::lang::PrimitiveType::f64;
            break;
          case TI_DATA_TYPE_I8:
            prim_ty = &taichi::lang::PrimitiveType::i8;
            break;
          case TI_DATA_TYPE_I16:
            prim_ty = &taichi::lang::PrimitiveType::i16;
            break;
          case TI_DATA_TYPE_I32:
            prim_ty = &taichi::lang::PrimitiveType::i32;
            break;
          case TI_DATA_TYPE_I64:
            prim_ty = &taichi::lang::PrimitiveType::i64;
            break;
          case TI_DATA_TYPE_U8:
            prim_ty = &taichi::lang::PrimitiveType::u8;
            break;
          case TI_DATA_TYPE_U16:
            prim_ty = &taichi::lang::PrimitiveType::u16;
            break;
          case TI_DATA_TYPE_U32:
            prim_ty = &taichi::lang::PrimitiveType::u32;
            break;
          case TI_DATA_TYPE_U64:
            prim_ty = &taichi::lang::PrimitiveType::u64;
            break;
          default: {
            ti_set_last_error(
                TI_ERROR_ARGUMENT_OUT_OF_RANGE,
                ("args[" + std::to_string(i) + "].argument.value.tensor.type")
                    .c_str());
            return nullptr;
          }
        }
        intptr_t data = reinterpret_cast<intptr_t>(
            arg.argument.value.tensor.contents.data.x8);

        taichi::lang::DataType dtype = *prim_ty;
        matrices.emplace_back(taichi::lang::Matrix(length, dtype, data));
        arg_map.emplace(std::make_pair(
            arg.name, taichi::lang::aot::IValue::create(matrices.back())));
        break;
      }
      default: {
        ti_set_last_error(
            TI_ERROR_ARGUMENT_OUT_OF_RANGE,
            ("args[" + std::to_string(i) + "].argument.type").c_str());
        return nullptr;
      }
    }
  }
  return result;
}

}  // namespace capi
