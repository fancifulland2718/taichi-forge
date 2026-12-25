#include "taichi/runtime/native_texture_collection.h"

#include "taichi/common/operation_json.h"
#include "taichi/ir/type_factory.h"
#include "taichi/program/launch_context_builder.h"
#include "taichi/runtime/native_operation_registry.h"
#ifdef TI_WITH_CUDA
#include "taichi/program/runtime_fault.h"
#include "taichi/rhi/cuda/cuda_device.h"
#endif

namespace taichi::lang {
NativeTextureCollection::NativeTextureCollection(
    Device &device,
    int dimensions,
    const std::vector<std::shared_ptr<NativeSampledImage>> &members,
    Arch arch,
    const std::shared_ptr<RuntimeFaultDomain> &fault)
    : device_(device),
      arch_(arch),
      dimensions_(dimensions),
      capacity_(members.size()),
      snapshot_id_(allocate_texture_collection_snapshot_id()) {
  validate_texture_collection_capacity(arch_, device.get_caps(), capacity_);
  std::vector<CudaTextureEntry> entries;
  if (arch_ == Arch::cuda) {
#ifdef TI_WITH_CUDA
    if (dimensions != 2 || !fault || !dynamic_cast<cuda::CudaDevice *>(&device))
      throw std::invalid_argument(
          "CUDA TextureCollection requires a 2D table and a live CUDA owner");
    entries.reserve(capacity_);
#else
    throw std::invalid_argument("CUDA TextureCollection requires CUDA support");
#endif
  } else {
    allocations_.reserve(capacity_);
  }
  std::unordered_set<const NativeSampledImage *> unique;
  for (const auto &image : members) {
    if (!image || image->arch() != arch_ || &image->device() != &device)
      throw std::invalid_argument(
          "TextureCollection requires same-device image owners");
    const auto &p = image->parameters();
    if (unique.insert(image.get()).second) {
      validate_texture_collection_member(dimensions, p.dimension, p.format);
      if (!bool(p.usage & ImageAllocUsage::Sampled))
        throw std::invalid_argument(
            "TextureCollection requires sampled-image usage");
      owners_.push_back(image);
    }
    if (arch_ == Arch::cuda) {
      entries.push_back({image->cuda_sampled_object(), image->cuda_fetch_object(),
                         p.x, p.y, p.mip_levels, 0});
      continue;
    }
    const auto allocation = image->gfx_sampled_allocation();
    if (allocation.device != &device)
      throw std::invalid_argument(
          "TextureCollection image allocation belongs to another device");
    allocations_.push_back(allocation);
  }
#ifdef TI_WITH_CUDA
  if (arch_ == Arch::cuda) {
    auto lock = CUDAContext::get_instance().get_submission_lock_guard();
    try {
      // The table must retire before the last image owner. After a lost
      // context its device storage cannot safely be returned to the driver.
      const auto retire = [fault](CudaTextureTable *table) {
        if (!fault->backend_calls_safe() ||
            fault->state() == RuntimeLifecycleState::kFinalized) {
          table->abandon();
          delete table;
          return;
        }
        auto guard = CUDAContext::get_instance().get_submission_lock_guard();
        delete table;
      };
      cuda_table_.reset(new CudaTextureTable(entries), retire);
    } catch (const BackendRuntimeError &error) {
      fault->report_backend_error(error, 0);
      throw;
    }
  }
#endif
}

void NativeTextureCollection::validate_sampling(
    const NativeRecordingState &state) const {
  for (const auto &image : owners_)
    image->validate_collection_sampling(state);
}

void NativeTextureCollectionKernelBinding::validate_parameter(
    Arch arch,
    Device &device,
    const CallableBase &kernel) const {
  if (!collection_ || arch != collection_->arch() ||
      &collection_->device() != &device)
    throw std::invalid_argument(
        "Kernel TextureCollection requires a same-device owner");
  const auto found = kernel.nested_parameters.find(argument_);
  if (found == kernel.nested_parameters.end())
    throw std::invalid_argument("TextureCollection kernel argument is missing");
  const auto &p = found->second;
  if (p.ptype != ParameterType::kTextureCollection || p.needs_grad ||
      p.total_dim != collection_->dimensions() || p.element_shape.size() != 1 ||
      p.element_shape[0] <= 0 ||
      size_t(p.element_shape[0]) != collection_->capacity())
    throw std::invalid_argument(
        "TextureCollection does not match the kernel dimension/capacity");
}

NativeTextureCollectionKernelBinding::NativeTextureCollectionKernelBinding(
    std::shared_ptr<NativeTextureCollection> collection,
    std::vector<int> argument,
    Arch arch,
    Device &device,
    const CallableBase &kernel,
    LaunchContextBuilder &context)
    : collection_(std::move(collection)),
      argument_(std::move(argument)),
      kernel_(&kernel),
      context_(&context) {
  validate_parameter(arch, device, kernel);
  if (arch == Arch::cuda) {
    context.set_arg_cuda_texture_collection(
        argument_, collection_->capacity(), collection_->snapshot_id(),
        collection_->cuda_address());
    return;
  }
  context.set_arg_texture_collection_impl(argument_, collection_->dimensions(),
                                          collection_->allocations(),
                                          collection_->snapshot_id());
}

void NativeTextureCollectionKernelBinding::validate(
    Arch arch,
    Device &device,
    const CallableBase &kernel,
    const LaunchContextBuilder &context,
    const NativeRecordingState &state) const {
  validate_parameter(arch, device, kernel);
  const auto table = context.texture_collections.find(argument_);
  const auto snapshot = context.texture_collection_snapshot_ids.find(argument_);
  const auto kind = context.device_allocation_type.find(argument_);
  if (kernel_ != &kernel || context_ != &context ||
      snapshot == context.texture_collection_snapshot_ids.end() ||
      snapshot->second != collection_->snapshot_id() ||
      kind == context.device_allocation_type.end() ||
      kind->second != LaunchContextBuilder::DevAllocType::kTextureCollection)
    throw std::invalid_argument(
        "Kernel TextureCollection binding changed after qualification");
  if (arch == Arch::cuda) {
    auto address = argument_;
    address.push_back(TypeFactory::DATA_PTR_POS_IN_NDARRAY);
    if (!collection_->cuda_address() ||
        context_->get_struct_arg<uint64_t>(address) != collection_->cuda_address())
      throw std::invalid_argument(
          "Kernel CUDA TextureCollection table changed after qualification");
  } else if (table == context.texture_collections.end() ||
             table->second != collection_->allocations()) {
    throw std::invalid_argument(
        "Kernel TextureCollection binding changed after qualification");
  }
  collection_->validate_sampling(state);
}

namespace {
struct CollectionDescription {
  static constexpr const char *kind = "sampled_image_collection";
  static constexpr uint32_t version = 1;
  int dimensions;
  std::vector<std::shared_ptr<NativeSampledImage>> members;
};
}  // namespace

void register_texture_collection_operations(NativeOperationRegistry &registry) {
  registry.define<CollectionDescription>(
      [](Device &, const CollectionDescription &) {},
      NativeObjectKind::resource);
  registry.register_schema<CollectionDescription>(
      "image", "collection", {},
      [](const liong::json::JsonValue &p) {
        operation_json::fields(p, {"dimensions", "image_count"});
        const auto dimensions = operation_json::integer(p["dimensions"]);
        const auto count = operation_json::integer(p["image_count"]);
        if (dimensions < 1 || dimensions > 3 || !count || count > INT32_MAX)
          throw std::invalid_argument(
              "TextureCollection requires 1-3 dimensions and positive i32 "
              "capacity");
        return [dimensions, count](const NativeOperationBindings &b) {
          CollectionDescription d{int(dimensions)};
          d.members.reserve(size_t(count));
          for (size_t i = 0; i < count; ++i)
            d.members.push_back(b.at("image_" + std::to_string(i))
                                    .resource<NativeSampledImage>());
          return d;
        };
      },
      {}, {}, {{"image_count", {"image"}}});
#ifdef TI_WITH_CUDA
  registry.register_context_factory<CollectionDescription>(
      Arch::cuda, NativeOperationMode::cuda_capture,
      [](NativePreparationContext &c, const CollectionDescription &d) {
        return std::make_shared<NativeTextureCollection>(
            c.device, d.dimensions, d.members, c.arch, c.fault_domain);
      },
      [](NativeProviderSession &) {
        return NativeOperationAvailability{
            CUDADriver::get_instance().get_provider() ==
                CUDADriverProvider::nvidia_cuda,
            0};
      });
#endif
#ifdef TI_WITH_VULKAN
  registry.register_factory<CollectionDescription>(
      Arch::vulkan, NativeOperationMode::vulkan_inline,
      [](Arch, Device &device, const CollectionDescription &d) {
        return std::make_shared<NativeTextureCollection>(device, d.dimensions,
                                                         d.members);
      },
      [] { return NativeOperationAvailability{true, 0}; });
#endif
}
}  // namespace taichi::lang
