#include "taichi/program/cuda_image_capture.h"

#include "taichi/program/ndarray.h"
#include "taichi/program/program.h"
#include "taichi/program/storage_view.h"
#include "taichi/program/texture.h"
#include "taichi/runtime/texture_storage.h"
#ifdef TI_WITH_CUDA
#include "taichi/rhi/cuda/cuda_device.h"
#endif

namespace taichi::lang {

// A CUDA multidimensional copy cannot have its endpoints patched like a
// kernel argument. Keep immutable geometry on the dispatch and use the
// enclosing Graph's exact allocation signature and texture leases.
class CudaImageUpdateCommand final : public aot::CudaGraphCaptureCommand {
  using Arguments = std::unordered_map<std::string, aot::IValue>;
  using Pair = std::array<uint32_t, 2>;

 public:
  CudaImageUpdateCommand(Program *program,
                         const aot::Arg &pixels,
                         const aot::Arg &image,
                         BufferFormat format,
                         uint32_t level,
                         Pair offset,
                         std::optional<Pair> extent)
      : program_(program),
        pixels_(pixels.name),
        image_(image.name),
        format_(format),
        level_(level),
        offset_(offset),
        extent_(extent) {
    const auto [dtype, channels] = buffer_format2type_channels(format);
    const auto element = channels == 1 ? std::vector<int>{}
                                       : std::vector<int>{int(channels)};
    TI_ERROR_IF(!program || program->compile_config().arch != Arch::cuda ||
                    pixels_ == image_ || pixels.tag != aot::ArgKind::kNdarray ||
                    pixels.field_dim != 2 || pixels.dtype() != dtype ||
                    pixels.element_shape != element ||
                    image.tag != aot::ArgKind::kTexture ||
                    image.element_shape.size() != 2,
                "CUDA image update requires a matching 2D ndarray and texture");
  }

  const char *kind() const override {
    return "cuda_image_update";
  }

  Program *program() const override {
    return program_;
  }

  bool supports_binding_frames() const override {
    return true;
  }

  std::vector<uint64_t> binding_frame_invariants(
      const Arguments &args) const override {
    // The enclosing frame leases both objects. Geometry is immutable on
    // this command, and a different source shape cannot pass supports().
    auto *array = reinterpret_cast<Ndarray *>(args.at(pixels_).val);
    auto *image = reinterpret_cast<Texture *>(args.at(image_).val);
    return {array->get_device_allocation().alloc_id,
            image->get_cuda_texture_object(), image->get_cuda_fetch_object()};
  }

  bool supports(const Arguments &args, Program &program) const override {
    const auto src = args.find(pixels_);
    const auto dst = args.find(image_);
    if (&program != program_ || src == args.end() || dst == args.end() ||
        src->second.tag != aot::ArgKind::kNdarray ||
        dst->second.tag != aot::ArgKind::kTexture)
      return false;
    auto *array = reinterpret_cast<Ndarray *>(src->second.val);
    auto *image = reinterpret_cast<Texture *>(dst->second.val);
    if (!array || !image || array->owning_program() != program_ ||
        image->owning_program() != program_ ||
        image->get_dimension() != ImageDimension::d2D ||
        image->get_buffer_format() != format_ ||
        level_ >= uint32_t(image->get_mip_levels()) ||
        !image->has_complete_cuda_uploads() || array->shape.size() != 2 ||
        array->get_element_data_type() != image->dtype_ ||
        array->get_element_size() != image->cuda_texture_->texel_bytes() ||
        array->layout == ExternalArrayLayout::kSOA ||
        array->get_device_allocation().device != program.get_compute_device())
      return false;
    // Graph arguments carry both the ndarray and its qualified layout.
    // Never substitute the owner's base address for a view or a subrange.
    if (const auto *storage_arg = src->second.runtime_storage) {
      const auto &d = storage_arg->descriptor();
      if (d.owner().kind != storage::StorageOwnerKind::kProgramNdarray ||
          d.owner().ndarray_handle != array->runtime_resource_handle() ||
          d.byte_offset() || !d.properties().compact_contiguous ||
          d.index_rank() != 2 || d.scalar_type() != image->dtype_ ||
          d.index_extent(0) != array->shape[0] ||
          d.index_extent(1) != array->shape[1] ||
          d.index_stride_bytes(1) != int64_t(array->get_element_size()) ||
          d.index_stride_bytes(0) !=
              int64_t(array->get_element_size()) * array->shape[1])
        return false;
    }
    const auto size = image->get_mip_size(level_);
    for (int axis = 0; axis < 2; ++axis) {
      if (offset_[axis] >= uint32_t(size[axis]))
        return false;
      const uint32_t remaining = size[axis] - offset_[axis];
      const uint32_t count = extent_ ? (*extent_)[axis] : remaining;
      if (!count || count > remaining || uint32_t(array->shape[axis]) != count)
        return false;
    }
    return true;
  }

  void prepare(const Arguments &args, Program &program) override {
    TI_ERROR_IF(!supports(args, program),
                "CUDA image update needs an initialized chain and matching "
                "packed pixels");
  }

  void record(const Arguments &args, Program &program, void *stream) override {
    // Ordinary ordered execution may enter directly without capture preparation.
    prepare(args, program);
#ifdef TI_WITH_CUDA
    auto *array = reinterpret_cast<Ndarray *>(args.at(pixels_).val);
    auto *image = reinterpret_cast<Texture *>(args.at(image_).val);
    auto *device = static_cast<cuda::CudaDevice *>(program.get_compute_device());
    const auto source = device->get_alloc_info(array->get_device_allocation());
    TI_ERROR_IF(!source.ptr || array->get_nelement() >
                    source.size / image->cuda_texture_->texel_bytes(),
                "CUDA image update exceeds its source allocation");
    image->cuda_texture_->upload_region_async(
        reinterpret_cast<uint64_t>(source.ptr), stream, level_, offset_[0],
        offset_[1], array->shape[0], array->shape[1]);
#else
    TI_ERROR("CUDA image update requires a CUDA-enabled runtime");
#endif
  }

 private:
  Program *program_;
  std::string pixels_, image_;
  BufferFormat format_;
  uint32_t level_;
  Pair offset_;
  std::optional<Pair> extent_;
};

std::shared_ptr<aot::CudaGraphCaptureCommand> make_cuda_image_update_command(
    Program *program,
    const aot::Arg &pixels,
    const aot::Arg &image,
    BufferFormat format,
    uint32_t level,
    std::array<uint32_t, 2> offset,
    std::optional<std::array<uint32_t, 2>> extent) {
  return std::make_shared<CudaImageUpdateCommand>(
      program, pixels, image, format, level, offset, extent);
}

}  // namespace taichi::lang
