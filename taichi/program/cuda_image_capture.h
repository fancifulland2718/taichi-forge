#pragma once

#include <array>
#include <optional>
#include "taichi/aot/graph_data.h"

namespace taichi::lang {

std::shared_ptr<aot::CudaGraphCaptureCommand> make_cuda_image_update_command(
    Program *program,
    const aot::Arg &pixels,
    const aot::Arg &image,
    BufferFormat format,
    uint32_t level,
    std::array<uint32_t, 2> offset,
    std::optional<std::array<uint32_t, 2>> extent);

}  // namespace taichi::lang
