#pragma once

#include "taichi/common/logging.h"
#include "taichi/common/core.h"

#include "public_device.h"

namespace taichi::lang {
// Use at compute submission sites where creation failure cannot be recovered.
UPipeline create_compute_pipeline_checked(Device &device,
                                          const PipelineSourceDesc &source,
                                          std::string name,
                                          PipelineCache *cache = nullptr);
std::unique_ptr<CommandList> create_command_list_checked(Stream &stream,
                                                         const char *purpose);
}  // namespace taichi::lang
