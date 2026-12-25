#pragma once

#include <map>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "taichi/runtime/gfx/aot_utils.h"

namespace taichi::lang::gfx {

// Input spans borrow the builder's immutable word vectors through dump().
using StoredShaders = std::unordered_map<std::string_view, std::string>;
using ShaderFunctionRefs =
    std::map<std::string, std::vector<AotShaderFunction>>;

uint32_t write_aot_shaders(const std::string &directory,
                           const StoredShaders &shaders,
                           bool share_functions,
                           bool share_declarations,
                           ShaderFunctionRefs &result);

void strip_value_symbols(std::vector<uint32_t> &shader);

using ValueShaders = std::map<std::string, const std::vector<uint32_t> *>;
bool relink_aot_value_functions(std::vector<std::vector<uint32_t>> &tasks,
                                const ValueShaders &sources);

}  // namespace taichi::lang::gfx
