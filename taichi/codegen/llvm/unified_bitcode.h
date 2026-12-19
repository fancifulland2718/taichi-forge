#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "taichi/common/platform_macros.h"

namespace taichi::lang {
class Kernel;
class Callable;
class Function;
struct GraphKernelMetadata;
namespace LLVM {

// A legacy reader looks for "entry". It must never execute a reverse
// recipe as a primal even if it ignores the new signature field.
inline constexpr char kReverseEntry[] = "entry.reverse.v1";

// Producer-only observations. Offsets point into the LLVM symbol string table.
struct UnifiedCallIndex {
  std::map<std::string, std::string> functions;
  std::map<std::string, std::map<std::string, std::uint64_t>> offsets;
};

// Number functions by first occurrence in the live AST. The alias pattern
// identifies the binding of physical imports independently of Python func_ids.
struct UnifiedFunctionOrder {
  std::vector<std::string> names;
  std::string aliases;
};

std::string unified_root_identity(Kernel &kernel, bool simplify,
                                  UnifiedFunctionOrder *order = nullptr);

// Emit a standalone, typed value function with the same encoding as its outlined call.
TI_DLL_EXPORT std::string emit_unified_value_function(Function &function, bool simplify);

// Lower a private copy before native task scheduling and resource layout.
// The returned bitcode contains numerical instructions and symbolic ports.
TI_DLL_EXPORT std::string emit_unified_bitcode(
    Kernel &kernel,
    GraphKernelMetadata &effects,
    std::map<std::string, std::string> &helpers,
    std::map<std::string, std::string> &identities,
    const std::vector<int> &tree_ids,
    const std::map<int, int> &node_ordinals,
    bool simplify,
    std::vector<std::string> *imports = nullptr,
    const std::function<bool(const std::string &)> &restore_unit = {});

std::string emit_indexed_unified_bitcode(
    Kernel &kernel,
    GraphKernelMetadata &effects,
    std::map<std::string, std::string> &helpers,
    std::map<std::string, std::string> &identities,
    const std::vector<int> &tree_ids,
    const std::map<int, int> &node_ordinals,
    bool simplify,
    std::vector<std::string> *imports,
    const std::function<bool(const std::string &)> &restore_unit,
    UnifiedCallIndex *calls);

}  // namespace LLVM
}  // namespace taichi::lang
