#pragma once

#include <map>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "taichi/common/platform_macros.h"
#include "taichi/common/json.h"
#include "taichi/program/callable.h"

namespace taichi::lang {
class Kernel;
class Program;
class SNode;
struct DeviceCapabilityConfig;
namespace LLVM {
// Immutable signature data belongs to one archive. Each prepared kernel
// receives private argument slots before applying its own target layout.
struct UnifiedSignature {
  std::string digest;
  liong::json::JsonValue description;
  std::vector<std::shared_ptr<const CallableBase::Parameter>> parameters;
};

using UnifiedUnitLoader = std::function<std::string(const std::string &)>;
enum class ExactProductMode { off, terminal, include_ordered_sums };

// Typed accesses visible at the portable call boundary. A helper describes
// its own frame slots; callers map them back to their input descriptors.
struct UnifiedArgumentReads {
  struct Array {
    std::set<int> axes;
    // A forwarded extent can contribute to a helper's numerical result.
    std::set<int> helper_axes;
    // rank, gradient, accepts runtime strides
    std::set<std::tuple<int, bool, bool>> addresses;
  };
  // Keep the full dependency collector authoritative for internal calls.
  bool prove_strides{true};
  // A slot and the zero/nonzero arm in which a scalar is read. A missing
  // guard means the argument must participate whenever selected.
  using Guard = std::pair<int, bool>;
  std::map<int, std::optional<Guard>> scalars;
  // Cost hint only. Reuse still requires a proof on the bound body.
  std::set<int> forwarded_scalars;
  std::map<int, Array> arrays;
};

bool inspect_unified_arguments(
    const std::string &name, const std::string &bitcode, Arch arch,
    const DeviceCapabilityConfig &caps, const UnifiedUnitLoader &load_helper,
    const std::map<std::string, std::string> &bindings,
    UnifiedArgumentReads &reads);

// Describe the source and ABI for a cache lookup after the module has verified
// the root and its helper closure. A miss must compile the numerical definition.
TI_DLL_EXPORT std::unique_ptr<Kernel> declare_unified_kernel(
    Program &program, const std::string &name, const std::string &root_digest,
    const std::string &signature,
    const std::map<std::vector<int>, int> &constant_int_args,
    const DeviceCapabilityConfig &device_caps,
    const std::vector<std::vector<SNode *>> &storage);

// Rebuild a pre-offload kernel from the selected numerical LLVM unit. The
// target Program supplies its own task scheduler, ABI layout and compiler.
TI_DLL_EXPORT std::unique_ptr<Kernel> read_unified_kernel(
    Program &program,
    const std::string &name,
    const std::string &bitcode,
    const std::string &signature,
    const std::map<std::vector<int>, int> &constant_int_args,
    const DeviceCapabilityConfig &device_caps,
    const UnifiedUnitLoader &load_helper,
    const std::vector<std::vector<SNode *>> &storage,
    const std::vector<int> &absent_inputs = {},
    bool *needs_bound_device = nullptr);

TI_DLL_EXPORT std::unique_ptr<Kernel> read_bound_unified_kernel(
    Program &program,
    const std::string &name,
    const std::string &bitcode,
    const std::string &signature,
    const std::map<std::vector<int>, int> &constant_int_args,
    const DeviceCapabilityConfig &device_caps,
    const UnifiedUnitLoader &load_helper,
    const std::vector<std::vector<SNode *>> &storage,
    const std::vector<int> &absent_inputs,
    bool *needs_bound_device,
    const std::string &source_identity,
    const std::map<std::string, std::string> &bindings);

TI_DLL_EXPORT std::unique_ptr<Kernel> read_bound_unified_kernel(
    Program &program, const std::string &name, const std::string &bitcode,
    const std::string &signature,
    const std::map<std::vector<int>, int> &constant_int_args,
    const DeviceCapabilityConfig &device_caps, const UnifiedUnitLoader &load_helper,
    const std::vector<std::vector<SNode *>> &storage,
    const std::vector<int> &absent_inputs, bool *needs_bound_device,
    const std::string &source_identity,
    const std::map<std::string, std::string> &bindings,
    ExactProductMode products);

TI_DLL_EXPORT std::unique_ptr<Kernel> declare_unified_kernel(
    Program &program, const std::string &name, const std::string &root_digest,
    const UnifiedSignature &signature,
    const std::map<std::vector<int>, int> &constant_int_args,
    const DeviceCapabilityConfig &device_caps,
    const std::vector<std::vector<SNode *>> &storage);

TI_DLL_EXPORT std::unique_ptr<Kernel> read_bound_unified_kernel(
    Program &program, const std::string &name, const std::string &bitcode,
    const UnifiedSignature &signature,
    const std::map<std::vector<int>, int> &constant_int_args,
    const DeviceCapabilityConfig &device_caps, const UnifiedUnitLoader &load_helper,
    const std::vector<std::vector<SNode *>> &storage,
    const std::vector<int> &absent_inputs, bool *needs_bound_device,
    const std::string &source_identity,
    const std::map<std::string, std::string> &bindings,
    ExactProductMode products);

}  // namespace LLVM
}  // namespace taichi::lang
