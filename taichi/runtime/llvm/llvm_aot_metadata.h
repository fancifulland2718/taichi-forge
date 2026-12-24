#pragma once

#include <cstdint>
#include <map>
#include <string>

#include "taichi/common/core.h"
#include "taichi/common/serialization.h"
#include "taichi/aot/initial_root_data.h"
#include "taichi/aot/device_range_dispatch.h"
#include "taichi/runtime/cuda/kernel_launch_abi.h"

namespace taichi::lang::LLVM {

inline constexpr char kLlvmAotMetadataFilename[] = "aot_metadata.json";
// Schema 2 introduced the exact Graph image format. Schema 3 declares the
// kernel representation; old runtimes must reject it instead of reading a
// stale .ll beside a newer .bc. Binary task/Graph layouts are unchanged.
inline constexpr std::uint32_t kLlvmAotSchemaVersion = 3;
inline constexpr std::uint32_t kCudaPtxAotSchemaVersion = 4;
inline constexpr std::uint32_t kRelocatableLlvmAotSchemaVersion = 5;
inline constexpr std::uint32_t kCudaCubinAotSchemaVersion = 6;
inline constexpr std::uint32_t kInitialRootDataAotSchemaVersion = 7;
inline constexpr std::uint32_t kKernelLaunchAbiAotSchemaVersion = 8;
// Existing task wire fields acquire deployment-default launch semantics.
// Older readers know those fields but ignore them, so they must reject 9.
inline constexpr std::uint32_t kTaskLaunchPolicyAotSchemaVersion = 9;
// Tagged range bounds change the binary task layout. Gate it in JSON before
// either runtime attempts to decode metadata.tcb.
inline constexpr std::uint32_t kTypedRangeBoundsAotSchemaVersion = 10;
// Adds the final-IR range-dispatch proof to each serialized LLVM task.
// v19 adds checked composite host-range programs to the workload description.
inline constexpr std::uint32_t kDeviceRangeProofAotSchemaVersion = 19;
// Entry aliases and selected range policies reference shared code metadata.
inline constexpr std::uint32_t kKernelEntryPolicyAotSchemaVersion = 20;
// Schema 22 adds model block expressions and conditional host-range programs.
// Schema 23 stores signatures, graph effects and task templates separately.
// Gate the new metadata.tcb layout before decoding any variable-length rows.
inline constexpr std::uint32_t kLaunchTableAotSchemaVersion = 23;

inline bool is_cuda_aot_artifact_format(const std::string &format) {
  return format == "ptx" || format == "cubin";
}

inline bool is_llvm_aot_bitcode_format(const std::string &format) {
  return format == "bc" || format == "bc-library";
}

inline bool is_sparse_aot_resource_binding(const std::string &binding) {
  return binding == "sparse_v1" || binding == "sparse_v2";
}

inline bool is_relocatable_aot_resource_binding(const std::string &binding) {
  // list_v1 certifies exact task-to-tree list ownership and CUDA's current
  // device list protocol. Node layouts, not this name, govern root snapshots.
  return binding == "dense_v1" || binding == "list_v1" ||
         is_sparse_aot_resource_binding(binding);
}

struct CudaAotArtifactMetadata {
  std::string sha256;
  uint64_t size{0};
  std::vector<std::string> entry_names;
  std::string target_identity;
  int max_registers{-1};
  bool fast_math{false};
  int llvm_opt_level{-1};
  std::vector<int> tree_relocations;
  std::string contract_sha256;

  TI_IO_DEF(sha256,
            size,
            entry_names,
            target_identity,
            max_registers,
            fast_math,
            llvm_opt_level,
            tree_relocations,
            contract_sha256);
};

struct LlvmAotMetadata {
  std::uint32_t schema_version{0};
  std::map<std::string, uint32_t> required_caps;
  // Empty is only valid for legacy schema-2 text artifacts.
  std::string kernel_format;
  // Schema 4 binds PTX to the serialized launch ABI, with per-kernel hashes.
  std::string abi_sha256;
  std::map<std::string, CudaAotArtifactMetadata> cuda_artifacts;
  // Separate from the version-5 per-kernel contract hash for compatibility.
  std::map<std::string, std::string> cuda_cubin_providers;
  std::string resource_binding;
  std::vector<aot::InitialRootData> initial_root_data;
  // Non-legacy call contracts, including an appended RuntimeContext binding.
  // Schema 8 and the exact strings prevent old readers from launching code
  // with an insufficient context or a missing argument prefix.
  std::map<std::string, std::string> kernel_launch_abis;
  std::string launch_abi_sha256;
  // Optional compiler facts; absence means unknown, never domain-safe. These
  // do not change the serialized task layout or the device call ABI.
  std::map<std::string, std::uint32_t> kernel_runtime_state;
  std::map<std::string, unsigned> kernel_sparse_runtime_view_abis;
  std::string runtime_state_sha256;
  std::map<std::string, std::vector<std::vector<int>>> kernel_runtime_affine_arrays;
  std::string array_layout_sha256;
  std::map<std::string, std::string> kernel_aliases;
  std::vector<aot::DeviceRangeDispatch> device_range_dispatch;
  std::string kernel_entry_sha256;

  TI_IO_DEF(schema_version,
            required_caps,
            kernel_format,
            abi_sha256,
            cuda_artifacts,
            cuda_cubin_providers,
            resource_binding,
            initial_root_data,
            kernel_launch_abis,
            launch_abi_sha256,
            kernel_runtime_state,
            kernel_sparse_runtime_view_abis,
            runtime_state_sha256,
            kernel_runtime_affine_arrays,
            array_layout_sha256,
            kernel_aliases,
            device_range_dispatch,
            kernel_entry_sha256);
};

inline void validate_llvm_aot_metadata(const LlvmAotMetadata &metadata) {
  for (const auto &[name, abi] : metadata.kernel_sparse_runtime_view_abis)
    TI_ERROR_IF(
        abi != 1 || !metadata.kernel_runtime_state.count(name),
        "AOT sparse runtime views require a qualified kernel inventory");
  TI_ERROR_IF(metadata.kernel_runtime_state.empty()
                  ? !metadata.runtime_state_sha256.empty()
                  : metadata.runtime_state_sha256.size() != 64 ||
                        metadata.abi_sha256.size() != 64,
              "AOT runtime-state inventory requires its metadata checksum");
  auto base_schema = metadata.schema_version;
  const bool has_entry_policy = !metadata.kernel_aliases.empty() ||
                                !metadata.device_range_dispatch.empty();
  const bool shared_layout = base_schema == kLaunchTableAotSchemaVersion;
  const bool entry_policy = base_schema == kKernelEntryPolicyAotSchemaVersion ||
                            (shared_layout && has_entry_policy);
  TI_ERROR_IF(entry_policy != has_entry_policy ||
                  (entry_policy ? (metadata.kernel_entry_sha256.size() != 64 ||
                                    metadata.abi_sha256.size() != 64)
                                : !metadata.kernel_entry_sha256.empty()),
              "AOT kernel entry policies require schema {} and checksums",
              kKernelEntryPolicyAotSchemaVersion);
  const bool typed_ranges = base_schema == kDeviceRangeProofAotSchemaVersion ||
                            entry_policy || shared_layout;
  const bool launch_abi = base_schema == kKernelLaunchAbiAotSchemaVersion ||
                          base_schema == kTaskLaunchPolicyAotSchemaVersion ||
                          (typed_ranges && !metadata.kernel_launch_abis.empty());
  TI_ERROR_IF(launch_abi != !metadata.kernel_launch_abis.empty() ||
                  (!launch_abi && !metadata.launch_abi_sha256.empty()),
              "AOT kernel launch ABI declarations require schema {}, {}, {} or {}",
              kKernelLaunchAbiAotSchemaVersion, kTaskLaunchPolicyAotSchemaVersion,
              kDeviceRangeProofAotSchemaVersion, kKernelEntryPolicyAotSchemaVersion);
  if (launch_abi) {
    TI_ERROR_IF(metadata.abi_sha256.size() != 64 ||
                    metadata.launch_abi_sha256.size() != 64 ||
                    (!is_llvm_aot_bitcode_format(metadata.kernel_format) &&
                     !is_cuda_aot_artifact_format(metadata.kernel_format)),
                "AOT kernel launch ABI requires BC/PTX/cubin and checksums");
    for (const auto &[name, abi] : metadata.kernel_launch_abis) {
      TI_ERROR_IF(name.empty() || name.find('\0') != std::string::npos ||
                      !cuda::is_declared_launch_abi(abi),
                  "Unsupported AOT kernel launch ABI declaration: {}", name);
    }
  }
  if (launch_abi || typed_ranges) {
    // The launch declaration extends each existing representation/resource
    // contract; it does not replace those checks or duplicate their payloads.
    base_schema = !metadata.initial_root_data.empty()
                      ? kInitialRootDataAotSchemaVersion
                  : metadata.kernel_format == "cubin"
                      ? kCudaCubinAotSchemaVersion
                  : !metadata.resource_binding.empty()
                      ? kRelocatableLlvmAotSchemaVersion
                  : metadata.kernel_format == "ptx" ? kCudaPtxAotSchemaVersion
                                                    : kLlvmAotSchemaVersion;
  }
  const bool initial_state =
      base_schema == kInitialRootDataAotSchemaVersion;
  TI_ERROR_IF(initial_state != !metadata.initial_root_data.empty() ||
                  (initial_state && metadata.resource_binding != "dense_v1" &&
                   metadata.resource_binding != "list_v1"),
              "AOT initial root data requires schema 7 and dense root binding.");
  // Reuse the exact BC/PTX or cubin contract without copying payload metadata.
  const auto schema = initial_state ? (metadata.kernel_format == "cubin"
                                           ? kCudaCubinAotSchemaVersion
                                           : kRelocatableLlvmAotSchemaVersion)
                                    : base_schema;
  TI_ERROR_IF(schema != 2 && schema != kLlvmAotSchemaVersion &&
                  schema != kCudaPtxAotSchemaVersion &&
                  schema != kRelocatableLlvmAotSchemaVersion &&
                  schema != kCudaCubinAotSchemaVersion,
              "LLVM AOT artifact schema {} is incompatible with this runtime. "
              "Rebuild the artifact with the current Forge AOT "
              "compiler.",
              metadata.schema_version);
  if (schema == kCudaCubinAotSchemaVersion) {
    TI_ERROR_IF(metadata.kernel_format != "cubin" ||
                    metadata.abi_sha256.size() != 64 ||
                    (!metadata.resource_binding.empty() &&
                     !is_relocatable_aot_resource_binding(
                         metadata.resource_binding)),
                "CUDA cubin AOT requires cubin, an ABI checksum and a supported "
                "resource binding");
  } else if (schema == kRelocatableLlvmAotSchemaVersion) {
    TI_ERROR_IF(
        !is_relocatable_aot_resource_binding(metadata.resource_binding) ||
            (!is_llvm_aot_bitcode_format(metadata.kernel_format) &&
             metadata.kernel_format != "ptx") ||
            metadata.abi_sha256.size() != 64,
        "Relocatable LLVM AOT requires dense_v1/list_v1/sparse_v1/sparse_v2, BC/PTX and an ABI "
        "checksum");
  } else if (schema == 2) {
    TI_ERROR_IF(!metadata.kernel_format.empty() && metadata.kernel_format != "ll",
                "Legacy LLVM AOT schema 2 requires text kernel format.");
  } else if (schema == kCudaPtxAotSchemaVersion) {
    TI_ERROR_IF(metadata.kernel_format != "ptx" ||
                    metadata.abi_sha256.size() != 64,
                "CUDA PTX AOT requires PTX format and a launch ABI checksum.");
  } else {
    TI_ERROR_IF(metadata.kernel_format != "ll" && !is_llvm_aot_bitcode_format(metadata.kernel_format),
                "Unsupported or missing LLVM AOT kernel format '{}'.",
                metadata.kernel_format);
  }
  TI_ERROR_IF(schema != kRelocatableLlvmAotSchemaVersion &&
                  schema != kCudaCubinAotSchemaVersion &&
                  !metadata.resource_binding.empty(),
              "Legacy LLVM AOT cannot declare resource relocation");
}

inline void validate_cuda_aot_metadata(const LlvmAotMetadata &metadata,
                                       int device_compute_capability,
                                       int device_ptx_version) {
  const auto cc_it =
      metadata.required_caps.find("cuda_compute_capability");
  const auto ptx_it = metadata.required_caps.find("cuda_ptx_version");
  TI_ERROR_IF(cc_it == metadata.required_caps.end() ||
                  ptx_it == metadata.required_caps.end(),
              "CUDA AOT metadata is missing required compute capability or "
              "PTX version.");
  TI_ERROR_IF(
      device_compute_capability < static_cast<int>(cc_it->second),
      "CUDA AOT artifact requires compute capability {}, but the active "
      "device provides {}.",
      cc_it->second, device_compute_capability);
  // Cubins have binary compatibility within a compute-capability major, in
  // the forward minor direction. PTX retains its broader JIT compatibility.
  if (metadata.kernel_format == "cubin") {
    TI_ERROR_IF(device_compute_capability / 10 !=
                    static_cast<int>(cc_it->second) / 10,
                "CUDA cubin target {} is incompatible with device {}: "
                "compute-capability major versions must match",
                cc_it->second, device_compute_capability);
    return;  // Producer PTX version does not constrain loading machine code.
  }
  TI_ERROR_IF(device_ptx_version < static_cast<int>(ptx_it->second),
              "CUDA AOT artifact requires PTX {}, but the active CUDA target "
              "provides PTX {}.",
              ptx_it->second, device_ptx_version);
}

}  // namespace taichi::lang::LLVM
