#pragma once

#include <cstdint>
#include <string>

namespace taichi {

// This header is compiled into both the Python shim and the native runtime.
// Keep the values POD-like: they are the bootstrap contract used before any
// backend or Program instance exists.
inline constexpr int kForgeContractManifestSchemaVersion = 1;
// Graphics variant compatibility and throwing RHI command binding contract.
inline constexpr int kForgeNativeAbiRevision = 226;
inline constexpr std::uint32_t kForgeRuntimeStatisticsSchemaVersion = 3;

inline constexpr std::uint64_t kForgeFeatureCpu = 1ull << 0;
inline constexpr std::uint64_t kForgeFeatureLlvm = 1ull << 1;
inline constexpr std::uint64_t kForgeFeatureCuda = 1ull << 2;
inline constexpr std::uint64_t kForgeFeatureVulkan = 1ull << 3;
inline constexpr std::uint64_t kForgeFeatureGgui = 1ull << 4;
inline constexpr std::uint64_t kForgeFeatureOpenGl = 1ull << 5;
// Additive native build facts, not new bootstrap fields or ABI requirements.
// The presence bit distinguishes old runtimes from a known portable build.
inline constexpr std::uint64_t kForgeBuildProfileKnown = 1ull << 6;
inline constexpr std::uint64_t kForgeBuildToolkitReference = 1ull << 7;
inline constexpr std::uint64_t kForgeBuildCupti = 1ull << 8;
// Additive implementation guarantees, independent of the package version.
inline constexpr std::uint64_t kForgeDisplaySharedImageReuse = 1ull << 9;
inline constexpr std::uint64_t kForgeCompletionWaitConcurrent = 1ull << 10;
inline constexpr std::uint64_t kForgeCompletionBlockingWait = 1ull << 11;
inline constexpr std::uint64_t kForgeCudaExecutionDomains = 1ull << 12;
inline constexpr std::uint64_t kForgeCudaAotExecutionDomains = 1ull << 13;
inline constexpr std::uint64_t kForgeCudaJitGraphExecutionDomains = 1ull << 14;
inline constexpr std::uint64_t kForgeCudaExternalStorageExecutionDomains =
    1ull << 15;
inline constexpr std::uint64_t kForgeCudaCanvasExecutionDomains = 1ull << 16;
inline constexpr std::uint64_t kForgeCudaSubmissionParameters = 1ull << 17;
inline constexpr std::uint64_t kForgeCudaCompletionGpuTiming = 1ull << 18;
inline constexpr std::uint64_t kForgeCudaExecutionInstanceRetirement = 1ull << 19;
inline constexpr std::uint64_t kForgeCompletionWaitAny = 1ull << 20;
// Build declarations; queue/timeline availability is checked on the chosen device.
inline constexpr std::uint64_t kForgeVulkanExecutionDomains = 1ull << 21;
inline constexpr std::uint64_t kForgeVulkanAotExecutionDomains = 1ull << 22;
inline constexpr std::uint64_t kForgeVulkanJitGraphExecutionDomains = 1ull << 23;
inline constexpr std::uint64_t kForgeVulkanSubmissionParameters = 1ull << 24;
inline constexpr std::uint64_t kForgeVulkanCompletionGpuTiming = 1ull << 25;
inline constexpr std::uint64_t kForgeVulkanExecutionInstanceRetirement = 1ull << 26;
inline constexpr std::uint64_t kForgeVulkanExecutionDomainWhile = 1ull << 27;
inline constexpr std::uint64_t kForgeVulkanExecutionDomainPrivateImages = 1ull << 28;
inline constexpr std::uint64_t kForgeVulkanExecutionDomainImageControl = 1ull << 29;
// Same-Program flat borrowed Texture sampling, color mip0/layer0 only.
inline constexpr std::uint64_t kForgeVulkanExecutionDomainSharedSampledImages = 1ull << 30;
// Per-instance reconstructed color/depth attachments with compute consumers.
inline constexpr std::uint64_t kForgeVulkanExecutionDomainPrivateGraphics = 1ull << 31;
inline constexpr std::uint64_t kForgeVulkanExecutionDomainLiveImageWrites = 1ull << 32;
inline constexpr std::uint64_t kForgeVulkanExecutionDomainPrivateRayResources = 1ull << 33;
inline constexpr std::uint64_t kForgeVulkanExecutionDomainPrivateRayKernels = 1ull << 34;
inline constexpr std::uint64_t kForgeVulkanExecutionDomainRayPrograms = 1ull << 35;
inline constexpr std::uint64_t kForgeVulkanExecutionDomainPrivateGraphicsAs = 1ull << 36;
// Flat native public AS loans; original Program/JIT AS imports are separate.
inline constexpr std::uint64_t kForgeVulkanExecutionDomainNativeRayLoans = 1ull << 37;
inline constexpr std::uint64_t kForgeVulkanExecutionDomainOpacityMicromaps =
    1ull << 38;
// Generation-qualified exclusive Field loans with private lists/diagnostics.
inline constexpr std::uint64_t kForgeVulkanExecutionDomainSparseFields =
    1ull << 39;
inline constexpr std::uint64_t kForgeCudaExecutionDomainSparseFields = 1ull
                                                                       << 40;
inline constexpr std::uint64_t kForgeCudaSubmissionIntegerParameters = 1ull
                                                                       << 41;
inline constexpr std::uint64_t kForgeVulkanSubmissionIntegerParameters = 1ull
                                                                         << 42;
inline constexpr std::uint64_t kForgeCudaSubmissionFloatParameters = 1ull << 43;
inline constexpr std::uint64_t kForgeVulkanSubmissionFloatParameters = 1ull << 44;

// Stable C bootstrap used before the pybind module touches any C++ object
// crossing the split-runtime boundary.  Never extend this v1 struct in place;
// add a new bootstrap function if the bootstrap representation itself changes.
struct ForgeRuntimeBootstrapV1 {
  std::uint32_t struct_size{0};
  std::uint32_t manifest_schema_version{0};
  std::int32_t native_abi_revision{0};
  std::uint32_t runtime_statistics_schema_version{0};
  std::uint64_t feature_bitmap{0};
  char compiler_abi[96]{};
};

extern "C" int taichi_forge_runtime_bootstrap_v1(
    ForgeRuntimeBootstrapV1 *output,
    std::uint32_t output_size);

#define TI_FORGE_STRINGIFY_IMPL(x) #x
#define TI_FORGE_STRINGIFY(x) TI_FORGE_STRINGIFY_IMPL(x)

inline std::string forge_compiler_abi_identity() {
#if defined(_MSC_VER)
#if defined(_ITERATOR_DEBUG_LEVEL)
  return "msvc-" TI_FORGE_STRINGIFY(_MSC_VER) "-iterator-" TI_FORGE_STRINGIFY(
      _ITERATOR_DEBUG_LEVEL);
#else
  return "msvc-" TI_FORGE_STRINGIFY(_MSC_VER) "-iterator-default";
#endif
#elif defined(__clang__)
#if defined(_GLIBCXX_USE_CXX11_ABI)
  return "clang-" TI_FORGE_STRINGIFY(
      __clang_major__) "-libstdcxx-cxx11abi-" TI_FORGE_STRINGIFY(_GLIBCXX_USE_CXX11_ABI);
#else
  return "clang-" TI_FORGE_STRINGIFY(__clang_major__) "-default-cxxabi";
#endif
#elif defined(__GNUC__)
#if defined(_GLIBCXX_USE_CXX11_ABI)
  return "gcc-" TI_FORGE_STRINGIFY(
      __GNUC__) "-libstdcxx-cxx11abi-" TI_FORGE_STRINGIFY(_GLIBCXX_USE_CXX11_ABI);
#else
  return "gcc-" TI_FORGE_STRINGIFY(__GNUC__) "-default-cxxabi";
#endif
#else
  return "unknown-cxxabi";
#endif
}

#undef TI_FORGE_STRINGIFY
#undef TI_FORGE_STRINGIFY_IMPL

}  // namespace taichi
