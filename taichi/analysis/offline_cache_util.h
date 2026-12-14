#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "taichi/rhi/arch.h"

namespace taichi::lang {

struct CompileConfig;
struct DeviceCapabilityConfig;
class Program;
class IRNode;
class SNode;
class Kernel;
class Function;

// [P-Compile-2-A] Cache schema version, decoupled from TI_VERSION_*.
//
// Bump this constant whenever the offline cache key algorithm changes in a
// way that should invalidate previously written .tic files written by the
// same Taichi binary version (e.g. adding/removing a CompileConfig field
// from the key, changing the IR hash, adding device-cap fields, ...).
//
// Bumping forces every cache lookup to miss and silently fall back to
// recompile + rewrite. We do NOT bump TI_VERSION_PATCH for this because the
// metadata version check there serves a different purpose (binary-format
// compatibility of the metadata file itself).
//
// Current fork builds always mix this schema tag into kernel cache hashes.
// We intentionally do not preserve key compatibility with old .tic files:
// schema bumps miss and recompile under the new key.
//
// History:
//   1 - initial schema (2026-04, baseline before P-Compile-2-A landed).
//       Hash-equivalent to no schema versioning at all.
//   2 - P-Compile-1 phase 1 (2026-04). First schema bump after the P-Compile-1
//       driver experiments.
//   3 - CS-3.B/C (2026-05). LLVMRuntime listgen-reuse state changed from a
//       scalar dirty epoch to per-SNode arrays and list-version dependencies.
//       Old CUDA LLVM kernels embed LLVMRuntime field offsets, so reusing old
//       .tic files after the runtime layout change can launch kernels with
//       stale offsets. Force a cache miss and silent recompile.
//   4 - CS-3.D (2026-05). LLVM OffloadedTask serialization now carries sparse
//       listgen host-elision metadata (clear/listgen child/parent ids and
//       topology-mutation flag). Old cached kernels do not have the metadata,
//       so force a miss before host-side current-list launch skipping is used.
//   5 - CS-3.F (2026-05). OffloadedTask topology-mutation metadata is refined
//       from a boolean to an optional SNode id so CUDA host-side listgen reuse
//       can invalidate only the mutated list when safe. Old cached kernels lack
//       this id and would fall back to over-conservative/global behavior.
//   6 - VS-3 (2026-05). SPIR-V TaskAttributes serialization now carries
//       sparse listgen host-elision metadata (list child/parent ids and
//       topology-mutation id). Old cached Vulkan kernels lack the metadata,
//       so force a miss before GFX runtime listgen skipping is used.
//   7 - VS-2.3/G-3.1 (2026-05). SPIR-V BufferBind serialization now carries
//       conservative read/write access metadata for deferred dispatch barrier
//       coalescing. Old cached Vulkan kernels lack access bits, so force a
//       miss and recompile before runtime consumes this metadata.
//   8 - G-6 (2026-05). SPIR-V adaptive optimizer config was added to the
//       offline-cache key because it changes the per-task optimizer pass chain
//       and therefore emitted SPIR-V bytes.
//   9 - Flag cleanup (2026-05). Transient schema where use_fused_passes was
//       removed from the cache key after the driver skip path became no-op.
//  10 - Fused-pass removal (2026-05). Physically removes use_fused_passes /
//       fused_pass_verify and their driver skip counters. Users should clear
//       old taichi-forge caches when switching to this schema; schema tagging
//       also prevents old .tic artifacts from being reused silently.
//  11 - D2 compile-tier cleanup (2026-05). tiered_full_simplify and
//       full_simplify_global_iter_cap are public IR-shaping config fields and
//       now participate in the cache key; "full" also normalizes the default
//       global-pass cap to unlimited before cache lookup.
//  12 - Native AD / dense bulk API refresh (2026-05). Invalidate stale Vulkan
//       kernels observed on field-loss + ndarray-grad AD paths after native
//       dense clear/fill became the default boundary path.
//  13 - P-Compile-10 C2 (2026-05). Kernel cache keys use dirty-bit
//       invalidation for supported per-kernel effective-config changes and
//       cache the AST body string after first key generation. Old key
//       compatibility is intentionally dropped.
//  14 - R7.1 (2026-07). CUDA cache keys include the resolved LLVM NVPTX
//       compute target because it changes emitted PTX. This prevents a newer
//       device from reusing an artifact compiled for an older fallback target.
//  15 - DF3 (2026-07). Compiled-kernel metadata records the generation-safe
//       SNodeTree dependencies consumed by Graph lifecycle validation. Older
//       artifacts do not contain that metadata and must not be reused.
//  16 - S2 sparse-memory modernization (2026-07). LLVM ListManager replaces
//       its embedded 128K chunk-pointer table with inline pointers plus
//       grow-on-demand directory pages. Cached LLVM kernels embed the old
//       ListManager field offsets, so they must recompile against the new ABI.
//  17 - S2 adaptive element-list chunks (2026-07). Field cache metadata now
//       records each SNode parent id, and LLVMRuntime expands its recycled-list
//       table into bounded chunk-size classes. Old metadata and embedded
//       LLVMRuntime offsets are incompatible with this layout.
//  18 - S2 direct ambient allocation (2026-07). NodeManager records
//       deterministic-slot capacity/current/peak counters so sparse allocator
//       telemetry no longer relies on an ambient element in data_list. Cached
//       CUDA kernels embed NodeManager offsets and must recompile.
//  19 - S2 traversal-list capacity budgeting (2026-07). CUDA deterministic
//       pointer lowering now requires an auto-sized per-SNode dedicated pool;
//       monolithic and explicit fixed-pool configurations use NodeManager.
//       Old cached kernels may contain the unsafe unconditional fast path.
//  20 - S3 CPU listgen work attribution (2026-07). CPU LLVMRuntime appends
//       debug task-local scanned/emitted counters, and listgen helpers branch
//       to counter-enabled implementations. Recompile cached CPU listgen tasks
//       so private telemetry observes the same runtime ABI and behavior.
//  21 - S3 CPU parallel listgen (2026-07). Generic nonroot listgen can call the
//       host ThreadPool for deterministic count/prefix/fill and LLVMRuntime
//       appends a Program-shared offsets workspace and execution strategy.
//       Cached CPU listgen tasks must include the new gated runtime path.
//  22 - S3 CPU stable-topology list reuse (2026-07). CPU StructMeta now enables
//       the existing exact dirty-epoch/parent-version contract, and LLVMRuntime
//       appends a task-local reuse signal for debug attribution. Cached CPU
//       kernels must recompile with listgen reuse enabled.
//  23 - E4 fixed sparse linear systems (2026-07). Native sparse assembly and
//       solver lowering gained device-resident execution paths and metadata.
//  24 - Program-global SNode capacity (2026-07). LLVMRuntime expands every
//       SNode-id-indexed table from 1024 to 4096 entries. Cached LLVM kernels
//       embed runtime field offsets and are ABI-incompatible with this layout.
//  25 - Tree-local LLVM SNode runtime state (2026-08). Field cache metadata
//       records deterministic tree-local node ids and cached kernels use the
//       tree directory instead of Program-global fixed-capacity arrays.
//  26 - LLVM AOT kernel dependency metadata (2026-08). Kernel cache payloads
//       retain used SNodeTree ids and Graph metadata so CUDA AOT launchers bind
//       the compact roots expected by newly compiled kernels.
//  27 - Vulkan kernel acceleration-structure bindings (2026-08). SPIR-V
//       TaskAttributes now carry descriptor bindings for kernel-inline ray
//       queries. Older cache payloads cannot retain or bind the TLAS safely.
//  28 - Forge optimization-input audit (2026-08). Cache keys now cover every
//       active IR/backend-shaping CompileConfig switch that was previously
//       omitted, including global-value caching, CPU range lowering, quant
//       lowering, SPIR-V loop unrolling, resolved GPU block limits, and the
//       complete CUDA deterministic sparse-pool gate.
//  29 - Forge per-kernel thread-local variants (2026-08). LLVM cached task
//       payloads now retain the effective TLS byte count, and task launch
//       identities can explicitly enable or disable thread-local lowering.
//  30 - Forge CUDA artifact controls (2026-08). LLVM compiled-kernel payloads
//       now retain the exact per-kernel register cap and NVVM entry metadata
//       can carry min-CTA and max-register tuning directives.
//  31 - JIT Graph acceleration-structure resources (2026-09). Retain AS reads
//       in kernel Graph metadata; old payloads lack this explicit dependency.
//       Existing opaque intrinsic blockers are preserved.
//  32 - Exact offload fusion rejects mixed captured-field/external storage
//       without a Graph alias contract. Old fused artifacts must not bypass
//       this compile-time proof, even when the optimized kernel key matches.
//  33 - Storage texture views retain mip level in callable parameters and
//       SPIR-V descriptor metadata; old artifacts silently bound level zero.
//  34 - Sampled texture descriptor metadata distinguishes comparison sampling
//       from ordinary filtering and fetch-only bindings.
//  35 - SPIR-V optimizers register a fresh pass chain for every task. Earlier
//       artifacts could skip optimization after consuming a cached optimizer.
//  36 - SPIR-V thread indices use the registered intrinsic and complete
//       builtin entry-point interfaces. Unsupported intrinsics fail compilation
//       instead of emitting invalid ID zero.
//  37 - Scalarized local-pointer constants are scoped to one offloaded task;
//       cached artifacts must not retain cross-task SSA references.
//  38 - Merging adjacent if statements reparents transferred branch blocks.
//  39 - SPIR-V one-bit AND/OR/XOR use boolean logical opcodes.
//  40 - Restrict SPIR-V array layouts to buffers; preserve pointer return
//       types during CSE so byte offsets cannot become component indices.
//  41 - If statement equivalence checks both branch-presence flags. Cached
//       kernels must not retain an else branch erased by asymmetric CSE.
//  42 - Regenerate forward-mode power derivatives without zero-tangent log terms.
//  43 - Pointer metadata uses the complete cell size, including all child SNodes.
//  44 - Forward-mode matrix constructors load tangent values from local storage.
//  45 - Real functions receive CUDA root bindings separately from return buffers;
//       SNodeTree dependencies include the transitive function call graph.
//  46 - Forward AD local component pointers alias tensor tangent storage.
//  47 - Real functions inherit the caller's CPU thread ID.
//  48 - Forward AD runtime powers mask inactive logarithms and handle y=0/1.
//  49 - Forward AD unary derivatives mask zero-tangent singularities per lane.
//  50 - Distinguish inline IR templates and serialize functions in call-ID order.
//  51 - Fast local CSE and conservative load barriers for atomic/call effects.
//  52 - Per-kernel LLVM JIT option snapshots.
//  53 - Advanced load barriers and sparse address lifetime boundaries.
//  54 - Validate cached keys against effective request contexts. Earlier
//       artifacts may have been stored under another request's cached key.
//  55 - Store LLVM modules as bitcode. Keep textual payload reading for
//       compatibility, but separate new writes from text-only runtimes.
//  56 - AD stack allocations include the runtime's full 64-bit counter header.
//       Previously cached adjoints may contain out-of-bounds stack accesses.
//  57 - Reverse loops back up bounds defined in the forward loop's scope.
//  58 - Infer finite loop AD stack capacity instead of an undersized fallback.
//  59 - Preserve per-iteration local load values for nonlinear adjoints.
//  60 - Allocate outer-value adjoints in their corresponding reverse loop scope.
//  61 - Stack-free power helper loops no longer defeat finite AD stack sizing.
//  62 - Lower sparse local matrix updates before scalarization under fast math.
//  63 - Promote private LLVM scalar slots after O0 runtime helper inlining.
//  64 - Emit AD stack access directly and initialize only the new adjoint.
//  65 - Preserve integer reverse-power exponents and finite zero/one bases.
//  66 - Regenerate SPIR-V with valid shared float CAS storage and scalar types.
//  67 - Identity uses resolved kernel targets, not the CUDA producer/provider.
//  68 - Restore row-local multidimensional Graph resource footprints.
//  69 - Select private SPIR-V branch assignments without optional optimizer passes.
//  70 - Skip empty CUDA range blocks before TLS reduction epilogues.
//  71 - Sink proven read-only integer preludes before offload promotion.
// 73 - compiled SPIR-V device-range dispatch qualification.
// 75 - LLVM sparse views forward allocation through the source cursor and lock.
// 76 - CUDA modules declare their sparse runtime view code qualification.
// 79 - normalized affine host launch bounds and checked input intervals.
// 80 - immutable CUDA/Vulkan range ends no longer need a serial snapshot.
// 87 - Retain checked products of host expressions (including clamped ndrange
// spans), so old kernels without the range contract cannot mask launch elision.
// 88 - Include cold GPU geometry hints and select default blocks for proven
//      independent static ranges before emitting code and launch metadata.
// 89 - Compose defaults with unowned task axes and unrelated compile options.
// 90 - Use proven source range envelopes without runtime specialization.
// 91 - Preserve explicit demoted dense-loop blocks and admit uniform multi-range policies.
// 92 - CPU fast-tier LLVM uses O1 instead of O0.
// 93 - Clean local state in nested reverse loops before autodiff.
// 94 - Simplify conditional reads before Vulkan reverse autodiff.
// 95 - Claim SPIR-V random counter values with one atomic operation.
// 96 - Keep random floating-point values strictly below one.
// 97 - Reserve SPIR-V RNG state outside compiler-owned global temporaries.
// 98 - Include external tensor addressing and affine ABI in frontend identity.
// 99 - Qualify CPU code for instance-owned sparse runtime views.
// 100 - Retain affine array proofs across layout-independent CUDA intrinsics.
// 101 - Model-sized shared pointers and immutable invocation allocation contracts.
// 103 - Retain affine array proofs through complete real-function descriptors;
//       cached modules with the old empty proof must be regenerated.
// 104 - Bind SPIR-V model workgroup size and shared allocations per pipeline.
// 105 - Respect packed tensor alignment in cross-task storage and LLVM accesses.
// 106 - Retain complete memory effects across kernel returns and assertions.
// 107 - Preserve aliases between external array descriptors on every target.
// 108 - Qualify read/write storage buffers in SPIR-V tasks as coherent.
constexpr std::uint32_t kOfflineCacheSchemaVersion = 108;

// CPU array lowering also understands the Fortran-contiguous layout mode.
// Keep GPU keys and metadata shards unchanged by this CPU-only contract.
// CPU revision 2 also preserves resource effects across real-function calls.
// CPU revision 3 tracks scalar-reference origins and post-autodiff effects,
// and lowers dense-field addresses passed by reference.
inline std::uint32_t offline_cache_schema_version(Arch arch) {
  return kOfflineCacheSchemaVersion + (arch_is_cpu(arch) ? 3 : 0);
}

// Fast sufficient check for identical serialized configuration inputs. A
// reordered disabled-pass list may conservatively return false; hashing still
// canonicalizes it. Resolved target capabilities are compared separately.
bool same_offline_cache_compile_config(const CompileConfig &config,
                                       const CompileConfig &other);

std::string get_hashed_offline_cache_key_of_snode(const SNode *snode);
std::string get_hashed_offline_cache_key_context(
    const CompileConfig &config,
    const DeviceCapabilityConfig &caps,
    Kernel *kernel);
std::string get_hashed_offline_cache_semantic_key_context(
    const CompileConfig &config,
    const DeviceCapabilityConfig &caps,
    Kernel *kernel);
std::string get_hashed_offline_cache_key(const CompileConfig &config,
                                         const DeviceCapabilityConfig &caps,
                                         Kernel *kernel);
std::string get_hashed_offline_cache_semantic_key(
    const CompileConfig &config,
    const DeviceCapabilityConfig &caps,
    Kernel *kernel);
void gen_offline_cache_key(IRNode *ast,
                           std::ostream *os,
                           std::vector<int> *source_tree_ids = nullptr);
// Build-private identity before the device materializer resolves loop policy.
// Without a callee list only leaf bodies qualify. With a list the caller must
// include each callee's identity in first-use order. Tree-bound bodies are skipped.
bool serialize_portable_leaf(IRNode *ast, std::ostream &out,
                             std::vector<Function *> *callees = nullptr);

}  // namespace taichi::lang
