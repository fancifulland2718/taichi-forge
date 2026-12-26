// # Core Functionality
//
// Taichi Core exposes all necessary interfaces for offloading the AOT modules
// to Taichi. The following is a list of features that are available regardless
// of your backend. The corresponding APIs are still under development and
// subject to change.
//
// ## Availability
//
// Taichi C-API intends to support the following backends:
//
// |Backend     |Offload Target   |Maintenance Tier | Stabilized? |
// |------------|-----------------|-----------------|-------------|
// |Vulkan      |GPU              |Tier 1           | Yes         |
// |Metal       |GPU (macOS, iOS) |Tier 2           | No          |
// |CUDA (LLVM) |GPU (NVIDIA)     |Tier 2           | No          |
// |CPU (LLVM)  |CPU              |Tier 2           | No          |
// |OpenGL      |GPU              |Tier 2           | No          |
// |OpenGL ES   |GPU              |Tier 2           | No          |
// |DirectX 11  |GPU (Windows)    |N/A              | No          |
//
// The backends with tier-1 support are being developed and tested more
// intensively. And most new features will be available on Vulkan first because
// it has the most outstanding cross-platform compatibility among all the tier-1
// backends. For the backends with tier-2 support, you should expect a delay in
// the fixes to minor issues.
//
// For convenience, in the following text and other C-API documents, the term
// *host* refers to the user of the C-API; the term *device* refers to the
// logical (conceptual) compute device, to which Taichi's runtime offloads its
// compute tasks. A *device* may not be a physical discrete processor other than
// the CPU and the *host* may *not* be able to access the memory allocated on
// the *device*.
//
// Unless otherwise specified, **device**, **backend**, **offload target**, and
// **GPU** are interchangeable; **host**, **user code**, **user procedure**, and
// **CPU** are interchangeable.
//
// ## HowTo
//
// The following section provides a brief introduction to the Taichi C-API.
//
// ### Create and destroy a Runtime Instance
//
// You *must* create a runtime instance before working with Taichi, and *only*
// one runtime per thread. Currently, we do not officially claim that multiple
// runtime instances can coexist in a process, but please feel free to [file an
// issue with us](https://github.com/taichi-dev/taichi/issues) if you run into
// any problem with runtime instance coexistence.
//
// ```cpp
// // Let Forge select a Vulkan adapter.
// TiRuntime runtime = ti_create_runtime(TI_ARCH_VULKAN, UINT32_MAX);
// ```
//
// When your program runs to the end, ensure that:
// - You destroy the runtime instance,
// - All related resources are destroyed before the
// [`TiRuntime`](#handle-tiruntime) itself.
//
// ```cpp
// ti_destroy_runtime(runtime);
// ```
//
// ### Allocate and free memory
//
// Allocate a piece of memory that is visible only to the device. On the GPU
// backends, it usually means that the memory is located in the graphics memory
// (GRAM).
//
// ```cpp
// TiMemoryAllocateInfo mai {};
// mai.size = 1024; // Size in bytes.
// mai.usage = TI_MEMORY_USAGE_STORAGE_BIT;
// TiMemory memory = ti_allocate_memory(runtime, &mai);
// ```
//
// Allocated memory is automatically freed when the related
// [`TiRuntime`](#handle-tiruntime) is destroyed. You can also manually free the
// allocated memory.
//
// ```cpp
// ti_free_memory(runtime, memory);
// ```
//
// ### Allocate host-accessible memory
//
// By default, memory allocations are physically or conceptually local to the
// offload target for performance reasons. You can configure the
// [`TiMemoryAllocateInfo`](#structure-timemoryallocateinfo) to enable host
// access to memory allocations. But please note that host-accessible
// allocations *may* slow down computation on GPU because of the limited bus
// bandwidth between the host memory and the device.
//
// You *must* set `host_write` to [`TI_TRUE`](#definition-ti_true) to allow
// zero-copy data streaming to the memory.
//
// ```cpp
// TiMemoryAllocateInfo mai {};
// mai.size = 1024; // Size in bytes.
// mai.host_write = TI_TRUE;
// mai.usage = TI_MEMORY_USAGE_STORAGE_BIT;
// TiMemory steaming_memory = ti_allocate_memory(runtime, &mai);
//
// // ...
//
// std::vector<uint8_t> src = some_random_data_source();
//
// void* dst = ti_map_memory(runtime, steaming_memory);
// std::memcpy(dst, src.data(), src.size());
// ti_unmap_memory(runtime, streaming_memory);
// ```
//
// To read data back to the host, `host_read` *must* be set to
// [`TI_TRUE`](#definition-ti_true).
//
// ```cpp
// TiMemoryAllocateInfo mai {};
// mai.size = 1024; // Size in bytes.
// mai.host_read = TI_TRUE;
// mai.usage = TI_MEMORY_USAGE_STORAGE_BIT;
// TiMemory read_back_memory = ti_allocate_memory(runtime, &mai);
//
// // ...
//
// std::vector<uint8_t> dst(1024);
// void* src = ti_map_memory(runtime, read_back_memory);
// std::memcpy(dst.data(), src, dst.size());
// ti_unmap_memory(runtime, read_back_memory);
//
// ti_free_memory(runtime, read_back_memory);
// ```
//
// > You can set `host_read` and `host_write` at the same time.
//
// ### Load and destroy a Taichi AOT module
//
// You can load a Taichi AOT module from the filesystem.
//
// ```cpp
// TiAotModule aot_module = ti_load_aot_module(runtime, "/path/to/aot/module");
// ```
//
// `/path/to/aot/module` should point to the directory that contains a
// `metadata.json`.
//
// You can destroy an unused AOT module, but please ensure that there is no
// kernel or compute graph related to it pending to
// [`ti_flush`](#function-ti_flush).
//
// ```cpp
// ti_destroy_aot_module(aot_module);
// ```
//
// ### Launch kernels and compute graphs
//
// You can extract kernels and compute graphs from an AOT module. Kernel and
// compute graphs are a part of the module, so you don't have to destroy them.
//
// ```cpp
// TiKernel kernel = ti_get_aot_module_kernel(aot_module, "foo");
// TiComputeGraph compute_graph = ti_get_aot_module_compute_graph(aot_module,
// "bar");
// ```
//
// You can launch a kernel with positional arguments. Please ensure the types,
// the sizes and the order matches the source code in Python.
//
// ```cpp
// TiNdArray ndarray{};
// ndarray.memory = get_some_memory();
// ndarray.shape.dim_count = 1;
// ndarray.shape.dims[0] = 16;
// ndarray.elem_shape.dim_count = 2;
// ndarray.elem_shape.dims[0] = 4;
// ndarray.elem_shape.dims[1] = 4;
// ndarray.elem_type = TI_DATA_TYPE_F32;
//
// std::array<TiArgument, 3> args{};
//
// TiArgument& arg0 = args[0];
// arg0.type = TI_ARGUMENT_TYPE_I32;
// arg0.value.i32 = 123;
//
// TiArgument& arg1 = args[1];
// arg1.type = TI_ARGUMENT_TYPE_F32;
// arg1.value.f32 = 123.0f;
//
// TiArgument& arg2 = args[2];
// arg2.type = TI_ARGUMENT_TYPE_NDARRAY;
// arg2.value.ndarray = ndarray;
//
// ti_launch_kernel(runtime, kernel, args.size(), args.data());
// ```
//
// You can launch a compute graph in a similar way. But additionally please
// ensure the argument names matches those in the Python source.
//
// ```cpp
// std::array<TiNamedArgument, 3> named_args{};
// TiNamedArgument& named_arg0 = named_args[0];
// named_arg0.name = "foo";
// named_arg0.argument = args[0];
// TiNamedArgument& named_arg1 = named_args[1];
// named_arg1.name = "bar";
// named_arg1.argument = args[1];
// TiNamedArgument& named_arg2 = named_args[2];
// named_arg2.name = "baz";
// named_arg2.argument = args[2];
//
// ti_launch_compute_graph(runtime, compute_graph, named_args.size(),
// named_args.data());
// ```
//
// When you have launched all kernels and compute graphs for this batch, you
// should [`ti_flush`](#function-ti_flush) and [`ti_wait`](#function-ti_wait)
// for the execution to finish.
//
// ```cpp
// ti_flush(runtime);
// ti_wait(runtime);
// ```
//
// **WARNING** This part is subject to change. We will introduce multi-queue in
// the future.
//
#pragma once

#ifndef TI_C_API_VERSION
#define TI_C_API_VERSION 1007000
#endif  // TI_C_API_VERSION

#ifndef TAICHI_H
#include "taichi.h"
#endif  // TAICHI_H

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Alias `TiBool` (1.4.0)
//
// A boolean value. Can be either [`TI_TRUE`](#definition-ti_true) or
// [`TI_FALSE`](#definition-ti_false). Assignment with other values could lead
// to undefined behavior.
typedef uint32_t TiBool;

// Definition `TI_FALSE` (1.4.0)
//
// A condition or a predicate is not satisfied; a statement is invalid.
#define TI_FALSE 0

// Definition `TI_TRUE` (1.4.0)
//
// A condition or a predicate is satisfied; a statement is valid.
#define TI_TRUE 1

// Alias `TiFlags` (1.4.0)
//
// A bit field that can be used to represent 32 orthogonal flags. Bits
// unspecified in the corresponding flag enum are ignored.
//
// > Enumerations and bit-field flags in the C-API have a `TI_XXX_MAX_ENUM` case
// to ensure the enum has a 32-bit range and in-memory size. It has no
// semantical impact and can be safely ignored.
typedef uint32_t TiFlags;

// Definition `TI_NULL_HANDLE` (1.4.0)
//
// A sentinal invalid handle that will never be produced from a valid call to
// Taichi C-API.
#define TI_NULL_HANDLE 0

// Handle `TiRuntime` (1.4.0)
//
// Taichi runtime represents an instance of a logical backend and its internal
// dynamic state. The user is responsible to synchronize any use of
// [`TiRuntime`](#handle-tiruntime). The user *must not* manipulate multiple
// [`TiRuntime`](#handle-tiruntime)s in the same thread.
typedef struct TiRuntime_t *TiRuntime;

// Handle `TiAotModule` (1.4.0)
//
// An ahead-of-time (AOT) compiled Taichi module, which contains a collection of
// kernels and compute graphs.
typedef struct TiAotModule_t *TiAotModule;

// Handle `TiMemory` (1.4.0)
//
// A contiguous allocation of device memory.
typedef struct TiMemory_t *TiMemory;

// Handle `TiImage` (1.4.0)
//
// A contiguous allocation of device image.
typedef struct TiImage_t *TiImage;

// Handle `TiSampler`
//
// An image sampler. [`TI_NULL_HANDLE`](#definition-ti_null_handle) represents a
// default image sampler provided by the runtime implementation. The filter
// modes and address modes of default samplers depend on backend implementation.
typedef struct TiSampler_t *TiSampler;

// Handle `TiKernel` (1.4.0)
//
// A Taichi kernel that can be launched on the offload target for execution.
typedef struct TiKernel_t *TiKernel;

// Handle `TiComputeGraph` (1.4.0)
//
// A collection of Taichi kernels (a compute graph) to launch on the offload
// target in a predefined order.
typedef struct TiComputeGraph_t *TiComputeGraph;

// Forge 0.7.0: immutable native execution with fixed bindings. Runtime-local;
// closing any bound memory or its module invalidates future launches.
typedef struct TiPreparedExecution_t *TiPreparedExecution;
typedef struct TiSubmissionTicket_t *TiSubmissionTicket;
typedef struct TiCompletionSet_t *TiCompletionSet;

// Exact runtime-owned device prefix; backend-neutral and never serialized.
typedef struct TiCompletion_t *TiCompletion;

typedef struct TiCompletionInfo {
  uint64_t owner;
  uint64_t sequence;
  TiBool has_backend_work;
} TiCompletionInfo;

typedef enum TiCompletionGpuTimingStatus {
  TI_COMPLETION_GPU_TIMING_NOT_SAMPLED = 0,
  TI_COMPLETION_GPU_TIMING_PENDING = 1,
  TI_COMPLETION_GPU_TIMING_READY = 2,
  TI_COMPLETION_GPU_TIMING_UNSUPPORTED = 3,
  TI_COMPLETION_GPU_TIMING_FAILED = 4
} TiCompletionGpuTimingStatus;

typedef struct TiCompletionGpuTiming {
  TiCompletionGpuTimingStatus status;
  uint32_t scope;  // 1: complete execution envelope (compute and graphics).
  uint64_t owner;
  uint64_t sequence;
  uint64_t duration_ns;  // Meaningful only when status is READY.
} TiCompletionGpuTiming;

// Nonblocking. The execution envelope excludes predecessor waits, external
// acquire, parameter uploads and external release. It includes gaps and any
// waits inside the selected Graph/provider execution, not a sum of kernels.
// The immutable result survives event reuse and owner retirement.
TI_DLL_EXPORT void TI_API_CALL
ti_get_completion_gpu_timing_ext(TiCompletion completion,
                                 TiCompletionGpuTiming *info);

// These calls do not access or lock the originating Runtime. Query, wait and
// independent submission may proceed concurrently. Reset/fault remains visible
// through the ticket's owner state; the caller must release each handle.
TI_DLL_EXPORT TiBool TI_API_CALL
ti_query_completion_ext(TiCompletion completion);
TI_DLL_EXPORT void TI_API_CALL ti_wait_completion_ext(TiCompletion completion);
TI_DLL_EXPORT void TI_API_CALL
ti_get_completion_info_ext(TiCompletion completion, TiCompletionInfo *info);
TI_DLL_EXPORT void TI_API_CALL
ti_release_completion_ext(TiCompletion completion);

typedef enum TiCompletionSourceKind {
  TI_COMPLETION_SOURCE_SUBMISSION = 0,
  TI_COMPLETION_SOURCE_DOMAIN = 1,
  TI_COMPLETION_SOURCE_CUDA_DOMAIN = TI_COMPLETION_SOURCE_DOMAIN,
} TiCompletionSourceKind;
typedef struct TiCompletionSource {
  TiCompletionSourceKind kind;
  void *handle;
} TiCompletionSource;
typedef enum TiCompletionWaitStatus {
  TI_COMPLETION_WAIT_READY = 0,
  TI_COMPLETION_WAIT_TIMEOUT = 1,
  TI_COMPLETION_WAIT_CANCELLED = 2,
  TI_COMPLETION_WAIT_FAILED = 3,
} TiCompletionWaitStatus;
typedef struct TiCompletionWaitResult {
  TiCompletionWaitStatus status;
  uint64_t index;  // Original input index; valid only for READY.
} TiCompletionWaitResult;

// Snapshot exact prefixes without querying, waiting or submitting GPU work.
// The original ticket handles may be released after successful creation.
// poll_interval_ns controls the waiting caller's query/sleep interval; no
// per-ticket worker threads or backend callbacks are created.
TI_DLL_EXPORT TiCompletionSet TI_API_CALL ti_create_completion_set_ext(
    uint64_t count, const TiCompletionSource *sources, int64_t poll_interval_ns);
// -1 waits indefinitely; 0 scans once. Returns the first ready input index.
// Neither waiting nor cancellation holds a runtime submission lock.
TI_DLL_EXPORT void TI_API_CALL ti_wait_completion_set_ext(
    TiCompletionSet set, int64_t timeout_ns, TiCompletionWaitResult *result);
// Terminal cancellation wakes all waiters without cancelling any device work.
TI_DLL_EXPORT void TI_API_CALL ti_cancel_completion_set_ext(TiCompletionSet set);
// Cancels and releases the host set; a wait already in progress remains safe.
TI_DLL_EXPORT void TI_API_CALL ti_release_completion_set_ext(TiCompletionSet set);

// Runtime-owned native resource. Distinct from raw TiImage/RHI handles.
typedef struct TiNativeResource_t *TiNativeResource;

typedef struct TiPreparedExecutionInfo {
  uint32_t dispatch_count;
  // 0: CPU ordered native batch; 1: CUDA Graph; 2: Vulkan fixed commands;
  // 3: CUDA Graph segments with synchronous native actions.
  // 4: CUDA Graph segments with stream-ordered native host actions.
  // 5: Explicit host-selected control over prepared CUDA/Vulkan blocks.
  uint32_t execution_kind;
  // Known persistent argument image bytes, excluding driver/internal metadata.
  uint64_t argument_bytes;
  uint64_t launches;
} TiPreparedExecutionInfo;

// Additive memory diagnostics; the original prepared-info ABI is unchanged.
typedef struct TiPreparedExecutionMemoryInfo {
  uint64_t resource_bytes;
  uint64_t native_resource_bytes;
  uint64_t workspace_bytes;
} TiPreparedExecutionMemoryInfo;

// Cold diagnostics for an explicitly shared CUDA binding family. Zero fields
// mean the prepared execution does not use a family. Resource bytes are shared
// once per identity, not additive across sibling bindings.
typedef struct TiPreparedBindingFamilyInfo {
  uint64_t identity;
  uint64_t bindings;
  uint64_t executables;
  uint64_t resource_bytes;
} TiPreparedBindingFamilyInfo;

// Forge 0.7.0: immutable fixed-AoS layout owned by an AOT module. Valid until
// that module is destroyed; obtain it once from an exported argument.
typedef struct TiNdArrayLayout_t *TiNdArrayLayout;

// Enumeration `TiError` (1.4.0)
//
// Errors reported by the Taichi C-API.
typedef enum TiError {
  // The Taichi C-API invocation finished gracefully.
  TI_ERROR_SUCCESS = 0,
  // The invoked API, or the combination of parameters is not supported by the
  // Taichi C-API.
  TI_ERROR_NOT_SUPPORTED = -1,
  // Provided data is corrupted.
  TI_ERROR_CORRUPTED_DATA = -2,
  // Provided name does not refer to any existing item.
  TI_ERROR_NAME_NOT_FOUND = -3,
  // One or more function arguments violate constraints specified in C-API
  // documents, or kernel arguments mismatch the kernel argument list defined in
  // the AOT module.
  TI_ERROR_INVALID_ARGUMENT = -4,
  // One or more by-reference (pointer) function arguments point to null.
  TI_ERROR_ARGUMENT_NULL = -5,
  // One or more function arguments are out of its acceptable range; or
  // enumeration arguments have undefined value.
  TI_ERROR_ARGUMENT_OUT_OF_RANGE = -6,
  // One or more kernel arguments are missing.
  TI_ERROR_ARGUMENT_NOT_FOUND = -7,
  // The intended interoperation is not possible on the current arch. For
  // example, attempts to export a Vulkan object from a CUDA runtime are not
  // allowed.
  TI_ERROR_INVALID_INTEROP = -8,
  // The Taichi C-API enters an unrecoverable invalid state. Related Taichi
  // objects are potentially corrupted. The users *should* release the
  // contaminated resources for stability. Please feel free to file an issue if
  // you encountered this error in a normal routine.
  TI_ERROR_INVALID_STATE = -9,
  // The AOT module is not compatible with the current runtime.
  TI_ERROR_INCOMPATIBLE_MODULE = -10,
  TI_ERROR_OUT_OF_MEMORY = -11,
  TI_ERROR_MAX_ENUM = 0xffffffff,
} TiError;

// Enumeration `TiArch` (1.4.0)
//
// Types of backend archs.
typedef enum TiArch {
  TI_ARCH_RESERVED = 0,
  // Vulkan GPU backend.
  TI_ARCH_VULKAN = 1,
  // Metal GPU backend.
  TI_ARCH_METAL = 2,
  // NVIDIA CUDA GPU backend.
  TI_ARCH_CUDA = 3,
  // x64 native CPU backend.
  TI_ARCH_X64 = 4,
  // Arm64 native CPU backend.
  TI_ARCH_ARM64 = 5,
  // OpenGL GPU backend.
  TI_ARCH_OPENGL = 6,
  // OpenGL ES GPU backend.
  TI_ARCH_GLES = 7,
  TI_ARCH_MAX_ENUM = 0xffffffff,
} TiArch;

// Enumeration `TiCapability` (1.4.0)
//
// Device capabilities.
typedef enum TiCapability {
  TI_CAPABILITY_RESERVED = 0,
  TI_CAPABILITY_SPIRV_VERSION = 1,
  TI_CAPABILITY_SPIRV_HAS_INT8 = 2,
  TI_CAPABILITY_SPIRV_HAS_INT16 = 3,
  TI_CAPABILITY_SPIRV_HAS_INT64 = 4,
  TI_CAPABILITY_SPIRV_HAS_FLOAT16 = 5,
  TI_CAPABILITY_SPIRV_HAS_FLOAT64 = 6,
  TI_CAPABILITY_SPIRV_HAS_ATOMIC_INT64 = 7,
  TI_CAPABILITY_SPIRV_HAS_ATOMIC_FLOAT16 = 8,
  TI_CAPABILITY_SPIRV_HAS_ATOMIC_FLOAT16_ADD = 9,
  TI_CAPABILITY_SPIRV_HAS_ATOMIC_FLOAT16_MINMAX = 10,
  TI_CAPABILITY_SPIRV_HAS_ATOMIC_FLOAT = 11,
  TI_CAPABILITY_SPIRV_HAS_ATOMIC_FLOAT_ADD = 12,
  TI_CAPABILITY_SPIRV_HAS_ATOMIC_FLOAT_MINMAX = 13,
  TI_CAPABILITY_SPIRV_HAS_ATOMIC_FLOAT64 = 14,
  TI_CAPABILITY_SPIRV_HAS_ATOMIC_FLOAT64_ADD = 15,
  TI_CAPABILITY_SPIRV_HAS_ATOMIC_FLOAT64_MINMAX = 16,
  TI_CAPABILITY_SPIRV_HAS_VARIABLE_PTR = 17,
  TI_CAPABILITY_SPIRV_HAS_PHYSICAL_STORAGE_BUFFER = 18,
  TI_CAPABILITY_SPIRV_HAS_SUBGROUP_BASIC = 19,
  TI_CAPABILITY_SPIRV_HAS_SUBGROUP_VOTE = 20,
  TI_CAPABILITY_SPIRV_HAS_SUBGROUP_ARITHMETIC = 21,
  TI_CAPABILITY_SPIRV_HAS_SUBGROUP_BALLOT = 22,
  TI_CAPABILITY_SPIRV_HAS_NON_SEMANTIC_INFO = 23,
  TI_CAPABILITY_SPIRV_HAS_NO_INTEGER_WRAP_DECORATION = 24,
  TI_CAPABILITY_SPIRV_HAS_INT8_STORAGE = 25,
  TI_CAPABILITY_SPIRV_HAS_INT16_STORAGE = 26,
  TI_CAPABILITY_SPIRV_HAS_STORAGE_IMAGE_EXTENDED_FORMATS = 27,
  TI_CAPABILITY_SPIRV_HAS_RAY_QUERY = 28,
  TI_CAPABILITY_SPIRV_HAS_COOPERATIVE_MATRIX = 29,
  TI_CAPABILITY_CUDA_COMPUTE_CAPABILITY = 30,
  TI_CAPABILITY_CUDA_PTX_VERSION = 31,
  TI_CAPABILITY_SPIRV_HAS_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING = 32,
  TI_CAPABILITY_MAX_SAMPLED_TEXTURE_COLLECTION_SIZE = 33,
  TI_CAPABILITY_VULKAN_HAS_OPACITY_MICROMAP = 34,
  TI_CAPABILITY_VULKAN_HAS_RAY_TRACING_PIPELINE = 35,
  TI_CAPABILITY_SPIRV_HAS_SHARED_ATOMIC_INT64 = 36,
  TI_CAPABILITY_SPIRV_HAS_SHARED_ATOMIC_FLOAT16_ADD = 37,
  TI_CAPABILITY_SPIRV_HAS_SHARED_ATOMIC_FLOAT16_MINMAX = 38,
  TI_CAPABILITY_SPIRV_HAS_SHARED_ATOMIC_FLOAT_ADD = 39,
  TI_CAPABILITY_SPIRV_HAS_SHARED_ATOMIC_FLOAT_MINMAX = 40,
  TI_CAPABILITY_SPIRV_HAS_SHARED_ATOMIC_FLOAT64_ADD = 41,
  TI_CAPABILITY_SPIRV_HAS_SHARED_ATOMIC_FLOAT64_MINMAX = 42,
  TI_CAPABILITY_SPIRV_HAS_SUBGROUP_SHUFFLE = 43,
  TI_CAPABILITY_SPIRV_HAS_SUBGROUP_SHUFFLE_RELATIVE = 44,
  TI_CAPABILITY_MAX_ENUM = 0xffffffff,
} TiCapability;

// Structure `TiCapabilityLevelInfo` (1.4.0)
//
// An integral device capability level. It currently is not guaranteed that a
// higher level value is compatible with a lower level value.
typedef struct TiCapabilityLevelInfo {
  TiCapability capability;
  uint32_t level;
} TiCapabilityLevelInfo;

// Enumeration `TiDataType` (1.4.0)
//
// Elementary (primitive) data types. There might be vendor-specific constraints
// on the available data types so it's recommended to use 32-bit data types if
// multi-platform distribution is desired.
typedef enum TiDataType {
  // 16-bit IEEE 754 half-precision floating-point number.
  TI_DATA_TYPE_F16 = 0,
  // 32-bit IEEE 754 single-precision floating-point number.
  TI_DATA_TYPE_F32 = 1,
  // 64-bit IEEE 754 double-precision floating-point number.
  TI_DATA_TYPE_F64 = 2,
  // 8-bit one's complement signed integer.
  TI_DATA_TYPE_I8 = 3,
  // 16-bit one's complement signed integer.
  TI_DATA_TYPE_I16 = 4,
  // 32-bit one's complement signed integer.
  TI_DATA_TYPE_I32 = 5,
  // 64-bit one's complement signed integer.
  TI_DATA_TYPE_I64 = 6,
  TI_DATA_TYPE_U1 = 7,
  // 8-bit unsigned integer.
  TI_DATA_TYPE_U8 = 8,
  // 16-bit unsigned integer.
  TI_DATA_TYPE_U16 = 9,
  // 32-bit unsigned integer.
  TI_DATA_TYPE_U32 = 10,
  // 64-bit unsigned integer.
  TI_DATA_TYPE_U64 = 11,
  TI_DATA_TYPE_GEN = 12,
  TI_DATA_TYPE_UNKNOWN = 13,
  TI_DATA_TYPE_MAX_ENUM = 0xffffffff,
} TiDataType;

// Enumeration `TiArgumentType` (1.4.0)
//
// Types of kernel and compute graph argument.
typedef enum TiArgumentType {
  // 32-bit one's complement signed integer.
  TI_ARGUMENT_TYPE_I32 = 0,
  // 32-bit IEEE 754 single-precision floating-point number.
  TI_ARGUMENT_TYPE_F32 = 1,
  // ND-array wrapped around a `handle.memory`.
  TI_ARGUMENT_TYPE_NDARRAY = 2,
  // Texture wrapped around a `handle.image`.
  TI_ARGUMENT_TYPE_TEXTURE = 3,
  // Typed scalar.
  TI_ARGUMENT_TYPE_SCALAR = 4,
  // Typed tensor.
  TI_ARGUMENT_TYPE_TENSOR = 5,
  // Same-runtime resource created through ti_create_native_resource_ext.
  TI_ARGUMENT_TYPE_NATIVE_RESOURCE_EXT = 6,
  // Pure value bytes matching ti_get_kernel_argument_info_ext's compiled ABI.
  TI_ARGUMENT_TYPE_VALUE_EXT = 7,
  TI_ARGUMENT_TYPE_MAX_ENUM = 0xffffffff,
} TiArgumentType;

// BitField `TiMemoryUsageFlags` (1.4.0)
//
// Usages of a memory allocation. Taichi requires kernel argument memories to be
// allocated with `TI_MEMORY_USAGE_STORAGE_BIT`.
typedef enum TiMemoryUsageFlagBits {
  // The memory can be read/write accessed by any kernel.
  TI_MEMORY_USAGE_STORAGE_BIT = 1 << 0,
  // The memory can be used as a uniform buffer in graphics pipelines.
  TI_MEMORY_USAGE_UNIFORM_BIT = 1 << 1,
  // The memory can be used as a vertex buffer in graphics pipelines.
  TI_MEMORY_USAGE_VERTEX_BIT = 1 << 2,
  // The memory can be used as an index buffer in graphics pipelines.
  TI_MEMORY_USAGE_INDEX_BIT = 1 << 3,
  // The memory can supply indirect draw commands or a device draw count.
  TI_MEMORY_USAGE_INDIRECT_BIT = 1 << 4,
  // Compiler-owned local tensor scratch. Contents are undefined on entry to
  // each kernel and unobservable on exit. Combine only with STORAGE.
  TI_MEMORY_USAGE_LOCAL_TENSOR_EXT_BIT = 1 << 5,
} TiMemoryUsageFlagBits;
typedef TiFlags TiMemoryUsageFlags;

// Structure `TiMemoryAllocateInfo` (1.4.0)
//
// Parameters of a newly allocated memory.
typedef struct TiMemoryAllocateInfo {
  // Size of the allocation in bytes.
  uint64_t size;
  // True if the host needs to write to the allocated memory.
  TiBool host_write;
  // True if the host needs to read from the allocated memory.
  TiBool host_read;
  // True if the memory allocation needs to be exported to other backends (e.g.,
  // from Vulkan to CUDA).
  TiBool export_sharing;
  // All possible usage of this memory allocation. In most cases,
  // `bit_field.memory_usage.storage` is enough.
  TiMemoryUsageFlags usage;
} TiMemoryAllocateInfo;

// Structure `TiMemorySlice` (1.4.0)
//
// A subsection of a memory allocation. The sum of `offset` and `size` cannot
// exceed the size of `memory`.
typedef struct TiMemorySlice {
  // The subsectioned memory allocation.
  TiMemory memory;
  // Offset from the beginning of the allocation.
  uint64_t offset;
  // Size of the subsection.
  uint64_t size;
} TiMemorySlice;

// Structure `TiNdShape` (1.4.0)
//
// Multi-dimensional size of an ND-array. Dimension sizes after `dim_count` are
// ignored.
typedef struct TiNdShape {
  // Number of dimensions.
  uint32_t dim_count;
  // Dimension sizes.
  uint32_t dims[16];
} TiNdShape;

// Structure `TiNdArray` (1.4.0)
//
// Multi-dimensional array of dense primitive data.
typedef struct TiNdArray {
  // Memory bound to the ND-array.
  TiMemory memory;
  // Shape of the ND-array.
  TiNdShape shape;
  // Shape of the ND-array elements. It *must not* be empty for vector or matrix
  // ND-arrays.
  TiNdShape elem_shape;
  // Primitive data type of the ND-array elements.
  TiDataType elem_type;
} TiNdArray;

// Forge 0.7.0: separate descriptors preserve the TiNdArray/TiArgument ABI.
// Gradient layout and type must exactly match the primal ndarray. Both memory
// allocations must remain alive until device execution completes.
typedef struct TiNdArrayGradientBinding {
  uint32_t argument_index;
  TiNdArray gradient;
} TiNdArrayGradientBinding;

typedef struct TiNamedNdArrayGradientBinding {
  const char *name;
  TiNdArray gradient;
} TiNamedNdArrayGradientBinding;

// Version 1 describes contiguous AoS structures. Query once at setup and pack
// records using the reported offsets/stride, not a host compiler's struct ABI.
typedef struct TiNdArrayLayoutInfo {
  uint32_t version;
  uint32_t member_count;
  uint64_t element_stride;
  uint64_t alignment;
} TiNdArrayLayoutInfo;

typedef struct TiNdArrayLayoutMember {
  // Module-owned dotted path. Valid until the owning module is destroyed.
  const char *path;
  TiDataType scalar_type;
  TiNdShape element_shape;
  uint64_t offset;
  uint64_t size;
  uint64_t alignment;
} TiNdArrayLayoutMember;

// Additive argument bindings compose layouts and gradients in one entrypoint.
// A structure binding uses the ordinary TiArgument ndarray's memory/shape,
// with elem_type=TI_DATA_TYPE_UNKNOWN and empty elem_shape. Version must equal
// the queried layout version. Structure gradients are not supported.
// For a primitive/tensor gradient, leave layout null and version zero.
typedef struct TiNdArrayBinding {
  uint32_t argument_index;
  uint32_t layout_version;
  TiNdArrayLayout layout;
  const TiNdArray *gradient;
} TiNdArrayBinding;

typedef struct TiNamedNdArrayBinding {
  const char *name;
  uint32_t layout_version;
  TiNdArrayLayout layout;
  const TiNdArray *gradient;
} TiNamedNdArrayBinding;

// BitField `TiImageUsageFlags` (1.4.0)
//
// Usages of an image allocation. Taichi requires kernel argument images to be
// allocated with `TI_IMAGE_USAGE_STORAGE_BIT` and `TI_IMAGE_USAGE_SAMPLED_BIT`.
typedef enum TiImageUsageFlagBits {
  // The image can be read/write accessed by any kernel.
  TI_IMAGE_USAGE_STORAGE_BIT = 1 << 0,
  // The image can be read-only accessed by any kernel.
  TI_IMAGE_USAGE_SAMPLED_BIT = 1 << 1,
  // The image can be used as a color or depth-stencil attachment depending on
  // its format.
  TI_IMAGE_USAGE_ATTACHMENT_BIT = 1 << 2,
} TiImageUsageFlagBits;
typedef TiFlags TiImageUsageFlags;

// Enumeration `TiImageDimension` (1.4.0)
//
// Dimensions of an image allocation.
typedef enum TiImageDimension {
  // The image is 1-dimensional.
  TI_IMAGE_DIMENSION_1D = 0,
  // The image is 2-dimensional.
  TI_IMAGE_DIMENSION_2D = 1,
  // The image is 3-dimensional.
  TI_IMAGE_DIMENSION_3D = 2,
  // The image is 1-dimensional and it has one or more layers.
  TI_IMAGE_DIMENSION_1D_ARRAY = 3,
  // The image is 2-dimensional and it has one or more layers.
  TI_IMAGE_DIMENSION_2D_ARRAY = 4,
  // The image is 2-dimensional and it has 6 layers for the faces towards +X,
  // -X, +Y, -Y, +Z, -Z in sequence.
  TI_IMAGE_DIMENSION_CUBE = 5,
  TI_IMAGE_DIMENSION_MAX_ENUM = 0xffffffff,
} TiImageDimension;

// Enumeration `TiImageLayout` (1.4.0)
typedef enum TiImageLayout {
  // Undefined layout. An image in this layout does not contain any semantical
  // information.
  TI_IMAGE_LAYOUT_UNDEFINED = 0,
  // Optimal layout for read-only access, including sampling.
  TI_IMAGE_LAYOUT_SHADER_READ = 1,
  // Optimal layout for write-only access.
  TI_IMAGE_LAYOUT_SHADER_WRITE = 2,
  // Optimal layout for read/write access.
  TI_IMAGE_LAYOUT_SHADER_READ_WRITE = 3,
  // Optimal layout as a color attachment.
  TI_IMAGE_LAYOUT_COLOR_ATTACHMENT = 4,
  // Optimal layout as an input color attachment.
  TI_IMAGE_LAYOUT_COLOR_ATTACHMENT_READ = 5,
  // Optimal layout as a depth attachment.
  TI_IMAGE_LAYOUT_DEPTH_ATTACHMENT = 6,
  // Optimal layout as an input depth attachment.
  TI_IMAGE_LAYOUT_DEPTH_ATTACHMENT_READ = 7,
  // Optimal layout as a data copy destination.
  TI_IMAGE_LAYOUT_TRANSFER_DST = 8,
  // Optimal layout as a data copy source.
  TI_IMAGE_LAYOUT_TRANSFER_SRC = 9,
  // Optimal layout as a presentation source.
  TI_IMAGE_LAYOUT_PRESENT_SRC = 10,
  TI_IMAGE_LAYOUT_MAX_ENUM = 0xffffffff,
} TiImageLayout;

// Enumeration `TiFormat` (1.4.0)
//
// Texture formats. The availability of texture formats depends on runtime
// support.
typedef enum TiFormat {
  TI_FORMAT_UNKNOWN = 0,
  TI_FORMAT_R8 = 1,
  TI_FORMAT_RG8 = 2,
  TI_FORMAT_RGBA8 = 3,
  TI_FORMAT_RGBA8SRGB = 4,
  TI_FORMAT_BGRA8 = 5,
  TI_FORMAT_BGRA8SRGB = 6,
  TI_FORMAT_R8U = 7,
  TI_FORMAT_RG8U = 8,
  TI_FORMAT_RGBA8U = 9,
  TI_FORMAT_R8I = 10,
  TI_FORMAT_RG8I = 11,
  TI_FORMAT_RGBA8I = 12,
  TI_FORMAT_R16 = 13,
  TI_FORMAT_RG16 = 14,
  TI_FORMAT_RGB16 = 15,
  TI_FORMAT_RGBA16 = 16,
  TI_FORMAT_R16U = 17,
  TI_FORMAT_RG16U = 18,
  TI_FORMAT_RGB16U = 19,
  TI_FORMAT_RGBA16U = 20,
  TI_FORMAT_R16I = 21,
  TI_FORMAT_RG16I = 22,
  TI_FORMAT_RGB16I = 23,
  TI_FORMAT_RGBA16I = 24,
  TI_FORMAT_R16F = 25,
  TI_FORMAT_RG16F = 26,
  TI_FORMAT_RGB16F = 27,
  TI_FORMAT_RGBA16F = 28,
  TI_FORMAT_R32U = 29,
  TI_FORMAT_RG32U = 30,
  TI_FORMAT_RGB32U = 31,
  TI_FORMAT_RGBA32U = 32,
  TI_FORMAT_R32I = 33,
  TI_FORMAT_RG32I = 34,
  TI_FORMAT_RGB32I = 35,
  TI_FORMAT_RGBA32I = 36,
  TI_FORMAT_R32F = 37,
  TI_FORMAT_RG32F = 38,
  TI_FORMAT_RGB32F = 39,
  TI_FORMAT_RGBA32F = 40,
  TI_FORMAT_DEPTH16 = 41,
  TI_FORMAT_DEPTH24STENCIL8 = 42,
  TI_FORMAT_DEPTH32F = 43,
  TI_FORMAT_MAX_ENUM = 0xffffffff,
} TiFormat;

// Structure `TiImageOffset` (1.4.0)
//
// Offsets of an image in X, Y, Z, and array layers.
typedef struct TiImageOffset {
  // Image offset in the X direction.
  uint32_t x;
  // Image offset in the Y direction. *Must* be 0 if the image has a dimension
  // of `enumeration.image_dimension.1d` or
  // `enumeration.image_dimension.1d_array`.
  uint32_t y;
  // Image offset in the Z direction. *Must* be 0 if the image has a dimension
  // of `enumeration.image_dimension.1d`, `enumeration.image_dimension.2d`,
  // `enumeration.image_dimension.1d_array`,
  // `enumeration.image_dimension.2d_array` or
  // `enumeration.image_dimension.cube_array`.
  uint32_t z;
  // Image offset in array layers. *Must* be 0 if the image has a dimension of
  // `enumeration.image_dimension.1d`, `enumeration.image_dimension.2d` or
  // `enumeration.image_dimension.3d`.
  uint32_t array_layer_offset;
} TiImageOffset;

// Structure `TiImageExtent` (1.4.0)
//
// Extents of an image in X, Y, Z, and array layers.
typedef struct TiImageExtent {
  // Image extent in the X direction.
  uint32_t width;
  // Image extent in the Y direction. *Must* be 1 if the image has a dimension
  // of `enumeration.image_dimension.1d` or
  // `enumeration.image_dimension.1d_array`.
  uint32_t height;
  // Image extent in the Z direction. *Must* be 1 if the image has a dimension
  // of `enumeration.image_dimension.1d`, `enumeration.image_dimension.2d`,
  // `enumeration.image_dimension.1d_array`,
  // `enumeration.image_dimension.2d_array` or
  // `enumeration.image_dimension.cube_array`.
  uint32_t depth;
  // Image extent in array layers. *Must* be 1 if the image has a dimension of
  // `enumeration.image_dimension.1d`, `enumeration.image_dimension.2d` or
  // `enumeration.image_dimension.3d`. *Must* be 6 if the image has a dimension
  // of `enumeration.image_dimension.cube_array`.
  uint32_t array_layer_count;
} TiImageExtent;

// Structure `TiImageAllocateInfo` (1.4.0)
//
// Parameters of a newly allocated image.
typedef struct TiImageAllocateInfo {
  // Image dimension.
  TiImageDimension dimension;
  // Image extent.
  TiImageExtent extent;
  // Number of mip-levels.
  uint32_t mip_level_count;
  // Image texel format.
  TiFormat format;
  // True if the memory allocation needs to be exported to other backends (e.g.,
  // from Vulkan to CUDA).
  TiBool export_sharing;
  // All possible usages of this image allocation. In most cases,
  // `bit_field.image_usage.storage` and `bit_field.image_usage.sampled` enough.
  TiImageUsageFlags usage;
} TiImageAllocateInfo;

// Structure `TiImageSlice` (1.4.0)
//
// A subsection of a memory allocation. The sum of `offset` and `extent` in each
// dimension cannot exceed the size of `image`.
typedef struct TiImageSlice {
  // The subsectioned image allocation.
  TiImage image;
  // Offset from the beginning of the allocation in each dimension.
  TiImageOffset offset;
  // Size of the subsection in each dimension.
  TiImageExtent extent;
  // The subsectioned mip-level.
  uint32_t mip_level;
} TiImageSlice;

// Enumeration `TiFilter`
typedef enum TiFilter {
  TI_FILTER_NEAREST = 0,
  TI_FILTER_LINEAR = 1,
  TI_FILTER_MAX_ENUM = 0xffffffff,
} TiFilter;

// Enumeration `TiAddressMode`
typedef enum TiAddressMode {
  TI_ADDRESS_MODE_REPEAT = 0,
  TI_ADDRESS_MODE_MIRRORED_REPEAT = 1,
  TI_ADDRESS_MODE_CLAMP_TO_EDGE = 2,
  TI_ADDRESS_MODE_MAX_ENUM = 0xffffffff,
} TiAddressMode;

// Structure `TiSamplerCreateInfo`
typedef struct TiSamplerCreateInfo {
  TiFilter mag_filter;
  TiFilter min_filter;
  TiAddressMode address_mode;
  float max_anisotropy;
} TiSamplerCreateInfo;

// Structure `TiTexture` (1.4.0)
//
// Image data bound to a sampler.
typedef struct TiTexture {
  // Image bound to the texture.
  TiImage image;
  // The bound sampler that controls the sampling behavior of
  // `structure.texture.image`.
  TiSampler sampler;
  // Image Dimension.
  TiImageDimension dimension;
  // Image extent.
  TiImageExtent extent;
  // Image texel format.
  TiFormat format;
} TiTexture;

// Union `TiScalarValue` (1.5.0)
//
// Scalar value represented by a power-of-two number of bits.
//
// **NOTE** The unsigned integer types merely hold the number of bits in memory
// and doesn't reflect any type of the underlying data. For example, a 32-bit
// floating-point scalar value is assigned by `*(float*)&scalar_value.x32 =
// 0.0f`; a 16-bit signed integer is assigned by `*(int16_t)&scalar_vaue.x16 =
// 1`. The actual type of the scalar is hinted via `type`.
typedef union TiScalarValue {
  // Scalar value that fits into 8 bits.
  uint8_t x8;
  // Scalar value that fits into 16 bits.
  uint16_t x16;
  // Scalar value that fits into 32 bits.
  uint32_t x32;
  // Scalar value that fits into 64 bits.
  uint64_t x64;
} TiScalarValue;

// Structure `TiScalar` (1.5.0)
//
// A typed scalar value.
// Numeric types use their corresponding value width. For compatibility, F16
// scalar arguments contain a float32 bit pattern in value.x32; F16 array and
// tensor elements still use 16-bit IEEE half storage.
typedef struct TiScalar {
  TiDataType type;
  TiScalarValue value;
} TiScalar;

// Union `TiTensorValue`
//
// Tensor value represented by a power-of-two number of bits.
typedef union TiTensorValue {
  // Tensor value that fits into 8 bits.
  uint8_t x8[128];
  // Tensor value that fits into 16 bits.
  uint16_t x16[64];
  // Tensor value that fits into 32 bits.
  uint32_t x32[32];
  // Tensor value that fits into 64 bits.
  uint64_t x64[16];
} TiTensorValue;

// Structure `TiTensorValueWithLength`
//
// A tensor value with a length.
typedef struct TiTensorValueWithLength {
  uint32_t length;
  TiTensorValue data;
} TiTensorValueWithLength;

// Structure `TiTensor`
//
// A typed tensor value.
typedef struct TiTensor {
  TiDataType type;
  TiTensorValueWithLength contents;
} TiTensor;

// Dynamically sized tensor/structure argument. The bytes must match the exact
// queried argument buffer size and component offsets, with padding zeroed.
// They are copied during launch/prepare and need not survive that API call.
// This descriptor cannot carry ndarray, texture, ArgPack or native handles.
typedef struct TiValueArgument {
  uint64_t size;
  const void *data;
} TiValueArgument;

// Union `TiArgumentValue` (1.4.0)
//
// A scalar or structured argument value.
typedef union TiArgumentValue {
  // Value of a 32-bit one's complement signed integer. This is equivalent to
  // `union.scalar_value.x32` with `enumeration.data_type.i32`.
  int32_t i32;
  // Value of a 32-bit IEEE 754 single-precision floating-poing number. This is
  // equivalent to `union.scalar_value.x32` with `enumeration.data_type.f32`.
  float f32;
  // An ND-array to be bound.
  TiNdArray ndarray;
  // A texture to be bound.
  TiTexture texture;
  // An scalar to be bound.
  TiScalar scalar;
  // A tensor to be bound.
  TiTensor tensor;
  TiNativeResource native_resource;
  TiValueArgument value;
} TiArgumentValue;

// Structure `TiArgument` (1.4.0)
//
// An argument value to feed kernels.
typedef struct TiArgument {
  // Type of the argument.
  TiArgumentType type;
  // Value of the argument.
  TiArgumentValue value;
} TiArgument;

// Structure `TiNamedArgument` (1.4.0)
//
// A named argument value to feed compute graphs.
typedef struct TiNamedArgument {
  // Name of the argument.
  const char *name;
  // Argument body.
  TiArgument argument;
} TiNamedArgument;

// Function `ti_get_version` (1.4.0)
//
// Get the current taichi version. It has the same value as `TI_C_API_VERSION`
// as defined in `taichi_core.h`.
TI_DLL_EXPORT uint32_t TI_API_CALL ti_get_version();

// Function `ti_get_available_archs` (1.4.0)
//
// Gets a list of available archs on the current platform. An arch is only
// available if:
//
// 1. The Runtime library is compiled with its support;
// 2. The current platform is installed with a capable hardware or an emulation
// software.
//
// An available arch has at least one device available, i.e., device index 0 is
// always available. If an arch is not available on the current platform, a call
// to [`ti_create_runtime`](#function-ti_create_runtime) with that arch is
// guaranteed failing.
//
// **WARNING** Please also note that the order or returned archs is *undefined*.
TI_DLL_EXPORT void TI_API_CALL ti_get_available_archs(uint32_t *arch_count,
                                                      TiArch *archs);

// Function `ti_get_last_error` (1.4.0)
//
// Gets the last error raised by Taichi C-API invocations. Returns the
// semantical error code.
TI_DLL_EXPORT TiError TI_API_CALL ti_get_last_error(
    // Size of textual error message in `function.get_last_error.message`
    uint64_t *message_size,
    // Text buffer for the textual error message. Ignored when `message_size` is
    // 0.
    char *message);

// Function `ti_set_last_error` (1.4.0)
//
// Sets the provided error as the last error raised by Taichi C-API invocations.
// It can be useful in extended validation procedures in Taichi C-API wrappers
// and helper libraries.
TI_DLL_EXPORT void TI_API_CALL ti_set_last_error(
    // Semantical error code.
    TiError error,
    // A null-terminated string of the textual error message or `nullptr` for
    // empty error message.
    const char *message);

// Function `ti_create_runtime` (1.4.0)
//
// Creates a Taichi Runtime with the specified [`TiArch`](#enumeration-tiarch).
TI_DLL_EXPORT TiRuntime TI_API_CALL ti_create_runtime(
    // Arch of Taichi Runtime.
    TiArch arch,
    // The device index within the requested arch. Vulkan also accepts
    // `UINT32_MAX` to apply the runtime's automatic adapter selection.
    uint32_t device_index);

// Function `ti_destroy_runtime` (1.4.0)
//
// Destroys a Taichi Runtime.
TI_DLL_EXPORT void TI_API_CALL ti_destroy_runtime(TiRuntime runtime);

// Function `ti_set_runtime_capabilities_ext` (1.4.0)
//
// Force override the list of available capabilities in the runtime instance.
TI_DLL_EXPORT void TI_API_CALL
ti_set_runtime_capabilities_ext(TiRuntime runtime,
                                uint32_t capability_count,
                                const TiCapabilityLevelInfo *capabilities);

// Function `ti_get_runtime_capabilities` (1.4.0)
//
// Gets all capabilities available on the runtime instance.
TI_DLL_EXPORT void TI_API_CALL
ti_get_runtime_capabilities(TiRuntime runtime,
                            // The total number of capabilities available.
                            uint32_t *capability_count,
                            // Returned capabilities.
                            TiCapabilityLevelInfo *capabilities);

// Reads the shared runtime fault domain without backend calls or waits. The
// schema-version-1 JSON contains state, first_fatal_faults, rejected_submissions
// and the immutable first_fault record (or null). *size receives the required
// byte count including the terminator. If json is null or its input capacity is
// insufficient, no bytes are written; callers may retry with the reported size.
TI_DLL_EXPORT void TI_API_CALL
ti_get_runtime_fault_snapshot_ext(TiRuntime runtime, uint64_t *size, char *json);

// Function `ti_allocate_memory` (1.4.0)
//
// Allocates a contiguous device memory with provided parameters.
TI_DLL_EXPORT TiMemory TI_API_CALL
ti_allocate_memory(TiRuntime runtime,
                   const TiMemoryAllocateInfo *allocate_info);

// Experimental component resource contract (schema version 1), CPU/CUDA/Vulkan.
// Reconstructs a simple dense SNode root using the backend's normal layout
// compiler, and allocates zero-initialized instance storage. No numerical DSL
// compilation or fixed module root binding is involved. Free the group with
// ti_free_memory after use; this drains and revokes all its member views.
TI_DLL_EXPORT TiMemory TI_API_CALL ti_create_dense_snode_group_ext(
    TiRuntime runtime, const char *schema_json, const char *dimensions_json);
// Copies the immutable compiled layout projection, including terminating NUL.
// A NULL output queries required size; undersized buffers are rejected.
TI_DLL_EXPORT void TI_API_CALL ti_get_dense_snode_group_layout_ext(
    TiRuntime runtime, TiMemory group, uint64_t *size, char *json);
// paths_json is an ordered list of root-relative scalar-place child paths.
// It may also be {"paths": [...], "scalar_axes": true}, which retains those
// same members and promotes element axes to runtime scalar index axes.
// {"schema_nodes": [recipe_node, ...], "scalar_axes": false/true} selects
// stable recipe places; the native instance expands their tensor components.
// Compact or positive uniform-record members; aliases share the group lifetime.
// Strided member memory must be accessed with the logical ndarray transfers.
// Each returned memory handle must be freed, including after group retirement.
TI_DLL_EXPORT void TI_API_CALL ti_get_dense_snode_group_member_ext(
    TiRuntime runtime, TiMemory group, const char *paths_json,
    TiDataType dtype, const TiNdShape *element_shape, TiNdArray *array);

// Logical packed Host IO for primitive/tensor ndarrays. Registered record strides
// remain authoritative; neighboring members are neither read nor overwritten.
// Both calls wait for preceding work and require exactly the logical byte size.
// Vulkan strided regions require four-byte aligned offsets, strides and widths.
TI_DLL_EXPORT void TI_API_CALL ti_copy_ndarray_from_host_ext(
    TiRuntime runtime, const TiNdArray *array, const void *source, uint64_t size);
TI_DLL_EXPORT void TI_API_CALL ti_copy_ndarray_to_host_ext(
    TiRuntime runtime, void *target, const TiNdArray *array, uint64_t size);

// Synchronous packed CUDA transfers, in array order. Each host buffer
// must cover exactly its array's logical bytes and remain valid for the call.
// TI_FALSE with no error means no transfer was attempted (unsupported
// backend, empty or strided array). Check the error before falling back:
// a failed device transfer can leave a partially written destination.
TI_DLL_EXPORT TiBool TI_API_CALL ti_try_copy_ndarrays_from_host_ext(
    TiRuntime runtime, uint32_t count, const TiNdArray *arrays,
    const void **sources, const uint64_t *sizes);
TI_DLL_EXPORT TiBool TI_API_CALL ti_try_copy_ndarrays_to_host_ext(
    TiRuntime runtime, uint32_t count, const TiNdArray *arrays,
    void **targets, const uint64_t *sizes);

// Transfer one complete scalar/tensor element at an in-bounds logical index.
// Registered layout and ownership remain authoritative. No neighboring element
// is read or written; size must equal the element byte size. Both calls wait for
// preceding work, like the full-array Host transfers above.
TI_DLL_EXPORT void TI_API_CALL ti_copy_ndarray_element_from_host_ext(
    TiRuntime runtime, const TiNdArray *array, const TiNdShape *index,
    const void *source, uint64_t size);
TI_DLL_EXPORT void TI_API_CALL ti_copy_ndarray_element_to_host_ext(
    TiRuntime runtime, void *target, const TiNdArray *array,
    const TiNdShape *index, uint64_t size);

// Function `ti_free_memory` (1.4.0)
//
// Frees a memory allocation.
TI_DLL_EXPORT void TI_API_CALL ti_free_memory(TiRuntime runtime,
                                              TiMemory memory);

// Function `ti_map_memory` (1.4.0)
//
// Maps a device memory to a host-addressable space. You *must* ensure that the
// device is not being used by any device command before the mapping.
TI_DLL_EXPORT void *TI_API_CALL ti_map_memory(TiRuntime runtime,
                                              TiMemory memory);

// Function `ti_unmap_memory` (1.4.0)
//
// Unmaps a device memory and makes any host-side changes about the memory
// visible to the device. You *must* ensure that there is no further access to
// the previously mapped host-addressable space.
TI_DLL_EXPORT void TI_API_CALL ti_unmap_memory(TiRuntime runtime,
                                               TiMemory memory);

// Function `ti_allocate_image` (1.4.0)
//
// Allocates a device image with provided parameters.
TI_DLL_EXPORT TiImage TI_API_CALL
ti_allocate_image(TiRuntime runtime, const TiImageAllocateInfo *allocate_info);

// Function `ti_free_image` (1.4.0)
//
// Frees an image allocation.
TI_DLL_EXPORT void TI_API_CALL ti_free_image(TiRuntime runtime, TiImage image);

// Function `ti_create_sampler`
TI_DLL_EXPORT TiSampler TI_API_CALL
ti_create_sampler(TiRuntime runtime, const TiSamplerCreateInfo *create_info);

// Function `ti_destroy_sampler`
TI_DLL_EXPORT void TI_API_CALL ti_destroy_sampler(TiRuntime runtime,
                                                  TiSampler sampler);

// Function `ti_copy_memory_device_to_device` (Device Command) (1.4.0)
//
// Copies the data in a contiguous subsection of the device memory to another
// subsection. The two subsections *must not* overlap.
TI_DLL_EXPORT void TI_API_CALL
ti_copy_memory_device_to_device(TiRuntime runtime,
                                const TiMemorySlice *dst_memory,
                                const TiMemorySlice *src_memory);

// Forge 0.7.0: synchronous transfers between host and device memory.
// Nonempty transfers wait for prior work on this runtime and complete before
// returning. The device allocation need not be host-mappable. The host pointer
// must address at least slice.size bytes and must not alias the device slice.
// A zero-size slice is a validated no-op and permits a null host pointer.
// External producers must complete their work before calling these functions.
TI_DLL_EXPORT void TI_API_CALL
ti_copy_memory_from_host_ext(TiRuntime runtime,
                             const TiMemorySlice *dst_memory,
                             const void *src);
TI_DLL_EXPORT void TI_API_CALL
ti_copy_memory_to_host_ext(TiRuntime runtime,
                           void *dst,
                           const TiMemorySlice *src_memory);

// Function `ti_copy_image_device_to_device` (Device Command)
//
// Copies the image data in a contiguous subsection of the device image to
// another subsection. The two subsections *must not* overlap.
TI_DLL_EXPORT void TI_API_CALL
ti_copy_image_device_to_device(TiRuntime runtime,
                               const TiImageSlice *dst_image,
                               const TiImageSlice *src_image);

// Function `ti_track_image_ext` (1.4.0)
//
// Tracks the device image with the provided image layout. Because Taichi tracks
// image layouts internally, it is *only* useful to inform Taichi that the image
// is transitioned to a new layout by external procedures.
TI_DLL_EXPORT void TI_API_CALL ti_track_image_ext(TiRuntime runtime,
                                                  TiImage image,
                                                  TiImageLayout layout);

// Function `ti_transition_image` (Device Command) (1.4.0)
//
// Transitions the image to the provided image layout. Because Taichi tracks
// image layouts internally, it is *only* useful to enforce an image layout for
// external procedures to use.
TI_DLL_EXPORT void TI_API_CALL ti_transition_image(TiRuntime runtime,
                                                   TiImage image,
                                                   TiImageLayout layout);

// Function `ti_launch_kernel` (Device Command) (1.4.0)
//
// Launches a Taichi kernel with the provided arguments. The arguments *must*
// have the same count and types in the same order as in the source code.
TI_DLL_EXPORT void TI_API_CALL ti_launch_kernel(TiRuntime runtime,
                                                TiKernel kernel,
                                                uint32_t arg_count,
                                                const TiArgument *args);

// Function `ti_launch_compute_graph` (Device Command) (1.4.0)
//
// Launches a Taichi compute graph with provided named arguments. The named
// arguments *must* have the same count, names, and types as in the source code.
TI_DLL_EXPORT void TI_API_CALL
ti_launch_compute_graph(TiRuntime runtime,
                        TiComputeGraph compute_graph,
                        uint32_t arg_count,
                        const TiNamedArgument *args);

// Forge 0.7.0: explicit ndarray adjoints for kernels exported with needs_grad.
// Every needs_grad argument requires a binding, including forward kernels.
// Gradients are neither cleared nor seeded automatically. Binding validation
// precedes submission; this does not add automatic Tape orchestration.
TI_DLL_EXPORT void TI_API_CALL ti_launch_kernel_with_gradients_ext(
    TiRuntime runtime, TiKernel kernel, uint32_t arg_count,
    const TiArgument *args, uint32_t gradient_count,
    const TiNdArrayGradientBinding *gradients);

// All Graph gradient bindings are validated before the first dispatch.
TI_DLL_EXPORT void TI_API_CALL ti_launch_compute_graph_with_gradients_ext(
    TiRuntime runtime, TiComputeGraph compute_graph, uint32_t arg_count,
    const TiNamedArgument *args, uint32_t gradient_count,
    const TiNamedNdArrayGradientBinding *gradients);

TI_DLL_EXPORT TiNdArrayLayout TI_API_CALL ti_get_kernel_ndarray_layout_ext(
    TiRuntime runtime, TiKernel kernel, uint32_t argument_index);
// A named layout requires no kernel or Graph entry. The returned handle shares
// the same module owner and type cache as argument-derived layouts.
TI_DLL_EXPORT TiNdArrayLayout TI_API_CALL ti_get_aot_module_ndarray_layout_ext(
    TiRuntime runtime, TiAotModule module, const char *name);
TI_DLL_EXPORT TiNdArrayLayout TI_API_CALL ti_get_compute_graph_ndarray_layout_ext(
    TiRuntime runtime, TiComputeGraph graph, const char *name);
TI_DLL_EXPORT void TI_API_CALL ti_get_ndarray_layout_info_ext(
    TiRuntime runtime, TiNdArrayLayout layout, TiNdArrayLayoutInfo *info);
TI_DLL_EXPORT void TI_API_CALL ti_get_ndarray_layout_member_ext(
    TiRuntime runtime, TiNdArrayLayout layout, uint32_t index,
    TiNdArrayLayoutMember *member);

// Cold reflection of the compiled return buffer. layout_json is an immutable
// schema-1 value tree (results, scalar/tensor leaves and named structures), with
// byte offsets and scalar slot sizes from the target compiler's layout. Copy
// the JSON before destroying the owning module. No device work is submitted.
typedef struct TiKernelReturnInfo {
  uint64_t buffer_size;
  const char *layout_json;
} TiKernelReturnInfo;
TI_DLL_EXPORT void TI_API_CALL ti_get_kernel_return_info_ext(
    TiRuntime runtime, TiKernel kernel, TiKernelReturnInfo *info);

// Cold reflection for exported pure value arguments. schema-1 layout_json
// contains argument_count and a values array: index, buffer_size and value
// tree. Leaf offsets are relative to that argument's payload; an optional
// component_offsets array describes noncontiguous tensor slots. The tree
// preserves logical shape and named structure members. Copy the JSON before
// destroying the module. Scalar and resource arguments use their existing ABI.
typedef struct TiKernelArgumentInfo {
  uint32_t argument_count;
  const char *layout_json;
} TiKernelArgumentInfo;
TI_DLL_EXPORT void TI_API_CALL ti_get_kernel_argument_info_ext(
    TiRuntime runtime, TiKernel kernel, TiKernelArgumentInfo *info);

// Cold reflection of one logical ArgPack argument. The schema-1 tree contains
// member origins and compiled pure-value layouts. Member paths below are
// relative to this logical root. Copy the JSON before destroying the module.
typedef struct TiKernelArgPackInfo {
  const char *layout_json;
} TiKernelArgPackInfo;
TI_DLL_EXPORT void TI_API_CALL ti_get_kernel_argpack_info_ext(
    TiRuntime runtime, TiKernel kernel, uint32_t logical_argument,
    TiKernelArgPackInfo *info);

// Resolve a named Graph pack to an existing compiled contract. The returned
// kernel belongs to the module; use the ordinary ArgPack factory below. Every
// Graph dispatch validates the supplied pack before any work is submitted.
TI_DLL_EXPORT TiKernel TI_API_CALL ti_get_compute_graph_argpack_kernel_ext(
    TiRuntime runtime, TiComputeGraph graph, const char *name,
    uint32_t *logical_argument);

// Resolve a named Graph value to its compiled kernel ABI. Use the returned
// logical index and ti_get_kernel_argument_info_ext to encode the immutable
// TI_ARGUMENT_TYPE_VALUE_EXT payload. The kernel belongs to the module.
TI_DLL_EXPORT TiKernel TI_API_CALL ti_get_compute_graph_value_kernel_ext(
    TiRuntime runtime, TiComputeGraph graph, const char *name,
    uint32_t *logical_argument);

// Supply exactly the value/resource leaves, excluding nested-pack nodes.
// Values use TI_ARGUMENT_TYPE_VALUE_EXT with the queried compiled payload size;
// resources use NDARRAY or NATIVE_RESOURCE_EXT. Layout and gradient descriptors
// follow the existing ndarray contract. The factory copies all host data and
// tracks resource dependencies; changing values requires creating a new pack.
typedef struct TiArgPackMember {
  uint32_t path_count;
  const uint32_t *path;
  TiArgument argument;
  uint32_t layout_version;
  TiNdArrayLayout layout;
  const TiNdArray *gradient;
} TiArgPackMember;
TI_DLL_EXPORT TiNativeResource TI_API_CALL ti_create_kernel_argpack_ext(
    TiRuntime runtime, TiKernel kernel, uint32_t logical_argument,
    uint32_t member_count, const TiArgPackMember *members);

// All bindings, including every dispatch of a Graph, are validated before
// submission. Memory, layouts, kernels and Graphs must belong to this runtime.
// Descriptors are read during this call; device storage must remain alive until
// completion. Module destruction retires its layout and callable handles.
// With ArgPacks created above, pass logical root arguments and root ndarray
// bindings: the common binder expands lifted resource members before validation.
// Closing a member resource invalidates the pack and dependent preparations.
TI_DLL_EXPORT void TI_API_CALL ti_launch_kernel_with_bindings_ext(
    TiRuntime runtime, TiKernel kernel, uint32_t arg_count,
    const TiArgument *args, uint32_t binding_count,
    const TiNdArrayBinding *bindings);
// Copy ordinary kernel returns to caller-owned host storage. result_size must
// equal the queried buffer_size; validation precedes submission. A nonempty
// return buffer requires completion before returning, including when the older
// void launch API discards it. Void kernels retain their asynchronous behavior.
// On failure, result_data is not modified. This does not enable prepared returns.
TI_DLL_EXPORT void TI_API_CALL ti_launch_kernel_with_result_ext(
    TiRuntime runtime, TiKernel kernel, uint32_t arg_count,
    const TiArgument *args, uint32_t binding_count,
    const TiNdArrayBinding *bindings, uint64_t result_size, void *result_data);
// Submit current CPU/CUDA bitcode argument values using the same specialization as
// ti_prepare_kernel_specialized_ext, without constructing a fixed execution.
// Binding validation, asynchronous void launches and host return completion
// follow ti_launch_kernel_with_result_ext. Only constant_args and descriptor
// facts specialize code; other scalar/tensor values remain live on each call.
TI_DLL_EXPORT void TI_API_CALL ti_launch_kernel_specialized_ext(
    TiRuntime runtime, TiKernel kernel, uint32_t arg_count,
    const TiArgument *args, uint32_t binding_count,
    const TiNdArrayBinding *bindings, uint32_t constant_count,
    const uint32_t *constant_args, uint64_t result_size, void *result_data);
TI_DLL_EXPORT void TI_API_CALL ti_launch_compute_graph_with_bindings_ext(
    TiRuntime runtime, TiComputeGraph graph, uint32_t arg_count,
    const TiNamedArgument *args, uint32_t binding_count,
    const TiNamedNdArrayBinding *bindings);

// Prepare without running mathematical work. Descriptors are copied during
// preparation. Scalar values, shapes and storage identities are immutable;
// storage contents may change between launches. No silent fallback occurs.
// This initial route supports ordinary no-return CPU/CUDA/Vulkan kernel
// batches with ndarray/explicit gradient bindings; GPU sparse topology tasks,
// textures and ArgPacks are not admitted by this extension yet.
TI_DLL_EXPORT TiPreparedExecution TI_API_CALL
ti_prepare_kernel_ext(TiRuntime runtime,
                      TiKernel kernel,
                      uint32_t arg_count,
                      const TiArgument *args,
                      uint32_t binding_count,
                      const TiNdArrayBinding *bindings);
// Experimental CPU/CUDA bitcode and Vulkan 1.3 SPIR-V specialization for
// immutable preparations.
// Folds ndarray descriptors and selected integer scalar arguments, never array
// addresses/contents. Reuses code within the module; may incur backend compilation.
TI_DLL_EXPORT TiPreparedExecution TI_API_CALL
ti_prepare_kernel_specialized_ext(TiRuntime runtime, TiKernel kernel,
                                  uint32_t arg_count, const TiArgument *args,
                                  uint32_t binding_count, const TiNdArrayBinding *bindings,
                                  uint32_t constant_count, const uint32_t *constant_args);
TI_DLL_EXPORT TiPreparedExecution TI_API_CALL
ti_prepare_compute_graph_ext(TiRuntime runtime,
                             TiComputeGraph graph,
                             uint32_t arg_count,
                             const TiNamedArgument *args,
                             uint32_t binding_count,
                             const TiNamedNdArrayBinding *bindings);
typedef enum TiNativeOperationCapabilityFlagBitsExt {
  TI_NATIVE_OPERATION_CAPABILITY_CPU_BIT_EXT = 1,
  TI_NATIVE_OPERATION_CAPABILITY_CUDA_CAPTURE_BIT_EXT = 2,
  TI_NATIVE_OPERATION_CAPABILITY_VULKAN_INLINE_BIT_EXT = 4,
  TI_NATIVE_OPERATION_CAPABILITY_CUDA_SYNCHRONOUS_BIT_EXT = 8,
  // Host invocation ordered on the runtime stream, without context fences.
  TI_NATIVE_OPERATION_CAPABILITY_CUDA_ORDERED_BIT_EXT = 16,
} TiNativeOperationCapabilityFlagBitsExt;

// Configure a provider location for subsequent probes/preparations on this
// runtime only. Copies strings without loading code. Existing prepared objects
// retain their original provider leases. A null adapter_path removes the entry;
// a null/empty library_path selects the adapter's platform-default vendor
// search. Use absolute paths for deterministic deployment. Vendor ABI identity
// remains defined by the registered operation, not by this location
// configuration.
TI_DLL_EXPORT void TI_API_CALL
ti_configure_native_provider_ext(TiRuntime runtime,
                                 const char *provider,
                                 const char *adapter_path,
                                 const char *library_path);

// Configure an auxiliary library used by a registered native factory. Does
// not load code or change process search paths. Null path removes the entry.
// Existing prepared objects retain their original library leases. Symbol and
// version requirements belong to the consuming factory; use absolute paths.
TI_DLL_EXPORT void TI_API_CALL
ti_configure_native_library_ext(TiRuntime runtime,
                                const char *name,
                                const char *path);

typedef enum TiExecutionControlCapabilityFlagBitsExt {
  TI_EXECUTION_CONTROL_CAPABILITY_CPU_EXACT_WHILE_BIT_EXT = 1 << 0,
  TI_EXECUTION_CONTROL_CAPABILITY_CUDA_CONDITIONAL_WHILE_BIT_EXT = 1 << 1,
  TI_EXECUTION_CONTROL_CAPABILITY_VULKAN_MASKED_WHILE_BIT_EXT = 1 << 2,
  // One compact iteration, including its trailing condition dispatches.
  TI_EXECUTION_CONTROL_CAPABILITY_VULKAN_SINGLE_COMPACT_256_BIT_EXT = 1 << 3,
  // Ordinary-queue scalar replay, independent of execution-domain features.
  TI_EXECUTION_CONTROL_CAPABILITY_ORDINARY_PARAMETERS_F32_BIT_EXT = 1 << 4,
  TI_EXECUTION_CONTROL_CAPABILITY_ORDINARY_PARAMETERS_F64_BIT_EXT = 1 << 5,
  TI_EXECUTION_CONTROL_CAPABILITY_FLAG_BITS_MAX_ENUM_EXT = 0x7fffffff,
} TiExecutionControlCapabilityFlagBitsExt;

// Cold availability of flat kernel while routes and ordinary floating
// parameter updates on this runtime and device.
// Does not allocate control arrays, compile, capture, or launch work. This is
// not admission of arbitrary nested/provider graphs; preparation still checks
// concrete operands, layouts, backend limits and capture legality.
TI_DLL_EXPORT TiFlags TI_API_CALL
ti_get_execution_control_capabilities_ext(TiRuntime runtime);

// Query the compiled factory for an exact operation kind/version and this
// runtime's backend, without loading code or allocating operation resources.
// Returns zero for an unregistered kind, version or backend. A nonzero result
// describes composition support, not admission of every dtype/layout/device;
// preparation still validates concrete descriptors and device requirements.
TI_DLL_EXPORT TiFlags TI_API_CALL
ti_get_native_operation_capabilities_ext(TiRuntime runtime,
                                         const char *kind,
                                         uint32_t version);

// Same cold lookup for resource factories. Operation/resource kinds remain
// separate; this does not load dependencies or allocate the described resource.
TI_DLL_EXPORT TiFlags TI_API_CALL
ti_get_native_resource_capabilities_ext(TiRuntime runtime,
                                        const char *kind,
                                        uint32_t version);

typedef struct TiNativeOperationAvailabilityExt {
  TiFlags capabilities;
  TiBool available;
  // Provider-specific numeric library version; zero for built-ins/unavailable.
  uint32_t library_version;
} TiNativeOperationAvailabilityExt;

// Explicit cold dependency probe. May load a vendor library but does not create
// provider plans or operation storage. Missing optional providers return false;
// an unknown operation/backend also has zero capabilities. Concrete descriptors
// and deployment device compatibility are still checked during preparation.
TI_DLL_EXPORT void TI_API_CALL
ti_probe_native_operation_ext(TiRuntime runtime,
                              const char *kind,
                              uint32_t version,
                              TiNativeOperationAvailabilityExt *availability);

// Explicit resource-factory dependency probe, with the same availability
// representation and no resource allocation. May load configured libraries.
TI_DLL_EXPORT void TI_API_CALL
ti_probe_native_resource_ext(TiRuntime runtime,
                             const char *kind,
                             uint32_t version,
                             TiNativeOperationAvailabilityExt *availability);

// Cold, empty fixed-tree state for one loaded CPU/CUDA/Vulkan AOT module. The handle uses
// native-resource retirement and retains the exact loaded code owner. It does
// not copy live values or activation. Allocate before borrowing sparse views.
TI_DLL_EXPORT TiNativeResource TI_API_CALL
ti_create_aot_snode_instance_ext(TiRuntime runtime, TiAotModule module);
// Bind native activation storage dimensions to an independent instance of a
// unified module. The parent and instance share immutable numerical units.
TI_DLL_EXPORT TiAotModule TI_API_CALL
ti_bind_unified_snode_module_ext(TiRuntime runtime, TiAotModule module,
                                 uint64_t description_size, const char *description);
// Select only compiler-recorded tree dependencies of this ExecutionPlan,
// including initialization and every control region. No numerical code runs.
TI_DLL_EXPORT TiNativeResource TI_API_CALL
ti_create_aot_snode_instance_for_plan_ext(
    TiRuntime runtime, TiAotModule module, uint64_t description_size,
    const char *description);
// Cold layout query for the same compiled closure, without cloning state.
TI_DLL_EXPORT void TI_API_CALL
ti_get_aot_snode_plan_layouts_ext(
    TiRuntime runtime, TiAotModule module, uint64_t description_size,
    const char *description, uint64_t *size, char *json);
// JSON array of code/state tree IDs, plus LLVM tree generations. GFX IDs are
// diagnostic mappings; native-resource epochs own the instance lifetime.
// These observations are not consumer-supplied rebinding descriptors.
TI_DLL_EXPORT void TI_API_CALL
ti_get_aot_snode_instance_info_ext(TiRuntime runtime, TiNativeResource instance,
                                  uint64_t *size, char *json);

// Default-domain CPU/Vulkan preparation with instance-owned tree state.
// Independent-domain entries are declared in taichi_cuda.h / taichi_vulkan.h.
TI_DLL_EXPORT TiPreparedExecution TI_API_CALL
ti_prepare_execution_plan_snode_instance_ext(
    TiRuntime runtime, TiAotModule module, uint64_t description_size,
    const char *description, uint32_t arg_count, const TiNamedArgument *args,
    uint32_t binding_count, const TiNamedNdArrayBinding *bindings,
    TiNativeResource snode_instance);

// Version 1 persistent execution description: ordered loaded kernels, native
// buffer copy/fill32, sort, compact and fft_c2c_f32. JSON is consumed only
// during preparation. Named slots refer to supplied arguments; memory
// operations use primitive or tensor ndarray storage. All descriptors/ranges
// are checked before recording, and the result shares the ownership and replay
// contract above. No provider, control-region or live callback is silently
// substituted for an unknown kind.
TI_DLL_EXPORT TiPreparedExecution TI_API_CALL
ti_prepare_execution_plan_ext(TiRuntime runtime,
                              TiAotModule module,
                              uint64_t description_size,
                              const char *description,
                              uint32_t arg_count,
                              const TiNamedArgument *args,
                              uint32_t binding_count,
                              const TiNamedNdArrayBinding *bindings);
// Publish another immutable binding of a selected CUDA binding-frame plan.
// Shares one executable, private state and one-time initialization. The source
// must be live; closing it afterwards does not close its siblings. Native
// resource inputs remain fixed. Replay inputs are rebound at this cold
// boundary.
TI_DLL_EXPORT TiPreparedExecution TI_API_CALL
ti_prepare_execution_binding_ext(TiRuntime runtime,
                                 TiPreparedExecution source,
                                 uint32_t arg_count,
                                 const TiNamedArgument *args,
                                 uint32_t binding_count,
                                 const TiNamedNdArrayBinding *bindings);
TI_DLL_EXPORT void TI_API_CALL
ti_get_prepared_binding_family_info_ext(TiRuntime runtime,
                                        TiPreparedExecution execution,
                                        TiPreparedBindingFamilyInfo *info);
TI_DLL_EXPORT void TI_API_CALL
ti_launch_prepared_ext(TiRuntime runtime, TiPreparedExecution execution);
// Explicitly wait and copy the latest result of a direct prepared kernel.
// Requires a successful submission, a live binding and exactly the reflected
// compiled size. Replays overwrite this frame; tickets do not snapshot values.
// Graph/plan preparations and void kernels do not expose a return value.
TI_DLL_EXPORT void TI_API_CALL
ti_read_prepared_kernel_result_ext(TiRuntime runtime,
                                   TiPreparedExecution execution,
                                   uint64_t result_size,
                                   void *result_data);
// Submit the same prepared execution and record a CPU/CUDA/Vulkan completion
// atomically with respect to this runtime's submissions. No result snapshot or
// workspace lease is implied. Destroy tickets explicitly, including completed
// ones. Destroying a pending ticket does not wait or retire its execution.
TI_DLL_EXPORT TiSubmissionTicket TI_API_CALL
ti_submit_prepared_ext(TiRuntime runtime, TiPreparedExecution execution);
// Ordinary-queue live scalar frames share prepared code. CUDA try-submit
// returns false while a prior replay uses its staging frame. Vulkan records
// live values on the same ordered queue as the prepared compute work.
// Replay-only i32/u32/i64/u64/f32/f64 values use their compiled bit patterns,
// with zero upper bits for 32-bit values. Query ordinary floating support via
// ti_get_execution_control_capabilities_ext before selecting a new route.
TI_DLL_EXPORT TiPreparedExecution TI_API_CALL
ti_prepare_execution_plan_parameters_ext(
    TiRuntime runtime, TiAotModule module, uint64_t description_size,
    const char *description, uint32_t arg_count, const TiNamedArgument *args,
    uint32_t binding_count, const TiNamedNdArrayBinding *bindings,
    uint32_t parameter_count, const char *const *parameter_names);
TI_DLL_EXPORT TiBool TI_API_CALL
ti_try_submit_prepared_ordinary_parameters_ext(
    TiRuntime runtime, TiPreparedExecution execution, uint32_t parameter_count,
    const uint64_t *parameters, TiSubmissionTicket *ticket);
// Enqueue live scalar arguments and a flat Vulkan compute Graph on the ordinary queue.
TI_DLL_EXPORT void TI_API_CALL
ti_launch_prepared_vulkan_parameters_ext(
    TiRuntime runtime, TiPreparedExecution execution, uint32_t parameter_count,
    const uint64_t *parameters);
// Replay live scalar arguments on CPU (synchronous) or the ordinary Vulkan queue.
TI_DLL_EXPORT void TI_API_CALL
ti_launch_prepared_ordinary_parameters_ext(
    TiRuntime runtime, TiPreparedExecution execution, uint32_t parameter_count,
    const uint64_t *parameters);
// Wait only this frame's previous use, without holding the submission lock.
TI_DLL_EXPORT void TI_API_CALL
ti_wait_prepared_parameter_frame_ext(TiRuntime runtime, TiPreparedExecution execution);
// Ticket query/wait needs no live runtime handle. Owner retirement completes or
// invalidates pending records before backend destruction. Waits do not hold the
// runtime submission lock; errors remain sticky on each completion.
TI_DLL_EXPORT TiBool TI_API_CALL
ti_query_submission_ext(TiSubmissionTicket ticket);
TI_DLL_EXPORT void TI_API_CALL
ti_wait_submission_ext(TiSubmissionTicket ticket);
TI_DLL_EXPORT void TI_API_CALL
ti_destroy_submission_ext(TiSubmissionTicket ticket);
// Execute optional one-time initialization and wait for its completion.
// Idempotent after success. The first launch also initializes if needed.
TI_DLL_EXPORT void TI_API_CALL
ti_initialize_prepared_ext(TiRuntime runtime, TiPreparedExecution execution);
TI_DLL_EXPORT void TI_API_CALL
ti_get_prepared_execution_info_ext(TiRuntime runtime,
                                   TiPreparedExecution execution,
                                   TiPreparedExecutionInfo *info);
// Known scratch allocation bytes owned by this prepared execution. Excludes
// borrowed arrays, code, descriptors and driver-internal recording metadata.
TI_DLL_EXPORT uint64_t TI_API_CALL
ti_get_prepared_execution_workspace_bytes_ext(TiRuntime runtime,
                                              TiPreparedExecution execution);
// Requested bytes for private arrays reconstructed from execution resources.
// Empty arrays reserve one byte. Excludes algorithm scratch and allocator or
// driver overhead. Arrays are released after dependent recordings retire.
TI_DLL_EXPORT uint64_t TI_API_CALL
ti_get_prepared_execution_resource_bytes_ext(TiRuntime runtime,
                                             TiPreparedExecution execution);
// Known device payload of privately reconstructed native resources. Managed
// images report packed texel bytes, including mip levels. Excludes public or
// borrowed resources, algorithm scratch, host code and driver-private memory;
// zero is not a promise of zero residency for an opaque provider. Shared family
// payload appears in each sibling; do not sum it across siblings. Cached during
// preparation/retirement, with no backend query or replay scan.
// Returns all three memory counters under one owner lock. The legacy array
// and workspace getters retain their original contracts.
TI_DLL_EXPORT void TI_API_CALL
ti_get_prepared_execution_memory_info_ext(
    TiRuntime runtime,
    TiPreparedExecution execution,
    TiPreparedExecutionMemoryInfo *info);
// Completes submitted work before retirement. Destroy invalidated executions
// too; automatic dependency invalidation does not consume the public handle.
TI_DLL_EXPORT void TI_API_CALL
ti_destroy_prepared_ext(TiRuntime runtime, TiPreparedExecution execution);

// Create a registered resource from the same portable native envelope used in
// execution plans. Args must exactly cover its symbolic input slots and contain
// ndarrays or live same-runtime native resources. No operation is executed.
// Factories may finish cold uploads. When non-null, retained_args points to
// arg_count uint32 values: 1 means retain that argument through resource close;
// 0 means construction has finished using it. Output is valid only on success.
TI_DLL_EXPORT TiNativeResource TI_API_CALL
ti_create_native_resource_ext(TiRuntime runtime,
                              uint64_t description_size,
                              const char *description,
                              uint32_t arg_count,
                              const TiNamedArgument *args,
                              uint32_t *retained_args);

// Copy immutable host bytes into a same-runtime native resource, with no device
// allocation or transfer. data may be null only when size is zero. The caller
// may release/change the source after return. Destroy via the common function.
TI_DLL_EXPORT TiNativeResource TI_API_CALL
ti_create_host_blob_ext(TiRuntime runtime, uint64_t size, const void *data);

// Retire dependent preparations/resources before releasing this owner. A
// resource invalidated by closing an input can still be destroyed once.
TI_DLL_EXPORT void TI_API_CALL
ti_destroy_native_resource_ext(TiRuntime runtime, TiNativeResource resource);

// Function `ti_flush` (1.4.0)
//
// Submits all previously invoked device commands to the offload device for
// execution.
TI_DLL_EXPORT void TI_API_CALL ti_flush(TiRuntime runtime);

// Function `ti_wait` (1.4.0)
//
// Waits until all previously invoked device commands are executed. Any invoked
// command that has not been submitted is submitted first.
TI_DLL_EXPORT void TI_API_CALL ti_wait(TiRuntime runtime);

// Function `ti_load_aot_module` (1.4.0)
//
// Loads a pre-compiled AOT module from the file system.
// Returns [`TI_NULL_HANDLE`](#definition-ti_null_handle) if the runtime fails
// to load the AOT module from the specified path.
TI_DLL_EXPORT TiAotModule TI_API_CALL
ti_load_aot_module(TiRuntime runtime, const char *module_path);

// Function `ti_create_aot_module` (1.4.0)
//
// Creates a pre-compiled AOT module from TCM data.
// Returns [`TI_NULL_HANDLE`](#definition-ti_null_handle) if the runtime fails
// to create the AOT module from TCM data.
TI_DLL_EXPORT TiAotModule TI_API_CALL ti_create_aot_module(TiRuntime runtime,
                                                           const void *tcm,
                                                           uint64_t size);

// Function `ti_destroy_aot_module` (1.4.0)
//
// Destroys a loaded AOT module and releases all related resources.
TI_DLL_EXPORT void TI_API_CALL ti_destroy_aot_module(TiAotModule aot_module);

// Function `ti_get_aot_module_kernel` (1.4.0)
//
// Retrieves a pre-compiled Taichi kernel from the AOT module.
// Returns [`TI_NULL_HANDLE`](#definition-ti_null_handle) if the module does not
// have a kernel of the specified name.
TI_DLL_EXPORT TiKernel TI_API_CALL
ti_get_aot_module_kernel(TiAotModule aot_module, const char *name);

// Function `ti_get_aot_module_compute_graph` (1.4.0)
//
// Retrieves a pre-compiled compute graph from the AOT module.
// Returns [`TI_NULL_HANDLE`](#definition-ti_null_handle) if the module does not
// have a compute graph of the specified name.
TI_DLL_EXPORT TiComputeGraph TI_API_CALL
ti_get_aot_module_compute_graph(TiAotModule aot_module, const char *name);

// True publishes an owned exact completion. False with no error means full
// or an optional external ready gate is not ready;
// no work/dependency wait is queued and *completion is null. All dependencies
// must belong to the same runtime generation. Does not implicitly initialize.
// Releasing a domain-bound prepared handle retains its finite recording and
// dependency closure until domain close; explicit module/memory destruction is
// a cold boundary and closes each affected domain before freeing storage.
TI_DLL_EXPORT TiBool TI_API_CALL
ti_try_submit_prepared_ext(TiRuntime runtime,
                           TiPreparedExecution execution,
                           uint32_t dependency_count,
                           const TiCompletion *dependencies,
                           TiCompletion *completion);

// Ready-only variant: additionally returns false/no error if any validated
// completion dependency is still pending. It does not wait or enqueue partial
// dependencies. Completed dependencies retain the ordinary ownership checks.
TI_DLL_EXPORT TiBool TI_API_CALL
ti_try_submit_prepared_ready_ext(TiRuntime runtime,
                                 TiPreparedExecution execution,
                                 uint32_t dependency_count,
                                 const TiCompletion *dependencies,
                                 TiCompletion *completion);

// Values are copied before return; all declared parameters must be supplied.
// Each uint64 slot holds the scalar's raw low bits (two's complement for signed
// integers). i32/u32 require zero upper 32 bits; i64/u64 use all 64 bits.
// Busy consumes no sequence, device upload, dependency or external signal.
// Accepted completion covers both uploads and execution on the selected stream.
TI_DLL_EXPORT TiBool TI_API_CALL
ti_try_submit_prepared_parameters_ext(TiRuntime runtime,
                                      TiPreparedExecution execution,
                                      uint32_t dependency_count,
                                      const TiCompletion *dependencies,
                                      TiCompletion *completion,
                                      TiBool ready_only,
                                      uint32_t parameter_count,
                                      const uint64_t *parameters);

TI_DLL_EXPORT TiBool TI_API_CALL
ti_try_submit_prepared_sampled_ext(TiRuntime runtime,
                                   TiPreparedExecution execution,
                                   uint32_t dependency_count,
                                   const TiCompletion *dependencies,
                                   TiCompletion *completion,
                                   TiBool ready_only,
                                   TiBool sample_gpu,
                                   uint32_t parameter_count,
                                   const uint64_t *parameters);

// After retiring a backend-specific instance handle, release the prepared
// owner's remaining dependency/storage edges. No global synchronization.
TI_DLL_EXPORT void TI_API_CALL
ti_finish_prepared_instance_retirement_ext(TiRuntime runtime,
                                           TiPreparedExecution execution);

// Enable device assertion polling at explicit waits and Host transfers.
// LLVM runtimes default to disabled; borrowed runtimes inherit Program.debug.
// This does not add assertions to release-compiled kernels. Driver failures,
// argument validation and resource lifetime checks are independent of this flag.
TI_DLL_EXPORT void TI_API_CALL
ti_set_runtime_debug_mode_ext(TiRuntime runtime, TiBool enabled);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus
