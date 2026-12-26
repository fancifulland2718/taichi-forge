// CUDA APIs newer than Taichi's minimum supported driver must stay optional.
// Capability checks gate every call site before invoking these wrappers.

PER_CUDA_OPTIONAL_FUNCTION(context_create_v4, cuCtxCreate_v4,
                           void **, const TaichiCudaContextCreateParams *,
                           unsigned int, int);
PER_CUDA_OPTIONAL_FUNCTION(context_destroy, cuCtxDestroy_v2, void *);
PER_CUDA_OPTIONAL_FUNCTION(context_pop_current, cuCtxPopCurrent_v2, void **);

PER_CUDA_OPTIONAL_FUNCTION(stream_query, cuStreamQuery, void *);

// Only managed mip chains require these symbols.
PER_CUDA_OPTIONAL_FUNCTION(mipmapped_array_create, cuMipmappedArrayCreate,
                           CUmipmappedArray *, const CUDA_ARRAY3D_DESCRIPTOR *,
                           unsigned int);
PER_CUDA_OPTIONAL_FUNCTION(mipmapped_array_get_level, cuMipmappedArrayGetLevel,
                           CUarray *, CUmipmappedArray, unsigned int);
PER_CUDA_OPTIONAL_FUNCTION(mipmapped_array_destroy, cuMipmappedArrayDestroy,
                           CUmipmappedArray);
// Extended samplers must honor the requested filter before publication.
PER_CUDA_OPTIONAL_FUNCTION(tex_object_get_texture_desc, cuTexObjectGetTextureDesc,
                           CUDA_TEXTURE_DESC *, CUtexObject);
// Needed only by relocatable PTX AOT, not by ordinary kernel launches.
PER_CUDA_OPTIONAL_FUNCTION(module_get_global,
                           cuModuleGetGlobal_v2,
                           void **,
                           std::size_t *,
                           void *,
                           const char *);

PER_CUDA_OPTIONAL_FUNCTION(mem_pool_create,
                           cuMemPoolCreate,
                           void **,
                           const TaichiCudaMemPoolProps *);
PER_CUDA_OPTIONAL_FUNCTION(mem_pool_destroy, cuMemPoolDestroy, void *);
PER_CUDA_OPTIONAL_FUNCTION(mem_pool_trim_to,
                           cuMemPoolTrimTo,
                           void *,
                           std::size_t);
PER_CUDA_OPTIONAL_FUNCTION(mem_pool_get_attribute,
                           cuMemPoolGetAttribute,
                           void *,
                           std::uint32_t,
                           void *);
PER_CUDA_OPTIONAL_FUNCTION(mem_alloc_from_pool_async,
                           cuMemAllocFromPoolAsync,
                           void **,
                           std::size_t,
                           void *,
                           void *);

PER_CUDA_OPTIONAL_FUNCTION(stream_begin_capture_to_graph,
                           cuStreamBeginCaptureToGraph,
                           void *,
                           CUgraph,
                           const void *,
                           const void *,
                           std::size_t,
                           CUstreamCaptureMode);
PER_CUDA_OPTIONAL_FUNCTION(graph_conditional_handle_create,
                           cuGraphConditionalHandleCreate,
                           std::uint64_t *,
                           CUgraph,
                           void *,
                           unsigned int,
                           unsigned int);
PER_CUDA_OPTIONAL_FUNCTION(graph_add_node,
                           cuGraphAddNode,
                           void **,
                           CUgraph,
                           const void *,
                           std::size_t,
                           const TaichiCudaGraphNodeParams *);
PER_CUDA_OPTIONAL_FUNCTION(launch_kernel_ex,
                           cuLaunchKernelEx,
                           const TaichiCudaLaunchConfig *,
                           void *,
                           void **,
                           void **);
PER_CUDA_OPTIONAL_FUNCTION(graph_upload, cuGraphUpload, CUgraphExec, void *);

// Keep the legacy entry-point ABI explicit: cuda.h maps current source names
// to newer layouts, but these unversioned driver exports remain available on
// older CUDA Graph drivers. A materializer must qualify availability once;
// loading these symbols does not enable a new replay policy by itself.
PER_CUDA_OPTIONAL_FUNCTION(graph_node_get_type,
                           cuGraphNodeGetType, void *, std::uint32_t *);
PER_CUDA_OPTIONAL_FUNCTION(stream_get_capture_info_v2,
                           cuStreamGetCaptureInfo_v2,
                           void *,
                           std::uint32_t *,
                           std::uint64_t *,
                           CUgraph *,
                           const void ***,
                           std::size_t *);
PER_CUDA_OPTIONAL_FUNCTION(graph_memcpy_node_get_params,
                           cuGraphMemcpyNodeGetParams,
                           void *,
                           CUDA_MEMCPY3D *);
PER_CUDA_OPTIONAL_FUNCTION(graph_memcpy_node_set_params,
                           cuGraphMemcpyNodeSetParams,
                           void *,
                           const CUDA_MEMCPY3D *);
PER_CUDA_OPTIONAL_FUNCTION(graph_kernel_node_get_params_v1,
                           cuGraphKernelNodeGetParams, void *,
                           TaichiCudaKernelNodeParamsV1 *);
PER_CUDA_OPTIONAL_FUNCTION(graph_exec_kernel_node_set_params_v1,
                           cuGraphExecKernelNodeSetParams, CUgraphExec, void *,
                           const TaichiCudaKernelNodeParamsV1 *);
PER_CUDA_OPTIONAL_FUNCTION(graph_exec_update_v1,
                           cuGraphExecUpdate, CUgraphExec, CUgraph, void **,
                           std::uint32_t *);
PER_CUDA_OPTIONAL_FUNCTION(surf_object_destroy, cuSurfObjectDestroy, CUsurfObject);
