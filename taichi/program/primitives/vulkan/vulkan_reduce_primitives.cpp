#include "taichi/program/primitives/vulkan/vulkan_primitive_support.h"

#if defined(TI_WITH_VULKAN)

namespace taichi::lang {
using namespace vulkan_primitive_detail;

namespace {
static const uint32_t kReduceI32SumPrivateSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_i32_sum_private.comp.spv.h"
    ;
static const uint32_t kReduceI32MinPrivateSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_i32_min_private.comp.spv.h"
    ;
static const uint32_t kReduceI32MaxPrivateSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_i32_max_private.comp.spv.h"
    ;
static const uint32_t kReduceI32SumFinalSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_i32_sum_final.comp.spv.h"
    ;
static const uint32_t kReduceI32MinFinalSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_i32_min_final.comp.spv.h"
    ;
static const uint32_t kReduceI32MaxFinalSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_i32_max_final.comp.spv.h"
    ;
static const uint32_t kReduceI32SumSingleSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_i32_sum_single.comp.spv.h"
    ;
static const uint32_t kReduceI32SumAtomicSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_i32_sum_atomic.comp.spv.h"
    ;
static const uint32_t kReduceI32MinSingleSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_i32_min_single.comp.spv.h"
    ;
static const uint32_t kReduceI32MaxSingleSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_i32_max_single.comp.spv.h"
    ;
static const uint32_t kReduceF32SumPrivateSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_f32_sum_private.comp.spv.h"
    ;
static const uint32_t kReduceF32MinPrivateSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_f32_min_private.comp.spv.h"
    ;
static const uint32_t kReduceF32MaxPrivateSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_f32_max_private.comp.spv.h"
    ;
static const uint32_t kReduceF32SumFinalSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_f32_sum_final.comp.spv.h"
    ;
static const uint32_t kReduceF32MinFinalSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_f32_min_final.comp.spv.h"
    ;
static const uint32_t kReduceF32MaxFinalSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_f32_max_final.comp.spv.h"
    ;
static const uint32_t kReduceF32SumSingleSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_f32_sum_single.comp.spv.h"
    ;
static const uint32_t kReduceF32MinSingleSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_f32_min_single.comp.spv.h"
    ;
static const uint32_t kReduceF32MaxSingleSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_f32_max_single.comp.spv.h"
    ;
static const uint32_t kReduceU32SumPrivateSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_u32_sum_private.comp.spv.h"
    ;
static const uint32_t kReduceU32MinPrivateSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_u32_min_private.comp.spv.h"
    ;
static const uint32_t kReduceU32MaxPrivateSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_u32_max_private.comp.spv.h"
    ;
static const uint32_t kReduceU32SumFinalSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_u32_sum_final.comp.spv.h"
    ;
static const uint32_t kReduceU32MinFinalSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_u32_min_final.comp.spv.h"
    ;
static const uint32_t kReduceU32MaxFinalSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_u32_max_final.comp.spv.h"
    ;
static const uint32_t kReduceU32SumSingleSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_u32_sum_single.comp.spv.h"
    ;
static const uint32_t kReduceU32MinSingleSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_u32_min_single.comp.spv.h"
    ;
static const uint32_t kReduceU32MaxSingleSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_u32_max_single.comp.spv.h"
    ;
static const uint32_t kReduceU64SumPrivateSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_u64_sum_private.comp.spv.h"
    ;
static const uint32_t kReduceU64MinPrivateSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_u64_min_private.comp.spv.h"
    ;
static const uint32_t kReduceU64MaxPrivateSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_u64_max_private.comp.spv.h"
    ;
static const uint32_t kReduceU64SumFinalSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_u64_sum_final.comp.spv.h"
    ;
static const uint32_t kReduceU64MinFinalSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_u64_min_final.comp.spv.h"
    ;
static const uint32_t kReduceU64MaxFinalSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_u64_max_final.comp.spv.h"
    ;
static const uint32_t kReduceU64SumSingleSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_u64_sum_single.comp.spv.h"
    ;
static const uint32_t kReduceU64MinSingleSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_u64_min_single.comp.spv.h"
    ;
static const uint32_t kReduceU64MaxSingleSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_u64_max_single.comp.spv.h"
    ;
static const uint32_t kReduceI64SumPrivateSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_i64_sum_private.comp.spv.h"
    ;
static const uint32_t kReduceI64MinPrivateSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_i64_min_private.comp.spv.h"
    ;
static const uint32_t kReduceI64MaxPrivateSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_i64_max_private.comp.spv.h"
    ;
static const uint32_t kReduceI64SumFinalSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_i64_sum_final.comp.spv.h"
    ;
static const uint32_t kReduceI64MinFinalSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_i64_min_final.comp.spv.h"
    ;
static const uint32_t kReduceI64MaxFinalSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_i64_max_final.comp.spv.h"
    ;
static const uint32_t kReduceI64SumSingleSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_i64_sum_single.comp.spv.h"
    ;
static const uint32_t kReduceI64MinSingleSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_i64_min_single.comp.spv.h"
    ;
static const uint32_t kReduceI64MaxSingleSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_i64_max_single.comp.spv.h"
    ;
static const uint32_t kReduceF64SumPrivateSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_f64_sum_private.comp.spv.h"
    ;
static const uint32_t kReduceF64MinPrivateSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_f64_min_private.comp.spv.h"
    ;
static const uint32_t kReduceF64MaxPrivateSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_f64_max_private.comp.spv.h"
    ;
static const uint32_t kReduceF64SumFinalSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_f64_sum_final.comp.spv.h"
    ;
static const uint32_t kReduceF64MinFinalSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_f64_min_final.comp.spv.h"
    ;
static const uint32_t kReduceF64MaxFinalSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_f64_max_final.comp.spv.h"
    ;
static const uint32_t kReduceF64SumSingleSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_f64_sum_single.comp.spv.h"
    ;
static const uint32_t kReduceF64MinSingleSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_f64_min_single.comp.spv.h"
    ;
static const uint32_t kReduceF64MaxSingleSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_f64_max_single.comp.spv.h"
    ;
static const uint32_t kReduceI32SumPrivateStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_i32_sum_private_strided.comp.spv.h"
    ;
static const uint32_t kReduceI32MinPrivateStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_i32_min_private_strided.comp.spv.h"
    ;
static const uint32_t kReduceI32MaxPrivateStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_i32_max_private_strided.comp.spv.h"
    ;
static const uint32_t kReduceI32SumSingleStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_i32_sum_single_strided.comp.spv.h"
    ;
static const uint32_t kReduceI32MinSingleStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_i32_min_single_strided.comp.spv.h"
    ;
static const uint32_t kReduceI32MaxSingleStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_i32_max_single_strided.comp.spv.h"
    ;
static const uint32_t kReduceF32SumPrivateStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_f32_sum_private_strided.comp.spv.h"
    ;
static const uint32_t kReduceF32MinPrivateStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_f32_min_private_strided.comp.spv.h"
    ;
static const uint32_t kReduceF32MaxPrivateStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_f32_max_private_strided.comp.spv.h"
    ;
static const uint32_t kReduceF32SumSingleStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_f32_sum_single_strided.comp.spv.h"
    ;
static const uint32_t kReduceF32MinSingleStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_f32_min_single_strided.comp.spv.h"
    ;
static const uint32_t kReduceF32MaxSingleStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_f32_max_single_strided.comp.spv.h"
    ;
static const uint32_t kReduceU32SumPrivateStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_u32_sum_private_strided.comp.spv.h"
    ;
static const uint32_t kReduceU32MinPrivateStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_u32_min_private_strided.comp.spv.h"
    ;
static const uint32_t kReduceU32MaxPrivateStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_u32_max_private_strided.comp.spv.h"
    ;
static const uint32_t kReduceU32SumSingleStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_u32_sum_single_strided.comp.spv.h"
    ;
static const uint32_t kReduceU32MinSingleStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_u32_min_single_strided.comp.spv.h"
    ;
static const uint32_t kReduceU32MaxSingleStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_u32_max_single_strided.comp.spv.h"
    ;
static const uint32_t kReduceU64SumPrivateStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_u64_sum_private_strided.comp.spv.h"
    ;
static const uint32_t kReduceU64MinPrivateStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_u64_min_private_strided.comp.spv.h"
    ;
static const uint32_t kReduceU64MaxPrivateStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_u64_max_private_strided.comp.spv.h"
    ;
static const uint32_t kReduceU64SumSingleStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_u64_sum_single_strided.comp.spv.h"
    ;
static const uint32_t kReduceU64MinSingleStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_u64_min_single_strided.comp.spv.h"
    ;
static const uint32_t kReduceU64MaxSingleStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_u64_max_single_strided.comp.spv.h"
    ;
static const uint32_t kReduceI64SumPrivateStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_i64_sum_private_strided.comp.spv.h"
    ;
static const uint32_t kReduceI64MinPrivateStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_i64_min_private_strided.comp.spv.h"
    ;
static const uint32_t kReduceI64MaxPrivateStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_i64_max_private_strided.comp.spv.h"
    ;
static const uint32_t kReduceI64SumSingleStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_i64_sum_single_strided.comp.spv.h"
    ;
static const uint32_t kReduceI64MinSingleStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_i64_min_single_strided.comp.spv.h"
    ;
static const uint32_t kReduceI64MaxSingleStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_i64_max_single_strided.comp.spv.h"
    ;
static const uint32_t kReduceF64SumPrivateStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_f64_sum_private_strided.comp.spv.h"
    ;
static const uint32_t kReduceF64MinPrivateStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_f64_min_private_strided.comp.spv.h"
    ;
static const uint32_t kReduceF64MaxPrivateStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_f64_max_private_strided.comp.spv.h"
    ;
static const uint32_t kReduceF64SumSingleStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_f64_sum_single_strided.comp.spv.h"
    ;
static const uint32_t kReduceF64MinSingleStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_f64_min_single_strided.comp.spv.h"
    ;
static const uint32_t kReduceF64MaxSingleStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/reduce_f64_max_single_strided.comp.spv.h"
    ;

constexpr uint32_t kReducePrivateChunkSize = 2048;

struct VulkanReduceSpvSet {
  const uint32_t *private_spv{nullptr};
  size_t private_bytes{0};
  const uint32_t *private_strided_spv{nullptr};
  size_t private_strided_bytes{0};
  const uint32_t *final_spv{nullptr};
  size_t final_bytes{0};
  const uint32_t *single_spv{nullptr};
  size_t single_bytes{0};
  const uint32_t *single_strided_spv{nullptr};
  size_t single_strided_bytes{0};
  const char *dtype_name{nullptr};
  const char *op_name{nullptr};
};

#define TI_REDUCE_SPV_SET(TYPE_CAPS, TYPE_NAME, OP_CAPS, OP_NAME)       \
  VulkanReduceSpvSet {                                                  \
    kReduce##TYPE_CAPS##OP_CAPS##PrivateSpv,                            \
        sizeof(kReduce##TYPE_CAPS##OP_CAPS##PrivateSpv),                \
        kReduce##TYPE_CAPS##OP_CAPS##PrivateStridedSpv,                 \
        sizeof(kReduce##TYPE_CAPS##OP_CAPS##PrivateStridedSpv),         \
        kReduce##TYPE_CAPS##OP_CAPS##FinalSpv,                          \
        sizeof(kReduce##TYPE_CAPS##OP_CAPS##FinalSpv),                  \
        kReduce##TYPE_CAPS##OP_CAPS##SingleSpv,                         \
        sizeof(kReduce##TYPE_CAPS##OP_CAPS##SingleSpv),                 \
        kReduce##TYPE_CAPS##OP_CAPS##SingleStridedSpv,                  \
        sizeof(kReduce##TYPE_CAPS##OP_CAPS##SingleStridedSpv),          \
        TYPE_NAME, OP_NAME                                               \
  }

const VulkanReduceSpvSet &vulkan_reduce_spv_set(int value_type, int op) {
  static const std::array<std::array<VulkanReduceSpvSet, 3>, 6> table = {{
      {TI_REDUCE_SPV_SET(I32, "i32", Sum, "sum"),
       TI_REDUCE_SPV_SET(I32, "i32", Min, "min"),
       TI_REDUCE_SPV_SET(I32, "i32", Max, "max")},
      {TI_REDUCE_SPV_SET(F32, "f32", Sum, "sum"),
       TI_REDUCE_SPV_SET(F32, "f32", Min, "min"),
       TI_REDUCE_SPV_SET(F32, "f32", Max, "max")},
      {TI_REDUCE_SPV_SET(U32, "u32", Sum, "sum"),
       TI_REDUCE_SPV_SET(U32, "u32", Min, "min"),
       TI_REDUCE_SPV_SET(U32, "u32", Max, "max")},
      {TI_REDUCE_SPV_SET(U64, "u64", Sum, "sum"),
       TI_REDUCE_SPV_SET(U64, "u64", Min, "min"),
       TI_REDUCE_SPV_SET(U64, "u64", Max, "max")},
      {TI_REDUCE_SPV_SET(I64, "i64", Sum, "sum"),
       TI_REDUCE_SPV_SET(I64, "i64", Min, "min"),
       TI_REDUCE_SPV_SET(I64, "i64", Max, "max")},
      {TI_REDUCE_SPV_SET(F64, "f64", Sum, "sum"),
       TI_REDUCE_SPV_SET(F64, "f64", Min, "min"),
       TI_REDUCE_SPV_SET(F64, "f64", Max, "max")},
  }};
  return table[value_type][op];
}

#undef TI_REDUCE_SPV_SET

struct VulkanReducePipelineSet {
  std::array<std::unique_ptr<Pipeline>, 3> private_pipelines;
  std::array<std::unique_ptr<Pipeline>, 3> private_strided_pipelines;
  std::array<std::unique_ptr<Pipeline>, 3> final_pipelines;
  std::array<std::unique_ptr<Pipeline>, 3> single_pipelines;
  std::array<std::unique_ptr<Pipeline>, 3> single_strided_pipelines;

  void reset() {
    for (int i = 0; i < 3; ++i) {
      private_pipelines[i].reset();
      private_strided_pipelines[i].reset();
      final_pipelines[i].reset();
      single_pipelines[i].reset();
      single_strided_pipelines[i].reset();
    }
  }
};

struct VulkanReduceCache {
  Device *device{nullptr};
  size_t partial_capacity{0};
  size_t params_capacity{0};
  size_t cached_bytes{0};
  DeviceAllocation partial{kDeviceNullAllocation};
  DeviceAllocation params{kDeviceNullAllocation};
  DeviceAllocation aligned_output{kDeviceNullAllocation};
  std::array<VulkanReducePipelineSet, 6> reduce_pipelines;
  std::unique_ptr<Pipeline> reduce_i32_sum_atomic;
  VulkanResourceSetReplayRing<2> reduce_i32_sum_atomic_bindings;
  VulkanResourceSetReplayRing<2> reduce_single_bindings;
  VulkanResourceSetReplayRing<3> reduce_single_strided_bindings;
  VulkanResourceSetReplayRing<2> reduce_private_bindings;
  VulkanResourceSetReplayRing<3> reduce_private_strided_bindings;
  VulkanResourceSetReplayRing<2> reduce_final_bindings;
  VulkanCommandReplayCache reduce_i32_sum_atomic_command_replay;
  VulkanCommandReplayCache reduce_tree_command_replay;

  void reset_resource_sets() {
    reduce_i32_sum_atomic_bindings.reset();
    reduce_single_bindings.reset();
    reduce_single_strided_bindings.reset();
    reduce_private_bindings.reset();
    reduce_private_strided_bindings.reset();
    reduce_final_bindings.reset();
    reduce_i32_sum_atomic_command_replay.reset();
    reduce_tree_command_replay.reset();
  }

  void clear_allocs() {
    reset_resource_sets();
    if (device && partial != kDeviceNullAllocation) {
      device->dealloc_memory(partial);
    }
    if (device && params != kDeviceNullAllocation) {
      device->dealloc_memory(params);
    }
    if (device && aligned_output != kDeviceNullAllocation) {
      device->dealloc_memory(aligned_output);
    }
    partial = kDeviceNullAllocation;
    params = kDeviceNullAllocation;
    aligned_output = kDeviceNullAllocation;
    partial_capacity = 0;
    params_capacity = 0;
    cached_bytes = 0;
  }

  ~VulkanReduceCache() {
    clear_allocs();
  }

  void reset_pipelines() {
    for (auto &pipelines : reduce_pipelines) {
      pipelines.reset();
    }
    reduce_i32_sum_atomic.reset();
    reset_resource_sets();
  }

  void ensure_device(Device *dev) {
    if (device == dev) {
      return;
    }
    if (device && device != dev) {
      clear_allocs();
      reset_pipelines();
    }
    device = dev;
  }

  Pipeline *i32_sum_atomic_pipeline(Device *dev) {
    ensure_device(dev);
    if (!reduce_i32_sum_atomic) {
      reduce_i32_sum_atomic = create_pipeline(
          dev, kReduceI32SumAtomicSpv, "vulkan_reduce_i32_sum_atomic");
    }
    return reduce_i32_sum_atomic.get();
  }

  VulkanReducePipelineSet &pipeline_set(int value_type) {
    return reduce_pipelines[value_type];
  }

  void ensure_pipeline_set(Device *dev, int value_type) {
    ensure_device(dev);
    auto &pipelines = pipeline_set(value_type);
    if (pipelines.private_pipelines[0]) {
      return;
    }
    for (int op = 0; op < 3; ++op) {
      const auto &spv = vulkan_reduce_spv_set(value_type, op);
      pipelines.private_pipelines[op] = create_pipeline_from_spv(
          dev, spv.private_spv, spv.private_bytes,
          fmt::format("vulkan_reduce_{}_{}_private", spv.dtype_name,
                      spv.op_name));
      pipelines.final_pipelines[op] = create_pipeline_from_spv(
          dev, spv.final_spv, spv.final_bytes,
          fmt::format("vulkan_reduce_{}_{}_final", spv.dtype_name,
                      spv.op_name));
      pipelines.single_pipelines[op] = create_pipeline_from_spv(
          dev, spv.single_spv, spv.single_bytes,
          fmt::format("vulkan_reduce_{}_{}_single", spv.dtype_name,
                      spv.op_name));
    }
  }

  void ensure_strided_pipeline_set(Device *dev, int value_type) {
    ensure_pipeline_set(dev, value_type);
    auto &pipelines = pipeline_set(value_type);
    if (pipelines.private_strided_pipelines[0]) {
      return;
    }
    for (int op = 0; op < 3; ++op) {
      const auto &spv = vulkan_reduce_spv_set(value_type, op);
      pipelines.private_strided_pipelines[op] = create_pipeline_from_spv(
          dev, spv.private_strided_spv, spv.private_strided_bytes,
          fmt::format("vulkan_reduce_{}_{}_private_strided", spv.dtype_name,
                      spv.op_name));
      pipelines.single_strided_pipelines[op] = create_pipeline_from_spv(
          dev, spv.single_strided_spv, spv.single_strided_bytes,
          fmt::format("vulkan_reduce_{}_{}_single_strided", spv.dtype_name,
                      spv.op_name));
    }
  }

  void ensure_op_pipelines(Device *dev,
                           int value_type,
                           int op,
                           bool strided_source,
                           bool use_single_shared) {
    ensure_device(dev);
    auto &pipelines = pipeline_set(value_type);
    const auto &spv = vulkan_reduce_spv_set(value_type, op);
    if (use_single_shared) {
      if (strided_source) {
        if (!pipelines.single_strided_pipelines[op]) {
          pipelines.single_strided_pipelines[op] = create_pipeline_from_spv(
              dev, spv.single_strided_spv, spv.single_strided_bytes,
              fmt::format("vulkan_reduce_{}_{}_single_strided",
                          spv.dtype_name, spv.op_name));
        }
      } else if (!pipelines.single_pipelines[op]) {
        pipelines.single_pipelines[op] = create_pipeline_from_spv(
            dev, spv.single_spv, spv.single_bytes,
            fmt::format("vulkan_reduce_{}_{}_single", spv.dtype_name,
                        spv.op_name));
      }
      return;
    }
    if (strided_source) {
      if (!pipelines.private_strided_pipelines[op]) {
        pipelines.private_strided_pipelines[op] = create_pipeline_from_spv(
            dev, spv.private_strided_spv, spv.private_strided_bytes,
            fmt::format("vulkan_reduce_{}_{}_private_strided", spv.dtype_name,
                        spv.op_name));
      }
    } else if (!pipelines.private_pipelines[op]) {
      pipelines.private_pipelines[op] = create_pipeline_from_spv(
          dev, spv.private_spv, spv.private_bytes,
          fmt::format("vulkan_reduce_{}_{}_private", spv.dtype_name,
                      spv.op_name));
    }
    if (!pipelines.final_pipelines[op]) {
      pipelines.final_pipelines[op] = create_pipeline_from_spv(
          dev, spv.final_spv, spv.final_bytes,
          fmt::format("vulkan_reduce_{}_{}_final", spv.dtype_name,
                      spv.op_name));
    }
  }

  DeviceAllocation alloc_storage(size_t bytes) {
    DeviceAllocation alloc{kDeviceNullAllocation};
    Device::AllocParams params;
    params.size = bytes;
    params.usage = AllocUsage::Storage;
    RhiResult res = device->allocate_memory(params, &alloc);
    TI_ERROR_IF(res != RhiResult::success,
                "Failed to allocate Vulkan reduce workspace: RhiResult({})",
                res);
    return alloc;
  }

  bool needs_partial_realloc(size_t bytes) const {
    return partial_capacity < bytes;
  }

  bool has_workspace_allocs() const {
    return partial != kDeviceNullAllocation || params != kDeviceNullAllocation;
  }

  size_t allocated_bytes() const {
    return partial_capacity + params_capacity +
           (aligned_output == kDeviceNullAllocation ? 0 : sizeof(uint64_t));
  }

  void clear_partial_alloc() {
    if (device && partial != kDeviceNullAllocation) {
      device->dealloc_memory(partial);
    }
    partial = kDeviceNullAllocation;
    partial_capacity = 0;
    cached_bytes = allocated_bytes();
  }

  void ensure_partial(size_t bytes) {
    if (bytes == 0 || !needs_partial_realloc(bytes)) {
      cached_bytes = allocated_bytes();
      return;
    }
    clear_partial_alloc();
    partial = alloc_storage(bytes);
    partial_capacity = bytes;
    cached_bytes = allocated_bytes();
  }

  void ensure_params() {
    constexpr size_t kParamsBytes = 3 * sizeof(uint32_t);
    if (params == kDeviceNullAllocation) {
      params = alloc_storage(kParamsBytes);
      params_capacity = kParamsBytes;
    }
    cached_bytes = allocated_bytes();
  }

  VulkanReplayResourceSet<2> bind_i32_sum_atomic_resource_set(
      Program *program,
      DeviceAllocation values_alloc,
      uint64_t values_offset,
      size_t value_bytes,
      DeviceAllocation output_alloc,
      uint64_t output_offset,
      size_t output_bytes) {
    return reduce_i32_sum_atomic_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 2>{
            rw_buffer_request(values_alloc, values_offset, value_bytes),
            rw_buffer_request(output_alloc, output_offset, output_bytes)});
  }

  VulkanReplayResourceSet<2> bind_single_resource_set(
      Program *program,
      DeviceAllocation values_alloc,
      uint64_t values_offset,
      size_t value_bytes,
      DeviceAllocation output_alloc,
      uint64_t output_offset,
      size_t output_bytes) {
    return reduce_single_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 2>{
            rw_buffer_request(values_alloc, values_offset, value_bytes),
            rw_buffer_request(output_alloc, output_offset, output_bytes)});
  }

  VulkanReplayResourceSet<3> bind_single_strided_resource_set(
      Program *program,
      DeviceAllocation values_alloc,
      uint64_t values_offset,
      size_t value_bytes,
      DeviceAllocation output_alloc,
      uint64_t output_offset,
      size_t output_bytes,
      DeviceAllocation params_alloc,
      size_t params_bytes) {
    return reduce_single_strided_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 3>{
            rw_buffer_request(values_alloc, values_offset, value_bytes),
            rw_buffer_request(output_alloc, output_offset, output_bytes),
            rw_buffer_request(params_alloc, 0, params_bytes)});
  }

  VulkanReplayResourceSet<2> bind_private_resource_set(
      Program *program,
      DeviceAllocation values_alloc,
      uint64_t values_offset,
      size_t value_bytes,
      DeviceAllocation partial_alloc,
      size_t partial_bytes) {
    return reduce_private_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 2>{
            rw_buffer_request(values_alloc, values_offset, value_bytes),
            rw_buffer_request(partial_alloc, 0, partial_bytes)});
  }

  VulkanReplayResourceSet<3> bind_private_strided_resource_set(
      Program *program,
      DeviceAllocation values_alloc,
      uint64_t values_offset,
      size_t value_bytes,
      DeviceAllocation partial_alloc,
      size_t partial_bytes,
      DeviceAllocation params_alloc,
      size_t params_bytes) {
    return reduce_private_strided_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 3>{
            rw_buffer_request(values_alloc, values_offset, value_bytes),
            rw_buffer_request(partial_alloc, 0, partial_bytes),
            rw_buffer_request(params_alloc, 0, params_bytes)});
  }

  VulkanReplayResourceSet<2> bind_final_resource_set(
      Program *program,
      DeviceAllocation partial_alloc,
      size_t partial_bytes,
      DeviceAllocation output_alloc,
      uint64_t output_offset,
      size_t output_bytes) {
    return reduce_final_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 2>{
            rw_buffer_request(partial_alloc, 0, partial_bytes),
            rw_buffer_request(output_alloc, output_offset, output_bytes)});
  }
};

auto get_reduce_cache(Program *program, Device *device) {
  return acquire_vulkan_cache<VulkanReduceCache>(
      program, PrimitiveWorkspaceFamily::reduce,
      [device](auto &cache) { cache.ensure_device(device); });
}

struct VulkanPreparedReduce {
  std::function<void(Device *, CommandList *)> record;
  VulkanCommandReplayKey key;
  bool atomic{false};
};

VulkanPreparedReduce prepare_vulkan_reduce(Program *program,
                                       Device *device,
                                       VulkanReduceCache &cache,
                                       DeviceAllocation values_alloc,
                                       DeviceAllocation output_alloc,
                                       std::size_t n,
                                       std::size_t values_element_size,
                                       std::size_t output_element_size,
                                       int value_type,
                                       int op,
                                       std::size_t offset,
                                       std::size_t stride,
                                       std::size_t output_offset,
                                       std::size_t output_stride,
                                       bool member_source,
                                       bool member_destination) {
  TI_ERROR_IF(values_alloc.device == nullptr || output_alloc.device == nullptr,
              "Vulkan native reduce received null storage.");
  TI_ERROR_IF(n == 0,
              "Vulkan native reduce expects at least one input item.");
  TI_ERROR_IF(n > std::numeric_limits<uint32_t>::max(),
              "Vulkan native reduce exceeds its uint32 count ABI.");
  TI_ERROR_IF(value_type < 0 || value_type > 5,
              "Vulkan native reduce received an unsupported value type.");
  const auto &caps = device->get_caps();
  TI_ERROR_IF(((value_type == 3 || value_type == 4) &&
                !caps.get(DeviceCapability::spirv_has_int64)) ||
                  (value_type == 5 &&
                   !caps.get(DeviceCapability::spirv_has_float64)),
              "Vulkan native reduce dtype is not supported by this device.");
  const size_t element_size = vulkan_transform_value_size(value_type);
  TI_ERROR_IF(op < 0 || op > 2,
              "Vulkan native reduce supports only sum/min/max operations.");
  if (!member_source) {
    TI_ERROR_IF(values_element_size != element_size,
                "Vulkan native reduce dtype does not match value type.");
    stride = element_size;
  }
  if (!member_destination) {
    TI_ERROR_IF(output_element_size != element_size,
                "Vulkan native reduce output dtype does not match value type.");
    output_stride = element_size;
  }
  const auto alignment = device->get_storage_buffer_binding_limits().offset_alignment;
  if (!member_source && offset % alignment != 0) {
    // The existing strided shader addresses from an aligned descriptor base.
    // Preserve the packed stride and the same reduction tree, without copying
    // the entire input merely to satisfy descriptor alignment.
    TI_ERROR_IF(offset / sizeof(uint32_t) > std::numeric_limits<uint32_t>::max(),
                "Vulkan reduce source offset exceeds its uint32 shader ABI.");
    member_source = true;
  }
  auto check_strided = [&](const char *role, std::size_t role_offset,
                           std::size_t role_stride) {
    TI_ERROR_IF(role_stride < element_size,
                "Vulkan native reduce {} stride is smaller than value size.",
                role);
    TI_ERROR_IF(role_offset % element_size != 0 ||
                    role_stride % element_size != 0,
                "Vulkan native reduce {} offset/stride must align to value "
                "size.",
                role);
    TI_ERROR_IF(role_offset % sizeof(uint32_t) != 0 ||
                    role_stride % sizeof(uint32_t) != 0,
                "Vulkan native reduce {} offset/stride must be uint32-word "
                "aligned.",
                role);
  };
  if (member_source) {
    check_strided("source", offset, stride);
    const auto word_max = std::numeric_limits<uint32_t>::max();
    const auto first_word = offset / sizeof(uint32_t);
    const auto step_words = stride / sizeof(uint32_t);
    const auto last_lane = element_size / sizeof(uint32_t) - 1;
    TI_ERROR_IF(first_word > word_max - last_lane || step_words > word_max ||
                    n - 1 > (word_max - last_lane - first_word) / step_words,
                "Vulkan reduce source exceeds its uint32 shader address ABI.");
    const auto range_limit = device->get_storage_buffer_binding_limits().max_range;
    TI_ERROR_IF(offset > range_limit || element_size > range_limit - offset ||
                    n - 1 > (range_limit - offset - element_size) / stride,
                "Vulkan reduce source exceeds its storage buffer range.");
  }
  if (member_destination) {
    check_strided("destination", output_offset, output_stride);
  }

  cache.ensure_device(device);
  const auto destination = output_alloc.get_ptr(output_offset);
  const bool stage_output = output_offset % alignment != 0;
  if (stage_output) {
    if (cache.aligned_output == kDeviceNullAllocation)
      cache.aligned_output = cache.alloc_storage(sizeof(uint64_t));
    output_alloc = cache.aligned_output;
    output_offset = 0;
  }
  auto finish = [&](VulkanPreparedReduce result) {
    if (stage_output) {
      result.key.push(destination.alloc_id);
      result.key.push(vulkan_allocation_generation(destination));
      result.key.push(destination.offset);
      result.record = [record = std::move(result.record), destination,
                       source = output_alloc.get_ptr(), element_size](
                          Device *dev, CommandList *commands) {
        record(dev, commands);
        commands->buffer_copy(destination, source, element_size);
        commands->buffer_barrier(destination, element_size);
      };
    }
    return result;
  };
  const bool use_i32_sum_atomic =
      value_type == 0 && op == 0 && !member_source && !member_destination &&
      get_environ_config("TI_VULKAN_REDUCE_I32_SUM_ATOMIC", 1) != 0;
  if (use_i32_sum_atomic) {
    Pipeline *pipeline = cache.i32_sum_atomic_pipeline(device);
    const size_t value_bytes = n * element_size;
    const size_t output_bytes = sizeof(int32_t);
    ShaderResourceSet *bindings =
        cache
            .bind_i32_sum_atomic_resource_set(program, values_alloc, offset,
                                              value_bytes, output_alloc,
                                              output_offset, output_bytes)
            .bindings;
    const int items_per_group_config = get_environ_config(
        "TI_VULKAN_REDUCE_I32_SUM_ATOMIC_ITEMS_PER_GROUP", 16384);
    const size_t items_per_group =
        static_cast<size_t>(std::max(256, items_per_group_config));
    constexpr size_t kMaxGroups = 65535;
    const uint32_t groups = static_cast<uint32_t>(
        std::min(kMaxGroups, (n + items_per_group - 1) / items_per_group));
    const bool profiler_scopes = program && program->profiler != nullptr;
    auto record_reduce_atomic =
        [values_alloc, output_alloc, offset, output_offset, value_bytes,
         output_bytes, pipeline, bindings, groups, profiler_scopes](
            Device * /*op_device*/, CommandList *cmdlist) {
          cmdlist->buffer_fill(output_alloc.get_ptr(output_offset),
                               output_bytes, 0);
          cmdlist->buffer_barrier(output_alloc);
          dispatch_pipeline(cmdlist, pipeline, bindings, groups, 1, 1,
                            profiler_scopes ? "vulkan_reduce_i32_sum_atomic"
                                            : nullptr);
          cmdlist->buffer_barrier(output_alloc.get_ptr(output_offset),
                                  output_bytes);
        };
    VulkanCommandReplayKey command_key;
    command_key.push(1);
    command_key.push(values_alloc.alloc_id);
    command_key.push(vulkan_allocation_generation(values_alloc));
    command_key.push(offset);
    command_key.push(static_cast<uint64_t>(value_bytes));
    command_key.push(output_alloc.alloc_id);
    command_key.push(vulkan_allocation_generation(output_alloc));
    command_key.push(output_offset);
    command_key.push(static_cast<uint64_t>(output_bytes));
    command_key.push(groups);
    command_key.push_ptr(pipeline);
    command_key.push_ptr(bindings);
    return finish({record_reduce_atomic, command_key, true});
  }
  const int single_shared_max_n_config =
      get_environ_config("TI_VULKAN_REDUCE_SINGLE_SHARED_MAX_N", 4096);
  const bool use_single_shared =
      single_shared_max_n_config > 0 &&
      n <= static_cast<size_t>(single_shared_max_n_config);
  cache.ensure_op_pipelines(device, value_type, op, member_source,
                            use_single_shared);

  const size_t value_bytes =
      member_source ? strided_binding_bytes(n, element_size, offset, stride)
                    : n * element_size;
  const size_t values_binding_offset = member_source ? 0 : offset;
  const size_t output_bytes = element_size;

  size_t num_chunks = 0;
  size_t partial_bytes = 0;
  if (!use_single_shared) {
    num_chunks = (n + kReducePrivateChunkSize - 1) / kReducePrivateChunkSize;
    partial_bytes = num_chunks * element_size;
    if (cache.has_workspace_allocs() &&
        cache.needs_partial_realloc(partial_bytes)) {
      TI_ERROR_IF(!program,
                  "Fixed Vulkan reduce storage cannot grow after preparation");
      program->synchronize();
    }
    cache.ensure_partial(partial_bytes);
  }
  if (member_source) {
    cache.ensure_params();
  }
  DeviceAllocation partial_alloc = cache.partial;
  DeviceAllocation params_alloc = cache.params;
  auto &pipeline_set = cache.pipeline_set(value_type);
  Pipeline *private_pipeline =
      member_source ? pipeline_set.private_strided_pipelines[op].get()
                    : pipeline_set.private_pipelines[op].get();
  Pipeline *final_pipeline = pipeline_set.final_pipelines[op].get();
  Pipeline *single_pipeline =
      member_source ? pipeline_set.single_strided_pipelines[op].get()
                    : pipeline_set.single_pipelines[op].get();
  constexpr size_t params_bytes = 3 * sizeof(uint32_t);
  ShaderResourceSet *single_bindings = nullptr;
  ShaderResourceSet *private_bindings = nullptr;
  ShaderResourceSet *final_bindings = nullptr;
  if (use_single_shared) {
    single_bindings =
        member_source
            ? cache
                  .bind_single_strided_resource_set(
                      program, values_alloc, values_binding_offset,
                      value_bytes, output_alloc, output_offset, output_bytes,
                      params_alloc, params_bytes)
                  .bindings
            : cache
                  .bind_single_resource_set(
                      program, values_alloc, values_binding_offset,
                      value_bytes, output_alloc, output_offset, output_bytes)
                  .bindings;
  } else {
    private_bindings =
        member_source
            ? cache
                  .bind_private_strided_resource_set(
                      program, values_alloc, values_binding_offset,
                      value_bytes, partial_alloc, partial_bytes, params_alloc,
                      params_bytes)
                  .bindings
            : cache
                  .bind_private_resource_set(program, values_alloc,
                                             values_binding_offset, value_bytes,
                                             partial_alloc, partial_bytes)
                  .bindings;
    final_bindings =
        cache
            .bind_final_resource_set(program, partial_alloc, partial_bytes,
                                     output_alloc, output_offset, output_bytes)
            .bindings;
  }
  const bool profiler_scopes = program && program->profiler != nullptr;
  std::array<uint32_t, 3> param_words{
      static_cast<uint32_t>(n),
      static_cast<uint32_t>(offset / sizeof(uint32_t)),
      static_cast<uint32_t>(stride / sizeof(uint32_t)),
  };
  auto record_reduce_tree =
      [values_alloc, output_alloc, partial_alloc, params_alloc,
       values_binding_offset, value_bytes, output_bytes, partial_bytes,
       private_pipeline, final_pipeline, single_pipeline, num_chunks,
       use_single_shared, member_source, output_offset, param_words,
       profiler_scopes, params_bytes, single_bindings, private_bindings,
       final_bindings](Device * /*op_device*/, CommandList *cmdlist) {
        auto scope_name = [profiler_scopes](const char *name) {
          return profiler_scopes ? name : nullptr;
        };
        auto bind_params = [&](ShaderResourceSet *bindings) {
          if (!member_source) {
            return;
          }
          for (uint32_t i = 0; i < param_words.size(); ++i) {
            cmdlist->buffer_fill(params_alloc.get_ptr(i * sizeof(uint32_t)),
                                 sizeof(uint32_t), param_words[i]);
          }
          cmdlist->buffer_barrier(params_alloc);
        };
        if (use_single_shared) {
          ShaderResourceSet *bindings = single_bindings;
          bind_params(bindings);
          dispatch_pipeline(cmdlist, single_pipeline, bindings, 1, 1, 1,
                            scope_name(member_source
                                           ? "vulkan_reduce_single_strided"
                                           : "vulkan_reduce_single"));
          cmdlist->buffer_barrier(output_alloc.get_ptr(output_offset),
                                  output_bytes);
          return;
        }
        {
          ShaderResourceSet *bindings = private_bindings;
          bind_params(bindings);
          dispatch_pipeline(cmdlist, private_pipeline, bindings,
                            static_cast<uint32_t>(num_chunks), 1, 1,
                            scope_name(member_source
                                           ? "vulkan_reduce_private_strided"
                                           : "vulkan_reduce_private"));
          cmdlist->buffer_barrier(partial_alloc);
        }
        {
          ShaderResourceSet *bindings = final_bindings;
          dispatch_pipeline(cmdlist, final_pipeline, bindings, 1, 1, 1,
                            scope_name("vulkan_reduce_final"));
          cmdlist->buffer_barrier(output_alloc.get_ptr(output_offset),
                                  output_bytes);
        }
      };
  VulkanCommandReplayKey command_key;
  command_key.push(2);
  command_key.push(static_cast<uint64_t>(value_type));
  command_key.push(static_cast<uint64_t>(op));
  command_key.push(use_single_shared ? 1 : 0);
  command_key.push(member_source ? 1 : 0);
  command_key.push(member_destination ? 1 : 0);
  command_key.push(values_alloc.alloc_id);
  command_key.push(vulkan_allocation_generation(values_alloc));
  command_key.push(values_binding_offset);
  command_key.push(static_cast<uint64_t>(value_bytes));
  command_key.push(output_alloc.alloc_id);
  command_key.push(vulkan_allocation_generation(output_alloc));
  command_key.push(output_offset);
  command_key.push(static_cast<uint64_t>(output_bytes));
  command_key.push(partial_alloc.alloc_id);
  command_key.push(vulkan_allocation_generation(partial_alloc));
  command_key.push(static_cast<uint64_t>(partial_bytes));
  command_key.push(params_alloc.alloc_id);
  command_key.push(vulkan_allocation_generation(params_alloc));
  command_key.push(static_cast<uint64_t>(params_bytes));
  command_key.push(static_cast<uint64_t>(num_chunks));
  for (uint32_t word : param_words) {
    command_key.push(word);
  }
  command_key.push_ptr(private_pipeline);
  command_key.push_ptr(final_pipeline);
  command_key.push_ptr(single_pipeline);
  command_key.push_ptr(single_bindings);
  command_key.push_ptr(private_bindings);
  command_key.push_ptr(final_bindings);
  return finish({record_reduce_tree, command_key, false});
}

class FixedVulkanReduce final : public NativeOperation {
 public:
  FixedVulkanReduce(Device &device, const ReduceOperation &op)
      : device_(device), values_(op.values.pointer), output_(op.output.pointer) {
    if (op.size > std::numeric_limits<std::uint32_t>::max())
      throw std::invalid_argument("Reduce exceeds its Vulkan uint32 shader ABI");
    const auto addressing = qualify_reduce_addressing(Arch::vulkan, device, op);
    const std::size_t width = op.value_type < 3 ? 4 : 8;
    const bool strided = op.strategy == ReduceStrategy::strided_scalar ||
                         op.strategy == ReduceStrategy::packed_field ||
                         (op.strategy == ReduceStrategy::scalar_field &&
                          (addressing.values_stride != width ||
                           addressing.output_stride != width));
    cache_.reduce_i32_sum_atomic_bindings.ring.exact_capacity = true;
    cache_.reduce_single_bindings.ring.exact_capacity = true;
    cache_.reduce_single_strided_bindings.ring.exact_capacity = true;
    cache_.reduce_private_bindings.ring.exact_capacity = true;
    cache_.reduce_private_strided_bindings.ring.exact_capacity = true;
    cache_.reduce_final_bindings.ring.exact_capacity = true;
    // Preparation stores wrappers before any command list finalizes them.
    // Reserve actual lane capacity so later lanes cannot overwrite earlier
    // bindings; the buffers and pipelines remain shared.
    cache_.reduce_single_strided_bindings.ring.ensure_device(&device, addressing.lanes);
    cache_.reduce_private_strided_bindings.ring.ensure_device(&device, addressing.lanes);
    cache_.reduce_final_bindings.ring.ensure_device(&device, addressing.lanes);
    prepared_.reserve(addressing.lanes);
    for (std::size_t lane = 0; lane < addressing.lanes; ++lane) {
      const auto lane_offset = lane * width;
      prepared_.push_back(prepare_vulkan_reduce(
          nullptr, &device, cache_, values_, output_, op.size, width, width,
          op.value_type, op.op,
          values_.offset + addressing.values_offset + lane_offset,
          addressing.values_stride,
          output_.offset + addressing.output_offset + lane_offset,
          addressing.output_stride, strided, strided));
    }
  }
  Arch arch() const override { return Arch::vulkan; }
  Device &device() const override { return device_; }
  std::size_t workspace_bytes() const override { return cache_.allocated_bytes(); }
  void record_vulkan(Device *device, CommandList *commands) override {
    for (std::size_t lane = 0; lane < prepared_.size(); ++lane) {
      if (lane) {
        // Previous compute/transfer reads must finish before the next lane
        // overwrites the shared parameters, partials or aligned result.
        for (const auto buffer : {cache_.params, cache_.partial, cache_.aligned_output})
          if (buffer != kDeviceNullAllocation)
            commands->buffer_barrier(buffer);
      }
      prepared_[lane].record(device, commands);
    }
  }
  NativeVulkanRecordingRequirements vulkan_recording_requirements() const override {
    NativeVulkanRecordingRequirements result;
    result.buffers = std::vector<DeviceAllocation>{values_, output_};
    return result;
  }

 private:
  Device &device_;
  DevicePtr values_, output_;
  VulkanReduceCache cache_;
  std::vector<VulkanPreparedReduce> prepared_;
};



std::size_t vulkan_reduce_ndarray_impl(Program *program,
                                       Ndarray *values,
                                       Ndarray *output,
                                       int value_type,
                                       int op,
                                       std::size_t offset,
                                       std::size_t stride,
                                       std::size_t output_offset,
                                       std::size_t output_stride,
                                       bool member_source,
                                       bool member_destination) {
  TI_ERROR_IF(!values || !output,
              "Vulkan native reduce received null ndarray.");
  TI_ERROR_IF(values->shape.size() != 1 || output->shape.size() != 1,
              "Vulkan native reduce expects 1D ndarrays.");
  TI_ERROR_IF(values->get_nelement() == 0,
              "Vulkan native reduce expects at least one input item.");
  TI_ERROR_IF(output->get_nelement() < 1,
              "Vulkan native reduce output must contain at least one item.");
  if (member_source || member_destination) {
    check_vulkan_reduce_strided_request(values, output, value_type, offset,
                                        stride, output_offset, output_stride,
                                        op);
  } else {
    const size_t element_size = vulkan_transform_value_size(value_type);
    TI_ERROR_IF(values->get_element_size() != element_size ||
                    output->get_element_size() != element_size,
                "Vulkan native reduce dtype does not match value type.");
  }
  return vulkan_reduce_storage_impl(
      program, values->ndarray_alloc_, output->ndarray_alloc_,
      values->get_nelement(), values->get_element_size(),
      output->get_element_size(), value_type, op, offset, stride,
      output_offset, output_stride, member_source, member_destination);
}
}  // namespace

namespace vulkan_primitive_detail {
std::size_t vulkan_reduce_storage_impl(Program *program,
                                       DeviceAllocation values_alloc,
                                       DeviceAllocation output_alloc,
                                       std::size_t n,
                                       std::size_t values_element_size,
                                       std::size_t output_element_size,
                                       int value_type,
                                       int op,
                                       std::size_t offset,
                                       std::size_t stride,
                                       std::size_t output_offset,
                                       std::size_t output_stride,
                                       bool member_source,
                                       bool member_destination) {
  TI_ERROR_IF(program->compile_config().arch != Arch::vulkan,
              "Vulkan native reduce is only available on Vulkan.");
  Device *device = program->get_compute_device();
  TI_ERROR_IF(!device, "Vulkan native reduce requires a compute device.");
  auto cache_lease = get_reduce_cache(program, device);
  auto &cache = *cache_lease;
  auto prepared = prepare_vulkan_reduce(
      program, device, cache, values_alloc, output_alloc, n, values_element_size,
      output_element_size, value_type, op, offset, stride, output_offset,
      output_stride, member_source, member_destination);
  auto &replay = prepared.atomic ? cache.reduce_i32_sum_atomic_command_replay
                                 : cache.reduce_tree_command_replay;
  if (!replay.submit_or_record(program, device, prepared.key,
                               program->profiler != nullptr, prepared.record))
    program->enqueue_compute_op_lambda(prepared.record, {});
  return cache.allocated_bytes();
}
}  // namespace vulkan_primitive_detail

namespace gfx {
std::shared_ptr<NativeOperation> prepare_vulkan_reduce_operation(
    Device &device, const ReduceOperation &operation) {
  return std::make_shared<FixedVulkanReduce>(device, operation);
}
}  // namespace gfx

bool Program::vulkan_reduce_available() const {
  return compile_config().arch == Arch::vulkan;
}

bool Program::vulkan_reduce_value_type_available(int value_type) const {
  if (compile_config().arch != Arch::vulkan) {
    return false;
  }
  if (value_type >= 0 && value_type <= 2) {
    return true;
  }
  if (value_type == 3 || value_type == 4) {
    return const_cast<Program *>(this)
               ->get_device_caps()
               .get(DeviceCapability::spirv_has_int64) != 0;
  }
  if (value_type == 5) {
    return const_cast<Program *>(this)
               ->get_device_caps()
               .get(DeviceCapability::spirv_has_float64) != 0;
  }
  return false;
}

std::size_t Program::vulkan_reduce_ndarray(Ndarray *values,
                                           Ndarray *output,
                                           int value_type,
                                           int op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  return vulkan_reduce_ndarray_impl(this, values, output, value_type, op, 0,
                                    vulkan_transform_value_size(value_type), 0,
                                    vulkan_transform_value_size(value_type),
                                    false, false);
}

std::size_t Program::vulkan_reduce_member_ndarray(Ndarray *values,
                                                  Ndarray *output,
                                                  int value_type,
                                                  std::size_t offset,
                                                  std::size_t stride,
                                                  int op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  return vulkan_reduce_ndarray_impl(this, values, output, value_type, op,
                                    offset, stride, 0,
                                    vulkan_transform_value_size(value_type),
                                    true, false);
}

std::size_t Program::vulkan_reduce_i32_ndarray(Ndarray *values,
                                               Ndarray *output,
                                               int op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  return vulkan_reduce_ndarray(values, output, 0, op);
}

std::size_t Program::vulkan_reduce_strided_ndarray(
    Ndarray *values,
    Ndarray *output,
    int value_type,
    std::size_t values_offset,
    std::size_t values_stride,
    std::size_t output_offset,
    std::size_t output_stride,
    int op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  return vulkan_reduce_ndarray_impl(this, values, output, value_type, op,
                                    values_offset, values_stride,
                                    output_offset, output_stride, true, true);
}

std::size_t Program::vulkan_reduce_dense_field(SNode *values,
                                               SNode *output,
                                               int value_type,
                                               std::size_t n,
                                               int op) {
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native dense field reduce is only available on Vulkan.");
  TI_ERROR_IF(!values || !output,
              "Vulkan native dense field reduce received null field.");
  TI_ERROR_IF(n == 0,
              "Vulkan native dense field reduce expects at least one input "
              "item.");
  const size_t value_size = vulkan_transform_value_size(value_type);
  DevicePtr values_ptr = get_dense_field_device_ptr(values);
  DevicePtr output_ptr = get_dense_field_device_ptr(output);
  const size_t values_stride = get_dense_field_stride(values, value_size);
  const size_t output_stride = get_dense_field_stride(output, value_size);
  DeviceAllocation values_alloc{values_ptr.device, values_ptr.alloc_id};
  DeviceAllocation output_alloc{output_ptr.device, output_ptr.alloc_id};
  const bool contiguous =
      values_stride == value_size && output_stride == value_size;
  return vulkan_reduce_storage_impl(
      this, values_alloc, output_alloc, n, value_size, value_size, value_type,
      op, values_ptr.offset, values_stride, output_ptr.offset, output_stride,
      !contiguous, !contiguous);
}

std::size_t Program::vulkan_reduce_dense_field_packed(SNode *values,
                                                      SNode *output,
                                                      int value_type,
                                                      std::size_t n,
                                                      int lane_count,
                                                      int op) {
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native packed dense field reduce is only available on "
              "Vulkan.");
  TI_ERROR_IF(!values || !output,
              "Vulkan native packed dense field reduce received null field.");
  TI_ERROR_IF(n == 0,
              "Vulkan native packed dense field reduce expects at least one "
              "input item.");
  const size_t value_size = vulkan_transform_value_size(value_type);
  TI_ERROR_IF(value_size == 0 || lane_count <= 0,
              "Vulkan native packed dense field reduce received an invalid "
              "value type or lane count.");
  const size_t item_bytes = value_size * static_cast<size_t>(lane_count);
  DevicePtr values_ptr = get_dense_field_device_ptr(values);
  DevicePtr output_ptr = get_dense_field_device_ptr(output);
  TI_ERROR_IF(get_dense_field_stride(values, value_size) != item_bytes ||
                  get_dense_field_stride(output, value_size) != item_bytes,
              "Vulkan native packed dense field reduce expects a packed "
              "contiguous MatrixField layout.");
  DeviceAllocation values_alloc{values_ptr.device, values_ptr.alloc_id};
  DeviceAllocation output_alloc{output_ptr.device, output_ptr.alloc_id};
  std::size_t temp_bytes = 0;
  for (int lane = 0; lane < lane_count; ++lane) {
    const size_t lane_offset = static_cast<size_t>(lane) * value_size;
    temp_bytes = std::max(
        temp_bytes,
        vulkan_reduce_storage_impl(
            this, values_alloc, output_alloc, n, value_size, value_size,
            value_type, op, values_ptr.offset + lane_offset, item_bytes,
            output_ptr.offset + lane_offset, value_size, true, true));
  }
  return temp_bytes;
}

}  // namespace taichi::lang

#endif  // TI_WITH_VULKAN
