#include "taichi/program/primitives/vulkan/vulkan_primitive_support.h"

#if defined(TI_WITH_VULKAN)

namespace taichi::lang {
using namespace vulkan_primitive_detail;

namespace {
static const uint32_t kBucketClearI32Spv[] =
#include "taichi/program/vulkan_sort_shaders/bucket_clear_i32.comp.spv.h"
    ;
static const uint32_t kBucketCountI32Spv[] =
#include "taichi/program/vulkan_sort_shaders/bucket_count_i32.comp.spv.h"
    ;
static const uint32_t kBucketCountPrivateSharedI32Spv[] =
#include "taichi/program/vulkan_sort_shaders/bucket_count_private_shared_i32.comp.spv.h"
    ;
static const uint32_t kBucketPrefixI32Spv[] =
#include "taichi/program/vulkan_sort_shaders/bucket_prefix_i32.comp.spv.h"
    ;
static const uint32_t kBucketPrefixChunksI32Spv[] =
#include "taichi/program/vulkan_sort_shaders/bucket_prefix_chunks_i32.comp.spv.h"
    ;
static const uint32_t kBucketScatterI32Spv[] =
#include "taichi/program/vulkan_sort_shaders/bucket_scatter_i32.comp.spv.h"
    ;
static const uint32_t kBucketScatterF32Spv[] =
#include "taichi/program/vulkan_sort_shaders/bucket_scatter_f32.comp.spv.h"
    ;
static const uint32_t kBucketScatterU32Spv[] =
#include "taichi/program/vulkan_sort_shaders/bucket_scatter_u32.comp.spv.h"
    ;
static const uint32_t kBucketScatterRaw64Spv[] =
#include "taichi/program/vulkan_sort_shaders/bucket_scatter_raw64.comp.spv.h"
    ;
static const uint32_t kBucketScatterRawWordsSpv[] =
#include "taichi/program/vulkan_sort_shaders/bucket_scatter_raw_words.comp.spv.h"
    ;
static const uint32_t kBucketScatterPrivateSharedI32Spv[] =
#include "taichi/program/vulkan_sort_shaders/bucket_scatter_private_shared_i32.comp.spv.h"
    ;
static const uint32_t kBucketScatterPrivateSharedF32Spv[] =
#include "taichi/program/vulkan_sort_shaders/bucket_scatter_private_shared_f32.comp.spv.h"
    ;
static const uint32_t kBucketScatterPrivateSharedU32Spv[] =
#include "taichi/program/vulkan_sort_shaders/bucket_scatter_private_shared_u32.comp.spv.h"
    ;
static const uint32_t kBucketScatterPrivateSharedRaw64Spv[] =
#include "taichi/program/vulkan_sort_shaders/bucket_scatter_private_shared_raw64.comp.spv.h"
    ;
static const uint32_t kBucketScatterPrivateSharedRawWordsSpv[] =
#include "taichi/program/vulkan_sort_shaders/bucket_scatter_private_shared_raw_words.comp.spv.h"
    ;
static const uint32_t kGroupedReduceZeroI32StridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/grouped_reduce_zero_i32_strided.comp.spv.h"
    ;
static const uint32_t kGroupedReduceZeroF32StridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/grouped_reduce_zero_f32_strided.comp.spv.h"
    ;
static const uint32_t kGroupedReduceZeroU32StridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/grouped_reduce_zero_u32_strided.comp.spv.h"
    ;
static const uint32_t kGroupedReduceZeroU64StridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/grouped_reduce_zero_u64_strided.comp.spv.h"
    ;
static const uint32_t kGroupedReduceZeroI64StridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/grouped_reduce_zero_i64_strided.comp.spv.h"
    ;
static const uint32_t kGroupedReduceZeroF64StridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/grouped_reduce_zero_f64_strided.comp.spv.h"
    ;
static const uint32_t kGroupedReduceAtomicSumI32Spv[] =
#include "taichi/program/vulkan_sort_shaders/grouped_reduce_atomic_sum_i32.comp.spv.h"
    ;
static const uint32_t kGroupedReduceAtomicSumF32Spv[] =
#include "taichi/program/vulkan_sort_shaders/grouped_reduce_atomic_sum_f32.comp.spv.h"
    ;
static const uint32_t kGroupedReduceAtomicSumF32CasSpv[] =
#include "taichi/program/vulkan_sort_shaders/grouped_reduce_atomic_sum_f32_cas.comp.spv.h"
    ;
static const uint32_t kGroupedReduceAtomicSumU32Spv[] =
#include "taichi/program/vulkan_sort_shaders/grouped_reduce_atomic_sum_u32.comp.spv.h"
    ;
static const uint32_t kGroupedReduceAtomicSumU64Spv[] =
#include "taichi/program/vulkan_sort_shaders/grouped_reduce_atomic_sum_u64.comp.spv.h"
    ;
static const uint32_t kGroupedReduceAtomicSumI64Spv[] =
#include "taichi/program/vulkan_sort_shaders/grouped_reduce_atomic_sum_i64.comp.spv.h"
    ;
static const uint32_t kGroupedReduceAtomicSumF64Spv[] =
#include "taichi/program/vulkan_sort_shaders/grouped_reduce_atomic_sum_f64.comp.spv.h"
    ;
static const uint32_t kGroupedReduceAtomicSumI32StridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/grouped_reduce_atomic_sum_i32_strided.comp.spv.h"
    ;
static const uint32_t kGroupedReduceAtomicSumF32StridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/grouped_reduce_atomic_sum_f32_strided.comp.spv.h"
    ;
static const uint32_t kGroupedReduceAtomicSumF32StridedCasSpv[] =
#include "taichi/program/vulkan_sort_shaders/grouped_reduce_atomic_sum_f32_strided_cas.comp.spv.h"
    ;
static const uint32_t kGroupedReduceAtomicSumU32StridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/grouped_reduce_atomic_sum_u32_strided.comp.spv.h"
    ;
static const uint32_t kGroupedReduceAtomicSumU64StridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/grouped_reduce_atomic_sum_u64_strided.comp.spv.h"
    ;
static const uint32_t kGroupedReduceAtomicSumI64StridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/grouped_reduce_atomic_sum_i64_strided.comp.spv.h"
    ;
static const uint32_t kGroupedReduceAtomicSumF64StridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/grouped_reduce_atomic_sum_f64_strided.comp.spv.h"
    ;
static const uint32_t kGroupedReduceSumI32Spv[] =
#include "taichi/program/vulkan_sort_shaders/grouped_reduce_sum_i32.comp.spv.h"
    ;
static const uint32_t kGroupedReduceSumF32Spv[] =
#include "taichi/program/vulkan_sort_shaders/grouped_reduce_sum_f32.comp.spv.h"
    ;
static const uint32_t kGroupedReduceSumU32Spv[] =
#include "taichi/program/vulkan_sort_shaders/grouped_reduce_sum_u32.comp.spv.h"
    ;
static const uint32_t kGroupedReduceSumU64Spv[] =
#include "taichi/program/vulkan_sort_shaders/grouped_reduce_sum_u64.comp.spv.h"
    ;
static const uint32_t kGroupedReduceSumI64Spv[] =
#include "taichi/program/vulkan_sort_shaders/grouped_reduce_sum_i64.comp.spv.h"
    ;
static const uint32_t kGroupedReduceSumF64Spv[] =
#include "taichi/program/vulkan_sort_shaders/grouped_reduce_sum_f64.comp.spv.h"
    ;

// Atomic grouped reduction has no bucket scratch. JIT keeps this state in
// its existing bucket cache family; standalone owners retain only this core.
struct VulkanGroupedAtomicCache {
  Device *device{nullptr};
  std::array<std::unique_ptr<Pipeline>, 6> grouped_reduce_zero_strided;
  std::unique_ptr<Pipeline> grouped_reduce_atomic_sum_i32;
  std::unique_ptr<Pipeline> grouped_reduce_atomic_sum_f32;
  std::unique_ptr<Pipeline> grouped_reduce_atomic_sum_u32;
  std::unique_ptr<Pipeline> grouped_reduce_atomic_sum_u64;
  std::unique_ptr<Pipeline> grouped_reduce_atomic_sum_i64;
  std::unique_ptr<Pipeline> grouped_reduce_atomic_sum_f64;
  std::array<std::unique_ptr<Pipeline>, 6> grouped_reduce_atomic_sum_strided;
  std::array<VulkanResourceSetReplayRing<3>, 6>
      grouped_reduce_atomic_ring_bindings;
  std::array<VulkanResourceSetReplayRing<1>, 6>
      grouped_reduce_zero_strided_ring_bindings;
  std::array<VulkanResourceSetReplayRing<3>, 6>
      grouped_reduce_atomic_strided_ring_bindings;
  VulkanCommandReplayCache grouped_reduce_atomic_command_replay;
  VulkanCommandReplayCache grouped_reduce_atomic_strided_command_replay;

  void reset_atomic_binding_replay() {
    for (auto &ring : grouped_reduce_atomic_ring_bindings) {
      ring.reset();
    }
    for (auto &ring : grouped_reduce_zero_strided_ring_bindings) {
      ring.reset();
    }
    for (auto &ring : grouped_reduce_atomic_strided_ring_bindings) {
      ring.reset();
    }
    grouped_reduce_atomic_command_replay.reset();
    grouped_reduce_atomic_strided_command_replay.reset();
  }

  void ensure_pipelines(Device *dev) {
    if (device == dev)
      return;
    reset_atomic_binding_replay();
    for (auto &pipeline : grouped_reduce_zero_strided) {
      pipeline.reset();
    }
    grouped_reduce_atomic_sum_i32.reset();
    grouped_reduce_atomic_sum_f32.reset();
    grouped_reduce_atomic_sum_u32.reset();
    grouped_reduce_atomic_sum_u64.reset();
    grouped_reduce_atomic_sum_i64.reset();
    grouped_reduce_atomic_sum_f64.reset();
    for (auto &pipeline : grouped_reduce_atomic_sum_strided) {
      pipeline.reset();
    }
    device = dev;
  }

  void ensure_grouped_reduce_zero_strided_pipeline(int value_type) {
    if (grouped_reduce_zero_strided[value_type]) {
      return;
    }
    switch (value_type) {
      case 1:
        grouped_reduce_zero_strided[value_type] = create_pipeline(
            device, kGroupedReduceZeroF32StridedSpv,
            "vulkan_grouped_reduce_zero_f32_strided");
        return;
      case 2:
        grouped_reduce_zero_strided[value_type] = create_pipeline(
            device, kGroupedReduceZeroU32StridedSpv,
            "vulkan_grouped_reduce_zero_u32_strided");
        return;
      case 3:
        grouped_reduce_zero_strided[value_type] = create_pipeline(
            device, kGroupedReduceZeroU64StridedSpv,
            "vulkan_grouped_reduce_zero_u64_strided");
        return;
      case 4:
        grouped_reduce_zero_strided[value_type] = create_pipeline(
            device, kGroupedReduceZeroI64StridedSpv,
            "vulkan_grouped_reduce_zero_i64_strided");
        return;
      case 5:
        grouped_reduce_zero_strided[value_type] = create_pipeline(
            device, kGroupedReduceZeroF64StridedSpv,
            "vulkan_grouped_reduce_zero_f64_strided");
        return;
      default:
        grouped_reduce_zero_strided[value_type] = create_pipeline(
            device, kGroupedReduceZeroI32StridedSpv,
            "vulkan_grouped_reduce_zero_i32_strided");
        return;
    }
  }

  Pipeline *grouped_reduce_zero_strided_pipeline(int value_type) const {
    return grouped_reduce_zero_strided[value_type].get();
  }

  Pipeline *grouped_reduce_atomic_pipeline(int value_type) {
    if (value_type == 1) {
      if (!grouped_reduce_atomic_sum_f32) {
        grouped_reduce_atomic_sum_f32 = create_f32_indexed_add_pipeline(
            device, kGroupedReduceAtomicSumF32Spv, kGroupedReduceAtomicSumF32CasSpv,
            "vulkan_grouped_reduce_atomic_sum_f32");
      }
      return grouped_reduce_atomic_sum_f32.get();
    }
    if (value_type == 3) {
      if (!grouped_reduce_atomic_sum_u64) {
        grouped_reduce_atomic_sum_u64 = create_pipeline(
            device, kGroupedReduceAtomicSumU64Spv,
            "vulkan_grouped_reduce_atomic_sum_u64");
      }
      return grouped_reduce_atomic_sum_u64.get();
    }
    if (value_type == 4) {
      if (!grouped_reduce_atomic_sum_i64) {
        grouped_reduce_atomic_sum_i64 = create_pipeline(
            device, kGroupedReduceAtomicSumI64Spv,
            "vulkan_grouped_reduce_atomic_sum_i64");
      }
      return grouped_reduce_atomic_sum_i64.get();
    }
    if (value_type == 5) {
      if (!grouped_reduce_atomic_sum_f64) {
        grouped_reduce_atomic_sum_f64 = create_pipeline(
            device, kGroupedReduceAtomicSumF64Spv,
            "vulkan_grouped_reduce_atomic_sum_f64");
      }
      return grouped_reduce_atomic_sum_f64.get();
    }
    if (value_type == 2) {
      if (!grouped_reduce_atomic_sum_u32) {
        grouped_reduce_atomic_sum_u32 = create_pipeline(
            device, kGroupedReduceAtomicSumU32Spv,
            "vulkan_grouped_reduce_atomic_sum_u32");
      }
      return grouped_reduce_atomic_sum_u32.get();
    }
    if (!grouped_reduce_atomic_sum_i32) {
      grouped_reduce_atomic_sum_i32 =
          create_pipeline(device, kGroupedReduceAtomicSumI32Spv,
                          "vulkan_grouped_reduce_atomic_sum_i32");
    }
    return grouped_reduce_atomic_sum_i32.get();
  }

  void ensure_grouped_reduce_atomic_strided_pipeline(int value_type) {
    if (grouped_reduce_atomic_sum_strided[value_type]) {
      return;
    }
    switch (value_type) {
      case 1:
        grouped_reduce_atomic_sum_strided[value_type] = create_f32_indexed_add_pipeline(
            device, kGroupedReduceAtomicSumF32StridedSpv, kGroupedReduceAtomicSumF32StridedCasSpv,
            "vulkan_grouped_reduce_atomic_sum_f32_strided");
        return;
      case 2:
        grouped_reduce_atomic_sum_strided[value_type] = create_pipeline(
            device, kGroupedReduceAtomicSumU32StridedSpv,
            "vulkan_grouped_reduce_atomic_sum_u32_strided");
        return;
      case 3:
        grouped_reduce_atomic_sum_strided[value_type] = create_pipeline(
            device, kGroupedReduceAtomicSumU64StridedSpv,
            "vulkan_grouped_reduce_atomic_sum_u64_strided");
        return;
      case 4:
        grouped_reduce_atomic_sum_strided[value_type] = create_pipeline(
            device, kGroupedReduceAtomicSumI64StridedSpv,
            "vulkan_grouped_reduce_atomic_sum_i64_strided");
        return;
      case 5:
        grouped_reduce_atomic_sum_strided[value_type] = create_pipeline(
            device, kGroupedReduceAtomicSumF64StridedSpv,
            "vulkan_grouped_reduce_atomic_sum_f64_strided");
        return;
      default:
        grouped_reduce_atomic_sum_strided[value_type] = create_pipeline(
            device, kGroupedReduceAtomicSumI32StridedSpv,
            "vulkan_grouped_reduce_atomic_sum_i32_strided");
        return;
    }
  }

  Pipeline *grouped_reduce_atomic_strided_pipeline(int value_type) const {
    return grouped_reduce_atomic_sum_strided[value_type].get();
  }

  VulkanReplayResourceSet<3> bind_grouped_reduce_atomic_resource_set(
      Program *program,
      int value_type,
      DeviceAllocation keys_alloc,
      uint64_t keys_offset,
      size_t input_bytes,
      DeviceAllocation values_alloc,
      uint64_t values_offset,
      size_t values_bytes,
      DeviceAllocation output_alloc,
      uint64_t output_offset,
      size_t output_bytes) {
    return grouped_reduce_atomic_ring_bindings[value_type].bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 3>{
            rw_buffer_request(keys_alloc, keys_offset, input_bytes),
            rw_buffer_request(values_alloc, values_offset, values_bytes),
            rw_buffer_request(output_alloc, output_offset, output_bytes)});
  }

  VulkanReplayResourceSet<1> bind_grouped_reduce_zero_strided_resource_set(
      Program *program,
      int value_type,
      DeviceAllocation output_alloc,
      size_t output_bytes,
      uint64_t output_offset = 0) {
    return grouped_reduce_zero_strided_ring_bindings[value_type].bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 1>{
            rw_buffer_request(output_alloc, output_offset, output_bytes)});
  }

  VulkanReplayResourceSet<3> bind_grouped_reduce_atomic_strided_resource_set(
      Program *program,
      int value_type,
      DeviceAllocation keys_alloc,
      size_t keys_bytes,
      DeviceAllocation values_alloc,
      size_t values_bytes,
      DeviceAllocation output_alloc,
      size_t output_bytes,
      uint64_t keys_offset = 0,
      uint64_t values_offset = 0,
      uint64_t output_offset = 0) {
    return grouped_reduce_atomic_strided_ring_bindings[value_type].bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 3>{
            rw_buffer_request(keys_alloc, keys_offset, keys_bytes),
            rw_buffer_request(values_alloc, values_offset, values_bytes),
            rw_buffer_request(output_alloc, output_offset, output_bytes)});
  }

};

struct VulkanBucketBuilderCache : VulkanGroupedAtomicCache {
  size_t partial_capacity{0};
  size_t cached_bytes{0};
  DeviceAllocation partial{kDeviceNullAllocation};
  std::unique_ptr<Pipeline> clear_i32;
  std::unique_ptr<Pipeline> count_i32;
  std::unique_ptr<Pipeline> count_private_shared_i32;
  std::unique_ptr<Pipeline> prefix_i32;
  std::unique_ptr<Pipeline> prefix_chunks_i32;
  std::unique_ptr<Pipeline> scatter_i32;
  std::unique_ptr<Pipeline> scatter_f32;
  std::unique_ptr<Pipeline> scatter_u32;
  std::unique_ptr<Pipeline> scatter_raw64;
  std::unique_ptr<Pipeline> scatter_raw_words;
  std::unique_ptr<Pipeline> scatter_private_shared_i32;
  std::unique_ptr<Pipeline> scatter_private_shared_f32;
  std::unique_ptr<Pipeline> scatter_private_shared_u32;
  std::unique_ptr<Pipeline> scatter_private_shared_raw64;
  std::unique_ptr<Pipeline> scatter_private_shared_raw_words;
  std::unique_ptr<Pipeline> grouped_reduce_sum_i32;
  std::unique_ptr<Pipeline> grouped_reduce_sum_f32;
  std::unique_ptr<Pipeline> grouped_reduce_sum_u32;
  std::unique_ptr<Pipeline> grouped_reduce_sum_u64;
  std::unique_ptr<Pipeline> grouped_reduce_sum_i64;
  std::unique_ptr<Pipeline> grouped_reduce_sum_f64;
  std::array<VulkanResourceSetReplayRing<3>, 6>
      grouped_reduce_sum_ring_bindings;
  VulkanResourceSetReplayRing<1> bucket_clear_replay_bindings;
  VulkanResourceSetReplayRing<2> bucket_count_replay_bindings;
  VulkanResourceSetReplayRing<2> bucket_count_private_replay_bindings;
  VulkanResourceSetReplayRing<2> bucket_prefix_replay_bindings;
  VulkanResourceSetReplayRing<2> bucket_prefix_chunks_replay_bindings;
  std::array<VulkanResourceSetReplayRing<4>, 8> bucket_scatter_replay_bindings;
  std::array<VulkanResourceSetReplayRing<5>, 8>
      bucket_scatter_private_replay_bindings;
  VulkanCommandReplayCache bucket_ndarray_command_replay;
  VulkanCommandReplayCache bucket_dense_field_command_replay;
  VulkanCommandReplayCache grouped_reduce_sum_command_replay;

  void reset_bucket_resource_sets() {
    bucket_clear_replay_bindings.reset();
    bucket_count_replay_bindings.reset();
    bucket_count_private_replay_bindings.reset();
    bucket_prefix_replay_bindings.reset();
    bucket_prefix_chunks_replay_bindings.reset();
    for (auto &ring : bucket_scatter_replay_bindings) {
      ring.reset();
    }
    for (auto &ring : bucket_scatter_private_replay_bindings) {
      ring.reset();
    }
    bucket_ndarray_command_replay.reset();
    bucket_dense_field_command_replay.reset();
  }

  void reset_grouped_reduce_binding_replay() {
    reset_atomic_binding_replay();
    for (auto &ring : grouped_reduce_sum_ring_bindings) {
      ring.reset();
    }
    grouped_reduce_sum_command_replay.reset();
  }

  void clear_allocs() {
    reset_bucket_resource_sets();
    reset_grouped_reduce_binding_replay();
    if (device && partial != kDeviceNullAllocation) {
      device->dealloc_memory(partial);
    }
    partial = kDeviceNullAllocation;
    partial_capacity = 0;
    cached_bytes = 0;
  }

  ~VulkanBucketBuilderCache() {
    clear_allocs();
  }

  size_t allocated_bytes() const noexcept {
    return cached_bytes;
  }

  void ensure_pipelines(Device *dev) {
    if (device == dev) {
      return;
    }
    if (device && device != dev) {
      clear_allocs();
      clear_i32.reset();
      count_i32.reset();
      count_private_shared_i32.reset();
      prefix_i32.reset();
      prefix_chunks_i32.reset();
      scatter_i32.reset();
      scatter_f32.reset();
      scatter_u32.reset();
      scatter_raw64.reset();
      scatter_raw_words.reset();
      scatter_private_shared_i32.reset();
      scatter_private_shared_f32.reset();
      scatter_private_shared_u32.reset();
      scatter_private_shared_raw64.reset();
      scatter_private_shared_raw_words.reset();
      grouped_reduce_sum_i32.reset();
      grouped_reduce_sum_f32.reset();
      grouped_reduce_sum_u32.reset();
      grouped_reduce_sum_u64.reset();
      grouped_reduce_sum_i64.reset();
      grouped_reduce_sum_f64.reset();
      reset_grouped_reduce_binding_replay();
      reset_bucket_resource_sets();
    }
    VulkanGroupedAtomicCache::ensure_pipelines(dev);
  }

  Pipeline *bucket_clear_i32_pipeline() {
    if (!clear_i32) {
      clear_i32 =
          create_pipeline(device, kBucketClearI32Spv, "vulkan_bucket_clear_i32");
    }
    return clear_i32.get();
  }

  Pipeline *bucket_count_i32_pipeline() {
    if (!count_i32) {
      count_i32 =
          create_pipeline(device, kBucketCountI32Spv, "vulkan_bucket_count_i32");
    }
    return count_i32.get();
  }

  Pipeline *bucket_count_private_shared_i32_pipeline() {
    if (!count_private_shared_i32) {
      count_private_shared_i32 = create_pipeline(
          device, kBucketCountPrivateSharedI32Spv,
          "vulkan_bucket_count_private_shared_i32");
    }
    return count_private_shared_i32.get();
  }

  Pipeline *bucket_prefix_i32_pipeline() {
    if (!prefix_i32) {
      prefix_i32 = create_pipeline(device, kBucketPrefixI32Spv,
                                   "vulkan_bucket_prefix_i32");
    }
    return prefix_i32.get();
  }

  Pipeline *bucket_prefix_chunks_i32_pipeline() {
    if (!prefix_chunks_i32) {
      prefix_chunks_i32 = create_pipeline(
          device, kBucketPrefixChunksI32Spv,
          "vulkan_bucket_prefix_chunks_i32");
    }
    return prefix_chunks_i32.get();
  }

  Pipeline *bucket_scatter_pipeline(int value_type) {
    if (value_type == 7) {
      if (!scatter_raw_words) {
        scatter_raw_words = create_pipeline(
            device, kBucketScatterRawWordsSpv,
            "vulkan_bucket_scatter_raw_words");
      }
      return scatter_raw_words.get();
    }
    if (value_type == 1) {
      if (!scatter_f32) {
        scatter_f32 = create_pipeline(device, kBucketScatterF32Spv,
                                      "vulkan_bucket_scatter_f32");
      }
      return scatter_f32.get();
    }
    if (value_type == 2) {
      if (!scatter_u32) {
        scatter_u32 = create_pipeline(device, kBucketScatterU32Spv,
                                      "vulkan_bucket_scatter_u32");
      }
      return scatter_u32.get();
    }
    if (value_type == 3 || value_type == 4 || value_type == 5) {
      if (!scatter_raw64) {
        scatter_raw64 = create_pipeline(device, kBucketScatterRaw64Spv,
                                        "vulkan_bucket_scatter_raw64");
      }
      return scatter_raw64.get();
    }
    if (!scatter_i32) {
      scatter_i32 = create_pipeline(device, kBucketScatterI32Spv,
                                    "vulkan_bucket_scatter_i32");
    }
    return scatter_i32.get();
  }

  Pipeline *bucket_scatter_private_pipeline(int value_type) {
    if (value_type == 7) {
      if (!scatter_private_shared_raw_words) {
        scatter_private_shared_raw_words = create_pipeline(
            device, kBucketScatterPrivateSharedRawWordsSpv,
            "vulkan_bucket_scatter_private_shared_raw_words");
      }
      return scatter_private_shared_raw_words.get();
    }
    if (value_type == 1) {
      if (!scatter_private_shared_f32) {
        scatter_private_shared_f32 = create_pipeline(
            device, kBucketScatterPrivateSharedF32Spv,
            "vulkan_bucket_scatter_private_shared_f32");
      }
      return scatter_private_shared_f32.get();
    }
    if (value_type == 2) {
      if (!scatter_private_shared_u32) {
        scatter_private_shared_u32 = create_pipeline(
            device, kBucketScatterPrivateSharedU32Spv,
            "vulkan_bucket_scatter_private_shared_u32");
      }
      return scatter_private_shared_u32.get();
    }
    if (value_type == 3 || value_type == 4 || value_type == 5) {
      if (!scatter_private_shared_raw64) {
        scatter_private_shared_raw64 = create_pipeline(
            device, kBucketScatterPrivateSharedRaw64Spv,
            "vulkan_bucket_scatter_private_shared_raw64");
      }
      return scatter_private_shared_raw64.get();
    }
    if (!scatter_private_shared_i32) {
      scatter_private_shared_i32 = create_pipeline(
          device, kBucketScatterPrivateSharedI32Spv,
          "vulkan_bucket_scatter_private_shared_i32");
    }
    return scatter_private_shared_i32.get();
  }

  const char *bucket_scatter_scope(int value_type) const {
    if (value_type == 7) {
      return "vulkan_bucket_scatter_raw_words";
    }
    if (value_type == 1) {
      return "vulkan_bucket_scatter_f32";
    }
    if (value_type == 2) {
      return "vulkan_bucket_scatter_u32";
    }
    if (value_type == 3 || value_type == 4 || value_type == 5) {
      return "vulkan_bucket_scatter_raw64";
    }
    return "vulkan_bucket_scatter_i32";
  }

  const char *bucket_scatter_private_scope(int value_type) const {
    if (value_type == 7) {
      return "vulkan_bucket_scatter_private_shared_raw_words";
    }
    if (value_type == 1) {
      return "vulkan_bucket_scatter_private_shared_f32";
    }
    if (value_type == 2) {
      return "vulkan_bucket_scatter_private_shared_u32";
    }
    if (value_type == 3 || value_type == 4 || value_type == 5) {
      return "vulkan_bucket_scatter_private_shared_raw64";
    }
    return "vulkan_bucket_scatter_private_shared_i32";
  }

  size_t bucket_scatter_replay_index(int value_type) const {
    if (value_type == 7) {
      return 7;
    }
    if (value_type >= 0 && value_type <= 5) {
      return static_cast<size_t>(value_type);
    }
    return 0;
  }

  VulkanReplayResourceSet<1> bind_bucket_clear_resource_set(
      Program *program, DeviceAllocation offsets_alloc,
      uint64_t offsets_offset, size_t offset_bytes) {
    return bucket_clear_replay_bindings.bind(
        program, device, std::array<VulkanRwBufferBindingRequest, 1>{
            rw_buffer_request(offsets_alloc, offsets_offset, offset_bytes)});
  }

  VulkanReplayResourceSet<2> bind_bucket_count_resource_set(
      Program *program,
      DeviceAllocation keys_alloc,
      uint64_t keys_offset,
      size_t key_bytes,
      DeviceAllocation offsets_alloc,
      uint64_t offsets_offset,
      size_t offset_bytes) {
    return bucket_count_replay_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 2>{
            rw_buffer_request(keys_alloc, keys_offset, key_bytes),
            rw_buffer_request(offsets_alloc, offsets_offset, offset_bytes)});
  }

  VulkanReplayResourceSet<2> bind_bucket_count_private_resource_set(
      Program *program,
      DeviceAllocation keys_alloc,
      uint64_t keys_offset,
      size_t key_bytes,
      DeviceAllocation partial_alloc,
      size_t private_partial_bytes) {
    return bucket_count_private_replay_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 2>{
            rw_buffer_request(keys_alloc, keys_offset, key_bytes),
            rw_buffer_request(partial_alloc, 0, private_partial_bytes)});
  }

  VulkanReplayResourceSet<2> bind_bucket_prefix_resource_set(
      Program *program,
      DeviceAllocation offsets_alloc,
      uint64_t offsets_offset,
      size_t offset_bytes,
      DeviceAllocation cursor_alloc,
      uint64_t cursor_offset,
      size_t cursor_bytes) {
    return bucket_prefix_replay_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 2>{
            rw_buffer_request(offsets_alloc, offsets_offset, offset_bytes),
            rw_buffer_request(cursor_alloc, cursor_offset, cursor_bytes)});
  }

  VulkanReplayResourceSet<2> bind_bucket_prefix_chunks_resource_set(
      Program *program,
      DeviceAllocation partial_alloc,
      size_t private_partial_bytes,
      DeviceAllocation offsets_alloc,
      uint64_t offsets_offset,
      size_t offset_bytes) {
    return bucket_prefix_chunks_replay_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 2>{
            rw_buffer_request(partial_alloc, 0, private_partial_bytes),
            rw_buffer_request(offsets_alloc, offsets_offset, offset_bytes)});
  }

  VulkanReplayResourceSet<4> bind_bucket_scatter_resource_set(
      Program *program,
      int value_type,
      DeviceAllocation keys_alloc,
      uint64_t keys_offset,
      size_t key_bytes,
      DeviceAllocation values_alloc,
      uint64_t values_offset,
      size_t value_bytes,
      DeviceAllocation cursor_alloc,
      uint64_t cursor_offset,
      size_t cursor_bytes,
      DeviceAllocation output_alloc,
      uint64_t output_offset, size_t output_bytes) {
    auto &bindings =
        bucket_scatter_replay_bindings[bucket_scatter_replay_index(value_type)];
    return bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 4>{
            rw_buffer_request(keys_alloc, keys_offset, key_bytes),
            rw_buffer_request(values_alloc, values_offset, value_bytes),
            rw_buffer_request(cursor_alloc, cursor_offset, cursor_bytes),
            rw_buffer_request(output_alloc, output_offset, output_bytes)});
  }

  VulkanReplayResourceSet<5> bind_bucket_scatter_private_resource_set(
      Program *program,
      int value_type,
      DeviceAllocation keys_alloc,
      uint64_t keys_offset,
      size_t key_bytes,
      DeviceAllocation values_alloc,
      uint64_t values_offset,
      size_t value_bytes,
      DeviceAllocation partial_alloc,
      size_t private_partial_bytes,
      DeviceAllocation offsets_alloc,
      uint64_t offsets_offset,
      size_t offset_bytes,
      DeviceAllocation output_alloc,
      uint64_t output_offset, size_t output_bytes) {
    auto &bindings = bucket_scatter_private_replay_bindings
        [bucket_scatter_replay_index(value_type)];
    return bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 5>{
            rw_buffer_request(keys_alloc, keys_offset, key_bytes),
            rw_buffer_request(values_alloc, values_offset, value_bytes),
            rw_buffer_request(partial_alloc, 0, private_partial_bytes),
            rw_buffer_request(offsets_alloc, offsets_offset, offset_bytes),
            rw_buffer_request(output_alloc, output_offset, output_bytes)});
  }

  Pipeline *grouped_reduce_sum_pipeline(int value_type) {
    switch (value_type) {
      case 1:
        if (!grouped_reduce_sum_f32) {
          grouped_reduce_sum_f32 = create_pipeline(
              device, kGroupedReduceSumF32Spv, "vulkan_grouped_reduce_sum_f32");
        }
        return grouped_reduce_sum_f32.get();
      case 2:
        if (!grouped_reduce_sum_u32) {
          grouped_reduce_sum_u32 = create_pipeline(
              device, kGroupedReduceSumU32Spv, "vulkan_grouped_reduce_sum_u32");
        }
        return grouped_reduce_sum_u32.get();
      case 3:
        if (!grouped_reduce_sum_u64) {
          grouped_reduce_sum_u64 = create_pipeline(
              device, kGroupedReduceSumU64Spv, "vulkan_grouped_reduce_sum_u64");
        }
        return grouped_reduce_sum_u64.get();
      case 4:
        if (!grouped_reduce_sum_i64) {
          grouped_reduce_sum_i64 = create_pipeline(
              device, kGroupedReduceSumI64Spv, "vulkan_grouped_reduce_sum_i64");
        }
        return grouped_reduce_sum_i64.get();
      case 5:
        if (!grouped_reduce_sum_f64) {
          grouped_reduce_sum_f64 = create_pipeline(
              device, kGroupedReduceSumF64Spv, "vulkan_grouped_reduce_sum_f64");
        }
        return grouped_reduce_sum_f64.get();
      default:
        if (!grouped_reduce_sum_i32) {
          grouped_reduce_sum_i32 = create_pipeline(
              device, kGroupedReduceSumI32Spv, "vulkan_grouped_reduce_sum_i32");
        }
        return grouped_reduce_sum_i32.get();
    }
  }

  const char *grouped_reduce_sum_scope(int value_type) const {
    switch (value_type) {
      case 1:
        return "vulkan_grouped_reduce_sum_f32";
      case 2:
        return "vulkan_grouped_reduce_sum_u32";
      case 3:
        return "vulkan_grouped_reduce_sum_u64";
      case 4:
        return "vulkan_grouped_reduce_sum_i64";
      case 5:
        return "vulkan_grouped_reduce_sum_f64";
      default:
        return "vulkan_grouped_reduce_sum_i32";
    }
  }

  VulkanReplayResourceSet<3> bind_grouped_reduce_sum_resource_set(
      Program *program,
      int value_type,
      DeviceAllocation offsets_alloc,
      size_t offset_bytes,
      DeviceAllocation scratch_alloc,
      size_t scratch_bytes,
      DeviceAllocation output_alloc,
      size_t output_bytes) {
    return grouped_reduce_sum_ring_bindings[value_type].bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 3>{
            rw_buffer_request(offsets_alloc, 0, offset_bytes),
            rw_buffer_request(scratch_alloc, 0, scratch_bytes),
            rw_buffer_request(output_alloc, 0, output_bytes)});
  }

  DeviceAllocation alloc_storage(size_t bytes) {
    DeviceAllocation alloc{kDeviceNullAllocation};
    Device::AllocParams params;
    params.size = bytes;
    params.usage = AllocUsage::Storage;
    RhiResult res = device->allocate_memory(params, &alloc);
    TI_ERROR_IF(res != RhiResult::success,
                "Failed to allocate Vulkan bucket builder workspace: "
                "RhiResult({})",
                res);
    return alloc;
  }

  bool needs_workspace_realloc(size_t bytes) const {
    return partial_capacity < bytes;
  }

  void ensure_workspace(size_t bytes) {
    if (bytes == 0 || !needs_workspace_realloc(bytes)) {
      return;
    }
    clear_allocs();
    partial = alloc_storage(bytes);
    partial_capacity = bytes;
    cached_bytes = bytes;
  }
};

auto get_bucket_builder_cache(Program *program, Device *device) {
  // Bucket construction and grouped reduction intentionally share pipelines
  // and scratch. Keep one arena entry so reporting does not double-count it.
  return acquire_vulkan_cache<VulkanBucketBuilderCache>(
      program, PrimitiveWorkspaceFamily::bucket,
      [device](auto &cache) { cache.ensure_pipelines(device); });
}

struct VulkanPreparedBucket {
  VulkanPreparedCommand command;
  size_t workspace_bytes;
};

gfx::VulkanBucketBuilderPolicy vulkan_bucket_policy_from_environment() {
  const auto preference = [](const char *name, int fallback) {
    return static_cast<uint64_t>(
        std::max(0, get_environ_config(name, fallback)));
  };
  return {get_environ_config("TI_VULKAN_BUCKET_BUILDER_PRIVATE", 1) != 0,
          preference("TI_VULKAN_BUCKET_BUILDER_PRIVATE_MIN_N", 65536),
          preference("TI_VULKAN_BUCKET_BUILDER_PRIVATE_MAX_BINS", 1024),
          preference("TI_VULKAN_BUCKET_BUILDER_PRIVATE_MAX_BYTES",
                     4 * 1024 * 1024)};
}

size_t vulkan_bucket_private_bytes(
    Device &device,
    size_t n,
    size_t bins,
    const gfx::VulkanBucketBuilderPolicy &policy) {
  // 4096 is the private shader's shared-memory array extent. Larger bin sets
  // use the direct strategy; the public operation has no such capacity cap.
  if (!n || !policy.private_enabled || n < policy.private_min_items ||
      bins > policy.private_max_bins || bins > 4096 || !bins)
    return 0;
  const auto chunks = n / 2048 + (n % 2048 != 0);
  if (bins > SIZE_MAX / 4 / chunks)
    return 0;
  const auto bytes = chunks * bins * 4;
  return bytes <= policy.private_max_bytes &&
                 bytes <= device.get_storage_buffer_binding_limits().max_range
             ? bytes
             : 0;
}

VulkanPreparedBucket prepare_vulkan_bucket(
    Program *program,
    Device *device,
    VulkanBucketBuilderCache &cache,
    gfx::VulkanBucketBuilderView keys,
    gfx::VulkanBucketBuilderView values,
    gfx::VulkanBucketBuilderView offsets,
    gfx::VulkanBucketBuilderView output,
    DevicePtr cursor,
    size_t n,
    size_t bins,
    size_t item_bytes,
    int value_type,
    const gfx::VulkanBucketBuilderPolicy &policy) {
  TI_ERROR_IF(n > INT32_MAX || !bins || bins > INT32_MAX || value_type < 0 ||
                  value_type > 5 || !item_bytes || item_bytes % 4,
              "Vulkan bucket builder has an invalid type or i32 count.");
  const auto scalar_bytes = vulkan_scan_value_type_size(value_type);
  TI_ERROR_IF(item_bytes % scalar_bytes,
              "Vulkan bucket payload must contain whole scalar elements.");
  const auto scatter_type = item_bytes == scalar_bytes ? value_type : 7;
  const auto address_unit = scatter_type == 7 ? 4 : scalar_bytes;
  const auto destination = vulkan_indexed_buffer_view(
      device, offsets.pointer, bins + 1, 4, offsets.stride, 4);
  VulkanIndexedBufferView index{kDeviceNullPtr, 0, 0},
      source{kDeviceNullPtr, 0, 0}, target{kDeviceNullPtr, 0, 0},
      cursors{kDeviceNullPtr, 0, 0};
  const auto private_bytes =
      vulkan_bucket_private_bytes(*device, n, bins, policy);
  const bool use_private = private_bytes != 0;
  if (n) {
    index =
        vulkan_indexed_buffer_view(device, keys.pointer, n, 4, keys.stride, 4);
    source = vulkan_indexed_buffer_view(device, values.pointer, n, item_bytes,
                                        values.stride, address_unit);
    target = vulkan_indexed_buffer_view(device, output.pointer, n, item_bytes,
                                        output.stride, address_unit);
    if (!use_private)
      cursors = vulkan_indexed_buffer_view(device, cursor, bins, 4, 4, 4);
    else
      // Prefix skips cursor writes in the private strategy. Bind valid owned
      // storage for its unused descriptor, avoiding a separate allocation.
      cursors = destination;
  }
  cache.ensure_pipelines(device);
  if (private_bytes && cache.needs_workspace_realloc(private_bytes)) {
    if (program && cache.partial != kDeviceNullAllocation)
      program->synchronize();
    cache.ensure_workspace(private_bytes);
  }
  const auto partial = use_private ? cache.partial : kDeviceNullAllocation;
  const auto chunks = static_cast<uint32_t>(n / 2048 + (n % 2048 != 0));
  // Keep this layout synchronized with bucket_params.glsl (14 uint32 words).
  const std::array<uint32_t, 14> params{
      static_cast<uint32_t>(n),
      static_cast<uint32_t>(bins),
      chunks,
      static_cast<uint32_t>(item_bytes / 4),
      index.offset,
      n ? static_cast<uint32_t>(keys.stride / 4) : 0,
      source.offset,
      n ? static_cast<uint32_t>(values.stride / address_unit) : 0,
      target.offset,
      n ? static_cast<uint32_t>(output.stride / address_unit) : 0,
      destination.offset,
      static_cast<uint32_t>(offsets.stride / 4),
      cursors.offset,
      n && !use_private ? 1u : 0u};
  Pipeline *clear = nullptr, *count = nullptr, *prefix = nullptr,
           *prefix_chunks = nullptr, *scatter = nullptr;
  ShaderResourceSet *clear_set = nullptr, *count_set = nullptr,
                    *prefix_set = nullptr, *prefix_chunks_set = nullptr,
                    *scatter_set = nullptr;
  const bool fill_offsets = offsets.stride == 4;
  if (!use_private && !fill_offsets) {
    clear = cache.bucket_clear_i32_pipeline();
    clear_set = cache
                    .bind_bucket_clear_resource_set(
                        program, destination.binding,
                        destination.binding.offset, destination.bytes)
                    .bindings;
  }
  if (n) {
    prefix = cache.bucket_prefix_i32_pipeline();
    prefix_set = cache
                     .bind_bucket_prefix_resource_set(
                         program, destination.binding,
                         destination.binding.offset, destination.bytes,
                         cursors.binding, cursors.binding.offset, cursors.bytes)
                     .bindings;
    if (use_private) {
      count = cache.bucket_count_private_shared_i32_pipeline();
      prefix_chunks = cache.bucket_prefix_chunks_i32_pipeline();
      scatter = cache.bucket_scatter_private_pipeline(scatter_type);
      count_set = cache
                      .bind_bucket_count_private_resource_set(
                          program, index.binding, index.binding.offset,
                          index.bytes, partial, private_bytes)
                      .bindings;
      prefix_chunks_set =
          cache
              .bind_bucket_prefix_chunks_resource_set(
                  program, partial, private_bytes, destination.binding,
                  destination.binding.offset, destination.bytes)
              .bindings;
      scatter_set =
          cache
              .bind_bucket_scatter_private_resource_set(
                  program, scatter_type, index.binding, index.binding.offset,
                  index.bytes, source.binding, source.binding.offset,
                  source.bytes, partial, private_bytes, destination.binding,
                  destination.binding.offset, destination.bytes, target.binding,
                  target.binding.offset, target.bytes)
              .bindings;
    } else {
      count = cache.bucket_count_i32_pipeline();
      scatter = cache.bucket_scatter_pipeline(scatter_type);
      count_set = cache
                      .bind_bucket_count_resource_set(
                          program, index.binding, index.binding.offset,
                          index.bytes, destination.binding,
                          destination.binding.offset, destination.bytes)
                      .bindings;
      scatter_set =
          cache
              .bind_bucket_scatter_resource_set(
                  program, scatter_type, index.binding, index.binding.offset,
                  index.bytes, source.binding, source.binding.offset,
                  source.bytes, cursors.binding, cursors.binding.offset,
                  cursors.bytes, target.binding, target.binding.offset,
                  target.bytes)
              .bindings;
    }
  }
  const bool profile = program && program->profiler;
  const auto count_scope = use_private
                               ? "vulkan_bucket_count_private_shared_i32"
                               : "vulkan_bucket_count_i32";
  const auto scatter_scope =
      use_private ? cache.bucket_scatter_private_scope(scatter_type)
                  : cache.bucket_scatter_scope(scatter_type);
  const auto groups = [](size_t items) {
    return static_cast<uint32_t>(items / kBlockSize +
                                 (items % kBlockSize != 0));
  };
  const auto count_groups = use_private ? chunks : groups(n);
  const auto offset_groups = groups(bins + 1), bin_groups = groups(bins);
  auto record = [=](Device *, CommandList *commands) {
    auto launch = [&](Pipeline *pipeline, ShaderResourceSet *bindings,
                      uint32_t total, const char *scope) {
      const auto columns = std::min(total, uint32_t{65535});
      const auto rows = total / columns + (total % columns != 0);
      dispatch_pipeline_with_push_constants(
          commands, pipeline, bindings, params.data(), sizeof(params), columns,
          rows, 1, profile ? scope : nullptr);
    };
    if (use_private) {
      launch(count, count_set, count_groups, count_scope);
      commands->buffer_barrier(partial);
      launch(prefix_chunks, prefix_chunks_set, bin_groups,
             "vulkan_bucket_prefix_chunks_i32");
      commands->buffer_barrier(partial);
      commands->buffer_barrier(destination.binding, destination.bytes);
    } else {
      if (fill_offsets)
        commands->buffer_fill(offsets.pointer, (bins + 1) * 4, 0);
      else
        launch(clear, clear_set, offset_groups, "vulkan_bucket_clear_i32");
      commands->buffer_barrier(destination.binding, destination.bytes);
      if (!n)
        return;
      launch(count, count_set, count_groups, count_scope);
      commands->buffer_barrier(destination.binding, destination.bytes);
    }
    launch(prefix, prefix_set, 1, "vulkan_bucket_prefix_i32");
    commands->buffer_barrier(destination.binding, destination.bytes);
    if (!use_private)
      commands->buffer_barrier(cursors.binding, cursors.bytes);
    launch(scatter, scatter_set, count_groups, scatter_scope);
    commands->buffer_barrier(target.binding, target.bytes);
  };
  VulkanCommandReplayKey key;
  key.push(0x10052);
  key.push(scatter_type);
  key.push(use_private);
  key.push(fill_offsets);
  for (const auto &view : {index, source, destination, target, cursors}) {
    if (view.bytes)
      push_vulkan_command_key_range(key, view.binding, view.binding.offset,
                                    view.bytes);
    else
      key.push(0);
  }
  if (use_private)
    push_vulkan_command_key_range(key, partial, 0, private_bytes);
  for (auto word : params)
    key.push(word);
  for (auto *pipeline : {clear, count, prefix, prefix_chunks, scatter})
    key.push_ptr(pipeline);
  for (auto *bindings :
       {clear_set, count_set, prefix_set, prefix_chunks_set, scatter_set})
    key.push_ptr(bindings);
  return {{record, key}, use_private ? cache.cached_bytes : 0};
}

class FixedVulkanBucket final : public NativeOperation {
 public:
  FixedVulkanBucket(Device &device,
                    gfx::VulkanBucketBuilderView keys,
                    gfx::VulkanBucketBuilderView values,
                    gfx::VulkanBucketBuilderView offsets,
                    gfx::VulkanBucketBuilderView output,
                    size_t n,
                    size_t bins,
                    size_t item_bytes,
                    int value_type,
                    const gfx::VulkanBucketBuilderPolicy &policy,
                    std::vector<DeviceAllocation> buffers)
      : device_(device), buffers_(std::move(buffers)) {
    DevicePtr cursor = kDeviceNullPtr;
    if (n && !vulkan_bucket_private_bytes(device, n, bins, policy)) {
      Device::AllocParams allocation{};
      allocation.size = bins * 4;
      allocation.usage = AllocUsage::Storage;
      auto memory = device.allocate_memory_unique(allocation);
      TI_ERROR_IF(memory.second != RhiResult::success,
                  "Failed to allocate fixed Vulkan bucket cursor.");
      cursor_ = std::move(memory.first);
      cursor = cursor_->get_ptr();
      buffers_.push_back(*cursor_);
      cursor_bytes_ = allocation.size;
    }
    prepared_ = prepare_vulkan_bucket(nullptr, &device, cache_, keys, values,
                                      offsets, output, cursor, n, bins,
                                      item_bytes, value_type, policy);
    if (cache_.partial != kDeviceNullAllocation)
      buffers_.push_back(cache_.partial);
  }
  Arch arch() const override {
    return Arch::vulkan;
  }
  Device &device() const override {
    return device_;
  }
  size_t workspace_bytes() const override {
    return cursor_bytes_ + prepared_.workspace_bytes;
  }
  void record_vulkan(Device *device, CommandList *commands) override {
    prepared_.command.record(device, commands);
  }
  NativeVulkanRecordingRequirements vulkan_recording_requirements()
      const override {
    NativeVulkanRecordingRequirements result;
    result.buffers = buffers_;
    return result;
  }

 private:
  Device &device_;
  std::vector<DeviceAllocation> buffers_;
  DeviceAllocationUnique cursor_;
  size_t cursor_bytes_{0};
  VulkanBucketBuilderCache cache_;
  VulkanPreparedBucket prepared_;
};

VulkanPreparedCommand prepare_vulkan_grouped_reduce(
    Program *program,
    Device *device,
    VulkanGroupedAtomicCache &cache,
    gfx::VulkanGroupedReduceView keys,
    gfx::VulkanGroupedReduceView values,
    gfx::VulkanGroupedReduceView output,
    size_t n,
    size_t num_groups,
    int value_type) {
  TI_ERROR_IF(!vulkan_scatter_add_type_available(device->get_caps(), value_type),
              "Vulkan grouped reduce value type is unavailable.");
  TI_ERROR_IF(!num_groups || n > UINT32_MAX || num_groups > UINT32_MAX,
              "Vulkan grouped reduce requires nonempty output and uint32 counts.");
  const auto width = vulkan_scan_value_type_size(value_type);
  const auto destination = vulkan_indexed_buffer_view(
      device, output.pointer, num_groups, width, output.stride, width);
  VulkanIndexedBufferView index{kDeviceNullPtr, 0, 0};
  VulkanIndexedBufferView source{kDeviceNullPtr, 0, 0};
  if (n) {
    index = vulkan_indexed_buffer_view(device, keys.pointer, n, 4, keys.stride, 4);
    source = vulkan_indexed_buffer_view(device, values.pointer, n, width,
                                       values.stride, width);
  }
  // Complete view qualification before creating any pipeline or descriptor.
  cache.ensure_pipelines(device);
  const bool fill_output = output.stride == width;
  const bool reduce_dense = fill_output && !destination.offset &&
                            !index.offset && !source.offset &&
                            keys.stride == 4 && values.stride == width;
  Pipeline *zero_pipeline = nullptr;
  ShaderResourceSet *zero_bindings = nullptr;
  if (!fill_output) {
    cache.ensure_grouped_reduce_zero_strided_pipeline(value_type);
    zero_pipeline = cache.grouped_reduce_zero_strided_pipeline(value_type);
    zero_bindings = cache.bind_grouped_reduce_zero_strided_resource_set(
        program, value_type, destination.binding, destination.bytes,
        destination.binding.offset).bindings;
  }
  Pipeline *atomic_pipeline = nullptr;
  ShaderResourceSet *atomic_bindings = nullptr;
  // Zero-sized sources must not produce zero-range Vulkan descriptors.
  if (n) {
    if (reduce_dense) {
      atomic_pipeline = cache.grouped_reduce_atomic_pipeline(value_type);
      atomic_bindings = cache.bind_grouped_reduce_atomic_resource_set(
          program, value_type, index.binding, index.binding.offset, index.bytes,
          source.binding, source.binding.offset, source.bytes,
          destination.binding, destination.binding.offset, destination.bytes).bindings;
    } else {
      cache.ensure_grouped_reduce_atomic_strided_pipeline(value_type);
      atomic_pipeline = cache.grouped_reduce_atomic_strided_pipeline(value_type);
      atomic_bindings = cache.bind_grouped_reduce_atomic_strided_resource_set(
          program, value_type, index.binding, index.bytes, source.binding,
          source.bytes, destination.binding, destination.bytes,
          index.binding.offset, source.binding.offset,
          destination.binding.offset).bindings;
    }
  }
  const std::array<uint32_t, 3> zero_params{
      static_cast<uint32_t>(num_groups), destination.offset,
      static_cast<uint32_t>(output.stride / width)};
  const std::array<uint32_t, 8> reduce_params{
      static_cast<uint32_t>(n), index.offset,
      n ? static_cast<uint32_t>(keys.stride / 4) : 0, source.offset,
      n ? static_cast<uint32_t>(values.stride / width) : 0,
      static_cast<uint32_t>(num_groups), destination.offset,
      static_cast<uint32_t>(output.stride / width)};
  const auto zero_groups = static_cast<uint32_t>(
      num_groups / kBlockSize + (num_groups % kBlockSize != 0));
  const auto reduce_groups = static_cast<uint32_t>(
      n / kBlockSize + (n % kBlockSize != 0));
  const bool profile = program && program->profiler;
  auto record = [destination, output, num_groups, width,
                 zero_pipeline, zero_bindings, atomic_pipeline,
                 atomic_bindings, fill_output, reduce_dense, zero_params,
                 reduce_params, zero_groups, reduce_groups, profile](
                    Device *, CommandList *commands) {
    const char *zero_scope = profile ? "vulkan_grouped_reduce_zero" : nullptr;
    if (fill_output)
      // The logical pointer excludes any descriptor-alignment prefix. Fill
      // only this output, preserving adjacent fields in the same allocation.
      commands->buffer_fill(output.pointer, num_groups * width, 0);
    else
      dispatch_pipeline_with_push_constants(
          commands, zero_pipeline, zero_bindings, zero_params.data(),
          sizeof(zero_params), zero_groups, 1, 1, zero_scope);
    commands->buffer_barrier(destination.binding, destination.bytes);
    if (!reduce_groups)
      return;
    const char *sum_scope = profile ? "vulkan_grouped_reduce_atomic_sum" : nullptr;
    if (reduce_dense)
      dispatch_pipeline(commands, atomic_pipeline, atomic_bindings,
                        reduce_groups, 1, 1, sum_scope);
    else
      dispatch_pipeline_with_push_constants(
          commands, atomic_pipeline, atomic_bindings, reduce_params.data(),
          sizeof(reduce_params), reduce_groups, 1, 1, sum_scope);
    commands->buffer_barrier(destination.binding, destination.bytes);
  };
  VulkanCommandReplayKey key;
  key.push(0x10051);
  key.push(value_type);
  key.push(fill_output);
  key.push(reduce_dense);
  for (const auto &view : {index, source, destination}) {
    if (view.bytes)
      push_vulkan_command_key_range(key, view.binding, view.binding.offset,
                                    view.bytes);
    else
      key.push(0);
  }
  for (const auto word : reduce_params)
    key.push(word);
  key.push_ptr(zero_pipeline);
  key.push_ptr(zero_bindings);
  key.push_ptr(atomic_pipeline);
  key.push_ptr(atomic_bindings);
  return {record, key};
}

void submit_vulkan_grouped_reduce(Program *program,
                                  Device *device,
                                  VulkanCommandReplayCache &replay,
                                  const VulkanPreparedCommand &prepared) {
  if (!replay.submit_or_record(program, device, prepared.key,
                               program->profiler != nullptr, prepared.record))
    program->enqueue_compute_op_lambda(prepared.record, {});
}
}  // namespace

namespace gfx {
std::shared_ptr<NativeOperation> prepare_vulkan_bucket_builder_operation(
    Device &device,
    VulkanBucketBuilderView keys,
    VulkanBucketBuilderView values,
    VulkanBucketBuilderView offsets,
    VulkanBucketBuilderView output,
    size_t count,
    size_t bins,
    size_t item_bytes,
    int value_type,
    const VulkanBucketBuilderPolicy &policy) {
  TI_ERROR_IF(count > INT32_MAX || !bins || bins > INT32_MAX ||
                  value_type < 0 || value_type > 5 || !item_bytes ||
                  item_bytes % 4,
              "Vulkan bucket builder has an invalid type or i32 count.");
  std::vector<DeviceAllocation> buffers;
  auto qualify = [&](VulkanBucketBuilderView view, size_t n, size_t width) {
    TI_ERROR_IF(view.pointer.device != &device || view.stride < width ||
                    n - 1 > (SIZE_MAX - width) / view.stride,
                "Vulkan bucket builder has an invalid owner or byte range.");
    validate_native_shader_storage(Arch::vulkan, view.pointer);
    buffers.push_back(view.pointer);
    return resolve_native_storage_range(Arch::vulkan, view.pointer,
                                        (n - 1) * view.stride + width);
  };
  std::vector<NativeStorageRange> reads;
  std::vector<NativeStorageRange> writes{qualify(offsets, bins + 1, 4)};
  if (count) {
    reads.push_back(qualify(keys, count, 4));
    reads.push_back(qualify(values, count, item_bytes));
    writes.push_back(qualify(output, count, item_bytes));
    validate_native_read_write_disjoint({writes[0]}, {writes[1]});
  }
  validate_native_read_write_disjoint(reads, writes);
  return std::make_shared<FixedVulkanBucket>(
      device, keys, values, offsets, output, count, bins, item_bytes,
      value_type, policy, std::move(buffers));
}

std::shared_ptr<NativeOperation> prepare_vulkan_grouped_reduce_operation(
    Device &device,
    VulkanGroupedReduceView keys,
    VulkanGroupedReduceView values,
    VulkanGroupedReduceView output,
    size_t count,
    size_t groups,
    int value_type) {
  TI_ERROR_IF(!vulkan_scatter_add_type_available(device.get_caps(), value_type) ||
                  !groups || count > UINT32_MAX || groups > UINT32_MAX,
              "Vulkan grouped reduce has an invalid type or count.");
  const auto width = vulkan_scan_value_type_size(value_type);
  std::vector<DeviceAllocation> buffers;
  auto qualify = [&](VulkanGroupedReduceView view, size_t n, size_t scalar_bytes) {
    TI_ERROR_IF(view.pointer.device != &device || view.stride < scalar_bytes ||
                    n - 1 > (SIZE_MAX - scalar_bytes) / view.stride,
                "Vulkan grouped reduce has an invalid owner or byte range.");
    validate_native_shader_storage(Arch::vulkan, view.pointer);
    buffers.push_back(view.pointer);
    return resolve_native_storage_range(
        Arch::vulkan, view.pointer, (n - 1) * view.stride + scalar_bytes);
  };
  const auto write = qualify(output, groups, width);
  std::vector<NativeStorageRange> reads;
  if (count) {
    reads.push_back(qualify(keys, count, 4));
    reads.push_back(qualify(values, count, width));
  }
  validate_native_read_write_disjoint(reads, {write});
  return std::make_shared<FixedVulkanPreparedOperation<VulkanGroupedAtomicCache>>(
      device, std::move(buffers), [&](VulkanGroupedAtomicCache &cache) {
        return prepare_vulkan_grouped_reduce(nullptr, &device, cache, keys,
                                             values, output, count, groups,
                                             value_type);
      });
}
}  // namespace gfx

bool Program::vulkan_bucket_builder_available() const {
  return compile_config().arch == Arch::vulkan;
}

bool Program::vulkan_grouped_reduce_available() const {
  return compile_config().arch == Arch::vulkan;
}

bool Program::vulkan_grouped_reduce_value_type_available(int value_type) const {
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

bool Program::vulkan_grouped_reduce_atomic_value_type_available(
    int value_type) const {
  return vulkan_scatter_add_value_type_available(value_type);
}

std::size_t Program::vulkan_grouped_reduce_i32_atomic_ndarray(Ndarray *keys,
                                                              Ndarray *values,
                                                              Ndarray *output,
                                                              int op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  return vulkan_grouped_reduce_atomic_ndarray(keys, values, output, 0, op);
}

std::size_t Program::vulkan_grouped_reduce_atomic_ndarray(Ndarray *keys,
                                                          Ndarray *values,
                                                          Ndarray *output,
                                                          int value_type,
                                                          int op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native grouped reduce is only available on Vulkan.");
  TI_ERROR_IF(!keys || !values || !output,
              "Vulkan native grouped reduce received a null ndarray.");
  TI_ERROR_IF(keys->shape.size() != 1 || values->shape.size() != 1 ||
                  output->shape.size() != 1,
              "Vulkan native grouped reduce expects 1D ndarrays.");
  TI_ERROR_IF(keys->get_nelement() != values->get_nelement(),
              "Vulkan native grouped reduce keys and values sizes differ.");
  TI_ERROR_IF(output->get_nelement() == 0,
              "Vulkan native grouped reduce output must contain at least one group.");
  TI_ERROR_IF(!vulkan_grouped_reduce_atomic_value_type_available(value_type),
              "Vulkan native grouped reduce does not support the requested "
              "value type.");
  const size_t value_size = vulkan_scan_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0, "Unsupported Vulkan grouped reduce value type.");
  TI_ERROR_IF(keys->get_element_size() != sizeof(int32_t) ||
                  values->get_element_size() != value_size ||
                  output->get_element_size() != value_size,
              "Vulkan native grouped reduce dtype does not match the "
              "requested value type.");
  TI_ERROR_IF(op != 0, "Vulkan native grouped reduce currently supports only sum.");
  const size_t n = keys->get_nelement();
  const size_t num_groups = output->get_nelement();
  TI_ERROR_IF(n > static_cast<size_t>(std::numeric_limits<uint32_t>::max()) ||
                  num_groups >
                      static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native grouped reduce input is too large for u32 dispatch.");

  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(!device, "Vulkan native grouped reduce requires a compute device.");
  auto cache_lease = get_bucket_builder_cache(this, device);
  auto &cache = *cache_lease;
  const auto prepared = prepare_vulkan_grouped_reduce(
      this, device, cache, {keys->ndarray_alloc_.get_ptr(0), sizeof(int32_t)},
      {values->ndarray_alloc_.get_ptr(0), value_size},
      {output->ndarray_alloc_.get_ptr(0), value_size}, n, num_groups, value_type);
  submit_vulkan_grouped_reduce(this, device,
                                cache.grouped_reduce_atomic_command_replay,
                                prepared);
  return 0;
}

std::size_t Program::vulkan_grouped_reduce_atomic_dense_field(
    SNode *keys,
    SNode *values,
    SNode *output,
    int value_type,
    std::size_t n,
    std::size_t num_groups,
    int op) {
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native dense field grouped reduce is only available on "
              "Vulkan.");
  TI_ERROR_IF(!keys || !values || !output,
              "Vulkan native dense field grouped reduce received a null field.");
  TI_ERROR_IF(num_groups == 0,
              "Vulkan native dense field grouped reduce output must contain at "
              "least one group.");
  TI_ERROR_IF(!vulkan_grouped_reduce_atomic_value_type_available(value_type),
              "Vulkan native dense field grouped reduce does not support the "
              "requested value type.");
  const size_t value_size = vulkan_scan_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "Vulkan native dense field grouped reduce received an "
              "unsupported value type.");
  DevicePtr keys_ptr = get_dense_field_device_ptr(keys);
  DevicePtr values_ptr = get_dense_field_device_ptr(values);
  DevicePtr output_ptr = get_dense_field_device_ptr(output);
  const size_t keys_stride = get_dense_field_stride(keys, sizeof(int32_t));
  const size_t values_stride = get_dense_field_stride(values, value_size);
  const size_t output_stride = get_dense_field_stride(output, value_size);
  TI_ERROR_IF(keys_stride != sizeof(int32_t) ||
                  values_stride != value_size ||
                  output_stride != value_size,
              "Vulkan native dense field grouped reduce requires contiguous "
              "keys, values, and output fields.");
  TI_ERROR_IF(op != 0,
              "Vulkan native dense field grouped reduce currently supports "
              "only sum.");
  TI_ERROR_IF(n > static_cast<size_t>(std::numeric_limits<uint32_t>::max()) ||
                  num_groups >
                      static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native dense field grouped reduce input is too large for "
              "u32 dispatch.");

  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(device == nullptr,
              "Vulkan native dense field grouped reduce requires a compute "
              "device.");
  auto cache_lease = get_bucket_builder_cache(this, device);
  auto &cache = *cache_lease;
  const auto prepared = prepare_vulkan_grouped_reduce(
      this, device, cache, {keys_ptr, keys_stride}, {values_ptr, values_stride},
      {output_ptr, output_stride}, n, num_groups, value_type);
  submit_vulkan_grouped_reduce(this, device,
                                cache.grouped_reduce_atomic_command_replay,
                                prepared);
  return 0;
}

std::size_t Program::vulkan_grouped_reduce_atomic_member_ndarray(
    Ndarray *keys,
    Ndarray *values,
    Ndarray *output,
    int value_type,
    std::size_t offset,
    std::size_t stride,
    int op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  return vulkan_grouped_reduce_atomic_strided_ndarray(
      keys, values, output, value_type, offset, stride, 0,
      vulkan_scan_value_type_size(value_type), op);
}

std::size_t Program::vulkan_grouped_reduce_atomic_strided_ndarray(
    Ndarray *keys,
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
  return vulkan_grouped_reduce_atomic_strided_keys_ndarray(
      keys, values, output, value_type, 0, sizeof(int32_t), values_offset,
      values_stride, output_offset, output_stride, op);
}

std::size_t Program::vulkan_grouped_reduce_atomic_strided_keys_ndarray(
    Ndarray *keys,
    Ndarray *values,
    Ndarray *output,
    int value_type,
    std::size_t keys_offset,
    std::size_t keys_stride,
    std::size_t values_offset,
    std::size_t values_stride,
    std::size_t output_offset,
    std::size_t output_stride,
    int op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native strided grouped reduce is only available on "
              "Vulkan.");
  check_vulkan_grouped_reduce_strided_keys_request(
      keys, values, output, value_type, keys_offset, keys_stride,
      values_offset, values_stride, output_offset, output_stride, op);
  TI_ERROR_IF(!vulkan_grouped_reduce_atomic_value_type_available(value_type),
              "Vulkan native strided grouped reduce does not support the "
              "requested value type.");
  const size_t value_size = vulkan_scan_value_type_size(value_type);
  TI_ERROR_IF(value_size == 0,
              "Unsupported Vulkan strided grouped reduce value type.");
  const size_t n = keys->get_nelement();
  const size_t num_groups = output->get_nelement();
  TI_ERROR_IF(n > static_cast<size_t>(std::numeric_limits<uint32_t>::max()) ||
                  num_groups >
                      static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native strided grouped reduce input is too large for "
              "u32 dispatch.");

  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(device == nullptr,
              "Vulkan native strided grouped reduce requires a compute "
              "device.");
  auto cache_lease = get_bucket_builder_cache(this, device);
  auto &cache = *cache_lease;
  const auto prepared = prepare_vulkan_grouped_reduce(
      this, device, cache, {keys->ndarray_alloc_.get_ptr(keys_offset), keys_stride},
      {values->ndarray_alloc_.get_ptr(values_offset), values_stride},
      {output->ndarray_alloc_.get_ptr(output_offset), output_stride}, n,
      num_groups, value_type);
  submit_vulkan_grouped_reduce(
      this, device, cache.grouped_reduce_atomic_strided_command_replay, prepared);
  return cache.partial_capacity;
}

bool Program::vulkan_bucket_builder_value_type_available(int value_type) const {
  return compile_config().arch == Arch::vulkan && value_type >= 0 &&
         value_type <= 5;
}

std::size_t Program::vulkan_bucket_builder_i32_ndarray(Ndarray *keys,
                                                       Ndarray *values,
                                                       Ndarray *offsets,
                                                       Ndarray *output,
                                                       Ndarray *cursor) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  return vulkan_bucket_builder_ndarray(keys, values, offsets, output, cursor,
                                       0);
}

std::size_t Program::vulkan_bucket_builder_ndarray(Ndarray *keys,
                                                   Ndarray *values,
                                                   Ndarray *offsets,
                                                   Ndarray *output,
                                                   Ndarray *cursor,
                                                   int value_type) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native bucket builder is only available on Vulkan.");
  TI_ERROR_IF(!keys || !values || !offsets || !output || !cursor,
              "Vulkan native bucket builder received a null ndarray.");
  TI_ERROR_IF(keys->shape.size() != 1 || values->shape.size() != 1 ||
                  offsets->shape.size() != 1 || output->shape.size() != 1 ||
                  cursor->shape.size() != 1,
              "Vulkan native bucket builder expects 1D ndarrays.");
  TI_ERROR_IF(keys->get_nelement() != values->get_nelement(),
              "Vulkan native bucket builder keys and values sizes differ.");
  TI_ERROR_IF(
      offsets->get_nelement() < 2,
      "Vulkan native bucket builder offsets must contain num_bins + 1 items.");
  const size_t n = keys->get_nelement();
  const size_t num_bins = offsets->get_nelement() - 1;
  TI_ERROR_IF(cursor->get_nelement() < num_bins,
              "Vulkan native bucket builder cursor is smaller than num_bins.");
  TI_ERROR_IF(
      output->get_nelement() < n,
      "Vulkan native bucket builder output is smaller than input values.");
  TI_ERROR_IF(
      !vulkan_bucket_builder_value_type_available(value_type),
      "Vulkan native bucket builder received an unsupported value type.");
  const size_t item_bytes = values->get_element_size();
  TI_ERROR_IF(
      keys->get_element_size() != sizeof(int32_t) ||
          offsets->get_element_size() != sizeof(int32_t) || item_bytes == 0 ||
          item_bytes % sizeof(uint32_t) != 0 ||
          output->get_element_size() != item_bytes ||
          cursor->get_element_size() != sizeof(int32_t),
      "Vulkan native bucket builder dtype does not match value type or "
      "keys/offsets/cursor are not i32, or payload is not 4-byte aligned.");
  TI_ERROR_IF(
      n > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
          num_bins > static_cast<size_t>(std::numeric_limits<int32_t>::max()),
      "Vulkan native bucket builder input is too large for i32 offsets.");

  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(!device,
              "Vulkan native bucket builder requires a compute device.");

  auto cache_lease = get_bucket_builder_cache(this, device);
  auto &cache = *cache_lease;
  const auto prepared = prepare_vulkan_bucket(
      this, device, cache, {keys->ndarray_alloc_.get_ptr(), 4},
      {values->ndarray_alloc_.get_ptr(), item_bytes},
      {offsets->ndarray_alloc_.get_ptr(), 4},
      {output->ndarray_alloc_.get_ptr(), item_bytes},
      cursor->ndarray_alloc_.get_ptr(), n, num_bins, item_bytes, value_type,
      vulkan_bucket_policy_from_environment());
  if (!cache.bucket_ndarray_command_replay.submit_or_record(
          this, device, prepared.command.key, profiler != nullptr,
          prepared.command.record))
    enqueue_compute_op_lambda(prepared.command.record, {});
  return prepared.workspace_bytes;
}

std::size_t Program::vulkan_bucket_builder_dense_field(SNode *keys,
                                                       SNode *values,
                                                       SNode *offsets,
                                                       SNode *output,
                                                       Ndarray *cursor,
                                                       int value_type,
                                                       std::size_t n,
                                                       std::size_t num_bins) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native dense field bucket builder is only available on "
              "Vulkan.");
  TI_ERROR_IF(
      !keys || !values || !offsets || !output || !cursor,
      "Vulkan native dense field bucket builder received a null input.");
  TI_ERROR_IF(num_bins == 0,
              "Vulkan native dense field bucket builder expects at least one "
              "bucket.");
  TI_ERROR_IF(cursor->shape.size() != 1 || cursor->get_nelement() < num_bins ||
                  cursor->get_element_size() != sizeof(int32_t),
              "Vulkan native dense field bucket builder cursor must be a 1D "
              "i32 ndarray with at least num_bins items.");
  TI_ERROR_IF(!vulkan_bucket_builder_value_type_available(value_type),
              "Vulkan native dense field bucket builder received an "
              "unsupported value type.");
  const size_t item_bytes = vulkan_scan_value_type_size(value_type);
  TI_ERROR_IF(item_bytes == 0,
              "Vulkan native dense field bucket builder received an "
              "unsupported value type.");
  DevicePtr keys_ptr = get_dense_field_device_ptr(keys);
  DevicePtr values_ptr = get_dense_field_device_ptr(values);
  DevicePtr offsets_ptr = get_dense_field_device_ptr(offsets);
  DevicePtr output_ptr = get_dense_field_device_ptr(output);
  const size_t keys_stride = get_dense_field_stride(keys, sizeof(int32_t));
  const size_t values_stride = get_dense_field_stride(values, item_bytes);
  const size_t offsets_stride =
      get_dense_field_stride(offsets, sizeof(int32_t));
  const size_t output_stride = get_dense_field_stride(output, item_bytes);
  TI_ERROR_IF(keys_stride != sizeof(int32_t) || values_stride != item_bytes ||
                  offsets_stride != sizeof(int32_t) ||
                  output_stride != item_bytes,
              "Vulkan native dense field bucket builder requires contiguous "
              "keys, values, offsets, and output fields.");
  TI_ERROR_IF(
      n > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
          num_bins > static_cast<size_t>(std::numeric_limits<int32_t>::max()),
      "Vulkan native dense field bucket builder input is too large for "
      "i32 offsets.");

  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(device == nullptr,
              "Vulkan native dense field bucket builder requires a compute "
              "device.");

  auto cache_lease = get_bucket_builder_cache(this, device);
  auto &cache = *cache_lease;
  const auto prepared = prepare_vulkan_bucket(
      this, device, cache, {keys_ptr, keys_stride}, {values_ptr, values_stride},
      {offsets_ptr, offsets_stride}, {output_ptr, output_stride},
      cursor->ndarray_alloc_.get_ptr(), n, num_bins, item_bytes, value_type,
      vulkan_bucket_policy_from_environment());
  if (!cache.bucket_dense_field_command_replay.submit_or_record(
          this, device, prepared.command.key, profiler != nullptr,
          prepared.command.record))
    enqueue_compute_op_lambda(prepared.command.record, {});
  return prepared.workspace_bytes;
}

std::size_t Program::vulkan_grouped_reduce_i32_ndarray(Ndarray *keys,
                                                       Ndarray *values,
                                                       Ndarray *output,
                                                       Ndarray *offsets,
                                                       Ndarray *scratch,
                                                       Ndarray *cursor,
                                                       int op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  return vulkan_grouped_reduce_ndarray(keys, values, output, offsets, scratch,
                                       cursor, 0, op);
}

std::size_t Program::vulkan_grouped_reduce_ndarray(Ndarray *keys,
                                                   Ndarray *values,
                                                   Ndarray *output,
                                                   Ndarray *offsets,
                                                   Ndarray *scratch,
                                                   Ndarray *cursor,
                                                   int value_type,
                                                   int op) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native grouped reduce is only available on Vulkan.");
  TI_ERROR_IF(!keys || !values || !output || !offsets || !scratch || !cursor,
              "Vulkan native grouped reduce received a null ndarray.");
  TI_ERROR_IF(keys->shape.size() != 1 || values->shape.size() != 1 ||
                  output->shape.size() != 1 || offsets->shape.size() != 1 ||
                  scratch->shape.size() != 1 || cursor->shape.size() != 1,
              "Vulkan native grouped reduce expects 1D ndarrays.");
  TI_ERROR_IF(keys->get_nelement() != values->get_nelement(),
              "Vulkan native grouped reduce keys and values sizes differ.");
  TI_ERROR_IF(output->get_nelement() == 0,
              "Vulkan native grouped reduce output must contain at least one group.");
  const size_t n = keys->get_nelement();
  const size_t num_groups = output->get_nelement();
  TI_ERROR_IF(offsets->get_nelement() < num_groups + 1,
              "Vulkan native grouped reduce offsets must contain num_groups + 1 items.");
  TI_ERROR_IF(scratch->get_nelement() < n,
              "Vulkan native grouped reduce scratch is smaller than input values.");
  TI_ERROR_IF(cursor->get_nelement() < num_groups,
              "Vulkan native grouped reduce cursor is smaller than num_groups.");
  TI_ERROR_IF(!vulkan_grouped_reduce_value_type_available(value_type),
              "Vulkan native grouped reduce received an unsupported value type.");
  const bool value_is_64bit =
      value_type == 3 || value_type == 4 || value_type == 5;
  const size_t value_size =
      value_is_64bit ? sizeof(uint64_t) : sizeof(uint32_t);
  TI_ERROR_IF(keys->get_element_size() != sizeof(int32_t) ||
                  values->get_element_size() != value_size ||
                  output->get_element_size() != value_size ||
                  offsets->get_element_size() != sizeof(int32_t) ||
                  scratch->get_element_size() != value_size ||
                  cursor->get_element_size() != sizeof(int32_t),
              "Vulkan native grouped reduce value type or i32 metadata size mismatch.");
  TI_ERROR_IF(op != 0, "Vulkan native grouped reduce currently supports only sum.");
  TI_ERROR_IF(n > static_cast<size_t>(std::numeric_limits<uint32_t>::max()) ||
                  num_groups >
                      static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native grouped reduce input is too large for u32 dispatch.");

  std::size_t bucket_workspace =
      vulkan_bucket_builder_ndarray(keys, values, offsets, scratch, cursor,
                                    value_type);
  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(!device, "Vulkan native grouped reduce requires a compute device.");
  auto cache_lease = get_bucket_builder_cache(this, device);
  auto &cache = *cache_lease;
  const DeviceAllocation offsets_alloc = offsets->ndarray_alloc_;
  const DeviceAllocation scratch_alloc = scratch->ndarray_alloc_;
  const DeviceAllocation output_alloc = output->ndarray_alloc_;
  const size_t offset_bytes = (num_groups + 1) * sizeof(int32_t);
  const size_t scratch_bytes = n * value_size;
  const size_t output_bytes = num_groups * value_size;
  Pipeline *pipeline = cache.grouped_reduce_sum_pipeline(value_type);
  ShaderResourceSet *bindings =
      cache
          .bind_grouped_reduce_sum_resource_set(
              this, value_type, offsets_alloc, offset_bytes, scratch_alloc,
              scratch_bytes, output_alloc, output_bytes)
          .bindings;
  const char *reduce_scope = cache.grouped_reduce_sum_scope(value_type);
  TI_ERROR_IF(!pipeline,
              "Vulkan native grouped reduce could not find a sum pipeline.");
  const uint32_t groups = static_cast<uint32_t>(num_groups);
  const bool profiler_scopes = profiler != nullptr;
  auto record_grouped_reduce_sum =
      [offsets_alloc, scratch_alloc, output_alloc, offset_bytes, scratch_bytes,
       output_bytes, pipeline, bindings, groups, reduce_scope,
       profiler_scopes](Device * /*op_device*/, CommandList *cmdlist) {
        dispatch_pipeline(cmdlist, pipeline, bindings, groups, 1, 1,
                          profiler_scopes ? reduce_scope : nullptr);
        cmdlist->buffer_barrier(output_alloc);
      };
  VulkanCommandReplayKey command_key;
  command_key.push(23);
  command_key.push(static_cast<uint64_t>(value_type));
  command_key.push(offsets_alloc.alloc_id);
  command_key.push(vulkan_allocation_generation(offsets_alloc));
  command_key.push(static_cast<uint64_t>(offset_bytes));
  command_key.push(scratch_alloc.alloc_id);
  command_key.push(vulkan_allocation_generation(scratch_alloc));
  command_key.push(static_cast<uint64_t>(scratch_bytes));
  command_key.push(output_alloc.alloc_id);
  command_key.push(vulkan_allocation_generation(output_alloc));
  command_key.push(static_cast<uint64_t>(output_bytes));
  command_key.push(groups);
  command_key.push_ptr(pipeline);
  command_key.push_ptr(bindings);
  if (!cache.grouped_reduce_sum_command_replay.submit_or_record(
          this, device, command_key, profiler_scopes,
          record_grouped_reduce_sum)) {
    enqueue_compute_op_lambda(record_grouped_reduce_sum, {});
  }
  return bucket_workspace;
}

}  // namespace taichi::lang

#endif  // TI_WITH_VULKAN
