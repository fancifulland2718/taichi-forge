#include "taichi/program/primitives/vulkan/vulkan_primitive_support.h"

#if defined(TI_WITH_VULKAN)

namespace taichi::lang {
using namespace vulkan_primitive_detail;

namespace {
static const uint32_t kScanI32BlockSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_i32_block.comp.spv.h"
    ;
static const uint32_t kScanI32BlockStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_i32_block_strided.comp.spv.h"
    ;
static const uint32_t kScanI32BlockSubgroupSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_i32_block_subgroup.comp.spv.h"
    ;
static const uint32_t kScanI32AddSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_i32_add.comp.spv.h"
    ;
static const uint32_t kScanI32AddStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_i32_add_strided.comp.spv.h"
    ;
static const uint32_t kScanI32SmallSubgroupSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_i32_small_subgroup.comp.spv.h"
    ;
static const uint32_t kScanI32SmallSubgroupStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_i32_small_subgroup_strided.comp.spv.h"
    ;
static const uint32_t kScanF32BlockSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_f32_block.comp.spv.h"
    ;
static const uint32_t kScanF32BlockStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_f32_block_strided.comp.spv.h"
    ;
static const uint32_t kScanF32BlockSubgroupSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_f32_block_subgroup.comp.spv.h"
    ;
static const uint32_t kScanF32AddSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_f32_add.comp.spv.h"
    ;
static const uint32_t kScanF32AddStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_f32_add_strided.comp.spv.h"
    ;
static const uint32_t kScanF32SmallSubgroupSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_f32_small_subgroup.comp.spv.h"
    ;
static const uint32_t kScanF32SmallSubgroupStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_f32_small_subgroup_strided.comp.spv.h"
    ;
static const uint32_t kScanU32BlockSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_u32_block.comp.spv.h"
    ;
static const uint32_t kScanU32BlockStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_u32_block_strided.comp.spv.h"
    ;
static const uint32_t kScanU32BlockSubgroupSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_u32_block_subgroup.comp.spv.h"
    ;
static const uint32_t kScanU32AddSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_u32_add.comp.spv.h"
    ;
static const uint32_t kScanU32AddStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_u32_add_strided.comp.spv.h"
    ;
static const uint32_t kScanU32SmallSubgroupSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_u32_small_subgroup.comp.spv.h"
    ;
static const uint32_t kScanU32SmallSubgroupStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_u32_small_subgroup_strided.comp.spv.h"
    ;
static const uint32_t kScanU64BlockSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_u64_block.comp.spv.h"
    ;
static const uint32_t kScanU64BlockStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_u64_block_strided.comp.spv.h"
    ;
static const uint32_t kScanU64AddSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_u64_add.comp.spv.h"
    ;
static const uint32_t kScanU64AddStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_u64_add_strided.comp.spv.h"
    ;
static const uint32_t kScanI64BlockSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_i64_block.comp.spv.h"
    ;
static const uint32_t kScanI64BlockStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_i64_block_strided.comp.spv.h"
    ;
static const uint32_t kScanI64AddSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_i64_add.comp.spv.h"
    ;
static const uint32_t kScanI64AddStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_i64_add_strided.comp.spv.h"
    ;
static const uint32_t kScanF64BlockSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_f64_block.comp.spv.h"
    ;
static const uint32_t kScanF64BlockStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_f64_block_strided.comp.spv.h"
    ;
static const uint32_t kScanF64AddSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_f64_add.comp.spv.h"
    ;
static const uint32_t kScanF64AddStridedSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_f64_add_strided.comp.spv.h"
    ;
static const uint32_t kScanI32BlockReverseSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_i32_block_reverse.comp.spv.h"
    ;
static const uint32_t kScanI32BlockStridedReverseSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_i32_block_strided_reverse.comp.spv.h"
    ;
static const uint32_t kScanI32AddReverseSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_i32_add_reverse.comp.spv.h"
    ;
static const uint32_t kScanI32AddStridedReverseSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_i32_add_strided_reverse.comp.spv.h"
    ;
static const uint32_t kScanI32SmallSubgroupReverseSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_i32_small_subgroup_reverse.comp.spv.h"
    ;
static const uint32_t kScanI32SmallSubgroupStridedReverseSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_i32_small_subgroup_strided_reverse.comp.spv.h"
    ;
static const uint32_t kScanF32BlockReverseSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_f32_block_reverse.comp.spv.h"
    ;
static const uint32_t kScanF32BlockStridedReverseSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_f32_block_strided_reverse.comp.spv.h"
    ;
static const uint32_t kScanF32AddReverseSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_f32_add_reverse.comp.spv.h"
    ;
static const uint32_t kScanF32AddStridedReverseSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_f32_add_strided_reverse.comp.spv.h"
    ;
static const uint32_t kScanF32SmallSubgroupReverseSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_f32_small_subgroup_reverse.comp.spv.h"
    ;
static const uint32_t kScanF32SmallSubgroupStridedReverseSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_f32_small_subgroup_strided_reverse.comp.spv.h"
    ;
static const uint32_t kScanU32BlockReverseSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_u32_block_reverse.comp.spv.h"
    ;
static const uint32_t kScanU32BlockStridedReverseSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_u32_block_strided_reverse.comp.spv.h"
    ;
static const uint32_t kScanU32AddReverseSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_u32_add_reverse.comp.spv.h"
    ;
static const uint32_t kScanU32AddStridedReverseSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_u32_add_strided_reverse.comp.spv.h"
    ;
static const uint32_t kScanU32SmallSubgroupReverseSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_u32_small_subgroup_reverse.comp.spv.h"
    ;
static const uint32_t kScanU32SmallSubgroupStridedReverseSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_u32_small_subgroup_strided_reverse.comp.spv.h"
    ;
static const uint32_t kScanU64BlockReverseSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_u64_block_reverse.comp.spv.h"
    ;
static const uint32_t kScanU64BlockStridedReverseSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_u64_block_strided_reverse.comp.spv.h"
    ;
static const uint32_t kScanU64AddReverseSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_u64_add_reverse.comp.spv.h"
    ;
static const uint32_t kScanU64AddStridedReverseSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_u64_add_strided_reverse.comp.spv.h"
    ;
static const uint32_t kScanI64BlockReverseSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_i64_block_reverse.comp.spv.h"
    ;
static const uint32_t kScanI64BlockStridedReverseSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_i64_block_strided_reverse.comp.spv.h"
    ;
static const uint32_t kScanI64AddReverseSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_i64_add_reverse.comp.spv.h"
    ;
static const uint32_t kScanI64AddStridedReverseSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_i64_add_strided_reverse.comp.spv.h"
    ;
static const uint32_t kScanF64BlockReverseSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_f64_block_reverse.comp.spv.h"
    ;
static const uint32_t kScanF64BlockStridedReverseSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_f64_block_strided_reverse.comp.spv.h"
    ;
static const uint32_t kScanF64AddReverseSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_f64_add_reverse.comp.spv.h"
    ;
static const uint32_t kScanF64AddStridedReverseSpv[] =
#include "taichi/program/vulkan_sort_shaders/scan_f64_add_strided_reverse.comp.spv.h"
    ;
static const uint32_t kCompactI32FlagsSpv[] =
#include "taichi/program/vulkan_sort_shaders/compact_i32_flags.comp.spv.h"
    ;
static const uint32_t kCompactI32FlagsOffsetSpv[] =
#include "taichi/program/vulkan_sort_shaders/compact_i32_flags_offset.comp.spv.h"
    ;
static const uint32_t kCompactI32ScatterSpv[] =
#include "taichi/program/vulkan_sort_shaders/compact_i32_scatter.comp.spv.h"
    ;
static const uint32_t kCompactI32ScatterOffsetSpv[] =
#include "taichi/program/vulkan_sort_shaders/compact_i32_scatter_offset.comp.spv.h"
    ;
static const uint32_t kCompactI32ScatterPacketSpv[] =
#include "taichi/program/vulkan_sort_shaders/compact_i32_scatter_packet.comp.spv.h"
    ;

struct VulkanScanStridedSpvSet {
  const uint32_t *block_spv;
  size_t block_bytes;
  const uint32_t *add_spv;
  size_t add_bytes;
  const uint32_t *small_spv;
  size_t small_bytes;
  const char *dtype_name;
};

struct VulkanScanReverseSpvSet {
  const uint32_t *block_spv;
  size_t block_bytes;
  const uint32_t *block_strided_spv;
  size_t block_strided_bytes;
  const uint32_t *add_spv;
  size_t add_bytes;
  const uint32_t *add_strided_spv;
  size_t add_strided_bytes;
  const uint32_t *small_spv;
  size_t small_bytes;
  const uint32_t *small_strided_spv;
  size_t small_strided_bytes;
  const char *dtype_name;
};

const VulkanScanStridedSpvSet &vulkan_scan_strided_spv_set(int value_type) {
  static const VulkanScanStridedSpvSet sets[] = {
      {kScanI32BlockStridedSpv, sizeof(kScanI32BlockStridedSpv),
       kScanI32AddStridedSpv, sizeof(kScanI32AddStridedSpv),
       kScanI32SmallSubgroupStridedSpv,
       sizeof(kScanI32SmallSubgroupStridedSpv), "i32"},
      {kScanF32BlockStridedSpv, sizeof(kScanF32BlockStridedSpv),
       kScanF32AddStridedSpv, sizeof(kScanF32AddStridedSpv),
       kScanF32SmallSubgroupStridedSpv,
       sizeof(kScanF32SmallSubgroupStridedSpv), "f32"},
      {kScanU32BlockStridedSpv, sizeof(kScanU32BlockStridedSpv),
       kScanU32AddStridedSpv, sizeof(kScanU32AddStridedSpv),
       kScanU32SmallSubgroupStridedSpv,
       sizeof(kScanU32SmallSubgroupStridedSpv), "u32"},
      {kScanU64BlockStridedSpv, sizeof(kScanU64BlockStridedSpv),
       kScanU64AddStridedSpv, sizeof(kScanU64AddStridedSpv), nullptr, 0,
       "u64"},
      {kScanI64BlockStridedSpv, sizeof(kScanI64BlockStridedSpv),
       kScanI64AddStridedSpv, sizeof(kScanI64AddStridedSpv), nullptr, 0,
       "i64"},
      {kScanF64BlockStridedSpv, sizeof(kScanF64BlockStridedSpv),
       kScanF64AddStridedSpv, sizeof(kScanF64AddStridedSpv), nullptr, 0,
       "f64"},
  };
  TI_ERROR_IF(value_type < 0 || value_type >= 6,
              "Unsupported Vulkan strided scan value type.");
  return sets[value_type];
}

const VulkanScanReverseSpvSet &vulkan_scan_reverse_spv_set(int value_type) {
  static const VulkanScanReverseSpvSet sets[] = {
      {kScanI32BlockReverseSpv, sizeof(kScanI32BlockReverseSpv),
       kScanI32BlockStridedReverseSpv,
       sizeof(kScanI32BlockStridedReverseSpv), kScanI32AddReverseSpv,
       sizeof(kScanI32AddReverseSpv), kScanI32AddStridedReverseSpv,
       sizeof(kScanI32AddStridedReverseSpv), kScanI32SmallSubgroupReverseSpv,
       sizeof(kScanI32SmallSubgroupReverseSpv),
       kScanI32SmallSubgroupStridedReverseSpv,
       sizeof(kScanI32SmallSubgroupStridedReverseSpv), "i32"},
      {kScanF32BlockReverseSpv, sizeof(kScanF32BlockReverseSpv),
       kScanF32BlockStridedReverseSpv,
       sizeof(kScanF32BlockStridedReverseSpv), kScanF32AddReverseSpv,
       sizeof(kScanF32AddReverseSpv), kScanF32AddStridedReverseSpv,
       sizeof(kScanF32AddStridedReverseSpv), kScanF32SmallSubgroupReverseSpv,
       sizeof(kScanF32SmallSubgroupReverseSpv),
       kScanF32SmallSubgroupStridedReverseSpv,
       sizeof(kScanF32SmallSubgroupStridedReverseSpv), "f32"},
      {kScanU32BlockReverseSpv, sizeof(kScanU32BlockReverseSpv),
       kScanU32BlockStridedReverseSpv,
       sizeof(kScanU32BlockStridedReverseSpv), kScanU32AddReverseSpv,
       sizeof(kScanU32AddReverseSpv), kScanU32AddStridedReverseSpv,
       sizeof(kScanU32AddStridedReverseSpv), kScanU32SmallSubgroupReverseSpv,
       sizeof(kScanU32SmallSubgroupReverseSpv),
       kScanU32SmallSubgroupStridedReverseSpv,
       sizeof(kScanU32SmallSubgroupStridedReverseSpv), "u32"},
      {kScanU64BlockReverseSpv, sizeof(kScanU64BlockReverseSpv),
       kScanU64BlockStridedReverseSpv,
       sizeof(kScanU64BlockStridedReverseSpv), kScanU64AddReverseSpv,
       sizeof(kScanU64AddReverseSpv), kScanU64AddStridedReverseSpv,
       sizeof(kScanU64AddStridedReverseSpv), nullptr, 0, nullptr, 0, "u64"},
      {kScanI64BlockReverseSpv, sizeof(kScanI64BlockReverseSpv),
       kScanI64BlockStridedReverseSpv,
       sizeof(kScanI64BlockStridedReverseSpv), kScanI64AddReverseSpv,
       sizeof(kScanI64AddReverseSpv), kScanI64AddStridedReverseSpv,
       sizeof(kScanI64AddStridedReverseSpv), nullptr, 0, nullptr, 0, "i64"},
      {kScanF64BlockReverseSpv, sizeof(kScanF64BlockReverseSpv),
       kScanF64BlockStridedReverseSpv,
       sizeof(kScanF64BlockStridedReverseSpv), kScanF64AddReverseSpv,
       sizeof(kScanF64AddReverseSpv), kScanF64AddStridedReverseSpv,
       sizeof(kScanF64AddStridedReverseSpv), nullptr, 0, nullptr, 0, "f64"},
  };
  TI_ERROR_IF(value_type < 0 || value_type >= 6,
              "Unsupported Vulkan reverse scan value type.");
  return sets[value_type];
}

struct VulkanScanCache {
  Device *device{nullptr};
  size_t capacity{0};
  size_t cached_bytes{0};
  DeviceAllocation workspace{kDeviceNullAllocation};
  DeviceAllocation dummy_sums{kDeviceNullAllocation};
  DeviceAllocation params{kDeviceNullAllocation};
  size_t dummy_sums_capacity{0};
  size_t params_capacity{0};
  std::unique_ptr<Pipeline> scan_i32_block;
  std::unique_ptr<Pipeline> scan_i32_block_subgroup;
  std::unique_ptr<Pipeline> scan_i32_add;
  std::unique_ptr<Pipeline> scan_i32_small_subgroup;
  std::unique_ptr<Pipeline> scan_f32_block;
  std::unique_ptr<Pipeline> scan_f32_block_subgroup;
  std::unique_ptr<Pipeline> scan_f32_add;
  std::unique_ptr<Pipeline> scan_f32_small_subgroup;
  std::unique_ptr<Pipeline> scan_u32_block;
  std::unique_ptr<Pipeline> scan_u32_block_subgroup;
  std::unique_ptr<Pipeline> scan_u32_add;
  std::unique_ptr<Pipeline> scan_u32_small_subgroup;
  std::unique_ptr<Pipeline> scan_u64_block;
  std::unique_ptr<Pipeline> scan_u64_add;
  std::unique_ptr<Pipeline> scan_i64_block;
  std::unique_ptr<Pipeline> scan_i64_add;
  std::unique_ptr<Pipeline> scan_f64_block;
  std::unique_ptr<Pipeline> scan_f64_add;
  std::array<std::unique_ptr<Pipeline>, 6> scan_block_strided;
  std::array<std::unique_ptr<Pipeline>, 6> scan_add_strided;
  std::array<std::unique_ptr<Pipeline>, 3> scan_small_strided;
  std::array<std::unique_ptr<Pipeline>, 6> scan_block_reverse;
  std::array<std::unique_ptr<Pipeline>, 6> scan_add_reverse;
  std::array<std::unique_ptr<Pipeline>, 3> scan_small_reverse;
  std::array<std::unique_ptr<Pipeline>, 6> scan_block_strided_reverse;
  std::array<std::unique_ptr<Pipeline>, 6> scan_add_strided_reverse;
  std::array<std::unique_ptr<Pipeline>, 3> scan_small_strided_reverse;
  bool subgroup_scan_enabled{false};
  VulkanResourceSetRing scan_small_bindings;
  VulkanResourceSetRing scan_small_strided_bindings;
  VulkanResourceSetRing scan_block_bindings;
  VulkanResourceSetRing scan_block_strided_bindings_ring;
  VulkanResourceSetRing scan_add_bindings;
  VulkanResourceSetRing scan_add_strided_bindings_ring;
  VulkanCommandReplayCache scan_command_replay;

  void reset_resource_sets() {
    scan_command_replay.reset();
    scan_small_bindings.reset();
    scan_small_strided_bindings.reset();
    scan_block_bindings.reset();
    scan_block_strided_bindings_ring.reset();
    scan_add_bindings.reset();
    scan_add_strided_bindings_ring.reset();
  }

  void reset_pipelines() {
    scan_i32_block.reset();
    scan_i32_block_subgroup.reset();
    scan_i32_add.reset();
    scan_i32_small_subgroup.reset();
    scan_f32_block.reset();
    scan_f32_block_subgroup.reset();
    scan_f32_add.reset();
    scan_f32_small_subgroup.reset();
    scan_u32_block.reset();
    scan_u32_block_subgroup.reset();
    scan_u32_add.reset();
    scan_u32_small_subgroup.reset();
    scan_u64_block.reset();
    scan_u64_add.reset();
    scan_i64_block.reset();
    scan_i64_add.reset();
    scan_f64_block.reset();
    scan_f64_add.reset();
    for (auto &pipeline : scan_block_strided) {
      pipeline.reset();
    }
    for (auto &pipeline : scan_add_strided) {
      pipeline.reset();
    }
    for (auto &pipeline : scan_small_strided) {
      pipeline.reset();
    }
    for (auto &pipeline : scan_block_reverse) {
      pipeline.reset();
    }
    for (auto &pipeline : scan_add_reverse) {
      pipeline.reset();
    }
    for (auto &pipeline : scan_small_reverse) {
      pipeline.reset();
    }
    for (auto &pipeline : scan_block_strided_reverse) {
      pipeline.reset();
    }
    for (auto &pipeline : scan_add_strided_reverse) {
      pipeline.reset();
    }
    for (auto &pipeline : scan_small_strided_reverse) {
      pipeline.reset();
    }
    reset_resource_sets();
  }

  void clear_allocs() {
    reset_resource_sets();
    if (device && workspace != kDeviceNullAllocation) {
      device->dealloc_memory(workspace);
    }
    if (device && dummy_sums != kDeviceNullAllocation) {
      device->dealloc_memory(dummy_sums);
    }
    if (device && params != kDeviceNullAllocation) {
      device->dealloc_memory(params);
    }
    workspace = kDeviceNullAllocation;
    dummy_sums = kDeviceNullAllocation;
    params = kDeviceNullAllocation;
    dummy_sums_capacity = 0;
    params_capacity = 0;
    capacity = 0;
    cached_bytes = 0;
  }

  ~VulkanScanCache() {
    clear_allocs();
  }

  void ensure_device(Device *dev) {
    if (device == dev) {
      return;
    }
    if (device && device != dev) {
      clear_allocs();
      reset_pipelines();
    }
    const auto caps = check_primitive_workgroup(dev, "scan");
    subgroup_scan_enabled =
        get_environ_config("TI_VULKAN_SCAN_ENABLE_SUBGROUP", 0) != 0 &&
        !caps.scan_error();
    device = dev;
  }

  void ensure_scan_add_pipeline(Device *dev, int value_type) {
    ensure_device(dev);
    switch (value_type) {
      case 0:
        if (!scan_i32_add) {
          scan_i32_add =
              create_pipeline(dev, kScanI32AddSpv, "vulkan_scan_i32_add");
        }
        return;
      case 1:
        if (!scan_f32_add) {
          scan_f32_add =
              create_pipeline(dev, kScanF32AddSpv, "vulkan_scan_f32_add");
        }
        return;
      case 2:
        if (!scan_u32_add) {
          scan_u32_add =
              create_pipeline(dev, kScanU32AddSpv, "vulkan_scan_u32_add");
        }
        return;
      case 3:
        if (!scan_u64_add) {
          scan_u64_add =
              create_pipeline(dev, kScanU64AddSpv, "vulkan_scan_u64_add");
        }
        return;
      case 4:
        if (!scan_i64_add) {
          scan_i64_add =
              create_pipeline(dev, kScanI64AddSpv, "vulkan_scan_i64_add");
        }
        return;
      case 5:
        if (!scan_f64_add) {
          scan_f64_add =
              create_pipeline(dev, kScanF64AddSpv, "vulkan_scan_f64_add");
        }
        return;
      default:
        TI_ERROR("Unsupported Vulkan scan value type.");
    }
  }

  void ensure_scan_block_pipeline(Device *dev, int value_type, bool subgroup) {
    ensure_device(dev);
    if (subgroup) {
      TI_ERROR_IF(!subgroup_scan_enabled || value_type < 0 || value_type > 2,
                  "Unsupported Vulkan subgroup scan value type.");
    }
    switch (value_type) {
      case 0:
        if (subgroup) {
          if (!scan_i32_block_subgroup) {
            scan_i32_block_subgroup =
                create_subgroup_pipeline(dev, kScanI32BlockSubgroupSpv,
                                         "vulkan_scan_i32_block_subgroup");
          }
        } else if (!scan_i32_block) {
          scan_i32_block =
              create_pipeline(dev, kScanI32BlockSpv, "vulkan_scan_i32_block");
        }
        ensure_scan_add_pipeline(dev, value_type);
        return;
      case 1:
        if (subgroup) {
          if (!scan_f32_block_subgroup) {
            scan_f32_block_subgroup =
                create_subgroup_pipeline(dev, kScanF32BlockSubgroupSpv,
                                         "vulkan_scan_f32_block_subgroup");
          }
        } else if (!scan_f32_block) {
          scan_f32_block =
              create_pipeline(dev, kScanF32BlockSpv, "vulkan_scan_f32_block");
        }
        ensure_scan_add_pipeline(dev, value_type);
        return;
      case 2:
        if (subgroup) {
          if (!scan_u32_block_subgroup) {
            scan_u32_block_subgroup =
                create_subgroup_pipeline(dev, kScanU32BlockSubgroupSpv,
                                         "vulkan_scan_u32_block_subgroup");
          }
        } else if (!scan_u32_block) {
          scan_u32_block =
              create_pipeline(dev, kScanU32BlockSpv, "vulkan_scan_u32_block");
        }
        ensure_scan_add_pipeline(dev, value_type);
        return;
      case 3:
        TI_ERROR_IF(subgroup, "u64 subgroup scan is not supported.");
        if (!scan_u64_block) {
          scan_u64_block =
              create_pipeline(dev, kScanU64BlockSpv, "vulkan_scan_u64_block");
        }
        ensure_scan_add_pipeline(dev, value_type);
        return;
      case 4:
        TI_ERROR_IF(subgroup, "i64 subgroup scan is not supported.");
        if (!scan_i64_block) {
          scan_i64_block =
              create_pipeline(dev, kScanI64BlockSpv, "vulkan_scan_i64_block");
        }
        ensure_scan_add_pipeline(dev, value_type);
        return;
      case 5:
        TI_ERROR_IF(subgroup, "f64 subgroup scan is not supported.");
        if (!scan_f64_block) {
          scan_f64_block =
              create_pipeline(dev, kScanF64BlockSpv, "vulkan_scan_f64_block");
        }
        ensure_scan_add_pipeline(dev, value_type);
        return;
      default:
        TI_ERROR("Unsupported Vulkan scan value type.");
    }
  }

  void ensure_scan_small_pipeline(Device *dev, int value_type) {
    ensure_device(dev);
    TI_ERROR_IF(!subgroup_scan_enabled || value_type < 0 || value_type > 2,
                "Unsupported Vulkan small subgroup scan value type.");
    switch (value_type) {
      case 0:
        if (!scan_i32_small_subgroup) {
          scan_i32_small_subgroup = create_subgroup_pipeline(
              dev, kScanI32SmallSubgroupSpv, "vulkan_scan_i32_small_subgroup");
        }
        return;
      case 1:
        if (!scan_f32_small_subgroup) {
          scan_f32_small_subgroup = create_subgroup_pipeline(
              dev, kScanF32SmallSubgroupSpv, "vulkan_scan_f32_small_subgroup");
        }
        return;
      case 2:
        if (!scan_u32_small_subgroup) {
          scan_u32_small_subgroup = create_subgroup_pipeline(
              dev, kScanU32SmallSubgroupSpv, "vulkan_scan_u32_small_subgroup");
        }
        return;
      default:
        TI_ERROR("Unsupported Vulkan small subgroup scan value type.");
    }
  }

  void ensure_value_pipelines(Device *dev, int value_type) {
    ensure_scan_block_pipeline(dev, value_type, false);
    if (subgroup_scan_enabled && value_type >= 0 && value_type <= 2) {
      ensure_scan_block_pipeline(dev, value_type, true);
      ensure_scan_small_pipeline(dev, value_type);
    }
  }

  void ensure_pipelines(Device *dev) {
    ensure_value_pipelines(dev, 0);
    ensure_value_pipelines(dev, 1);
    ensure_value_pipelines(dev, 2);
    if (dev->get_caps().get(DeviceCapability::spirv_has_int64) != 0) {
      ensure_value_pipelines(dev, 3);
      ensure_value_pipelines(dev, 4);
    }
    if (dev->get_caps().get(DeviceCapability::spirv_has_float64) != 0) {
      ensure_value_pipelines(dev, 5);
    }
  }

  void prepare_resource_sets(Program *program,
                             size_t small_count,
                             size_t small_strided_count,
                             size_t block_count,
                             size_t block_strided_count,
                             size_t add_count,
                             size_t add_strided_count) {
    prepare_resource_set_replay(program, device, scan_small_bindings,
                                small_count);
    prepare_resource_set_replay(program, device, scan_small_strided_bindings,
                                small_strided_count);
    prepare_resource_set_replay(program, device, scan_block_bindings,
                                block_count);
    prepare_resource_set_replay(program, device,
                                scan_block_strided_bindings_ring,
                                block_strided_count);
    prepare_resource_set_replay(program, device, scan_add_bindings, add_count);
    prepare_resource_set_replay(program, device, scan_add_strided_bindings_ring,
                                add_strided_count);
  }

  ShaderResourceSet *next_small_resource_set(bool strided) {
    return (strided ? scan_small_strided_bindings : scan_small_bindings)
        .next(device);
  }

  ShaderResourceSet *next_block_resource_set(bool strided) {
    return (strided ? scan_block_strided_bindings_ring : scan_block_bindings)
        .next(device);
  }

  ShaderResourceSet *next_add_resource_set(bool strided) {
    return (strided ? scan_add_strided_bindings_ring : scan_add_bindings)
        .next(device);
  }

  void ensure_scan_strided_block_add_pipelines(Device *dev, int value_type) {
    ensure_device(dev);
    TI_ERROR_IF(value_type < 0 || value_type >= 6,
                "Unsupported Vulkan strided scan value type.");
    const auto &spv = vulkan_scan_strided_spv_set(value_type);
    if (!scan_block_strided[value_type]) {
      scan_block_strided[value_type] = create_pipeline_from_spv(
          dev, spv.block_spv, spv.block_bytes,
          fmt::format("vulkan_scan_{}_block_strided", spv.dtype_name));
    }
    if (!scan_add_strided[value_type]) {
      scan_add_strided[value_type] = create_pipeline_from_spv(
          dev, spv.add_spv, spv.add_bytes,
          fmt::format("vulkan_scan_{}_add_strided", spv.dtype_name));
    }
  }

  void ensure_scan_strided_small_pipeline(Device *dev, int value_type) {
    ensure_device(dev);
    TI_ERROR_IF(!subgroup_scan_enabled || value_type < 0 || value_type > 2,
                "Unsupported Vulkan strided small subgroup scan value type.");
    if (scan_small_strided[value_type]) {
      return;
    }
    const auto &spv = vulkan_scan_strided_spv_set(value_type);
    TI_ERROR_IF(!spv.small_spv,
                "Missing Vulkan strided small subgroup scan shader.");
    scan_small_strided[value_type] = create_subgroup_pipeline(
        dev, spv.small_spv, spv.small_bytes,
        fmt::format("vulkan_scan_{}_small_subgroup_strided", spv.dtype_name));
  }

  void ensure_scan_reverse_block_add_pipelines(Device *dev,
                                               int value_type,
                                               bool strided) {
    ensure_device(dev);
    TI_ERROR_IF(value_type < 0 || value_type >= 6,
                "Unsupported Vulkan reverse scan value type.");
    const auto &spv = vulkan_scan_reverse_spv_set(value_type);
    auto &block_pipeline =
        strided ? scan_block_strided_reverse[value_type]
                : scan_block_reverse[value_type];
    auto &add_pipeline = strided ? scan_add_strided_reverse[value_type]
                                 : scan_add_reverse[value_type];
    if (!block_pipeline) {
      block_pipeline = create_pipeline_from_spv(
          dev, strided ? spv.block_strided_spv : spv.block_spv,
          strided ? spv.block_strided_bytes : spv.block_bytes,
          fmt::format("vulkan_scan_{}_block{}_reverse", spv.dtype_name,
                      strided ? "_strided" : ""));
    }
    if (!add_pipeline) {
      add_pipeline = create_pipeline_from_spv(
          dev, strided ? spv.add_strided_spv : spv.add_spv,
          strided ? spv.add_strided_bytes : spv.add_bytes,
          fmt::format("vulkan_scan_{}_add{}_reverse", spv.dtype_name,
                      strided ? "_strided" : ""));
    }
  }

  void ensure_scan_reverse_small_pipeline(Device *dev,
                                          int value_type,
                                          bool strided) {
    ensure_device(dev);
    TI_ERROR_IF(!subgroup_scan_enabled || value_type < 0 || value_type > 2,
                "Unsupported Vulkan reverse small subgroup scan value type.");
    const auto &spv = vulkan_scan_reverse_spv_set(value_type);
    auto &pipeline =
        strided ? scan_small_strided_reverse[value_type]
                : scan_small_reverse[value_type];
    if (pipeline) {
      return;
    }
    const uint32_t *shader = strided ? spv.small_strided_spv : spv.small_spv;
    const size_t shader_bytes =
        strided ? spv.small_strided_bytes : spv.small_bytes;
    TI_ERROR_IF(!shader, "Missing Vulkan reverse small subgroup scan shader.");
    pipeline = create_subgroup_pipeline(
        dev, shader, shader_bytes,
        fmt::format("vulkan_scan_{}_small_subgroup{}_reverse", spv.dtype_name,
                    strided ? "_strided" : ""));
  }

  void ensure_strided_pipelines(Device *dev, int value_type) {
    ensure_scan_strided_block_add_pipelines(dev, value_type);
    if (value_type >= 0 && value_type < 3 && subgroup_scan_enabled &&
        !scan_small_strided[value_type]) {
      const auto &spv = vulkan_scan_strided_spv_set(value_type);
      TI_ERROR_IF(!spv.small_spv,
                  "Missing Vulkan strided small subgroup scan shader.");
      scan_small_strided[value_type] = create_subgroup_pipeline(
          dev, spv.small_spv, spv.small_bytes,
          fmt::format("vulkan_scan_{}_small_subgroup_strided", spv.dtype_name));
    }
    ensure_params();
  }

  Pipeline *scan_small_pipeline(int value_type) const {
    switch (value_type) {
      case 0:
        return scan_i32_small_subgroup.get();
      case 1:
        return scan_f32_small_subgroup.get();
      case 2:
        return scan_u32_small_subgroup.get();
      default:
        return nullptr;
    }
  }

  Pipeline *scan_block_pipeline(int value_type, bool subgroup) const {
    switch (value_type) {
      case 0:
        return subgroup ? scan_i32_block_subgroup.get() : scan_i32_block.get();
      case 1:
        return subgroup ? scan_f32_block_subgroup.get() : scan_f32_block.get();
      case 2:
        return subgroup ? scan_u32_block_subgroup.get() : scan_u32_block.get();
      case 3:
        return subgroup ? nullptr : scan_u64_block.get();
      case 4:
        return subgroup ? nullptr : scan_i64_block.get();
      case 5:
        return subgroup ? nullptr : scan_f64_block.get();
      default:
        return nullptr;
    }
  }

  Pipeline *scan_add_pipeline(int value_type) const {
    switch (value_type) {
      case 0:
        return scan_i32_add.get();
      case 1:
        return scan_f32_add.get();
      case 2:
        return scan_u32_add.get();
      case 3:
        return scan_u64_add.get();
      case 4:
        return scan_i64_add.get();
      case 5:
        return scan_f64_add.get();
      default:
        return nullptr;
    }
  }

  Pipeline *scan_block_strided_pipeline(int value_type) const {
    if (value_type < 0 || value_type >= 6) {
      return nullptr;
    }
    return scan_block_strided[value_type].get();
  }

  Pipeline *scan_add_strided_pipeline(int value_type) const {
    if (value_type < 0 || value_type >= 6) {
      return nullptr;
    }
    return scan_add_strided[value_type].get();
  }

  Pipeline *scan_small_strided_pipeline(int value_type) const {
    if (value_type < 0 || value_type >= 3) {
      return nullptr;
    }
    return scan_small_strided[value_type].get();
  }

  Pipeline *scan_block_reverse_pipeline(int value_type, bool strided) const {
    if (value_type < 0 || value_type >= 6) {
      return nullptr;
    }
    return (strided ? scan_block_strided_reverse[value_type]
                    : scan_block_reverse[value_type])
        .get();
  }

  Pipeline *scan_add_reverse_pipeline(int value_type, bool strided) const {
    if (value_type < 0 || value_type >= 6) {
      return nullptr;
    }
    return (strided ? scan_add_strided_reverse[value_type]
                    : scan_add_reverse[value_type])
        .get();
  }

  Pipeline *scan_small_reverse_pipeline(int value_type, bool strided) const {
    if (value_type < 0 || value_type >= 3) {
      return nullptr;
    }
    return (strided ? scan_small_strided_reverse[value_type]
                    : scan_small_reverse[value_type])
        .get();
  }

  const char *scan_small_scope(int value_type) const {
    switch (value_type) {
      case 0:
        return "vulkan_scan_i32_small_subgroup";
      case 1:
        return "vulkan_scan_f32_small_subgroup";
      case 2:
        return "vulkan_scan_u32_small_subgroup";
      default:
        return "vulkan_scan_unknown_small_subgroup";
    }
  }

  const char *scan_block_scope(int value_type, bool subgroup) const {
    switch (value_type) {
      case 0:
        return subgroup ? "vulkan_scan_i32_block_subgroup"
                        : "vulkan_scan_i32_block";
      case 1:
        return subgroup ? "vulkan_scan_f32_block_subgroup"
                        : "vulkan_scan_f32_block";
      case 2:
        return subgroup ? "vulkan_scan_u32_block_subgroup"
                        : "vulkan_scan_u32_block";
      case 3:
        return subgroup ? "vulkan_scan_unknown_block"
                        : "vulkan_scan_u64_block";
      case 4:
        return subgroup ? "vulkan_scan_unknown_block"
                        : "vulkan_scan_i64_block";
      case 5:
        return subgroup ? "vulkan_scan_unknown_block"
                        : "vulkan_scan_f64_block";
      default:
        return "vulkan_scan_unknown_block";
    }
  }

  const char *scan_add_scope(int value_type) const {
    switch (value_type) {
      case 0:
        return "vulkan_scan_i32_add";
      case 1:
        return "vulkan_scan_f32_add";
      case 2:
        return "vulkan_scan_u32_add";
      case 3:
        return "vulkan_scan_u64_add";
      case 4:
        return "vulkan_scan_i64_add";
      case 5:
        return "vulkan_scan_f64_add";
      default:
        return "vulkan_scan_unknown_add";
    }
  }

  DeviceAllocation alloc_storage(size_t bytes) {
    DeviceAllocation alloc{kDeviceNullAllocation};
    Device::AllocParams params;
    params.size = bytes;
    params.usage = AllocUsage::Storage;
    RhiResult res = device->allocate_memory(params, &alloc);
    TI_ERROR_IF(res != RhiResult::success,
                "Failed to allocate Vulkan scan workspace: RhiResult({})",
                res);
    return alloc;
  }

  bool needs_workspace_realloc(size_t bytes) const {
    return capacity < bytes;
  }

  bool has_workspace_allocs() const {
    return workspace != kDeviceNullAllocation ||
           dummy_sums != kDeviceNullAllocation;
  }

  size_t allocated_bytes() const {
    return capacity + dummy_sums_capacity + params_capacity;
  }

  void clear_workspace_alloc() {
    if (device && workspace != kDeviceNullAllocation) {
      device->dealloc_memory(workspace);
    }
    workspace = kDeviceNullAllocation;
    capacity = 0;
    cached_bytes = allocated_bytes();
  }

  void ensure_dummy_sums() {
    if (dummy_sums == kDeviceNullAllocation) {
      dummy_sums_capacity = sizeof(uint64_t);
      dummy_sums = alloc_storage(dummy_sums_capacity);
    }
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

  void ensure_workspace(size_t bytes) {
    ensure_dummy_sums();
    if (bytes == 0 || !needs_workspace_realloc(bytes)) {
      return;
    }
    clear_workspace_alloc();
    workspace = alloc_storage(bytes);
    capacity = bytes;
    cached_bytes = allocated_bytes();
  }
};

struct VulkanCompactCache {
  Device *device{nullptr};
  size_t prefix_capacity{0};
  size_t cached_bytes{0};
  DeviceAllocation prefix{kDeviceNullAllocation};
  VulkanScanCache scan;
  std::unique_ptr<Pipeline> compact_i32_flags;
  std::unique_ptr<Pipeline> compact_offset_flags, compact_offset_scatter;
  std::unique_ptr<Pipeline> compact_i32_scatter;
  std::unique_ptr<Pipeline> compact_i32_scatter_packet;
  VulkanResourceSetReplayRing<2> flags_bindings;
  VulkanResourceSetReplayRing<5> scatter_bindings;
  VulkanResourceSetReplayRing<6> scatter_packet_bindings;
  VulkanCommandReplayCache ndarray_fused_command_replay;
  VulkanCommandReplayCache dense_field_fused_command_replay;
  VulkanCommandReplayCache ndarray_flags_command_replay;
  VulkanCommandReplayCache ndarray_scatter_command_replay;
  VulkanCommandReplayCache dense_field_flags_command_replay;
  VulkanCommandReplayCache dense_field_scatter_command_replay;

  void reset_resource_sets() {
    flags_bindings.reset();
    scatter_bindings.reset();
    scatter_packet_bindings.reset();
    ndarray_fused_command_replay.reset();
    dense_field_fused_command_replay.reset();
    ndarray_flags_command_replay.reset();
    ndarray_scatter_command_replay.reset();
    dense_field_flags_command_replay.reset();
    dense_field_scatter_command_replay.reset();
  }

  void clear_allocs() {
    reset_resource_sets();
    if (device && prefix != kDeviceNullAllocation) {
      device->dealloc_memory(prefix);
    }
    prefix = kDeviceNullAllocation;
    prefix_capacity = 0;
    cached_bytes = scan.cached_bytes;
  }

  ~VulkanCompactCache() {
    clear_allocs();
  }

  void reset_pipelines() {
    compact_i32_flags.reset();
    compact_offset_flags.reset();
    compact_offset_scatter.reset();
    compact_i32_scatter.reset();
    compact_i32_scatter_packet.reset();
    reset_resource_sets();
  }

  void ensure_device(Device *dev) {
    if (device == dev) {
      scan.ensure_device(dev);
      cached_bytes = prefix_capacity + scan.cached_bytes;
      return;
    }
    if (device && device != dev) {
      clear_allocs();
      reset_pipelines();
    }
    device = dev;
    scan.ensure_device(dev);
    cached_bytes = prefix_capacity + scan.cached_bytes;
  }

  void ensure_compact_pipelines(Device *dev) {
    ensure_device(dev);
    if (!compact_i32_flags) {
      compact_i32_flags =
          create_pipeline(dev, kCompactI32FlagsSpv, "vulkan_compact_i32_flags");
    }
    if (!compact_i32_scatter) {
      compact_i32_scatter = create_pipeline(
          dev, kCompactI32ScatterSpv, "vulkan_compact_i32_scatter");
    }
    if (!compact_i32_scatter_packet) {
      compact_i32_scatter_packet = create_pipeline(
          dev, kCompactI32ScatterPacketSpv,
          "vulkan_compact_i32_scatter_packet");
    }
  }

  void ensure_offset_pipelines(Device *dev) {
    if (!compact_offset_flags)
      compact_offset_flags = create_pipeline(dev, kCompactI32FlagsOffsetSpv,
                                             "vulkan_compact_flags_offset");
    if (!compact_offset_scatter)
      compact_offset_scatter = create_pipeline(dev, kCompactI32ScatterOffsetSpv,
                                               "vulkan_compact_scatter_offset");
  }

  DeviceAllocation alloc_storage(size_t bytes) {
    DeviceAllocation alloc{kDeviceNullAllocation};
    Device::AllocParams params;
    params.size = bytes;
    params.usage = AllocUsage::Storage;
    RhiResult res = device->allocate_memory(params, &alloc);
    TI_ERROR_IF(res != RhiResult::success,
                "Failed to allocate Vulkan compact workspace: RhiResult({})",
                res);
    return alloc;
  }

  bool needs_prefix_realloc(size_t bytes) const {
    return prefix_capacity < bytes;
  }

  bool has_workspace_allocs() const {
    return prefix != kDeviceNullAllocation || scan.has_workspace_allocs();
  }

  void clear_prefix_alloc() {
    reset_resource_sets();
    if (device && prefix != kDeviceNullAllocation) {
      device->dealloc_memory(prefix);
    }
    prefix = kDeviceNullAllocation;
    prefix_capacity = 0;
    cached_bytes = scan.cached_bytes;
  }

  void ensure_prefix(size_t bytes) {
    if (bytes == 0 || !needs_prefix_realloc(bytes)) {
      cached_bytes = prefix_capacity + scan.cached_bytes;
      return;
    }
    clear_prefix_alloc();
    prefix = alloc_storage(bytes);
    prefix_capacity = bytes;
    cached_bytes = prefix_capacity + scan.cached_bytes;
  }

  size_t allocated_bytes() const {
    return prefix_capacity + scan.cached_bytes;
  }

  VulkanReplayResourceSet<2> bind_flags_resource_set(
      Program *program,
      DeviceAllocation flags_alloc,
      uint64_t flags_offset,
      DeviceAllocation prefix_alloc,
      size_t prefix_bytes) {
    return flags_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 2>{
            rw_buffer_request(flags_alloc, flags_offset, prefix_bytes),
            rw_buffer_request(prefix_alloc, 0, prefix_bytes)});
  }

  VulkanReplayResourceSet<5> bind_scatter_resource_set(
      Program *program,
      DeviceAllocation values_alloc,
      uint64_t values_offset,
      size_t value_total_bytes,
      DeviceAllocation flags_alloc,
      uint64_t flags_offset,
      size_t prefix_bytes,
      DeviceAllocation prefix_alloc,
      DeviceAllocation output_alloc,
      uint64_t output_offset,
      DeviceAllocation count_alloc,
      uint64_t count_offset) {
    return scatter_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 5>{
            rw_buffer_request(values_alloc, values_offset, value_total_bytes),
            rw_buffer_request(flags_alloc, flags_offset, prefix_bytes),
            rw_buffer_request(prefix_alloc, 0, prefix_bytes),
            rw_buffer_request(output_alloc, output_offset, value_total_bytes),
            rw_buffer_request(count_alloc, count_offset, sizeof(int32_t))});
  }

  VulkanReplayResourceSet<6> bind_scatter_packet_resource_set(
      Program *program,
      DeviceAllocation values_alloc,
      uint64_t values_offset,
      size_t value_total_bytes,
      DeviceAllocation flags_alloc,
      uint64_t flags_offset,
      size_t prefix_bytes,
      DeviceAllocation prefix_alloc,
      DeviceAllocation output_alloc,
      uint64_t output_offset,
      DeviceAllocation count_alloc,
      uint64_t count_offset,
      DeviceAllocation packet_alloc,
      uint64_t packet_offset) {
    return scatter_packet_bindings.bind(
        program, device,
        std::array<VulkanRwBufferBindingRequest, 6>{
            rw_buffer_request(values_alloc, values_offset, value_total_bytes),
            rw_buffer_request(flags_alloc, flags_offset, prefix_bytes),
            rw_buffer_request(prefix_alloc, 0, prefix_bytes),
            rw_buffer_request(output_alloc, output_offset, value_total_bytes),
            rw_buffer_request(count_alloc, count_offset, sizeof(int32_t)),
            rw_buffer_request(packet_alloc, packet_offset,
                              4 * sizeof(uint32_t))});
  }
};

auto get_scan_cache(Program *program, Device *device) {
  return acquire_vulkan_cache<VulkanScanCache>(
      program, PrimitiveWorkspaceFamily::scan,
      [device](auto &cache) { cache.ensure_device(device); });
}

auto get_compact_cache(Program *program, Device *device) {
  return acquire_vulkan_cache<VulkanCompactCache>(
      program, PrimitiveWorkspaceFamily::compact,
      [device](auto &cache) { cache.ensure_device(device); });
}

DevicePtr scan_level_ptr(DeviceAllocation data_alloc,
                         DeviceAllocation workspace,
                         const std::vector<size_t> &workspace_offsets,
                         size_t level,
                         size_t item_size,
                         size_t data_offset = 0) {
  if (level == 0) {
    return data_alloc.get_ptr(data_offset);
  }
  return workspace.get_ptr(workspace_offsets[level - 1] * item_size);
}

struct VulkanScanDispatchPlan {
  DeviceAllocation data_alloc{kDeviceNullAllocation};
  size_t data_offset{0};
  size_t n{0};
  int value_type{0};
  size_t item_size{sizeof(int32_t)};
  size_t workspace_bytes{0};
  bool use_small_subgroup{false};
  bool reverse{false};
  size_t data_bytes{0};
  DeviceAllocation workspace_alloc{kDeviceNullAllocation};
  DeviceAllocation dummy_sums_alloc{kDeviceNullAllocation};
  DeviceAllocation params_alloc{kDeviceNullAllocation};
  std::vector<size_t> levels;
  std::vector<size_t> workspace_offsets;
  Pipeline *scan_small{nullptr};
  Pipeline *scan_block{nullptr};
  Pipeline *scan_add{nullptr};
  Pipeline *scan_block_strided{nullptr};
  Pipeline *scan_add_strided{nullptr};
  Pipeline *scan_small_reverse{nullptr};
  Pipeline *scan_block_reverse{nullptr};
  Pipeline *scan_add_reverse{nullptr};
  const char *scan_small_scope{nullptr};
  const char *scan_block_scope{nullptr};
  const char *scan_add_scope{nullptr};
  const char *scan_block_strided_scope{nullptr};
  const char *scan_add_strided_scope{nullptr};
  const char *scan_small_reverse_scope{nullptr};
  const char *scan_block_reverse_scope{nullptr};
  const char *scan_add_reverse_scope{nullptr};
  bool member_source{false};
  size_t offset{0};
  size_t stride{0};
  size_t params_bytes{0};
  ShaderResourceSet *small_bindings{nullptr};
  std::vector<ShaderResourceSet *> block_bindings;
  std::vector<ShaderResourceSet *> add_bindings;
};

VulkanCommandReplayKey make_vulkan_compact_fused_command_key(
    bool dense_field,
    int value_type,
    DeviceAllocation values_alloc,
    uint64_t values_offset,
    size_t value_total_bytes,
    DeviceAllocation flags_alloc,
    uint64_t flags_offset,
    DeviceAllocation output_alloc,
    uint64_t output_offset,
    DeviceAllocation count_alloc,
    uint64_t count_offset,
    DeviceAllocation prefix_alloc,
    size_t prefix_bytes,
    uint32_t flag_groups,
    uint32_t word_groups,
    Pipeline *flags_pipeline,
    Pipeline *scatter_pipeline,
    ShaderResourceSet *flags_resource_set,
    ShaderResourceSet *scatter_resource_set,
    const VulkanScanDispatchPlan &scan_plan) {
  VulkanCommandReplayKey key;
  key.push(dense_field ? 1 : 0);
  key.push(static_cast<uint64_t>(value_type));
  key.push(values_alloc.alloc_id);
  key.push(vulkan_allocation_generation(values_alloc));
  key.push(values_offset);
  key.push(static_cast<uint64_t>(value_total_bytes));
  key.push(flags_alloc.alloc_id);
  key.push(vulkan_allocation_generation(flags_alloc));
  key.push(flags_offset);
  key.push(output_alloc.alloc_id);
  key.push(vulkan_allocation_generation(output_alloc));
  key.push(output_offset);
  key.push(count_alloc.alloc_id);
  key.push(vulkan_allocation_generation(count_alloc));
  key.push(count_offset);
  key.push(prefix_alloc.alloc_id);
  key.push(vulkan_allocation_generation(prefix_alloc));
  key.push(static_cast<uint64_t>(prefix_bytes));
  key.push(flag_groups);
  key.push(word_groups);
  key.push_ptr(flags_pipeline);
  key.push_ptr(scatter_pipeline);
  key.push_ptr(flags_resource_set);
  key.push_ptr(scatter_resource_set);
  key.push(scan_plan.data_alloc.alloc_id);
  key.push(vulkan_allocation_generation(scan_plan.data_alloc));
  key.push(static_cast<uint64_t>(scan_plan.data_offset));
  key.push(static_cast<uint64_t>(scan_plan.n));
  key.push(static_cast<uint64_t>(scan_plan.workspace_bytes));
  key.push(scan_plan.workspace_alloc.alloc_id);
  key.push(vulkan_allocation_generation(scan_plan.workspace_alloc));
  key.push_ptr(scan_plan.scan_block);
  key.push_ptr(scan_plan.scan_add);
  key.push_ptr(scan_plan.small_bindings);
  return key;
}

VulkanScanDispatchPlan prepare_vulkan_scan(Program *program,
                                           VulkanScanCache &cache,
                                           DeviceAllocation data_alloc,
                                           size_t n,
                                           int value_type,
                                           bool member_source = false,
                                           size_t offset = 0,
                                           size_t stride = 0,
                                           size_t data_offset = 0,
                                           bool reverse = false) {
  const auto item_size = vulkan_scan_value_type_size(value_type);
  TI_ERROR_IF(item_size == 0,
              "Vulkan native scan received an unsupported value type.");
  const auto limits = cache.device->get_storage_buffer_binding_limits();
  const size_t alignment = std::max<size_t>(limits.offset_alignment, item_size);
  const size_t lead = data_offset % alignment;
  if (lead) {
    // Keep the descriptor aligned and address the actual view in the existing
    // strided shader. No copy or padded application allocation is necessary.
    TI_ERROR_IF(offset > std::numeric_limits<size_t>::max() - lead,
                "Vulkan scan view offset overflows");
    offset = (member_source ? offset : 0) + lead;
    stride = member_source ? stride : item_size;
    member_source = true;
    data_offset -= lead;
  }
  if (n > 1) {
    const size_t shader_offset = member_source ? offset : 0;
    const size_t shader_stride = member_source ? stride : item_size;
    // The strided shaders address uint32 words; descriptor ranges also have a
    // physical device limit. Check before multiplication or narrowing.
    const size_t max_bytes = std::min<uint64_t>(
        limits.max_range,
        (uint64_t(std::numeric_limits<uint32_t>::max()) + 1) * sizeof(uint32_t));
    TI_ERROR_IF(n > std::numeric_limits<uint32_t>::max() ||
                    !shader_stride || shader_offset % item_size ||
                    shader_stride % item_size || max_bytes < item_size ||
                    shader_offset > max_bytes - item_size ||
                    n - 1 > (max_bytes - item_size - shader_offset) / shader_stride,
                "Vulkan scan exceeds its descriptor or uint32 shader address range");
  }
  VulkanScanDispatchPlan plan;
  plan.data_alloc = data_alloc;
  plan.data_offset = data_offset;
  plan.n = n;
  plan.value_type = value_type;
  plan.item_size = item_size;
  plan.member_source = member_source;
  plan.reverse = reverse;
  plan.offset = offset;
  plan.stride = stride;
  if (n <= 1) {
    return plan;
  }
  if (member_source) {
    cache.ensure_params();
    plan.params_alloc = cache.params;
    plan.params_bytes = 3 * sizeof(uint32_t);
  }

  const int small_subgroup_threshold =
      get_environ_config("TI_VULKAN_SCAN_SMALL_SUBGROUP_MAX_N", 4096);
  const bool use_32bit_value = plan.item_size == sizeof(uint32_t);
  const bool small_subgroup_supported = use_32bit_value &&
                                        cache.subgroup_scan_enabled &&
                                        value_type >= 0 && value_type <= 2;
  plan.use_small_subgroup =
      small_subgroup_supported && small_subgroup_threshold > 0 &&
      n <= static_cast<size_t>(small_subgroup_threshold);
  if (plan.use_small_subgroup) {
    if (reverse) {
      cache.ensure_scan_reverse_small_pipeline(cache.device, value_type,
                                               member_source);
    } else if (member_source) {
      cache.ensure_scan_strided_small_pipeline(cache.device, value_type);
    } else {
      cache.ensure_scan_small_pipeline(cache.device, value_type);
    }
    plan.scan_small = reverse
                          ? cache.scan_small_reverse_pipeline(value_type,
                                                             member_source)
                          : (member_source
                                 ? cache.scan_small_strided_pipeline(value_type)
                                 : cache.scan_small_pipeline(value_type));
    plan.scan_small_scope = member_source
                                ? "vulkan_scan_small_subgroup_strided"
                                : cache.scan_small_scope(value_type);
    plan.scan_small_reverse = plan.scan_small;
    plan.scan_small_reverse_scope =
        member_source ? "vulkan_scan_small_subgroup_strided_reverse"
                      : "vulkan_scan_small_subgroup_reverse";
    plan.data_bytes =
        member_source ? strided_binding_bytes(n, plan.item_size, offset, stride)
                      : n * plan.item_size;
    TI_ERROR_IF(!plan.scan_small,
                "Vulkan native scan could not find a small-scan pipeline.");
    cache.prepare_resource_sets(program, member_source ? 0 : 1,
                                member_source ? 1 : 0, 0, 0, 0, 0);
    plan.small_bindings = cache.next_small_resource_set(member_source);
    return plan;
  }

  plan.levels = scan_level_lengths(n);
  plan.workspace_bytes = scan_workspace_bytes(plan.levels, plan.item_size, alignment);
  if (cache.has_workspace_allocs() &&
      cache.needs_workspace_realloc(plan.workspace_bytes)) {
    TI_ERROR_IF(!program,
                "Fixed Vulkan scan storage cannot grow after preparation");
    program->synchronize();
  }
  cache.ensure_workspace(plan.workspace_bytes);

  plan.workspace_offsets.reserve(plan.levels.size() > 0 ? plan.levels.size() - 1
                                                        : 0);
  size_t workspace_offset = 0;
  for (size_t i = 1; i < plan.levels.size(); ++i) {
    workspace_offset += (alignment - workspace_offset % alignment) % alignment;
    plan.workspace_offsets.push_back(workspace_offset / plan.item_size);
    workspace_offset += plan.levels[i] * plan.item_size;
  }

  plan.workspace_alloc = cache.workspace;
  plan.dummy_sums_alloc = cache.dummy_sums;
  const int subgroup_block_min_n_config =
      get_environ_config("TI_VULKAN_SCAN_SUBGROUP_BLOCK_MIN_N", 1048576);
  const size_t subgroup_block_min_n =
      subgroup_block_min_n_config <= 0
          ? 0
          : static_cast<size_t>(subgroup_block_min_n_config);
  const bool use_subgroup_block = cache.subgroup_scan_enabled &&
                                  !member_source &&
                                  value_type >= 0 && value_type <= 2 &&
                                  !reverse &&
                                  n >= subgroup_block_min_n;
  if (!member_source) {
    cache.ensure_scan_block_pipeline(cache.device, value_type,
                                     use_subgroup_block);
  } else {
    cache.ensure_scan_strided_block_add_pipelines(cache.device, value_type);
    cache.ensure_scan_block_pipeline(cache.device, value_type, false);
  }
  if (reverse) {
    cache.ensure_scan_reverse_block_add_pipelines(cache.device, value_type,
                                                  member_source);
  }
  plan.scan_block = cache.scan_block_pipeline(value_type, use_subgroup_block);
  plan.scan_block_scope =
      cache.scan_block_scope(value_type, use_subgroup_block);
  plan.scan_add = cache.scan_add_pipeline(value_type);
  plan.scan_add_scope = cache.scan_add_scope(value_type);
  if (member_source) {
    plan.scan_block_strided = cache.scan_block_strided_pipeline(value_type);
    plan.scan_add_strided = cache.scan_add_strided_pipeline(value_type);
    plan.scan_block_strided_scope = "vulkan_scan_block_strided";
    plan.scan_add_strided_scope = "vulkan_scan_add_strided";
  }
  if (reverse) {
    plan.scan_block_reverse =
        cache.scan_block_reverse_pipeline(value_type, member_source);
    plan.scan_add_reverse =
        cache.scan_add_reverse_pipeline(value_type, member_source);
    plan.scan_block_reverse_scope =
        member_source ? "vulkan_scan_block_strided_reverse"
                      : "vulkan_scan_block_reverse";
    plan.scan_add_reverse_scope =
        member_source ? "vulkan_scan_add_strided_reverse"
                      : "vulkan_scan_add_reverse";
  }
  TI_ERROR_IF(!plan.scan_block || !plan.scan_add ||
                  (member_source &&
                   (!plan.scan_block_strided || !plan.scan_add_strided)) ||
                  (reverse &&
                   (!plan.scan_block_reverse || !plan.scan_add_reverse)),
              "Vulkan native scan could not find a scan pipeline.");
  const size_t block_count = plan.levels.size();
  const size_t add_count = plan.levels.size() > 1 ? plan.levels.size() - 1 : 0;
  const size_t block_strided_count = member_source && block_count > 0 ? 1 : 0;
  const size_t add_strided_count = member_source && add_count > 0 ? 1 : 0;
  cache.prepare_resource_sets(program, 0, 0,
                              block_count - block_strided_count,
                              block_strided_count,
                              add_count - add_strided_count,
                              add_strided_count);
  plan.block_bindings.reserve(block_count);
  for (size_t level = 0; level < block_count; ++level) {
    const bool strided_level = member_source && level == 0;
    plan.block_bindings.push_back(
        cache.next_block_resource_set(strided_level));
  }
  plan.add_bindings.reserve(add_count);
  if (add_count > 0) {
    for (size_t level = plan.levels.size() - 1; level-- > 0;) {
      const bool strided_level = member_source && level == 0;
      plan.add_bindings.push_back(cache.next_add_resource_set(strided_level));
    }
  }
  return plan;
}

VulkanScanDispatchPlan prepare_vulkan_i32_scan(Program *program,
                                               VulkanScanCache &cache,
                                               DeviceAllocation data_alloc,
                                               size_t n) {
  return prepare_vulkan_scan(program, cache, data_alloc, n, 0);
}

void record_vulkan_scan(Device * /*op_device*/,
                        CommandList *cmdlist,
                        const VulkanScanDispatchPlan &plan,
                        bool profiler_scopes) {
  if (plan.n <= 1) {
    return;
  }
  const std::array<uint32_t, 3> param_words{
      static_cast<uint32_t>(plan.n),
      static_cast<uint32_t>(plan.offset / sizeof(uint32_t)),
      static_cast<uint32_t>(plan.stride / sizeof(uint32_t)),
  };
  auto bind_params = [&plan, &param_words, cmdlist](ShaderResourceSet *bindings) {
    if (!plan.member_source) {
      return;
    }
    for (uint32_t i = 0; i < param_words.size(); ++i) {
      cmdlist->buffer_fill(plan.params_alloc.get_ptr(i * sizeof(uint32_t)),
                           sizeof(uint32_t), param_words[i]);
    }
    cmdlist->buffer_barrier(plan.params_alloc);
    bindings->rw_buffer(plan.use_small_subgroup ? 1 : 2,
                        plan.params_alloc.get_ptr(0), plan.params_bytes);
  };
  if (plan.use_small_subgroup) {
    ShaderResourceSet *bindings = plan.small_bindings;
    TI_ERROR_IF(!bindings, "Vulkan scan missing replay resource set.");
    bindings->rw_buffer(0, plan.data_alloc.get_ptr(plan.data_offset),
                        plan.data_bytes);
    bind_params(bindings);
    dispatch_pipeline(cmdlist, plan.scan_small, bindings, 1, 1, 1,
                      profiler_scopes
                          ? (plan.reverse ? plan.scan_small_reverse_scope
                                          : plan.scan_small_scope)
                          : nullptr);
    cmdlist->buffer_barrier(plan.data_alloc);
    return;
  }

  auto scope_name = [profiler_scopes](const char *name) {
    return profiler_scopes ? name : nullptr;
  };
  auto barrier_level = [&plan](CommandList *cmdlist, size_t level) {
    if (level == 0) {
      cmdlist->buffer_barrier(plan.data_alloc);
    } else {
      cmdlist->buffer_barrier(plan.workspace_alloc);
    }
  };
  for (size_t level = 0; level < plan.levels.size(); ++level) {
    DevicePtr level_ptr =
        scan_level_ptr(plan.data_alloc, plan.workspace_alloc,
                       plan.workspace_offsets, level, plan.item_size,
                       plan.data_offset);
    const bool strided_level = plan.member_source && level == 0;
    const size_t level_bytes =
        strided_level ? strided_binding_bytes(plan.n, plan.item_size,
                                              plan.offset, plan.stride)
                      : plan.levels[level] * plan.item_size;
    DevicePtr sums_ptr = plan.dummy_sums_alloc.get_ptr(0);
    size_t sums_bytes = plan.item_size;
    if (level + 1 < plan.levels.size()) {
      sums_ptr = scan_level_ptr(plan.data_alloc, plan.workspace_alloc,
                                plan.workspace_offsets, level + 1,
                                plan.item_size);
      sums_bytes = plan.levels[level + 1] * plan.item_size;
    }
    TI_ERROR_IF(level >= plan.block_bindings.size(),
                "Vulkan scan missing block replay resource set.");
    ShaderResourceSet *bindings = plan.block_bindings[level];
    bindings->rw_buffer(0, level_ptr, level_bytes);
    bindings->rw_buffer(1, sums_ptr, sums_bytes);
    if (strided_level) {
      bind_params(bindings);
    }
    const uint32_t groups = static_cast<uint32_t>(
        (plan.levels[level] + kBlockSize - 1) / kBlockSize);
    const bool reverse_level = plan.reverse && level == 0;
    Pipeline *pipeline = reverse_level
                             ? plan.scan_block_reverse
                             : (strided_level ? plan.scan_block_strided
                                              : plan.scan_block);
    const char *scope = reverse_level
                            ? plan.scan_block_reverse_scope
                            : (strided_level ? plan.scan_block_strided_scope
                                             : plan.scan_block_scope);
    dispatch_pipeline(cmdlist, pipeline, bindings, groups, 1, 1,
                      scope_name(scope));
    barrier_level(cmdlist, level);
    if (level + 1 < plan.levels.size()) {
      cmdlist->buffer_barrier(plan.workspace_alloc);
    }
  }
  if (plan.levels.size() > 1) {
    size_t add_binding_index = 0;
    for (size_t level = plan.levels.size() - 1; level-- > 0;) {
      DevicePtr level_ptr =
          scan_level_ptr(plan.data_alloc, plan.workspace_alloc,
                         plan.workspace_offsets, level, plan.item_size,
                         plan.data_offset);
      DevicePtr offsets_ptr =
          scan_level_ptr(plan.data_alloc, plan.workspace_alloc,
                         plan.workspace_offsets, level + 1, plan.item_size);
      const bool strided_level = plan.member_source && level == 0;
      const size_t level_bytes =
          strided_level ? strided_binding_bytes(plan.n, plan.item_size,
                                                plan.offset, plan.stride)
                        : plan.levels[level] * plan.item_size;
      const size_t offsets_bytes = plan.levels[level + 1] * plan.item_size;
      TI_ERROR_IF(add_binding_index >= plan.add_bindings.size(),
                  "Vulkan scan missing add replay resource set.");
      ShaderResourceSet *bindings = plan.add_bindings[add_binding_index++];
      bindings->rw_buffer(0, level_ptr, level_bytes);
      bindings->rw_buffer(1, offsets_ptr, offsets_bytes);
      if (strided_level) {
        bind_params(bindings);
      }
      const uint32_t groups = static_cast<uint32_t>(
          (plan.levels[level] + kBlockSize - 1) / kBlockSize);
      const bool reverse_level = plan.reverse && level == 0;
      Pipeline *pipeline = reverse_level
                               ? plan.scan_add_reverse
                               : (strided_level ? plan.scan_add_strided
                                                : plan.scan_add);
      const char *scope = reverse_level
                              ? plan.scan_add_reverse_scope
                              : (strided_level ? plan.scan_add_strided_scope
                                               : plan.scan_add_scope);
      dispatch_pipeline(cmdlist, pipeline, bindings, groups, 1, 1,
                        scope_name(scope));
      barrier_level(cmdlist, level);
    }
  }
}

void record_vulkan_i32_scan(Device *op_device,
                            CommandList *cmdlist,
                            const VulkanScanDispatchPlan &plan,
                            bool profiler_scopes) {
  record_vulkan_scan(op_device, cmdlist, plan, profiler_scopes);
}

size_t enqueue_vulkan_scan(Program *program,
                           VulkanScanCache &cache,
                           DeviceAllocation data_alloc,
                           size_t n,
                           int value_type,
                           bool profiler_scopes,
                           bool member_source = false,
                           size_t offset = 0,
                           size_t stride = 0,
                           size_t data_offset = 0,
                           bool reverse = false) {
  auto plan = prepare_vulkan_scan(program, cache, data_alloc, n, value_type,
                                  member_source, offset, stride, data_offset,
                                  reverse);
  if (plan.n <= 1) {
    return 0;
  }
  auto record_scan =
      [plan, profiler_scopes](Device *op_device, CommandList *cmdlist) {
        record_vulkan_scan(op_device, cmdlist, plan, profiler_scopes);
      };
  VulkanCommandReplayKey command_key;
  command_key.push(60);
  command_key.push(reverse ? 1 : 0);
  command_key.push(static_cast<uint64_t>(value_type));
  command_key.push(member_source ? 1 : 0);
  command_key.push(data_alloc.alloc_id);
  command_key.push(vulkan_allocation_generation(data_alloc));
  command_key.push(static_cast<uint64_t>(data_offset));
  command_key.push(static_cast<uint64_t>(n));
  command_key.push(static_cast<uint64_t>(plan.item_size));
  command_key.push(static_cast<uint64_t>(plan.data_bytes));
  command_key.push(plan.workspace_alloc.alloc_id);
  command_key.push(vulkan_allocation_generation(plan.workspace_alloc));
  command_key.push(static_cast<uint64_t>(plan.workspace_bytes));
  command_key.push(plan.dummy_sums_alloc.alloc_id);
  command_key.push(vulkan_allocation_generation(plan.dummy_sums_alloc));
  command_key.push(plan.params_alloc.alloc_id);
  command_key.push(vulkan_allocation_generation(plan.params_alloc));
  command_key.push(static_cast<uint64_t>(plan.params_bytes));
  command_key.push(static_cast<uint64_t>(offset));
  command_key.push(static_cast<uint64_t>(stride));
  command_key.push(plan.use_small_subgroup ? 1 : 0);
  command_key.push(static_cast<uint64_t>(plan.levels.size()));
  command_key.push(static_cast<uint64_t>(plan.workspace_offsets.size()));
  command_key.push_ptr(plan.scan_small);
  command_key.push_ptr(plan.scan_block);
  command_key.push_ptr(plan.scan_add);
  command_key.push_ptr(plan.scan_block_strided);
  command_key.push_ptr(plan.scan_add_strided);
  command_key.push_ptr(plan.scan_small_reverse);
  command_key.push_ptr(plan.scan_block_reverse);
  command_key.push_ptr(plan.scan_add_reverse);
  Device *device = program->get_compute_device();
  TI_ERROR_IF(!device, "Vulkan native scan requires a compute device.");
  if (!cache.scan_command_replay.submit_or_record(program, device, command_key,
                                                  profiler_scopes,
                                                  record_scan)) {
    program->enqueue_compute_op_lambda(record_scan, {});
  }
  return plan.workspace_bytes;
}

size_t enqueue_vulkan_i32_scan(Program *program,
                               VulkanScanCache &cache,
                               DeviceAllocation data_alloc,
                               size_t n,
                               bool profiler_scopes) {
  return enqueue_vulkan_scan(program, cache, data_alloc, n, 0,
                             profiler_scopes);
}
}  // namespace

namespace vulkan_primitive_detail {
bool sparse_scan_needs_growth(Program *program,
                              Device *device,
                              std::size_t scan_workspace_request) {
  auto scan_cache_lease = get_scan_cache(program, device);
  auto &scan_cache = *scan_cache_lease;
  return scan_cache.has_workspace_allocs() &&
      scan_cache.needs_workspace_realloc(scan_workspace_request);
}

std::size_t reserve_sparse_scan(Program *program,
                                Device *device,
                                std::size_t scan_workspace_request) {
  auto scan_cache_lease = get_scan_cache(program, device);
  auto &scan_cache = *scan_cache_lease;
  scan_cache.ensure_workspace(scan_workspace_request);
  return scan_cache.allocated_bytes();
}
}  // namespace vulkan_primitive_detail

namespace gfx {
namespace {
class FixedVulkanScan final : public NativeOperation {
 public:
  FixedVulkanScan(Device &device, const ScanOperation &op)
      : device_(device), values_(op.values.pointer) {
    validate_native_shader_storage(Arch::vulkan, values_);
    resolve_native_storage_range(Arch::vulkan, values_, op.values.bytes);
    if (op.size > std::numeric_limits<std::uint32_t>::max())
      throw std::invalid_argument("Scan exceeds its Vulkan uint32 shader ABI");
    const auto &caps = device.get_caps();
    if (((op.value_type == 3 || op.value_type == 4) &&
         !caps.get(DeviceCapability::spirv_has_int64)) ||
        (op.value_type == 5 &&
         !caps.get(DeviceCapability::spirv_has_float64)))
      throw std::invalid_argument("Vulkan scan dtype is unavailable on this device");
    scan_.ensure_device(&device);
    for (auto *ring :
         {&scan_.scan_small_bindings, &scan_.scan_small_strided_bindings,
          &scan_.scan_block_bindings, &scan_.scan_block_strided_bindings_ring,
          &scan_.scan_add_bindings, &scan_.scan_add_strided_bindings_ring})
      ring->exact_capacity = true;
    plan_ = prepare_vulkan_scan(nullptr, scan_, values_, op.size, op.value_type,
                                false, 0, 0, values_.offset);
  }
  Arch arch() const override {
    return Arch::vulkan;
  }
  Device &device() const override {
    return device_;
  }
  std::size_t workspace_bytes() const override {
    return scan_.allocated_bytes();
  }
  void record_vulkan(Device *device, CommandList *commands) override {
    record_vulkan_scan(device, commands, plan_, false);
  }
  NativeVulkanRecordingRequirements vulkan_recording_requirements() const override {
    NativeVulkanRecordingRequirements result;
    result.buffers = std::vector<DeviceAllocation>{values_};
    return result;
  }

 private:
  Device &device_;
  DevicePtr values_;
  VulkanScanCache scan_;
  VulkanScanDispatchPlan plan_;
};

class FixedVulkanCompact final : public NativeOperation {
 public:
  FixedVulkanCompact(Device &device, CompactOperation operation)
      : device_(device), operation_(std::move(operation)) {
  }
  Arch arch() const override {
    return Arch::vulkan;
  }
  Device &device() const override {
    return device_;
  }
  std::size_t workspace_bytes() const override {
    return operation_.size * sizeof(std::int32_t) + scan_.allocated_bytes();
  }
  void prepare() {
    if (!operation_.size)
      return;
    const auto prefix_bytes = operation_.size * sizeof(std::int32_t);
    Device::AllocParams params{};
    params.size = prefix_bytes;
    params.usage = AllocUsage::Storage;
    auto [prefix, status] = device_.allocate_memory_unique(params);
    TI_ERROR_IF(status != RhiResult::success,
                "Failed to allocate fixed compact prefix");
    prefix_ = std::move(prefix);
    const auto limits = device_.get_storage_buffer_binding_limits();
    const auto alignment = limits.offset_alignment;
    offset_views_ = operation_.columns.size() > 1 ||
                    operation_.flags.offset % alignment ||
                    operation_.count.offset % alignment;
    for (const auto &column : operation_.columns)
      offset_views_ |= column.values.offset % alignment ||
                       column.output.offset % alignment;
    flags_pipeline_ = offset_views_
        ? create_pipeline(&device_, kCompactI32FlagsOffsetSpv, "vulkan_compact_flags_offset")
        : create_pipeline(&device_, kCompactI32FlagsSpv, "vulkan_compact_i32_flags");
    scatter_pipeline_ = offset_views_
        ? create_pipeline(&device_, kCompactI32ScatterOffsetSpv, "vulkan_compact_scatter_offset")
        : create_pipeline(&device_, kCompactI32ScatterSpv, "vulkan_compact_i32_scatter");
    // Bind an aligned enclosing range and address only the requested words.
    // No input copy, output-tail copy, or extra device allocation is needed.
    auto bind = [&](ShaderResourceSet *set, int index, DevicePtr pointer, size_t bytes) {
      const auto lead = pointer.offset % alignment;
      TI_ERROR_IF(lead % sizeof(uint32_t) || lead > limits.max_range ||
                      bytes > limits.max_range - lead ||
                      lead / sizeof(uint32_t) > std::numeric_limits<uint32_t>::max() ||
                      bytes / sizeof(uint32_t) > std::numeric_limits<uint32_t>::max() - lead / sizeof(uint32_t),
                  "Vulkan compact view exceeds its physical descriptor or uint32 address range");
      pointer.offset -= lead;
      set->rw_buffer(index, pointer, lead + bytes);
      return static_cast<uint32_t>(lead / sizeof(uint32_t));
    };
    flags_bindings_.reset(device_.create_resource_set());
    flags_push_ = {static_cast<uint32_t>(operation_.size),
                   bind(flags_bindings_.get(), 0, operation_.flags, prefix_bytes)};
    flags_bindings_->rw_buffer(1, prefix_->get_ptr(0), prefix_bytes);
    for (const auto &column : operation_.columns) {
      auto bindings = device_.create_resource_set_unique();
      const auto value_bytes = operation_.size * column.item_bytes;
      std::array<uint32_t, 7> push{
          static_cast<uint32_t>(operation_.size),
          static_cast<uint32_t>(column.item_bytes / sizeof(uint32_t)),
          bind(bindings.get(), 0, column.values, value_bytes),
          bind(bindings.get(), 1, operation_.flags, prefix_bytes),
          bind(bindings.get(), 3, column.output, value_bytes),
          bind(bindings.get(), 4, operation_.count, sizeof(std::int32_t)),
          scatter_bindings_.empty() ? 1u : 0u};
      bindings->rw_buffer(2, prefix_->get_ptr(0), prefix_bytes);
      scatter_push_.push_back(push);
      scatter_bindings_.push_back(std::move(bindings));
    }
    scan_.ensure_device(&device_);
    // This instance records once and keeps its exact sets until retirement.
    // The mutable JIT replay ring's reserve is unnecessary for a fixed frame.
    for (auto *ring :
         {&scan_.scan_small_bindings, &scan_.scan_small_strided_bindings,
          &scan_.scan_block_bindings, &scan_.scan_block_strided_bindings_ring,
          &scan_.scan_add_bindings, &scan_.scan_add_strided_bindings_ring})
      ring->exact_capacity = true;
    scan_plan_ =
        prepare_vulkan_i32_scan(nullptr, scan_, *prefix_, operation_.size);
  }
  void record_vulkan(Device *device, CommandList *commands) override {
    if (!operation_.size) {
      commands->buffer_fill(operation_.count, sizeof(std::int32_t), 0);
      return;
    }
    const auto flag_groups = static_cast<std::uint32_t>(
        (operation_.size + kBlockSize - 1) / kBlockSize);
    if (offset_views_)
      dispatch_pipeline_with_push_constants(commands, flags_pipeline_.get(),
          flags_bindings_.get(), flags_push_.data(), sizeof(flags_push_), flag_groups, 1, 1);
    else
      dispatch_pipeline(commands, flags_pipeline_.get(), flags_bindings_.get(),
                        flag_groups, 1, 1, nullptr);
    commands->buffer_barrier(*prefix_);
    record_vulkan_i32_scan(device, commands, scan_plan_, false);
    for (std::size_t c = 0; c < operation_.columns.size(); ++c) {
      const auto &column = operation_.columns[c];
      const auto words =
          operation_.size * (column.item_bytes / sizeof(std::uint32_t));
      const auto word_groups =
          static_cast<std::uint32_t>((words + kBlockSize - 1) / kBlockSize);
      if (offset_views_)
        dispatch_pipeline_with_push_constants(commands, scatter_pipeline_.get(),
            scatter_bindings_[c].get(), scatter_push_[c].data(),
            sizeof(scatter_push_[c]), word_groups, 1, 1);
      else
        dispatch_pipeline(commands, scatter_pipeline_.get(),
                          scatter_bindings_[c].get(), word_groups, 1, 1, nullptr);
      commands->buffer_barrier(column.output);
    }
    commands->buffer_barrier(operation_.count);
  }

  NativeVulkanRecordingRequirements vulkan_recording_requirements() const override {
    NativeVulkanRecordingRequirements result;
    result.buffers = std::vector<DeviceAllocation>{operation_.flags, operation_.count};
    for (const auto &column : operation_.columns) {
      result.buffers->push_back(column.values);
      result.buffers->push_back(column.output);
    }
    return result;
  }

 private:
  Device &device_;
  CompactOperation operation_;
  DeviceAllocationUnique prefix_;
  VulkanScanCache scan_;
  VulkanScanDispatchPlan scan_plan_;
  std::unique_ptr<Pipeline> flags_pipeline_, scatter_pipeline_;
  std::unique_ptr<ShaderResourceSet> flags_bindings_;
  std::vector<std::unique_ptr<ShaderResourceSet>> scatter_bindings_;
  bool offset_views_{false};
  std::array<uint32_t, 2> flags_push_{};
  std::vector<std::array<uint32_t, 7>> scatter_push_;
};
}  // namespace

std::shared_ptr<NativeOperation> prepare_vulkan_scan_operation(
    Device &device,
    const ScanOperation &operation) {
  return std::make_shared<FixedVulkanScan>(device, operation);
}

std::shared_ptr<NativeOperation> prepare_vulkan_compact_operation(
    Device &device,
    const CompactOperation &operation) {
  for (const auto &column : operation.columns)
    if (operation.size >
        std::numeric_limits<std::uint32_t>::max() / (column.item_bytes / 4))
      throw std::invalid_argument(
          "Vulkan compact exceeds its uint32 shader index ABI");
  auto result = std::make_shared<FixedVulkanCompact>(device, operation);
  result->prepare();
  return result;
}
}  // namespace gfx

bool Program::vulkan_scan_available() const {
  return supports_vulkan_primitive_workgroup(*this);
}

bool Program::vulkan_scan_value_type_available(int value_type) const {
  if (!vulkan_scan_available()) {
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

bool Program::vulkan_compact_available() const {
  return compile_config().arch == Arch::vulkan;
}

std::size_t Program::vulkan_inclusive_scan_ndarray(Ndarray *data,
                                                   int value_type) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native scan is only available on Vulkan.");
  TI_ERROR_IF(!data, "Vulkan native scan received null ndarray.");
  TI_ERROR_IF(data->shape.size() != 1,
              "Vulkan native scan expects a 1D ndarray.");
  TI_ERROR_IF(!vulkan_scan_value_type_available(value_type),
              "Vulkan native scan received an unsupported value type.");
  const size_t value_size = vulkan_scan_value_type_size(value_type);
  TI_ERROR_IF(data->get_element_size() != value_size,
              "Vulkan native scan dtype does not match the requested value type.");

  const size_t n = data->get_nelement();
  if (n <= 1) {
    return 0;
  }

  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(!device, "Vulkan native scan requires a compute device.");
  auto cache_lease = get_scan_cache(this, device);
  auto &cache = *cache_lease;
  return enqueue_vulkan_scan(this, cache, data->ndarray_alloc_, n, value_type,
                             profiler != nullptr);
}

std::size_t Program::vulkan_inclusive_reverse_scan_ndarray(Ndarray *data,
                                                           int value_type) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native reverse scan is only available on Vulkan.");
  TI_ERROR_IF(!data, "Vulkan native reverse scan received null ndarray.");
  TI_ERROR_IF(data->shape.size() != 1,
              "Vulkan native reverse scan expects a 1D ndarray.");
  TI_ERROR_IF(!vulkan_scan_value_type_available(value_type),
              "Vulkan native reverse scan received an unsupported value type.");
  const size_t value_size = vulkan_scan_value_type_size(value_type);
  TI_ERROR_IF(data->get_element_size() != value_size,
              "Vulkan native reverse scan dtype does not match the requested "
              "value type.");

  const size_t n = data->get_nelement();
  if (n <= 1) {
    return 0;
  }

  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(!device, "Vulkan native reverse scan requires a compute device.");
  auto cache_lease = get_scan_cache(this, device);
  auto &cache = *cache_lease;
  return enqueue_vulkan_scan(this, cache, data->ndarray_alloc_, n, value_type,
                             profiler != nullptr, false, 0, 0, 0, true);
}

std::size_t Program::vulkan_inclusive_scan_member_ndarray(
    Ndarray *data,
    int value_type,
    std::size_t offset,
    std::size_t stride) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native strided scan is only available on Vulkan.");
  check_vulkan_scan_member_request(data, value_type, offset, stride);
  TI_ERROR_IF(!vulkan_scan_value_type_available(value_type),
              "Vulkan native strided scan received an unsupported value type.");

  const size_t n = data->get_nelement();
  if (n <= 1) {
    return 0;
  }

  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(!device, "Vulkan native strided scan requires a compute device.");
  auto cache_lease = get_scan_cache(this, device);
  auto &cache = *cache_lease;
  return enqueue_vulkan_scan(this, cache, data->ndarray_alloc_, n, value_type,
                             profiler != nullptr, true, offset, stride);
}

std::size_t Program::vulkan_inclusive_reverse_scan_member_ndarray(
    Ndarray *data,
    int value_type,
    std::size_t offset,
    std::size_t stride) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native strided reverse scan is only available on Vulkan.");
  check_vulkan_scan_member_request(data, value_type, offset, stride);
  TI_ERROR_IF(!vulkan_scan_value_type_available(value_type),
              "Vulkan native strided reverse scan received an unsupported "
              "value type.");

  const size_t n = data->get_nelement();
  if (n <= 1) {
    return 0;
  }

  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(!device,
              "Vulkan native strided reverse scan requires a compute device.");
  auto cache_lease = get_scan_cache(this, device);
  auto &cache = *cache_lease;
  return enqueue_vulkan_scan(this, cache, data->ndarray_alloc_, n, value_type,
                             profiler != nullptr, true, offset, stride, 0,
                             true);
}

std::size_t Program::vulkan_inclusive_scan_dense_field(SNode *data,
                                                       int value_type,
                                                       std::size_t n) {
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native dense field scan is only available on Vulkan.");
  TI_ERROR_IF(!data, "Vulkan native dense field scan received null field.");
  TI_ERROR_IF(!vulkan_scan_value_type_available(value_type),
              "Vulkan native dense field scan received an unsupported value "
              "type.");
  const size_t value_size = vulkan_scan_value_type_size(value_type);
  DevicePtr ptr = get_dense_field_device_ptr(data);
  const size_t stride = get_dense_field_stride(data, value_size);
  TI_ERROR_IF(stride < value_size,
              "Vulkan native dense field scan source stride is smaller than "
              "value size.");
  TI_ERROR_IF(ptr.offset % value_size != 0 || stride % value_size != 0,
              "Vulkan native dense field scan source offset/stride must align "
              "to value size.");
  TI_ERROR_IF(ptr.offset % sizeof(uint32_t) != 0 ||
                  stride % sizeof(uint32_t) != 0,
              "Vulkan native dense field scan source offset/stride must be "
              "uint32-word aligned.");
  if (n <= 1) {
    return 0;
  }

  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(!device, "Vulkan native dense field scan requires a compute device.");
  auto cache_lease = get_scan_cache(this, device);
  auto &cache = *cache_lease;
  DeviceAllocation alloc{ptr.device, ptr.alloc_id};
  if (stride == value_size) {
    return enqueue_vulkan_scan(this, cache, alloc, n, value_type,
                               profiler != nullptr, false, 0, value_size,
                               ptr.offset);
  }
  return enqueue_vulkan_scan(this, cache, alloc, n, value_type,
                             profiler != nullptr, true, ptr.offset, stride);
}

std::size_t Program::vulkan_inclusive_reverse_scan_dense_field(SNode *data,
                                                               int value_type,
                                                               std::size_t n) {
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native dense field reverse scan is only available on "
              "Vulkan.");
  TI_ERROR_IF(!data,
              "Vulkan native dense field reverse scan received null field.");
  TI_ERROR_IF(!vulkan_scan_value_type_available(value_type),
              "Vulkan native dense field reverse scan received an unsupported "
              "value type.");
  const size_t value_size = vulkan_scan_value_type_size(value_type);
  DevicePtr ptr = get_dense_field_device_ptr(data);
  const size_t stride = get_dense_field_stride(data, value_size);
  TI_ERROR_IF(stride < value_size,
              "Vulkan native dense field reverse scan source stride is "
              "smaller than value size.");
  TI_ERROR_IF(ptr.offset % value_size != 0 || stride % value_size != 0,
              "Vulkan native dense field reverse scan source offset/stride "
              "must align to value size.");
  TI_ERROR_IF(ptr.offset % sizeof(uint32_t) != 0 ||
                  stride % sizeof(uint32_t) != 0,
              "Vulkan native dense field reverse scan source offset/stride "
              "must be uint32-word aligned.");
  if (n <= 1) {
    return 0;
  }

  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(!device,
              "Vulkan native dense field reverse scan requires a compute "
              "device.");
  auto cache_lease = get_scan_cache(this, device);
  auto &cache = *cache_lease;
  DeviceAllocation alloc{ptr.device, ptr.alloc_id};
  if (stride == value_size) {
    return enqueue_vulkan_scan(this, cache, alloc, n, value_type,
                               profiler != nullptr, false, 0, value_size,
                               ptr.offset, true);
  }
  return enqueue_vulkan_scan(this, cache, alloc, n, value_type,
                             profiler != nullptr, true, ptr.offset, stride, 0,
                             true);
}

std::size_t Program::vulkan_inclusive_scan_dense_field_packed(SNode *data,
                                                              int value_type,
                                                              std::size_t n,
                                                              int lane_count) {
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native packed dense field scan is only available on "
              "Vulkan.");
  TI_ERROR_IF(!data,
              "Vulkan native packed dense field scan received null field.");
  TI_ERROR_IF(!vulkan_scan_value_type_available(value_type),
              "Vulkan native packed dense field scan received an unsupported "
              "value type.");
  const size_t value_size = vulkan_scan_value_type_size(value_type);
  const size_t item_bytes =
      value_size * static_cast<size_t>(std::max(1, lane_count));
  TI_ERROR_IF(lane_count <= 0,
              "Vulkan native packed dense field scan received an invalid lane "
              "count.");
  DevicePtr ptr = get_dense_field_device_ptr(data);
  TI_ERROR_IF(get_dense_field_stride(data, value_size) != item_bytes,
              "Vulkan native packed dense field scan expects a packed "
              "contiguous MatrixField layout.");
  TI_ERROR_IF(ptr.offset % value_size != 0 || item_bytes % value_size != 0,
              "Vulkan native packed dense field scan source offset/stride "
              "must align to value size.");
  TI_ERROR_IF(ptr.offset % sizeof(uint32_t) != 0 ||
                  item_bytes % sizeof(uint32_t) != 0,
              "Vulkan native packed dense field scan source offset/stride "
              "must be uint32-word aligned.");
  if (n <= 1) {
    return 0;
  }

  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(!device,
              "Vulkan native packed dense field scan requires a compute "
              "device.");
  auto cache_lease = get_scan_cache(this, device);
  auto &cache = *cache_lease;
  DeviceAllocation alloc{ptr.device, ptr.alloc_id};
  std::size_t temp_bytes = 0;
  for (int lane = 0; lane < lane_count; ++lane) {
    temp_bytes = std::max(
        temp_bytes,
        enqueue_vulkan_scan(this, cache, alloc, n, value_type,
                            profiler != nullptr, true,
                            ptr.offset + static_cast<size_t>(lane) * value_size,
                            item_bytes));
  }
  return temp_bytes;
}

std::size_t Program::vulkan_inclusive_reverse_scan_dense_field_packed(
    SNode *data,
    int value_type,
    std::size_t n,
    int lane_count) {
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native packed dense field reverse scan is only "
              "available on Vulkan.");
  TI_ERROR_IF(!data,
              "Vulkan native packed dense field reverse scan received null "
              "field.");
  TI_ERROR_IF(!vulkan_scan_value_type_available(value_type),
              "Vulkan native packed dense field reverse scan received an "
              "unsupported value type.");
  const size_t value_size = vulkan_scan_value_type_size(value_type);
  const size_t item_bytes =
      value_size * static_cast<size_t>(std::max(1, lane_count));
  TI_ERROR_IF(lane_count <= 0,
              "Vulkan native packed dense field reverse scan received an "
              "invalid lane count.");
  DevicePtr ptr = get_dense_field_device_ptr(data);
  TI_ERROR_IF(get_dense_field_stride(data, value_size) != item_bytes,
              "Vulkan native packed dense field reverse scan expects a packed "
              "contiguous MatrixField layout.");
  TI_ERROR_IF(ptr.offset % value_size != 0 || item_bytes % value_size != 0,
              "Vulkan native packed dense field reverse scan source "
              "offset/stride must align to value size.");
  TI_ERROR_IF(ptr.offset % sizeof(uint32_t) != 0 ||
                  item_bytes % sizeof(uint32_t) != 0,
              "Vulkan native packed dense field reverse scan source "
              "offset/stride must be uint32-word aligned.");
  if (n <= 1) {
    return 0;
  }

  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(!device,
              "Vulkan native packed dense field reverse scan requires a "
              "compute device.");
  auto cache_lease = get_scan_cache(this, device);
  auto &cache = *cache_lease;
  DeviceAllocation alloc{ptr.device, ptr.alloc_id};
  std::size_t temp_bytes = 0;
  for (int lane = 0; lane < lane_count; ++lane) {
    temp_bytes = std::max(
        temp_bytes,
        enqueue_vulkan_scan(this, cache, alloc, n, value_type,
                            profiler != nullptr, true,
                            ptr.offset + static_cast<size_t>(lane) * value_size,
                            item_bytes, 0, true));
  }
  return temp_bytes;
}

std::size_t Program::vulkan_compact_ndarray(Ndarray *values,
                                            Ndarray *flags,
                                            Ndarray *output,
                                            Ndarray *count,
                                            int value_type) {
  return vulkan_compact_ndarray_bounded(values, flags, output, count,
                                        value_type, nullptr, 0);
}

std::size_t Program::vulkan_compact_ndarray_bounded(
    Ndarray *values,
    Ndarray *flags,
    Ndarray *output,
    Ndarray *count,
    int value_type,
    Ndarray *dispatch_packet,
    int block_dim) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native compact is only available on Vulkan.");
  TI_ERROR_IF(!values || !flags || !output || !count,
              "Vulkan native compact received null ndarray.");
  TI_ERROR_IF(values->shape.size() != 1 || flags->shape.size() != 1 ||
                  output->shape.size() != 1 || count->shape.size() != 1,
              "Vulkan native compact expects 1D ndarrays.");
  TI_ERROR_IF(values->get_nelement() != flags->get_nelement(),
              "Vulkan native compact values and flags must have the same "
              "length.");
  TI_ERROR_IF(output->get_nelement() < values->get_nelement(),
              "Vulkan native compact output must have at least input length.");
  TI_ERROR_IF(count->get_nelement() < 1,
              "Vulkan native compact count must contain at least one item.");
  TI_ERROR_IF(dispatch_packet != nullptr &&
                  (dispatch_packet->shape.size() != 1 ||
                   dispatch_packet->get_nelement() < 4 ||
                   dispatch_packet->get_element_size() != sizeof(uint32_t)),
              "Vulkan bounded compact dispatch packet must contain at least "
              "four u32 words.");
  TI_ERROR_IF(dispatch_packet != nullptr &&
                  (block_dim <= 0 || block_dim > 1024),
              "Vulkan bounded compact block dimension must be in [1, 1024].");
  const size_t expected_value_bytes =
      (value_type == 0 || value_type == 1 || value_type == 2)
          ? sizeof(uint32_t)
          : (value_type == 3 || value_type == 4 || value_type == 5)
                ? sizeof(uint64_t)
                : 0;
  TI_ERROR_IF(expected_value_bytes == 0,
              "Vulkan native compact received an unsupported value type.");
  const size_t item_bytes = values->get_element_size();
  TI_ERROR_IF(item_bytes == 0 || item_bytes % sizeof(uint32_t) != 0 ||
                  output->get_element_size() != item_bytes ||
                  flags->get_element_size() != sizeof(int32_t) ||
                  count->get_element_size() != sizeof(int32_t),
              "Vulkan native compact received mismatched value/flag/count "
              "dtypes or a non-4-byte-aligned payload.");

  const size_t n = values->get_nelement();
  if (n == 0) {
    return 0;
  }
  const size_t item_words = item_bytes / sizeof(uint32_t);
  const size_t word_count = n * item_words;
  TI_ERROR_IF(word_count >
                  static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native compact word count exceeds UINT32_MAX.");

  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(!device, "Vulkan native compact requires a compute device.");
  auto cache_lease = get_compact_cache(this, device);
  auto &cache = *cache_lease;
  cache.ensure_compact_pipelines(device);
  const size_t prefix_bytes = n * sizeof(int32_t);
  if (cache.has_workspace_allocs() &&
      cache.needs_prefix_realloc(prefix_bytes)) {
    synchronize();
  }
  cache.ensure_prefix(prefix_bytes);
  const size_t value_total_bytes = n * item_bytes;

  DeviceAllocation values_alloc = values->ndarray_alloc_;
  DeviceAllocation flags_alloc = flags->ndarray_alloc_;
  DeviceAllocation output_alloc = output->ndarray_alloc_;
  DeviceAllocation count_alloc = count->ndarray_alloc_;
  DeviceAllocation packet_alloc =
      dispatch_packet ? dispatch_packet->ndarray_alloc_ : kDeviceNullAllocation;
  DeviceAllocation prefix_alloc = cache.prefix;
  Pipeline *flags_pipeline = cache.compact_i32_flags.get();
  Pipeline *scatter_pipeline =
      dispatch_packet ? cache.compact_i32_scatter_packet.get()
                      : cache.compact_i32_scatter.get();
  const bool profiler_scopes = profiler != nullptr;
  const uint32_t flag_groups =
      static_cast<uint32_t>((n + kBlockSize - 1) / kBlockSize);
  const uint32_t word_groups =
      static_cast<uint32_t>((word_count + kBlockSize - 1) / kBlockSize);
  const int compact_fuse_max_n_config =
      get_environ_config("TI_VULKAN_COMPACT_FUSE_MAX_N", 4096);
  const bool use_fused_recording =
      compact_fuse_max_n_config > 0 &&
      n <= static_cast<size_t>(compact_fuse_max_n_config);
  ShaderResourceSet *flags_resource_set =
      cache
          .bind_flags_resource_set(this, flags_alloc, 0, prefix_alloc,
                                   prefix_bytes)
          .bindings;
  ShaderResourceSet *scatter_resource_set = nullptr;
  if (dispatch_packet) {
    scatter_resource_set =
        cache
            .bind_scatter_packet_resource_set(
                this, values_alloc, 0, value_total_bytes, flags_alloc, 0,
                prefix_bytes, prefix_alloc, output_alloc, 0, count_alloc, 0,
                packet_alloc, 0)
            .bindings;
  } else {
    scatter_resource_set =
        cache
            .bind_scatter_resource_set(this, values_alloc, 0,
                                       value_total_bytes, flags_alloc, 0,
                                       prefix_bytes, prefix_alloc, output_alloc,
                                       0, count_alloc, 0)
            .bindings;
  }

  if (use_fused_recording) {
    auto scan_plan = prepare_vulkan_i32_scan(this, cache.scan, prefix_alloc, n);
    cache.cached_bytes = cache.allocated_bytes();
    auto record_compact_fused =
        [flags_alloc, prefix_alloc, prefix_bytes, flags_pipeline, flag_groups,
         values_alloc, output_alloc, count_alloc, scatter_pipeline, scan_plan,
         value_total_bytes, word_groups, flags_resource_set,
         scatter_resource_set, packet_alloc,
         profiler_scopes](Device *op_device, CommandList *cmdlist) {
          {
            ShaderResourceSet *bindings = flags_resource_set;
            dispatch_pipeline(cmdlist, flags_pipeline, bindings,
                              flag_groups, 1, 1,
                              profiler_scopes ? "vulkan_compact_i32_flags"
                                              : nullptr);
            cmdlist->buffer_barrier(prefix_alloc);
          }
          record_vulkan_i32_scan(op_device, cmdlist, scan_plan,
                                 profiler_scopes);
          {
            ShaderResourceSet *bindings = scatter_resource_set;
            dispatch_pipeline(cmdlist, scatter_pipeline, bindings,
                              word_groups, 1, 1,
                              profiler_scopes ? "vulkan_compact_i32_scatter"
                                              : nullptr);
          }
          cmdlist->buffer_barrier(output_alloc);
          cmdlist->buffer_barrier(count_alloc);
          if (packet_alloc != kDeviceNullAllocation) {
            cmdlist->buffer_barrier(packet_alloc);
          }
        };
    VulkanCommandReplayKey command_key = make_vulkan_compact_fused_command_key(
        false, value_type, values_alloc, 0, value_total_bytes, flags_alloc, 0,
        output_alloc, 0, count_alloc, 0, prefix_alloc, prefix_bytes,
        flag_groups, word_groups, flags_pipeline, scatter_pipeline,
        flags_resource_set, scatter_resource_set, scan_plan);
    if (!cache.ndarray_fused_command_replay.submit_or_record(
            this, device, command_key, profiler_scopes,
            record_compact_fused)) {
      enqueue_compute_op_lambda(record_compact_fused, {});
    }
    return cache.cached_bytes;
  }

  auto record_compact_flags =
      [flags_alloc, prefix_alloc, prefix_bytes, flags_pipeline, flag_groups,
       flags_resource_set,
       profiler_scopes](Device * /*op_device*/, CommandList *cmdlist) {
        ShaderResourceSet *bindings = flags_resource_set;
        dispatch_pipeline(cmdlist, flags_pipeline, bindings, flag_groups,
                          1, 1,
                          profiler_scopes ? "vulkan_compact_i32_flags"
                                          : nullptr);
        cmdlist->buffer_barrier(prefix_alloc);
      };
  VulkanCommandReplayKey flags_command_key;
  flags_command_key.push(70);
  push_vulkan_command_key_range(flags_command_key, flags_alloc, 0,
                                prefix_bytes);
  push_vulkan_command_key_range(flags_command_key, prefix_alloc, 0,
                                prefix_bytes);
  flags_command_key.push(flag_groups);
  flags_command_key.push_ptr(flags_pipeline);
  flags_command_key.push_ptr(flags_resource_set);
  if (!cache.ndarray_flags_command_replay.submit_or_record(
          this, device, flags_command_key, profiler_scopes,
          record_compact_flags)) {
    enqueue_compute_op_lambda(record_compact_flags, {});
  }

  enqueue_vulkan_i32_scan(this, cache.scan, prefix_alloc, n, profiler_scopes);
  cache.cached_bytes = cache.allocated_bytes();

  auto record_compact_scatter =
      [values_alloc, flags_alloc, prefix_alloc, output_alloc, count_alloc,
       prefix_bytes, value_total_bytes, scatter_pipeline, word_groups,
       scatter_resource_set, packet_alloc,
       profiler_scopes](Device * /*op_device*/, CommandList *cmdlist) {
        ShaderResourceSet *bindings = scatter_resource_set;
        dispatch_pipeline(cmdlist, scatter_pipeline, bindings,
                          word_groups, 1, 1,
                          profiler_scopes ? "vulkan_compact_i32_scatter"
                                          : nullptr);
        cmdlist->buffer_barrier(output_alloc);
        cmdlist->buffer_barrier(count_alloc);
        if (packet_alloc != kDeviceNullAllocation) {
          cmdlist->buffer_barrier(packet_alloc);
        }
      };
  VulkanCommandReplayKey scatter_command_key;
  scatter_command_key.push(71);
  scatter_command_key.push(static_cast<uint64_t>(value_type));
  push_vulkan_command_key_range(scatter_command_key, values_alloc, 0,
                                value_total_bytes);
  push_vulkan_command_key_range(scatter_command_key, flags_alloc, 0,
                                prefix_bytes);
  push_vulkan_command_key_range(scatter_command_key, prefix_alloc, 0,
                                prefix_bytes);
  push_vulkan_command_key_range(scatter_command_key, output_alloc, 0,
                                value_total_bytes);
  push_vulkan_command_key_range(scatter_command_key, count_alloc, 0,
                                sizeof(int32_t));
  if (packet_alloc != kDeviceNullAllocation) {
    push_vulkan_command_key_range(scatter_command_key, packet_alloc, 0,
                                  4 * sizeof(uint32_t));
  }
  scatter_command_key.push(word_groups);
  scatter_command_key.push_ptr(scatter_pipeline);
  scatter_command_key.push_ptr(scatter_resource_set);
  if (!cache.ndarray_scatter_command_replay.submit_or_record(
          this, device, scatter_command_key, profiler_scopes,
          record_compact_scatter)) {
    enqueue_compute_op_lambda(record_compact_scatter, {});
  }
  return cache.cached_bytes;
}

std::size_t Program::vulkan_compact_dense_field(SNode *values,
                                                SNode *flags,
                                                SNode *output,
                                                SNode *count,
                                                int value_type,
                                                std::size_t n) {
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native dense field compact is only available on Vulkan.");
  TI_ERROR_IF(!values || !flags || !output || !count,
              "Vulkan native dense field compact received null field.");
  const size_t expected_value_bytes =
      (value_type == 0 || value_type == 1 || value_type == 2)
          ? sizeof(uint32_t)
          : (value_type == 3 || value_type == 4 || value_type == 5)
                ? sizeof(uint64_t)
                : 0;
  TI_ERROR_IF(expected_value_bytes == 0,
              "Vulkan native dense field compact received an unsupported "
              "value type.");
  const size_t item_bytes = expected_value_bytes;
  TI_ERROR_IF(item_bytes % sizeof(uint32_t) != 0,
              "Vulkan native dense field compact received a non-4-byte-"
              "aligned payload.");
  const size_t values_stride = get_dense_field_stride(values, item_bytes);
  const size_t flags_stride = get_dense_field_stride(flags, sizeof(int32_t));
  const size_t output_stride = get_dense_field_stride(output, item_bytes);
  const size_t count_stride = get_dense_field_stride(count, sizeof(int32_t));
  TI_ERROR_IF(values_stride != item_bytes || output_stride != item_bytes ||
                  flags_stride != sizeof(int32_t) ||
                  count_stride < sizeof(int32_t),
              "Vulkan native dense field compact requires contiguous values, "
              "flags, and output fields.");
  return vulkan_compact_ranges(
      get_dense_field_device_ptr(values), get_dense_field_device_ptr(flags),
      get_dense_field_device_ptr(output), get_dense_field_device_ptr(count),
      item_bytes, n, false);
}

std::size_t Program::vulkan_compact_ranges(DevicePtr values_ptr,
                                         DevicePtr flags_ptr,
                                         DevicePtr output_ptr,
                                         DevicePtr count_ptr,
                                         std::size_t item_bytes,
                                         std::size_t n,
                                         bool reuse_prefix) {
  if (n == 0) {
    return 0;
  }
  const size_t item_words = item_bytes / sizeof(uint32_t);
  const size_t word_count = n * item_words;
  TI_ERROR_IF(word_count >
                  static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native dense field compact word count exceeds "
              "UINT32_MAX.");

  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(!device, "Vulkan native dense field compact requires a compute device.");
  auto cache_lease = get_compact_cache(this, device);
  auto &cache = *cache_lease;
  cache.ensure_compact_pipelines(device);
  const size_t prefix_bytes = n * sizeof(int32_t);
  if (cache.has_workspace_allocs() &&
      cache.needs_prefix_realloc(prefix_bytes)) {
    synchronize();
  }
  cache.ensure_prefix(prefix_bytes);
  const size_t value_total_bytes = n * item_bytes;

  DeviceAllocation values_alloc{values_ptr.device, values_ptr.alloc_id};
  DeviceAllocation flags_alloc{flags_ptr.device, flags_ptr.alloc_id};
  DeviceAllocation output_alloc{output_ptr.device, output_ptr.alloc_id};
  DeviceAllocation count_alloc{count_ptr.device, count_ptr.alloc_id};
  const size_t values_offset = values_ptr.offset;
  const size_t flags_offset = flags_ptr.offset;
  const size_t output_offset = output_ptr.offset;
  const size_t count_offset = count_ptr.offset;
  const auto limits = device->get_storage_buffer_binding_limits();
  const auto alignment = limits.offset_alignment;
  const bool offset_views = values_offset % alignment || flags_offset % alignment ||
                            output_offset % alignment || count_offset % alignment;
  if (offset_views)
    cache.ensure_offset_pipelines(device);
  DeviceAllocation prefix_alloc = cache.prefix;
  Pipeline *flags_pipeline = offset_views ? cache.compact_offset_flags.get()
                                         : cache.compact_i32_flags.get();
  Pipeline *scatter_pipeline = offset_views ? cache.compact_offset_scatter.get()
                                           : cache.compact_i32_scatter.get();
  const bool profiler_scopes = profiler != nullptr;
  const uint32_t flag_groups =
      static_cast<uint32_t>((n + kBlockSize - 1) / kBlockSize);
  const uint32_t word_groups =
      static_cast<uint32_t>((word_count + kBlockSize - 1) / kBlockSize);
  const int compact_fuse_max_n_config =
      get_environ_config("TI_VULKAN_COMPACT_FUSE_MAX_N", 4096);
  const bool use_fused_recording =
      compact_fuse_max_n_config > 0 &&
      n <= static_cast<size_t>(compact_fuse_max_n_config);
  // Scalar-aligned subviews may violate descriptor-offset alignment. Bind an
  // aligned enclosing range and use the existing offset shaders, as fixed AOT
  // compaction does. Preserve the Program arena, prefix reuse and replay caches.
  auto request = [&](DeviceAllocation allocation, uint64_t offset, size_t bytes) {
    const auto lead = offset % alignment;
    TI_ERROR_IF(lead % sizeof(uint32_t) || lead > limits.max_range ||
                    bytes > limits.max_range - lead ||
                    lead / sizeof(uint32_t) > std::numeric_limits<uint32_t>::max() ||
                    bytes / sizeof(uint32_t) > std::numeric_limits<uint32_t>::max() - lead / sizeof(uint32_t),
                "Vulkan compact view exceeds its physical descriptor or uint32 address range");
    return rw_buffer_request(allocation, offset - lead, bytes + lead);
  };
  ShaderResourceSet *flags_resource_set;
  ShaderResourceSet *scatter_resource_set;
  if (offset_views) {
    flags_resource_set = cache.flags_bindings.bind(this, device,
        std::array<VulkanRwBufferBindingRequest, 2>{
            request(flags_alloc, flags_offset, prefix_bytes),
            request(prefix_alloc, 0, prefix_bytes)}).bindings;
    scatter_resource_set = cache.scatter_bindings.bind(this, device,
        std::array<VulkanRwBufferBindingRequest, 5>{
            request(values_alloc, values_offset, value_total_bytes),
            request(flags_alloc, flags_offset, prefix_bytes),
            request(prefix_alloc, 0, prefix_bytes),
            request(output_alloc, output_offset, value_total_bytes),
            request(count_alloc, count_offset, sizeof(int32_t))}).bindings;
  } else {
    flags_resource_set =
      cache
          .bind_flags_resource_set(this, flags_alloc, flags_offset,
                                   prefix_alloc, prefix_bytes)
          .bindings;
    scatter_resource_set =
      cache
          .bind_scatter_resource_set(
              this, values_alloc, values_offset, value_total_bytes, flags_alloc,
              flags_offset, prefix_bytes, prefix_alloc, output_alloc,
              output_offset, count_alloc, count_offset)
          .bindings;

  }
  const std::array<uint32_t, 2> flags_push{
      static_cast<uint32_t>(n), static_cast<uint32_t>(flags_offset % alignment / 4)};
  const std::array<uint32_t, 7> scatter_push{
      static_cast<uint32_t>(n), static_cast<uint32_t>(item_words),
      static_cast<uint32_t>(values_offset % alignment / 4),
      static_cast<uint32_t>(flags_offset % alignment / 4),
      static_cast<uint32_t>(output_offset % alignment / 4),
      static_cast<uint32_t>(count_offset % alignment / 4), reuse_prefix ? 0u : 1u};
  auto dispatch_flags = [=](CommandList *commands) {
    const char *scope = profiler_scopes ? "vulkan_compact_i32_flags" : nullptr;
    if (offset_views)
      dispatch_pipeline_with_push_constants(commands, flags_pipeline, flags_resource_set,
          flags_push.data(), sizeof(flags_push), flag_groups, 1, 1, scope);
    else
      dispatch_pipeline(commands, flags_pipeline, flags_resource_set, flag_groups, 1, 1, scope);
  };
  auto dispatch_scatter = [=](CommandList *commands) {
    const char *scope = profiler_scopes ? "vulkan_compact_i32_scatter" : nullptr;
    if (offset_views)
      dispatch_pipeline_with_push_constants(commands, scatter_pipeline, scatter_resource_set,
          scatter_push.data(), sizeof(scatter_push), word_groups, 1, 1, scope);
    else
      dispatch_pipeline(commands, scatter_pipeline, scatter_resource_set, word_groups, 1, 1, scope);
  };

  if (use_fused_recording && !reuse_prefix) {
    auto scan_plan = prepare_vulkan_i32_scan(this, cache.scan, prefix_alloc, n);
    cache.cached_bytes = cache.allocated_bytes();
    auto record_compact_fused =
        [prefix_alloc, output_alloc, count_alloc, scan_plan, profiler_scopes,
         dispatch_flags, dispatch_scatter](Device *op_device, CommandList *cmdlist) {
          dispatch_flags(cmdlist);
          cmdlist->buffer_barrier(prefix_alloc);
          record_vulkan_i32_scan(op_device, cmdlist, scan_plan,
                                 profiler_scopes);
          dispatch_scatter(cmdlist);
          cmdlist->buffer_barrier(output_alloc);
          cmdlist->buffer_barrier(count_alloc);
        };
    VulkanCommandReplayKey command_key = make_vulkan_compact_fused_command_key(
        true, static_cast<int>(item_words), values_alloc, values_offset,
        value_total_bytes, flags_alloc, flags_offset, output_alloc, output_offset, count_alloc,
        count_offset, prefix_alloc, prefix_bytes, flag_groups, word_groups,
        flags_pipeline, scatter_pipeline, flags_resource_set,
        scatter_resource_set, scan_plan);
    if (!cache.dense_field_fused_command_replay.submit_or_record(
            this, device, command_key, profiler_scopes,
            record_compact_fused)) {
      enqueue_compute_op_lambda(record_compact_fused, {});
    }
    return cache.cached_bytes;
  }

  auto record_compact_flags =
      [prefix_alloc, dispatch_flags](Device * /*op_device*/, CommandList *cmdlist) {
        dispatch_flags(cmdlist);
        cmdlist->buffer_barrier(prefix_alloc);
      };
  VulkanCommandReplayKey flags_command_key;
  flags_command_key.push(72);
  push_vulkan_command_key_range(flags_command_key, flags_alloc, flags_offset,
                                prefix_bytes);
  push_vulkan_command_key_range(flags_command_key, prefix_alloc, 0,
                                prefix_bytes);
  flags_command_key.push(flag_groups);
  flags_command_key.push_ptr(flags_pipeline);
  flags_command_key.push_ptr(flags_resource_set);
  if (!reuse_prefix &&
      !cache.dense_field_flags_command_replay.submit_or_record(
          this, device, flags_command_key, profiler_scopes, record_compact_flags)) {
    enqueue_compute_op_lambda(record_compact_flags, {});
  }

  if (!reuse_prefix) {
    enqueue_vulkan_i32_scan(this, cache.scan, prefix_alloc, n, profiler_scopes);
  }
  cache.cached_bytes = cache.allocated_bytes();

  auto record_compact_scatter =
      [output_alloc, count_alloc, dispatch_scatter](
           Device * /*op_device*/, CommandList *cmdlist) {
        dispatch_scatter(cmdlist);
        cmdlist->buffer_barrier(output_alloc);
        cmdlist->buffer_barrier(count_alloc);
      };
  VulkanCommandReplayKey scatter_command_key;
  scatter_command_key.push(73);
  scatter_command_key.push(static_cast<uint64_t>(item_words));
  push_vulkan_command_key_range(scatter_command_key, values_alloc,
                                values_offset, value_total_bytes);
  push_vulkan_command_key_range(scatter_command_key, flags_alloc, flags_offset,
                                prefix_bytes);
  push_vulkan_command_key_range(scatter_command_key, prefix_alloc, 0,
                                prefix_bytes);
  push_vulkan_command_key_range(scatter_command_key, output_alloc,
                                output_offset, value_total_bytes);
  push_vulkan_command_key_range(scatter_command_key, count_alloc, count_offset,
                                sizeof(int32_t));
  scatter_command_key.push(word_groups);
  scatter_command_key.push(reuse_prefix);
  scatter_command_key.push_ptr(scatter_pipeline);
  scatter_command_key.push_ptr(scatter_resource_set);
  if (!cache.dense_field_scatter_command_replay.submit_or_record(
          this, device, scatter_command_key, profiler_scopes,
          record_compact_scatter)) {
    enqueue_compute_op_lambda(record_compact_scatter, {});
  }
  return cache.cached_bytes;
}

std::size_t Program::vulkan_compact_i32_ndarray(Ndarray *values,
                                                Ndarray *flags,
                                                Ndarray *output,
                                                Ndarray *count) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  return vulkan_compact_ndarray(values, flags, output, count, 0);
}

}  // namespace taichi::lang

#endif  // TI_WITH_VULKAN
