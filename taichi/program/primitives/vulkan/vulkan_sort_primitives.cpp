#include "taichi/program/primitives/vulkan/vulkan_primitive_support.h"

#if defined(TI_WITH_VULKAN)

namespace taichi::lang {
using namespace vulkan_primitive_detail;

namespace {
static const uint32_t kInitI32Spv[] =
#include "taichi/program/vulkan_sort_shaders/init_i32.comp.spv.h"
    ;
static const uint32_t kCopyI32Spv[] =
#include "taichi/program/vulkan_sort_shaders/copy_i32.comp.spv.h"
    ;
static const uint32_t kSortInitU32IndexSpv[] =
#include "taichi/program/vulkan_sort_shaders/sort_init_u32_index.comp.spv.h"
    ;
static const uint32_t kSortInitI32IndexSpv[] =
#include "taichi/program/vulkan_sort_shaders/sort_init_i32_index.comp.spv.h"
    ;
static const uint32_t kSortInitF32IndexSpv[] =
#include "taichi/program/vulkan_sort_shaders/sort_init_f32_index.comp.spv.h"
    ;
static const uint32_t kSortInitU64IndexSpv[] =
#include "taichi/program/vulkan_sort_shaders/sort_init_u64_index.comp.spv.h"
    ;
static const uint32_t kSortInitI64IndexSpv[] =
#include "taichi/program/vulkan_sort_shaders/sort_init_i64_index.comp.spv.h"
    ;
static const uint32_t kSortInitF64IndexSpv[] =
#include "taichi/program/vulkan_sort_shaders/sort_init_f64_index.comp.spv.h"
    ;
static const uint32_t kGatherU32ByU32Spv[] =
#include "taichi/program/vulkan_sort_shaders/gather_u32_by_u32.comp.spv.h"
    ;
static const uint32_t kPrefixBlockSpv[] =
#include "taichi/program/vulkan_sort_shaders/prefix_block.comp.spv.h"
    ;
static const uint32_t kPrefixChunksSpv[] =
#include "taichi/program/vulkan_sort_shaders/prefix_chunks.comp.spv.h"
    ;
static const uint32_t kPrefixSingleChunkSpv[] =
#include "taichi/program/vulkan_sort_shaders/prefix_single_chunk.comp.spv.h"
    ;
static const uint32_t kRankHistShift0Spv[] =
#include "taichi/program/vulkan_sort_shaders/rank_hist_shift0.comp.spv.h"
    ;
static const uint32_t kRankHistShift4Spv[] =
#include "taichi/program/vulkan_sort_shaders/rank_hist_shift4.comp.spv.h"
    ;
static const uint32_t kRankHistShift8Spv[] =
#include "taichi/program/vulkan_sort_shaders/rank_hist_shift8.comp.spv.h"
    ;
static const uint32_t kRankHistShift12Spv[] =
#include "taichi/program/vulkan_sort_shaders/rank_hist_shift12.comp.spv.h"
    ;
static const uint32_t kRankHistShift16Spv[] =
#include "taichi/program/vulkan_sort_shaders/rank_hist_shift16.comp.spv.h"
    ;
static const uint32_t kRankHistShift20Spv[] =
#include "taichi/program/vulkan_sort_shaders/rank_hist_shift20.comp.spv.h"
    ;
static const uint32_t kRankHistShift24Spv[] =
#include "taichi/program/vulkan_sort_shaders/rank_hist_shift24.comp.spv.h"
    ;
static const uint32_t kRankHistShift28Spv[] =
#include "taichi/program/vulkan_sort_shaders/rank_hist_shift28.comp.spv.h"
    ;
static const uint32_t kRankHistSubgroupShift0Spv[] =
#include "taichi/program/vulkan_sort_shaders/rank_hist_subgroup_shift0.comp.spv.h"
    ;
static const uint32_t kRankHistSubgroupShift4Spv[] =
#include "taichi/program/vulkan_sort_shaders/rank_hist_subgroup_shift4.comp.spv.h"
    ;
static const uint32_t kRankHistSubgroupShift8Spv[] =
#include "taichi/program/vulkan_sort_shaders/rank_hist_subgroup_shift8.comp.spv.h"
    ;
static const uint32_t kRankHistSubgroupShift12Spv[] =
#include "taichi/program/vulkan_sort_shaders/rank_hist_subgroup_shift12.comp.spv.h"
    ;
static const uint32_t kRankHistSubgroupShift16Spv[] =
#include "taichi/program/vulkan_sort_shaders/rank_hist_subgroup_shift16.comp.spv.h"
    ;
static const uint32_t kRankHistSubgroupShift20Spv[] =
#include "taichi/program/vulkan_sort_shaders/rank_hist_subgroup_shift20.comp.spv.h"
    ;
static const uint32_t kRankHistSubgroupShift24Spv[] =
#include "taichi/program/vulkan_sort_shaders/rank_hist_subgroup_shift24.comp.spv.h"
    ;
static const uint32_t kRankHistSubgroupShift28Spv[] =
#include "taichi/program/vulkan_sort_shaders/rank_hist_subgroup_shift28.comp.spv.h"
    ;
static const uint32_t kScatterKeysShift0Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_keys_shift0.comp.spv.h"
    ;
static const uint32_t kScatterKeysShift4Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_keys_shift4.comp.spv.h"
    ;
static const uint32_t kScatterKeysShift8Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_keys_shift8.comp.spv.h"
    ;
static const uint32_t kScatterKeysShift12Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_keys_shift12.comp.spv.h"
    ;
static const uint32_t kScatterKeysShift16Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_keys_shift16.comp.spv.h"
    ;
static const uint32_t kScatterKeysShift20Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_keys_shift20.comp.spv.h"
    ;
static const uint32_t kScatterKeysShift24Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_keys_shift24.comp.spv.h"
    ;
static const uint32_t kScatterKeysShift28Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_keys_shift28.comp.spv.h"
    ;
static const uint32_t kScatterKeysInlineChunksShift0Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_keys_inline_chunks_shift0.comp.spv.h"
    ;
static const uint32_t kScatterKeysInlineChunksShift4Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_keys_inline_chunks_shift4.comp.spv.h"
    ;
static const uint32_t kScatterKeysInlineChunksShift8Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_keys_inline_chunks_shift8.comp.spv.h"
    ;
static const uint32_t kScatterKeysInlineChunksShift12Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_keys_inline_chunks_shift12.comp.spv.h"
    ;
static const uint32_t kScatterKeysInlineChunksShift16Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_keys_inline_chunks_shift16.comp.spv.h"
    ;
static const uint32_t kScatterKeysInlineChunksShift20Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_keys_inline_chunks_shift20.comp.spv.h"
    ;
static const uint32_t kScatterKeysInlineChunksShift24Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_keys_inline_chunks_shift24.comp.spv.h"
    ;
static const uint32_t kScatterKeysInlineChunksShift28Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_keys_inline_chunks_shift28.comp.spv.h"
    ;
static const uint32_t kScatterPairsShift0Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_pairs_shift0.comp.spv.h"
    ;
static const uint32_t kScatterPairsRaw64Shift0Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_pairs_raw64_shift0.comp.spv.h"
    ;
static const uint32_t kScatterPairsShift4Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_pairs_shift4.comp.spv.h"
    ;
static const uint32_t kScatterPairsRaw64Shift4Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_pairs_raw64_shift4.comp.spv.h"
    ;
static const uint32_t kScatterPairsShift8Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_pairs_shift8.comp.spv.h"
    ;
static const uint32_t kScatterPairsRaw64Shift8Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_pairs_raw64_shift8.comp.spv.h"
    ;
static const uint32_t kScatterPairsShift12Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_pairs_shift12.comp.spv.h"
    ;
static const uint32_t kScatterPairsRaw64Shift12Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_pairs_raw64_shift12.comp.spv.h"
    ;
static const uint32_t kScatterPairsShift16Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_pairs_shift16.comp.spv.h"
    ;
static const uint32_t kScatterPairsRaw64Shift16Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_pairs_raw64_shift16.comp.spv.h"
    ;
static const uint32_t kScatterPairsShift20Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_pairs_shift20.comp.spv.h"
    ;
static const uint32_t kScatterPairsRaw64Shift20Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_pairs_raw64_shift20.comp.spv.h"
    ;
static const uint32_t kScatterPairsShift24Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_pairs_shift24.comp.spv.h"
    ;
static const uint32_t kScatterPairsRaw64Shift24Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_pairs_raw64_shift24.comp.spv.h"
    ;
static const uint32_t kScatterPairsShift28Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_pairs_shift28.comp.spv.h"
    ;
static const uint32_t kScatterPairsRaw64Shift28Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_pairs_raw64_shift28.comp.spv.h"
    ;
static const uint32_t kScatterPairsInlineChunksShift0Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_pairs_inline_chunks_shift0.comp.spv.h"
    ;
static const uint32_t kScatterPairsInlineChunksRaw64Shift0Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_pairs_inline_chunks_raw64_shift0.comp.spv.h"
    ;
static const uint32_t kScatterPairsInlineChunksShift4Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_pairs_inline_chunks_shift4.comp.spv.h"
    ;
static const uint32_t kScatterPairsInlineChunksRaw64Shift4Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_pairs_inline_chunks_raw64_shift4.comp.spv.h"
    ;
static const uint32_t kScatterPairsInlineChunksShift8Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_pairs_inline_chunks_shift8.comp.spv.h"
    ;
static const uint32_t kScatterPairsInlineChunksRaw64Shift8Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_pairs_inline_chunks_raw64_shift8.comp.spv.h"
    ;
static const uint32_t kScatterPairsInlineChunksShift12Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_pairs_inline_chunks_shift12.comp.spv.h"
    ;
static const uint32_t kScatterPairsInlineChunksRaw64Shift12Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_pairs_inline_chunks_raw64_shift12.comp.spv.h"
    ;
static const uint32_t kScatterPairsInlineChunksShift16Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_pairs_inline_chunks_shift16.comp.spv.h"
    ;
static const uint32_t kScatterPairsInlineChunksRaw64Shift16Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_pairs_inline_chunks_raw64_shift16.comp.spv.h"
    ;
static const uint32_t kScatterPairsInlineChunksShift20Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_pairs_inline_chunks_shift20.comp.spv.h"
    ;
static const uint32_t kScatterPairsInlineChunksRaw64Shift20Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_pairs_inline_chunks_raw64_shift20.comp.spv.h"
    ;
static const uint32_t kScatterPairsInlineChunksShift24Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_pairs_inline_chunks_shift24.comp.spv.h"
    ;
static const uint32_t kScatterPairsInlineChunksRaw64Shift24Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_pairs_inline_chunks_raw64_shift24.comp.spv.h"
    ;
static const uint32_t kScatterPairsInlineChunksShift28Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_pairs_inline_chunks_shift28.comp.spv.h"
    ;
static const uint32_t kScatterPairsInlineChunksRaw64Shift28Spv[] =
#include "taichi/program/vulkan_sort_shaders/scatter_pairs_inline_chunks_raw64_shift28.comp.spv.h"
    ;
static const uint32_t kRadix8UpsweepSpv[] =
#include "taichi/program/vulkan_sort_shaders/radix8_upsweep.comp.spv.h"
    ;
static const uint32_t kRadix8SpineSpv[] =
#include "taichi/program/vulkan_sort_shaders/radix8_spine.comp.spv.h"
    ;
static const uint32_t kRadix8DownsweepKeysSpv[] =
#include "taichi/program/vulkan_sort_shaders/radix8_downsweep_keys.comp.spv.h"
    ;
static const uint32_t kRadix8DownsweepPairsSpv[] =
#include "taichi/program/vulkan_sort_shaders/radix8_downsweep_pairs.comp.spv.h"
    ;
static const uint32_t kRadix8DownsweepPairsRaw64Spv[] =
#include "taichi/program/vulkan_sort_shaders/radix8_downsweep_pairs_raw64.comp.spv.h"
    ;

constexpr uint32_t kRadixBits = 4;
constexpr uint32_t kRadixBins = 1u << kRadixBits;

constexpr uint32_t kSingleChunkPrefixMaxBlocks = 32;
constexpr uint32_t kInlineChunkPrefixMaxChunks = 4;
constexpr uint32_t kRadix8Bins = 256;
// Each histogram row ends with the uniform live digit, or kRadix8Bins.
constexpr uint32_t kRadix8PartitionWords = kRadix8Bins + 1;
constexpr uint32_t kRadix8PartitionSize = 2048;

struct VulkanSortCpuProfileTotals {
  std::mutex mutex;
  VulkanSortCpuProfileSample totals;

  void clear() {
    std::lock_guard<std::mutex> guard(mutex);
    totals = {};
  }

  void merge(const VulkanSortCpuProfileSample &sample) {
    std::lock_guard<std::mutex> guard(mutex);
    totals.add(sample);
  }

  std::string report_json() {
    std::lock_guard<std::mutex> guard(mutex);
    const auto &t = totals;
    const double denom = t.sort_calls ? static_cast<double>(t.sort_calls) : 1.0;
    auto per_sort = [&](double value) { return value / denom; };
    auto count_per_sort = [&](uint64_t value) {
      return static_cast<double>(value) / denom;
    };
    std::ostringstream os;
    os << std::fixed << std::setprecision(6);
    os << "{";
    os << "\"sort_calls\":" << t.sort_calls << ",";
    os << "\"lambda_calls\":" << t.lambda_calls << ",";
    os << "\"counts_per_sort\":{";
    os << "\"workspace_reallocs\":" << count_per_sort(t.workspace_reallocs)
       << ",";
    os << "\"realloc_sync_calls\":" << count_per_sort(t.realloc_sync_calls)
       << ",";
    os << "\"internal_sync_calls\":" << count_per_sort(t.internal_sync_calls)
       << ",";
    os << "\"dispatch_calls\":" << count_per_sort(t.dispatch_calls) << ",";
    os << "\"bind_pipeline_calls\":" << count_per_sort(t.bind_pipeline_calls)
       << ",";
    os << "\"bind_shader_resources_calls\":"
       << count_per_sort(t.bind_shader_resources_calls) << ",";
    os << "\"resource_set_calls\":" << count_per_sort(t.resource_set_calls)
       << ",";
    os << "\"resource_set_create_calls\":"
       << count_per_sort(t.resource_set_create_calls) << ",";
    os << "\"rw_buffer_calls\":" << count_per_sort(t.rw_buffer_calls) << ",";
    os << "\"buffer_fill_calls\":" << count_per_sort(t.buffer_fill_calls)
       << ",";
    os << "\"buffer_barrier_calls\":"
       << count_per_sort(t.buffer_barrier_calls) << ",";
    os << "\"buffer_copy_calls\":" << count_per_sort(t.buffer_copy_calls);
    os << "},";
    os << "\"per_sort_us\":{";
    os << "\"total_call_us\":" << per_sort(t.total_call_us) << ",";
    os << "\"get_cache_us\":" << per_sort(t.get_cache_us) << ",";
    os << "\"ensure_workspace_us\":" << per_sort(t.ensure_workspace_us) << ",";
    os << "\"enqueue_us\":" << per_sort(t.enqueue_us) << ",";
    os << "\"realloc_sync_us\":" << per_sort(t.realloc_sync_us) << ",";
    os << "\"internal_sync_us\":" << per_sort(t.internal_sync_us) << ",";
    os << "\"lambda_total_us\":" << per_sort(t.lambda_total_us) << ",";
    os << "\"radix8_body_us\":" << per_sort(t.radix8_body_us) << ",";
    os << "\"bind_pipeline_us\":" << per_sort(t.bind_pipeline_us) << ",";
    os << "\"bind_shader_resources_us\":"
       << per_sort(t.bind_shader_resources_us) << ",";
    os << "\"profiler_scope_us\":" << per_sort(t.profiler_scope_us) << ",";
    os << "\"dispatch_us\":" << per_sort(t.dispatch_us) << ",";
    os << "\"resource_set_us\":" << per_sort(t.resource_set_us) << ",";
    os << "\"rw_buffer_us\":" << per_sort(t.rw_buffer_us) << ",";
    os << "\"buffer_fill_us\":" << per_sort(t.buffer_fill_us) << ",";
    os << "\"buffer_barrier_us\":" << per_sort(t.buffer_barrier_us) << ",";
    os << "\"buffer_copy_us\":" << per_sort(t.buffer_copy_us);
    os << "}}";
    return os.str();
  }
};

VulkanSortCpuProfileTotals g_vulkan_sort_cpu_profile;

bool vulkan_sort_cpu_profile_enabled() {
  return get_environ_config("TI_VULKAN_SORT_CPU_PROFILE", 0) != 0;
}

struct VulkanRadixSortCache {
  Device *device{nullptr};
  size_t capacity{0};
  size_t num_blocks{0};
  size_t cached_bytes{0};
  DeviceAllocation key_in{kDeviceNullAllocation};
  DeviceAllocation key_out{kDeviceNullAllocation};
  DeviceAllocation rank{kDeviceNullAllocation};
  DeviceAllocation hist{kDeviceNullAllocation};
  DeviceAllocation offsets{kDeviceNullAllocation};
  DeviceAllocation chunk_sums{kDeviceNullAllocation};
  DeviceAllocation chunk_offsets{kDeviceNullAllocation};
  DeviceAllocation radix8_global_hist{kDeviceNullAllocation};
  DeviceAllocation radix8_partition_hist{kDeviceNullAllocation};
  DeviceAllocation value_in{kDeviceNullAllocation};
  DeviceAllocation value_out{kDeviceNullAllocation};
  DeviceAllocation key_high{kDeviceNullAllocation};
  // Only subviews that cannot be bound at the device's descriptor alignment
  // need these retained buffers. Ordinary aligned arrays keep the direct path.
  DeviceAllocation aligned_keys{kDeviceNullAllocation};
  DeviceAllocation aligned_values{kDeviceNullAllocation};
  bool has_value_buffers{false};
  bool has_high_key_buffer{false};
  size_t key_bytes_per_item{sizeof(uint32_t)};
  size_t value_bytes_per_item{0};
  bool workspace_uses_radix8{false};
  bool subgroup_rank_enabled{false};
  bool radix8_enabled{false};
  bool inline_chunk_prefix_allowed{false};

  std::unique_ptr<Pipeline> init_i32;
  std::unique_ptr<Pipeline> copy_i32;
  std::unique_ptr<Pipeline> sort_init_u32_index;
  std::unique_ptr<Pipeline> sort_init_i32_index;
  std::unique_ptr<Pipeline> sort_init_f32_index;
  std::unique_ptr<Pipeline> sort_init_u64_index;
  std::unique_ptr<Pipeline> sort_init_i64_index;
  std::unique_ptr<Pipeline> sort_init_f64_index;
  std::unique_ptr<Pipeline> gather_u32_by_u32;
  std::unique_ptr<Pipeline> prefix_block;
  std::unique_ptr<Pipeline> prefix_chunks;
  std::unique_ptr<Pipeline> prefix_single_chunk;
  std::array<std::unique_ptr<Pipeline>, 8> rank_hist;
  std::array<std::unique_ptr<Pipeline>, 8> rank_hist_subgroup;
  std::array<std::unique_ptr<Pipeline>, 8> scatter_keys;
  std::array<std::unique_ptr<Pipeline>, 8> scatter_keys_inline_chunks;
  std::array<std::unique_ptr<Pipeline>, 8> scatter_pairs;
  std::array<std::unique_ptr<Pipeline>, 8> scatter_pairs_raw64;
  std::array<std::unique_ptr<Pipeline>, 8> scatter_pairs_inline_chunks;
  std::array<std::unique_ptr<Pipeline>, 8> scatter_pairs_inline_chunks_raw64;
  std::unique_ptr<Pipeline> radix8_upsweep;
  std::unique_ptr<Pipeline> radix8_spine;
  std::unique_ptr<Pipeline> radix8_downsweep_keys;
  std::unique_ptr<Pipeline> radix8_downsweep_pairs;
  std::unique_ptr<Pipeline> radix8_downsweep_pairs_raw64;
  std::unique_ptr<ShaderResourceSet> radix8_spine_bindings;
  std::array<std::unique_ptr<ShaderResourceSet>, 4> radix8_upsweep_bindings;
  std::array<std::unique_ptr<ShaderResourceSet>, 4>
      radix8_downsweep_keys_bindings;
  std::array<std::unique_ptr<ShaderResourceSet>, 4>
      radix8_downsweep_pairs_bindings;
  std::unique_ptr<ShaderResourceSet> init_i32_bindings;
  std::unique_ptr<ShaderResourceSet> copy_i32_bindings;
  std::array<std::unique_ptr<ShaderResourceSet>, 6> sort_init_index_bindings;
  std::unique_ptr<ShaderResourceSet> gather_high32_bindings;
  std::unique_ptr<ShaderResourceSet> gather_keys_bindings;
  std::unique_ptr<ShaderResourceSet> gather_values_bindings;
  VulkanRwBufferReplay<2> radix8_spine_replay;
  std::array<VulkanRwBufferReplay<3>, 4> radix8_upsweep_replay;
  std::array<VulkanRwBufferReplay<4>, 4> radix8_downsweep_keys_replay;
  std::array<VulkanRwBufferReplay<6>, 4> radix8_downsweep_pairs_replay;
  VulkanRwBufferReplay<2> init_i32_replay;
  VulkanRwBufferReplay<2> copy_i32_replay;
  std::array<VulkanRwBufferReplay<4>, 6> sort_init_index_replay;
  VulkanRwBufferReplay<3> gather_high32_replay;
  VulkanRwBufferReplay<3> gather_keys_replay;
  VulkanRwBufferReplay<3> gather_values_replay;
  VulkanCommandReplayCache command_replay;

  void clear_allocs() {
    clear_resource_sets();
    if (!device) {
      return;
    }
    for (DeviceAllocation *alloc :
         {&key_in, &key_out, &rank, &hist, &offsets, &chunk_sums,
          &chunk_offsets, &radix8_global_hist, &radix8_partition_hist,
          &value_in, &value_out, &key_high, &aligned_keys, &aligned_values}) {
      if (*alloc != kDeviceNullAllocation) {
        device->dealloc_memory(*alloc);
        *alloc = kDeviceNullAllocation;
      }
    }
    capacity = 0;
    num_blocks = 0;
    cached_bytes = 0;
    has_value_buffers = false;
    has_high_key_buffer = false;
    key_bytes_per_item = sizeof(uint32_t);
    value_bytes_per_item = 0;
    workspace_uses_radix8 = false;
  }

  void clear_resource_sets() {
    command_replay.reset();
    radix8_spine_bindings.reset();
    for (auto &bindings : radix8_upsweep_bindings) {
      bindings.reset();
    }
    for (auto &bindings : radix8_downsweep_keys_bindings) {
      bindings.reset();
    }
    for (auto &bindings : radix8_downsweep_pairs_bindings) {
      bindings.reset();
    }
    init_i32_bindings.reset();
    copy_i32_bindings.reset();
    for (auto &bindings : sort_init_index_bindings) {
      bindings.reset();
    }
    gather_high32_bindings.reset();
    gather_keys_bindings.reset();
    gather_values_bindings.reset();
    radix8_spine_replay.reset();
    for (auto &replay : radix8_upsweep_replay) {
      replay.reset();
    }
    for (auto &replay : radix8_downsweep_keys_replay) {
      replay.reset();
    }
    for (auto &replay : radix8_downsweep_pairs_replay) {
      replay.reset();
    }
    init_i32_replay.reset();
    copy_i32_replay.reset();
    for (auto &replay : sort_init_index_replay) {
      replay.reset();
    }
    gather_high32_replay.reset();
    gather_keys_replay.reset();
    gather_values_replay.reset();
  }

  void reset_pipelines() {
    init_i32.reset();
    copy_i32.reset();
    sort_init_u32_index.reset();
    sort_init_i32_index.reset();
    sort_init_f32_index.reset();
    sort_init_u64_index.reset();
    sort_init_i64_index.reset();
    sort_init_f64_index.reset();
    gather_u32_by_u32.reset();
    prefix_block.reset();
    prefix_chunks.reset();
    prefix_single_chunk.reset();
    for (auto &pipeline : rank_hist) {
      pipeline.reset();
    }
    for (auto &pipeline : rank_hist_subgroup) {
      pipeline.reset();
    }
    for (auto &pipeline : scatter_keys) {
      pipeline.reset();
    }
    for (auto &pipeline : scatter_keys_inline_chunks) {
      pipeline.reset();
    }
    for (auto &pipeline : scatter_pairs) {
      pipeline.reset();
    }
    for (auto &pipeline : scatter_pairs_raw64) {
      pipeline.reset();
    }
    for (auto &pipeline : scatter_pairs_inline_chunks) {
      pipeline.reset();
    }
    for (auto &pipeline : scatter_pairs_inline_chunks_raw64) {
      pipeline.reset();
    }
    radix8_upsweep.reset();
    radix8_spine.reset();
    radix8_downsweep_keys.reset();
    radix8_downsweep_pairs.reset();
    radix8_downsweep_pairs_raw64.reset();
    clear_resource_sets();
  }

  ~VulkanRadixSortCache() {
    clear_allocs();
  }

  size_t allocated_bytes() const noexcept {
    return cached_bytes;
  }

  void ensure_device_only(Device *dev) {
    if (device == dev) {
      return;
    }
    if (device && device != dev) {
      clear_allocs();
      reset_pipelines();
    }
    const auto caps = check_primitive_workgroup(dev, "sort");
    subgroup_rank_enabled =
        get_environ_config("TI_VULKAN_SORT_ENABLE_SUBGROUP_RANK", 1) != 0 &&
        !caps.rank_error();
    radix8_enabled =
        get_environ_config("TI_VULKAN_SORT_ENABLE_RADIX8", 1) != 0 &&
        !caps.radix8_error();
    inline_chunk_prefix_allowed =
        get_environ_config("TI_VULKAN_SORT_ENABLE_INLINE_CHUNK_PREFIX", 1) != 0;
    device = dev;
  }

  void ensure_pipelines(Device *dev) {
    ensure_device_only(dev);
    if (init_i32)
      return;
    init_i32 = create_pipeline(dev, kInitI32Spv, "vulkan_sort_init_i32");
    copy_i32 = create_pipeline(dev, kCopyI32Spv, "vulkan_sort_copy_i32");
    sort_init_u32_index = create_pipeline(
        dev, kSortInitU32IndexSpv, "vulkan_sort_init_u32_index");
    sort_init_i32_index = create_pipeline(
        dev, kSortInitI32IndexSpv, "vulkan_sort_init_i32_index");
    sort_init_f32_index = create_pipeline(
        dev, kSortInitF32IndexSpv, "vulkan_sort_init_f32_index");
    sort_init_u64_index = create_pipeline(
        dev, kSortInitU64IndexSpv, "vulkan_sort_init_u64_index");
    sort_init_i64_index = create_pipeline(
        dev, kSortInitI64IndexSpv, "vulkan_sort_init_i64_index");
    sort_init_f64_index = create_pipeline(
        dev, kSortInitF64IndexSpv, "vulkan_sort_init_f64_index");
    gather_u32_by_u32 =
        create_pipeline(dev, kGatherU32ByU32Spv, "vulkan_sort_gather_u32_by_u32");
    prefix_block =
        create_pipeline(dev, kPrefixBlockSpv, "vulkan_sort_prefix_block");
    prefix_chunks =
        create_pipeline(dev, kPrefixChunksSpv, "vulkan_sort_prefix_chunks");
    prefix_single_chunk = create_pipeline(dev, kPrefixSingleChunkSpv,
                                          "vulkan_sort_prefix_single_chunk");

    const std::array<const uint32_t *, 8> rank_data = {
        kRankHistShift0Spv,  kRankHistShift4Spv,  kRankHistShift8Spv,
        kRankHistShift12Spv, kRankHistShift16Spv, kRankHistShift20Spv,
        kRankHistShift24Spv, kRankHistShift28Spv};
    const std::array<size_t, 8> rank_sizes = {
        sizeof(kRankHistShift0Spv),  sizeof(kRankHistShift4Spv),
        sizeof(kRankHistShift8Spv),  sizeof(kRankHistShift12Spv),
        sizeof(kRankHistShift16Spv), sizeof(kRankHistShift20Spv),
        sizeof(kRankHistShift24Spv), sizeof(kRankHistShift28Spv)};
    const std::array<const uint32_t *, 8> rank_subgroup_data = {
        kRankHistSubgroupShift0Spv,  kRankHistSubgroupShift4Spv,
        kRankHistSubgroupShift8Spv,  kRankHistSubgroupShift12Spv,
        kRankHistSubgroupShift16Spv, kRankHistSubgroupShift20Spv,
        kRankHistSubgroupShift24Spv, kRankHistSubgroupShift28Spv};
    const std::array<size_t, 8> rank_subgroup_sizes = {
        sizeof(kRankHistSubgroupShift0Spv),
        sizeof(kRankHistSubgroupShift4Spv),
        sizeof(kRankHistSubgroupShift8Spv),
        sizeof(kRankHistSubgroupShift12Spv),
        sizeof(kRankHistSubgroupShift16Spv),
        sizeof(kRankHistSubgroupShift20Spv),
        sizeof(kRankHistSubgroupShift24Spv),
        sizeof(kRankHistSubgroupShift28Spv)};
    const std::array<const uint32_t *, 8> scatter_key_data = {
        kScatterKeysShift0Spv,  kScatterKeysShift4Spv,
        kScatterKeysShift8Spv,  kScatterKeysShift12Spv,
        kScatterKeysShift16Spv, kScatterKeysShift20Spv,
        kScatterKeysShift24Spv, kScatterKeysShift28Spv};
    const std::array<size_t, 8> scatter_key_sizes = {
        sizeof(kScatterKeysShift0Spv),  sizeof(kScatterKeysShift4Spv),
        sizeof(kScatterKeysShift8Spv),  sizeof(kScatterKeysShift12Spv),
        sizeof(kScatterKeysShift16Spv), sizeof(kScatterKeysShift20Spv),
        sizeof(kScatterKeysShift24Spv), sizeof(kScatterKeysShift28Spv)};
    const std::array<const uint32_t *, 8> scatter_key_inline_data = {
        kScatterKeysInlineChunksShift0Spv,
        kScatterKeysInlineChunksShift4Spv,
        kScatterKeysInlineChunksShift8Spv,
        kScatterKeysInlineChunksShift12Spv,
        kScatterKeysInlineChunksShift16Spv,
        kScatterKeysInlineChunksShift20Spv,
        kScatterKeysInlineChunksShift24Spv,
        kScatterKeysInlineChunksShift28Spv};
    const std::array<size_t, 8> scatter_key_inline_sizes = {
        sizeof(kScatterKeysInlineChunksShift0Spv),
        sizeof(kScatterKeysInlineChunksShift4Spv),
        sizeof(kScatterKeysInlineChunksShift8Spv),
        sizeof(kScatterKeysInlineChunksShift12Spv),
        sizeof(kScatterKeysInlineChunksShift16Spv),
        sizeof(kScatterKeysInlineChunksShift20Spv),
        sizeof(kScatterKeysInlineChunksShift24Spv),
        sizeof(kScatterKeysInlineChunksShift28Spv)};
    const std::array<const uint32_t *, 8> scatter_pair_data = {
        kScatterPairsShift0Spv,  kScatterPairsShift4Spv,
        kScatterPairsShift8Spv,  kScatterPairsShift12Spv,
        kScatterPairsShift16Spv, kScatterPairsShift20Spv,
        kScatterPairsShift24Spv, kScatterPairsShift28Spv};
    const std::array<size_t, 8> scatter_pair_sizes = {
        sizeof(kScatterPairsShift0Spv),  sizeof(kScatterPairsShift4Spv),
        sizeof(kScatterPairsShift8Spv),  sizeof(kScatterPairsShift12Spv),
        sizeof(kScatterPairsShift16Spv), sizeof(kScatterPairsShift20Spv),
        sizeof(kScatterPairsShift24Spv), sizeof(kScatterPairsShift28Spv)};
    const std::array<const uint32_t *, 8> scatter_pair_raw64_data = {
        kScatterPairsRaw64Shift0Spv,  kScatterPairsRaw64Shift4Spv,
        kScatterPairsRaw64Shift8Spv,  kScatterPairsRaw64Shift12Spv,
        kScatterPairsRaw64Shift16Spv, kScatterPairsRaw64Shift20Spv,
        kScatterPairsRaw64Shift24Spv, kScatterPairsRaw64Shift28Spv};
    const std::array<size_t, 8> scatter_pair_raw64_sizes = {
        sizeof(kScatterPairsRaw64Shift0Spv),
        sizeof(kScatterPairsRaw64Shift4Spv),
        sizeof(kScatterPairsRaw64Shift8Spv),
        sizeof(kScatterPairsRaw64Shift12Spv),
        sizeof(kScatterPairsRaw64Shift16Spv),
        sizeof(kScatterPairsRaw64Shift20Spv),
        sizeof(kScatterPairsRaw64Shift24Spv),
        sizeof(kScatterPairsRaw64Shift28Spv)};
    const std::array<const uint32_t *, 8> scatter_pair_inline_data = {
        kScatterPairsInlineChunksShift0Spv,
        kScatterPairsInlineChunksShift4Spv,
        kScatterPairsInlineChunksShift8Spv,
        kScatterPairsInlineChunksShift12Spv,
        kScatterPairsInlineChunksShift16Spv,
        kScatterPairsInlineChunksShift20Spv,
        kScatterPairsInlineChunksShift24Spv,
        kScatterPairsInlineChunksShift28Spv};
    const std::array<size_t, 8> scatter_pair_inline_sizes = {
        sizeof(kScatterPairsInlineChunksShift0Spv),
        sizeof(kScatterPairsInlineChunksShift4Spv),
        sizeof(kScatterPairsInlineChunksShift8Spv),
        sizeof(kScatterPairsInlineChunksShift12Spv),
        sizeof(kScatterPairsInlineChunksShift16Spv),
        sizeof(kScatterPairsInlineChunksShift20Spv),
        sizeof(kScatterPairsInlineChunksShift24Spv),
        sizeof(kScatterPairsInlineChunksShift28Spv)};
    const std::array<const uint32_t *, 8> scatter_pair_inline_raw64_data = {
        kScatterPairsInlineChunksRaw64Shift0Spv,
        kScatterPairsInlineChunksRaw64Shift4Spv,
        kScatterPairsInlineChunksRaw64Shift8Spv,
        kScatterPairsInlineChunksRaw64Shift12Spv,
        kScatterPairsInlineChunksRaw64Shift16Spv,
        kScatterPairsInlineChunksRaw64Shift20Spv,
        kScatterPairsInlineChunksRaw64Shift24Spv,
        kScatterPairsInlineChunksRaw64Shift28Spv};
    const std::array<size_t, 8> scatter_pair_inline_raw64_sizes = {
        sizeof(kScatterPairsInlineChunksRaw64Shift0Spv),
        sizeof(kScatterPairsInlineChunksRaw64Shift4Spv),
        sizeof(kScatterPairsInlineChunksRaw64Shift8Spv),
        sizeof(kScatterPairsInlineChunksRaw64Shift12Spv),
        sizeof(kScatterPairsInlineChunksRaw64Shift16Spv),
        sizeof(kScatterPairsInlineChunksRaw64Shift20Spv),
        sizeof(kScatterPairsInlineChunksRaw64Shift24Spv),
        sizeof(kScatterPairsInlineChunksRaw64Shift28Spv)};
    if (!radix8_enabled) {
      for (int pass = 0; pass < 8; ++pass) {
        PipelineSourceDesc rank_desc{PipelineSourceType::spirv_binary,
                                     rank_data[pass],
                                     rank_sizes[pass],
                                     PipelineStageType::compute};
        rank_hist[pass] = create_compute_pipeline_checked(
            *dev, rank_desc, fmt::format("vulkan_sort_rank_hist_{}", pass));

        if (subgroup_rank_enabled) {
          rank_hist_subgroup[pass] = create_subgroup_pipeline(
              dev, rank_subgroup_data[pass], rank_subgroup_sizes[pass],
              fmt::format("vulkan_sort_rank_hist_subgroup_{}", pass));
        }

        PipelineSourceDesc scatter_key_desc{PipelineSourceType::spirv_binary,
                                            scatter_key_data[pass],
                                            scatter_key_sizes[pass],
                                            PipelineStageType::compute};
        scatter_keys[pass] = create_compute_pipeline_checked(
            *dev, scatter_key_desc,
            fmt::format("vulkan_sort_scatter_keys_{}", pass));

        PipelineSourceDesc scatter_key_inline_desc{
            PipelineSourceType::spirv_binary,
            scatter_key_inline_data[pass],
            scatter_key_inline_sizes[pass],
            PipelineStageType::compute};
        scatter_keys_inline_chunks[pass] = create_compute_pipeline_checked(
            *dev, scatter_key_inline_desc,
            fmt::format("vulkan_sort_scatter_keys_inline_chunks_{}", pass));

        PipelineSourceDesc scatter_pair_desc{PipelineSourceType::spirv_binary,
                                             scatter_pair_data[pass],
                                             scatter_pair_sizes[pass],
                                             PipelineStageType::compute};
        scatter_pairs[pass] = create_compute_pipeline_checked(
            *dev, scatter_pair_desc,
            fmt::format("vulkan_sort_scatter_pairs_{}", pass));

        PipelineSourceDesc scatter_pair_raw64_desc{
            PipelineSourceType::spirv_binary,
            scatter_pair_raw64_data[pass],
            scatter_pair_raw64_sizes[pass],
            PipelineStageType::compute};
        scatter_pairs_raw64[pass] = create_compute_pipeline_checked(
            *dev, scatter_pair_raw64_desc,
            fmt::format("vulkan_sort_scatter_pairs_raw64_{}", pass));

        PipelineSourceDesc scatter_pair_inline_desc{
            PipelineSourceType::spirv_binary,
            scatter_pair_inline_data[pass],
            scatter_pair_inline_sizes[pass],
            PipelineStageType::compute};
        scatter_pairs_inline_chunks[pass] = create_compute_pipeline_checked(
            *dev, scatter_pair_inline_desc,
            fmt::format("vulkan_sort_scatter_pairs_inline_chunks_{}", pass));

        PipelineSourceDesc scatter_pair_inline_raw64_desc{
            PipelineSourceType::spirv_binary,
            scatter_pair_inline_raw64_data[pass],
            scatter_pair_inline_raw64_sizes[pass],
            PipelineStageType::compute};
        scatter_pairs_inline_chunks_raw64[pass] =
            create_compute_pipeline_checked(
                *dev, scatter_pair_inline_raw64_desc,
                fmt::format("vulkan_sort_scatter_pairs_inline_chunks_raw64_{}",
                            pass));
      }
    }

    if (radix8_enabled) {
      radix8_spine = create_subgroup_pipeline(dev, kRadix8SpineSpv,
                                              "vulkan_sort_radix8_spine");
      radix8_upsweep =
          create_pipeline(dev, kRadix8UpsweepSpv,
                          "vulkan_sort_radix8_upsweep");
      radix8_downsweep_keys = create_subgroup_pipeline(
          dev, kRadix8DownsweepKeysSpv, "vulkan_sort_radix8_downsweep_keys");
      radix8_downsweep_pairs = create_subgroup_pipeline(
          dev, kRadix8DownsweepPairsSpv, "vulkan_sort_radix8_downsweep_pairs");
      radix8_downsweep_pairs_raw64 =
          create_subgroup_pipeline(dev, kRadix8DownsweepPairsRaw64Spv,
                                   "vulkan_sort_radix8_downsweep_pairs_raw64");
    }
  }

  Pipeline *sort_init_index_pipeline(int key_type) const {
    switch (key_type) {
      case 0:
        return sort_init_u32_index.get();
      case 1:
        return sort_init_i32_index.get();
      case 2:
        return sort_init_f32_index.get();
      case 3:
        return sort_init_u64_index.get();
      case 4:
        return sort_init_i64_index.get();
      case 5:
        return sort_init_f64_index.get();
      default:
        TI_ERROR("Unsupported Vulkan sort key type.");
    }
    return nullptr;
  }

  void ensure_sort_init_index_pipeline(Device *dev, int key_type) {
    ensure_device_only(dev);
    switch (key_type) {
      case 0:
        if (!sort_init_u32_index) {
          sort_init_u32_index = create_pipeline(
              dev, kSortInitU32IndexSpv, "vulkan_sort_init_u32_index");
        }
        return;
      case 1:
        if (!sort_init_i32_index) {
          sort_init_i32_index = create_pipeline(
              dev, kSortInitI32IndexSpv, "vulkan_sort_init_i32_index");
        }
        return;
      case 2:
        if (!sort_init_f32_index) {
          sort_init_f32_index = create_pipeline(
              dev, kSortInitF32IndexSpv, "vulkan_sort_init_f32_index");
        }
        return;
      case 3:
        if (!sort_init_u64_index) {
          sort_init_u64_index = create_pipeline(
              dev, kSortInitU64IndexSpv, "vulkan_sort_init_u64_index");
        }
        return;
      case 4:
        if (!sort_init_i64_index) {
          sort_init_i64_index = create_pipeline(
              dev, kSortInitI64IndexSpv, "vulkan_sort_init_i64_index");
        }
        return;
      case 5:
        if (!sort_init_f64_index) {
          sort_init_f64_index = create_pipeline(
              dev, kSortInitF64IndexSpv, "vulkan_sort_init_f64_index");
        }
        return;
      default:
        TI_ERROR("Unsupported Vulkan sort key type.");
    }
  }

  void ensure_signed_key_pipelines(Device *dev) {
    ensure_device_only(dev);
    if (!init_i32) {
      init_i32 = create_pipeline(dev, kInitI32Spv, "vulkan_sort_init_i32");
    }
    if (!copy_i32) {
      copy_i32 = create_pipeline(dev, kCopyI32Spv, "vulkan_sort_copy_i32");
    }
  }

  void ensure_gather_pipeline(Device *dev) {
    ensure_device_only(dev);
    if (!gather_u32_by_u32) {
      gather_u32_by_u32 = create_pipeline(
          dev, kGatherU32ByU32Spv, "vulkan_sort_gather_u32_by_u32");
    }
  }

  void ensure_radix4_prefix_pipelines(Device *dev) {
    ensure_device_only(dev);
    if (!prefix_block) {
      prefix_block =
          create_pipeline(dev, kPrefixBlockSpv, "vulkan_sort_prefix_block");
    }
    if (!prefix_chunks) {
      prefix_chunks =
          create_pipeline(dev, kPrefixChunksSpv, "vulkan_sort_prefix_chunks");
    }
    if (!prefix_single_chunk) {
      prefix_single_chunk = create_pipeline(dev, kPrefixSingleChunkSpv,
                                            "vulkan_sort_prefix_single_chunk");
    }
  }

  void ensure_radix4_pipelines(Device *dev,
                               bool use_payload,
                               bool raw64_values,
                               bool inline_chunk_offsets) {
    ensure_device_only(dev);
    ensure_radix4_prefix_pipelines(dev);
    const std::array<const uint32_t *, 8> rank_data = {
        kRankHistShift0Spv,  kRankHistShift4Spv,  kRankHistShift8Spv,
        kRankHistShift12Spv, kRankHistShift16Spv, kRankHistShift20Spv,
        kRankHistShift24Spv, kRankHistShift28Spv};
    const std::array<size_t, 8> rank_sizes = {
        sizeof(kRankHistShift0Spv),  sizeof(kRankHistShift4Spv),
        sizeof(kRankHistShift8Spv),  sizeof(kRankHistShift12Spv),
        sizeof(kRankHistShift16Spv), sizeof(kRankHistShift20Spv),
        sizeof(kRankHistShift24Spv), sizeof(kRankHistShift28Spv)};
    const std::array<const uint32_t *, 8> rank_subgroup_data = {
        kRankHistSubgroupShift0Spv,  kRankHistSubgroupShift4Spv,
        kRankHistSubgroupShift8Spv,  kRankHistSubgroupShift12Spv,
        kRankHistSubgroupShift16Spv, kRankHistSubgroupShift20Spv,
        kRankHistSubgroupShift24Spv, kRankHistSubgroupShift28Spv};
    const std::array<size_t, 8> rank_subgroup_sizes = {
        sizeof(kRankHistSubgroupShift0Spv),
        sizeof(kRankHistSubgroupShift4Spv),
        sizeof(kRankHistSubgroupShift8Spv),
        sizeof(kRankHistSubgroupShift12Spv),
        sizeof(kRankHistSubgroupShift16Spv),
        sizeof(kRankHistSubgroupShift20Spv),
        sizeof(kRankHistSubgroupShift24Spv),
        sizeof(kRankHistSubgroupShift28Spv)};
    const std::array<const uint32_t *, 8> scatter_key_data = {
        kScatterKeysShift0Spv,  kScatterKeysShift4Spv,
        kScatterKeysShift8Spv,  kScatterKeysShift12Spv,
        kScatterKeysShift16Spv, kScatterKeysShift20Spv,
        kScatterKeysShift24Spv, kScatterKeysShift28Spv};
    const std::array<size_t, 8> scatter_key_sizes = {
        sizeof(kScatterKeysShift0Spv),  sizeof(kScatterKeysShift4Spv),
        sizeof(kScatterKeysShift8Spv),  sizeof(kScatterKeysShift12Spv),
        sizeof(kScatterKeysShift16Spv), sizeof(kScatterKeysShift20Spv),
        sizeof(kScatterKeysShift24Spv), sizeof(kScatterKeysShift28Spv)};
    const std::array<const uint32_t *, 8> scatter_key_inline_data = {
        kScatterKeysInlineChunksShift0Spv,
        kScatterKeysInlineChunksShift4Spv,
        kScatterKeysInlineChunksShift8Spv,
        kScatterKeysInlineChunksShift12Spv,
        kScatterKeysInlineChunksShift16Spv,
        kScatterKeysInlineChunksShift20Spv,
        kScatterKeysInlineChunksShift24Spv,
        kScatterKeysInlineChunksShift28Spv};
    const std::array<size_t, 8> scatter_key_inline_sizes = {
        sizeof(kScatterKeysInlineChunksShift0Spv),
        sizeof(kScatterKeysInlineChunksShift4Spv),
        sizeof(kScatterKeysInlineChunksShift8Spv),
        sizeof(kScatterKeysInlineChunksShift12Spv),
        sizeof(kScatterKeysInlineChunksShift16Spv),
        sizeof(kScatterKeysInlineChunksShift20Spv),
        sizeof(kScatterKeysInlineChunksShift24Spv),
        sizeof(kScatterKeysInlineChunksShift28Spv)};
    const std::array<const uint32_t *, 8> scatter_pair_data = {
        kScatterPairsShift0Spv,  kScatterPairsShift4Spv,
        kScatterPairsShift8Spv,  kScatterPairsShift12Spv,
        kScatterPairsShift16Spv, kScatterPairsShift20Spv,
        kScatterPairsShift24Spv, kScatterPairsShift28Spv};
    const std::array<size_t, 8> scatter_pair_sizes = {
        sizeof(kScatterPairsShift0Spv),  sizeof(kScatterPairsShift4Spv),
        sizeof(kScatterPairsShift8Spv),  sizeof(kScatterPairsShift12Spv),
        sizeof(kScatterPairsShift16Spv), sizeof(kScatterPairsShift20Spv),
        sizeof(kScatterPairsShift24Spv), sizeof(kScatterPairsShift28Spv)};
    const std::array<const uint32_t *, 8> scatter_pair_raw64_data = {
        kScatterPairsRaw64Shift0Spv,  kScatterPairsRaw64Shift4Spv,
        kScatterPairsRaw64Shift8Spv,  kScatterPairsRaw64Shift12Spv,
        kScatterPairsRaw64Shift16Spv, kScatterPairsRaw64Shift20Spv,
        kScatterPairsRaw64Shift24Spv, kScatterPairsRaw64Shift28Spv};
    const std::array<size_t, 8> scatter_pair_raw64_sizes = {
        sizeof(kScatterPairsRaw64Shift0Spv),
        sizeof(kScatterPairsRaw64Shift4Spv),
        sizeof(kScatterPairsRaw64Shift8Spv),
        sizeof(kScatterPairsRaw64Shift12Spv),
        sizeof(kScatterPairsRaw64Shift16Spv),
        sizeof(kScatterPairsRaw64Shift20Spv),
        sizeof(kScatterPairsRaw64Shift24Spv),
        sizeof(kScatterPairsRaw64Shift28Spv)};
    const std::array<const uint32_t *, 8> scatter_pair_inline_data = {
        kScatterPairsInlineChunksShift0Spv,
        kScatterPairsInlineChunksShift4Spv,
        kScatterPairsInlineChunksShift8Spv,
        kScatterPairsInlineChunksShift12Spv,
        kScatterPairsInlineChunksShift16Spv,
        kScatterPairsInlineChunksShift20Spv,
        kScatterPairsInlineChunksShift24Spv,
        kScatterPairsInlineChunksShift28Spv};
    const std::array<size_t, 8> scatter_pair_inline_sizes = {
        sizeof(kScatterPairsInlineChunksShift0Spv),
        sizeof(kScatterPairsInlineChunksShift4Spv),
        sizeof(kScatterPairsInlineChunksShift8Spv),
        sizeof(kScatterPairsInlineChunksShift12Spv),
        sizeof(kScatterPairsInlineChunksShift16Spv),
        sizeof(kScatterPairsInlineChunksShift20Spv),
        sizeof(kScatterPairsInlineChunksShift24Spv),
        sizeof(kScatterPairsInlineChunksShift28Spv)};
    const std::array<const uint32_t *, 8> scatter_pair_inline_raw64_data = {
        kScatterPairsInlineChunksRaw64Shift0Spv,
        kScatterPairsInlineChunksRaw64Shift4Spv,
        kScatterPairsInlineChunksRaw64Shift8Spv,
        kScatterPairsInlineChunksRaw64Shift12Spv,
        kScatterPairsInlineChunksRaw64Shift16Spv,
        kScatterPairsInlineChunksRaw64Shift20Spv,
        kScatterPairsInlineChunksRaw64Shift24Spv,
        kScatterPairsInlineChunksRaw64Shift28Spv};
    const std::array<size_t, 8> scatter_pair_inline_raw64_sizes = {
        sizeof(kScatterPairsInlineChunksRaw64Shift0Spv),
        sizeof(kScatterPairsInlineChunksRaw64Shift4Spv),
        sizeof(kScatterPairsInlineChunksRaw64Shift8Spv),
        sizeof(kScatterPairsInlineChunksRaw64Shift12Spv),
        sizeof(kScatterPairsInlineChunksRaw64Shift16Spv),
        sizeof(kScatterPairsInlineChunksRaw64Shift20Spv),
        sizeof(kScatterPairsInlineChunksRaw64Shift24Spv),
        sizeof(kScatterPairsInlineChunksRaw64Shift28Spv)};
    for (int pass = 0; pass < 8; ++pass) {
      if (subgroup_rank_enabled) {
        if (!rank_hist_subgroup[pass]) {
          rank_hist_subgroup[pass] = create_subgroup_pipeline(
              dev, rank_subgroup_data[pass], rank_subgroup_sizes[pass],
              fmt::format("vulkan_sort_rank_hist_subgroup_{}", pass));
        }
      } else if (!rank_hist[pass]) {
        PipelineSourceDesc desc{PipelineSourceType::spirv_binary,
                                rank_data[pass], rank_sizes[pass],
                                PipelineStageType::compute};
        rank_hist[pass] = create_compute_pipeline_checked(
            *dev, desc, fmt::format("vulkan_sort_rank_hist_{}", pass));
      }

      if (!use_payload) {
        if (inline_chunk_offsets) {
          if (!scatter_keys_inline_chunks[pass]) {
            PipelineSourceDesc desc{PipelineSourceType::spirv_binary,
                                    scatter_key_inline_data[pass],
                                    scatter_key_inline_sizes[pass],
                                    PipelineStageType::compute};
            scatter_keys_inline_chunks[pass] = create_compute_pipeline_checked(
                *dev, desc,
                fmt::format("vulkan_sort_scatter_keys_inline_chunks_{}", pass));
          }
        } else if (!scatter_keys[pass]) {
          PipelineSourceDesc desc{PipelineSourceType::spirv_binary,
                                  scatter_key_data[pass],
                                  scatter_key_sizes[pass],
                                  PipelineStageType::compute};
          scatter_keys[pass] = create_compute_pipeline_checked(
              *dev, desc, fmt::format("vulkan_sort_scatter_keys_{}", pass));
        }
        continue;
      }

      if (raw64_values) {
        if (inline_chunk_offsets) {
          if (!scatter_pairs_inline_chunks_raw64[pass]) {
            PipelineSourceDesc desc{PipelineSourceType::spirv_binary,
                                    scatter_pair_inline_raw64_data[pass],
                                    scatter_pair_inline_raw64_sizes[pass],
                                    PipelineStageType::compute};
            scatter_pairs_inline_chunks_raw64[pass] =
                create_compute_pipeline_checked(
                    *dev, desc,
                    fmt::format(
                        "vulkan_sort_scatter_pairs_inline_chunks_raw64_{}",
                        pass));
          }
        } else if (!scatter_pairs_raw64[pass]) {
          PipelineSourceDesc desc{PipelineSourceType::spirv_binary,
                                  scatter_pair_raw64_data[pass],
                                  scatter_pair_raw64_sizes[pass],
                                  PipelineStageType::compute};
          scatter_pairs_raw64[pass] = create_compute_pipeline_checked(
              *dev, desc,
              fmt::format("vulkan_sort_scatter_pairs_raw64_{}", pass));
        }
      } else if (inline_chunk_offsets) {
        if (!scatter_pairs_inline_chunks[pass]) {
          PipelineSourceDesc desc{PipelineSourceType::spirv_binary,
                                  scatter_pair_inline_data[pass],
                                  scatter_pair_inline_sizes[pass],
                                  PipelineStageType::compute};
          scatter_pairs_inline_chunks[pass] = create_compute_pipeline_checked(
              *dev, desc,
              fmt::format("vulkan_sort_scatter_pairs_inline_chunks_{}", pass));
        }
      } else if (!scatter_pairs[pass]) {
        PipelineSourceDesc desc{PipelineSourceType::spirv_binary,
                                scatter_pair_data[pass],
                                scatter_pair_sizes[pass],
                                PipelineStageType::compute};
        scatter_pairs[pass] = create_compute_pipeline_checked(
            *dev, desc, fmt::format("vulkan_sort_scatter_pairs_{}", pass));
      }
    }
  }

  void ensure_radix8_pipelines(Device *dev,
                               bool use_payload,
                               bool raw64_values) {
    ensure_device_only(dev);
    TI_ERROR_IF(!radix8_enabled,
                "Vulkan radix8 sort pipelines requested on an unsupported "
                "device.");
    if (!radix8_spine) {
      radix8_spine = create_subgroup_pipeline(dev, kRadix8SpineSpv,
                                              "vulkan_sort_radix8_spine");
    }
    if (!radix8_upsweep) {
      radix8_upsweep =
          create_pipeline(dev, kRadix8UpsweepSpv,
                          "vulkan_sort_radix8_upsweep");
    }
    if (!use_payload) {
      if (!radix8_downsweep_keys) {
        radix8_downsweep_keys = create_subgroup_pipeline(
            dev, kRadix8DownsweepKeysSpv, "vulkan_sort_radix8_downsweep_keys");
      }
    } else if (raw64_values) {
      if (!radix8_downsweep_pairs_raw64) {
        radix8_downsweep_pairs_raw64 = create_subgroup_pipeline(
            dev, kRadix8DownsweepPairsRaw64Spv,
            "vulkan_sort_radix8_downsweep_pairs_raw64");
      }
    } else if (!radix8_downsweep_pairs) {
      radix8_downsweep_pairs = create_subgroup_pipeline(
          dev, kRadix8DownsweepPairsSpv, "vulkan_sort_radix8_downsweep_pairs");
    }
  }

  void ensure_sort_pipelines(Device *dev,
                             int key_type,
                             bool use_values,
                             bool raw64_values,
                             bool use_index_sort,
                             bool use_radix8,
                             bool inline_chunk_offsets) {
    ensure_device_only(dev);
    TI_ERROR_IF(use_radix8 && !radix8_enabled,
                "Vulkan radix8 sort was requested but is unavailable.");
    if (use_index_sort) {
      ensure_sort_init_index_pipeline(dev, key_type);
      ensure_gather_pipeline(dev);
    } else if (key_type == 1) {
      ensure_signed_key_pipelines(dev);
    }
    const bool radix_payload = use_values || use_index_sort;
    const bool radix_raw64_values = !use_index_sort && raw64_values;
    if (use_radix8) {
      ensure_radix8_pipelines(dev, radix_payload, radix_raw64_values);
    } else {
      ensure_radix4_pipelines(dev, radix_payload, radix_raw64_values,
                              inline_chunk_offsets);
    }
  }


  DeviceAllocation alloc_storage(size_t bytes) {
    DeviceAllocation alloc;
    RhiResult res = device->allocate_memory(
        {bytes, /*host_write=*/false, /*host_read=*/false,
         /*export_sharing=*/false, AllocUsage::Storage},
        &alloc);
    TI_ERROR_IF(res != RhiResult::success,
                "Failed to allocate Vulkan sort workspace: RhiResult({})",
                res);
    return alloc;
  }

  ShaderResourceSet *cached_resource_set(
      std::unique_ptr<ShaderResourceSet> &bindings,
      VulkanSortCpuProfileSample *profile = nullptr) {
    double start = profile ? profile_time_us() : 0.0;
    if (!bindings) {
      bindings.reset(device->create_resource_set());
      if (profile) {
        profile->resource_set_create_calls++;
      }
    }
    if (profile) {
      profile->resource_set_calls++;
      profile->resource_set_us += profile_time_us() - start;
    }
    return bindings.get();
  }

  bool has_workspace_allocs() const {
    return key_in != kDeviceNullAllocation;
  }

  bool needs_workspace_realloc(size_t n,
                               bool use_values,
                               bool use_radix8,
                               size_t value_size,
                               size_t key_item_size = sizeof(uint32_t),
                               bool use_high_keys = false) const {
    const size_t requested_blocks = (n + kBlockSize - 1) / kBlockSize;
    const size_t requested_partitions =
        (n + kRadix8PartitionSize - 1) / kRadix8PartitionSize;
    const size_t requested_units =
        use_radix8 ? requested_partitions : requested_blocks;
    return !(capacity >= n && num_blocks >= requested_units &&
             has_value_buffers >= use_values &&
             has_high_key_buffer >= use_high_keys &&
             workspace_uses_radix8 == use_radix8 &&
             key_bytes_per_item >= key_item_size &&
             (!use_values || value_bytes_per_item >= value_size));
  }

  void ensure_workspace(size_t n,
                        bool use_values,
                        bool use_radix8,
                        size_t value_size,
                        size_t key_item_size = sizeof(uint32_t),
                        bool use_high_keys = false) {
    size_t requested_blocks = (n + kBlockSize - 1) / kBlockSize;
    size_t requested_partitions =
        (n + kRadix8PartitionSize - 1) / kRadix8PartitionSize;
    const size_t requested_units =
        use_radix8 ? requested_partitions : requested_blocks;
    if (!needs_workspace_realloc(n, use_values, use_radix8, value_size,
                                 key_item_size, use_high_keys)) {
      return;
    }
    clear_resource_sets();
    clear_allocs();
    capacity = n;
    num_blocks = requested_units;
    has_value_buffers = use_values;
    has_high_key_buffer = use_high_keys;
    key_bytes_per_item = key_item_size;
    value_bytes_per_item = use_values ? value_size : 0;
    workspace_uses_radix8 = use_radix8;
    const size_t sort_key_bytes = n * sizeof(uint32_t);
    const size_t key_storage_bytes = n * key_item_size;
    key_in = alloc_storage(key_storage_bytes);
    key_out = alloc_storage(key_storage_bytes);
    cached_bytes = key_storage_bytes * 2;
    if (use_high_keys) {
      key_high = alloc_storage(sort_key_bytes);
      cached_bytes += sort_key_bytes;
    }
    if (use_radix8) {
      const size_t global_hist_bytes = kRadix8Bins * sizeof(uint32_t);
      const size_t partition_hist_bytes =
          requested_partitions * kRadix8PartitionWords * sizeof(uint32_t);
      radix8_global_hist = alloc_storage(global_hist_bytes);
      radix8_partition_hist = alloc_storage(partition_hist_bytes);
      cached_bytes += global_hist_bytes + partition_hist_bytes;
    } else {
      const size_t rank_bytes = n * sizeof(uint32_t);
      const size_t table_bytes =
          requested_blocks * kRadixBins * sizeof(uint32_t);
      const size_t requested_chunks =
          (requested_blocks + kBlockSize - 1) / kBlockSize;
      const size_t chunk_table_bytes =
          requested_chunks * kRadixBins * sizeof(uint32_t);
      rank = alloc_storage(rank_bytes);
      hist = alloc_storage(table_bytes);
      offsets = alloc_storage(table_bytes);
      chunk_sums = alloc_storage(chunk_table_bytes);
      chunk_offsets = alloc_storage(chunk_table_bytes);
      cached_bytes +=
          rank_bytes + table_bytes * 2 + chunk_table_bytes * 2;
    }
    if (use_values) {
      const size_t value_bytes = n * value_size;
      value_in = alloc_storage(value_bytes);
      value_out = alloc_storage(value_bytes);
      cached_bytes += value_bytes * 2;
    }
  }
};

template <typename Ptr>
void profiled_rw_buffer(ShaderResourceSet *bindings,
                        uint32_t binding,
                        Ptr ptr,
                        size_t bytes,
                        VulkanSortCpuProfileSample *profile) {
  if (profile) {
    double start = profile_time_us();
    bindings->rw_buffer(binding, ptr, bytes);
    profile->rw_buffer_calls++;
    profile->rw_buffer_us += profile_time_us() - start;
  } else {
    bindings->rw_buffer(binding, ptr, bytes);
  }
}

template <size_t N>
void profiled_replay_rw_buffer(VulkanRwBufferReplay<N> &replay,
                               ShaderResourceSet *bindings,
                               uint32_t binding,
                               DeviceAllocation alloc,
                               uint64_t offset,
                               size_t bytes,
                               VulkanSortCpuProfileSample *profile) {
  if (profile) {
    double start = profile_time_us();
    const bool updated = replay.rw_buffer(bindings, binding, alloc, offset,
                                          bytes);
    if (updated) {
      profile->rw_buffer_calls++;
      profile->rw_buffer_us += profile_time_us() - start;
    }
  } else {
    replay.rw_buffer(bindings, binding, alloc, offset, bytes);
  }
}

void profiled_buffer_barrier(CommandList *cmdlist,
                             DeviceAllocation alloc,
                             VulkanSortCpuProfileSample *profile) {
  if (profile) {
    double start = profile_time_us();
    cmdlist->buffer_barrier(alloc);
    profile->buffer_barrier_calls++;
    profile->buffer_barrier_us += profile_time_us() - start;
  } else {
    cmdlist->buffer_barrier(alloc);
  }
}

template <typename Ptr>
void profiled_buffer_fill(CommandList *cmdlist,
                          Ptr ptr,
                          size_t bytes,
                          uint32_t data,
                          VulkanSortCpuProfileSample *profile) {
  if (profile) {
    double start = profile_time_us();
    cmdlist->buffer_fill(ptr, bytes, data);
    profile->buffer_fill_calls++;
    profile->buffer_fill_us += profile_time_us() - start;
  } else {
    cmdlist->buffer_fill(ptr, bytes, data);
  }
}

template <typename DstPtr, typename SrcPtr>
void profiled_buffer_copy(CommandList *cmdlist,
                          DstPtr dst,
                          SrcPtr src,
                          size_t bytes,
                          VulkanSortCpuProfileSample *profile) {
  if (profile) {
    double start = profile_time_us();
    cmdlist->buffer_copy(dst, src, bytes);
    profile->buffer_copy_calls++;
    profile->buffer_copy_us += profile_time_us() - start;
  } else {
    cmdlist->buffer_copy(dst, src, bytes);
  }
}

auto get_cache(Program *program, Device *device) {
  return acquire_vulkan_cache<VulkanRadixSortCache>(
      program, PrimitiveWorkspaceFamily::ordering,
      [device](auto &cache) { cache.ensure_device_only(device); });
}

size_t vulkan_sort_key_type_size(int key_type) {
  switch (key_type) {
    case 0:
    case 1:
    case 2:
      return sizeof(uint32_t);
    case 3:
    case 4:
    case 5:
      return sizeof(uint64_t);
    default:
      return 0;
  }
}

DataType vulkan_sort_key_data_type(int key_type) {
  switch (key_type) {
    case 0:
      return PrimitiveType::u32;
    case 1:
      return PrimitiveType::i32;
    case 2:
      return PrimitiveType::f32;
    case 3:
      return PrimitiveType::u64;
    case 4:
      return PrimitiveType::i64;
    case 5:
      return PrimitiveType::f64;
    default:
      return nullptr;
  }
}

DataType vulkan_sort_value_data_type(int value_type) {
  switch (value_type) {
    case 0:
      return PrimitiveType::i32;
    case 1:
      return PrimitiveType::f32;
    case 2:
      return PrimitiveType::u32;
    case 3:
      return PrimitiveType::u64;
    case 4:
      return PrimitiveType::i64;
    case 5:
      return PrimitiveType::f64;
    default:
      return nullptr;
  }
}

struct VulkanSortRecording {
  std::function<void(Device *, CommandList *)> record;
  VulkanCommandReplayKey key;
};

VulkanSortRecording prepare_vulkan_sort_recording(
    Program *program,
    Device *device,
    VulkanRadixSortCache &cache,
    const SortOperation &operation,
    int value_type,
    bool profiler_scopes,
    bool cpu_profile_enabled,
    VulkanSortCpuProfileSample *front) {
  const auto n = operation.size;
  const auto key_type = static_cast<int>(operation.key_type);
  const auto key_size = vulkan_sort_key_type_size(key_type);
  const bool use_values = operation.values.device != nullptr;
  const auto value_size =
      use_values ? operation.value_bytes : sizeof(std::uint32_t);
  const auto expected_value_size =
      use_values ? operation.value_scalar_bytes : sizeof(std::uint32_t);
  auto key_offset = operation.keys.offset;
  auto value_offset = operation.values.offset;
  double start = 0;
  const bool use_radix8 = cache.radix8_enabled;
  const bool raw_value_payload =
      use_values && value_size != expected_value_size;
  const int width = static_cast<int>(key_size * 8);
  const int begin = operation.begin_bit;
  const int end = operation.end_bit == -1 ? width : operation.end_bit;
  TI_ERROR_IF(begin < 0 || begin >= end || end > width, "Invalid Vulkan radix bit range");
  const bool use_index_sort = key_type >= 2 || raw_value_payload || begin != 0 || end != width;
  const bool workspace_use_values = use_values || use_index_sort;
  const size_t workspace_value_size =
      use_index_sort ? std::max(sizeof(uint32_t), value_size) : value_size;
  const size_t workspace_key_size =
      use_index_sort ? std::max(sizeof(uint32_t), key_size) : sizeof(uint32_t);
  const bool needs_realloc =
      cache.needs_workspace_realloc(n, workspace_use_values, use_radix8,
                                    workspace_value_size, workspace_key_size,
                                    use_index_sort);
  if (front && needs_realloc) {
    front->workspace_reallocs++;
  }
  if (cache.has_workspace_allocs() && needs_realloc) {
    if (front) {
      start = profile_time_us();
    }
    TI_ERROR_IF(!program,
                "Fixed Vulkan sort storage cannot grow after preparation");
    program->synchronize();
    if (front) {
      front->realloc_sync_calls++;
      front->realloc_sync_us += profile_time_us() - start;
    }
  }
  if (front) {
    start = profile_time_us();
  }
  cache.ensure_workspace(n, workspace_use_values, use_radix8,
                         workspace_value_size, workspace_key_size,
                         use_index_sort);
  if (front) {
    front->ensure_workspace_us += profile_time_us() - start;
  }

  const uint32_t groups =
      static_cast<uint32_t>((n + kBlockSize - 1) / kBlockSize);
  const uint32_t radix8_partitions =
      static_cast<uint32_t>((n + kRadix8PartitionSize - 1) /
                            kRadix8PartitionSize);
  const bool signed_keys = key_type == 1;
  const bool wide_keys = key_type >= 3;
  TI_ERROR_IF(key_offset % key_size != 0,
              "Vulkan native radix sort key offset must align to key type size.");
  // Packed tensor records can start after a scalar sibling in a Field root.
  // Their origin need only satisfy the scalar lane alignment; descriptor
  // alignment is handled independently by the staging path below.
  TI_ERROR_IF(use_values && value_offset % expected_value_size != 0,
              "Vulkan native radix sort value offset must align to scalar type size.");
  DeviceAllocation key_alloc = operation.keys;
  DeviceAllocation value_alloc =
      use_values ? DeviceAllocation(operation.values) : kDeviceNullAllocation;
  const size_t key_bytes = n * sizeof(uint32_t);
  const size_t user_key_bytes = n * key_size;
  const size_t index_bytes = n * sizeof(uint32_t);
  const size_t value_bytes = n * value_size;
  const auto descriptor_alignment = static_cast<vulkan::VulkanDevice *>(device)
                                        ->get_vk_physical_device_props()
                                        .limits.minStorageBufferOffsetAlignment;
  const bool stage_keys = key_offset % descriptor_alignment != 0;
  const bool stage_values =
      use_values && value_offset % descriptor_alignment != 0;
  // Scratch grows with the existing cache capacity, whose replacement already
  // synchronizes and invalidates recordings. No per-replay allocation occurs.
  if (stage_keys) {
    if (cache.aligned_keys == kDeviceNullAllocation) {
      const auto bytes = cache.capacity * cache.key_bytes_per_item;
      cache.aligned_keys = cache.alloc_storage(bytes);
      cache.cached_bytes += bytes;
    }
    key_alloc = cache.aligned_keys;
    key_offset = 0;
  }
  if (stage_values) {
    if (cache.aligned_values == kDeviceNullAllocation) {
      const auto bytes = cache.capacity * cache.value_bytes_per_item;
      cache.aligned_values = cache.alloc_storage(bytes);
      cache.cached_bytes += bytes;
    }
    value_alloc = cache.aligned_values;
    value_offset = 0;
  }
  const bool raw64_values = use_values && value_size == sizeof(uint64_t);
  const size_t table_bytes =
      static_cast<size_t>(groups) * kRadixBins * sizeof(uint32_t);
  const uint32_t chunk_groups =
      (groups + kBlockSize - 1) / kBlockSize;
  const size_t chunk_table_bytes =
      static_cast<size_t>(chunk_groups) * kRadixBins * sizeof(uint32_t);
  const bool inline_chunk_offsets =
      groups > kSingleChunkPrefixMaxBlocks &&
      chunk_groups <= kInlineChunkPrefixMaxChunks &&
      cache.inline_chunk_prefix_allowed;
  const size_t radix8_global_hist_bytes = kRadix8Bins * sizeof(uint32_t);
  const size_t radix8_partition_hist_bytes =
      static_cast<size_t>(radix8_partitions) * kRadix8PartitionWords *
      sizeof(uint32_t);
  cache.ensure_sort_pipelines(device, key_type, use_values, raw64_values,
                              use_index_sort, use_radix8,
                              inline_chunk_offsets);

  std::shared_ptr<VulkanSortCpuProfileSample> lambda_profile;
  if (cpu_profile_enabled) {
    lambda_profile = std::make_shared<VulkanSortCpuProfileSample>();
  }
  if (front) {
    start = profile_time_us();
  }
  auto record_sort =
      [&cache, groups, n, key_type, signed_keys, wide_keys, use_index_sort, begin, end,
       use_values, key_alloc, value_alloc, key_offset, value_offset, key_bytes,
       user_key_bytes, index_bytes, value_bytes, table_bytes, chunk_groups,
       chunk_table_bytes, raw64_values, inline_chunk_offsets, use_radix8,
       radix8_partitions, radix8_global_hist_bytes, radix8_partition_hist_bytes,
       lambda_profile,
       profiler_scopes](Device *op_device, CommandList *cmdlist) {
        auto scope_name = [profiler_scopes](const char *name) {
          return profiler_scopes ? name : nullptr;
        };
        VulkanSortCpuProfileSample *profile = lambda_profile.get();
        const double lambda_start = profile ? profile_time_us() : 0.0;
        if (profile) {
          profile->lambda_calls++;
        }
        auto dispatch_unary_cached =
            [&](Pipeline *pipeline,
                std::unique_ptr<ShaderResourceSet> &resource_set,
                VulkanRwBufferReplay<2> &replay,
                DeviceAllocation in,
                size_t in_offset,
                DeviceAllocation out,
                size_t out_offset,
                size_t bytes,
                uint32_t unary_groups,
                const char *scope) {
              ShaderResourceSet *bindings =
                  cache.cached_resource_set(resource_set, profile);
              profiled_replay_rw_buffer(replay, bindings, 0, in, in_offset,
                                        bytes, profile);
              profiled_replay_rw_buffer(replay, bindings, 1, out, out_offset,
                                        bytes, profile);
              dispatch_pipeline(cmdlist, pipeline, bindings, unary_groups, 1, 1,
                                scope_name(scope), profile);
            };
        auto gather_words_by_index = [&](DeviceAllocation src_alloc,
                                         size_t src_offset,
                                         size_t src_bytes,
                                         DeviceAllocation indices_alloc,
                                         DeviceAllocation dst_alloc,
                                         size_t dst_offset,
                                         size_t dst_bytes,
                                         const char *scope,
                                         std::unique_ptr<ShaderResourceSet>
                                             &resource_set,
                                         VulkanRwBufferReplay<3> &replay) {
          ShaderResourceSet *bindings =
              cache.cached_resource_set(resource_set, profile);
          profiled_replay_rw_buffer(replay, bindings, 0, src_alloc, src_offset,
                                    src_bytes, profile);
          profiled_replay_rw_buffer(replay, bindings, 1, indices_alloc, 0,
                                    index_bytes, profile);
          profiled_replay_rw_buffer(replay, bindings, 2, dst_alloc, dst_offset,
                                    dst_bytes, profile);
          const uint32_t word_groups = static_cast<uint32_t>(
              ((dst_bytes / sizeof(uint32_t)) + kBlockSize - 1) / kBlockSize);
          dispatch_pipeline(cmdlist, cache.gather_u32_by_u32.get(),
                            bindings, word_groups, 1, 1,
                            scope_name(scope), profile);
          profiled_buffer_barrier(cmdlist, dst_alloc, profile);
        };

        auto record_radix8_spine = [&]() {
          auto *bindings =
              cache.cached_resource_set(cache.radix8_spine_bindings, profile);
          auto &replay = cache.radix8_spine_replay;
          profiled_replay_rw_buffer(replay, bindings, 0, cache.radix8_global_hist,
                                    0, radix8_global_hist_bytes, profile);
          profiled_replay_rw_buffer(replay, bindings, 1,
                                    cache.radix8_partition_hist, 0,
                                    radix8_partition_hist_bytes, profile);
          dispatch_pipeline(cmdlist, cache.radix8_spine.get(), bindings,
                            kRadix8Bins, 1, 1,
                            scope_name("vulkan_sort_radix8_spine"), profile);
          profiled_buffer_barrier(cmdlist, cache.radix8_global_hist, profile);
          profiled_buffer_barrier(cmdlist, cache.radix8_partition_hist, profile);
        };
        auto canonicalize_indices = [&](DeviceAllocation result) {
          if (result != cache.value_in) {
            profiled_buffer_copy(cmdlist, cache.value_in.get_ptr(0), result.get_ptr(0),
                                 index_bytes, profile);
            profiled_buffer_barrier(cmdlist, cache.value_in, profile);
          }
        };
        auto record_radix32_index_sort = [&](int first, int last) {
          if (use_radix8) {
            DeviceAllocation key_read = cache.key_in;
            DeviceAllocation key_write = cache.key_out;
            DeviceAllocation value_read = cache.value_in;
            DeviceAllocation value_write = cache.value_out;
            for (int pass = first / 8; pass < (last + 7) / 8; ++pass) {
              const uint32_t radix8_shift = static_cast<uint32_t>(pass * 8);
              profiled_buffer_fill(cmdlist,
                                   cache.radix8_global_hist.get_ptr(0),
                                   radix8_global_hist_bytes, 0, profile);
              profiled_buffer_barrier(cmdlist, cache.radix8_global_hist,
                                      profile);
              {
                ShaderResourceSet *bindings =
                    cache.cached_resource_set(
                        cache.radix8_upsweep_bindings[pass], profile);
                auto &replay = cache.radix8_upsweep_replay[pass];
                profiled_replay_rw_buffer(replay, bindings, 0, key_read, 0,
                                          key_bytes, profile);
                profiled_replay_rw_buffer(replay, bindings, 1,
                                          cache.radix8_global_hist, 0,
                                          radix8_global_hist_bytes, profile);
                profiled_replay_rw_buffer(replay, bindings, 2,
                                          cache.radix8_partition_hist, 0,
                                          radix8_partition_hist_bytes, profile);
                dispatch_pipeline_with_push_constants(
                    cmdlist, cache.radix8_upsweep.get(), bindings,
                    &radix8_shift, sizeof(radix8_shift), radix8_partitions, 1,
                    1, scope_name("vulkan_sort_radix8_upsweep"), profile);
                profiled_buffer_barrier(cmdlist, cache.radix8_global_hist,
                                        profile);
                profiled_buffer_barrier(cmdlist, cache.radix8_partition_hist,
                                        profile);
              }
              record_radix8_spine();
              {
                ShaderResourceSet *bindings = cache.cached_resource_set(
                    cache.radix8_downsweep_pairs_bindings[pass], profile);
                auto &replay = cache.radix8_downsweep_pairs_replay[pass];
                profiled_replay_rw_buffer(replay, bindings, 0, key_read, 0,
                                          key_bytes, profile);
                profiled_replay_rw_buffer(replay, bindings, 1, key_write, 0,
                                          key_bytes, profile);
                profiled_replay_rw_buffer(replay, bindings, 2,
                                          cache.radix8_global_hist, 0,
                                          radix8_global_hist_bytes, profile);
                profiled_replay_rw_buffer(replay, bindings, 3,
                                          cache.radix8_partition_hist, 0,
                                          radix8_partition_hist_bytes, profile);
                profiled_replay_rw_buffer(replay, bindings, 4, value_read, 0,
                                          index_bytes, profile);
                profiled_replay_rw_buffer(replay, bindings, 5, value_write, 0,
                                          index_bytes, profile);
                dispatch_pipeline_with_push_constants(
                    cmdlist, cache.radix8_downsweep_pairs.get(), bindings,
                    &radix8_shift, sizeof(radix8_shift), radix8_partitions, 1,
                    1, scope_name("vulkan_sort_radix8_downsweep_pairs"),
                    profile);
                profiled_buffer_barrier(cmdlist, key_write, profile);
                profiled_buffer_barrier(cmdlist, value_write, profile);
              }
              std::swap(key_read, key_write);
              std::swap(value_read, value_write);
            }
            canonicalize_indices(value_read);
            return;
          }

          DeviceAllocation key_read = cache.key_in;
          DeviceAllocation key_write = cache.key_out;
          DeviceAllocation value_read = cache.value_in;
          DeviceAllocation value_write = cache.value_out;
          for (int pass = first / 4; pass < (last + 3) / 4; ++pass) {
            {
              auto bindings = op_device->create_resource_set_unique();
              bindings->rw_buffer(0, key_read.get_ptr(0), key_bytes);
              bindings->rw_buffer(1, cache.rank.get_ptr(0), key_bytes);
              bindings->rw_buffer(2, cache.hist.get_ptr(0), table_bytes);
              Pipeline *rank_pipeline =
                  cache.subgroup_rank_enabled
                      ? cache.rank_hist_subgroup[pass].get()
                      : cache.rank_hist[pass].get();
              const char *rank_scope =
                  cache.subgroup_rank_enabled ? "vulkan_sort_rank_hist_subgroup"
                                              : "vulkan_sort_rank_hist";
              dispatch_pipeline(cmdlist, rank_pipeline, bindings.get(), groups,
                                1, 1, scope_name(rank_scope), profile);
              profiled_buffer_barrier(cmdlist, cache.rank, profile);
              profiled_buffer_barrier(cmdlist, cache.hist, profile);
            }
            if (groups <= kSingleChunkPrefixMaxBlocks) {
              auto bindings = op_device->create_resource_set_unique();
              bindings->rw_buffer(0, cache.hist.get_ptr(0), table_bytes);
              bindings->rw_buffer(1, cache.offsets.get_ptr(0), table_bytes);
              bindings->rw_buffer(2, cache.chunk_offsets.get_ptr(0),
                                  chunk_table_bytes);
              dispatch_pipeline(cmdlist, cache.prefix_single_chunk.get(),
                                bindings.get(), 1, kRadixBins, 1,
                                scope_name("vulkan_sort_prefix_single_chunk"),
                                profile);
              profiled_buffer_barrier(cmdlist, cache.offsets, profile);
              profiled_buffer_barrier(cmdlist, cache.chunk_offsets, profile);
            } else {
              {
                auto bindings = op_device->create_resource_set_unique();
                bindings->rw_buffer(0, cache.hist.get_ptr(0), table_bytes);
                bindings->rw_buffer(1, cache.offsets.get_ptr(0), table_bytes);
                bindings->rw_buffer(2, cache.chunk_sums.get_ptr(0),
                                    chunk_table_bytes);
                dispatch_pipeline(cmdlist, cache.prefix_block.get(),
                                  bindings.get(), chunk_groups, kRadixBins, 1,
                                  scope_name("vulkan_sort_prefix_block"),
                                  profile);
                profiled_buffer_barrier(cmdlist, cache.offsets, profile);
                profiled_buffer_barrier(cmdlist, cache.chunk_sums, profile);
              }
              if (!inline_chunk_offsets) {
                auto bindings = op_device->create_resource_set_unique();
                bindings->rw_buffer(0, cache.chunk_sums.get_ptr(0),
                                    chunk_table_bytes);
                bindings->rw_buffer(1, cache.chunk_offsets.get_ptr(0),
                                    chunk_table_bytes);
                dispatch_pipeline(cmdlist, cache.prefix_chunks.get(),
                                  bindings.get(), 1, 1, 1,
                                  scope_name("vulkan_sort_prefix_chunks"),
                                  profile);
                profiled_buffer_barrier(cmdlist, cache.chunk_offsets, profile);
              }
            }
            {
              auto bindings = op_device->create_resource_set_unique();
              bindings->rw_buffer(0, key_read.get_ptr(0), key_bytes);
              bindings->rw_buffer(1, key_write.get_ptr(0), key_bytes);
              bindings->rw_buffer(2, cache.rank.get_ptr(0), key_bytes);
              bindings->rw_buffer(3, cache.offsets.get_ptr(0), table_bytes);
              bindings->rw_buffer(4, value_read.get_ptr(0), index_bytes);
              bindings->rw_buffer(5, value_write.get_ptr(0), index_bytes);
              bindings->rw_buffer(6,
                                  (inline_chunk_offsets ? cache.chunk_sums
                                                        : cache.chunk_offsets)
                                      .get_ptr(0),
                                  chunk_table_bytes);
              Pipeline *scatter_pipeline =
                  inline_chunk_offsets
                      ? cache.scatter_pairs_inline_chunks[pass].get()
                      : cache.scatter_pairs[pass].get();
              const char *scatter_scope =
                  inline_chunk_offsets
                      ? "vulkan_sort_scatter_pairs_inline_chunks"
                      : "vulkan_sort_scatter_pairs";
              dispatch_pipeline(cmdlist, scatter_pipeline, bindings.get(),
                                groups, 1, 1, scope_name(scatter_scope),
                                profile);
              profiled_buffer_barrier(cmdlist, key_write, profile);
              profiled_buffer_barrier(cmdlist, value_write, profile);
            }
            std::swap(key_read, key_write);
            std::swap(value_read, value_write);
          }
          canonicalize_indices(value_read);
        };

        if (use_index_sort) {
          const double radix_start = profile ? profile_time_us() : 0.0;
          Pipeline *init_pipeline = cache.sort_init_index_pipeline(key_type);
          {
            ShaderResourceSet *bindings = cache.cached_resource_set(
                cache.sort_init_index_bindings[key_type], profile);
            auto &replay = cache.sort_init_index_replay[key_type];
            profiled_replay_rw_buffer(replay, bindings, 0, key_alloc,
                                      key_offset, user_key_bytes, profile);
            profiled_replay_rw_buffer(replay, bindings, 1, cache.key_in, 0,
                                      key_bytes, profile);
            profiled_replay_rw_buffer(replay, bindings, 2, cache.key_high, 0,
                                      key_bytes, profile);
            profiled_replay_rw_buffer(replay, bindings, 3, cache.value_in, 0,
                                      index_bytes, profile);
            const auto mask = (~uint64_t{0} >> (64 - end)) & (~uint64_t{0} << begin);
            const uint32_t words[] = {static_cast<uint32_t>(mask), static_cast<uint32_t>(mask >> 32)};
            dispatch_pipeline_with_push_constants(cmdlist, init_pipeline, bindings, words, sizeof(words),
                                                  groups, 1, 1, scope_name("vulkan_sort_init_key_index"), profile);
            profiled_buffer_barrier(cmdlist, cache.key_in, profile);
            profiled_buffer_barrier(cmdlist, cache.value_in, profile);
            if (wide_keys) {
              profiled_buffer_barrier(cmdlist, cache.key_high, profile);
            }
          }

          if (begin < 32) record_radix32_index_sort(begin, std::min(end, 32));

          if (wide_keys && end > 32) {
            gather_words_by_index(cache.key_high, 0, key_bytes, cache.value_in,
                                  cache.key_in, 0, key_bytes,
                                  "vulkan_sort_gather_high32",
                                  cache.gather_high32_bindings,
                                  cache.gather_high32_replay);
            record_radix32_index_sort(std::max(0, begin - 32), end - 32);
          }

          gather_words_by_index(key_alloc, key_offset, user_key_bytes, cache.value_in,
                                cache.key_out, 0, user_key_bytes,
                                "vulkan_sort_gather_keys",
                                cache.gather_keys_bindings,
                                cache.gather_keys_replay);
          profiled_buffer_copy(cmdlist, key_alloc.get_ptr(key_offset),
                               cache.key_out.get_ptr(0), user_key_bytes,
                               profile);
          profiled_buffer_barrier(cmdlist, key_alloc, profile);
          if (use_values) {
            gather_words_by_index(value_alloc, value_offset, value_bytes, cache.value_in,
                                  cache.value_out, 0, value_bytes,
                                  "vulkan_sort_gather_values",
                                  cache.gather_values_bindings,
                                  cache.gather_values_replay);
            profiled_buffer_copy(cmdlist, value_alloc.get_ptr(value_offset),
                                 cache.value_out.get_ptr(0), value_bytes,
                                 profile);
            profiled_buffer_barrier(cmdlist, value_alloc, profile);
          }
          if (profile) {
            if (use_radix8) {
              profile->radix8_body_us += profile_time_us() - radix_start;
            }
            profile->lambda_total_us += profile_time_us() - lambda_start;
            g_vulkan_sort_cpu_profile.merge(*profile);
          }
          return;
        }

        if (use_radix8) {
          const double radix8_start = profile ? profile_time_us() : 0.0;
          DeviceAllocation key_read = signed_keys ? cache.key_in : key_alloc;
          DeviceAllocation key_write = cache.key_out;
          DeviceAllocation value_read =
              use_values ? value_alloc : cache.value_in;
          DeviceAllocation value_write = cache.value_out;
          size_t key_read_offset = signed_keys ? 0 : key_offset;
          size_t key_write_offset = 0;
          size_t value_read_offset = use_values ? value_offset : 0;
          size_t value_write_offset = 0;
          if (signed_keys) {
            dispatch_unary_cached(cache.init_i32.get(),
                                  cache.init_i32_bindings,
                                  cache.init_i32_replay, key_alloc, key_offset,
                                  cache.key_in, 0, key_bytes, groups,
                                  "vulkan_sort_init_i32");
            profiled_buffer_barrier(cmdlist, cache.key_in, profile);
          }
          bool keys_written_to_user = false;
          bool values_written_to_user = false;
          for (int pass = 0; pass < 4; ++pass) {
            const uint32_t radix8_shift = static_cast<uint32_t>(pass * 8);
            const bool last_pass = (pass == 3);
            const bool direct_key_output = last_pass && !signed_keys;
            const bool direct_value_output = last_pass && use_values;
            DeviceAllocation pass_key_write =
                direct_key_output ? key_alloc : key_write;
            DeviceAllocation pass_value_write =
                direct_value_output ? value_alloc : value_write;
            size_t pass_key_write_offset =
                direct_key_output ? key_offset : key_write_offset;
            size_t pass_value_write_offset =
                direct_value_output ? value_offset : value_write_offset;
            profiled_buffer_fill(cmdlist, cache.radix8_global_hist.get_ptr(0),
                                 radix8_global_hist_bytes, 0, profile);
            profiled_buffer_barrier(cmdlist, cache.radix8_global_hist,
                                    profile);
            {
              ShaderResourceSet *bindings =
                  cache.cached_resource_set(cache.radix8_upsweep_bindings[pass],
                                            profile);
              auto &replay = cache.radix8_upsweep_replay[pass];
              profiled_replay_rw_buffer(replay, bindings, 0, key_read,
                                        key_read_offset, key_bytes, profile);
              profiled_replay_rw_buffer(replay, bindings, 1,
                                        cache.radix8_global_hist, 0,
                                        radix8_global_hist_bytes, profile);
              profiled_replay_rw_buffer(replay, bindings, 2,
                                        cache.radix8_partition_hist, 0,
                                        radix8_partition_hist_bytes, profile);
              dispatch_pipeline_with_push_constants(
                  cmdlist, cache.radix8_upsweep.get(), bindings,
                  &radix8_shift, sizeof(radix8_shift), radix8_partitions, 1, 1,
                  scope_name("vulkan_sort_radix8_upsweep"), profile);
              profiled_buffer_barrier(cmdlist, cache.radix8_global_hist,
                                      profile);
              profiled_buffer_barrier(cmdlist, cache.radix8_partition_hist,
                                      profile);
            }
            record_radix8_spine();
            if (use_values) {
              ShaderResourceSet *bindings = cache.cached_resource_set(
                  cache.radix8_downsweep_pairs_bindings[pass], profile);
              auto &replay = cache.radix8_downsweep_pairs_replay[pass];
              profiled_replay_rw_buffer(replay, bindings, 0, key_read,
                                        key_read_offset, key_bytes, profile);
              profiled_replay_rw_buffer(replay, bindings, 1, pass_key_write,
                                        pass_key_write_offset, key_bytes,
                                        profile);
              profiled_replay_rw_buffer(replay, bindings, 2,
                                        cache.radix8_global_hist, 0,
                                        radix8_global_hist_bytes, profile);
              profiled_replay_rw_buffer(replay, bindings, 3,
                                        cache.radix8_partition_hist, 0,
                                        radix8_partition_hist_bytes, profile);
              profiled_replay_rw_buffer(replay, bindings, 4, value_read,
                                        value_read_offset, value_bytes, profile);
              profiled_replay_rw_buffer(replay, bindings, 5, pass_value_write,
                                        pass_value_write_offset, value_bytes,
                                        profile);
              dispatch_pipeline_with_push_constants(
                  cmdlist,
                  (raw64_values ? cache.radix8_downsweep_pairs_raw64.get()
                                : cache.radix8_downsweep_pairs.get()),
                  bindings, &radix8_shift, sizeof(radix8_shift),
                  radix8_partitions, 1, 1,
                  scope_name("vulkan_sort_radix8_downsweep_pairs"), profile);
              profiled_buffer_barrier(cmdlist, pass_key_write, profile);
              profiled_buffer_barrier(cmdlist, pass_value_write, profile);
              if (direct_value_output) {
                value_read = pass_value_write;
                value_read_offset = pass_value_write_offset;
                values_written_to_user = true;
              } else {
                std::swap(value_read, value_write);
                std::swap(value_read_offset, value_write_offset);
              }
            } else {
              ShaderResourceSet *bindings = cache.cached_resource_set(
                  cache.radix8_downsweep_keys_bindings[pass], profile);
              auto &replay = cache.radix8_downsweep_keys_replay[pass];
              profiled_replay_rw_buffer(replay, bindings, 0, key_read,
                                        key_read_offset, key_bytes, profile);
              profiled_replay_rw_buffer(replay, bindings, 1, pass_key_write,
                                        pass_key_write_offset, key_bytes,
                                        profile);
              profiled_replay_rw_buffer(replay, bindings, 2,
                                        cache.radix8_global_hist, 0,
                                        radix8_global_hist_bytes, profile);
              profiled_replay_rw_buffer(replay, bindings, 3,
                                        cache.radix8_partition_hist, 0,
                                        radix8_partition_hist_bytes, profile);
              dispatch_pipeline_with_push_constants(
                  cmdlist, cache.radix8_downsweep_keys.get(), bindings,
                  &radix8_shift, sizeof(radix8_shift), radix8_partitions, 1, 1,
                  scope_name("vulkan_sort_radix8_downsweep_keys"), profile);
              profiled_buffer_barrier(cmdlist, pass_key_write, profile);
            }
            if (direct_key_output) {
              key_read = pass_key_write;
              key_read_offset = pass_key_write_offset;
              keys_written_to_user = true;
            } else {
              std::swap(key_read, key_write);
              std::swap(key_read_offset, key_write_offset);
            }
          }

          if (signed_keys) {
            dispatch_unary_cached(cache.copy_i32.get(),
                                  cache.copy_i32_bindings,
                                  cache.copy_i32_replay, key_read,
                                  key_read_offset, key_alloc, key_offset,
                                  key_bytes, groups, "vulkan_sort_copy_i32");
            profiled_buffer_barrier(cmdlist, key_alloc, profile);
          } else if (!keys_written_to_user) {
            profiled_buffer_copy(cmdlist, key_alloc.get_ptr(key_offset),
                                 key_read.get_ptr(key_read_offset), key_bytes,
                                 profile);
            profiled_buffer_barrier(cmdlist, key_alloc, profile);
          }
          if (use_values && !values_written_to_user) {
            profiled_buffer_copy(cmdlist, value_alloc.get_ptr(value_offset),
                                 value_read.get_ptr(value_read_offset),
                                 value_bytes, profile);
            profiled_buffer_barrier(cmdlist, value_alloc, profile);
          }
          if (profile) {
            profile->radix8_body_us += profile_time_us() - radix8_start;
            profile->lambda_total_us += profile_time_us() - lambda_start;
            g_vulkan_sort_cpu_profile.merge(*profile);
          }
          return;
        }
        if (signed_keys) {
          dispatch_unary_cached(cache.init_i32.get(), cache.init_i32_bindings,
                                cache.init_i32_replay, key_alloc, key_offset,
                                cache.key_in, 0, key_bytes, groups,
                                "vulkan_sort_init_i32");
          profiled_buffer_barrier(cmdlist, cache.key_in, profile);
        } else {
          profiled_buffer_copy(cmdlist, cache.key_in.get_ptr(0),
                               key_alloc.get_ptr(key_offset), key_bytes,
                               profile);
          profiled_buffer_barrier(cmdlist, cache.key_in, profile);
        }
        if (use_values) {
          profiled_buffer_copy(cmdlist, cache.value_in.get_ptr(0),
                               value_alloc.get_ptr(value_offset), value_bytes,
                               profile);
          profiled_buffer_barrier(cmdlist, cache.value_in, profile);
        }

        DeviceAllocation key_read = cache.key_in;
        DeviceAllocation key_write = cache.key_out;
        DeviceAllocation value_read = cache.value_in;
        DeviceAllocation value_write = cache.value_out;
        for (int pass = 0; pass < 8; ++pass) {
          {
            auto bindings = op_device->create_resource_set_unique();
            bindings->rw_buffer(0, key_read.get_ptr(0), key_bytes);
            bindings->rw_buffer(1, cache.rank.get_ptr(0), key_bytes);
            bindings->rw_buffer(2, cache.hist.get_ptr(0), table_bytes);
            Pipeline *rank_pipeline =
                cache.subgroup_rank_enabled
                    ? cache.rank_hist_subgroup[pass].get()
                    : cache.rank_hist[pass].get();
            const char *rank_scope =
                cache.subgroup_rank_enabled ? "vulkan_sort_rank_hist_subgroup"
                                            : "vulkan_sort_rank_hist";
            dispatch_pipeline(cmdlist, rank_pipeline, bindings.get(), groups,
                              1, 1, scope_name(rank_scope), profile);
            profiled_buffer_barrier(cmdlist, cache.rank, profile);
            profiled_buffer_barrier(cmdlist, cache.hist, profile);
          }
          if (groups <= kSingleChunkPrefixMaxBlocks) {
            auto bindings = op_device->create_resource_set_unique();
            bindings->rw_buffer(0, cache.hist.get_ptr(0), table_bytes);
            bindings->rw_buffer(1, cache.offsets.get_ptr(0), table_bytes);
            bindings->rw_buffer(2, cache.chunk_offsets.get_ptr(0),
                                chunk_table_bytes);
            dispatch_pipeline(cmdlist, cache.prefix_single_chunk.get(),
                              bindings.get(), 1, kRadixBins, 1,
                              scope_name("vulkan_sort_prefix_single_chunk"),
                              profile);
            profiled_buffer_barrier(cmdlist, cache.offsets, profile);
            profiled_buffer_barrier(cmdlist, cache.chunk_offsets, profile);
          } else {
            {
              auto bindings = op_device->create_resource_set_unique();
              bindings->rw_buffer(0, cache.hist.get_ptr(0), table_bytes);
              bindings->rw_buffer(1, cache.offsets.get_ptr(0), table_bytes);
              bindings->rw_buffer(2, cache.chunk_sums.get_ptr(0),
                                  chunk_table_bytes);
              dispatch_pipeline(cmdlist, cache.prefix_block.get(),
                                bindings.get(), chunk_groups, kRadixBins, 1,
                                scope_name("vulkan_sort_prefix_block"),
                                profile);
              profiled_buffer_barrier(cmdlist, cache.offsets, profile);
              profiled_buffer_barrier(cmdlist, cache.chunk_sums, profile);
            }
            if (!inline_chunk_offsets) {
              auto bindings = op_device->create_resource_set_unique();
              bindings->rw_buffer(0, cache.chunk_sums.get_ptr(0),
                                  chunk_table_bytes);
              bindings->rw_buffer(1, cache.chunk_offsets.get_ptr(0),
                                  chunk_table_bytes);
              dispatch_pipeline(cmdlist, cache.prefix_chunks.get(),
                                bindings.get(), 1, 1, 1,
                                scope_name("vulkan_sort_prefix_chunks"),
                                profile);
              profiled_buffer_barrier(cmdlist, cache.chunk_offsets, profile);
            }
          }
          if (use_values) {
            auto bindings = op_device->create_resource_set_unique();
            bindings->rw_buffer(0, key_read.get_ptr(0), key_bytes);
            bindings->rw_buffer(1, key_write.get_ptr(0), key_bytes);
            bindings->rw_buffer(2, cache.rank.get_ptr(0), key_bytes);
            bindings->rw_buffer(3, cache.offsets.get_ptr(0), table_bytes);
            bindings->rw_buffer(4, value_read.get_ptr(0), value_bytes);
            bindings->rw_buffer(5, value_write.get_ptr(0), value_bytes);
            bindings->rw_buffer(6,
                                (inline_chunk_offsets ? cache.chunk_sums
                                                      : cache.chunk_offsets)
                                    .get_ptr(0),
                                chunk_table_bytes);
            Pipeline *scatter_pipeline =
                raw64_values
                    ? (inline_chunk_offsets
                           ? cache.scatter_pairs_inline_chunks_raw64[pass].get()
                           : cache.scatter_pairs_raw64[pass].get())
                    : (inline_chunk_offsets
                           ? cache.scatter_pairs_inline_chunks[pass].get()
                           : cache.scatter_pairs[pass].get());
            const char *scatter_scope =
                inline_chunk_offsets ? "vulkan_sort_scatter_pairs_inline_chunks"
                                     : "vulkan_sort_scatter_pairs";
            dispatch_pipeline(cmdlist, scatter_pipeline, bindings.get(),
                              groups, 1, 1, scope_name(scatter_scope), profile);
            profiled_buffer_barrier(cmdlist, key_write, profile);
            profiled_buffer_barrier(cmdlist, value_write, profile);
            std::swap(value_read, value_write);
          } else {
            auto bindings = op_device->create_resource_set_unique();
            bindings->rw_buffer(0, key_read.get_ptr(0), key_bytes);
            bindings->rw_buffer(1, key_write.get_ptr(0), key_bytes);
            bindings->rw_buffer(2, cache.rank.get_ptr(0), key_bytes);
            bindings->rw_buffer(3, cache.offsets.get_ptr(0), table_bytes);
            bindings->rw_buffer(4,
                                (inline_chunk_offsets ? cache.chunk_sums
                                                      : cache.chunk_offsets)
                                    .get_ptr(0),
                                chunk_table_bytes);
            Pipeline *scatter_pipeline =
                inline_chunk_offsets
                    ? cache.scatter_keys_inline_chunks[pass].get()
                    : cache.scatter_keys[pass].get();
            const char *scatter_scope =
                inline_chunk_offsets ? "vulkan_sort_scatter_keys_inline_chunks"
                                     : "vulkan_sort_scatter_keys";
            dispatch_pipeline(cmdlist, scatter_pipeline, bindings.get(),
                              groups, 1, 1, scope_name(scatter_scope), profile);
            profiled_buffer_barrier(cmdlist, key_write, profile);
          }
          std::swap(key_read, key_write);
        }

        if (signed_keys) {
          dispatch_unary_cached(cache.copy_i32.get(), cache.copy_i32_bindings,
                                cache.copy_i32_replay, key_read, 0,
                                key_alloc, key_offset, key_bytes, groups,
                                "vulkan_sort_copy_i32");
          profiled_buffer_barrier(cmdlist, key_alloc, profile);
        } else {
          profiled_buffer_copy(cmdlist, key_alloc.get_ptr(key_offset),
                               key_read.get_ptr(0), key_bytes, profile);
          profiled_buffer_barrier(cmdlist, key_alloc, profile);
        }
        if (use_values) {
          profiled_buffer_copy(cmdlist, value_alloc.get_ptr(value_offset),
                               value_read.get_ptr(0), value_bytes, profile);
          profiled_buffer_barrier(cmdlist, value_alloc, profile);
        }
        if (profile) {
          profile->lambda_total_us += profile_time_us() - lambda_start;
          g_vulkan_sort_cpu_profile.merge(*profile);
        }
      };
  VulkanCommandReplayKey command_key;
  command_key.push(80);
  command_key.push(static_cast<uint64_t>(n));
  command_key.push(static_cast<uint64_t>(key_type));
  command_key.push(static_cast<uint64_t>(value_type));
  command_key.push(use_index_sort ? 1 : 0);
  command_key.push(use_values ? 1 : 0);
  command_key.push(signed_keys ? 1 : 0);
  command_key.push(wide_keys ? 1 : 0);
  command_key.push(begin);
  command_key.push(end);
  command_key.push(raw64_values ? 1 : 0);
  command_key.push(use_radix8 ? 1 : 0);
  command_key.push(inline_chunk_offsets ? 1 : 0);
  command_key.push(groups);
  command_key.push(radix8_partitions);
  command_key.push(chunk_groups);
  command_key.push(static_cast<uint64_t>(key_bytes));
  command_key.push(static_cast<uint64_t>(user_key_bytes));
  command_key.push(static_cast<uint64_t>(index_bytes));
  command_key.push(static_cast<uint64_t>(value_bytes));
  command_key.push(static_cast<uint64_t>(table_bytes));
  command_key.push(static_cast<uint64_t>(chunk_table_bytes));
  command_key.push(static_cast<uint64_t>(radix8_global_hist_bytes));
  command_key.push(static_cast<uint64_t>(radix8_partition_hist_bytes));
  push_vulkan_command_key_range(command_key, key_alloc, key_offset,
                                user_key_bytes);
  push_vulkan_command_key_range(command_key, value_alloc, value_offset,
                                use_values ? value_bytes : 0);
  push_vulkan_command_key_range(command_key, cache.key_in, 0,
                                cache.capacity * cache.key_bytes_per_item);
  push_vulkan_command_key_range(command_key, cache.key_out, 0,
                                cache.capacity * cache.key_bytes_per_item);
  push_vulkan_command_key_range(command_key, cache.rank, 0,
                                cache.capacity * sizeof(uint32_t));
  push_vulkan_command_key_range(command_key, cache.hist, 0, table_bytes);
  push_vulkan_command_key_range(command_key, cache.offsets, 0, table_bytes);
  push_vulkan_command_key_range(command_key, cache.chunk_sums, 0,
                                chunk_table_bytes);
  push_vulkan_command_key_range(command_key, cache.chunk_offsets, 0,
                                chunk_table_bytes);
  push_vulkan_command_key_range(command_key, cache.radix8_global_hist, 0,
                                radix8_global_hist_bytes);
  push_vulkan_command_key_range(command_key, cache.radix8_partition_hist, 0,
                                radix8_partition_hist_bytes);
  push_vulkan_command_key_range(command_key, cache.value_in, 0,
                                cache.capacity * cache.value_bytes_per_item);
  push_vulkan_command_key_range(command_key, cache.value_out, 0,
                                cache.capacity * cache.value_bytes_per_item);
  push_vulkan_command_key_range(command_key, cache.key_high, 0,
                                cache.capacity * sizeof(uint32_t));
  if (stage_keys || stage_values) {
    // The staging allocation is shared by bindings. Keep the actual source
    // identity/generation/range in the command key as well.
    push_vulkan_command_key_range(command_key, operation.keys,
                                  operation.keys.offset, user_key_bytes);
    push_vulkan_command_key_range(command_key, operation.values,
                                  operation.values.offset,
                                  use_values ? value_bytes : 0);
    return {[inner = std::move(record_sort), stage_keys, stage_values,
             source_keys = operation.keys, source_values = operation.values,
             key_alloc, value_alloc, user_key_bytes,
             value_bytes](Device *op_device, CommandList *commands) {
              commands->memory_barrier();
              if (stage_keys)
                commands->buffer_copy(key_alloc.get_ptr(), source_keys,
                                      user_key_bytes);
              if (stage_values)
                commands->buffer_copy(value_alloc.get_ptr(), source_values,
                                      value_bytes);
              commands->memory_barrier();
              inner(op_device, commands);
              if (stage_keys)
                commands->buffer_copy(source_keys, key_alloc.get_ptr(),
                                      user_key_bytes);
              if (stage_values)
                commands->buffer_copy(source_values, value_alloc.get_ptr(),
                                      value_bytes);
              commands->memory_barrier();
            },
            std::move(command_key)};
  }
  return {std::move(record_sort), std::move(command_key)};
}

// Sparse triplet assembly sorts uint64 keys and float32 values by index.
constexpr bool kUseValues = true;
constexpr bool kUseIndexSort = true;
constexpr std::size_t kSortValueBytes = sizeof(float32);
constexpr std::size_t kSortKeyBytes = sizeof(uint64_t);
}  // namespace

namespace vulkan_primitive_detail {
bool sparse_sort_needs_growth(Program *program,
                              Device *device,
                              std::size_t capacity,
                              bool &use_radix8) {
  auto sort_cache_lease = get_cache(program, device);
  auto &sort_cache = *sort_cache_lease;
  use_radix8 = sort_cache.radix8_enabled;
  return sort_cache.has_workspace_allocs() &&
      sort_cache.needs_workspace_realloc(
          capacity, kUseValues, use_radix8, kSortValueBytes,
          kSortKeyBytes, kUseIndexSort);
}

std::size_t reserve_sparse_sort(Program *program,
                                Device *device,
                                std::size_t capacity,
                                bool use_radix8) {
  auto sort_cache_lease = get_cache(program, device);
  auto &sort_cache = *sort_cache_lease;
  sort_cache.ensure_workspace(capacity, kUseValues, use_radix8,
                              kSortValueBytes, kSortKeyBytes,
                              kUseIndexSort);
  return sort_cache.cached_bytes;
}
}  // namespace vulkan_primitive_detail

bool Program::vulkan_radix_sort_available() const {
  return supports_vulkan_primitive_workgroup(*this);
}

std::size_t Program::vulkan_radix_sort_u32_ndarray(Ndarray *keys,
                                                   Ndarray *values,
                                                   int key_type,
                                                   int value_type,
                                                   std::size_t key_offset,
                                                   std::size_t value_offset,
                                                   int begin_bit, int end_bit) {
  auto native_ndarray_submission_guard =
      acquire_runtime_resource_submission_guard();
  const bool cpu_profile_enabled = vulkan_sort_cpu_profile_enabled();
  VulkanSortCpuProfileSample front_profile;
  VulkanSortCpuProfileSample *front =
      cpu_profile_enabled ? &front_profile : nullptr;
  const double total_start = front ? profile_time_us() : 0.0;
  if (front) {
    front->sort_calls++;
  }
  TI_ERROR_IF(compile_config().arch != Arch::vulkan,
              "Vulkan native radix sort is only available on Vulkan.");
  TI_ERROR_IF(!keys, "Vulkan native radix sort received null keys ndarray.");
  TI_ERROR_IF(keys->shape.size() != 1,
              "Vulkan native radix sort expects a 1D ndarray.");
  const size_t key_size = vulkan_sort_key_type_size(key_type);
  TI_ERROR_IF(key_size == 0,
              "Vulkan native radix sort received an unsupported key type.");
  TI_ERROR_IF(keys->get_element_size() != key_size,
              "Vulkan native radix sort key dtype does not match the "
              "requested key type.");
  const bool use_values = values != nullptr;
  const size_t expected_value_size =
      use_values ? vulkan_scan_value_type_size(value_type) : sizeof(uint32_t);
  size_t value_size = expected_value_size;
  if (use_values) {
    TI_ERROR_IF(values->shape.size() != 1,
                "Vulkan native radix sort values must be a 1D ndarray.");
    TI_ERROR_IF(values->get_nelement() != keys->get_nelement(),
                "Vulkan native radix sort keys and values must have the same "
                "length.");
    TI_ERROR_IF(expected_value_size == 0,
                "Vulkan native radix sort received an unsupported value type.");
    value_size = values->get_element_size();
    TI_ERROR_IF(
        value_size == 0 || value_size % sizeof(uint32_t) != 0,
        "Vulkan native radix sort value payload must be 4-byte aligned.");
  }

  const size_t n = keys->get_nelement();
  if (n <= 1) {
    if (front) {
      front->total_call_us += profile_time_us() - total_start;
      g_vulkan_sort_cpu_profile.merge(front_profile);
    }
    return 0;
  }
  TI_ERROR_IF(n > static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
              "Vulkan native radix sort currently supports at most "
              "UINT32_MAX items.");

  Device *device = program_impl_->get_compute_device();
  TI_ERROR_IF(!device, "Vulkan native radix sort requires a compute device.");
  double start = front ? profile_time_us() : 0.0;
  auto cache_lease = get_cache(this, device);
  auto &cache = *cache_lease;
  if (front) {
    front->get_cache_us += profile_time_us() - start;
  }
  const bool profiler_scopes = profiler != nullptr;
  const SortOperation operation{
      keys->ndarray_alloc_.get_ptr(key_offset),
      values ? values->ndarray_alloc_.get_ptr(value_offset) : DevicePtr{},
      n,
      static_cast<NativeSortKeyType>(key_type),
      use_values ? value_size : 0,
      use_values ? expected_value_size : 0, {}, begin_bit, end_bit};
  auto recording = prepare_vulkan_sort_recording(this, device, cache, operation,
                                                 value_type, profiler_scopes,
                                                 cpu_profile_enabled, front);
  if (front)
    start = profile_time_us();
  const bool command_replay_profiler_disabled =
      profiler_scopes || cpu_profile_enabled;
  if (!cache.command_replay.submit_or_record(this, device, recording.key,
                                             command_replay_profiler_disabled,
                                             recording.record)) {
    program_impl_->enqueue_compute_op_lambda(recording.record, {});
  }
  if (front) {
    front->enqueue_us += profile_time_us() - start;
  }
  if (get_environ_config("TI_VULKAN_SORT_INTERNAL_SYNC", 0) != 0) {
    if (front) {
      start = profile_time_us();
    }
    synchronize();
    if (front) {
      front->internal_sync_calls++;
      front->internal_sync_us += profile_time_us() - start;
    }
  }
  if (front) {
    front->total_call_us += profile_time_us() - total_start;
    g_vulkan_sort_cpu_profile.merge(front_profile);
  }
  return cache.cached_bytes;
}

namespace gfx {
namespace {
class FixedVulkanSortWorkspace final : public NativeSortWorkspace {
 public:
  FixedVulkanSortWorkspace(Device &device, const SortWorkspaceDescription &d)
      : NativeSortWorkspace(Arch::vulkan, device, d) {
    if (d.size > 1)
      cache.ensure_device_only(&device);
  }
  std::size_t workspace_bytes() const override {
    return cache.allocated_bytes();
  }
  VulkanRadixSortCache cache;
};

class FixedVulkanSort final : public NativeOperation {
 public:
  FixedVulkanSort(Device &device, const SortOperation &operation)
      : device_(device), external_workspace_(bool(operation.workspace)) {
    workspace_ = operation.workspace
                     ? std::dynamic_pointer_cast<FixedVulkanSortWorkspace>(
                           operation.workspace)
                     : std::make_shared<FixedVulkanSortWorkspace>(
                           device, SortWorkspaceDescription::from(operation));
    if (!workspace_ || &workspace_->device() != &device ||
        !workspace_->matches(operation))
      throw std::invalid_argument(
          "Vulkan sort workspace does not match its operation");
    if (operation.size <= 1)
      return;
    operands_.push_back(operation.keys);
    if (operation.values != kDeviceNullPtr)
      operands_.push_back(operation.values);
    const auto value_type = operation.value_scalar_bytes == 8 ? 3 : 0;
    recording_ = prepare_vulkan_sort_recording(
        nullptr, &device_, workspace_->cache, operation, value_type, false,
        false, nullptr);
  }
  Arch arch() const override {
    return Arch::vulkan;
  }
  Device &device() const override {
    return device_;
  }
  std::size_t workspace_bytes() const override {
    return external_workspace_ ? 0 : workspace_->workspace_bytes();
  }
  void record_vulkan(Device *device, CommandList *commands) override {
    if (recording_.record)
      recording_.record(device, commands);
  }
  NativeVulkanRecordingRequirements vulkan_recording_requirements() const override {
    NativeVulkanRecordingRequirements requirements;
    requirements.buffers = operands_;
    return requirements;
  }

 private:
  Device &device_;
  bool external_workspace_;
  std::vector<DeviceAllocation> operands_;
  std::shared_ptr<FixedVulkanSortWorkspace> workspace_;
  VulkanSortRecording recording_;
};
}  // namespace

std::shared_ptr<NativeSortWorkspace> prepare_vulkan_sort_workspace(
    Device &device,
    const SortWorkspaceDescription &description) {
  if (!dynamic_cast<vulkan::VulkanDevice *>(&device))
    throw std::invalid_argument("Sort workspace requires a Vulkan device");
  return std::make_shared<FixedVulkanSortWorkspace>(device, description);
}

std::shared_ptr<NativeOperation> prepare_vulkan_sort_operation(
    Device &device,
    const SortOperation &operation) {
  if (operation.value_bytes &&
      operation.size > std::numeric_limits<std::uint32_t>::max() /
                           (operation.value_bytes / 4))
    throw std::invalid_argument(
        "Vulkan sort exceeds its uint32 payload index ABI");
  return std::make_shared<FixedVulkanSort>(device, operation);
}
}  // namespace gfx

std::size_t Program::vulkan_radix_sort_u32_dense_field(SNode *keys,
                                                       SNode *values,
                                                       int key_type,
                                                       int value_type,
                                                       std::size_t n) {
  TI_ERROR_IF(
      compile_config().arch != Arch::vulkan,
      "Vulkan native dense field radix sort is only available on Vulkan.");
  TI_ERROR_IF(!keys,
              "Vulkan native dense field radix sort received null keys field.");
  TI_ERROR_IF(n > static_cast<std::size_t>(std::numeric_limits<int>::max()),
              "Vulkan native dense field radix sort currently supports at most "
              "INT_MAX items.");
  const size_t key_size = vulkan_sort_key_type_size(key_type);
  DataType key_dtype = vulkan_sort_key_data_type(key_type);
  TI_ERROR_IF(key_size == 0 || static_cast<const Type *>(key_dtype) == nullptr,
              "Vulkan native dense field radix sort received an unsupported key type.");
  DevicePtr key_ptr = get_dense_field_device_ptr(keys);
  const size_t key_stride = get_dense_field_stride(keys, key_size);
  TI_ERROR_IF(key_stride != key_size,
              "Vulkan native dense field radix sort requires contiguous keys.");

  DeviceAllocation key_alloc{key_ptr.device, key_ptr.alloc_id};
  Ndarray key_view(key_alloc, key_dtype, {static_cast<int>(n)});

  if (!values) {
    return vulkan_radix_sort_u32_ndarray(&key_view, nullptr, key_type, 0,
                                         key_ptr.offset, 0);
  }

  const size_t value_size = vulkan_scan_value_type_size(value_type);
  DataType value_dtype = vulkan_sort_value_data_type(value_type);
  TI_ERROR_IF(value_size == 0 || static_cast<const Type *>(value_dtype) == nullptr,
              "Vulkan native dense field radix sort received an unsupported value type.");
  DevicePtr value_ptr = get_dense_field_device_ptr(values);
  const size_t value_stride = get_dense_field_stride(values, value_size);
  TI_ERROR_IF(value_stride != value_size,
              "Vulkan native dense field radix sort requires contiguous values.");
  DeviceAllocation value_alloc{value_ptr.device, value_ptr.alloc_id};
  Ndarray value_view(value_alloc, value_dtype, {static_cast<int>(n)});
  return vulkan_radix_sort_u32_ndarray(&key_view, &value_view, key_type,
                                       value_type, key_ptr.offset,
                                       value_ptr.offset);
}

void Program::vulkan_radix_sort_cpu_profile_clear() {
  g_vulkan_sort_cpu_profile.clear();
}

std::string Program::vulkan_radix_sort_cpu_profile_report() const {
  return g_vulkan_sort_cpu_profile.report_json();
}

}  // namespace taichi::lang

#endif  // TI_WITH_VULKAN
