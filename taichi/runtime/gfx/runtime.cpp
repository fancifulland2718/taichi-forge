#include "taichi/runtime/gfx/runtime.h"
#include "taichi/rhi/device.h"
#include "taichi/rhi/host_transfer.h"
#include "taichi/runtime/gfx/snode_tree_resources.h"
#include "taichi/runtime/gfx/descriptor_binding.h"
#include "taichi/runtime/gfx/cooperative_matrix.h"
#include "external/PicoSHA2/picosha2.h"
#include <random>
#ifdef _WIN32
#include <windows.h>
#endif
#include "taichi/program/program.h"
#include "taichi/common/filesystem.hpp"
#include "taichi/util/environ_config.h"
#include "taichi/system/profiler_annotation.h"
#include "taichi/runtime/control_encoding_cost.h"
#include "taichi/runtime/native_acceleration_structure.h"
#include "taichi/rhi/backend_error.h"
#include "taichi/rhi/reusable_stream_dependency.h"
#include "taichi/runtime/native_array_contract.h"
#include "taichi/runtime/native_kernel_result.h"
#ifdef TI_WITH_VULKAN
#include "taichi/rhi/vulkan/vulkan_device.h"
#include "taichi/rhi/vulkan/shader_specialization.h"
#include "taichi/runtime/gfx/vulkan_float_controls.h"
#endif

// FIXME: (penguinliong) Special offer for `run_codegen`. Find a new home for it
// in the future.
#include "taichi/codegen/spirv/spirv_codegen.h"
#include "taichi/codegen/spirv/spirv_ir_builder.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "fp16.h"

#define TI_RUNTIME_HOST
#include "taichi/program/context.h"
#undef TI_RUNTIME_HOST

namespace taichi::lang {
namespace gfx {

namespace {

void initialize_global_temporaries(CommandList &commands,
                                  const DeviceAllocation &buffer,
                                  uint32_t random_seed) {
  if (random_seed == 0) {
    // Keep the default full-buffer clear for GFX backends that do not support
    // subregion fills (DX11) or nonzero fill values (Metal).
    commands.buffer_fill(buffer.get_ptr(), kGtmpBufferSize, 0);
    return;
  }
  constexpr size_t counter_offset = spirv::kRandomCounterWord * sizeof(uint32_t);
  constexpr size_t tail_offset = counter_offset + sizeof(uint32_t);
  static_assert(tail_offset <= kGtmpBufferSize);
  // Disjoint fills avoid overlapping transfer writes. The seed belongs to
  // runtime state, not compiled shader code or its offline-cache identity.
  commands.buffer_fill(buffer.get_ptr(), counter_offset, 0);
  commands.buffer_fill(buffer.get_ptr(counter_offset), sizeof(uint32_t),
                       random_seed * 1048391u);
  commands.buffer_fill(buffer.get_ptr(tail_offset),
                       kGtmpBufferSize - tail_offset, 0);
}

int bound_block_size(const TaskAttributes &task, LaunchContextBuilder &ctx) {
  if (!task.model_block_size)
    return task.advisory_num_threads_per_group;
  const auto &size = *task.model_block_size;
  for (const auto &[offset, bytes] : ctx.mutable_argument_ranges)
    TI_ERROR_IF(
        size.reads(offset, bytes),
        "Model workgroup size depends on a mutable submission argument");
  auto width = size.evaluate(ctx.get_context().arg_buffer, ctx.arg_buffer_size);
  TI_ERROR_IF(!width || *width <= 0 ||
                  (*width % 32 != 0 && !bit::is_power_of_two(*width)),
              "Invalid model workgroup size");
  return *width;
}

int host_launch_groups(const TaskAttributes &task,
                       LaunchContextBuilder &ctx,
                       Device *device) {
  const int block = bound_block_size(task, ctx);
  const int baseline = static_cast<int>(
      (std::int64_t(task.advisory_total_num_threads) + block - 1) / block);
  if (!task.range_for_attribs)
    return baseline;
  const auto &range = *task.range_for_attribs;
  const int groups = range.launch_grid(baseline, block,
                                       ctx.get_context().arg_buffer,
                                       ctx.arg_buffer_size,
                                       &ctx.mutable_argument_ranges);
#ifdef TI_WITH_VULKAN
  // Every Vulkan device supports at least 65535 groups along X. Above that,
  // independent grid-stride iterations can share physical lanes: the shader
  // advances by the actual NumWorkgroups, not the advisory launch size.
  if (groups > 65535 && !task.one_to_one &&
      range.empty_group_elision == EmptyRangeGroupProof::independent_iterations) {
    if (auto *vk = dynamic_cast<vulkan::VulkanDevice *>(device)) {
      const auto &limits = vk->get_vk_physical_device_props().limits;
      return std::min<uint32_t>(groups, limits.maxComputeWorkGroupCount[0]);
    }
  }
#endif
  return groups;
}

std::atomic<uint64_t> graph_replay_slot_saturation_fallbacks{0};

constexpr std::size_t kStructuredPacketWords = 3;
constexpr std::size_t kStructuredObservationWords = 5;
constexpr std::size_t kStructuredChainedSinkWords = 3;
constexpr std::size_t kStructuredMaximumPackets = 64;
// One compact pass reuses a single dispatch table. Multi-pass and other
// strategies retain their independent controller/command expansion bounds.
constexpr std::size_t kSingleCompactMaximumPackets = 256;
constexpr std::size_t kStructuredMaximumEncodedActions = 4096;
constexpr std::size_t kStructuredChainedMaximumDispatches = 256;
constexpr std::size_t kStructuredChainedMaximumControlBytes = 64 * 1024;
constexpr std::size_t kNestedStructuredHeaderWords = 8;
constexpr std::size_t kNestedStructuredTraceWords = 6;
constexpr std::size_t kGraphReplayRetirementPollBudget = 8;

using StructuredScalarOffsets = std::array<uint32_t, 3>;

// Optional status must be absent from both declarations and the entry-point
// interface. Otherwise descriptor reflection can retain the unused binding,
// depending on optimization, while the recording correctly omits it.
std::vector<uint32_t> make_compact_controller_spirv(
    const DeviceCapabilityConfig &caps,
    const StructuredScalarOffsets &offsets,
    const std::vector<uint32_t> &group_counts,
    bool has_status,
    std::size_t control_word_offset = 0,
    bool observe = true) {
  has_status = has_status && observe;
  spirv::IRBuilder builder(Arch::vulkan, &caps);
  builder.init_header();
  const auto u32 = builder.u32_type();
  const auto predicate = builder.buffer_argument(u32, 0, 0, "predicate");
  const auto control = builder.buffer_argument(u32, 0, 1, "control");
  const auto status = has_status ? builder.buffer_argument(u32, 0, 2, "status")
                                 : spirv::Value{};
  const auto function = builder.new_function();
  builder.start_function(function);

  const auto zero = builder.uint_immediate_number(u32, 0);
  const auto one = builder.uint_immediate_number(u32, 1);
  const auto predicate_value = builder.load_variable(
      builder.struct_array_access(
          u32, predicate, builder.uint_immediate_number(u32, offsets[0])), u32);
  const auto active = builder.ne(predicate_value, zero);
  if (observe) {
    const auto active_increment = builder.select(active, one, zero);
    const auto observation_base = builder.uint_immediate_number(
        u32,
        control_word_offset + group_counts.size() * kStructuredPacketWords);
    const auto logical_count_ptr =
        builder.struct_array_access(u32, control, observation_base);
    const auto logical_count = builder.load_variable(logical_count_ptr, u32);
    if (has_status) {
      const auto initial_status_ptr = builder.struct_array_access(
          u32, control,
          builder.uint_immediate_number(
              u32, control_word_offset +
                       group_counts.size() * kStructuredPacketWords + 4));
      const auto initial_status =
          builder.load_variable(initial_status_ptr, u32);
      const auto status_value = builder.load_variable(
          builder.struct_array_access(
          u32, status, builder.uint_immediate_number(u32, offsets[2])), u32);
      builder.store_variable(initial_status_ptr,
                             builder.select(builder.eq(logical_count, zero),
                                            status_value, initial_status));
    }
    builder.store_variable(logical_count_ptr,
                           builder.add(logical_count, active_increment));
  }

  for (std::size_t i = 0; i < group_counts.size(); ++i) {
    const auto packet_base = builder.uint_immediate_number(
        u32, control_word_offset + i * kStructuredPacketWords);
    const auto group_count =
        builder.uint_immediate_number(u32, group_counts[i]);
    builder.store_variable(
        builder.struct_array_access(u32, control, packet_base),
        builder.select(active, group_count, zero));
    builder.store_variable(
        builder.struct_array_access(
            u32, control,
            builder.uint_immediate_number(
                u32, control_word_offset + i * kStructuredPacketWords + 1)),
        one);
    builder.store_variable(
        builder.struct_array_access(
            u32, control,
            builder.uint_immediate_number(
                u32, control_word_offset + i * kStructuredPacketWords + 2)),
        one);
  }

  builder.make_inst(spv::OpReturn);
  builder.make_inst(spv::OpFunctionEnd);
  std::vector<spirv::Value> interfaces;
  if (caps.get(DeviceCapability::spirv_version) > 0x10300) {
    interfaces = {predicate, control};
    if (has_status)
      interfaces.push_back(status);
  }
  builder.commit_kernel_function(function, "main", std::move(interfaces),
                                 {1, 1, 1});
  return builder.finalize();
}

std::vector<uint32_t> make_structured_terminal_spirv(
    const DeviceCapabilityConfig &caps,
    const StructuredScalarOffsets &offsets,
    std::size_t observation_word_offset,
    bool has_status) {
  spirv::IRBuilder builder(Arch::vulkan, &caps);
  builder.init_header();
  const auto u32 = builder.u32_type();
  const auto predicate = builder.buffer_argument(u32, 0, 0, "predicate");
  const auto counter = builder.buffer_argument(u32, 0, 1, "counter");
  const auto status = has_status ? builder.buffer_argument(u32, 0, 2, "status")
                                 : spirv::Value{};
  const auto control = builder.buffer_argument(u32, 0, 3, "control");
  const auto function = builder.new_function();
  builder.start_function(function);

  const auto zero = builder.uint_immediate_number(u32, 0);
  const auto observation_base = observation_word_offset;
  const auto load_scalar = [&](spirv::Value buffer, uint32_t index) {
    return builder.load_variable(
        builder.struct_array_access(
            u32, buffer, builder.uint_immediate_number(u32, index)), u32);
  };
  builder.store_variable(
      builder.struct_array_access(
          u32, control,
          builder.uint_immediate_number(u32, observation_base + 1)),
      load_scalar(predicate, offsets[0]));
  builder.store_variable(
      builder.struct_array_access(
          u32, control,
          builder.uint_immediate_number(u32, observation_base + 2)),
      load_scalar(counter, offsets[1]));
  builder.store_variable(
      builder.struct_array_access(
          u32, control,
          builder.uint_immediate_number(u32, observation_base + 3)),
      has_status ? load_scalar(status, offsets[2]) : zero);
  const auto logical_count = builder.load_variable(
      builder.struct_array_access(
          u32, control,
          builder.uint_immediate_number(u32, observation_base)),
      u32);
  const auto initial_status_ptr = builder.struct_array_access(
      u32, control,
      builder.uint_immediate_number(u32, observation_base + 4));
  const auto initial_status =
      builder.load_variable(initial_status_ptr, u32);
  const auto final_status = has_status ? load_scalar(status, offsets[2]) : zero;
  builder.store_variable(
      initial_status_ptr,
      builder.select(builder.eq(logical_count, zero), final_status,
                     initial_status));
  builder.make_inst(spv::OpReturn);
  builder.make_inst(spv::OpFunctionEnd);

  std::vector<spirv::Value> interfaces;
  if (caps.get(DeviceCapability::spirv_version) > 0x10300) {
    interfaces = {predicate, counter, control};
    if (has_status)
      interfaces.push_back(status);
  }
  builder.commit_kernel_function(function, "main", std::move(interfaces),
                                 {1, 1, 1});
  return builder.finalize();
}

std::vector<uint32_t> make_nested_outer_snapshot_spirv(
    const DeviceCapabilityConfig &caps,
    const StructuredScalarOffsets &offsets,
    std::size_t header_word_offset,
    bool has_status,
    bool terminal) {
  spirv::IRBuilder builder(Arch::vulkan, &caps);
  builder.init_header();
  const auto u32 = builder.u32_type();
  const auto predicate = builder.buffer_argument(u32, 0, 0, "predicate");
  const auto counter = builder.buffer_argument(u32, 0, 1, "counter");
  const auto status = has_status ? builder.buffer_argument(u32, 0, 2, "status")
                                 : spirv::Value{};
  const auto control = builder.buffer_argument(u32, 0, 3, "control");
  const auto function = builder.new_function();
  builder.start_function(function);

  const auto zero = builder.uint_immediate_number(u32, 0);
  const auto base = header_word_offset + (terminal ? 5 : 2);
  const auto load_scalar = [&](spirv::Value buffer, uint32_t index) {
    return builder.load_variable(
        builder.struct_array_access(
            u32, buffer, builder.uint_immediate_number(u32, index)), u32);
  };
  builder.store_variable(
      builder.struct_array_access(
          u32, control, builder.uint_immediate_number(u32, base)),
      load_scalar(predicate, offsets[0]));
  builder.store_variable(
      builder.struct_array_access(
          u32, control, builder.uint_immediate_number(u32, base + 1)),
      load_scalar(counter, offsets[1]));
  builder.store_variable(
      builder.struct_array_access(
          u32, control, builder.uint_immediate_number(u32, base + 2)),
      has_status ? load_scalar(status, offsets[2]) : zero);
  builder.make_inst(spv::OpReturn);
  builder.make_inst(spv::OpFunctionEnd);

  std::vector<spirv::Value> interfaces;
  if (caps.get(DeviceCapability::spirv_version) > 0x10300) {
    interfaces = {predicate, counter, control};
    if (has_status)
      interfaces.push_back(status);
  }
  builder.commit_kernel_function(function, "main", std::move(interfaces),
                                 {1, 1, 1});
  return builder.finalize();
}

std::vector<uint32_t> make_nested_inner_initial_spirv(
    const DeviceCapabilityConfig &caps,
    const StructuredScalarOffsets &offsets,
    std::size_t header_word_offset,
    std::size_t trace_word_offset,
    std::size_t trace_row_words,
    bool has_status,
    bool advance_outer) {
  spirv::IRBuilder builder(Arch::vulkan, &caps);
  builder.init_header();
  const auto u32 = builder.u32_type();
  const auto counter = builder.buffer_argument(u32, 0, 0, "counter");
  const auto status = has_status ? builder.buffer_argument(u32, 0, 1, "status")
                                 : spirv::Value{};
  const auto control = builder.buffer_argument(u32, 0, 2, "control");
  const auto function = builder.new_function();
  builder.start_function(function);

  const auto zero = builder.uint_immediate_number(u32, 0);
  const auto one = builder.uint_immediate_number(u32, 1);
  const auto logical_ptr = builder.struct_array_access(
      u32, control,
      builder.uint_immediate_number(u32, header_word_offset));
  const auto logical = builder.load_variable(logical_ptr, u32);
  if (advance_outer) {
    builder.store_variable(
        builder.struct_array_access(
            u32, control,
            builder.uint_immediate_number(u32, header_word_offset + 1)),
        logical);
    builder.store_variable(logical_ptr, builder.add(logical, one));
  }
  const auto row_index =
      advance_outer
          ? logical
          : builder.load_variable(
                builder.struct_array_access(
                    u32, control,
                    builder.uint_immediate_number(
                        u32, header_word_offset + 1)),
                u32);
  const auto row = builder.add(
      builder.uint_immediate_number(u32, trace_word_offset),
      builder.mul(row_index,
                  builder.uint_immediate_number(u32, trace_row_words)));
  const auto counter_value = builder.load_variable(
      builder.struct_array_access(
          u32, counter, builder.uint_immediate_number(u32, offsets[1])), u32);
  builder.store_variable(
      builder.struct_array_access(
          u32, control,
          builder.add(row, builder.uint_immediate_number(u32, 1))),
      counter_value);
  const auto status_value =
      has_status
          ? builder.load_variable(
                builder.struct_array_access(
          u32, status, builder.uint_immediate_number(u32, offsets[2])), u32)
          : zero;
  builder.store_variable(
      builder.struct_array_access(
          u32, control,
          builder.add(row, builder.uint_immediate_number(u32, 4))),
      status_value);
  builder.make_inst(spv::OpReturn);
  builder.make_inst(spv::OpFunctionEnd);

  std::vector<spirv::Value> interfaces;
  if (caps.get(DeviceCapability::spirv_version) > 0x10300) {
    interfaces = {counter, control};
    if (has_status)
      interfaces.push_back(status);
  }
  builder.commit_kernel_function(function, "main", std::move(interfaces),
                                 {1, 1, 1});
  return builder.finalize();
}

std::vector<uint32_t> make_nested_inner_terminal_spirv(
    const DeviceCapabilityConfig &caps,
    const StructuredScalarOffsets &offsets,
    std::size_t inner_observation_word_offset,
    std::size_t header_word_offset,
    std::size_t trace_word_offset,
    std::size_t trace_row_words,
    bool has_status) {
  spirv::IRBuilder builder(Arch::vulkan, &caps);
  builder.init_header();
  const auto u32 = builder.u32_type();
  const auto predicate = builder.buffer_argument(u32, 0, 0, "predicate");
  const auto counter = builder.buffer_argument(u32, 0, 1, "counter");
  const auto status = has_status ? builder.buffer_argument(u32, 0, 2, "status")
                                 : spirv::Value{};
  const auto control = builder.buffer_argument(u32, 0, 3, "control");
  const auto function = builder.new_function();
  builder.start_function(function);

  const auto zero = builder.uint_immediate_number(u32, 0);
  const auto row_index = builder.load_variable(
      builder.struct_array_access(
          u32, control,
          builder.uint_immediate_number(u32, header_word_offset + 1)),
      u32);
  const auto row = builder.add(
      builder.uint_immediate_number(u32, trace_word_offset),
      builder.mul(row_index,
                  builder.uint_immediate_number(u32, trace_row_words)));
  const auto inner_logical = builder.load_variable(
      builder.struct_array_access(
          u32, control,
          builder.uint_immediate_number(
              u32, inner_observation_word_offset)),
      u32);
  builder.store_variable(builder.struct_array_access(u32, control, row),
                         inner_logical);
  const auto load_scalar = [&](spirv::Value buffer, uint32_t index) {
    return builder.load_variable(
        builder.struct_array_access(
            u32, buffer, builder.uint_immediate_number(u32, index)), u32);
  };
  builder.store_variable(
      builder.struct_array_access(
          u32, control,
          builder.add(row, builder.uint_immediate_number(u32, 2))),
      load_scalar(counter, offsets[1]));
  builder.store_variable(
      builder.struct_array_access(
          u32, control,
          builder.add(row, builder.uint_immediate_number(u32, 3))),
      load_scalar(predicate, offsets[0]));
  builder.store_variable(
      builder.struct_array_access(
          u32, control,
          builder.add(row, builder.uint_immediate_number(u32, 5))),
      has_status ? load_scalar(status, offsets[2]) : zero);
  builder.make_inst(spv::OpReturn);
  builder.make_inst(spv::OpFunctionEnd);

  std::vector<spirv::Value> interfaces;
  if (caps.get(DeviceCapability::spirv_version) > 0x10300) {
    interfaces = {predicate, counter, control};
    if (has_status)
      interfaces.push_back(status);
  }
  builder.commit_kernel_function(function, "main", std::move(interfaces),
                                 {1, 1, 1});
  return builder.finalize();
}

std::vector<uint32_t> make_chained_controller_spirv(
    const DeviceCapabilityConfig &caps,
    const StructuredScalarOffsets &offsets,
    const std::vector<uint32_t> &group_counts,
    std::uint32_t max_iterations,
    bool has_status) {
  spirv::IRBuilder builder(Arch::vulkan, &caps);
  builder.init_header();
  const auto u32 = builder.u32_type();
  const auto predicate = builder.buffer_argument(u32, 0, 0, "predicate");
  const auto control = builder.buffer_argument(u32, 0, 1, "control");
  const auto status = has_status ? builder.buffer_argument(u32, 0, 2, "status")
                                 : spirv::Value{};
  const auto function = builder.new_function();
  builder.start_function(function);

  const auto zero = builder.uint_immediate_number(u32, 0);
  const auto one = builder.uint_immediate_number(u32, 1);
  const auto segment_words = builder.uint_immediate_number(
      u32, (group_counts.size() + 1) * kStructuredPacketWords);
  const auto observation_base = builder.uint_immediate_number(
      u32, max_iterations * (group_counts.size() + 1) *
               kStructuredPacketWords);
  const auto logical_count_ptr =
      builder.struct_array_access(u32, control, observation_base);
  const auto logical_count = builder.load_variable(logical_count_ptr, u32);
  const auto predicate_value = builder.load_variable(
      builder.struct_array_access(
          u32, predicate, builder.uint_immediate_number(u32, offsets[0])), u32);
  const auto active = builder.ne(predicate_value, zero);
  const auto active_increment = builder.select(active, one, zero);

  if (has_status) {
    const auto initial_status_ptr = builder.struct_array_access(
        u32, control,
        builder.add(observation_base,
                    builder.uint_immediate_number(u32, 4)));
    const auto initial_status =
        builder.load_variable(initial_status_ptr, u32);
    const auto status_value = builder.load_variable(
        builder.struct_array_access(
          u32, status, builder.uint_immediate_number(u32, offsets[2])), u32);
    builder.store_variable(
        initial_status_ptr,
        builder.select(builder.eq(logical_count, zero), status_value,
                       initial_status));
  }
  builder.store_variable(logical_count_ptr,
                         builder.add(logical_count, active_increment));

  const auto segment_base = builder.mul(logical_count, segment_words);
  for (std::size_t i = 0; i < group_counts.size(); ++i) {
    const auto packet_base = builder.add(
        segment_base,
        builder.uint_immediate_number(
            u32, (i + 1) * kStructuredPacketWords));
    const auto group_count =
        builder.uint_immediate_number(u32, group_counts[i]);
    builder.store_variable(
        builder.struct_array_access(u32, control, packet_base),
        builder.select(active, group_count, zero));
    builder.store_variable(
        builder.struct_array_access(
            u32, control,
            builder.add(packet_base, builder.uint_immediate_number(u32, 1))),
        one);
    builder.store_variable(
        builder.struct_array_access(
            u32, control,
            builder.add(packet_base, builder.uint_immediate_number(u32, 2))),
        one);
  }

  const auto next_iteration = builder.add(logical_count, one);
  const auto next_segment = builder.mul(next_iteration, segment_words);
  const auto has_next = builder.lt(
      next_iteration, builder.uint_immediate_number(u32, max_iterations));
  const auto next_enabled =
      builder.select(active, builder.select(has_next, one, zero), zero);
  const auto sink_packet = builder.add(
      observation_base,
      builder.uint_immediate_number(u32, kStructuredObservationWords));
  const auto next_packet =
      builder.select(has_next, next_segment, sink_packet);
  builder.store_variable(
      builder.struct_array_access(u32, control, next_packet), next_enabled);
  builder.store_variable(
      builder.struct_array_access(
          u32, control,
          builder.add(next_packet, builder.uint_immediate_number(u32, 1))),
      one);
  builder.store_variable(
      builder.struct_array_access(
          u32, control,
          builder.add(next_packet, builder.uint_immediate_number(u32, 2))),
      one);

  builder.make_inst(spv::OpReturn);
  builder.make_inst(spv::OpFunctionEnd);
  std::vector<spirv::Value> interfaces;
  if (caps.get(DeviceCapability::spirv_version) > 0x10300) {
    interfaces = {predicate, control};
    if (has_status)
      interfaces.push_back(status);
  }
  builder.commit_kernel_function(function, "main", std::move(interfaces),
                                 {1, 1, 1});
  return builder.finalize();
}

std::vector<uint32_t> make_conditional_controller_spirv(
    const DeviceCapabilityConfig &caps,
    const StructuredScalarOffsets &offsets,
    std::uint32_t max_iterations,
    bool has_status) {
  spirv::IRBuilder builder(Arch::vulkan, &caps);
  builder.init_header();
  const auto u32 = builder.u32_type();
  const auto predicate = builder.buffer_argument(u32, 0, 0, "predicate");
  const auto control = builder.buffer_argument(u32, 0, 1, "control");
  const auto status = has_status ? builder.buffer_argument(u32, 0, 2, "status")
                                 : spirv::Value{};
  const auto function = builder.new_function();
  builder.start_function(function);

  const auto zero = builder.uint_immediate_number(u32, 0);
  const auto one = builder.uint_immediate_number(u32, 1);
  const auto observation_base =
      builder.uint_immediate_number(u32, max_iterations);
  const auto logical_count_ptr =
      builder.struct_array_access(u32, control, observation_base);
  const auto logical_count = builder.load_variable(logical_count_ptr, u32);
  const auto predicate_value = builder.load_variable(
      builder.struct_array_access(
          u32, predicate, builder.uint_immediate_number(u32, offsets[0])), u32);
  const auto active = builder.ne(predicate_value, zero);
  const auto sink_index = builder.uint_immediate_number(
      u32, max_iterations + kStructuredObservationWords);
  const auto stable_index =
      builder.select(active, logical_count, sink_index);
  builder.store_variable(
      builder.struct_array_access(u32, control, stable_index),
      predicate_value);

  if (has_status) {
    const auto initial_status_ptr = builder.struct_array_access(
        u32, control,
        builder.add(observation_base,
                    builder.uint_immediate_number(u32, 4)));
    const auto initial_status =
        builder.load_variable(initial_status_ptr, u32);
    const auto status_value = builder.load_variable(
        builder.struct_array_access(
          u32, status, builder.uint_immediate_number(u32, offsets[2])), u32);
    builder.store_variable(
        initial_status_ptr,
        builder.select(builder.eq(logical_count, zero), status_value,
                       initial_status));
  }
  builder.store_variable(
      logical_count_ptr,
      builder.add(logical_count, builder.select(active, one, zero)));

  builder.make_inst(spv::OpReturn);
  builder.make_inst(spv::OpFunctionEnd);
  std::vector<spirv::Value> interfaces;
  if (caps.get(DeviceCapability::spirv_version) > 0x10300) {
    interfaces = {predicate, control};
    if (has_status)
      interfaces.push_back(status);
  }
  builder.commit_kernel_function(function, "main", std::move(interfaces),
                                 {1, 1, 1});
  return builder.finalize();
}

std::vector<uint32_t> make_coarse_conditional_gate_spirv(
    const DeviceCapabilityConfig &caps,
    const StructuredScalarOffsets &offsets,
    std::uint32_t stable_predicate_index) {
  spirv::IRBuilder builder(Arch::vulkan, &caps);
  builder.init_header();
  const auto u32 = builder.u32_type();
  const auto predicate = builder.buffer_argument(u32, 0, 0, "predicate");
  const auto control = builder.buffer_argument(u32, 0, 1, "control");
  const auto function = builder.new_function();
  builder.start_function(function);

  const auto zero = builder.uint_immediate_number(u32, 0);
  const auto predicate_value = builder.load_variable(
      builder.struct_array_access(
          u32, predicate, builder.uint_immediate_number(u32, offsets[0])), u32);
  builder.store_variable(
      builder.struct_array_access(
          u32, control,
          builder.uint_immediate_number(u32, stable_predicate_index)),
      predicate_value);
  builder.make_inst(spv::OpReturn);
  builder.make_inst(spv::OpFunctionEnd);

  std::vector<spirv::Value> interfaces;
  if (caps.get(DeviceCapability::spirv_version) > 0x10300) {
    interfaces = {predicate, control};
  }
  builder.commit_kernel_function(function, "main", std::move(interfaces),
                                 {1, 1, 1});
  return builder.finalize();
}

std::unique_ptr<Pipeline> create_structured_pipeline(
    Device *device,
    const std::vector<uint32_t> &spirv,
    const char *name) {
  PipelineSourceDesc source{PipelineSourceType::spirv_binary, spirv.data(),
                            spirv.size() * sizeof(uint32_t),
                            PipelineStageType::compute};
  return create_compute_pipeline_checked(*device, source, name);
}

// Add the public kernel name only on failure. The backend pipeline name can
// be a content hash shared by several exported entries.
UPipeline create_task_pipeline(Device &device,
                               const std::vector<uint32_t> &code,
                               const TaichiKernelAttributes &kernel,
                               size_t task_index,
                               PipelineCache *cache) {
  const auto &task_name = kernel.tasks_attribs[task_index].name;
  const auto describe = [&](const char *reason) {
    return fmt::format("kernel '{}', task {} ('{}'): {}", kernel.name,
                       task_index, task_name, reason);
  };
  try {
    PipelineSourceDesc source{PipelineSourceType::spirv_binary, code.data(),
                              code.size() * sizeof(uint32_t)};
#ifdef TI_WITH_VULKAN
    std::vector<uint32_t> adjusted;
    if (auto *vk = dynamic_cast<vulkan::VulkanDevice *>(&device)) {
      adjusted = preserve_inspected_floats(*vk, code);
      if (!adjusted.empty()) {
        source.data = adjusted.data();
        source.size = adjusted.size() * sizeof(uint32_t);
      }
    }
#endif
    return create_compute_pipeline_checked(device, source, task_name, cache);
  } catch (const BackendRuntimeError &error) {
    throw BackendRuntimeError(error.backend(), error.backend_code(),
                              error.operation(), describe(error.what()));
  } catch (const std::invalid_argument &error) {
    // Reflection can reject a layout before the backend creates a pipeline.
    throw std::invalid_argument(describe(error.what()));
  } catch (const std::runtime_error &error) {
    throw std::runtime_error(describe(error.what()));
  }
}

void bind_descriptor_array(ShaderResourceSet *bindings,
                           int slot,
                           const storage::ResolvedDenseBinding &binding,
                           bool supports_byte_bias) {
  const auto slice = describe_descriptor_buffer_slice(
      binding.allocation.device->get_storage_buffer_binding_limits(),
      binding.byte_offset, binding.byte_size, supports_byte_bias);
  if (!slice.size) {
    bindings->rw_buffer(slot, binding.allocation);
  } else {
    bindings->rw_buffer(slot, binding.allocation.get_ptr(slice.offset),
                        slice.size);
  }
}

struct HostArrayTransfer {
  void *host;
  size_t bytes;
  DeviceAllocation allocation;
  uint32_t access;
};

class HostDeviceContextBlitter {
 public:
  HostDeviceContextBlitter(const KernelContextAttributes *ctx_attribs,
                           const std::vector<CompiledTaichiKernel::RuntimeArrayArg>
                               *runtime_array_args,
                           LaunchContextBuilder &host_ctx,
                           Device *device,
                           DeviceAllocation *device_args_buffer,
                           DeviceAllocation *device_ret_buffer)
      : ctx_attribs_(ctx_attribs),
        runtime_array_args_(runtime_array_args),
        host_ctx_(host_ctx),
        device_args_buffer_(device_args_buffer),
        device_ret_buffer_(device_ret_buffer),
        device_(device) {
  }

  void host_to_device(
      const std::unordered_map<std::vector<int>,
                               DeviceAllocation,
                               hashing::Hasher<std::vector<int>>> &ext_arrays) {
    if (!ctx_attribs_->has_args()) {
      return;
    }

    for (const auto &array_arg : *runtime_array_args_) {
      const auto &indices = array_arg.indices;
      const auto alloc_type = host_ctx_.device_allocation_type[indices];
      // Substitute in the device address.

      if ((alloc_type == LaunchContextBuilder::DevAllocType::kNone ||
           alloc_type == LaunchContextBuilder::DevAllocType::kNdarray ||
           alloc_type == LaunchContextBuilder::DevAllocType::kDenseStorage) &&
          ctx_attribs_->args_type()->get_layout() == "1b") {
        uint64_t addr =
            device_->get_memory_physical_pointer(ext_arrays.at(indices));
        if (alloc_type ==
            LaunchContextBuilder::DevAllocType::kDenseStorage) {
          addr += host_ctx_.get_resolved_dense_storage(indices).byte_offset;
        }
        uint64_t grad_addr = 0;
        if (alloc_type == LaunchContextBuilder::DevAllocType::kDenseStorage) {
          if (const auto *gradient =
                  host_ctx_.get_resolved_dense_storage_gradient(indices))
            grad_addr =
                device_->get_memory_physical_pointer(gradient->allocation) +
                gradient->byte_offset;
        } else if (alloc_type ==
                       LaunchContextBuilder::DevAllocType::kNdarray &&
                   host_ctx_.array_ptrs[array_arg.grad_ptr_indices] !=
                       nullptr) {
          auto grad_alloc =
              *(DeviceAllocation *)(
                  host_ctx_.array_ptrs[array_arg.grad_ptr_indices]);
          grad_addr = device_->get_memory_physical_pointer(grad_alloc);
        } else if (alloc_type == LaunchContextBuilder::DevAllocType::kNone &&
                   array_arg.grad_access != 0) {
          grad_addr = device_->get_memory_physical_pointer(
              ext_arrays.at(array_arg.grad_ptr_indices));
        }
        host_ctx_.set_ndarray_ptrs(indices, addr, grad_addr);
      } else if (ctx_attribs_->descriptor_array_offsets &&
                 (alloc_type == LaunchContextBuilder::DevAllocType::kNone ||
                  alloc_type ==
                      LaunchContextBuilder::DevAllocType::kNdarray ||
                  alloc_type ==
                      LaunchContextBuilder::DevAllocType::kDenseStorage)) {
        const auto limits = device_->get_storage_buffer_binding_limits();
        auto byte_bias = [&](const std::vector<int> &member) {
          return descriptor_array_byte_bias(
              limits, host_ctx_.find_resolved_dense_storage_buffer(member));
        };
        host_ctx_.set_struct_arg_impl<uint32_t>(
            array_arg.data_ptr_indices,
            byte_bias(array_arg.data_ptr_indices));
        const auto *array_type = ctx_attribs_->args_type()
                                     ->get_element_type(indices)
                                     ->as<lang::StructType>();
        if (array_type->elements().size() >
            TypeFactory::GRAD_PTR_POS_IN_NDARRAY)
          host_ctx_.set_struct_arg_impl<uint32_t>(
              array_arg.grad_ptr_indices,
              byte_bias(array_arg.grad_ptr_indices));
      }
    }

    // Validate/resolve all arguments before mapping the pooled upload buffer.
    // A rejected descriptor range must not leave that buffer mapped.
    void *device_base{nullptr};
    TI_ASSERT(device_->map(*device_args_buffer_, &device_base) ==
              RhiResult::success);
    std::memcpy(device_base, host_ctx_.get_context().arg_buffer,
                ctx_attribs_->args_bytes());

    device_->unmap(*device_args_buffer_);
  }

  template <typename Submit>
  bool device_to_host(CommandList *cmdlist,
                      const std::vector<HostArrayTransfer> &transfers,
                      Submit &&submit) {
    if (ctx_attribs_->empty()) {
      return false;
    }

    const bool read_returns =
        ctx_attribs_->has_rets() && host_ctx_.return_values_requested();
    bool require_sync = read_returns;
    std::vector<DevicePtr> readback_dev_ptrs;
    std::vector<void *> readback_host_ptrs;
    std::vector<size_t> readback_sizes;

    for (const auto &transfer : transfers) {
      if (transfer.bytes &&
          (transfer.access & uint32_t(irpass::ExternalPtrAccess::WRITE))) {
        readback_dev_ptrs.push_back(transfer.allocation.get_ptr(0));
        readback_host_ptrs.push_back(transfer.host);
        readback_sizes.push_back(transfer.bytes);
        require_sync = true;
      }
    }

    if (require_sync) {
      if (readback_sizes.size()) {
        StreamSemaphore command_complete_sema = submit(cmdlist);

        device_->wait_idle();

        // In this case `readback_data` syncs
        readback_data(*device_, readback_dev_ptrs.data(),
                      readback_host_ptrs.data(), readback_sizes.data(),
                      int(readback_sizes.size()), {command_complete_sema})
            .check("Copying GFX kernel external array results to the host");
      } else {
        submit(cmdlist);
        device_->get_compute_stream()->command_sync();
      }

      if (!read_returns) {
        return true;
      }
    } else {
      return false;
    }

    void *device_base{nullptr};
    TI_ASSERT(device_->map(*device_ret_buffer_, &device_base) ==
              RhiResult::success);

    void *ctx_result_buffer = host_ctx_.get_context().result_buffer;
    std::memcpy(ctx_result_buffer, device_base, ctx_attribs_->rets_bytes());

    device_->unmap(*device_ret_buffer_);

    return true;
  }

  static std::unique_ptr<HostDeviceContextBlitter> maybe_make(
      const KernelContextAttributes *ctx_attribs,
      const std::vector<CompiledTaichiKernel::RuntimeArrayArg>
          *runtime_array_args,
      LaunchContextBuilder &host_ctx,
      Device *device,
      DeviceAllocation *device_args_buffer,
      DeviceAllocation *device_ret_buffer) {
    if (ctx_attribs->empty()) {
      return nullptr;
    }
    return std::make_unique<HostDeviceContextBlitter>(
        ctx_attribs, runtime_array_args, host_ctx, device, device_args_buffer,
        device_ret_buffer);
  }

 private:
  const KernelContextAttributes *const ctx_attribs_;
  const std::vector<CompiledTaichiKernel::RuntimeArrayArg>
      *const runtime_array_args_;
  LaunchContextBuilder &host_ctx_;
  DeviceAllocation *const device_args_buffer_;
  DeviceAllocation *const device_ret_buffer_;
  Device *const device_;
};

uint64_t graph_allocation_generation(DeviceAllocation alloc) {
  return 0;
}

void push_graph_allocation_key(std::vector<uint64_t> &key,
                               DeviceAllocation alloc,
                               uint64_t offset = 0,
                               uint64_t bytes = 0) {
  key.push_back(reinterpret_cast<uint64_t>(alloc.device));
  key.push_back(alloc.alloc_id);
  key.push_back(graph_allocation_generation(alloc));
  key.push_back(offset);
  key.push_back(bytes);
}

void push_graph_allocation_structure_key(std::vector<uint64_t> &key,
                                         DeviceAllocation alloc,
                                         uint64_t ordinal,
                                         uint64_t offset,
                                         uint64_t bytes) {
  key.push_back(reinterpret_cast<uint64_t>(alloc.device));
  key.push_back(ordinal);
  key.push_back(offset);
  key.push_back(bytes);
}

}  // namespace

uint64_t get_graph_replay_slot_saturation_fallbacks() {
  return graph_replay_slot_saturation_fallbacks.load(
      std::memory_order_relaxed);
}

class GraphReplayRegistry {
 public:
  explicit GraphReplayRegistry(GfxRuntime *runtime)
      : mutex_(runtime->host_api_mutex_owner_), runtime_(runtime) {
  }

  void retire(uint64_t token) {
    std::lock_guard<std::recursive_mutex> lock(*mutex_);
    if (runtime_ != nullptr) {
      runtime_->retire_graph_replay(token);
    }
  }

  void close() {
    std::lock_guard<std::recursive_mutex> lock(*mutex_);
    runtime_ = nullptr;
  }

  GraphReplayStats debug_stats(uint64_t replay_key) {
    std::lock_guard<std::recursive_mutex> lock(*mutex_);
    if (runtime_ == nullptr) {
      return {};
    }
    return runtime_->debug_graph_replay_stats(replay_key);
  }

  GraphReplayStats snapshot_stats(uint64_t replay_key) {
    std::lock_guard<std::recursive_mutex> lock(*mutex_);
    if (runtime_ == nullptr) {
      return {};
    }
    return runtime_->snapshot_graph_replay_stats(replay_key);
  }

  void launch_prepared(uint64_t replay_key) {
    std::lock_guard<std::recursive_mutex> lock(*mutex_);
    TI_ERROR_IF(runtime_ == nullptr, "Prepared Vulkan Graph belongs to a closed runtime");
    runtime_->launch_prepared_graph(replay_key);
  }

  void return_ray_access(const RuntimeCompletion &prefix,
                         const std::shared_ptr<RuntimeFaultDomain> &owner) {
    std::lock_guard<std::recursive_mutex> lock(*mutex_);
    TI_ERROR_IF(!runtime_, "AS loan belongs to a closed runtime");
    runtime_->restore_shared_ray_access(prefix, owner);
  }

  void return_sparse_access(const RuntimeCompletion &prefix,
                            const std::shared_ptr<RuntimeFaultDomain> &owner,
                            const std::vector<int> &trees) {
    std::lock_guard<std::recursive_mutex> lock(*mutex_);
    TI_ERROR_IF(!runtime_, "SNode loan belongs to a closed runtime");
    runtime_->restore_shared_sparse_access(prefix, owner, trees);
  }

 private:
  std::shared_ptr<std::recursive_mutex> mutex_;
  GfxRuntime *runtime_{nullptr};
};

GraphReplayRegistration::GraphReplayRegistration(
    std::shared_ptr<GraphReplayRegistry> registry,
    uint64_t replay_key)
    : registry_(std::move(registry)), replay_key_(replay_key) {
  TI_ASSERT(registry_ != nullptr);
  TI_ASSERT(replay_key_ != 0);
}

GraphReplayRegistration::~GraphReplayRegistration() {
  if (registry_ != nullptr) {
    registry_->retire(replay_key_);
  }
}

GraphReplayStats GraphReplayRegistration::debug_stats() const {
  if (registry_ == nullptr) {
    return {};
  }
  return registry_->debug_stats(replay_key_);
}

GraphReplayStats GraphReplayRegistration::snapshot_stats() const {
  if (registry_ == nullptr) {
    return {};
  }
  return registry_->snapshot_stats(replay_key_);
}

void GraphReplayRegistration::launch_prepared() const {
  registry_->launch_prepared(replay_key_);
}

// Only immutable host data crosses a completed submission's lifetime. A
// retired instance must not discard an already observed overflow, nor retain
// a device allocation merely to report it at the ordinary sync boundary.
class SparseDiagnosticCollector {
 public:
  struct Record {
    std::array<uint32_t, 6> words{};
    std::shared_ptr<const SparseDiagnosticTreeMap> trees;
  };
  void publish(Record record) {
    if (!record.words[0])
      return;
    std::lock_guard<std::mutex> lock(mutex_);
    if (!first_.words[0])
      first_ = std::move(record);
  }
  Record read() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return first_;
  }

 private:
  mutable std::mutex mutex_;
  Record first_;
};

constexpr size_t kHashOverflowBufferSize = 6 * sizeof(uint32_t);
constexpr size_t kListGenBufferSize = 32 << 20;
constexpr size_t kListGenMinBufferSize = sizeof(uint32_t);
constexpr size_t kListGenAutoSlackEntries = 1024;
constexpr size_t kListGenBufferAlignment = 4096;

size_t align_up_to(size_t value, size_t alignment) {
  return ((value + alignment - 1) / alignment) * alignment;
}

// Info for launching a compiled Taichi kernel, which consists of a series of
// Unified Device API pipelines.

CompiledTaichiKernel::CompiledTaichiKernel(const Params &ti_params)
    : ti_kernel_attribs_(*ti_params.ti_kernel_attribs),
      device_(ti_params.device),
      required_listgen_capacity_entries_(ti_params.bound_listgen_entries),
      sparse_task_resources_(ti_params.sparse_task_resources),
      sparse_tree_uses_(ti_params.sparse_tree_uses),
      sparse_tree_permit_(ti_params.sparse_tree_permit),
      diagnostic_trees_(ti_params.diagnostic_trees),
      backend_cache_(ti_params.backend_cache) {
  if (ti_params.shared_code) {
    auto source = ti_params.shared_code->ti_kernel_attribs_;
    auto target = ti_kernel_attribs_;
    source.name.clear();
    target.name.clear();
    TI_ERROR_IF(device_ != ti_params.shared_code->device_ ||
                    liong::json::print(liong::json::serialize(source)) !=
                        liong::json::print(liong::json::serialize(target)),
                "GFX resource view differs from its compiled code contract");
    pipelines_ = ti_params.shared_code->pipelines_;
    model_pipelines_ = ti_params.shared_code->model_pipelines_;
  }
  TI_ASSERT(sparse_task_resources_.empty() || sparse_task_resources_.size() ==
            ti_kernel_attribs_.tasks_attribs.size());
  input_buffers_[BufferType::GlobalTmps] = ti_params.global_tmps_buffer;
  input_buffers_[BufferType::HashOverflow] = ti_params.hash_overflow_buffer;
  input_buffers_[BufferType::ListGen] = ti_params.listgen_buffer;

  for (const auto &[root, allocation] : ti_params.root_buffers) {
    BufferInfo buffer = {BufferType::Root, root};
    input_buffers_[buffer] = allocation;
  }
#if defined(TI_WITH_VULKAN_POINTER)
  // B-3.b (2026-05): 注册独立 NodeAllocatorPool buffer。key 中 root_id[0] = sid。
  // OFF 默认该 vector 为空，与历史 input_buffers_ 内容字节等价。
  for (const auto &[sid, alloc] : ti_params.node_allocator_pool_buffers) {
    BufferInfo buffer = {BufferType::NodeAllocatorPool, sid};
    input_buffers_[buffer] = alloc;
  }
  // C-2.5 (2026-05): 注册 chunked allocator 的全部 chunk DeviceAllocation
  // 列表。dispatch 时按 BufferBind.chunk_count > 0 用 rw_buffer_array(N)
  // 把 N 个 buffer 一并 bind 到单个 descriptor array binding。
  for (const auto &[sid, allocs] : ti_params.node_allocator_chunk_arrays) {
    BufferInfo buffer = {BufferType::NodeAllocatorPool, sid};
    chunk_arrays_[buffer] = allocs;
  }
#endif

  const auto arg_sz = ti_kernel_attribs_.ctx_attribs.args_bytes();
  const auto ret_sz = ti_kernel_attribs_.ctx_attribs.rets_bytes();

  args_buffer_size_ = arg_sz;
  ret_buffer_size_ = ret_sz;

  const auto &ctx_attribs = ti_kernel_attribs_.ctx_attribs;
  for (const auto &kv : ctx_attribs.args()) {
    const auto &indices = kv.first;
    const auto &arg = kv.second;
    if (!arg.is_array) {
      continue;
    }
    RuntimeArrayArg array_arg;
    array_arg.indices = indices;
    array_arg.data_ptr_indices = indices;
    array_arg.data_ptr_indices.push_back(TypeFactory::DATA_PTR_POS_IN_NDARRAY);
    array_arg.grad_ptr_indices = indices;
    array_arg.grad_ptr_indices.push_back(TypeFactory::GRAD_PTR_POS_IN_NDARRAY);
    for (const auto &access : ctx_attribs.arr_access) {
      if (access.first == indices) {
        array_arg.access = uint32_t(access.second);
        break;
      }
    }
    for (const auto &access : ctx_attribs.grad_arr_access) {
      if (access.first == indices) {
        array_arg.grad_access = uint32_t(access.second);
        break;
      }
    }
    runtime_array_args_.push_back(std::move(array_arg));
  }

  for (const auto &kv : ctx_attribs.argpack_types()) {
    runtime_argpack_args_.push_back(kv.first);
  }

  const auto &task_attribs = ti_kernel_attribs_.tasks_attribs;
  TI_ASSERT(ti_params.spirv_bins != nullptr);
  const auto &spirv_bins = *ti_params.spirv_bins;
  TI_ASSERT(task_attribs.size() == spirv_bins.size());
  cached_resource_sets_.resize(task_attribs.size());
  buffer_binding_plans_.resize(task_attribs.size());
  task_uses_listgen_buffer_.resize(task_attribs.size(), false);

  for (int i = 0; i < task_attribs.size(); ++i) {
    validate_cooperative_matrix_device(
        ti_params.device, task_attribs[i], spirv_bins[i]);
    if (task_attribs[i].task_type == OffloadedTaskType::listgen) {
      required_listgen_capacity_entries_ = std::max(
          required_listgen_capacity_entries_,
          static_cast<size_t>(
              std::max(task_attribs[i].advisory_total_num_threads, 0)));
    }
    auto &binding_plans = buffer_binding_plans_[i];
    binding_plans.reserve(task_attribs[i].buffer_binds.size());
    for (const auto &bind : task_attribs[i].buffer_binds) {
      if (bind.buffer.type == BufferType::ListGen) {
        task_uses_listgen_buffer_[i] = true;
      }
      BufferBindingPlan plan;
      plan.buffer = bind.buffer;
      plan.binding = bind.binding;
      plan.chunk_count = bind.chunk_count;
      if (bind.binding < 0) {
        plan.kind = BufferBindingKind::Skip;
      } else if (bind.buffer.type == BufferType::ExtArr) {
        plan.kind = BufferBindingKind::ExtArrRw;
      } else if (bind.buffer.type == BufferType::Args) {
        plan.kind = BufferBindingKind::Args;
      } else if (bind.buffer.type == BufferType::ArgPack) {
        plan.kind = BufferBindingKind::ArgPack;
      } else if (bind.buffer.type == BufferType::Rets) {
        plan.kind = BufferBindingKind::RetsRw;
      } else if (bind.buffer.type == BufferType::ListGen) {
        plan.kind = BufferBindingKind::StaticLookupRw;
      } else {
        if (bind.buffer.type == BufferType::NodeAllocatorPool &&
            bind.chunk_count > 0u) {
          auto chunk_it = chunk_arrays_.find(bind.buffer);
          if (chunk_it != chunk_arrays_.end()) {
            plan.kind = BufferBindingKind::ChunkedRwArray;
            plan.chunk_array = &chunk_it->second;
            binding_plans.push_back(plan);
            continue;
          }
        }
        plan.kind = BufferBindingKind::StaticRw;
        auto alloc_it = input_buffers_.find(bind.buffer);
        if (alloc_it != input_buffers_.end()) {
          plan.static_alloc = alloc_it->second;
        }
      }
      binding_plans.push_back(plan);
    }

    if (ti_params.shared_code)
      continue;
    if (task_attribs[i].has_model_workgroup()) {
      if (model_pipelines_.empty())
        model_pipelines_.resize(task_attribs.size());
      auto model = std::make_shared<ModelPipelines>();
      model->spirv = spirv_bins[i];
      model_pipelines_[i] = std::move(model);
      pipelines_.emplace_back();
      continue;
    }
    pipelines_.emplace_back(create_task_pipeline(
        *ti_params.device, spirv_bins[i], ti_kernel_attribs_, i,
        ti_params.backend_cache));
  }
#ifdef TI_WITH_VULKAN
  // Optimization can retire an SSBO after task metadata has been collected.
  // Match the final reflected layout once, including private views of shared
  // code. Preserve binding numbers, non-descriptor arguments and the source ABI.
  for (size_t i = 0; i < pipelines_.size(); ++i) {
    auto *pipeline = dynamic_cast<vulkan::VulkanPipeline *>(pipelines_[i].get());
    if (!pipeline)
      continue;
    const auto &sets = pipeline->get_resource_set_templates();
    const auto set = sets.find(0);
    auto &plans = buffer_binding_plans_[i];
    plans.erase(std::remove_if(plans.begin(), plans.end(), [&](const auto &p) {
                  return p.binding >= 0 &&
                         (set == sets.end() ||
                          !set->second.get_bindings().count(p.binding));
                }), plans.end());
  }
#endif
}

const TaichiKernelAttributes &CompiledTaichiKernel::ti_kernel_attribs() const {
  return ti_kernel_attribs_;
}

size_t CompiledTaichiKernel::num_pipelines() const {
  return pipelines_.size();
}

size_t CompiledTaichiKernel::get_args_buffer_size() const {
  return args_buffer_size_;
}

size_t CompiledTaichiKernel::get_ret_buffer_size() const {
  return ret_buffer_size_;
}

void CompiledTaichiKernel::collect_pipelines(std::set<Pipeline *> &out) const {
  for (const auto &pipeline : pipelines_)
    if (pipeline)
      out.insert(pipeline.get());
  for (const auto &model : model_pipelines_)
    if (model)
      for (const auto &[shape, pipeline] : model->variants)
        out.insert(pipeline.get());
}

std::vector<Pipeline *> CompiledTaichiKernel::bind_model_pipelines(
    LaunchContextBuilder &context) {
  std::vector<Pipeline *> bound;
  if (!model_pipelines_.empty()) {
    bound.reserve(num_pipelines());
    for (int i = 0; i < num_pipelines(); ++i)
      bound.push_back(bound_pipeline(i, context));
  }
  return bound;
}

Pipeline *CompiledTaichiKernel::bound_pipeline(int i,
                                               LaunchContextBuilder &context) {
  if (pipelines_[i])
    return pipelines_[i].get();
#ifdef TI_WITH_VULKAN
  const auto &task = ti_kernel_attribs_.tasks_attribs[i];
  auto &model = *model_pipelines_.at(i);
  const auto *device = dynamic_cast<vulkan::VulkanDevice *>(device_);
  TI_ERROR_IF(!device, "Model workgroups require a Vulkan device");
  const auto &limits = device->get_vk_physical_device_props().limits;
  const auto width = uint32_t(bound_block_size(task, context));
  TI_ERROR_IF(width > limits.maxComputeWorkGroupSize[0] ||
                  width > limits.maxComputeWorkGroupInvocations,
              "Model workgroup size {} exceeds the Vulkan device limit", width);
  const uint64_t fixed_bytes =
      (uint64_t(task.static_shared_array_bytes) + 7) & ~uint64_t(7);
  TI_ERROR_IF(fixed_bytes > limits.maxComputeSharedMemorySize,
              "Static workgroup storage exceeds the Vulkan device limit");
  std::vector<uint32_t> shape{width};
  const auto layout = evaluate_dynamic_shared_layout(
      task.model_shared_arrays, context.get_context().arg_buffer,
      context.arg_buffer_size,
      limits.maxComputeSharedMemorySize - uint32_t(fixed_bytes),
      &context.mutable_argument_ranges, &shape);
  TI_ERROR_IF(!layout,
              "Invalid model shared storage dimensions or Vulkan shared-memory "
              "limit exceeded");
  if (auto found = model.variants.find(shape); found != model.variants.end())
    return found->second.get();
  std::unordered_map<uint32_t, std::string> constants;
  if (task.model_block_size)
    constants.emplace(0, std::to_string(width));
  for (size_t j = 0; j < task.model_shared_arrays.size(); ++j)
    constants.emplace(1u + task.model_shared_arrays[j].allocation_id,
                      std::to_string(shape[j + 1]));
  auto code = vulkan::specialize_spirv_shader(model.spirv, constants);
  auto pipeline = create_task_pipeline(*device_, code, ti_kernel_attribs_, i,
                                       backend_cache_);
  return model.variants.emplace(std::move(shape), std::move(pipeline))
      .first->second.get();
#else
  TI_ERROR("Model workgroups require Vulkan support");
#endif
}

ShaderResourceSet *CompiledTaichiKernel::get_cached_resource_set(int i) {
  if (!cached_resource_sets_[i]) {
    cached_resource_sets_[i] = device_->create_resource_set_unique();
  }
  return cached_resource_sets_[i].get();
}

GfxRuntime::GfxRuntime(const Params &params)
    : device_(params.device),
      profiler_(params.profiler),
      listgen_dynamic_size_(params.listgen_dynamic_size),
      listgen_explicit_size_(params.listgen_buffer_MB > 0),
      dispatch_cache_(params.dispatch_cache),
      listgen_reuse_(params.listgen_reuse),
      listgen_reuse_adaptive_(params.listgen_reuse_adaptive),
      ctx_buffer_ring_enabled_(params.ctx_buffer_ring),
      ctx_buffer_ring_size_(
          params.ctx_buffer_ring_size > 0
              ? static_cast<size_t>(params.ctx_buffer_ring_size)
              : size_t{8}),
      cmdlist_lazy_submit_enabled_(params.cmdlist_lazy_submit),
      cmdlist_lazy_submit_min_dispatches_(
          params.cmdlist_max_dispatches > 0
              ? static_cast<size_t>(params.cmdlist_max_dispatches)
              : size_t{0}),
      debug_mode_(params.debug),
      random_seed_(params.random_seed) {
#ifdef TI_WITH_VULKAN
  if (profiler_) {
    if (auto *vk = dynamic_cast<vulkan::VulkanDevice *>(device_)) {
      profiler_->set_timestamp_capability(
          vk->queue_timestamp_valid_bits(vk->compute_queue_family_index()),
          vk->get_vk_physical_device_props().limits.timestampPeriod);
      if (!profiler_->timing_available())
        profiler_ = nullptr;
    }
  }
#endif
  graph_replay_registry_ = std::make_shared<GraphReplayRegistry>(this);
  TI_ERROR_IF(params.listgen_buffer_MB < 0,
              "vulkan_listgen_buffer_MB must be >= 0, got {}",
              params.listgen_buffer_MB);
  if (listgen_explicit_size_) {
    listgen_initial_buffer_size_ =
        static_cast<size_t>(params.listgen_buffer_MB) * 1024u * 1024u;
  } else if (listgen_dynamic_size_) {
    listgen_initial_buffer_size_ = 0;
  } else {
    listgen_initial_buffer_size_ = kListGenBufferSize;
  }
  current_cmdlist_pending_since_ = high_res_clock::now();
  init_nonroot_buffers();

  // Capture policy once: changing the environment after init must not redirect
  // teardown writes. This cache is independent of the kernel offline cache.
  const char *cache_enabled = std::getenv("TI_VULKAN_PIPELINE_CACHE");
#ifdef _WIN32
  const auto *configured_path = _wgetenv(L"TI_VULKAN_PIPELINE_CACHE_PATH");
#else
  const auto *configured_path = std::getenv("TI_VULKAN_PIPELINE_CACHE_PATH");
#endif
  const auto cache_path = std::filesystem::absolute(
      configured_path && *configured_path
          ? std::filesystem::path(configured_path)
          : std::filesystem::path(get_repo_dir()) / "rhi_cache.bin");
  pipeline_cache_path_ = cache_path.u8string();
  pipeline_cache_diagnostics_["path"] = pipeline_cache_path_;
  pipeline_cache_diagnostics_["enabled"] =
      cache_enabled && std::string(cache_enabled) == "0" ? "false" : "true";
  pipeline_cache_diagnostics_["load_status"] = "not_found";
  if (pipeline_cache_diagnostics_["enabled"] == "false") {
    pipeline_cache_diagnostics_["load_status"] = "disabled";
    return;
  }
  std::vector<char> cache_data;
  constexpr uintmax_t kMaxPipelineCacheBytes = 256u * 1024u * 1024u;
  std::error_code cache_ec;
  const bool cache_exists = std::filesystem::exists(cache_path, cache_ec);
  if (cache_exists && !cache_ec) {
    pipeline_cache_diagnostics_["load_status"] = "ignored";
    const uintmax_t cache_size =
        std::filesystem::file_size(cache_path, cache_ec);
    if (cache_ec) {
      TI_WARN("Ignoring unreadable Vulkan pipeline cache at {}: {}",
              cache_path.generic_string(), cache_ec.message());
    } else if (cache_size > kMaxPipelineCacheBytes) {
      TI_WARN("Ignoring oversized Vulkan pipeline cache at {} ({} bytes)",
              cache_path.generic_string(), cache_size);
    } else if (cache_size != 0) {
      TI_TRACE("Loading pipeline cache from {}", cache_path.generic_string());
      std::ifstream cache_file(cache_path, std::ios::binary);
      if (cache_file) {
        cache_data.resize(static_cast<size_t>(cache_size));
        cache_file.read(cache_data.data(),
                        static_cast<std::streamsize>(cache_data.size()));
        if (!cache_file ||
            cache_file.gcount() !=
                static_cast<std::streamsize>(cache_data.size())) {
          TI_WARN("Ignoring truncated Vulkan pipeline cache at {}",
                  cache_path.generic_string());
          cache_data.clear();
        }
      }
    }
  } else if (!cache_ec) {
    TI_TRACE("Pipeline cache not found at {}", cache_path.generic_string());
  } else {
    TI_WARN("Failed to inspect Vulkan pipeline cache at {}: {}",
            cache_path.generic_string(), cache_ec.message());
  }
  pipeline_cache_diagnostics_["input_bytes"] = std::to_string(cache_data.size());
  pipeline_cache_diagnostics_["input_sha256"] =
      picosha2::hash256_hex_string(cache_data.begin(), cache_data.end());
  auto cache_result = device_->create_pipeline_cache_unique(
      cache_data.size(), cache_data.empty() ? nullptr : cache_data.data());
  if (cache_result.second != RhiResult::success && !cache_data.empty()) {
    pipeline_cache_diagnostics_["load_status"] = "rejected_by_backend";
    TI_WARN("Discarding incompatible Vulkan pipeline cache at {}",
            cache_path.generic_string());
    cache_data.clear();
    cache_result = device_->create_pipeline_cache_unique();
  }
  if (cache_result.second == RhiResult::success) {
    backend_cache_ = std::move(cache_result.first);
    if (!cache_data.empty()) pipeline_cache_diagnostics_["load_status"] = "supplied_to_backend";
  } else {
    pipeline_cache_diagnostics_["load_status"] = "cache_creation_failed";
  }
}

GfxRuntime::~GfxRuntime() {
  // Close the registry before touching device state. A late graph-cache
  // destructor may retain the registry object, but it can no longer call back
  // into this runtime after close() returns.
  graph_replay_registry_->close();
  shared_image_admission_.close();
  shared_ray_admission_->close();
  shared_sparse_admission_->close();
  if (device_->backend_calls_safe()) {
    try {
      synchronize_impl(/*check_hash_overflow=*/false);
    } catch (const BackendRuntimeError &error) {
      // Destructors are noexcept. The reporter preserves the first fatal
      // backend error; teardown below only destroys host-owned wrappers and
      // Vulkan handles, without issuing another wait or submission.
      device_->report_backend_error(error);
    } catch (const std::exception &error) {
      TI_WARN("GfxRuntime teardown synchronization failed: {}", error.what());
    } catch (...) {
      TI_WARN("GfxRuntime teardown synchronization failed");
    }
  }
  graph_replay_states_.clear();
  graph_replay_retirement_head_ = 0;
  graph_replay_retirement_tail_ = 0;
  graph_replay_retirement_count_ = 0;

  // Write pipeline cache back to disk.
  if (backend_cache_) {
    uint8_t *cache_data = nullptr;
    size_t cache_size = 0;
    if (device_->backend_calls_safe()) {
      cache_data = (uint8_t *)backend_cache_->data();
      cache_size = backend_cache_->size();
    }
    if (cache_data) {
      // C4 (2026-04-26): atomic write — write to <path>.tmp then rename.
      // Avoids leaving a half-written rhi_cache.bin on the disk if the
      // process is killed mid-write, which would cause the next startup
      // to fail in create_pipeline_cache_unique() with a corrupted blob.
      // (Periodic in-flight flush and cross-process file locks were
      // considered and dropped as low-ROI; see compile_doc/优化总规划.md
      // §7.2 row 4.)
      auto cache_path = std::filesystem::u8path(pipeline_cache_path_);
      std::error_code directory_error;
      std::filesystem::create_directories(cache_path.parent_path(), directory_error);
      std::filesystem::path tmp_path = cache_path;
      // Different runtimes/processes must never share an in-progress file.
      std::random_device random;
      tmp_path += "." + std::to_string(random()) + "." + std::to_string(random()) + ".tmp";
      bool wrote_ok = false;
      {
        std::ofstream cache_file(tmp_path,
                                 std::ios::binary | std::ios::trunc);
        if (cache_file) {
          cache_file.write(reinterpret_cast<const char *>(cache_data),
                           static_cast<std::streamsize>(cache_size));
          cache_file.flush();
          wrote_ok = static_cast<bool>(cache_file);
        }
      }
      if (wrote_ok) {
        std::error_code ec;
#ifdef _WIN32
        if (!MoveFileExW(tmp_path.c_str(), cache_path.c_str(), MOVEFILE_REPLACE_EXISTING)) {
          ec = std::error_code(GetLastError(), std::system_category());
        }
#else
        std::filesystem::rename(tmp_path, cache_path, ec);
#endif
        if (ec) {
          TI_TRACE("Failed to install pipeline cache at {}: {}", pipeline_cache_path_, ec.message());
          std::filesystem::remove(tmp_path, ec);
        }
      } else {
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
      }
    }
    backend_cache_.reset();
  }

  {
    decltype(ti_kernels_) tmp;
    tmp.swap(ti_kernels_);
  }
  ti_kernel_snode_tree_ids_.clear();
  global_tmps_buffer_.reset();
  listgen_buffer_.reset();
}

int64 GfxRuntime::get_sparse_list_version(SNodeResourceId snode_id) const {
  auto it = sparse_list_states_.find(snode_id);
  if (it == sparse_list_states_.end()) {
    return 0;
  }
  return it->second.version;
}

bool GfxRuntime::sparse_list_task_is_current(
    const TaskAttributes &attribs,
    const SparseTaskResources &resources) {
  const bool is_listgen =
      attribs.sparse_list_op == TaskAttributes::kSparseListOpListgen &&
      resources.list.valid() &&
      resources.parent.valid();
  SparseListgenNodeStatistics *telemetry = nullptr;
  if (sparse_listgen_telemetry_enabled_ && is_listgen) {
    telemetry = &sparse_listgen_telemetry_[resources.list];
    telemetry->snode_id = resources.list.snode_id;
    telemetry->parent_snode_id = resources.parent.snode_id;
    ++telemetry->requests;
    if (!telemetry->resident_evictions.available) {
      telemetry->resident_evictions = {0, true};
    }
  }
  if (!is_listgen) {
    return false;
  }
  if (!listgen_reuse_) {
    if (telemetry != nullptr) {
      telemetry->last_rebuild_reason = "reuse_disabled";
    }
    return false;
  }
  if (resident_sparse_list_snode_id_ != resources.list) {
    if (telemetry != nullptr) {
      const bool cold =
          sparse_list_states_.find(resources.list) ==
          sparse_list_states_.end();
      telemetry->last_rebuild_reason =
          cold ? "cold" : "resident_list_evicted";
      if (!cold) {
        ++telemetry->resident_evictions.value;
      }
    }
    return false;
  }

  auto it = sparse_list_states_.find(resources.list);
  if (it == sparse_list_states_.end()) {
    if (telemetry != nullptr) {
      telemetry->last_rebuild_reason = "cold";
    }
    if (listgen_reuse_adaptive_) {
      auto &state = sparse_list_states_[resources.list];
      record_sparse_list_reuse_sample(state, /*would_skip=*/false);
    }
    return false;
  }
  auto &state = it->second;
  const bool would_skip = state.clean_epoch == state.dirty_epoch &&
                 state.global_dirty_seen ==
                   sparse_list_global_dirty_epoch_ &&
                 state.clean_parent_version ==
                   get_sparse_list_version(
                     resources.parent);
  record_sparse_list_reuse_sample(state, would_skip);
  if (telemetry != nullptr) {
    if (would_skip && !state.adaptive_disabled) {
      ++telemetry->reuse_hits;
    } else if (state.clean_epoch != state.dirty_epoch) {
      telemetry->last_rebuild_reason = "topology_dirty";
    } else if (state.global_dirty_seen != sparse_list_global_dirty_epoch_) {
      telemetry->last_rebuild_reason = "global_topology_dirty";
    } else if (state.clean_parent_version !=
               get_sparse_list_version(
                   resources.parent)) {
      telemetry->last_rebuild_reason = "parent_version_changed";
    } else if (state.adaptive_disabled) {
      telemetry->last_rebuild_reason = "adaptive_reuse_disabled";
    } else {
      telemetry->last_rebuild_reason = "not_current";
    }
  }
  return would_skip && !state.adaptive_disabled;
}

void GfxRuntime::record_sparse_list_reuse_sample(SparseListState &state,
                                                 bool would_skip) const {
  if (!listgen_reuse_adaptive_) {
    return;
  }
  constexpr int kWindow = 64;
  constexpr int kDisablePercent = 10;
  constexpr int kEnablePercent = 15;
  const int hit = would_skip ? 1 : 0;
  if (state.adaptive_window_size < kWindow) {
    state.adaptive_window_size++;
  } else {
    state.adaptive_hit_count -=
        int((state.adaptive_window_bits >> (kWindow - 1)) & 1u);
  }
  state.adaptive_window_bits = (state.adaptive_window_bits << 1) |
                               static_cast<std::uint64_t>(hit);
  state.adaptive_hit_count += hit;

  if (state.adaptive_window_size < kWindow) {
    return;
  }
  if (!state.adaptive_disabled &&
      state.adaptive_hit_count * 100 < kDisablePercent * kWindow) {
    state.adaptive_disabled = true;
  } else if (state.adaptive_disabled &&
             state.adaptive_hit_count * 100 >= kEnablePercent * kWindow) {
    state.adaptive_disabled = false;
  }
}

void GfxRuntime::mark_sparse_list_task_launched(
    const TaskAttributes &attribs,
    const SparseTaskResources &resources) {
  if (attribs.task_type != OffloadedTaskType::listgen) {
    return;
  }
  if (sparse_listgen_telemetry_enabled_ &&
      resources.list.valid()) {
    auto &telemetry =
        sparse_listgen_telemetry_[resources.list];
    telemetry.snode_id = resources.list.snode_id;
    telemetry.parent_snode_id = resources.parent.snode_id;
    ++telemetry.rebuilds;
    const std::uint64_t candidates = static_cast<std::uint64_t>(
        std::max(attribs.advisory_total_num_threads, 0));
    if (!telemetry.candidate_slots_dispatched.available) {
      telemetry.candidate_slots_dispatched = {0, true};
    }
    telemetry.candidate_slots_dispatched.value += candidates;
  }
  if (!listgen_reuse_) {
    return;
  }
  if (attribs.sparse_list_op != TaskAttributes::kSparseListOpListgen ||
      !resources.list.valid() ||
      !resources.parent.valid()) {
    resident_sparse_list_snode_id_ = {};
    return;
  }

  auto &state = sparse_list_states_[resources.list];
  if (state.parent_snode_id != resources.parent) {
    if (state.parent_snode_id.valid()) {
      auto old_children = child_lists_by_parent_.find(state.parent_snode_id);
      if (old_children != child_lists_by_parent_.end()) {
        old_children->second.erase(resources.list);
        if (old_children->second.empty()) {
          child_lists_by_parent_.erase(old_children);
        }
      }
    }
    child_lists_by_parent_[resources.parent].insert(
        resources.list);
    state.parent_snode_id = resources.parent;
  }
  state.clean_epoch = state.dirty_epoch;
  state.clean_parent_version =
      get_sparse_list_version(resources.parent);
  state.global_dirty_seen = sparse_list_global_dirty_epoch_;
  state.version++;
  resident_sparse_list_snode_id_ = resources.list;
}

void GfxRuntime::invalidate_sparse_list_cache(
    SNodeResourceId sparse_mutation_snode_id) {
  if (!listgen_reuse_) {
    return;
  }
  if (!sparse_mutation_snode_id.valid()) {
    sparse_list_global_dirty_epoch_++;
    if (sparse_listgen_telemetry_enabled_) {
      for (const auto &[snode_id, state] : sparse_list_states_) {
        (void)state;
        auto &telemetry = sparse_listgen_telemetry_[snode_id];
        telemetry.snode_id = snode_id.snode_id;
        ++telemetry.invalidations;
      }
    }
    return;
  }

  std::unordered_set<SNodeResourceId, SNodeResourceIdHash> affected;
  std::vector<SNodeResourceId> stack;
  stack.push_back(sparse_mutation_snode_id);
  while (!stack.empty()) {
    const auto snode_id = stack.back();
    stack.pop_back();
    if (!affected.insert(snode_id).second) {
      continue;
    }
    auto children = child_lists_by_parent_.find(snode_id);
    if (children != child_lists_by_parent_.end()) {
      for (auto child_snode_id : children->second) {
        stack.push_back(child_snode_id);
      }
    }
  }
  for (auto snode_id : affected) {
    auto it = sparse_list_states_.find(snode_id);
    if (it != sparse_list_states_.end()) {
      it->second.dirty_epoch++;
      if (sparse_listgen_telemetry_enabled_) {
        auto &telemetry = sparse_listgen_telemetry_[snode_id];
        telemetry.snode_id = snode_id.snode_id;
        ++telemetry.invalidations;
      }
    }
  }
}

void GfxRuntime::clear_sparse_list_cache_resident() {
  sparse_list_states_.clear();
  child_lists_by_parent_.clear();
  sparse_list_global_dirty_epoch_ = 0;
  resident_sparse_list_snode_id_ = {};
}

void GfxRuntime::retire_sparse_tree_state(int tree_id) {
  for (auto it = sparse_list_states_.begin(); it != sparse_list_states_.end();) {
    if (it->first.tree_id == tree_id) it = sparse_list_states_.erase(it);
    else ++it;
  }
  for (auto it = sparse_listgen_telemetry_.begin();
       it != sparse_listgen_telemetry_.end();) {
    if (it->first.tree_id == tree_id) it = sparse_listgen_telemetry_.erase(it);
    else ++it;
  }
  // A list and its parent always belong to the same resource tree.
  for (auto it = child_lists_by_parent_.begin();
       it != child_lists_by_parent_.end();) {
    if (it->first.tree_id == tree_id) it = child_lists_by_parent_.erase(it);
    else ++it;
  }
  if (resident_sparse_list_snode_id_.tree_id == tree_id) {
    resident_sparse_list_snode_id_ = {};
  }
}

namespace {
void report_sparse_diagnostic(
    std::array<uint32_t, 6> aggregate,
    const std::shared_ptr<const SparseDiagnosticTreeMap> &trees) {
  // A private stack belongs to an invocation, not to any resource tree.
  if (aggregate[5] == uint32_t(spirv::SparseOverflowKind::CallStack))
    TI_ERROR("Vulkan real_func stack overflow (capacity {} suspended calls)",
             aggregate[3]);
  if (trees) {
    TI_ERROR_IF(aggregate[1] > uint32_t(std::numeric_limits<int>::max()),
                "Sparse diagnostic contains an invalid source tree ID");
    const auto physical = trees->find(int(aggregate[1]));
    TI_ERROR_IF(physical == trees->end(),
                "Sparse diagnostic references undeclared source tree {}",
                aggregate[1]);
    aggregate[1] = physical->second;
  }
  const auto overflow_kind =
      static_cast<spirv::SparseOverflowKind>(aggregate[5]);
  if (overflow_kind == spirv::SparseOverflowKind::Pointer) {
    TI_ERROR(
        "Pointer SNode pool overflow on root {} SNode {}. The configured "
        "capacity is {} cells. Increase vk_max_active or remove the reduced "
        "capacity hint before materialization.",
        aggregate[1], aggregate[2], aggregate[3]);
  }
  if (overflow_kind == spirv::SparseOverflowKind::Dynamic) {
    TI_ERROR(
        "Dynamic SNode capacity overflow on root {} SNode {}. The configured "
        "capacity is {} cells.",
        aggregate[1], aggregate[2], aggregate[3]);
  }
  uint32_t active_count = 0;
  uint32_t tombstone_count = 0;
  active_count = aggregate[3];
  tombstone_count = aggregate[4];
  TI_ERROR(
      "Hash SNode table overflow on root {} SNode {}. Increase "
      "capacity=... or expected_active=... before materialization, or rebuild "
      "the SNode tree after high churn. active_count={}, tombstone_count={}.",
      aggregate[1], aggregate[2], active_count, tombstone_count);
}
}  // namespace

void GfxRuntime::check_hash_overflow_counters() {
  if (hash_overflow_error_reported_) {
    return;
  }

  if (sparse_diagnostic_collector_) {
    const auto observed = sparse_diagnostic_collector_->read();
    if (observed.words[0]) {
      hash_overflow_error_reported_ = true;
      report_sparse_diagnostic(observed.words, observed.trees);
    }
  }

  std::vector<DevicePtr> ptrs;
  std::vector<uint32_t> values;
  std::vector<void *> host_ptrs;
  std::vector<size_t> sizes;
  std::vector<HashOverflowWatch> live_watches;
  std::vector<const SparseDiagnosticDomain *> domains;
  if (hash_overflow_buffer_ && hash_overflow_buffer_bound_)
    domains.push_back(nullptr);
  for (const auto &[id, domain] : sparse_diagnostic_domains_)
    domains.push_back(&domain);
  std::vector<std::array<uint32_t, 6>> aggregates(domains.size());
  const auto read_count = hash_overflow_watches_.size() + domains.size();
  TI_ERROR_IF(
      read_count > std::numeric_limits<int>::max(),
      "Sparse diagnostic read count exceeds the device API representation");
  ptrs.reserve(read_count);
  values.resize(hash_overflow_watches_.size());
  host_ptrs.reserve(read_count);
  sizes.reserve(read_count);
  live_watches.reserve(hash_overflow_watches_.size());

  for (const auto &watch : hash_overflow_watches_) {
    const auto tree = sparse_tree_storage_.find(watch.root_id);
    if (tree != sparse_tree_storage_.end() &&
        shared_sparse_admission_->has_loan(
            tree->second->registration->handle()))
      continue;
    if (watch.root_id < 0 ||
        watch.root_id >= static_cast<int>(root_buffers_.size()) ||
        !root_buffers_[watch.root_id]) {
      continue;
    }
    ptrs.push_back(
        root_buffers_[watch.root_id]->get_ptr(watch.overflow_byte_offset));
    host_ptrs.push_back(&values[ptrs.size() - 1]);
    sizes.push_back(sizeof(uint32_t));
    live_watches.push_back(watch);
  }
  // One synchronization/readback batch covers JIT and all live AOT domains.
  // No module identity lookup or buffer rebinding occurs during dispatch.
  for (std::size_t i = 0; i < domains.size(); ++i) {
    const auto *buffer =
        domains[i] ? domains[i]->buffer.get() : hash_overflow_buffer_.get();
    ptrs.push_back(buffer->get_ptr());
    host_ptrs.push_back(aggregates[i].data());
    sizes.push_back(kHashOverflowBufferSize);
  }
  int first_overflow = -1;
  if (!ptrs.empty()) {
    // This can be the first host observation of a failed asynchronous submit.
    // A failed transfer does not establish that a sparse table overflowed.
    readback_data(*device_, ptrs.data(), host_ptrs.data(), sizes.data(),
                  int(ptrs.size()))
        .check("Reading GFX sparse diagnostics at synchronization");

    for (int i = 0; i < static_cast<int>(live_watches.size()); ++i) {
      if (values[i] != 0) {
        first_overflow = i;
        break;
      }
    }
  }

  if (first_overflow >= 0) {
    const auto &watch = live_watches[first_overflow];
    uint32_t active_count = 0;
    uint32_t tombstone_count = 0;
    if (watch.root_id >= 0 &&
        watch.root_id < static_cast<int>(root_buffers_.size()) &&
        root_buffers_[watch.root_id]) {
      std::vector<DevicePtr> diag_ptrs;
      std::vector<void *> diag_host_ptrs;
      std::vector<size_t> diag_sizes;
      diag_ptrs.push_back(
          root_buffers_[watch.root_id]->get_ptr(watch.active_byte_offset));
      diag_host_ptrs.push_back(&active_count);
      diag_sizes.push_back(sizeof(uint32_t));
      if (watch.tombstone_byte_offset != static_cast<size_t>(-1)) {
        diag_ptrs.push_back(
            root_buffers_[watch.root_id]->get_ptr(watch.tombstone_byte_offset));
        diag_host_ptrs.push_back(&tombstone_count);
        diag_sizes.push_back(sizeof(uint32_t));
      }
      auto counts = readback_data(*device_, diag_ptrs.data(), diag_host_ptrs.data(),
                                  diag_sizes.data(), int(diag_ptrs.size()));
      if (counts.status != RhiResult::success) {
        hash_overflow_error_reported_ = true;
        counts.check(fmt::format("Hash SNode table overflow on root {} SNode {}. "
                                 "Reading active and tombstone counts",
                                 watch.root_id, watch.snode_id).c_str());
      }
    }
    hash_overflow_error_reported_ = true;
    TI_ERROR(
        "Hash SNode table overflow on root {} SNode {}. Increase "
        "capacity=... or expected_active=... before materialization, or "
        "rebuild the SNode tree after high churn. active_count={}, "
        "tombstone_count={}.",
        watch.root_id, watch.snode_id, active_count, tombstone_count);
  }

  const auto failed =
      std::find_if(aggregates.begin(), aggregates.end(),
                   [](const auto &record) { return record[0] != 0; });
  if (failed == aggregates.end())
    return;
  auto aggregate = *failed;
  const auto *domain = domains[std::distance(aggregates.begin(), failed)];
  hash_overflow_error_reported_ = true;
  report_sparse_diagnostic(aggregate,
                           domain ? domain->source_to_runtime_tree : nullptr);
}

GfxRuntime::KernelHandle GfxRuntime::register_taichi_kernel(
    GfxRuntime::RegisterParams reg_params) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  return register_taichi_kernel_impl(std::move(reg_params), nullptr);
}

GfxRuntime::KernelHandle GfxRuntime::register_taichi_kernel_resource_view(
    RegisterParams params, KernelHandle code) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  const auto found = ti_kernels_.find(code.get_launch_id());
  TI_ERROR_IF(found == ti_kernels_.end(), "GFX resource view code is retired");
  return register_taichi_kernel_impl(std::move(params), found->second.get());
}

std::size_t GfxRuntime::debug_unique_pipeline_count() {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  std::set<Pipeline *> pipelines;
  for (const auto &[_, kernel] : ti_kernels_)
    kernel->collect_pipelines(pipelines);
  return pipelines.size();
}

GfxRuntime::KernelHandle GfxRuntime::register_taichi_kernel_impl(
    RegisterParams reg_params, const CompiledTaichiKernel *shared_code) {
  CompiledTaichiKernel::Params params;
  params.shared_code = shared_code;
  params.ti_kernel_attribs = &(reg_params.kernel_attribs);
  params.device = device_;
  if (!reg_params.root_buffer_bindings.empty()) {
    TI_ERROR_IF(reg_params.root_buffer_bindings.size() != reg_params.num_snode_trees,
                "GFX AOT root binding count does not match its layouts.");
  }
  // num_snode_trees describes the producer's layout namespace, not this
  // kernel's dependencies. Cached ndarray kernels can have a nonzero count
  // while referencing no roots, and may be reused in a root-free Program.
  // Resolve only emitted bindings, retaining validation of every actual root.
  const bool recover_dependencies = reg_params.snode_tree_ids.empty();
  std::unordered_set<int> bound_roots;
  for (const auto &task : reg_params.kernel_attribs.tasks_attribs) {
    for (const auto &bind : task.buffer_binds) {
      // Only kernels bound to the global diagnostic buffer can write it.
      // Keep checking after registration, even if a producer is later retired.
      if (bind.buffer.type == BufferType::HashOverflow &&
          reg_params.sparse_diagnostic_domain < 0) {
        hash_overflow_buffer_bound_ = true;
      }
      if (bind.buffer.type != BufferType::Root) continue;
      TI_ASSERT(bind.buffer.root_id.size() == 1);
      const int local = bind.buffer.root_id[0];
      TI_ERROR_IF(local < 0 || static_cast<std::size_t>(local) >= reg_params.num_snode_trees,
                  "GFX task references invalid root {}", local);
      const int physical = reg_params.root_buffer_bindings.empty()
                               ? local : reg_params.root_buffer_bindings[local];
      // A grid-stride list writer can emit more entries than its dispatch
      // width. Size private replay lists from the actual bound tree, even
      // when list reuse is off and the task has no sparse list ID.
      if (shared_code && task.task_type == OffloadedTaskType::listgen) {
        const auto tree = sparse_tree_storage_.find(physical);
        if (tree != sparse_tree_storage_.end())
          params.bound_listgen_entries = std::max(
              params.bound_listgen_entries, tree->second->listgen_entries);
      }
      if (!bound_roots.insert(local).second) continue;
      TI_ERROR_IF(!recover_dependencies &&
                      std::find(reg_params.snode_tree_ids.begin(),
                                reg_params.snode_tree_ids.end(),
                                physical) == reg_params.snode_tree_ids.end(),
                  "GFX root binding is absent from the declared tree closure");
      params.root_buffers.emplace_back(local, get_root_buffer(physical));
      if (recover_dependencies) reg_params.snode_tree_ids.push_back(physical);
    }
  }
  auto &used_trees = reg_params.snode_tree_ids;
  std::sort(used_trees.begin(), used_trees.end());
  used_trees.erase(std::unique(used_trees.begin(), used_trees.end()),
                   used_trees.end());
  params.sparse_tree_uses = bind_sparse_trees(used_trees);
  if (!params.sparse_tree_uses.empty())
    params.sparse_tree_permit =
        shared_sparse_admission_->prepare(params.sparse_tree_uses);
  SNodeResourceResolver resources(snode_resource_trees_, used_trees);
  const auto &tasks = reg_params.kernel_attribs.tasks_attribs;
  for (std::size_t index = 0; index < tasks.size(); ++index) {
    const auto &task = tasks[index];
    SparseTaskResources ids{resources.resolve(task.sparse_list_snode_id),
                            resources.resolve(task.sparse_list_parent_snode_id),
                            resources.resolve(task.sparse_mutation_snode_id)};
    TI_ERROR_IF(ids.list.valid() && ids.parent.valid() &&
                    ids.list.tree_id != ids.parent.tree_id,
                "GFX sparse list and parent belong to different trees");
    if (ids.list.valid() || ids.parent.valid() || ids.mutation.valid()) {
      if (params.sparse_task_resources.empty()) {
        params.sparse_task_resources.resize(tasks.size());
      }
      params.sparse_task_resources[index] = ids;
    }
  }
  params.global_tmps_buffer = global_tmps_buffer_.get();
  params.hash_overflow_buffer = hash_overflow_buffer_.get();
  if (reg_params.sparse_diagnostic_domain >= 0) {
    const auto domain =
        sparse_diagnostic_domains_.find(reg_params.sparse_diagnostic_domain);
    TI_ERROR_IF(domain == sparse_diagnostic_domains_.end(),
                "GFX sparse diagnostic domain is unavailable");
    params.hash_overflow_buffer = domain->second.buffer.get();
    params.diagnostic_trees = domain->second.source_to_runtime_tree;
  }
  params.listgen_buffer = listgen_buffer_.get();
#if defined(TI_WITH_VULKAN_POINTER)
  std::unordered_map<int, bool> used_pools;
  for (const auto &task : reg_params.kernel_attribs.tasks_attribs) {
    for (const auto &bind : task.buffer_binds) {
      if (bind.buffer.type != BufferType::NodeAllocatorPool) continue;
      TI_ASSERT(bind.buffer.root_id.size() == 1);
      used_pools[bind.buffer.root_id[0]] |= bind.chunk_count > 0;
    }
  }
  for (const auto &[local_id, needs_chunks] : used_pools) {
    const auto id = resources.resolve(local_id);
    const auto tree = sparse_tree_storage_.find(id.tree_id);
    TI_ERROR_IF(tree == sparse_tree_storage_.end() ||
                    tree->second->allocators.find(id.snode_id) ==
                        tree->second->allocators.end(),
                "GFX pointer allocator is missing for tree {} SNode {}",
                id.tree_id, id.snode_id);
    const auto &allocator = tree->second->allocators.at(id.snode_id);
    TI_ASSERT(allocator != nullptr);
    if (auto *pool = allocator->independent_pool_alloc()) {
      params.node_allocator_pool_buffers.emplace_back(local_id, pool);
    }
    if (needs_chunks) {
      auto chunks = allocator->chunks();
      TI_ERROR_IF(chunks.empty() || !allocator->is_chunked(),
                  "GFX task requires an unavailable pointer chunk array");
      params.node_allocator_chunk_arrays.emplace_back(local_id, std::move(chunks));
    }
  }
#endif
  params.backend_cache = backend_cache_.get();

  // Pipeline creation consumes the source synchronously. RegisterParams owns
  // either the mutable staging vector or a lease on immutable AOT storage.
  params.spirv_bins = &reg_params.spirv_codes();
  KernelHandle res;
  TI_ERROR_IF(next_ti_kernel_id_ == std::numeric_limits<int>::max(),
              "GFX kernel registration ID space exhausted; call ti.reset().");
  const int launch_id = next_ti_kernel_id_;
  auto compiled_kernel = std::make_unique<CompiledTaichiKernel>(params);
  const auto [kernel_iter, kernel_inserted] =
      ti_kernels_.emplace(launch_id, std::move(compiled_kernel));
  TI_ASSERT(kernel_inserted);
  try {
    const bool tree_was_inserted =
        ti_kernel_snode_tree_ids_
            .emplace(launch_id, std::move(reg_params.snode_tree_ids))
            .second;
    TI_ASSERT(tree_was_inserted);
  } catch (...) {
    ti_kernels_.erase(kernel_iter);
    throw;
  }
  ++next_ti_kernel_id_;
  res.set_launch_id(launch_id);
  return res;
}

void GfxRuntime::retire_snode_tree_kernels(int tree_id) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  require_sparse_tree_access(tree_id);
  // Ordinary replay caches contain raw CompiledTaichiKernel pointers and can
  // rebuild after this synchronized retirement. Immutable frames instead own
  // their commands and exact static roots; keep unrelated frames executable
  // because their publication contract has no rerecord fallback. Retiring
  // states are complete now, so none of the intrusive queue must survive.
  for (auto state = graph_replay_states_.begin();
       state != graph_replay_states_.end();) {
    const auto &fixed_trees = state->second.fixed_snode_tree_ids;
    const bool affected = std::binary_search(fixed_trees.begin(),
                                              fixed_trees.end(), tree_id);
    if (!state->second.fixed_submit || state->second.retirement_requested ||
        affected) {
      state = graph_replay_states_.erase(state);
    } else {
      ++state;
    }
  }
  graph_replay_retirement_head_ = 0;
  graph_replay_retirement_tail_ = 0;
  graph_replay_retirement_count_ = 0;
  TI_ASSERT(ti_kernel_snode_tree_ids_.size() == ti_kernels_.size());
  for (auto iter = ti_kernel_snode_tree_ids_.begin();
       iter != ti_kernel_snode_tree_ids_.end();) {
    const auto &tree_ids = iter->second;
    if (!std::binary_search(tree_ids.begin(), tree_ids.end(), tree_id)) {
      ++iter;
      continue;
    }
    const int launch_id = iter->first;
    const auto kernel_it = ti_kernels_.find(launch_id);
    TI_ASSERT(kernel_it != ti_kernels_.end());
    TI_ASSERT(ti_kernels_.erase(launch_id) == 1);
    iter = ti_kernel_snode_tree_ids_.erase(iter);
  }
  retire_sparse_tree_state(tree_id);
}

std::size_t GfxRuntime::debug_registered_kernel_count() {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  return ti_kernels_.size();
}

void GfxRuntime::debug_reset_sparse_listgen_statistics() {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  sparse_listgen_telemetry_.clear();
  sparse_listgen_telemetry_enabled_ = true;
}

SparseSNodeTreeListgenStatistics
GfxRuntime::debug_sparse_listgen_statistics(
    const std::vector<int> &snode_ids, int tree_id) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  SparseSNodeTreeListgenStatistics result;
  result.available = sparse_listgen_telemetry_enabled_;
  if (!result.available) {
    return result;
  }
  for (const auto &[snode_id, telemetry] : sparse_listgen_telemetry_) {
    if ((tree_id < 0 || snode_id.tree_id == tree_id) &&
        std::binary_search(snode_ids.begin(), snode_ids.end(), snode_id.snode_id)) {
      result.nodes.push_back(telemetry);
    }
  }
  std::sort(result.nodes.begin(), result.nodes.end(),
            [](const auto &lhs, const auto &rhs) {
              return lhs.snode_id < rhs.snode_id;
            });
  return result;
}

void GfxRuntime::launch_kernel(KernelHandle handle,
                               LaunchContextBuilder &host_ctx) {
  TI_ERROR_IF(!host_ctx.device_range_tasks().empty(),
              "Device range dispatch requires Graph recording");
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  auto kernel_iter = ti_kernels_.find(handle.get_launch_id());
  TI_ASSERT(handle.get_launch_id() >= 0 && kernel_iter != ti_kernels_.end());
  auto *ti_kernel = kernel_iter->second.get();
  auto image_submission = shared_image_admission_.ordinary_scope();
  auto ray_submission = ordinary_ray_scope();
  auto sparse_submission = shared_sparse_admission_->ordinary_scope();
  // Check the complete task closure before recording any dispatch. A late
  // storage use must not leave earlier mathematical tasks in the current list.
  preflight_kernel_images(*ti_kernel, host_ctx);
  preflight_kernel_ray_resources(*ti_kernel, host_ctx);
  ti_kernel->require_sparse_tree_access();
  const auto model_pipelines = ti_kernel->bind_model_pipelines(host_ctx);

#if defined(__APPLE__)
  if (profiler_) {
    const int apple_max_query_pool_count = 32;
    int task_count = ti_kernel->ti_kernel_attribs().tasks_attribs.size();
    if (task_count > apple_max_query_pool_count) {
      TI_WARN(
          "Cannot concurrently profile more than 32 tasks in a single Taichi "
          "kernel. Profiling aborted.");
      profiler_ = nullptr;
    } else if (device_->profiler_get_sampler_count() + task_count >
               apple_max_query_pool_count) {
      flush();
      device_->profiler_sync();
    }
  }
#endif

  ensure_listgen_capacity_for_kernel(*ti_kernel);

  std::unique_ptr<DeviceAllocationGuard> args_buffer{nullptr},
      ret_buffer{nullptr};

  if (ti_kernel->get_args_buffer_size()) {
    if (auto pooled = acquire_ctx_buffer(ti_kernel->get_args_buffer_size(),
                                         AllocUsage::Uniform)) {
      args_buffer = std::move(pooled);
    } else {
      auto [buf, res] = device_->allocate_memory_unique(
          {ti_kernel->get_args_buffer_size(),
           /*host_write=*/true, /*host_read=*/false,
           /*export_sharing=*/false, AllocUsage::Uniform});
      TI_ASSERT_INFO(res == RhiResult::success,
                     "Failed to allocate args buffer");
      args_buffer = std::move(buf);
    }
  }

  if (ti_kernel->get_ret_buffer_size()) {
    if (auto pooled = acquire_ctx_buffer(ti_kernel->get_ret_buffer_size(),
                                         AllocUsage::Storage)) {
      ret_buffer = std::move(pooled);
    } else {
      auto [buf, res] = device_->allocate_memory_unique(
          {ti_kernel->get_ret_buffer_size(),
           /*host_write=*/false, /*host_read=*/true,
           /*export_sharing=*/false, AllocUsage::Storage});
      TI_ASSERT_INFO(res == RhiResult::success, "Failed to allocate ret buffer");
      ret_buffer = std::move(buf);
    }
  }

  // Create context blitter
  auto ctx_blitter = HostDeviceContextBlitter::maybe_make(
      &ti_kernel->ti_kernel_attribs().ctx_attribs,
      &ti_kernel->runtime_array_args(), host_ctx, device_, args_buffer.get(),
      ret_buffer.get());

  // `any_arrays` contain both external arrays and NDArrays
  std::unordered_map<std::vector<int>, DeviceAllocation,
                     hashing::Hasher<std::vector<int>>>
      any_arrays;
  std::vector<HostArrayTransfer> host_transfers;
  auto stage_host_span = [&](void *host, size_t bytes, uint32_t access) {
    for (auto &transfer : host_transfers) {
      if (transfer.host == host && transfer.bytes == bytes) {
        transfer.access |= access;
        return transfer.allocation;
      }
    }
    auto [buffer, result] = device_->allocate_memory_unique(
        {std::max(size_t(32), bytes), /*host_write=*/true, /*host_read=*/false,
         /*export_sharing=*/false, AllocUsage::Storage});
    TI_ASSERT_INFO(result == RhiResult::success,
                   "Failed to allocate external array buffer");
    const DeviceAllocation allocation = *buffer;
    if (bytes) {
      // A write-only kernel can leave some elements untouched.
      void *mapped = nullptr;
      TI_ASSERT(device_->map(allocation, &mapped) == RhiResult::success);
      std::memcpy(mapped, host, bytes);
      device_->unmap(allocation);
    }
    ctx_buffers_.push_back(std::move(buffer));
    host_transfers.push_back({host, bytes, allocation, access});
    return allocation;
  };
  std::unordered_map<std::vector<int>, DeviceAllocation,
                     hashing::Hasher<std::vector<int>>>
      textures;
  // `argpacks` holds argpacks that passed to this kernel.
  std::unordered_map<std::vector<int>, DeviceAllocation,
                     hashing::Hasher<std::vector<int>>>
      argpacks;
  std::vector<DeviceAllocation> argpack_allocations;

  // Prepare context buffers & arrays
  if (ctx_blitter) {
    TI_ASSERT(ti_kernel->get_args_buffer_size() ||
              ti_kernel->get_ret_buffer_size());

    for (const auto &array_arg : ti_kernel->runtime_array_args()) {
      const auto &indices = array_arg.indices;
      const auto alloc_type = host_ctx.device_allocation_type[indices];
      if (alloc_type != LaunchContextBuilder::DevAllocType::kNone) {
          if (alloc_type ==
              LaunchContextBuilder::DevAllocType::kAccelerationStructure) {
            continue;
          }
          DeviceAllocation devalloc = kDeviceNullAllocation;
          // NDArray
          if (host_ctx.array_ptrs.count(array_arg.data_ptr_indices)) {
            devalloc =
                *(DeviceAllocation *)(
                    host_ctx.array_ptrs[array_arg.data_ptr_indices]);
          }
          // Texture
          if (host_ctx.array_ptrs.count(indices)) {
            devalloc = *(DeviceAllocation *)(host_ctx.array_ptrs[indices]);
          }

          if (alloc_type == LaunchContextBuilder::DevAllocType::kNdarray ||
              alloc_type ==
                  LaunchContextBuilder::DevAllocType::kDenseStorage) {
            if (alloc_type ==
                LaunchContextBuilder::DevAllocType::kDenseStorage) {
              devalloc =
                  host_ctx.get_resolved_dense_storage(indices).allocation;
            }
            any_arrays[indices] = devalloc;
            any_arrays[array_arg.data_ptr_indices] = devalloc;
            ndarrays_in_use_.insert(devalloc.alloc_id);
            if (alloc_type ==
                LaunchContextBuilder::DevAllocType::kDenseStorage) {
              if (const auto *gradient =
                      host_ctx.get_resolved_dense_storage_gradient(indices)) {
                any_arrays[array_arg.grad_ptr_indices] = gradient->allocation;
                ndarrays_in_use_.insert(gradient->allocation.alloc_id);
              }
            }
            if (alloc_type ==
                LaunchContextBuilder::DevAllocType::kNdarray) {
              auto grad_it =
                  host_ctx.array_ptrs.find(array_arg.grad_ptr_indices);
              if (grad_it != host_ctx.array_ptrs.end() &&
                  grad_it->second != nullptr) {
                auto grad_alloc = *(DeviceAllocation *)(grad_it->second);
                any_arrays[array_arg.grad_ptr_indices] = grad_alloc;
                ndarrays_in_use_.insert(grad_alloc.alloc_id);
              }
            }
          } else if (alloc_type == LaunchContextBuilder::DevAllocType::kTexture) {
            textures[indices] = devalloc;
          } else if (alloc_type ==
                     LaunchContextBuilder::DevAllocType::kRWTexture) {
            textures[indices] = devalloc;
          } else if (alloc_type ==
                     LaunchContextBuilder::DevAllocType::kTextureCollection) {
            // A collection is represented by one fixed descriptor array, not
            // by an address stored in the kernel argument buffer. Its member
            // allocations are consumed below when the resource set is built.
          } else {
            TI_NOT_IMPLEMENTED;
          }
        } else {
          const size_t bytes = host_ctx.array_runtime_sizes[indices];
          void *host = bytes ? host_ctx.array_ptrs.at(array_arg.data_ptr_indices) : nullptr;
          auto allocation = stage_host_span(host, bytes, array_arg.access);
          any_arrays[indices] = allocation;
          any_arrays[array_arg.data_ptr_indices] = allocation;
          if (array_arg.grad_access != 0) {
            auto grad_it =
                host_ctx.array_ptrs.find(array_arg.grad_ptr_indices);
            TI_ERROR_IF(
                grad_it == host_ctx.array_ptrs.end() ||
                    grad_it->second == nullptr,
                "External ndarray gradient storage is required by this "
                "GFX kernel but no gradient pointer was supplied");
            any_arrays[array_arg.grad_ptr_indices] =
                stage_host_span(grad_it->second, bytes, array_arg.grad_access);
          }
        }
    }

    for (const auto &indices : ti_kernel->runtime_argpack_args()) {
      DeviceAllocation devalloc;
      if (host_ctx.device_allocation_type[indices] ==
          LaunchContextBuilder::DevAllocType::kResolvedArgPack) {
        devalloc = *static_cast<const DeviceAllocation *>(
            host_ctx.array_ptrs.at(indices));
      } else {
        TI_ASSERT(host_ctx.device_allocation_type[indices] ==
                  LaunchContextBuilder::DevAllocType::kArgPack);
        devalloc = host_ctx.argpack_ptrs.at(indices)->get_device_allocation();
      }
      argpacks_in_use_.insert(devalloc.alloc_id);
      argpacks[indices] = devalloc;
      argpack_allocations.push_back(devalloc);
    }

    ctx_blitter->host_to_device(any_arrays);
  }

  ensure_current_cmdlist();

  // Record commands
  const auto &task_attribs = ti_kernel->ti_kernel_attribs().tasks_attribs;
  bool argpack_barriers_inserted = false;

  auto mark_storage_buffer_write = [&](const BufferBind &bind) {
    if (!bind.may_write()) {
      return;
    }
    switch (bind.buffer.type) {
      case BufferType::Args:
      case BufferType::ArgPack:
        return;
      case BufferType::ExtArr:
        add_pending_dispatch_barrier(any_arrays.at(bind.buffer.root_id));
        return;
      case BufferType::Rets:
        if (ret_buffer) {
          add_pending_dispatch_barrier(*ret_buffer);
        }
        return;
      case BufferType::NodeAllocatorPool:
        if (bind.chunk_count > 0u) {
          if (bind.chunk_count > 1u) {
            pending_dispatch_global_barrier_ = true;
            return;
          }
          if (auto *chunks = ti_kernel->get_chunk_array(bind.buffer)) {
            for (const auto &chunk : *chunks) {
              add_pending_dispatch_barrier(chunk);
            }
            return;
          }
        }
        break;
      default:
        break;
    }
    DeviceAllocation *alloc = ti_kernel->get_buffer_bind(bind.buffer);
    if (alloc != nullptr) {
      add_pending_dispatch_barrier(*alloc);
    }
  };
  auto mark_task_writes = [&](const TaskAttributes &attribs) {
    if (!dispatch_cache_) {
      return;
    }
    for (const auto &bind : attribs.texture_binds) {
      if (bind.is_storage) {
        pending_dispatch_global_barrier_ = true;
        return;
      }
    }
    for (const auto &bind : attribs.buffer_binds) {
      mark_storage_buffer_write(bind);
    }
  };

  for (int i = 0; i < task_attribs.size(); ++i) {
    const auto &attribs = task_attribs[i];
    const auto &resources = ti_kernel->sparse_task_resources(i);
    if (sparse_list_task_is_current(attribs, resources)) {
      TI_TRACE("Skipping current Vulkan sparse list kernel {}", attribs.name);
      continue;
    }
    if (ti_kernel->task_uses_listgen_buffer(i)) {
      // VS-1.3 hardening: any dispatched task that binds the shared listgen
      // buffer (writer listgen or reader struct_for) makes a later grow/replace
      // require synchronization. This is deliberately more conservative than
      // tracking only OffloadedTaskType::listgen and protects future AOT / sparse
      // reader paths from replacing an in-flight listgen allocation.
      listgen_buffer_used_ = true;
    }
    insert_pending_dispatch_barriers();
    if (!argpack_barriers_inserted) {
      for (DeviceAllocation alloc : argpack_allocations) {
        current_cmdlist_->buffer_transition(
            alloc.get_ptr(), std::numeric_limits<std::size_t>::max(),
            {BufferBarrierStage::Host | BufferBarrierStage::Transfer,
             BufferBarrierAccess::HostWrite | BufferBarrierAccess::TransferWrite,
             BufferBarrierStage::Compute, BufferBarrierAccess::UniformRead});
      }
      argpack_barriers_inserted = true;
    }
    auto vp = model_pipelines.empty() ? ti_kernel->bound_pipeline(i, host_ctx)
                                      : model_pipelines[i];
    const int group_x = host_launch_groups(attribs, host_ctx, device_);
    std::unique_ptr<ShaderResourceSet> one_shot_bindings;
    ShaderResourceSet *bindings = nullptr;
    if (dispatch_cache_) {
      bindings = ti_kernel->get_cached_resource_set(i);
    } else {
      one_shot_bindings = device_->create_resource_set_unique();
      bindings = one_shot_bindings.get();
    }
    for (const auto &bind : ti_kernel->buffer_binding_plan(i)) {
      if (bind.binding < 0) {
        continue;
      }
      if (bind.kind == CompiledTaichiKernel::BufferBindingKind::StaticRw) {
        bindings->rw_buffer(bind.binding,
                            bind.static_alloc ? *bind.static_alloc
                                              : kDeviceNullAllocation);
        continue;
      }
      if (bind.kind ==
          CompiledTaichiKernel::BufferBindingKind::ChunkedRwArray) {
        TI_ASSERT_INFO(
            bind.chunk_array->size() == bind.chunk_count,
            "C-2.5: chunk_count mismatch sid={}, attribs={} runtime={}",
            bind.buffer.root_id, bind.chunk_count, bind.chunk_array->size());
        bindings->rw_buffer_array(bind.binding, *bind.chunk_array);
        continue;
      }
      if (bind.kind ==
          CompiledTaichiKernel::BufferBindingKind::StaticLookupRw) {
        DeviceAllocation *alloc = ti_kernel->get_buffer_bind(bind.buffer);
        bindings->rw_buffer(bind.binding,
                            alloc ? *alloc : kDeviceNullAllocation);
        continue;
      }
      if (bind.kind == CompiledTaichiKernel::BufferBindingKind::ExtArrRw) {
        if (const auto *binding = host_ctx.find_resolved_dense_storage_buffer(
                bind.buffer.root_id)) {
          bind_descriptor_array(bindings, bind.binding, *binding,
                                ti_kernel->ti_kernel_attribs()
                                    .ctx_attribs.descriptor_array_offsets);
        } else {
          bindings->rw_buffer(bind.binding,
                              any_arrays.at(bind.buffer.root_id));
        }
        continue;
      }
      if (bind.kind == CompiledTaichiKernel::BufferBindingKind::Args) {
        bindings->buffer(bind.binding,
                         args_buffer ? *args_buffer : kDeviceNullAllocation);
        continue;
      }
      if (bind.kind == CompiledTaichiKernel::BufferBindingKind::ArgPack) {
        DeviceAllocation alloc = argpacks.at(bind.buffer.root_id);
        bindings->buffer(bind.binding, alloc);
        continue;
      }
      if (bind.kind == CompiledTaichiKernel::BufferBindingKind::RetsRw) {
        bindings->rw_buffer(bind.binding,
                            ret_buffer ? *ret_buffer : kDeviceNullAllocation);
        continue;
      }
      TI_NOT_IMPLEMENTED;
    }

    for (auto &bind : attribs.texture_binds) {
      const auto collection = host_ctx.texture_collections.find(bind.arg_id);
      if (collection != host_ctx.texture_collections.end()) {
        TI_ERROR_IF(bind.is_storage || collection->second.empty(),
                    "TextureCollection only supports nonempty sampled-image "
                    "descriptor arrays");
        std::vector<ImageSamplerConfig> samplers;
        samplers.reserve(collection->second.size());
        for (const auto texture : collection->second) {
          transition_image(texture, ImageLayout::shader_read);
          const auto sampler = image_sampler_configs_.find(texture.alloc_id);
          TI_ERROR_IF(sampler == image_sampler_configs_.end(),
                      "TextureCollection member is not a tracked image");
          TI_ERROR_IF(bind.uses_sampling && sampler->second.compare_op >= 0,
                      "TextureCollection does not support comparison sampling");
          samplers.push_back(sampler->second);
        }
        bindings->image_array(bind.binding, collection->second, samplers);
        continue;
      }
      DeviceAllocation texture = textures.at(bind.arg_id);
      if (bind.is_storage) {
        transition_image(texture, ImageLayout::shader_read_write);
        bindings->rw_image(bind.binding, texture, bind.lod);
      } else {
        transition_image(texture, ImageLayout::shader_read);
        const auto sampler = image_sampler_configs_.find(texture.alloc_id);
        TI_ERROR_IF(bind.uses_sampling && bind.comparison !=
                        (sampler != image_sampler_configs_.end() && sampler->second.compare_op >= 0),
                    "Texture sampling operation and sampler compare_op do not match");
        bindings->image(bind.binding, texture,
                        sampler == image_sampler_configs_.end()
                            ? ImageSamplerConfig{}
                            : sampler->second);
      }
    }

    for (const auto &bind : attribs.acceleration_structure_binds) {
      const int arg_offset =
          host_ctx.args_type->get_element_offset(bind.arg_id);
      const auto found =
          std::find_if(host_ctx.acceleration_structure_ptrs.begin(),
                       host_ctx.acceleration_structure_ptrs.end(),
                       [arg_offset](const auto &ref) {
                         return ref.arg_offset == arg_offset;
                       });
      TI_ERROR_IF(
          found == host_ctx.acceleration_structure_ptrs.end() ||
              (!found->native_resource && (!found->owner || !found->handle)),
          "Vulkan acceleration-structure kernel argument is unbound");
      if (found->native_resource) {
        TI_ERROR_IF(&found->native_resource->device() != device_,
                    "Foreign native acceleration structure");
        found->native_resource->bind_for_kernel(bindings, bind.binding,
                                                current_cmdlist_.get());
      } else {
        found->owner->vulkan_bind_ray_kernel_resource(
            found->handle, bindings, bind.binding, current_cmdlist_.get());
      }
    }

    if (attribs.task_type == OffloadedTaskType::listgen) {
      for (auto &bind : attribs.buffer_binds) {
        if (bind.buffer.type == BufferType::ListGen) {
          // Bug D fix (forge 2026-05): only zero the count slot (4 bytes
          // at offset 0), not the entire 32MB listgen buffer. The listgen
          // kernel writes count via atomic_add starting from 0 and writes
          // entries to listgen[1 + slot] for each unique slot it claims;
          // the consuming struct_for only reads listgen[1..count], so any
          // stale data past `count` is unreachable. Filling the full 32MB
          // every dispatch was costing ~0.15ms per listgen task on
          // discrete GPUs (sparse warm 0.785 -> 0.539 ms expected).
          // FIXME: properly support multiple lists at distinct offsets.
          current_cmdlist_->buffer_fill(
              ti_kernel->get_buffer_bind(bind.buffer)->get_ptr(0),
              /*size=*/sizeof(uint32_t),
              /*data=*/0);
          if (dispatch_cache_) {
            current_cmdlist_->buffer_barrier(
                ti_kernel->get_buffer_bind(bind.buffer)->get_ptr(0),
                sizeof(uint32_t));
          } else {
            current_cmdlist_->buffer_barrier(
                *ti_kernel->get_buffer_bind(bind.buffer));
          }
        }
      }
    }

    current_cmdlist_->bind_pipeline(vp);
    RhiResult status = current_cmdlist_->bind_shader_resources(bindings);
    TI_ERROR_IF(status != RhiResult::success,
                "Resource binding error : RhiResult({})", status);

    std::string trace_name;
    std::optional<ScopedExternalProfilerAnnotation> annotation;
    if (!host_ctx.dispatch_label().empty()) {
      trace_name = make_labeled_task_name(
          attribs.name, attribs.task_id, host_ctx.dispatch_label());
      annotation.emplace(trace_name);
    }
    const bool measure = profiler_ && profiler_->sample();
    if (measure) {
      current_cmdlist_->begin_profiler_scope(
          trace_name.empty() ? attribs.name : trace_name);
    }

    status = current_cmdlist_->dispatch(group_x);

    if (measure) {
      current_cmdlist_->end_profiler_scope();
    }

    TI_ERROR_IF(status != RhiResult::success, "Dispatch error : RhiResult({})",
                status);
    ++current_cmdlist_dispatch_count_;
    mark_sparse_list_task_launched(attribs, resources);
    if (attribs.may_mutate_sparse_topology) {
      invalidate_sparse_list_cache(resources.mutation);
    }
    if (dispatch_cache_) {
      mark_task_writes(attribs);
    } else {
      current_cmdlist_->memory_barrier();
    }
  }

  // Keep context buffers used in this dispatch
  if (ti_kernel->get_args_buffer_size()) {
    if (ctx_buffer_pool_enabled()) {
      pending_pool_.push_back({std::move(args_buffer),
                               ti_kernel->get_args_buffer_size(),
                               AllocUsage::Uniform});
    } else {
      ctx_buffers_.push_back(std::move(args_buffer));
    }
  }
  if (ti_kernel->get_ret_buffer_size()) {
    if (ctx_buffer_pool_enabled()) {
      pending_pool_.push_back({std::move(ret_buffer),
                               ti_kernel->get_ret_buffer_size(),
                               AllocUsage::Storage});
    } else {
      ctx_buffers_.push_back(std::move(ret_buffer));
    }
  }

  // If we need to host sync, sync and remove in-flight references
  if (ctx_blitter) {
    insert_pending_dispatch_barriers();
    if (ctx_blitter->device_to_host(current_cmdlist_.get(), host_transfers,
                                    [this](CommandList *commands) {
                                      return submit_compute_commands(commands);
                                    })) {
      // The readback path may consume the submitted binary signal. Its host
      // synchronization already covers the producer; never wait it again.
      latest_compute_completion_.reset();
      current_cmdlist_ = nullptr;
      current_cmdlist_dispatch_count_ = 0;
      ctx_buffers_.clear();
      // R2.a: device_to_host internally syncs (wait_idle / submit_synced),
      // so all pool buffers are safe to recycle here.
      if (ctx_buffer_pool_enabled()) {
        recycle_pools_to_free();
      }
    }
  }

  // A pending graphics wait is an ordering dependency, not a flush boundary.
  // Let ordinary consumers share a command list; flush()/batch completion
  // attaches the wait once when that list is actually submitted.
  submit_current_cmdlist_if_timeout();
}

void GfxRuntime::GraphReplayExecutable::reset() {
  cached_prepared.clear();
  cached_prepare_key.clear();
  slots.clear();
  next_slot = 0;
  device = nullptr;
}

void GfxRuntime::GraphReplayExecutable::bind_device(Device *new_device) {
  if (device != new_device) {
    reset();
    device = new_device;
  }
}

bool GfxRuntime::GraphReplayExecutable::refresh_prepared_cache(
    const std::vector<uint64_t> &key,
    std::vector<PreparedDispatch> &prepared) {
  const bool cache_hit =
      cached_prepare_key == key && cached_prepared.size() == prepared.size();
  if (!cache_hit) {
    cached_prepared.clear();
    cached_prepared.resize(prepared.size());
    for (size_t i = 0; i < prepared.size(); ++i) {
      auto &cache = cached_prepared[i];
      auto &pd = prepared[i];
      cache.any_arrays.clear();
      for (const auto &array_arg : pd.kernel->runtime_array_args()) {
        const auto alloc_type =
            pd.host_ctx->device_allocation_type[array_arg.indices];
        if (alloc_type == LaunchContextBuilder::DevAllocType::kTexture ||
            alloc_type == LaunchContextBuilder::DevAllocType::kRWTexture ||
            alloc_type ==
                LaunchContextBuilder::DevAllocType::kTextureCollection ||
            alloc_type ==
                LaunchContextBuilder::DevAllocType::kAccelerationStructure) {
          continue;
        }
        DeviceAllocation devalloc = kDeviceNullAllocation;
        if (alloc_type == LaunchContextBuilder::DevAllocType::kDenseStorage) {
          devalloc =
              pd.host_ctx->get_resolved_dense_storage(array_arg.indices)
                  .allocation;
        } else {
          TI_ASSERT(alloc_type ==
                    LaunchContextBuilder::DevAllocType::kNdarray);
          auto data_it =
              pd.host_ctx->array_ptrs.find(array_arg.data_ptr_indices);
          TI_ASSERT(data_it != pd.host_ctx->array_ptrs.end() &&
                    data_it->second != nullptr);
          devalloc = *static_cast<DeviceAllocation *>(data_it->second);
        }
        cache.any_arrays[array_arg.indices] = devalloc;
        cache.any_arrays[array_arg.data_ptr_indices] = devalloc;

        if (alloc_type == LaunchContextBuilder::DevAllocType::kDenseStorage) {
          if (const auto *gradient =
                  pd.host_ctx->get_resolved_dense_storage_gradient(
                      array_arg.indices))
            cache.any_arrays[array_arg.grad_ptr_indices] = gradient->allocation;
        }

        if (alloc_type == LaunchContextBuilder::DevAllocType::kNdarray) {
          auto grad_it =
              pd.host_ctx->array_ptrs.find(array_arg.grad_ptr_indices);
          if (grad_it != pd.host_ctx->array_ptrs.end() &&
              grad_it->second != nullptr) {
            DeviceAllocation grad_alloc =
                *static_cast<DeviceAllocation *>(grad_it->second);
            cache.any_arrays[array_arg.grad_ptr_indices] = grad_alloc;
          }
        }
      }
    }
    cached_prepare_key = key;
  }
  for (size_t i = 0; i < prepared.size(); ++i) {
    prepared[i].any_arrays = &cached_prepared[i].any_arrays;
  }
  return cache_hit;
}

GfxRuntime::GraphReplayExecutable::Slot *
GfxRuntime::GraphReplayExecutable::acquire_ready_slot(
    const std::vector<uint64_t> &key,
    const std::vector<uint64_t> &structure_key,
    bool wait_on_saturation) {
  if (slots.empty()) {
    slots.resize(kReplaySlots);
  }

  auto ready = [](const Slot &slot) {
    return !slot.completion || slot.completion->is_ready();
  };
  auto select = [&](int preference) -> std::optional<size_t> {
    for (size_t i = 0; i < slots.size(); ++i) {
      const size_t candidate = (next_slot + i) % slots.size();
      const auto &slot = slots[candidate];
      if (!ready(slot)) {
        continue;
      }
      const bool matches =
          preference == 0
              ? slot.recorded && slot.key == key
              : preference == 1
                    ? slot.recorded && slot.structure_key == structure_key
                    : preference == 2 ? !slot.recorded : true;
      if (matches) {
        return candidate;
      }
    }
    return std::nullopt;
  };

  // Prefer exact replay, then descriptor-only patch, then an unused slot.
  // Re-recording a structurally unrelated ready slot is the last resort.
  for (int preference = 0; preference != 4; ++preference) {
    if (auto candidate = select(preference)) {
      next_slot = (*candidate + 1) % slots.size();
      return &slots[*candidate];
    }
  }

  if (wait_on_saturation) {
    // A compound structured submission can consume all fixed replay slots.
    // Waiting at the allocation boundary prevents a later invocation from
    // publishing a prefix of its chunks and then failing halfway through.
    // Key-based slot selection is not FIFO. The round-robin candidate can
    // belong to the open batch, whose fence cannot signal until submitted.
    // Flush only this prefix on saturation and leave the outer batch open.
    device->get_compute_stream()->flush_submission_batch();
    auto &oldest = slots[next_slot];
    if (oldest.completion && oldest.completion->wait()) {
      for (int preference = 0; preference != 4; ++preference) {
        if (auto candidate = select(preference)) {
          next_slot = (*candidate + 1) % slots.size();
          return &slots[*candidate];
        }
      }
    }
  }

  graph_replay_slot_saturation_fallbacks.fetch_add(
      1, std::memory_order_relaxed);
  return nullptr;
}

bool GfxRuntime::GraphReplayExecutable::ready_for_retirement() const {
  for (const auto &slot : slots) {
    if (slot.completion && !slot.completion->is_ready()) {
      return false;
    }
  }
  return true;
}

uint64_t
GfxRuntime::GraphReplayExecutable::known_persistent_argument_bytes() const {
  uint64_t bytes = 0;
  for (const auto &slot : slots) {
    for (size_t size : slot.args_buffer_sizes) {
      bytes += size;
    }
    bytes += slot.structured_control_bytes;
    bytes += slot.structured_observation_bytes;
  }
  return bytes;
}

void GfxRuntime::GraphReplayState::reset() {
  fixed_submit = {};
  fixed_gpu_timings.reset();
  fixed_snode_tree_ids.clear();
  fixed_graphics_pipelines.clear();
  fixed_ray_resources.clear();
  fixed_argument_bytes = 0;
  fixed_control_bytes = 0;
  fixed_secondary = false;
  executable.reset();
  attempts = 0;
  recorded = 0;
  replayed = 0;
  patched = 0;
  fallbacks = 0;
  structural_fallbacks = 0;
  runtime_mode_fallbacks = 0;
  slot_saturation_fallbacks = 0;
  effect_reads = 0;
  effect_writes = 0;
  dependency_barriers = 0;
  exit_barriers = 0;
  barrier_deferrals = 0;
  rar_elisions = 0;
  last_path = GraphReplayLastPath::none;
  last_fallback_reason = GraphReplayFallbackReason::none;
  diagnostics_enabled = false;
  retirement_requested = false;
  retirement_next = 0;
}

uint64_t GfxRuntime::GraphReplayExecutable::known_persistent_control_bytes()
    const {
  uint64_t bytes = 0;
  for (const auto &slot : slots)
    bytes += slot.structured_control_bytes + slot.structured_observation_bytes +
             std::count_if(slot.range_dispatches.begin(),
                           slot.range_dispatches.end(),
                           [](const auto &item) { return bool(item); }) *
                 RangeDispatch::kPacketBytes;
  return bytes;
}

std::unique_ptr<GraphReplayRegistration> GfxRuntime::register_graph_replay(
    uint64_t replay_token) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  TI_ASSERT(replay_token != 0);
  const uint64_t replay_key = next_graph_replay_registration_id_++;
  TI_ASSERT(replay_key != 0);
  return std::unique_ptr<GraphReplayRegistration>(
      new GraphReplayRegistration(graph_replay_registry_, replay_key));
}

bool GfxRuntime::owns_graph_replay_registration(
    const GraphReplayRegistration &registration) const {
  return registration.registry_.get() == graph_replay_registry_.get();
}

void GfxRuntime::collect_ready_graph_replays(std::size_t max_polls) {
  const std::size_t poll_count =
      std::min(max_polls, graph_replay_retirement_count_);
  for (std::size_t i = 0; i < poll_count; ++i) {
    const uint64_t replay_token = graph_replay_retirement_head_;
    TI_ASSERT(replay_token != 0);
    auto state = graph_replay_states_.find(replay_token);
    TI_ASSERT(state != graph_replay_states_.end());
    TI_ASSERT(state->second.retirement_requested);
    const uint64_t next = state->second.retirement_next;
    // Query before mutating the queue. If a backend readiness check throws,
    // the retirement remains discoverable and can be retried or released by
    // synchronize/reset instead of becoming a permanently orphaned state.
    if (!state->second.executable.ready_for_retirement()) {
      if (graph_replay_retirement_count_ > 1) {
        TI_ASSERT(next != 0 && graph_replay_retirement_tail_ != replay_token);
        auto tail = graph_replay_states_.find(graph_replay_retirement_tail_);
        TI_ASSERT(tail != graph_replay_states_.end());
        TI_ASSERT(tail->second.retirement_next == 0);
        tail->second.retirement_next = replay_token;
        graph_replay_retirement_head_ = next;
        graph_replay_retirement_tail_ = replay_token;
        state->second.retirement_next = 0;
      }
      continue;
    }
    graph_replay_retirement_head_ = next;
    --graph_replay_retirement_count_;
    if (graph_replay_retirement_count_ == 0) {
      graph_replay_retirement_head_ = 0;
      graph_replay_retirement_tail_ = 0;
    } else {
      TI_ASSERT(graph_replay_retirement_head_ != 0);
    }
    graph_replay_states_.erase(state);
  }
}

void GfxRuntime::retire_graph_replay(uint64_t replay_token) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  auto active = graph_replay_states_.find(replay_token);
  if (active == graph_replay_states_.end()) {
    return;
  }
  if (active->second.retirement_requested) {
    collect_ready_graph_replays(kGraphReplayRetirementPollBudget);
    return;
  }
  // Registration destruction reaches this path. Linking the state itself
  // avoids allocation and therefore remains safe under host-memory pressure.
  active->second.retirement_requested = true;
  active->second.retirement_next = 0;
  if (graph_replay_retirement_tail_ == 0) {
    TI_ASSERT(graph_replay_retirement_head_ == 0 &&
              graph_replay_retirement_count_ == 0);
    graph_replay_retirement_head_ = replay_token;
  } else {
    auto tail = graph_replay_states_.find(graph_replay_retirement_tail_);
    TI_ASSERT(tail != graph_replay_states_.end());
    TI_ASSERT(tail->second.retirement_next == 0);
    tail->second.retirement_next = replay_token;
  }
  graph_replay_retirement_tail_ = replay_token;
  ++graph_replay_retirement_count_;
  collect_ready_graph_replays(kGraphReplayRetirementPollBudget);
}

GraphReplayStats GfxRuntime::debug_graph_replay_stats(
    uint64_t replay_token) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  // A report can opt in before the first launch. Materialize only the tiny
  // host state here (not replay slots or GPU resources) so the next launch
  // observes diagnostics_enabled from its first attempt.
  auto [it, inserted] = graph_replay_states_.try_emplace(replay_token);
  (void)inserted;
  GraphReplayState &state = it->second;
  GraphReplayStats result{
      state.attempts,
      state.recorded,
      state.replayed,
      state.patched,
      state.fallbacks,
      state.structural_fallbacks,
      state.runtime_mode_fallbacks,
      state.slot_saturation_fallbacks,
      state.fixed_submit ? state.fixed_argument_bytes
                         : state.executable.known_persistent_argument_bytes(),
      state.effect_reads,
      state.effect_writes,
      state.dependency_barriers,
      state.exit_barriers,
      state.barrier_deferrals,
      state.rar_elisions,
      state.last_path,
      state.last_fallback_reason,
      state.fixed_secondary,
      state.fixed_submit ? state.fixed_control_bytes
                         : state.executable.known_persistent_control_bytes(),
  };
  state.diagnostics_enabled = true;
  return result;
}

GraphReplayStats GfxRuntime::snapshot_graph_replay_stats(
    uint64_t replay_token) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  const auto found = graph_replay_states_.find(replay_token);
  if (found == graph_replay_states_.end()) {
    return {};
  }
  const GraphReplayState &state = found->second;
  return GraphReplayStats{
      state.attempts,
      state.recorded,
      state.replayed,
      state.patched,
      state.fallbacks,
      state.structural_fallbacks,
      state.runtime_mode_fallbacks,
      state.slot_saturation_fallbacks,
      state.fixed_submit ? state.fixed_argument_bytes
                         : state.executable.known_persistent_argument_bytes(),
      state.effect_reads,
      state.effect_writes,
      state.dependency_barriers,
      state.exit_barriers,
      state.barrier_deferrals,
      state.rar_elisions,
      state.last_path,
      state.last_fallback_reason,
      state.fixed_secondary,
      state.fixed_submit ? state.fixed_control_bytes
                         : state.executable.known_persistent_control_bytes(),
  };
}

namespace {
DeviceAllocation resolved_graph_argpack(LaunchContextBuilder &context,
                                       const std::vector<int> &indices) {
  const auto kind = context.device_allocation_type.find(indices);
  const auto pointer = context.array_ptrs.find(indices);
  TI_ERROR_IF(kind == context.device_allocation_type.end() ||
                  kind->second !=
                      LaunchContextBuilder::DevAllocType::kResolvedArgPack ||
                  pointer == context.array_ptrs.end() || !pointer->second ||
                  context.argpack_ptrs.count(indices),
              "Prepared Vulkan ArgPack requires resolved immutable storage");
  return *static_cast<const DeviceAllocation *>(pointer->second);
}

// Completion alone does not make shader stores available to a host map.
// Cover the backing allocation once even when several output views share it.
// This is part of command recording, never the per-submit path.
void record_graph_host_reads(
    Device *device,
    const std::vector<GfxRuntime::GraphReplayExecutable::PreparedDispatch> &prepared,
    CommandList *commands) {
#ifdef TI_WITH_VULKAN
  auto *vk = dynamic_cast<vulkan::VulkanDevice *>(device);
  if (!vk)
    return;
  std::unordered_set<DeviceAllocationId> recorded;
  for (const auto &dispatch : prepared) {
    for (const auto &[key, allocation] : *dispatch.any_arrays) {
      if (allocation.device != device || !allocation.alloc_id ||
          !vk->allocation_host_readable(allocation) ||
          !recorded.insert(allocation.alloc_id).second)
        continue;
      commands->buffer_transition(
          allocation.get_ptr(), std::numeric_limits<std::size_t>::max(),
          {BufferBarrierStage::Compute, BufferBarrierAccess::ShaderWrite,
           BufferBarrierStage::Host, BufferBarrierAccess::HostRead});
    }
  }
#endif
}

void record_graph_argpack_reads(
    const GfxRuntime::GraphReplayExecutable::PreparedDispatch &dispatch,
    CommandList *commands,
    std::unordered_set<DeviceAllocationId> *recorded = nullptr) {
  for (const auto &indices : dispatch.kernel->runtime_argpack_args()) {
    const auto allocation = resolved_graph_argpack(*dispatch.host_ctx, indices);
    if (recorded && !recorded->insert(allocation.alloc_id).second)
      continue;
    // Immutable uniforms were uploaded on the cold path. Storage-buffer
    // barriers do not include uniform reads; encode this once per allocation.
    commands->buffer_transition(
        allocation.get_ptr(), std::numeric_limits<std::size_t>::max(),
        {BufferBarrierStage::Host | BufferBarrierStage::Transfer,
         BufferBarrierAccess::HostWrite | BufferBarrierAccess::TransferWrite,
         BufferBarrierStage::Compute, BufferBarrierAccess::UniformRead});
  }
}

bool bind_graph_task(GfxRuntime::GraphReplayExecutable::PreparedDispatch &pd,
                     int task_index,
                     ShaderResourceSet *bindings,
                     bool patch_existing,
                     DeviceAllocation *listgen = nullptr,
                     DeviceAllocation *global_tmps = nullptr,
                     DeviceAllocation *diagnostic = nullptr) {
  for (const auto &bind : pd.kernel->buffer_binding_plan(task_index)) {
    if (bind.binding < 0) {
      continue;
    }
    switch (bind.kind) {
      case CompiledTaichiKernel::BufferBindingKind::Skip:
        break;
      case CompiledTaichiKernel::BufferBindingKind::StaticRw: {
        const auto *allocation =
            global_tmps && bind.buffer.type ==
                               spirv::TaskAttributes::BufferType::GlobalTmps
                ? global_tmps
            : diagnostic && bind.buffer.type ==
                                spirv::TaskAttributes::BufferType::HashOverflow
                ? diagnostic
                : bind.static_alloc;
        bindings->rw_buffer(bind.binding,
                            allocation ? *allocation : kDeviceNullAllocation);
        break;
      }
      case CompiledTaichiKernel::BufferBindingKind::StaticLookupRw: {
        auto *allocation =
            listgen && bind.buffer.type ==
                           spirv::TaskAttributes::BufferType::ListGen
                ? listgen
                : pd.kernel->get_buffer_bind(bind.buffer);
        bindings->rw_buffer(bind.binding,
                            allocation ? *allocation : kDeviceNullAllocation);
        break;
      }
      case CompiledTaichiKernel::BufferBindingKind::ExtArrRw:
        if (const auto *binding =
                pd.host_ctx->find_resolved_dense_storage_buffer(
                    bind.buffer.root_id)) {
          bind_descriptor_array(bindings, bind.binding, *binding,
                                pd.kernel->ti_kernel_attribs()
                                    .ctx_attribs.descriptor_array_offsets);
        } else {
          bindings->rw_buffer(bind.binding,
                              pd.any_arrays->at(bind.buffer.root_id));
        }
        break;
      case CompiledTaichiKernel::BufferBindingKind::Args:
        bindings->buffer(bind.binding, pd.args_buffer ? *pd.args_buffer
                                                      : kDeviceNullAllocation);
        break;
      case CompiledTaichiKernel::BufferBindingKind::ArgPack:
        bindings->buffer(bind.binding,
                         resolved_graph_argpack(*pd.host_ctx, bind.buffer.root_id));
        break;
      case CompiledTaichiKernel::BufferBindingKind::RetsRw:
        TI_ASSERT(pd.host_ctx->prepared_result);
        bindings->rw_buffer(bind.binding,
                            pd.host_ctx->prepared_result->allocation());
        break;
      case CompiledTaichiKernel::BufferBindingKind::ChunkedRwArray:
        TI_ERROR_IF(!bind.chunk_array ||
                        bind.chunk_array->size() != bind.chunk_count,
                    "Prepared sparse allocator descriptor count changed");
        bindings->rw_buffer_array(bind.binding, *bind.chunk_array);
        break;
    }
  }
  return bindings->prepare_for_replay(patch_existing) == RhiResult::success;
}

RhiResult record_graph_dispatch(CommandList *commands,
                                DevicePtr packet,
                                int groups) {
  if (packet == kDeviceNullPtr) {
    return commands->dispatch(groups);
  }
  commands->buffer_transition(
      packet, 3 * sizeof(std::uint32_t),
      {BufferBarrierStage::Transfer | BufferBarrierStage::Compute,
       BufferBarrierAccess::TransferWrite | BufferBarrierAccess::ShaderWrite,
       BufferBarrierStage::IndirectCommand,
       BufferBarrierAccess::IndirectCommandRead});
  const auto status = commands->dispatch_indirect(packet);
  commands->buffer_transition(
      packet, 3 * sizeof(std::uint32_t),
      {BufferBarrierStage::IndirectCommand,
       BufferBarrierAccess::IndirectCommandRead, BufferBarrierStage::Compute,
       BufferBarrierAccess::ShaderRead | BufferBarrierAccess::ShaderWrite});
  return status;
}

void validate_range_dispatch_selection(
    Device *device,
    CompiledTaichiKernel &kernel,
    const std::vector<uint32_t> &indices,
    DevicePtr call_packet) {
  if (indices.empty())
    return;
  TI_ERROR_IF(device->arch() != Arch::vulkan,
              "Device range recording currently requires Vulkan");
  TI_ERROR_IF(call_packet != kDeviceNullPtr,
              "Per-task range selection cannot share a call-wide packet");
  RangeDispatch::validate_selection(kernel.ti_kernel_attribs(), indices, kGtmpBufferSize);
  for (auto index : indices) {
    TI_ERROR_IF(kernel.task_uses_listgen_buffer(index),
                "Device range dispatch cannot borrow sparse traversal state");
  }
}

void prepare_range_dispatches(
    Device &device,
    const std::vector<GfxRuntime::GraphReplayExecutable::PreparedDispatch> &prepared,
    GfxRuntime::GraphReplayExecutable::Slot &slot,
    DeviceAllocation *private_tmps) {
  // Called only while constructing or recapturing a retired slot. Preserve
  // global task indexing without adding a per-replay registry or lookup.
  std::vector<std::unique_ptr<RangeDispatch>> result;
  if (std::none_of(prepared.begin(), prepared.end(), [](const auto &pd) {
        return !pd.device_range_tasks.empty();
      })) {
    slot.range_dispatches.clear();
    return;
  }
  for (const auto &pd : prepared) {
    const auto &tasks = pd.kernel->ti_kernel_attribs().tasks_attribs;
    const auto base = result.size();
    result.resize(base + tasks.size());
    if (pd.device_range_tasks.empty())
      continue;
    auto *temporary = private_tmps ? private_tmps : pd.kernel->get_buffer_bind(
        spirv::TaskAttributes::BufferInfo(spirv::TaskAttributes::BufferType::GlobalTmps));
    TI_ERROR_IF(!temporary, "Device range dispatch has no task workspace");
    for (auto index : pd.device_range_tasks)
      result[base + index] = std::make_unique<RangeDispatch>(
          device, tasks[index], *temporary, kGtmpBufferSize);
  }
  slot.range_dispatches = std::move(result);
}
}  // namespace

struct GfxRuntime::FixedSparseReplayResources {
  bool uses_listgen{false};
  bool writes_listgen{false};
  bool self_contained_lists{true};
  bool unknown_mutation{false};
  size_t listgen_entries{0};
  size_t private_list_bytes{0};
  std::vector<int> mutated_trees;
  std::shared_ptr<DeviceAllocationGuard> listgen;
  std::vector<SparseTreeAdmission::PinnedUse> tree_uses;

  void include(const CompiledTaichiKernel &kernel) {
    tree_uses.insert(tree_uses.end(), kernel.sparse_tree_uses().begin(),
                     kernel.sparse_tree_uses().end());
    const auto &tasks = kernel.ti_kernel_attribs().tasks_attribs;
    bool generated = false;
    for (std::size_t i = 0; i < tasks.size(); ++i) {
      const bool writer = tasks[i].task_type == OffloadedTaskType::listgen;
      const bool binding = kernel.task_uses_listgen_buffer(i);
      TI_ERROR_IF(writer && !binding,
                  "Prepared Vulkan list generation requires a list buffer");
      uses_listgen |= binding;
      writes_listgen |= writer;
      generated |= writer;
      // A complete compiled traversal produces its own list before reading
      // it. An incomplete/imported task sequence may instead consume the
      // ordinary resident list; preserve that binding rather than replacing
      // it with uninitialized private storage. Check each kernel separately,
      // including kernels that appear inside conditional/loop recordings.
      self_contained_lists &= !binding || generated;
      if (tasks[i].may_mutate_sparse_topology) {
        const auto mutation = kernel.sparse_task_resources(i).mutation;
        if (mutation.valid())
          mutated_trees.push_back(mutation.tree_id);
        else
          unknown_mutation = true;
      }
    }
    listgen_entries =
        std::max(listgen_entries, kernel.required_listgen_capacity_entries());
  }
};

void GfxRuntime::prepare_fixed_sparse_resources(
    FixedSparseReplayResources &resources,
    std::vector<std::shared_ptr<void>> &owners) {
  if (resources.uses_listgen) {
    if (resources.self_contained_lists) {
      TI_ERROR_IF(resources.listgen_entries >
                      std::numeric_limits<size_t>::max() / sizeof(uint32_t) - 1,
                  "Prepared Vulkan list storage size overflows");
      resources.private_list_bytes =
          (resources.listgen_entries + 1) * sizeof(uint32_t);
      auto [buffer, status] =
          device_->allocate_memory_unique({resources.private_list_bytes, false,
                                           false, false, AllocUsage::Storage});
      TI_ERROR_IF(status != RhiResult::success,
                  "Prepared Vulkan private list allocation failed");
      resources.listgen = std::move(buffer);
      // Each recorded listgen clears the count and writes all reachable
      // entries. No cold upload or default-queue initialization is required.
    } else {
      ensure_listgen_capacity_entries(resources.listgen_entries,
                                      "fixed Graph preparation");
      TI_ERROR_IF(!listgen_buffer_,
                  "Prepared Vulkan list buffer is unavailable");
      resources.listgen = listgen_buffer_;
    }
    owners.push_back(resources.listgen);
  }
  auto &trees = resources.mutated_trees;
  std::sort(trees.begin(), trees.end());
  trees.erase(std::unique(trees.begin(), trees.end()), trees.end());
}

void GfxRuntime::attach_fixed_sparse_resources(
    GraphReplayState &state,
    FixedSparseReplayResources resources) {
  TI_ERROR_IF(
      resources.private_list_bytes > std::numeric_limits<uint64_t>::max() -
                                         state.fixed_control_bytes ||
          resources.private_list_bytes >
              std::numeric_limits<uint64_t>::max() - state.fixed_argument_bytes,
      "Prepared Vulkan workspace size overflows");
  // The existing Graph statistics report a total plus its control/workspace
  // subset. FixedExecution subtracts that subset to expose argument bytes.
  state.fixed_argument_bytes += resources.private_list_bytes;
  state.fixed_control_bytes += resources.private_list_bytes;
  // Aggregate once at preparation. Replay checks one permit, independent of
  // the number of dispatches, roots, allocator pools and chunks in the graph.
  auto permit = resources.tree_uses.empty()
                    ? nullptr
                    : shared_sparse_admission_->prepare(resources.tree_uses);
  if ((resources.uses_listgen && !resources.private_list_bytes) ||
      resources.unknown_mutation || !resources.mutated_trees.empty()) {
    state.fixed_submit = [this, launch = std::move(state.fixed_submit),
                          resources = std::move(resources)] {
      const bool uses_current_list =
          resources.listgen && resources.listgen == listgen_buffer_;
      if (uses_current_list)
        listgen_buffer_used_ = true;
      // Complete fixed traversals use private lists. Incomplete task sequences
      // may still overwrite the ordinary list; topology changes must invalidate
      // its active set regardless of which list allocation the recording uses.
      // Other cached entries cannot be reused without first becoming
      // resident, so no map walk or descendant discovery is needed here.
      if ((uses_current_list && resources.writes_listgen) ||
          resources.unknown_mutation ||
          (resident_sparse_list_snode_id_.valid() &&
           std::binary_search(resources.mutated_trees.begin(),
                              resources.mutated_trees.end(),
                              resident_sparse_list_snode_id_.tree_id)))
        resident_sparse_list_snode_id_ = {};
      launch();
    };
  }
  if (permit) {
    state.fixed_submit = [permit, launch = std::move(state.fixed_submit)] {
      permit->submit(launch);
    };
  }
}

std::unique_ptr<GraphReplayRegistration> GfxRuntime::prepare_fixed_graph(
    const std::vector<GraphRecordingOperation> &operations,
    std::vector<std::shared_ptr<void>> owners,
    std::vector<int> snode_tree_ids,
    bool independent_graphics,
    std::shared_ptr<std::vector<std::pair<std::string, StreamGpuTiming>>> *timings) {
  // On a cold failure release the host API lock before registration retirement
  // (registry -> runtime is also the order used by reset and late destruction).
  auto registration = register_graph_replay(1);
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  auto state = record_fixed_graph(operations, std::move(owners),
                                  std::move(snode_tree_ids),
                                  independent_graphics, timings != nullptr);
  if (timings)
    *timings = state.fixed_gpu_timings;
  graph_replay_states_.emplace(registration->replay_key(), std::move(state));
  return registration;
}

std::unique_ptr<GraphReplayRegistration> GfxRuntime::prepare_parameterized_graph(
    const std::vector<GraphRecordingOperation> &operations,
    const std::shared_ptr<FixedGraphParameters> &parameters) {
  auto registration = register_graph_replay(1);
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  auto state = record_fixed_graph(operations, {}, {}, false, false, {}, {}, {}, parameters);
  graph_replay_states_.emplace(registration->replay_key(), std::move(state));
  return registration;
}

std::shared_ptr<GfxRuntime::FixedGraphWorkspace>
GfxRuntime::create_fixed_graph_workspace() {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  if (!sparse_diagnostic_collector_)
    sparse_diagnostic_collector_ =
        std::make_shared<SparseDiagnosticCollector>();
  return std::shared_ptr<FixedGraphWorkspace>(
      new FixedGraphWorkspace(device_, random_seed_,
                              sparse_diagnostic_collector_));
}

void GfxRuntime::prepare_fixed_private_image(
    const std::shared_ptr<FixedGraphWorkspace> &workspace,
    DeviceAllocation image,
    ImageLayout boundary,
    std::shared_ptr<void> owner) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  TI_ERROR_IF(!workspace || workspace->device_ != device_ ||
                  workspace->initialization_recorded_ || !owner ||
                  image.device != device_ || !image.alloc_id ||
                  workspace->shared_image_uses_.count(image.alloc_id) ||
                  (boundary != ImageLayout::shader_read &&
                   boundary != ImageLayout::shader_read_write),
              "Private Graph images require an owned allocation and shader boundary");
  const auto found = last_image_layouts_.find(image.alloc_id);
  TI_ERROR_IF(found == last_image_layouts_.end(),
              "Private Graph image is not registered on this device");
  const auto [entry, inserted] = workspace->private_images_.emplace(
      image.alloc_id, FixedGraphWorkspace::PrivateImage{
          image, found->second, boundary, std::move(owner)});
  TI_ERROR_IF(!inserted && entry->second.boundary != boundary,
              "Private Graph image boundary differs between phases");
}

void GfxRuntime::prepare_fixed_acceleration_structure(
    const std::shared_ptr<FixedGraphWorkspace> &workspace,
    std::shared_ptr<NativeAccelerationStructure> resource) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  TI_ERROR_IF(!workspace || workspace->device_ != device_ || !resource ||
                  &resource->device() != device_ ||
                  (workspace->initialization_recorded_ &&
                   !workspace->qualified_as_.count(resource.get())),
              "Graph acceleration structure must be qualified before workspace sealing");
  const auto *identity = resource.get();
  workspace->qualified_as_.emplace(identity, std::move(resource));
}

std::size_t GfxRuntime::FixedGraphWorkspace::bytes() const {
  return (global_tmps_ ? kGtmpBufferSize : 0) +
         diagnostics_.size() * kHashOverflowBufferSize;
}

DeviceAllocation *GfxRuntime::FixedGraphWorkspace::diagnostic_buffer(
    const CompiledTaichiKernel &kernel) const {
  const auto *source = kernel.get_buffer_bind(BufferType::HashOverflow);
  if (!source)
    return nullptr;
  const auto found = diagnostics_.find(source->alloc_id);
  return found == diagnostics_.end() ? nullptr : found->second.buffer.get();
}

std::size_t GfxRuntime::SparseDiagnosticSnapshot::bytes() const {
  return sources_.size() * kHashOverflowBufferSize;
}

void GfxRuntime::SparseDiagnosticSnapshot::observe() {
  void *mapped = nullptr;
  auto *device = storage_->device;
  TI_ERROR_IF(device->map(*storage_, &mapped) != RhiResult::success,
              "Cannot map completed sparse diagnostic snapshot");
  // No logical error is thrown here: it must not quarantine an otherwise
  // completed execution or prevent safe loan retirement. The existing sync
  // diagnostic boundary reports the immutable host copy.
  for (std::size_t i = 0; i < sources_.size(); ++i) {
    SparseDiagnosticCollector::Record record;
    std::memcpy(record.words.data(),
                static_cast<const char *>(mapped) + i * kHashOverflowBufferSize,
                kHashOverflowBufferSize);
    const auto &source = sources_[i];
    record.trees = source.trees;
    if (source.root >= 0) {
      record.words[1] = source.root;
      record.words[2] = source.snode;
      record.words[5] = uint32_t(spirv::SparseOverflowKind::Hash);
    }
    collector_->publish(std::move(record));
  }
  device->unmap(*storage_);
}

std::shared_ptr<GfxRuntime::SparseDiagnosticSnapshot>
GfxRuntime::FixedGraphWorkspace::record_diagnostic_snapshot(
    CommandList &commands) const {
  if (!has_sparse_diagnostics())
    return {};
  const auto count = diagnostics_.size() + hash_watches_.size();
  TI_ERROR_IF(count < diagnostics_.size() ||
                  count > std::numeric_limits<std::size_t>::max() /
                              kHashOverflowBufferSize,
              "Sparse diagnostic snapshot size overflows");
  auto result = std::make_shared<SparseDiagnosticSnapshot>();
  auto [buffer, status] = device_->allocate_memory_unique(
      {count * kHashOverflowBufferSize, false, true, false, AllocUsage::None});
  TI_ERROR_IF(status != RhiResult::success,
              "Cannot allocate sparse diagnostic snapshot");
  result->storage_ = std::move(buffer);
  result->collector_ = diagnostic_collector_;
  result->sources_.reserve(count);
  const auto prepare_target = [&](DevicePtr target) {
    commands.buffer_transition(
        target, kHashOverflowBufferSize,
        {BufferBarrierStage::Host | BufferBarrierStage::Transfer,
         BufferBarrierAccess::HostRead | BufferBarrierAccess::TransferWrite,
         BufferBarrierStage::Transfer, BufferBarrierAccess::TransferWrite});
  };
  const auto copy = [&](DevicePtr target, DevicePtr source, std::size_t bytes) {
    commands.buffer_transition(
        source, bytes,
        {BufferBarrierStage::Compute | BufferBarrierStage::Transfer,
         BufferBarrierAccess::ShaderWrite | BufferBarrierAccess::TransferWrite,
         BufferBarrierStage::Transfer, BufferBarrierAccess::TransferRead});
    commands.buffer_copy(target, source, bytes);
    commands.buffer_transition(
        source, bytes,
        {BufferBarrierStage::Transfer, BufferBarrierAccess::TransferRead,
         BufferBarrierStage::Compute,
         BufferBarrierAccess::ShaderRead | BufferBarrierAccess::ShaderWrite});
  };
  const auto finish_target = [&](DevicePtr target) {
    commands.buffer_transition(
        target, kHashOverflowBufferSize,
        {BufferBarrierStage::Transfer, BufferBarrierAccess::TransferWrite,
         BufferBarrierStage::Host, BufferBarrierAccess::HostRead});
  };
  for (const auto &[id, diagnostic] : diagnostics_) {
    const auto source = diagnostic.buffer->get_ptr();
    const auto target = result->storage_->get_ptr(result->bytes());
    prepare_target(target);
    copy(target, source, kHashOverflowBufferSize);
    finish_target(target);
    result->sources_.push_back({diagnostic.trees});
  }
  for (const auto &watch : hash_watches_) {
    const auto offset = result->bytes();
    const auto target = result->storage_->get_ptr(offset);
    prepare_target(target);
    commands.buffer_fill(target, kHashOverflowBufferSize, 0);
    commands.buffer_barrier(target, kHashOverflowBufferSize);
    copy(target, watch.count, sizeof(uint32_t));
    copy(result->storage_->get_ptr(offset + 3 * sizeof(uint32_t)), watch.active,
         sizeof(uint32_t));
    if (watch.tombstone != kDeviceNullPtr)
      copy(result->storage_->get_ptr(offset + 4 * sizeof(uint32_t)),
           watch.tombstone, sizeof(uint32_t));
    finish_target(target);
    result->sources_.push_back({{}, watch.root, watch.snode});
  }
  return result;
}

void GfxRuntime::FixedGraphWorkspace::record_initialization(
    CommandList &commands) {
  TI_ERROR_IF(initialization_recorded_,
              "Fixed Graph workspace initialization was already recorded");
  if (global_tmps_) {
    initialize_global_temporaries(commands, *global_tmps_, random_seed_);
    commands.memory_barrier();
  }
  for (const auto &[id, diagnostic] : diagnostics_) {
    commands.buffer_fill(diagnostic.buffer->get_ptr(), kHashOverflowBufferSize,
                         0);
    commands.buffer_barrier(diagnostic.buffer->get_ptr(),
                            kHashOverflowBufferSize);
  }
  for (const auto &[id, image] : private_images_)
    if (image.initial != image.boundary)
      commands.image_transition(image.allocation, image.initial, image.boundary);
  initialization_recorded_ = true;
}

std::shared_ptr<GfxRuntime::GraphReplayExecutable::Slot>
GfxRuntime::prepare_fixed_commands(
    const std::vector<GraphRecordingOperation> &operations,
    std::unique_ptr<CommandList> commands,
    const std::shared_ptr<FixedGraphWorkspace> &workspace,
    std::vector<std::shared_ptr<void>> owners,
    std::vector<int> snode_tree_ids) {
  TI_ERROR_IF(!commands || !workspace || workspace->device_ != device_,
              "Detached Graph requires owned commands and same-device workspace");
  auto payload = std::make_shared<GraphReplayExecutable::Slot>();
  record_fixed_graph(operations, std::move(owners), std::move(snode_tree_ids),
                     false, false, payload, std::move(commands), workspace);
  return payload;
}

void GfxRuntime::bind_graph_task_images(
    const GraphReplayExecutable::PreparedDispatch &pd,
    int task_index,
    ShaderResourceSet *resources,
    const std::function<void(DeviceAllocation, ImageLayout)> &record_image_use) {
  std::unordered_map<DeviceAllocationId, ImageLayout> task_images;
  const auto &task = pd.kernel->ti_kernel_attribs().tasks_attribs[task_index];
  for (const auto &bind : task.texture_binds) {
    const auto collection =
        pd.host_ctx->texture_collections.find(bind.arg_id);
    if (collection != pd.host_ctx->texture_collections.end()) {
      TI_ERROR_IF(bind.is_storage || collection->second.empty(),
                  "Prepared Vulkan Graph TextureCollection must be a "
                  "nonempty sampled-image descriptor array");
      std::vector<ImageSamplerConfig> samplers;
      samplers.reserve(collection->second.size());
      for (const auto image : collection->second) {
        TI_ERROR_IF(image.device != device_ ||
                        last_image_layouts_.find(image.alloc_id) ==
                            last_image_layouts_.end(),
                    "Prepared Vulkan Graph TextureCollection member is "
                    "not owned by this device");
        const auto [usage, inserted] =
            task_images.emplace(image.alloc_id, ImageLayout::shader_read);
        TI_ERROR_IF(!inserted &&
                        usage->second != ImageLayout::shader_read,
                    "Prepared Vulkan Graph cannot bind one image as both "
                    "sampled and storage in the same task");
        record_image_use(image, ImageLayout::shader_read);
        const auto sampler = image_sampler_configs_.find(image.alloc_id);
        TI_ERROR_IF(sampler == image_sampler_configs_.end(),
                    "Prepared Vulkan Graph TextureCollection member has "
                    "no sampler configuration");
        TI_ERROR_IF(bind.uses_sampling && sampler->second.compare_op >= 0,
                    "TextureCollection does not support comparison sampling");
        samplers.push_back(sampler->second);
      }
      resources->image_array(bind.binding, collection->second, samplers);
      continue;
    }
    const auto found = pd.host_ctx->array_ptrs.find(bind.arg_id);
    TI_ERROR_IF(found == pd.host_ctx->array_ptrs.end() || !found->second,
                "Prepared Vulkan Graph image is unbound");
    const auto image = *static_cast<DeviceAllocation *>(found->second);
    TI_ERROR_IF(image.device != device_ ||
                    last_image_layouts_.find(image.alloc_id) ==
                        last_image_layouts_.end(),
                "Prepared Vulkan Graph image is not owned by this device");
    const auto layout = bind.is_storage ? ImageLayout::shader_read_write
                                        : ImageLayout::shader_read;
    const auto [usage, inserted] = task_images.emplace(image.alloc_id, layout);
    TI_ERROR_IF(!inserted && usage->second != layout,
                "Prepared Vulkan Graph cannot bind one image as both sampled "
                "and storage in the same task");
    record_image_use(image, layout);
    if (bind.is_storage) {
      resources->rw_image(bind.binding, image, bind.lod);
    } else {
      TI_ERROR_IF(bind.uses_sampling && bind.comparison !=
                      (image_sampler_configs_.at(image.alloc_id).compare_op >= 0),
                  "Texture sampling operation and sampler compare_op do not match");
      resources->image(bind.binding, image,
                        image_sampler_configs_.at(image.alloc_id));
    }
  }
}

void GfxRuntime::prepare_detached_kernel_workspace(
    const CompiledTaichiKernel &kernel,
    const LaunchContextBuilder &context,
    const std::shared_ptr<FixedGraphWorkspace> &workspace) {
  TI_ERROR_IF(!workspace || workspace->device_ != device_,
              "Detached Graph requires same-device workspace");
  bool uses_global_tmps = false;
  bool uses_diagnostics = false;
  const auto loan = std::atomic_load(&workspace->shared_sparse_);
  for (const auto &use : kernel.sparse_tree_uses()) {
    TI_ERROR_IF(!loan || !loan->ready() ||
                    std::find(workspace->shared_sparse_identities_.begin(),
                              workspace->shared_sparse_identities_.end(),
                              use.use.resource) ==
                        workspace->shared_sparse_identities_.end(),
                "Detached Graph requires the selected SNode storage loan");
  }
  const auto &tasks = kernel.ti_kernel_attribs().tasks_attribs;
  for (std::size_t i = 0; i < tasks.size(); ++i) {
    TI_ERROR_IF(tasks[i].may_mutate_sparse_topology &&
                    kernel.sparse_tree_uses().empty(),
                "Detached sparse mutation requires a declared tree closure");
    for (const auto &bind : tasks[i].acceleration_structure_binds) {
      const int offset = context.args_type->get_element_offset(bind.arg_id);
      const auto found = std::find_if(
          context.acceleration_structure_ptrs.begin(),
          context.acceleration_structure_ptrs.end(),
          [offset](const auto &ref) { return ref.arg_offset == offset; });
      TI_ERROR_IF(found == context.acceleration_structure_ptrs.end() ||
                      found->owner || found->handle || !found->native_resource ||
                      !workspace->qualified_as_.count(found->native_resource),
                  "Detached Graph acceleration structure requires its qualified owner");
    }
    for (const auto &bind : kernel.buffer_binding_plan(i)) {
      using BufferType = spirv::TaskAttributes::BufferType;
      uses_global_tmps |= bind.buffer.type == BufferType::GlobalTmps;
      uses_diagnostics |= bind.buffer.type == BufferType::HashOverflow;
      workspace->has_field_dependencies_ |=
          bind.buffer.type == BufferType::Root;
      TI_ERROR_IF((bind.buffer.type == BufferType::ListGen ||
                   bind.buffer.type == BufferType::HashOverflow ||
                   bind.buffer.type == BufferType::NodeAllocatorPool) &&
                      kernel.sparse_tree_uses().empty(),
                  "Detached sparse state requires a declared tree closure");
    }
  }
  if (uses_diagnostics && !workspace->diagnostic_buffer(kernel)) {
    TI_ERROR_IF(
        workspace->initialization_recorded_,
        "Fixed Graph workspace was sealed before diagnostic preparation");
    const auto *source = kernel.get_buffer_bind(BufferType::HashOverflow);
    TI_ERROR_IF(!source, "Sparse diagnostic source is unavailable");
    auto [buffer, result] = device_->allocate_memory_unique(
        {kHashOverflowBufferSize, false, false, false, AllocUsage::Storage});
    TI_ERROR_IF(result != RhiResult::success,
                "Fixed Graph private diagnostic allocation failed");
    workspace->diagnostics_.emplace(
        source->alloc_id, FixedGraphWorkspace::PrivateDiagnostic{
                              std::move(buffer), kernel.diagnostic_trees()});
  }
  if (uses_global_tmps && !workspace->global_tmps_) {
    TI_ERROR_IF(workspace->initialization_recorded_,
                "Fixed Graph workspace was sealed before temporary storage preparation");
    auto [buffer, result] = device_->allocate_memory_unique(
        {kGtmpBufferSize, false, false, false, AllocUsage::Storage});
    TI_ERROR_IF(result != RhiResult::success,
                "Fixed Graph private temporary allocation failed");
    workspace->global_tmps_ = std::move(buffer);
  }
}

#ifdef TI_WITH_VULKAN
namespace {
// All mutable arguments belong to private uniform buffers of this recording.
// Prepare their disjoint word ranges once. Each submit embeds the live values
// in its primary command buffer, including when a previous replay is in flight.
auto prepare_uniform_updates(
    vulkan::VulkanDevice &device,
    const GfxRuntime::GraphReplayExecutable::Slot &slot,
    const GfxRuntime::FixedGraphParameters &parameters) {
  struct Word {
    size_t slot;
    unsigned shift;
  };
  struct Range {
    VkBuffer buffer;
    size_t offset, first, count;
  };
  std::vector<Word> words;
  std::vector<Range> ranges;
  std::vector<vkapi::IVkBuffer> buffers;
  std::vector<VkBufferMemoryBarrier> before, after;
  TI_ERROR_IF(parameters.patches.size() != slot.args_buffers.size(),
              "Vulkan Graph parameter dispatch count mismatch");
  for (size_t i = 0; i < parameters.patches.size(); ++i) {
    if (parameters.patches[i].empty())
      continue;
    const auto size = slot.args_buffer_sizes[i];
    std::map<size_t, Word> layout;
    for (const auto &patch : parameters.patches[i]) {
      TI_ERROR_IF(
          patch.slot >= parameters.values->size() ||
              (patch.bytes != 4 && patch.bytes != 8) ||
              patch.argument_offset % 4 || patch.argument_offset > size ||
              patch.bytes > size - patch.argument_offset,
          "Vulkan Graph parameter is outside the compiled argument buffer");
      for (size_t j = 0; j < patch.bytes; j += 4)
        layout[patch.argument_offset + j] = {patch.slot, unsigned(8 * j)};
    }
    const auto buffer = device.get_vkbuffer(*slot.args_buffers[i]);
    buffers.push_back(buffer);
    VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex =
        VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = buffer->buffer;
    barrier.offset = layout.begin()->first;
    barrier.size = layout.rbegin()->first + 4 - barrier.offset;
    barrier.srcAccessMask =
        VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    before.push_back(barrier);
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_UNIFORM_READ_BIT;
    after.push_back(barrier);
    for (const auto &[offset, source] : layout) {
      // vkCmdUpdateBuffer accepts up to 64 KiB. Gaps can contain immutable
      // arguments or padding and must never be overwritten.
      if (ranges.empty() || ranges.back().buffer != buffer->buffer ||
          ranges.back().offset + ranges.back().count * 4 != offset ||
          ranges.back().count == 65536 / 4)
        ranges.push_back({buffer->buffer, offset, words.size(), 0});
      ++ranges.back().count;
      words.push_back(source);
    }
  }
  std::vector<uint32_t> data(words.size());
  return [values = parameters.values,
          data = std::move(data), words = std::move(words),
          ranges = std::move(ranges), buffers = std::move(buffers),
          before = std::move(before),
          after = std::move(after)](CommandList *list) mutable {
    if (ranges.empty())
      return;
    auto cmd =
        static_cast<vulkan::VulkanCommandList *>(list)->vk_command_buffer();
    cmd->refs.insert(cmd->refs.end(), buffers.begin(), buffers.end());
    const auto &vk = cmd->device.functions();
    vk.vkCmdPipelineBarrier(
        cmd->buffer,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, uint32_t(before.size()),
        before.data(), 0, nullptr);
    for (size_t i = 0; i < words.size(); ++i)
      data[i] = uint32_t((*values)[words[i].slot] >> words[i].shift);
    for (const auto &range : ranges)
      vk.vkCmdUpdateBuffer(cmd->buffer, range.buffer, range.offset,
                           range.count * 4, data.data() + range.first);
    vk.vkCmdPipelineBarrier(cmd->buffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr,
                            uint32_t(after.size()), after.data(), 0, nullptr);
  };
}
}  // namespace
#endif

GfxRuntime::GraphReplayState GfxRuntime::record_fixed_graph(
    const std::vector<GraphRecordingOperation> &operations,
    std::vector<std::shared_ptr<void>> owners,
    std::vector<int> snode_tree_ids,
    bool independent_graphics,
    bool timings,
    std::shared_ptr<GraphReplayExecutable::Slot> detached,
    std::unique_ptr<CommandList> commands,
    const std::shared_ptr<FixedGraphWorkspace> &workspace,
    const std::shared_ptr<FixedGraphParameters> &parameters) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  TI_ERROR_IF(
      operations.empty() || profiler_ || dispatch_cache_,
      "Prepared Vulkan Graph requires nonempty uninstrumented commands");
  // Build transactionally before publishing a registration. No mathematical
  // dispatch occurs here; sparse capacity growth may initialize a new buffer.
  GraphReplayState state;
  if (timings) {
    state.fixed_gpu_timings =
        std::make_shared<std::vector<std::pair<std::string, StreamGpuTiming>>>();
  }
  auto &executable = state.executable;
  executable.bind_device(device_);
  auto payload = detached ? detached : std::make_shared<GraphReplayExecutable::Slot>();
  auto &slot = *payload;
  auto image_owners = std::make_shared<std::vector<std::shared_ptr<void>>>(owners);
  slot.retained_owners = std::move(owners);
  std::vector<SharedImageAdmission<RuntimeCompletion>::PinnedUse> image_uses;
  for (const int tree_id : snode_tree_ids) {
    TI_ERROR_IF(tree_id < 0 ||
                    static_cast<std::size_t>(tree_id) >= root_buffers_.size() ||
                    !root_buffers_[tree_id],
                "Prepared Vulkan Graph SNodeTree root {} is unavailable", tree_id);
    slot.retained_owners.push_back(root_buffers_[tree_id]);
  }
  state.fixed_snode_tree_ids = std::move(snode_tree_ids);
  const bool graphics_queue = std::any_of(
      operations.begin(), operations.end(),
      [](const auto &operation) { return operation.graphics_queue; });
  auto *graphics_device =
      graphics_queue ? dynamic_cast<GraphicsDevice *>(device_) : nullptr;
  TI_ERROR_IF(graphics_queue && !graphics_device,
              "Prepared mixed Graph requires a graphics device");
  if (detached && graphics_queue) {
#ifdef TI_WITH_VULKAN
    auto *vk_device = dynamic_cast<vulkan::VulkanDevice *>(device_);
    auto *vk_commands = dynamic_cast<vulkan::VulkanCommandList *>(commands.get());
    TI_ERROR_IF(!vk_device || !vk_commands ||
                    !(vk_device->queue_family_flags(
                          vk_commands->vk_command_buffer()->ref_pool->queue_family_index) &
                      VK_QUEUE_GRAPHICS_BIT),
                "Independent Vulkan graphics requires a graphics-capable command queue family");
#else
    TI_ERROR("Independent graphics requires Vulkan");
#endif
  }
  for (const auto &operation : operations) {
    TI_ERROR_IF(detached &&
                    (!operation.graphics_pipelines.empty() ||
                     !operation.ray_resources.empty() ||
                     (operation.external &&
                      (!operation.inline_recording || !operation.buffers))),
                "Detached Graph requires described inline commands without live graphics or ray handles");
    if (detached && operation.buffers) {
      for (const auto &buffer : *operation.buffers)
        TI_ERROR_IF(buffer.device != device_ || !buffer.alloc_id,
                    "Detached Graph buffer belongs to another device or is closed");
    }
    state.fixed_graphics_pipelines.insert(state.fixed_graphics_pipelines.end(),
                                          operation.graphics_pipelines.begin(),
                                          operation.graphics_pipelines.end());
    state.fixed_ray_resources.insert(state.fixed_ray_resources.end(),
                                     operation.ray_resources.begin(),
                                     operation.ray_resources.end());
  }
  std::vector<NativeRayAdmission::PinnedUse> ray_uses;
  for (const auto &operation : operations) {
    const auto &uses = operation.external ? operation.stateful_resources
                                         : operation.dispatch.stateful_resources;
    if (!detached) {
      // Ordinary recording serializes non-AS provider state on its owner
      // queue. Only AS resources participate in the shared ray admission
      // registry; detached recording separately requires the complete state
      // closure to be private or covered by a qualified loan.
      std::vector<NativeResourceUse> ray_resources;
      for (const auto &use : uses) {
        TI_ERROR_IF(!use.resource || &use.resource->device() != device_,
                    "Recorded provider state belongs to another device");
        if (dynamic_cast<const NativeRayResourceAccess *>(use.resource.get()))
          ray_resources.push_back(use);
      }
      auto bound = bind_ray_uses(ray_resources);
      ray_uses.insert(ray_uses.end(), bound.begin(), bound.end());
    }
  }
  std::vector<GraphReplayExecutable::PreparedDispatch> prepared;
  FixedSparseReplayResources sparse;
  using ImageBinding = std::pair<DeviceAllocation, ImageLayout>;
  std::vector<ImageBinding> entry_images;
  std::unordered_map<DeviceAllocationId, ImageLayout> recorded_image_layouts;
  for (const auto &operation : operations) {
    if (operation.external) {
      continue;
    }
    const auto &dispatch = operation.dispatch;
    TI_ERROR_IF(independent_graphics && !dispatch.device_range_tasks.empty(),
                "Device range recording has not qualified graphics fork/join");
    auto found = ti_kernels_.find(dispatch.handle.get_launch_id());
    TI_ERROR_IF(!dispatch.host_ctx || found == ti_kernels_.end(),
                "Prepared Vulkan Graph requires fixed kernel dispatches");
    auto *kernel = found->second.get();
    if (detached) {
      prepare_detached_kernel_workspace(*kernel, *dispatch.host_ctx, workspace);
    } else {
      // Ordinary Program AS arguments need the same replay permit as native
      // resource arguments. Resolve the complete TLAS/BLAS closure once here;
      // the immutable recording checks its aggregated permit on each submit.
      auto bound = bind_ray_uses(collect_kernel_ray_uses(*kernel, *dispatch.host_ctx));
      ray_uses.insert(ray_uses.end(), bound.begin(), bound.end());
    }
    if (kernel->get_ret_buffer_size()) {
      const auto &result = dispatch.host_ctx->prepared_result;
      TI_ERROR_IF(!result || &result->device() != device_ ||
                      result->device_payload_bytes() != kernel->get_ret_buffer_size(),
                  "Prepared Vulkan Graph requires owned device results");
      slot.retained_owners.push_back(result);
    }
    for (const auto &indices : kernel->runtime_argpack_args()) {
      const auto allocation = resolved_graph_argpack(*dispatch.host_ctx, indices);
      TI_ERROR_IF(allocation.device != device_ || allocation.alloc_id == 0,
                  "Prepared Vulkan ArgPack belongs to another device or is closed");
    }
    for (const auto &array : kernel->runtime_array_args()) {
      const auto kind =
          dispatch.host_ctx->device_allocation_type[array.indices];
      TI_ERROR_IF(kind != LaunchContextBuilder::DevAllocType::kNdarray &&
                      kind != LaunchContextBuilder::DevAllocType::kDenseStorage &&
                      kind != LaunchContextBuilder::DevAllocType::kTexture &&
                      kind != LaunchContextBuilder::DevAllocType::kRWTexture &&
                      kind != LaunchContextBuilder::DevAllocType::
                                  kTextureCollection &&
                      kind !=
                          LaunchContextBuilder::DevAllocType::kAccelerationStructure,
                  "Prepared Vulkan Graph requires owned device resources");
    }
    const auto &tasks = kernel->ti_kernel_attribs().tasks_attribs;
    const auto packet = dispatch.indirect_dispatch;
    validate_range_dispatch_selection(device_, *kernel,
                                       dispatch.device_range_tasks, packet);
    TI_ERROR_IF(packet != kDeviceNullPtr &&
                    (packet.device != device_ || packet.alloc_id == 0 ||
                     packet.offset % alignof(std::uint32_t) || tasks.size() != 1),
                "Prepared Vulkan indirect dispatch requires one task and an "
                "aligned device packet");
    for (std::size_t i = 0; i < tasks.size(); ++i) {
      for (const auto &bind : kernel->buffer_binding_plan(i)) {
        if (bind.kind == CompiledTaichiKernel::BufferBindingKind::ChunkedRwArray)
          TI_ERROR_IF(!bind.chunk_array ||
                          bind.chunk_array->size() != bind.chunk_count,
                      "Prepared sparse allocator descriptor count changed");
      }
    }
    sparse.include(*kernel);
    prepared.push_back(
        {kernel, dispatch.host_ctx, nullptr, nullptr, packet,
         dispatch.device_range_tasks});
  }
  if (detached) {
    TI_ERROR_IF(
        !sparse.self_contained_lists,
        "Detached Graph requires self-contained sparse traversal lists");
    slot.retained_owners.push_back(workspace);
  }
  prepare_fixed_sparse_resources(sparse, slot.retained_owners);
  const auto &listgen = sparse.listgen;
  executable.refresh_prepared_cache({1}, prepared);
  prepare_range_dispatches(*device_, prepared, slot,
                            workspace ? workspace->global_tmps_.get() : nullptr);
  if (independent_graphics) {
    // One bounded fork/join: buffer-only compute prefix, one independent
    // graphics pass, then a compute consumer. No general scheduler or replay
    // alias check. Different public argument names are not proof of separation.
    const auto pass =
        std::find_if(operations.begin(), operations.end(),
                     [](const auto &op) { return op.external != nullptr; });
    TI_ERROR_IF(pass == operations.begin() || pass == operations.end() ||
                    pass + 1 == operations.end() || !pass->graphics_queue ||
                    !pass->buffers ||
                    std::any_of(pass + 1, operations.end(),
                                [](const auto &op) { return op.external != nullptr; }),
                "Independent graphics requires compute prefix, one graphics "
                "pass and compute consumer");
    std::vector<DeviceAllocation> prefix_buffers;
    const auto prefix_size =
        static_cast<std::size_t>(std::distance(operations.begin(), pass));
    for (std::size_t i = 0; i < prefix_size; ++i) {
      const auto &pd = prepared[i];
      if (pd.indirect_dispatch != kDeviceNullPtr)
        prefix_buffers.push_back(pd.indirect_dispatch);
      for (const auto &[key, allocation] : *pd.any_arrays) {
        prefix_buffers.push_back(allocation);
      }
      for (const auto &indices : pd.kernel->runtime_argpack_args())
        prefix_buffers.push_back(resolved_graph_argpack(*pd.host_ctx, indices));
      const auto &tasks = pd.kernel->ti_kernel_attribs().tasks_attribs;
      for (std::size_t t = 0; t < tasks.size(); ++t) {
        TI_ERROR_IF(!tasks[t].texture_binds.empty() ||
                        !tasks[t].acceleration_structure_binds.empty(),
                    "Independent graphics prefix requires buffer-only kernels");
        for (const auto &bind : pd.kernel->buffer_binding_plan(t)) {
          if (bind.kind == CompiledTaichiKernel::BufferBindingKind::StaticRw &&
              bind.static_alloc) {
            prefix_buffers.push_back(*bind.static_alloc);
          } else if (bind.kind ==
                     CompiledTaichiKernel::BufferBindingKind::StaticLookupRw) {
            const auto *allocation = pd.kernel->get_buffer_bind(bind.buffer);
            TI_ERROR_IF(!allocation,
                        "Independent graphics cannot prove compute root separation");
            prefix_buffers.push_back(*allocation);
          }
        }
      }
    }
    try {
      validate_native_allocation_groups_disjoint(Arch::vulkan, prefix_buffers,
                                                  *pass->buffers);
    } catch (const std::invalid_argument &error) {
      TI_ERROR("Independent graphics buffers alias the compute prefix or "
               "separation cannot be proven: {}", error.what());
    }
  }
  slot.args_buffers.resize(prepared.size());
  slot.args_buffer_sizes.resize(prepared.size());
  for (std::size_t i = 0; i < prepared.size(); ++i) {
    auto &pd = prepared[i];
    const auto size = pd.kernel->get_args_buffer_size();
    if (size) {
      auto [buffer, status] = device_->allocate_memory_unique(
          {size, true, false, false, AllocUsage::Uniform});
      TI_ERROR_IF(status != RhiResult::success,
                  "Prepared Vulkan Graph argument allocation failed");
      slot.args_buffers[i] = std::move(buffer);
      slot.args_buffer_sizes[i] = size;
    }
    pd.args_buffer = slot.args_buffers[i].get();
    auto blitter = HostDeviceContextBlitter::maybe_make(
        &pd.kernel->ti_kernel_attribs().ctx_attribs,
        &pd.kernel->runtime_array_args(), *pd.host_ctx, device_, pd.args_buffer,
        nullptr);
    if (blitter) {
      blitter->host_to_device(*pd.any_arrays);
    }
  }
  std::unique_ptr<CommandList> prefix_commands;
  std::unique_ptr<CommandList> graphics_commands;
  if (!detached && !graphics_queue &&
      std::all_of(operations.begin(), operations.end(),
                  [](const auto &operation) {
                    return !operation.external || operation.inline_recording;
                  })) {
    commands = device_->get_compute_stream()->new_secondary_command_list();
  }
  state.fixed_secondary = !detached && bool(commands);
  if (!commands) {
    auto *stream = graphics_queue && !independent_graphics
                       ? graphics_device->get_graphics_stream()
                       : device_->get_compute_stream();
    commands =
        create_command_list_checked(*stream, "recording a prepared graph");
  }
  commands->memory_barrier();
  std::size_t kernel_index = 0;
  const auto record_image_use = [&](DeviceAllocation image, ImageLayout layout,
                                    bool attachment_barrier = false) {
    TI_ERROR_IF(image.device != device_ ||
                    last_image_layouts_.find(image.alloc_id) ==
                        last_image_layouts_.end(),
                "Prepared Graph image is not owned by this device");
    auto entry = independent_graphics ? ImageLayout::shader_read : layout;
    if (detached) {
      const auto owned = workspace->private_images_.find(image.alloc_id);
      if (owned != workspace->private_images_.end()) {
        entry = owned->second.boundary;
      } else {
        const auto use = workspace->shared_image_uses_.find(image.alloc_id);
        TI_ERROR_IF(use == workspace->shared_image_uses_.end() ||
                        (use->second == SharedImageUse::read &&
                         layout != ImageLayout::shader_read),
                    "Shared Vulkan image use is outside its reserved access");
        entry = ImageLayout::shader_read;
      }
    }
    if (!detached) {
      const auto managed = managed_images_.find(image.alloc_id);
      if (managed != managed_images_.end())
        image_uses.push_back({{managed->second,
            layout == ImageLayout::shader_read && entry == ImageLayout::shader_read
                ? SharedImageUse::read : SharedImageUse::exclusive},
            image_owners});
    }
    const auto [previous, first_use] =
        recorded_image_layouts.emplace(image.alloc_id, entry);
    if (first_use)
      entry_images.emplace_back(image, entry);
    if (previous->second != layout || (!first_use && attachment_barrier))
      commands->image_transition(image, previous->second, layout);
    previous->second = layout;
  };
  StreamGpuTiming active_timing;
  const auto begin_timing = [&](std::size_t index, Stream *stream) {
    if (timings && (index == 0 || operations[index - 1].timing_path != operations[index].timing_path)) {
      active_timing = stream->begin_gpu_timing_inline(commands.get());
      state.fixed_gpu_timings->emplace_back(operations[index].timing_path, active_timing);
    }
  };
  const auto end_timing = [&](std::size_t index, Stream *stream) {
    if (timings && (index + 1 == operations.size() ||
                    operations[index + 1].timing_path != operations[index].timing_path)) {
      stream->end_gpu_timing_inline(active_timing, commands.get());
      active_timing.reset();
    }
  };
  auto *compute_timing_stream = graphics_queue && !independent_graphics
                                   ? graphics_device->get_graphics_stream()
                                   : device_->get_compute_stream();
  for (std::size_t operation_index = 0; operation_index < operations.size(); ++operation_index) {
    const auto &operation = operations[operation_index];
    if (operation.external) {
      if (independent_graphics) {
        prefix_commands = std::move(commands);
        commands = create_command_list_checked(
            *graphics_device->get_graphics_stream(),
            "recording independent graphics commands");
      }
      auto *stream = independent_graphics ? graphics_device->get_graphics_stream()
                                         : compute_timing_stream;
      begin_timing(operation_index, stream);
      for (const auto &[image, layout] : operation.images) {
        // An opaque native/graphics command cannot establish sampled-only
        // access merely by restoring the same boundary layout.
        if (!detached) {
          const auto managed = managed_images_.find(image.alloc_id);
          if (managed != managed_images_.end())
            image_uses.push_back({{managed->second, SharedImageUse::exclusive}, image_owners});
        } else if (const auto shared = workspace->shared_image_uses_.find(image.alloc_id);
                   shared != workspace->shared_image_uses_.end()) {
          TI_ERROR_IF(!operation.image_uses,
                      "Shared Vulkan native image requires explicit access metadata");
          bool found = false, sampled_only = true;
          for (const auto &[allocation, sampled] : *operation.image_uses) {
            if (allocation == image) {
              found = true;
              sampled_only &= sampled;
            }
          }
          TI_ERROR_IF(!found ||
                          (sampled_only && layout != ImageLayout::shader_read) ||
                          (!sampled_only && shared->second != SharedImageUse::exclusive),
                      "Shared Vulkan native image access differs from its loan");
        }
        record_image_use(image, layout,
                         operation.graphics_queue &&
                             (layout == ImageLayout::color_attachment ||
                              layout == ImageLayout::depth_attachment));
      }
      operation.external(device_, commands.get());
      end_timing(operation_index, stream);
      if (independent_graphics) {
        for (const auto &[image, layout] : operation.images) {
          if (layout != ImageLayout::shader_read) {
            commands->image_transition(image, layout, ImageLayout::shader_read);
          }
          recorded_image_layouts[image.alloc_id] = ImageLayout::shader_read;
        }
        graphics_commands = std::move(commands);
        commands = create_command_list_checked(
            *device_->get_compute_stream(), "recording the compute consumer");
      }
      commands->memory_barrier();
      continue;
    }
    begin_timing(operation_index, compute_timing_stream);
    auto &pd = prepared[kernel_index++];
    record_graph_argpack_reads(pd, commands.get());
    if (const auto &result = pd.host_ctx->prepared_result;
        result && result->observable()) {
      // Cold initialization, a preceding replay or explicit readback may be
      // the previous access. Record a reusable transition, not a host wait.
      commands->buffer_transition(
          result->allocation().get_ptr(), result->device_payload_bytes(),
          {BufferBarrierStage::Host | BufferBarrierStage::Transfer | BufferBarrierStage::Compute,
           BufferBarrierAccess::HostWrite | BufferBarrierAccess::TransferWrite |
               BufferBarrierAccess::HostRead | BufferBarrierAccess::TransferRead |
               BufferBarrierAccess::ShaderWrite,
           BufferBarrierStage::Compute, BufferBarrierAccess::ShaderWrite});
    }
    const auto &tasks = pd.kernel->ti_kernel_attribs().tasks_attribs;
    for (std::size_t i = 0; i < tasks.size(); ++i) {
      auto resources = device_->create_resource_set_unique();
      for (const auto &bind : tasks[i].acceleration_structure_binds) {
        const int offset =
            pd.host_ctx->args_type->get_element_offset(bind.arg_id);
        const auto found = std::find_if(
            pd.host_ctx->acceleration_structure_ptrs.begin(),
            pd.host_ctx->acceleration_structure_ptrs.end(),
            [offset](const auto &ref) { return ref.arg_offset == offset; });
        TI_ERROR_IF(
            found == pd.host_ctx->acceleration_structure_ptrs.end() ||
                (!found->native_resource && (!found->owner || !found->handle)),
            "Prepared Vulkan Graph acceleration structure is unbound");
        if (found->native_resource) {
          TI_ERROR_IF(&found->native_resource->device() != device_,
                      "Foreign native acceleration structure");
          found->native_resource->bind_for_kernel(resources.get(), bind.binding,
                                                  commands.get());
        } else {
          found->owner->vulkan_bind_ray_kernel_resource(
              found->handle, resources.get(), bind.binding, commands.get());
          state.fixed_ray_resources.push_back(found->handle);
        }
      }
      bind_graph_task_images(pd, i, resources.get(), record_image_use);
      TI_ERROR_IF(
          !bind_graph_task(
              pd, i, resources.get(), false, listgen.get(),
              workspace ? workspace->global_tmps_.get() : nullptr,
              workspace ? workspace->diagnostic_buffer(*pd.kernel) : nullptr),
          "Prepared Vulkan Graph descriptor preparation failed");
      if (tasks[i].task_type == OffloadedTaskType::listgen) {
        commands->buffer_fill(listgen->get_ptr(0), sizeof(uint32_t), 0);
        commands->buffer_barrier(listgen->get_ptr(0), sizeof(uint32_t));
      }
      auto *range = slot.range_dispatches.empty()
                        ? nullptr
                        : slot.range_dispatches[slot.resource_sets.size()].get();
      if (range)
        range->record_controller(*commands);
      commands->bind_pipeline(pd.kernel->bound_pipeline(i, *pd.host_ctx));
      TI_ERROR_IF(commands->bind_shader_resources(resources.get()) !=
                      RhiResult::success,
                  "Prepared Vulkan Graph resource binding failed");
      const auto &task = tasks[i];
      const int groups = host_launch_groups(task, *pd.host_ctx, device_);
      TI_ERROR_IF(record_graph_dispatch(commands.get(),
                                        range ? range->packet() : pd.indirect_dispatch,
                                        groups) != RhiResult::success,
                  "Prepared Vulkan Graph dispatch recording failed");
      commands->memory_barrier();
      slot.resource_sets.push_back(std::move(resources));
    }
    if (const auto &result = pd.host_ctx->prepared_result;
        result && result->observable()) {
      commands->buffer_transition(
          result->allocation().get_ptr(), result->device_payload_bytes(),
          {BufferBarrierStage::Compute, BufferBarrierAccess::ShaderWrite,
           BufferBarrierStage::Host, BufferBarrierAccess::HostRead});
    }
    end_timing(operation_index, compute_timing_stream);
  }
  if (!detached && !graphics_queue)
    record_graph_host_reads(device_, prepared, commands.get());
  // Close the recorded layout cycle. The same immutable commands can then
  // replay without inspecting or changing per-image tracking on each launch.
  for (const auto &[image, layout] : entry_images) {
    const auto final_layout = recorded_image_layouts.at(image.alloc_id);
    if (final_layout != layout) {
      commands->image_transition(image, final_layout, layout);
    }
  }
  std::function<void(CommandList *)> update_parameters;
  if (parameters) {
#ifdef TI_WITH_VULKAN
    auto *vk = dynamic_cast<vulkan::VulkanDevice *>(device_);
    TI_ERROR_IF(!vk, "Parameterized Vulkan Graph requires a Vulkan device");
    update_parameters = prepare_uniform_updates(*vk, slot, *parameters);
#else
    TI_ERROR("Parameterized Vulkan Graph requires Vulkan");
#endif
  }
  for (auto bytes : slot.args_buffer_sizes) {
    state.fixed_argument_bytes += bytes;
  }
  state.fixed_control_bytes =
      std::count_if(slot.range_dispatches.begin(), slot.range_dispatches.end(),
                    [](const auto &item) { return bool(item); }) *
      RangeDispatch::kPacketBytes;
  if (detached) {
    slot.structured_control_bytes =
        state.fixed_control_bytes + sparse.private_list_bytes;
    slot.cmdlist = std::move(commands);
    slot.recorded = true;
    return state;
  }
  if (independent_graphics) {
    slot.cmdlist = std::move(prefix_commands);
    slot.recorded = true;
    executable.slots.push_back(std::move(slot));
    executable.slots.resize(3);
    executable.slots[1].cmdlist = std::move(graphics_commands);
    executable.slots[2].cmdlist = std::move(commands);
    executable.slots[1].recorded = executable.slots[2].recorded = true;
    auto *slots = executable.slots.data();
    state.fixed_submit = [this, slots, graphics_device] {
      flush_if_pending();
      // Separate the common predecessor before forking. Otherwise a batched
      // token could cover the new prefix as well and accidentally serialize it.
      device_->get_compute_stream()->flush_submission_batch();
      // A prior graphics tail already orders this graphics queue. Its binary
      // semaphore is consumed only by the prefix, never by both branches.
      const auto predecessor = latest_compute_completion_;
      slots[0].completion = submit_compute_commands(slots[0].cmdlist.get());
      slots[1].completion = submit_graphics_commands(
          graphics_device, slots[1].cmdlist.get(), &predecessor);
      // Same compute queue orders the prefix. The graphics wait joins the
      // independent branch; this tail covers both branches and the consumer.
      slots[2].completion = submit_compute_commands(slots[2].cmdlist.get());
    };
  } else if (state.fixed_secondary) {
    // payload.cmdlist deliberately stays empty: commands retain the payload,
    // never the reverse. This makes close-before-submission safe without
    // cycles.
    auto append = commands->finalize_secondary(std::move(payload));
    TI_ERROR_IF(!append, "Secondary Graph command finalization is unsupported");
    // The enclosing primary command owns the secondary and its complete
    // resource payload until retirement. No per-replay owner allocation,
    // fence poll, queue submit or semaphore is needed for this append.
    state.fixed_submit = [this, append = std::move(append)] {
      ensure_current_cmdlist();
      insert_pending_dispatch_barriers();
      append(current_cmdlist_.get());
    };
  } else {
    slot.cmdlist = std::move(commands);
    slot.recorded = true;
    executable.slots.push_back(std::move(slot));
    auto *primary_slot = &executable.slots.front();
    state.fixed_submit = [this, primary_slot, graphics_device] {
      flush_if_pending();
      primary_slot->completion = graphics_device
          ? submit_graphics_commands(graphics_device, primary_slot->cmdlist.get())
          : submit_compute_commands(primary_slot->cmdlist.get());
    };
  }
  if (update_parameters) {
    state.fixed_submit = [this, update = std::move(update_parameters),
                          launch = std::move(state.fixed_submit)] {
      ensure_current_cmdlist();
      update(current_cmdlist_.get());
      launch();
    };
  }
  state.last_path = GraphReplayLastPath::record;
  if (!entry_images.empty()) {
    state.fixed_submit =
        [this, launch = std::move(state.fixed_submit),
         images = std::move(entry_images), graphics_device,
         epoch = std::uint64_t{0}]() mutable {
          if (epoch != image_layout_epoch_) {
            // Only an intervening upload, graphics use or another image plan
            // can require an entry-layout repair. No probe, owner validation,
            // parameter upload or host synchronization is needed here.
            if (graphics_device) {
              std::vector<ComputeOpImageRef> repairs;
              for (const auto &[image, layout] : images) {
                if (last_image_layouts_.at(image.alloc_id) != layout) {
                  repairs.push_back({image, layout, layout});
                }
              }
              if (!repairs.empty()) {
                // Attachment stages must be recorded on a graphics-capable
                // queue, never the dedicated compute command pool.
                enqueue_graphics_op_lambda(
                    [](GraphicsDevice *, CommandList *) {}, repairs);
              }
            } else {
              for (const auto &[image, layout] : images) {
                if (last_image_layouts_.at(image.alloc_id) != layout) {
                  transition_image(image, layout);
                }
              }
            }
            epoch = image_layout_epoch_;
          }
          launch();
        };
  }
  if (!image_uses.empty()) {
    auto permit = shared_image_admission_.prepare(image_uses);
    state.fixed_submit = [permit = std::move(permit), launch = std::move(state.fixed_submit)] {
      permit->submit(launch);
    };
  }
  if (!ray_uses.empty()) {
    auto permit = shared_ray_admission_->prepare(ray_uses);
    state.fixed_submit = [permit = std::move(permit), launch = std::move(state.fixed_submit)] {
      permit->submit(launch);
    };
  }
  attach_fixed_sparse_resources(state, std::move(sparse));
  return state;
}

std::unique_ptr<GraphReplayRegistration>
GfxRuntime::prepare_fixed_structured_graph(
    const std::vector<GraphDispatch> &dispatches,
    const GraphStructuredControl &control,
    std::vector<std::shared_ptr<void>> owners,
    std::vector<int> snode_tree_ids) {
  return prepare_fixed_control_graph(dispatches, &control, nullptr,
                                     std::move(owners),
                                     std::move(snode_tree_ids));
}

std::unique_ptr<GraphReplayRegistration>
GfxRuntime::prepare_fixed_nested_structured_graph(
    const std::vector<GraphDispatch> &dispatches,
    const GraphNestedStructuredControl &control,
    std::vector<std::shared_ptr<void>> owners,
    std::vector<int> snode_tree_ids) {
  return prepare_fixed_control_graph(dispatches, nullptr, &control,
                                     std::move(owners),
                                     std::move(snode_tree_ids));
}

std::unique_ptr<GraphReplayRegistration>
GfxRuntime::prepare_fixed_control_graph(
    const std::vector<GraphDispatch> &dispatches,
    const GraphStructuredControl *control,
    const GraphNestedStructuredControl *nested_control,
    std::vector<std::shared_ptr<void>> owners,
    std::vector<int> snode_tree_ids) {
  // Registration destruction follows the registry -> runtime lock order even
  // if qualification, descriptor allocation or command recording fails.
  auto registration = register_graph_replay(1);
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  FixedSparseReplayResources sparse;
  std::unordered_set<const NativeKernelResultStorage *> retained_results;
  for (const auto &dispatch : dispatches) {
    const auto found = ti_kernels_.find(dispatch.handle.get_launch_id());
    TI_ERROR_IF(found == ti_kernels_.end(),
                "Prepared Vulkan control requires registered kernels");
    sparse.include(*found->second);
    if (dispatch.host_ctx && dispatch.host_ctx->prepared_result &&
        retained_results.insert(dispatch.host_ctx->prepared_result.get()).second)
      owners.push_back(dispatch.host_ctx->prepared_result);
  }
  prepare_fixed_sparse_resources(sparse, owners);
  for (const int tree_id : snode_tree_ids) {
    TI_ERROR_IF(tree_id < 0 ||
                    static_cast<std::size_t>(tree_id) >= root_buffers_.size() ||
                    !root_buffers_[tree_id],
                "Prepared Vulkan control SNodeTree root {} is unavailable",
                tree_id);
    owners.push_back(root_buffers_[tree_id]);
  }
  TI_ERROR_IF(!launch_graph_impl(dispatches, registration->replay_key(),
                                 nullptr, control, nullptr, nested_control,
                                 nullptr, true, sparse.listgen.get()),
              "Prepared Vulkan control cannot record the selected strategy");
  auto &state = graph_replay_states_.at(registration->replay_key());
  auto &executable = state.executable;
  const auto found =
      std::find_if(executable.slots.begin(), executable.slots.end(),
                   [](const auto &slot) { return slot.recorded; });
  TI_ASSERT(found != executable.slots.end() && found->cmdlist &&
            !found->completion);
  found->retained_owners = std::move(owners);
  state.fixed_snode_tree_ids = std::move(snode_tree_ids);
  state.fixed_argument_bytes = executable.known_persistent_argument_bytes();
  state.fixed_control_bytes = executable.known_persistent_control_bytes();
  // No replay-slot acquisition, key construction, argument upload, descriptor
  // patch or predicate observation is performed after this cold preparation.
  auto *slot = &*found;
  state.fixed_submit = [this, slot] {
    flush_if_pending();
    slot->completion = submit_compute_commands(slot->cmdlist.get());
  };
  attach_fixed_sparse_resources(state, std::move(sparse));
  executable.cached_prepared.clear();
  executable.cached_prepare_key.clear();
  return registration;
}

std::shared_ptr<GfxRuntime::GraphReplayExecutable::Slot>
GfxRuntime::prepare_fixed_control_commands(
    const std::vector<GraphDispatch> &dispatches,
    const GraphStructuredControl *control,
    const GraphNestedStructuredControl *nested_control,
    std::unique_ptr<CommandList> commands,
    const std::shared_ptr<FixedGraphWorkspace> &workspace,
    std::vector<std::shared_ptr<void>> owners,
    std::vector<int> snode_tree_ids) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  TI_ERROR_IF(!commands || !workspace || workspace->device_ != device_ ||
                  bool(control) == bool(nested_control),
              "Detached control requires owned commands, workspace and one recipe");
  std::unordered_set<const NativeKernelResultStorage *> results;
  FixedSparseReplayResources sparse;
  for (const auto &dispatch : dispatches) {
    const auto found = ti_kernels_.find(dispatch.handle.get_launch_id());
    TI_ERROR_IF(found == ti_kernels_.end() || !dispatch.host_ctx,
                "Detached control requires registered kernels");
    prepare_detached_kernel_workspace(*found->second, *dispatch.host_ctx, workspace);
    sparse.include(*found->second);
    if (dispatch.host_ctx && dispatch.host_ctx->prepared_result &&
        results.insert(dispatch.host_ctx->prepared_result.get()).second)
      owners.push_back(dispatch.host_ctx->prepared_result);
  }
  for (const int tree_id : snode_tree_ids) {
    TI_ERROR_IF(tree_id < 0 ||
                    static_cast<std::size_t>(tree_id) >= root_buffers_.size() ||
                    !root_buffers_[tree_id],
                "Detached control SNodeTree root {} is unavailable", tree_id);
    owners.push_back(root_buffers_[tree_id]);
  }
  TI_ERROR_IF(
      !sparse.self_contained_lists,
      "Detached control requires self-contained sparse traversal lists");
  prepare_fixed_sparse_resources(sparse, owners);
  GraphReplayState state;
  TI_ERROR_IF(
      !launch_graph_impl(dispatches, 0, nullptr, control, nullptr,
                         nested_control, nullptr, true, sparse.listgen.get(),
                         &state, std::move(commands), workspace),
      "Detached control cannot record the selected strategy");
  TI_ASSERT(state.executable.slots.size() == 1);
  auto payload = std::make_shared<GraphReplayExecutable::Slot>(
      std::move(state.executable.slots.front()));
  TI_ASSERT(payload->recorded && payload->cmdlist && !payload->completion);
  payload->retained_owners = std::move(owners);
  payload->retained_owners.push_back(workspace);
  payload->structured_control_bytes += sparse.private_list_bytes;
  return payload;
}

void GfxRuntime::launch_prepared_graph(std::uint64_t replay_key) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  // Fixed argument images, commands and owners: no signature building,
  // descriptor updates, per-dispatch preparation, observation or ready-slot
  // poll. Same ordered queue permits simultaneous reuse of the immutable
  // command list.
  const auto state = graph_replay_states_.find(replay_key);
  TI_ERROR_IF(state == graph_replay_states_.end() ||
                  state->second.retirement_requested ||
                  !state->second.fixed_submit,
              "Prepared Vulkan Graph is retired or references a destroyed "
              "SNodeTree or closed graphics pipeline/acceleration structure; "
              "rebuild the Graph");
  state->second.fixed_submit();
}

void GfxRuntime::retire_ray_resource_recordings(std::uint64_t resource) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  std::vector<std::uint64_t> dependent;
  for (const auto &[key, state] : graph_replay_states_) {
    if (std::find(state.fixed_ray_resources.begin(),
                  state.fixed_ray_resources.end(),
                  resource) != state.fixed_ray_resources.end()) {
      dependent.push_back(key);
    }
  }
  for (const auto key : dependent) {
    retire_graph_replay(key);
  }
}

void GfxRuntime::retire_graphics_pipeline_recordings(std::uint64_t pipeline) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  std::vector<std::uint64_t> dependent;
  for (const auto &[key, state] : graph_replay_states_) {
    if (std::find(state.fixed_graphics_pipelines.begin(),
                  state.fixed_graphics_pipelines.end(), pipeline) !=
        state.fixed_graphics_pipelines.end()) {
      dependent.push_back(key);
    }
  }
  for (const auto key : dependent) {
    retire_graph_replay(key);
  }
}

bool GfxRuntime::try_launch_graph(
    const std::vector<GraphDispatch> &dispatches,
    uint64_t replay_key,
    RuntimeStatistics *statistics,
    const GraphStructuredControl *structured_control,
    GraphStructuredResult *structured_result,
    const GraphNestedStructuredControl *nested_control,
    GraphNestedStructuredResult *nested_result) {
  return launch_graph_impl(dispatches, replay_key, statistics,
                           structured_control, structured_result,
                           nested_control, nested_result, false);
}

bool GfxRuntime::launch_graph_impl(
    const std::vector<GraphDispatch> &dispatches,
    uint64_t replay_key,
    RuntimeStatistics *statistics,
    const GraphStructuredControl *structured_control,
    GraphStructuredResult *structured_result,
    const GraphNestedStructuredControl *nested_control,
    GraphNestedStructuredResult *nested_result,
    bool prepare_only,
    DeviceAllocation *fixed_listgen,
    GraphReplayState *detached_state,
    std::unique_ptr<CommandList> commands,
    const std::shared_ptr<FixedGraphWorkspace> &workspace) {
  TI_ASSERT(!prepare_only ||
            ((bool(structured_control) != bool(nested_control)) &&
             !structured_result && !nested_result));
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  const bool detached = detached_state != nullptr;
  auto sparse_submission = shared_sparse_admission_->ordinary_scope();
  if (!detached) {
    // Reject the complete closure before appending any earlier dispatch.
    for (const auto &dispatch : dispatches) {
      const auto found = ti_kernels_.find(dispatch.handle.get_launch_id());
      if (found != ti_kernels_.end())
        found->second->require_sparse_tree_access();
    }
  }
  const bool has_device_range = std::any_of(
      dispatches.begin(), dispatches.end(),
      [](const auto &dispatch) { return !dispatch.device_range_tasks.empty(); });
  TI_ERROR_IF(has_device_range &&
                  (structured_control || nested_control || structured_result ||
                   nested_result || profiler_ || dispatch_cache_),
              "Device range selection requires a flat uninstrumented recording");
  TI_ASSERT(!detached || (prepare_only && commands && workspace));
  if (!detached)
    collect_ready_graph_replays(kGraphReplayRetirementPollBudget);
  TI_ASSERT(detached || replay_key != 0);
  GraphReplayState &state = detached ? *detached_state
                                    : graph_replay_states_[replay_key];
  TI_ASSERT(!state.retirement_requested);
  TI_ERROR_IF(state.fixed_submit,
              "Prepared Vulkan Graph arguments and commands are immutable");
  GraphReplayExecutable &executable = state.executable;
  if (state.diagnostics_enabled) {
    ++state.attempts;
  }
  state.last_path = GraphReplayLastPath::none;
  state.last_fallback_reason = GraphReplayFallbackReason::none;
  if (structured_result != nullptr) {
    *structured_result = {};
  }
  if (nested_result != nullptr) {
    *nested_result = {};
  }
  if (structured_control == nullptr && structured_result != nullptr) {
    state.last_path = GraphReplayLastPath::fallback;
    state.last_fallback_reason =
        GraphReplayFallbackReason::structural_unsupported;
    return false;
  }
  if (nested_control == nullptr && nested_result != nullptr) {
    state.last_path = GraphReplayLastPath::fallback;
    state.last_fallback_reason =
        GraphReplayFallbackReason::structural_unsupported;
    return false;
  }
  if (structured_control != nullptr && nested_control != nullptr) {
    state.last_path = GraphReplayLastPath::fallback;
    state.last_fallback_reason =
        GraphReplayFallbackReason::structural_unsupported;
    return false;
  }
  if (dispatches.empty() || profiler_ || dispatch_cache_) {
    if (state.diagnostics_enabled) {
      ++state.fallbacks;
      ++state.runtime_mode_fallbacks;
    }
    state.last_path = GraphReplayLastPath::fallback;
    state.last_fallback_reason = GraphReplayFallbackReason::runtime_mode;
    return false;
  }

  using PreparedDispatch = GraphReplayExecutable::PreparedDispatch;

  std::vector<uint64_t> key;
  std::vector<uint64_t> structure_key;
  key.reserve(dispatches.size() * 16);
  structure_key.reserve(dispatches.size() * 12);
  std::unordered_map<DeviceAllocationId, uint64_t> allocation_ordinals;
  auto push_runtime_structure = [&](DeviceAllocation allocation,
                                    uint64_t offset, uint64_t bytes) {
    auto [it, inserted] = allocation_ordinals.try_emplace(
        allocation.alloc_id, allocation_ordinals.size() + 1);
    (void)inserted;
    push_graph_allocation_structure_key(structure_key, allocation,
                                        it->second, offset, bytes);
  };
  std::vector<PreparedDispatch> prepared;
  prepared.reserve(dispatches.size());
  size_t total_tasks = 0;
  std::vector<std::size_t> dispatch_task_offsets;
  dispatch_task_offsets.reserve(dispatches.size() + 1);
  dispatch_task_offsets.push_back(0);
  bool has_indirect_dispatch = false;
  GraphStructuredStrategy structured_strategy =
      GraphStructuredStrategy::automatic;

  auto reject = [&](GraphReplayFallbackReason reason =
                        GraphReplayFallbackReason::structural_unsupported) {
    TI_ERROR_IF(has_device_range,
                "Selected device range recording was rejected (reason {}); "
                "direct dispatch is not a substitute for the selected plan",
                static_cast<int>(reason));
    if (state.diagnostics_enabled) {
      ++state.fallbacks;
      if (reason == GraphReplayFallbackReason::structural_unsupported) {
        ++state.structural_fallbacks;
      }
    }
    state.last_path = GraphReplayLastPath::fallback;
    state.last_fallback_reason = reason;
    return false;
  };

  executable.bind_device(device_);
  if (detached)
    executable.slots.resize(1);
  if (structured_control != nullptr) {
    const auto valid_scalar = [&](DevicePtr ptr) {
      return ptr.device == device_ && ptr.alloc_id != 0 &&
             ptr.offset % alignof(std::uint32_t) == 0;
    };
    const bool valid_strategy =
        structured_control->strategy == GraphStructuredStrategy::automatic ||
        structured_control->strategy == GraphStructuredStrategy::compact ||
        structured_control->strategy == GraphStructuredStrategy::chained ||
        structured_control->strategy ==
            GraphStructuredStrategy::conditional ||
        structured_control->strategy ==
            GraphStructuredStrategy::coarse_conditional;
    if (!valid_scalar(structured_control->predicate) ||
        !valid_scalar(structured_control->counter) ||
        (structured_control->has_status &&
         !valid_scalar(structured_control->status)) ||
        structured_control->initial_dispatch_count >= dispatches.size() ||
        !valid_strategy) {
      return reject();
    }
    key.insert(key.end(),
               {0xC000u,
                structured_control->initial_dispatch_count,
                structured_control->max_iterations,
                structured_control->has_status ? 1u : 0u,
                structured_result != nullptr ? 1u : 0u,
                static_cast<std::uint32_t>(structured_control->strategy),
                structured_control->predicate.alloc_id,
                structured_control->predicate.offset,
                structured_control->counter.alloc_id,
                structured_control->counter.offset,
                structured_control->status.alloc_id,
                structured_control->status.offset});
    structure_key.insert(
        structure_key.end(),
        {0xC000u, structured_control->initial_dispatch_count,
         structured_control->max_iterations,
         structured_control->has_status ? 1u : 0u,
         structured_result != nullptr ? 1u : 0u,
         static_cast<std::uint32_t>(structured_control->strategy)});
    push_runtime_structure(
        DeviceAllocation{structured_control->predicate.device,
                         structured_control->predicate.alloc_id},
        structured_control->predicate.offset, sizeof(std::uint32_t));
    push_runtime_structure(
        DeviceAllocation{structured_control->counter.device,
                         structured_control->counter.alloc_id},
        structured_control->counter.offset, sizeof(std::uint32_t));
    if (structured_control->has_status) {
      push_runtime_structure(
          DeviceAllocation{structured_control->status.device,
                           structured_control->status.alloc_id},
          structured_control->status.offset, sizeof(std::uint32_t));
    }
  } else if (nested_control != nullptr) {
    const auto valid_scalar = [&](DevicePtr ptr) {
      return ptr.device == device_ && ptr.alloc_id != 0 &&
             ptr.offset % alignof(std::uint32_t) == 0;
    };
    std::vector<DevicePtr> control_ptrs{
        nested_control->outer_predicate, nested_control->outer_counter};
    if (nested_control->outer_has_status) {
      control_ptrs.push_back(nested_control->outer_status);
    }
    for (const auto &inner : nested_control->inner_controls) {
      control_ptrs.push_back(inner.inner_predicate);
      control_ptrs.push_back(inner.inner_counter);
      if (inner.inner_has_status) {
        control_ptrs.push_back(inner.inner_status);
      }
    }
    bool controls_alias = false;
    for (std::size_t i = 0; i < control_ptrs.size(); ++i) {
      for (std::size_t j = i + 1; j < control_ptrs.size(); ++j) {
        if (control_ptrs[i].alloc_id == control_ptrs[j].alloc_id &&
            control_ptrs[i].offset == control_ptrs[j].offset) {
          controls_alias = true;
          break;
        }
      }
      if (controls_alias) {
        break;
      }
    }
    bool inner_valid = !nested_control->inner_controls.empty();
    std::size_t boundary_cursor =
        nested_control->outer_condition_dispatch_count;
    for (const auto &inner : nested_control->inner_controls) {
      inner_valid =
          inner_valid && valid_scalar(inner.inner_predicate) &&
          valid_scalar(inner.inner_counter) &&
          (!inner.inner_has_status || valid_scalar(inner.inner_status)) &&
          boundary_cursor <= inner.inner_condition_dispatch_begin &&
          inner.inner_condition_dispatch_begin <
              inner.inner_body_dispatch_begin &&
          inner.inner_body_dispatch_begin < inner.inner_dispatch_end &&
          inner.inner_dispatch_end < dispatches.size() &&
          (inner.inner_max_iterations == 0
               ? inner.inner_chunk_size == 0
               : inner.inner_chunk_size > 0 &&
                     inner.inner_chunk_size <= inner.inner_max_iterations);
      boundary_cursor = inner.inner_dispatch_end;
    }
    if (!device_->supports_conditional_commands() ||
        !valid_scalar(nested_control->outer_predicate) ||
        !valid_scalar(nested_control->outer_counter) ||
        (nested_control->outer_has_status &&
         !valid_scalar(nested_control->outer_status)) ||
        controls_alias || !inner_valid ||
        nested_control->outer_condition_dispatch_count == 0) {
      return reject();
    }
    key.insert(key.end(),
               {0xC100u, nested_control->outer_condition_dispatch_count,
                nested_control->outer_max_iterations,
                nested_control->outer_has_status ? 1u : 0u,
                nested_result ? 1u : 0u, nested_control->inner_controls.size(),
                nested_control->outer_predicate.alloc_id,
                nested_control->outer_predicate.offset,
                nested_control->outer_counter.alloc_id,
                nested_control->outer_counter.offset,
                nested_control->outer_status.alloc_id,
                nested_control->outer_status.offset});
    structure_key.insert(
        structure_key.end(),
        {0xC100u, nested_control->outer_condition_dispatch_count,
         nested_control->outer_max_iterations,
         nested_control->outer_has_status ? 1u : 0u, nested_result ? 1u : 0u,
         nested_control->inner_controls.size()});
    const auto push_control_structure = [&](DevicePtr ptr) {
      push_runtime_structure(
          DeviceAllocation{ptr.device, ptr.alloc_id}, ptr.offset,
          sizeof(std::uint32_t));
    };
    push_control_structure(nested_control->outer_predicate);
    push_control_structure(nested_control->outer_counter);
    if (nested_control->outer_has_status) {
      push_control_structure(nested_control->outer_status);
    }
    for (const auto &inner : nested_control->inner_controls) {
      key.insert(key.end(),
                 {inner.inner_condition_dispatch_begin,
                  inner.inner_body_dispatch_begin,
                  inner.inner_dispatch_end, inner.inner_max_iterations,
                  inner.inner_chunk_size,
                  inner.inner_has_status ? 1u : 0u,
                  inner.inner_predicate.alloc_id,
                  inner.inner_predicate.offset,
                  inner.inner_counter.alloc_id,
                  inner.inner_counter.offset,
                  inner.inner_status.alloc_id,
                  inner.inner_status.offset});
      structure_key.insert(
          structure_key.end(),
          {inner.inner_condition_dispatch_begin,
           inner.inner_body_dispatch_begin, inner.inner_dispatch_end,
           inner.inner_max_iterations, inner.inner_chunk_size,
           inner.inner_has_status ? 1u : 0u});
      push_control_structure(inner.inner_predicate);
      push_control_structure(inner.inner_counter);
      if (inner.inner_has_status) {
        push_control_structure(inner.inner_status);
      }
    }
  }

  for (const GraphDispatch &dispatch : dispatches) {
    if (dispatch.host_ctx == nullptr) {
      return reject();
    }
    auto kernel_iter = ti_kernels_.find(dispatch.handle.get_launch_id());
    if (kernel_iter == ti_kernels_.end()) {
      return reject();
    }
    auto *ti_kernel = kernel_iter->second.get();
    if (!prepare_only && !ti_kernel->runtime_argpack_args().empty()) {
      return reject();
    }
    if (ti_kernel->get_ret_buffer_size()) {
      const auto &result = dispatch.host_ctx->prepared_result;
      if (!prepare_only || !result || result->observable() ||
          &result->device() != device_ ||
          result->device_payload_bytes() != ti_kernel->get_ret_buffer_size())
        return reject();
    }
    // FixedExecution qualifies and retains independent immutable pack owners.
    // Ordinary mutable JIT Graph packs still need their own generation contract.
    for (const auto &indices : ti_kernel->runtime_argpack_args()) {
      const auto allocation = resolved_graph_argpack(*dispatch.host_ctx, indices);
      if (allocation.device != device_ || allocation.alloc_id == 0)
        return reject();
    }

    PreparedDispatch prepared_dispatch;
    prepared_dispatch.kernel = ti_kernel;
    prepared_dispatch.host_ctx = dispatch.host_ctx;
    prepared_dispatch.indirect_dispatch = dispatch.indirect_dispatch;
    prepared_dispatch.device_range_tasks = dispatch.device_range_tasks;
    validate_range_dispatch_selection(device_, *ti_kernel,
                                       dispatch.device_range_tasks,
                                       dispatch.indirect_dispatch);
    if (!dispatch.device_range_tasks.empty()) {
      has_indirect_dispatch = true;
      key.insert(key.end(), {0xD101u, dispatch.device_range_tasks.size()});
      structure_key.insert(structure_key.end(),
                           {0xD101u, dispatch.device_range_tasks.size()});
      for (const auto index : dispatch.device_range_tasks) {
        key.push_back(index);
        structure_key.push_back(index);
      }
      auto *temporary = workspace && workspace->global_tmps_
                            ? workspace->global_tmps_.get()
                            : ti_kernel->get_buffer_bind(BufferType::GlobalTmps);
      TI_ERROR_IF(!temporary, "Selected range task has no resolved workspace");
      push_graph_allocation_key(key, *temporary);
      push_graph_allocation_key(structure_key, *temporary);
    }
    const bool is_indirect =
        dispatch.indirect_dispatch != kDeviceNullPtr;
    if (is_indirect) {
      if (structured_control != nullptr || nested_control != nullptr ||
          dispatch.indirect_dispatch.device != device_ ||
          dispatch.indirect_dispatch.alloc_id == 0 ||
          dispatch.indirect_dispatch.offset %
                  alignof(std::uint32_t) !=
              0) {
        return reject();
      }
      has_indirect_dispatch = true;
      DeviceAllocation packet_allocation{
          dispatch.indirect_dispatch.device,
          dispatch.indirect_dispatch.alloc_id};
      if (!detached)
        ndarrays_in_use_.insert(packet_allocation.alloc_id);
      key.push_back(0xD000u);
      push_graph_allocation_key(
          key, packet_allocation,
          dispatch.indirect_dispatch.offset,
          3 * sizeof(std::uint32_t));
      // vkCmdDispatchIndirect bakes the buffer handle and offset into the
      // recorded command, so allocation changes require re-recording rather
      // than descriptor-only structural patching.
      structure_key.push_back(0xD000u);
      push_graph_allocation_key(
          structure_key, packet_allocation,
          dispatch.indirect_dispatch.offset,
          3 * sizeof(std::uint32_t));
    } else {
      key.push_back(0xD001u);
      structure_key.push_back(0xD001u);
    }

    key.push_back(dispatch.handle.get_launch_id());
    key.push_back(ti_kernel->get_args_buffer_size());
    key.push_back(ti_kernel->num_pipelines());
    structure_key.push_back(dispatch.handle.get_launch_id());
    structure_key.push_back(ti_kernel->get_args_buffer_size());
    structure_key.push_back(ti_kernel->num_pipelines());

    // Direct dispatch group counts are baked into the command buffer. A shape
    // or scalar update crossing a block boundary must also invalidate a
    // descriptor-only replay patch; unchanged grids reuse the recording.
    const auto &tasks = ti_kernel->ti_kernel_attribs().tasks_attribs;
    for (size_t i = 0; i < tasks.size(); ++i) {
      const auto &task = tasks[i];
      if (task.has_model_workgroup()) {
        const auto pipeline = reinterpret_cast<uintptr_t>(
            ti_kernel->bound_pipeline(i, *dispatch.host_ctx));
        key.push_back(pipeline);
        structure_key.push_back(pipeline);
      }
      if (task.range_for_attribs && task.range_for_attribs->uses_host_launch_grid()) {
        const auto groups = host_launch_groups(task, *dispatch.host_ctx, device_);
        key.push_back(groups);
        structure_key.push_back(groups);
      }
    }

    for (const auto &array_arg : ti_kernel->runtime_array_args()) {
      const auto alloc_type =
          dispatch.host_ctx->device_allocation_type[array_arg.indices];
      const auto runtime_size =
          dispatch.host_ctx->array_runtime_sizes.find(array_arg.indices);
      structure_key.push_back(
          runtime_size == dispatch.host_ctx->array_runtime_sizes.end()
              ? 0
              : runtime_size->second);
      if (alloc_type == LaunchContextBuilder::DevAllocType::kDenseStorage) {
        const auto &binding =
            dispatch.host_ctx->get_resolved_dense_storage(array_arg.indices);
        if (!detached)
          ndarrays_in_use_.insert(binding.allocation.alloc_id);
        key.push_back(0xA004u);
        structure_key.push_back(0xA004u);
        push_graph_allocation_key(key, binding.allocation,
                                  binding.byte_offset, binding.byte_size);
        push_runtime_structure(binding.allocation, binding.byte_offset,
                               binding.byte_size);
        key.push_back(binding.runtime_signature);
        if (const auto *gradient =
                dispatch.host_ctx->get_resolved_dense_storage_gradient(
                    array_arg.indices)) {
          if (!detached)
            ndarrays_in_use_.insert(gradient->allocation.alloc_id);
          key.push_back(0xA004u);
          structure_key.push_back(0xA004u);
          push_graph_allocation_key(key, gradient->allocation,
                                    gradient->byte_offset, gradient->byte_size);
          push_runtime_structure(gradient->allocation, gradient->byte_offset,
                                 gradient->byte_size);
          key.push_back(gradient->runtime_signature);
        } else {
          key.push_back(0xA003u);
          structure_key.push_back(0xA003u);
        }
      } else if (alloc_type == LaunchContextBuilder::DevAllocType::kNdarray) {
        auto data_it =
            dispatch.host_ctx->array_ptrs.find(array_arg.data_ptr_indices);
        if (data_it == dispatch.host_ctx->array_ptrs.end() ||
            data_it->second == nullptr) {
          return reject();
        }
        const int arg_offset =
            dispatch.host_ctx->args_type->get_element_offset(
                array_arg.indices);
        const auto resource_ref = std::find_if(
            dispatch.host_ctx->ndarray_ptrs.begin(),
            dispatch.host_ctx->ndarray_ptrs.end(),
            [arg_offset](const auto &ref) {
              return ref.arg_offset == arg_offset;
            });
        const bool has_registered_resource =
            resource_ref != dispatch.host_ctx->ndarray_ptrs.end();
        if (has_registered_resource && !resource_ref->data_handle) {
          return reject();
        }
        DeviceAllocation devalloc =
            *static_cast<DeviceAllocation *>(data_it->second);
        if (!detached)
          ndarrays_in_use_.insert(devalloc.alloc_id);
        key.push_back(0xA001u);
        structure_key.push_back(0xA001u);
        push_graph_allocation_key(key, devalloc);
        push_runtime_structure(devalloc, 0, 0);
        // DeviceAllocationId may be reused after an Ndarray is retired.
        // Keep the generation-qualified runtime-resource identity in the
        // exact replay key so an ABA allocation cannot replay descriptors
        // recorded for the previous high-level resource. The structural key
        // deliberately omits this identity, allowing descriptor patching.
        if (has_registered_resource) {
          key.insert(
              key.end(),
              {0xA005u, resource_ref->data_handle.domain,
               static_cast<std::uint64_t>(resource_ref->data_handle.kind),
               static_cast<std::uint64_t>(resource_ref->data_handle.index),
               static_cast<std::uint64_t>(
                   resource_ref->data_handle.generation)});
        }

        auto grad_it =
            dispatch.host_ctx->array_ptrs.find(array_arg.grad_ptr_indices);
        if (grad_it != dispatch.host_ctx->array_ptrs.end() &&
            grad_it->second != nullptr) {
          if (has_registered_resource && !resource_ref->grad_handle) {
            return reject();
          }
          DeviceAllocation grad_alloc =
              *static_cast<DeviceAllocation *>(grad_it->second);
          if (!detached)
            ndarrays_in_use_.insert(grad_alloc.alloc_id);
          key.push_back(0xA002u);
          structure_key.push_back(0xA002u);
          push_graph_allocation_key(key, grad_alloc);
          push_runtime_structure(grad_alloc, 0, 0);
          if (has_registered_resource) {
            key.insert(
                key.end(),
                {0xA006u, resource_ref->grad_handle.domain,
                 static_cast<std::uint64_t>(resource_ref->grad_handle.kind),
                 static_cast<std::uint64_t>(
                     resource_ref->grad_handle.index),
                 static_cast<std::uint64_t>(
                     resource_ref->grad_handle.generation)});
          }
        } else {
          key.push_back(0xA003u);
          structure_key.push_back(0xA003u);
        }
      } else if (detached &&
                 (alloc_type == LaunchContextBuilder::DevAllocType::kTexture ||
                  alloc_type == LaunchContextBuilder::DevAllocType::kRWTexture ||
                  alloc_type ==
                      LaunchContextBuilder::DevAllocType::kTextureCollection)) {
        // Detached commands have immutable bindings. Include the allocation
        // in both identities; image descriptors must never use buffer-only
        // structural patching. Ownership is checked again during binding.
        const auto add_image_key = [&](DeviceAllocation image) {
          TI_ERROR_IF(!workspace || image.device != device_ ||
                          !workspace->private_images_.count(image.alloc_id),
                      "Independent Vulkan Graph requires a private managed image; "
                      "borrowed images require a shared layout contract");
          key.push_back(0xA007u);
          structure_key.push_back(0xA007u);
          push_graph_allocation_key(key, image);
          push_graph_allocation_key(structure_key, image);
        };
        if (alloc_type == LaunchContextBuilder::DevAllocType::kTextureCollection) {
          const auto found =
              dispatch.host_ctx->texture_collections.find(array_arg.indices);
          if (found == dispatch.host_ctx->texture_collections.end() ||
              found->second.empty())
            return reject();
          for (const auto image : found->second)
            add_image_key(image);
        } else {
          const auto found = dispatch.host_ctx->array_ptrs.find(array_arg.indices);
          if (found == dispatch.host_ctx->array_ptrs.end() || !found->second)
            return reject();
          add_image_key(*static_cast<DeviceAllocation *>(found->second));
        }
      } else {
        return reject();
      }
    }

    const auto &task_attribs = ti_kernel->ti_kernel_attribs().tasks_attribs;
    if (is_indirect && task_attribs.size() != 1) {
      return reject();
    }
    for (int task_index = 0; task_index < task_attribs.size(); ++task_index) {
      const auto &attribs = task_attribs[task_index];
      if ((!detached && !attribs.texture_binds.empty()) ||
          !attribs.acceleration_structure_binds.empty() ||
          (!prepare_only &&
           (attribs.task_type == OffloadedTaskType::listgen ||
            attribs.may_mutate_sparse_topology ||
            ti_kernel->task_uses_listgen_buffer(task_index)))) {
        return reject();
      }
      key.push_back(0xB000u);
      key.push_back(static_cast<uint64_t>(task_index));
      structure_key.push_back(0xB000u);
      structure_key.push_back(static_cast<uint64_t>(task_index));
      for (const auto &bind : ti_kernel->buffer_binding_plan(task_index)) {
        if (bind.binding < 0) {
          continue;
        }
        switch (bind.kind) {
          case CompiledTaichiKernel::BufferBindingKind::Skip:
          case CompiledTaichiKernel::BufferBindingKind::Args:
          case CompiledTaichiKernel::BufferBindingKind::ExtArrRw:
            break;
          case CompiledTaichiKernel::BufferBindingKind::StaticRw:
            key.push_back(0xB101u);
            key.push_back(static_cast<uint64_t>(bind.binding));
            push_graph_allocation_key(key, bind.static_alloc
                                               ? *bind.static_alloc
                                               : kDeviceNullAllocation);
            structure_key.push_back(0xB101u);
            structure_key.push_back(static_cast<uint64_t>(bind.binding));
            push_graph_allocation_key(
                structure_key, bind.static_alloc ? *bind.static_alloc
                                                 : kDeviceNullAllocation);
            break;
          case CompiledTaichiKernel::BufferBindingKind::StaticLookupRw: {
            if (bind.buffer.type == BufferType::ListGen && !fixed_listgen) {
              return reject();
            }
            DeviceAllocation *alloc =
                bind.buffer.type == BufferType::ListGen
                    ? fixed_listgen
                    : ti_kernel->get_buffer_bind(bind.buffer);
            key.push_back(0xB102u);
            key.push_back(static_cast<uint64_t>(bind.binding));
            push_graph_allocation_key(key,
                                      alloc ? *alloc : kDeviceNullAllocation);
            structure_key.push_back(0xB102u);
            structure_key.push_back(static_cast<uint64_t>(bind.binding));
            push_graph_allocation_key(
                structure_key, alloc ? *alloc : kDeviceNullAllocation);
            break;
          }
          case CompiledTaichiKernel::BufferBindingKind::ArgPack: {
            const auto allocation =
                resolved_graph_argpack(*dispatch.host_ctx, bind.buffer.root_id);
            key.push_back(0xB103u);
            key.push_back(static_cast<uint64_t>(bind.binding));
            push_graph_allocation_key(key, allocation);
            // Entry barriers embed this allocation too; never descriptor-patch
            // the resource without rebuilding those recorded transitions.
            structure_key.push_back(0xB103u);
            structure_key.push_back(static_cast<uint64_t>(bind.binding));
            push_graph_allocation_key(structure_key, allocation);
            break;
          }
          case CompiledTaichiKernel::BufferBindingKind::RetsRw: {
            const auto allocation = dispatch.host_ctx->prepared_result->allocation();
            key.push_back(0xB104u);
            key.push_back(static_cast<uint64_t>(bind.binding));
            push_graph_allocation_key(key, allocation);
            // Hazard barriers name this allocation, not just its descriptor.
            structure_key.push_back(0xB104u);
            structure_key.push_back(static_cast<uint64_t>(bind.binding));
            push_graph_allocation_key(structure_key, allocation);
            break;
          }
          case CompiledTaichiKernel::BufferBindingKind::ChunkedRwArray:
            if (!bind.chunk_array || bind.chunk_array->size() != bind.chunk_count)
              return reject();
            // Both descriptors and recorded hazards depend on every physical
            // chunk. A changed pool cannot reuse the old command structure.
            for (auto *identity : {&key, &structure_key}) {
              identity->push_back(0xB105u);
              identity->push_back(static_cast<uint64_t>(bind.binding));
              identity->push_back(bind.chunk_count);
              for (const auto &allocation : *bind.chunk_array)
                push_graph_allocation_key(*identity, allocation);
            }
            break;
        }
      }
    }
    total_tasks += task_attribs.size();
    dispatch_task_offsets.push_back(total_tasks);
    prepared.push_back(std::move(prepared_dispatch));
  }
  std::size_t structured_initial_tasks = 0;
  std::vector<uint32_t> structured_group_counts;
  struct NestedTaskRange {
    std::size_t condition_begin{0};
    std::size_t body_begin{0};
    std::size_t end{0};
    std::vector<std::uint32_t> group_counts;
    std::size_t packet_word_offset{0};
    std::size_t observation_word_offset{0};
  };
  std::size_t nested_outer_condition_task_end = 0;
  std::vector<NestedTaskRange> nested_task_ranges;
  if (structured_control != nullptr) {
    for (std::size_t i = 0;
         i < structured_control->initial_dispatch_count; ++i) {
      structured_initial_tasks +=
          prepared[i].kernel->ti_kernel_attribs().tasks_attribs.size();
    }
    for (std::size_t i = structured_control->initial_dispatch_count;
         i < prepared.size(); ++i) {
      for (const auto &attribs :
           prepared[i].kernel->ti_kernel_attribs().tasks_attribs) {
        if (attribs.advisory_num_threads_per_group <= 0) {
          return reject();
        }
        const int group_x =
            host_launch_groups(attribs, *prepared[i].host_ctx, device_);
        if (group_x < 0) {
          return reject();
        }
        structured_group_counts.push_back(
            static_cast<std::uint32_t>(group_x));
      }
    }
    const std::size_t encoded_actions =
        static_cast<std::size_t>(structured_control->max_iterations) *
        (structured_group_counts.size() + 1);
    const bool single_compact =
        structured_control->max_iterations == 1 &&
        (structured_control->strategy == GraphStructuredStrategy::automatic ||
         structured_control->strategy == GraphStructuredStrategy::compact);
    const auto packet_limit = single_compact ? kSingleCompactMaximumPackets
                                             : kStructuredMaximumPackets;
    if (structured_group_counts.empty() ||
        structured_group_counts.size() > packet_limit) {
      TI_ERROR_IF(prepare_only && structured_group_counts.size() > packet_limit,
                  "Prepared Vulkan control needs {} task packets, limit is {} "
                  "for the selected strategy and iteration count",
                  structured_group_counts.size(), packet_limit);
      return reject();
    }
    const std::size_t chained_control_bytes =
        (static_cast<std::size_t>(structured_control->max_iterations) *
             (structured_group_counts.size() + 1) *
             kStructuredPacketWords +
         kStructuredObservationWords + kStructuredChainedSinkWords) *
        sizeof(std::uint32_t);
    const bool chained_eligible =
        structured_control->max_iterations > 0 &&
        encoded_actions <= kStructuredChainedMaximumDispatches &&
        chained_control_bytes <= kStructuredChainedMaximumControlBytes;
    const bool conditional_eligible =
        structured_control->max_iterations > 0 &&
        encoded_actions <= kStructuredMaximumEncodedActions &&
        device_->supports_conditional_commands();
    const bool coarse_conditional_eligible =
        structured_control->max_iterations > 0 &&
        encoded_actions <= kStructuredMaximumEncodedActions &&
        device_->supports_conditional_commands();
    structured_strategy = structured_control->strategy;
    if (structured_strategy == GraphStructuredStrategy::automatic) {
      // Chained dispatch remains an explicit qualification path until a
      // device-specific performance table proves that eliminating controller
      // invocations offsets its extra indirect commands and control arena.
      structured_strategy = GraphStructuredStrategy::compact;
    }
    if ((structured_strategy == GraphStructuredStrategy::chained &&
         !chained_eligible) ||
        (structured_strategy == GraphStructuredStrategy::conditional &&
         !conditional_eligible) ||
        (structured_strategy ==
             GraphStructuredStrategy::coarse_conditional &&
         !coarse_conditional_eligible) ||
        (structured_strategy == GraphStructuredStrategy::compact &&
         encoded_actions > kStructuredMaximumEncodedActions)) {
      return reject();
    }
    key.insert(key.end(),
               {0xC001u,
                static_cast<std::uint32_t>(structured_strategy),
                static_cast<std::uint32_t>(
                    structured_control->execute_initial_dispatches)});
    structure_key.insert(
        structure_key.end(),
        {0xC001u, static_cast<std::uint32_t>(structured_strategy),
         static_cast<std::uint32_t>(
             structured_control->execute_initial_dispatches)});
  } else if (nested_control != nullptr) {
    nested_outer_condition_task_end =
        dispatch_task_offsets[nested_control
                                  ->outer_condition_dispatch_count];
    if (nested_outer_condition_task_end == 0 ||
        nested_outer_condition_task_end >= total_tasks) {
      return reject();
    }
    nested_task_ranges.reserve(nested_control->inner_controls.size());
    std::size_t task_cursor = nested_outer_condition_task_end;
    NestedControlCostAccumulator encoding_cost(
        total_tasks, nested_outer_condition_task_end,
        nested_control->outer_max_iterations);
    for (const auto &inner : nested_control->inner_controls) {
      NestedTaskRange range;
      range.condition_begin =
          dispatch_task_offsets[inner.inner_condition_dispatch_begin];
      range.body_begin =
          dispatch_task_offsets[inner.inner_body_dispatch_begin];
      range.end = dispatch_task_offsets[inner.inner_dispatch_end];
      if (task_cursor > range.condition_begin ||
          range.condition_begin >= range.body_begin ||
          range.body_begin >= range.end || range.end > total_tasks) {
        return reject();
      }
      for (std::size_t i = range.body_begin; i < range.end; ++i) {
        const auto dispatch_index = static_cast<std::size_t>(
            std::upper_bound(dispatch_task_offsets.begin(),
                             dispatch_task_offsets.end(), i) -
            dispatch_task_offsets.begin() - 1);
        const auto task_index =
            static_cast<int>(i - dispatch_task_offsets[dispatch_index]);
        const auto &attribs =
            prepared[dispatch_index]
                .kernel->ti_kernel_attribs()
                .tasks_attribs[task_index];
        if (attribs.advisory_num_threads_per_group <= 0) {
          return reject();
        }
        const int group_x =
            host_launch_groups(attribs, *prepared[dispatch_index].host_ctx, device_);
        if (group_x < 0) {
          return reject();
        }
        range.group_counts.push_back(static_cast<std::uint32_t>(group_x));
      }
      if (range.group_counts.empty()) {
        return reject();
      }
      const std::uint64_t payload_tasks = range.end - range.body_begin;
      if (!encoding_cost.add_inner(payload_tasks, inner.inner_max_iterations))
        return reject();
      task_cursor = range.end;
      nested_task_ranges.push_back(std::move(range));
    }
    const auto cost = encoding_cost.finish();
    const auto encoded_actions =
        cost ? cost->total_actions(nested_result != nullptr) : std::nullopt;
    if (!encoded_actions)
      return reject();
    if (nested_result &&
        *encoded_actions > std::numeric_limits<std::uint32_t>::max())
      return reject();  // Diagnostic counters have a uint32 representation.
    structured_strategy = GraphStructuredStrategy::compact;
    structured_group_counts = nested_task_ranges.front().group_counts;
    key.insert(key.end(),
               {0xC101u, *encoded_actions});
    structure_key.insert(
        structure_key.end(),
        {0xC101u, *encoded_actions});
  }
  const bool composed_single_task =
      total_tasks == 1 && dispatches.size() == 1 &&
      dispatches.front().source_dispatch_count > 1;
  if (total_tasks == 0 || (total_tasks == 1 && !structured_control &&
                           !has_indirect_dispatch && !composed_single_task)) {
    return reject(GraphReplayFallbackReason::insufficient_tasks);
  }

  executable.refresh_prepared_cache(key, prepared);

  // Ordinary replay may fall back to individually launched tasks when the
  // fixed slot ring is busy. Indirect dispatch cannot: its device-written
  // packet is consumed by the recorded command, so applying bounded
  // backpressure is the only semantics-preserving fixed-memory path.
  GfxRuntime::GraphReplayExecutable::Slot *slot = detached
      ? &executable.slots.front()
      : executable.acquire_ready_slot(
          key, structure_key,
          has_indirect_dispatch ||
          (structured_control != nullptr && structured_result == nullptr) ||
              (nested_control != nullptr && nested_result == nullptr));
  if (slot == nullptr) {
    if (state.diagnostics_enabled) {
      ++state.slot_saturation_fallbacks;
    }
    if (statistics != nullptr) {
      statistics->record_graph_slot_saturation_fallback();
    }
    return reject(GraphReplayFallbackReason::slot_saturated);
  }

  const bool is_recapture = slot->recorded || slot->cmdlist != nullptr;
  slot->args_buffers.resize(prepared.size());
  slot->args_buffer_sizes.resize(prepared.size(), 0);
  for (size_t i = 0; i < prepared.size(); ++i) {
    auto &pd = prepared[i];
    const size_t args_size = pd.kernel->get_args_buffer_size();
    if (args_size > 0 &&
        (!slot->args_buffers[i] || slot->args_buffer_sizes[i] != args_size)) {
      auto [buf, res] = device_->allocate_memory_unique(
          {args_size,
           /*host_write=*/true, /*host_read=*/false,
           /*export_sharing=*/false, AllocUsage::Uniform});
      TI_ASSERT_INFO(res == RhiResult::success,
                     "Failed to allocate Vulkan graph args buffer");
      slot->args_buffers[i] = std::move(buf);
      slot->args_buffer_sizes[i] = args_size;
      slot->recorded = false;
      slot->cmdlist = nullptr;
    }
    pd.args_buffer = slot->args_buffers[i].get();
    auto ctx_blitter = HostDeviceContextBlitter::maybe_make(
        &pd.kernel->ti_kernel_attribs().ctx_attribs,
        &pd.kernel->runtime_array_args(), *pd.host_ctx, device_,
        pd.args_buffer, nullptr);
    if (ctx_blitter) {
      ctx_blitter->host_to_device(*pd.any_arrays);
    }
  }

  if (!prepare_only) {
    flush_if_pending();
  }

  if (slot->resource_sets.size() < total_tasks) {
    const size_t old_size = slot->resource_sets.size();
    slot->resource_sets.resize(total_tasks);
    for (size_t i = old_size; i < total_tasks; ++i) {
      slot->resource_sets[i] = device_->create_resource_set_unique();
    }
  }

  auto update_task_bindings = [&](PreparedDispatch &pd, int task_index,
                                  ShaderResourceSet *bindings,
                                  bool patch_existing) {
    return bind_graph_task(
        pd, task_index, bindings, patch_existing, fixed_listgen,
        workspace ? workspace->global_tmps_.get() : nullptr,
        workspace ? workspace->diagnostic_buffer(*pd.kernel) : nullptr);
  };

  auto patch_all_task_bindings = [&]() {
    size_t resource_set_index = 0;
    for (auto &pd : prepared) {
      const auto &task_attribs = pd.kernel->ti_kernel_attribs().tasks_attribs;
      for (int task_index = 0; task_index < task_attribs.size();
           ++task_index) {
        if (!update_task_bindings(
                pd, task_index,
                slot->resource_sets[resource_set_index++].get(),
                /*patch_existing=*/true)) {
          return false;
        }
      }
    }
    return true;
  };

  const bool nested_structured = nested_control != nullptr;
  const bool structured_terminal_observation =
      (structured_control != nullptr && structured_result != nullptr) ||
      (nested_control != nullptr && nested_result != nullptr);
  std::size_t structured_observation_word_offset = 0;
  std::size_t nested_outer_gate_word_offset = 0;
  std::size_t nested_header_word_offset = 0;
  std::size_t nested_trace_word_offset = 0;
  std::size_t nested_trace_row_words = 0;
  std::size_t structured_control_bytes = 0;
  if (!structured_group_counts.empty()) {
    if (nested_structured) {
      // Shader offsets and dynamic trace indices use uint32 words. Validate
      // their actual representation, not the JIT route's historical policy
      // limits on iterations, child regions, packets or encoded actions.
      const auto max_words = std::min<std::size_t>(
          std::numeric_limits<std::uint32_t>::max(),
          std::numeric_limits<std::size_t>::max() / sizeof(std::uint32_t));
      std::size_t child_control_words = 0;
      const auto child_observation_words =
          structured_terminal_observation ? kStructuredObservationWords : 0;
      for (auto &range : nested_task_ranges) {
        if (child_control_words > max_words - child_observation_words ||
            range.group_counts.size() >
                (max_words - child_control_words - child_observation_words) /
                    kStructuredPacketWords)
          return reject();
        range.packet_word_offset = child_control_words;
        range.observation_word_offset =
            child_control_words +
            range.group_counts.size() * kStructuredPacketWords;
        child_control_words =
            range.observation_word_offset + child_observation_words;
      }
      if (child_control_words == max_words)
        return reject();
      nested_outer_gate_word_offset = child_control_words;
      nested_header_word_offset = nested_outer_gate_word_offset + 1;
      structured_control_bytes =
          nested_header_word_offset * sizeof(std::uint32_t);
      if (structured_terminal_observation) {
        if (child_control_words >
                max_words - 1 - kNestedStructuredHeaderWords ||
            nested_task_ranges.size() > max_words / kNestedStructuredTraceWords)
          return reject();
        nested_trace_word_offset =
            nested_header_word_offset + kNestedStructuredHeaderWords;
        nested_trace_row_words =
            nested_task_ranges.size() * kNestedStructuredTraceWords;
        if (nested_control->outer_max_iterations >
            (max_words - nested_trace_word_offset) / nested_trace_row_words)
          return reject();
        structured_control_bytes =
            (nested_trace_word_offset +
             static_cast<std::size_t>(nested_control->outer_max_iterations) *
                 nested_trace_row_words) *
            sizeof(std::uint32_t);
      }
    } else {
      structured_observation_word_offset =
          structured_strategy == GraphStructuredStrategy::conditional
              ? structured_control->max_iterations
              : structured_strategy == GraphStructuredStrategy::chained
                    ? static_cast<std::size_t>(
                          structured_control->max_iterations) *
                          (structured_group_counts.size() + 1) *
                          kStructuredPacketWords
                    : structured_group_counts.size() *
                          kStructuredPacketWords;
      structured_control_bytes =
          (structured_observation_word_offset +
           kStructuredObservationWords +
           (structured_strategy == GraphStructuredStrategy::chained
                ? kStructuredChainedSinkWords
                : structured_strategy ==
                          GraphStructuredStrategy::conditional
                      ? 1
                      : structured_strategy ==
                                GraphStructuredStrategy::coarse_conditional
                            ? 1
                            : 0)) *
          sizeof(std::uint32_t);
    }
  }
  if (!nested_structured &&
      structured_control_bytes > kStructuredChainedMaximumControlBytes) {
    return reject();
  }
  if (nested_result &&
      structured_control_bytes > std::numeric_limits<std::uint32_t>::max())
    return reject();
  // Stable predicates and indirect packets are execution state. Trace
  // snapshots and their host-readable copy exist only for requested results.
  const std::size_t structured_observation_bytes =
      !structured_terminal_observation
          ? 0
          : nested_structured
                ? (kNestedStructuredHeaderWords +
                   static_cast<std::size_t>(
                       nested_control->outer_max_iterations) *
                       nested_trace_row_words) *
                      sizeof(std::uint32_t)
                : kStructuredObservationWords * sizeof(std::uint32_t);
  if (structured_control != nullptr || nested_control != nullptr) {
    const bool inner_has_status =
        !nested_structured && structured_control->has_status;
    const bool outer_has_status =
        nested_structured && nested_control->outer_has_status;
    std::vector<std::vector<std::uint32_t>> nested_group_counts;
    std::vector<bool> nested_has_status;
    if (nested_structured) {
      nested_group_counts.reserve(nested_task_ranges.size());
      nested_has_status.reserve(nested_task_ranges.size());
      for (std::size_t child = 0; child < nested_task_ranges.size(); ++child) {
        nested_group_counts.push_back(
            nested_task_ranges[child].group_counts);
        nested_has_status.push_back(
            nested_control->inner_controls[child].inner_has_status);
      }
    }
    // Share the ndarray descriptor slicing rule: bind an aligned range and
    // specialize the scalar word index. A control field need only be u32 aligned.
    const auto scalar_offsets = [&](DevicePtr predicate, DevicePtr counter,
                                    DevicePtr status, bool has_status) {
      StructuredScalarOffsets offsets{};
      const std::array<DevicePtr, 3> pointers{predicate, counter, status};
      for (std::size_t i = 0; i < (has_status ? 3 : 2); ++i) {
        const auto slice = describe_descriptor_buffer_slice(
            device_->get_storage_buffer_binding_limits(), pointers[i].offset,
            sizeof(uint32_t), true);
        TI_ASSERT(slice.byte_bias % sizeof(uint32_t) == 0);
        offsets[i] = slice.byte_bias / sizeof(uint32_t);
      }
      return offsets;
    };
    std::vector<StructuredScalarOffsets> scalar_word_offsets;
    if (nested_structured) {
      scalar_word_offsets.push_back(scalar_offsets(
          nested_control->outer_predicate, nested_control->outer_counter,
          nested_control->outer_status, nested_control->outer_has_status));
      for (const auto &inner : nested_control->inner_controls)
        scalar_word_offsets.push_back(scalar_offsets(
            inner.inner_predicate, inner.inner_counter, inner.inner_status,
            inner.inner_has_status));
    } else {
      scalar_word_offsets.push_back(scalar_offsets(
          structured_control->predicate, structured_control->counter,
          structured_control->status, structured_control->has_status));
    }
    const bool rebuild_control =
        !slot->structured_control_buffer ||
        slot->structured_control_bytes != structured_control_bytes ||
        slot->structured_observation_bytes !=
            structured_observation_bytes ||
        slot->structured_scalar_word_offsets != scalar_word_offsets ||
        slot->structured_group_counts != structured_group_counts ||
        slot->nested_group_counts != nested_group_counts ||
        slot->nested_has_status != nested_has_status ||
        slot->structured_has_status != inner_has_status ||
        slot->structured_nested != nested_structured ||
        slot->structured_outer_has_status != outer_has_status ||
        slot->structured_strategy != structured_strategy;
    if (rebuild_control) {
      auto [control_buffer, control_result] =
          device_->allocate_memory_unique(
              {structured_control_bytes,
               /*host_write=*/false, /*host_read=*/false,
               /*export_sharing=*/false,
               nested_structured
                   ? AllocUsage::Storage | AllocUsage::Indirect |
                         AllocUsage::Conditional
               : structured_strategy == GraphStructuredStrategy::conditional
                   ? AllocUsage::Storage | AllocUsage::Conditional
                   : structured_strategy ==
                             GraphStructuredStrategy::coarse_conditional
                         ? AllocUsage::Storage | AllocUsage::Indirect |
                               AllocUsage::Conditional
                         : AllocUsage::Storage | AllocUsage::Indirect});
      if (control_result != RhiResult::success || !control_buffer) {
        return reject();
      }
      std::unique_ptr<DeviceAllocationGuard> observation_buffer;
      if (structured_terminal_observation) {
        auto [allocated, observation_result] =
            device_->allocate_memory_unique(
                {structured_observation_bytes,
                 /*host_write=*/false, /*host_read=*/true,
                 /*export_sharing=*/false, AllocUsage::None});
        if (observation_result != RhiResult::success || !allocated) {
          return reject();
        }
        observation_buffer = std::move(allocated);
      }
      slot->structured_control_buffer = std::move(control_buffer);
      slot->structured_observation_buffer =
          std::move(observation_buffer);
      slot->structured_control_bytes = structured_control_bytes;
      slot->structured_observation_bytes =
          structured_observation_bytes;
      slot->structured_scalar_word_offsets = scalar_word_offsets;
      slot->structured_group_counts = structured_group_counts;
      slot->nested_group_counts = nested_group_counts;
      slot->nested_has_status = nested_has_status;
      slot->structured_has_status = inner_has_status;
      slot->structured_nested = nested_structured;
      slot->structured_outer_has_status = outer_has_status;
      slot->structured_strategy = structured_strategy;
      if (nested_structured) {
        slot->structured_controller_pipeline.reset();
        slot->structured_controller_resources.reset();
        slot->nested_inner_controller_pipelines.clear();
        slot->nested_inner_controller_resources.clear();
        for (std::size_t child = 0; child < nested_task_ranges.size(); ++child) {
          slot->nested_inner_controller_pipelines.push_back(
              create_structured_pipeline(
                  device_,
                  make_compact_controller_spirv(
                      device_->get_caps(), scalar_word_offsets[child + 1],
                      nested_task_ranges[child].group_counts,
                      nested_control->inner_controls[child].inner_has_status,
                      nested_task_ranges[child].packet_word_offset,
                      structured_terminal_observation),
                  "vulkan_nested_compact_controller"));
          slot->nested_inner_controller_resources.push_back(
              device_->create_resource_set_unique());
        }
      } else {
        slot->nested_inner_controller_pipelines.clear();
        slot->nested_inner_controller_resources.clear();
        slot->structured_controller_pipeline = create_structured_pipeline(
            device_,
            structured_strategy == GraphStructuredStrategy::conditional
                ? make_conditional_controller_spirv(
                      device_->get_caps(), scalar_word_offsets.front(),
                      structured_control->max_iterations,
                      inner_has_status)
                : structured_strategy == GraphStructuredStrategy::chained
                      ? make_chained_controller_spirv(
                            device_->get_caps(), scalar_word_offsets.front(), structured_group_counts,
                            structured_control->max_iterations,
                            inner_has_status)
                      : make_compact_controller_spirv(
                            device_->get_caps(), scalar_word_offsets.front(), structured_group_counts,
                            inner_has_status),
            structured_strategy == GraphStructuredStrategy::conditional
                ? "vulkan_conditional_controller"
                : structured_strategy == GraphStructuredStrategy::chained
                      ? "vulkan_chained_controller"
                      : "vulkan_compact_controller");
        slot->structured_controller_resources =
            device_->create_resource_set_unique();
      }
      if (nested_structured ||
          structured_strategy ==
              GraphStructuredStrategy::coarse_conditional) {
        const std::uint32_t stable_predicate_index =
            nested_structured
                ? static_cast<std::uint32_t>(
                      nested_outer_gate_word_offset)
                : static_cast<std::uint32_t>(
                      structured_observation_word_offset +
                      kStructuredObservationWords);
        slot->structured_gate_pipeline = create_structured_pipeline(
            device_,
            make_coarse_conditional_gate_spirv(
                device_->get_caps(), scalar_word_offsets.front(), stable_predicate_index),
            nested_structured ? "vulkan_nested_outer_gate"
                              : "vulkan_coarse_conditional_gate");
        slot->structured_gate_resources =
            device_->create_resource_set_unique();
      } else {
        slot->structured_gate_pipeline.reset();
        slot->structured_gate_resources.reset();
      }
      if (!nested_structured && structured_terminal_observation) {
        slot->structured_terminal_pipeline = create_structured_pipeline(
            device_,
            make_structured_terminal_spirv(
                device_->get_caps(), scalar_word_offsets.front(), structured_observation_word_offset,
                inner_has_status),
            "vulkan_structured_terminal");
        slot->structured_terminal_resources =
            device_->create_resource_set_unique();
      } else {
        slot->structured_terminal_pipeline.reset();
        slot->structured_terminal_resources.reset();
      }
      if (nested_structured && structured_terminal_observation) {
        slot->nested_outer_initial_pipeline = create_structured_pipeline(
            device_,
            make_nested_outer_snapshot_spirv(
                device_->get_caps(), scalar_word_offsets.front(), nested_header_word_offset,
                outer_has_status, /*terminal=*/false),
            "vulkan_nested_outer_initial");
        slot->nested_inner_initial_pipelines.clear();
        slot->nested_inner_terminal_pipelines.clear();
        slot->nested_inner_initial_resources.clear();
        slot->nested_inner_terminal_resources.clear();
        for (std::size_t child = 0; child < nested_task_ranges.size(); ++child) {
          const bool child_has_status =
              nested_control->inner_controls[child].inner_has_status;
          const std::size_t child_trace_offset =
              nested_trace_word_offset +
              child * kNestedStructuredTraceWords;
          slot->nested_inner_initial_pipelines.push_back(
              create_structured_pipeline(
                  device_,
                  make_nested_inner_initial_spirv(
                      device_->get_caps(), scalar_word_offsets[child + 1], nested_header_word_offset,
                      child_trace_offset, nested_trace_row_words,
                      child_has_status, child == 0),
                  "vulkan_nested_inner_initial"));
          slot->nested_inner_terminal_pipelines.push_back(
              create_structured_pipeline(
                  device_,
                  make_nested_inner_terminal_spirv(
                      device_->get_caps(), scalar_word_offsets[child + 1],
                      nested_task_ranges[child].observation_word_offset,
                      nested_header_word_offset, child_trace_offset,
                      nested_trace_row_words, child_has_status),
                  "vulkan_nested_inner_terminal"));
          slot->nested_inner_initial_resources.push_back(
              device_->create_resource_set_unique());
          slot->nested_inner_terminal_resources.push_back(
              device_->create_resource_set_unique());
        }
        slot->nested_outer_terminal_pipeline =
            create_structured_pipeline(
                device_,
                make_nested_outer_snapshot_spirv(
                    device_->get_caps(), scalar_word_offsets.front(), nested_header_word_offset,
                    outer_has_status, /*terminal=*/true),
                "vulkan_nested_outer_terminal");
        slot->nested_outer_initial_resources =
            device_->create_resource_set_unique();
        slot->nested_outer_terminal_resources =
            device_->create_resource_set_unique();
      } else {
        slot->nested_outer_initial_pipeline.reset();
        slot->nested_inner_initial_pipelines.clear();
        slot->nested_inner_terminal_pipelines.clear();
        slot->nested_outer_terminal_pipeline.reset();
        slot->nested_outer_initial_resources.reset();
        slot->nested_inner_initial_resources.clear();
        slot->nested_inner_terminal_resources.clear();
        slot->nested_outer_terminal_resources.reset();
      }
      slot->recorded = false;
      slot->cmdlist.reset();
    }
  }

  auto update_structured_bindings = [&](bool patch_existing) {
    if (structured_control == nullptr && nested_control == nullptr) {
      return true;
    }
    const auto bind_scalar = [&](ShaderResourceSet *resources, uint32_t binding,
                                 DevicePtr pointer) {
      const auto slice = describe_descriptor_buffer_slice(
          device_->get_storage_buffer_binding_limits(), pointer.offset,
          sizeof(uint32_t), true);
      pointer.offset = slice.offset;
      resources->rw_buffer(binding, pointer, slice.size);
    };
    if (nested_control != nullptr) {
      auto *outer_gate = slot->structured_gate_resources.get();
      if (!structured_terminal_observation) {
        if (!outer_gate || !slot->structured_control_buffer ||
            slot->nested_inner_controller_resources.size() !=
                nested_control->inner_controls.size())
          return false;
        bind_scalar(outer_gate, 0, nested_control->outer_predicate);
        outer_gate->rw_buffer(1, *slot->structured_control_buffer);
        for (std::size_t child = 0;
             child < nested_control->inner_controls.size(); ++child) {
          auto *controller =
              slot->nested_inner_controller_resources[child].get();
          if (!controller)
            return false;
          bind_scalar(controller, 0, nested_control->inner_controls[child].inner_predicate);
          controller->rw_buffer(1, *slot->structured_control_buffer);
          if (controller->prepare_for_replay(patch_existing) !=
              RhiResult::success)
            return false;
        }
        return outer_gate->prepare_for_replay(patch_existing) ==
               RhiResult::success;
      }
      auto *outer_initial =
          slot->nested_outer_initial_resources.get();
      auto *outer_terminal =
          slot->nested_outer_terminal_resources.get();
      if (outer_gate == nullptr || outer_initial == nullptr ||
          outer_terminal == nullptr ||
          slot->nested_inner_controller_resources.size() !=
              nested_control->inner_controls.size() ||
          slot->nested_inner_initial_resources.size() !=
              nested_control->inner_controls.size() ||
          slot->nested_inner_terminal_resources.size() !=
              nested_control->inner_controls.size() ||
          !slot->structured_control_buffer) {
        return false;
      }
      const DevicePtr outer_status =
          nested_control->outer_has_status
              ? nested_control->outer_status
              : nested_control->outer_counter;
      bind_scalar(outer_gate, 0, nested_control->outer_predicate);
      outer_gate->rw_buffer(1, *slot->structured_control_buffer);
      bind_scalar(outer_initial, 0, nested_control->outer_predicate);
      bind_scalar(outer_initial, 1, nested_control->outer_counter);
      if (nested_control->outer_has_status) {
        bind_scalar(outer_initial, 2, outer_status);
      }
      outer_initial->rw_buffer(3,
                               *slot->structured_control_buffer);
      bool inner_ready = true;
      for (std::size_t child = 0;
           child < nested_control->inner_controls.size(); ++child) {
        const auto &inner = nested_control->inner_controls[child];
        auto *controller =
            slot->nested_inner_controller_resources[child].get();
        auto *inner_initial =
            slot->nested_inner_initial_resources[child].get();
        auto *inner_terminal =
            slot->nested_inner_terminal_resources[child].get();
        if (controller == nullptr || inner_initial == nullptr ||
            inner_terminal == nullptr) {
          return false;
        }
        const DevicePtr inner_status =
            inner.inner_has_status ? inner.inner_status
                                   : inner.inner_counter;
        bind_scalar(controller, 0, inner.inner_predicate);
        controller->rw_buffer(1, *slot->structured_control_buffer);
        if (inner.inner_has_status) {
          bind_scalar(controller, 2, inner_status);
        }
        bind_scalar(inner_initial, 0, inner.inner_counter);
        if (inner.inner_has_status) {
          bind_scalar(inner_initial, 1, inner_status);
        }
        inner_initial->rw_buffer(2, *slot->structured_control_buffer);
        bind_scalar(inner_terminal, 0, inner.inner_predicate);
        bind_scalar(inner_terminal, 1, inner.inner_counter);
        if (inner.inner_has_status) {
          bind_scalar(inner_terminal, 2, inner_status);
        }
        inner_terminal->rw_buffer(3, *slot->structured_control_buffer);
        inner_ready =
            inner_ready &&
            controller->prepare_for_replay(patch_existing) ==
                RhiResult::success &&
            inner_initial->prepare_for_replay(patch_existing) ==
                RhiResult::success &&
            inner_terminal->prepare_for_replay(patch_existing) ==
                RhiResult::success;
      }
      bind_scalar(outer_terminal, 0, nested_control->outer_predicate);
      bind_scalar(outer_terminal, 1, nested_control->outer_counter);
      if (nested_control->outer_has_status) {
        bind_scalar(outer_terminal, 2, outer_status);
      }
      outer_terminal->rw_buffer(3,
                                *slot->structured_control_buffer);
      return inner_ready &&
             outer_gate->prepare_for_replay(patch_existing) ==
                 RhiResult::success &&
             outer_initial->prepare_for_replay(patch_existing) ==
                 RhiResult::success &&
             outer_terminal->prepare_for_replay(patch_existing) ==
                 RhiResult::success;
    }
    auto *controller = slot->structured_controller_resources.get();
    auto *gate = slot->structured_gate_resources.get();
    auto *terminal = slot->structured_terminal_resources.get();
    if (controller == nullptr ||
        (structured_terminal_observation && terminal == nullptr) ||
        !slot->structured_control_buffer) {
      return false;
    }
    bind_scalar(controller, 0, structured_control->predicate);
    controller->rw_buffer(1, *slot->structured_control_buffer);
    // Match the generated interface: status is only declared when present.
    if (structured_control->has_status) {
      bind_scalar(controller, 2, structured_control->status);
    }
    if (structured_terminal_observation) {
      bind_scalar(terminal, 0, structured_control->predicate);
      bind_scalar(terminal, 1, structured_control->counter);
      if (structured_control->has_status) {
        bind_scalar(terminal, 2, structured_control->status);
      }
      terminal->rw_buffer(3, *slot->structured_control_buffer);
    }
    bool gate_ready = true;
    if (structured_strategy ==
        GraphStructuredStrategy::coarse_conditional) {
      gate_ready = gate != nullptr;
      if (gate_ready) {
        bind_scalar(gate, 0, structured_control->predicate);
        gate->rw_buffer(1, *slot->structured_control_buffer);
        gate_ready = gate->prepare_for_replay(patch_existing) ==
                     RhiResult::success;
      }
    }
    return gate_ready &&
           controller->prepare_for_replay(patch_existing) ==
               RhiResult::success &&
           (!structured_terminal_observation ||
            terminal->prepare_for_replay(patch_existing) ==
                RhiResult::success);
  };

  auto finish_structured_submission = [&]() {
    if ((structured_control == nullptr || structured_result == nullptr) &&
        (nested_control == nullptr || nested_result == nullptr)) {
      return true;
    }
    // Reaching this point means submit() has already transferred ownership of
    // the command list to the queue. Any subsequent observation failure is
    // therefore not a capability miss: falling back would execute the same
    // side-effecting Graph a second time.
    if (structured_result != nullptr) {
      structured_result->submitted = true;
    }
    if (nested_result != nullptr) {
      nested_result->submitted = true;
    }
    const auto fail_committed_observation =
        [](const char *detail) -> void {
      throw TaichiRuntimeError(fmt::format(
          "Vulkan structured Graph submission committed, but terminal "
          "observation {}. Portable fallback is disabled after queue "
          "submission.",
          detail));
    };
    if (!slot->completion) {
      fail_committed_observation("did not receive a completion semaphore");
    }
    if (!slot->completion->wait()) {
      fail_committed_observation("completion wait failed");
    }
    // Internal deterministic fault injection for the no-double-execution
    // regression. It is intentionally checked only after completion, so the
    // device-side side effects are observable by the test.
    if (get_environ_config(
            "TI_INTERNAL_TEST_VULKAN_GRAPH_FAIL_POST_SUBMIT_OBSERVATION",
            0) != 0) {
      fail_committed_observation("was rejected by fault injection");
    }
    void *mapped = nullptr;
    const RhiResult map_result =
        device_->map(*slot->structured_observation_buffer, &mapped);
    if (map_result != RhiResult::success) {
      fail_committed_observation("mapping failed");
    }
    if (nested_control != nullptr && nested_result != nullptr) {
      std::vector<std::uint32_t> words(
          structured_observation_bytes / sizeof(std::uint32_t));
      std::memcpy(words.data(), mapped, structured_observation_bytes);
      device_->unmap(*slot->structured_observation_buffer);
      if (words.size() < kNestedStructuredHeaderWords) {
        fail_committed_observation("contained a truncated nested header");
      }
      nested_result->outer_logical_iterations =
          std::min(words[0], nested_control->outer_max_iterations);
      nested_result->outer_encoded_iterations =
          nested_control->outer_max_iterations;
      nested_result->outer_initial_predicate =
          static_cast<std::int32_t>(words[2]);
      nested_result->outer_initial_counter =
          static_cast<std::int32_t>(words[3]);
      nested_result->outer_initial_status =
          static_cast<std::int32_t>(words[4]);
      nested_result->outer_final_predicate =
          static_cast<std::int32_t>(words[5]);
      nested_result->outer_final_counter =
          static_cast<std::int32_t>(words[6]);
      nested_result->outer_final_status =
          static_cast<std::int32_t>(words[7]);
      nested_result->inner_region_count = static_cast<std::uint32_t>(
          nested_control->inner_controls.size());
      const std::uint32_t logical_outer =
          nested_result->outer_logical_iterations;
      const std::size_t inner_sample_count =
          static_cast<std::size_t>(logical_outer) *
          nested_control->inner_controls.size();
      nested_result->inner_logical_iterations.reserve(inner_sample_count);
      nested_result->inner_encoded_iterations.reserve(inner_sample_count);
      nested_result->inner_initial_counters.reserve(inner_sample_count);
      nested_result->inner_final_counters.reserve(inner_sample_count);
      nested_result->inner_final_predicates.reserve(inner_sample_count);
      nested_result->inner_initial_statuses.reserve(inner_sample_count);
      nested_result->inner_final_statuses.reserve(inner_sample_count);
      std::uint64_t active_payload_dispatches = 0;
      for (std::uint32_t i = 0; i < logical_outer; ++i) {
        for (std::size_t child = 0;
             child < nested_control->inner_controls.size(); ++child) {
          const std::size_t row =
              kNestedStructuredHeaderWords +
              static_cast<std::size_t>(i) * nested_trace_row_words +
              child * kNestedStructuredTraceWords;
          if (row + kNestedStructuredTraceWords > words.size()) {
            fail_committed_observation("contained a truncated nested trace");
          }
          const auto &inner = nested_control->inner_controls[child];
          const std::uint32_t inner_logical =
              std::min(words[row], inner.inner_max_iterations);
          nested_result->inner_logical_iterations.push_back(inner_logical);
          nested_result->inner_encoded_iterations.push_back(
              inner.inner_max_iterations);
          nested_result->inner_initial_counters.push_back(
              static_cast<std::int32_t>(words[row + 1]));
          nested_result->inner_final_counters.push_back(
              static_cast<std::int32_t>(words[row + 2]));
          nested_result->inner_final_predicates.push_back(
              static_cast<std::int32_t>(words[row + 3]));
          nested_result->inner_initial_statuses.push_back(
              static_cast<std::int32_t>(words[row + 4]));
          nested_result->inner_final_statuses.push_back(
              static_cast<std::int32_t>(words[row + 5]));
          active_payload_dispatches +=
              static_cast<std::uint64_t>(inner_logical) *
              nested_task_ranges[child].group_counts.size();
        }
      }
      std::uint64_t encoded_inner_dispatches = 0;
      std::uint64_t inner_controller_count = 0;
      for (std::size_t child = 0;
           child < nested_control->inner_controls.size(); ++child) {
        encoded_inner_dispatches +=
            static_cast<std::uint64_t>(
                nested_control->outer_max_iterations) *
            nested_control->inner_controls[child].inner_max_iterations *
            nested_task_ranges[child].group_counts.size();
        inner_controller_count +=
            nested_control->inner_controls[child].inner_max_iterations;
      }
      nested_result->controller_dispatches =
          static_cast<std::uint32_t>(
              static_cast<std::uint64_t>(
                  nested_control->outer_max_iterations) *
              (inner_controller_count + 1));
      nested_result->controller_invocations =
          static_cast<std::uint32_t>(
              static_cast<std::uint64_t>(
                  nested_control->outer_max_iterations) +
              static_cast<std::uint64_t>(logical_outer) *
                  inner_controller_count);
      nested_result->indirect_dispatches =
          static_cast<std::uint32_t>(encoded_inner_dispatches);
      nested_result->zero_dispatches =
          static_cast<std::uint32_t>(
              encoded_inner_dispatches -
              active_payload_dispatches);
      nested_result->control_bytes =
          static_cast<std::uint32_t>(structured_control_bytes);
      nested_result->observation_bytes =
          static_cast<std::uint32_t>(
              structured_observation_bytes);
      return true;
    }
    std::array<std::uint32_t, kStructuredObservationWords> words{};
    std::memcpy(words.data(), mapped, sizeof(words));
    device_->unmap(*slot->structured_observation_buffer);
    structured_result->strategy = structured_strategy;
    structured_result->logical_iterations = words[0];
    structured_result->predicate =
        static_cast<std::int32_t>(words[1]);
    structured_result->counter =
        static_cast<std::int32_t>(words[2]);
    structured_result->status = static_cast<std::int32_t>(words[3]);
    structured_result->initial_status =
        static_cast<std::int32_t>(words[4]);
    structured_result->encoded_iterations =
        structured_control->max_iterations;
    structured_result->controller_dispatches =
        structured_control->max_iterations;
    const std::uint32_t payload_dispatches =
        structured_control->max_iterations *
        static_cast<std::uint32_t>(structured_group_counts.size());
    const std::uint32_t bounded_logical =
        std::min(words[0], structured_control->max_iterations);
    const std::uint32_t active_payload_dispatches =
        bounded_logical *
        static_cast<std::uint32_t>(structured_group_counts.size());
    if (structured_strategy == GraphStructuredStrategy::conditional) {
      structured_result->controller_invocations =
          structured_control->max_iterations;
      structured_result->indirect_dispatches = 0;
      structured_result->zero_dispatches = 0;
    } else if (structured_strategy ==
               GraphStructuredStrategy::coarse_conditional) {
      structured_result->controller_invocations =
          bounded_logical == 0 ? 0 : structured_control->max_iterations;
      structured_result->indirect_dispatches = payload_dispatches;
      structured_result->zero_dispatches =
          payload_dispatches - active_payload_dispatches;
    } else if (structured_strategy == GraphStructuredStrategy::chained) {
      structured_result->controller_invocations = std::min(
          structured_control->max_iterations,
          bounded_logical +
              (bounded_logical < structured_control->max_iterations ? 1u
                                                                     : 0u));
      structured_result->indirect_dispatches =
          payload_dispatches + structured_control->max_iterations;
      structured_result->zero_dispatches =
          structured_result->indirect_dispatches -
          active_payload_dispatches -
          structured_result->controller_invocations;
    } else {
      structured_result->controller_invocations =
          structured_control->max_iterations;
      structured_result->indirect_dispatches = payload_dispatches;
      structured_result->zero_dispatches =
          payload_dispatches - active_payload_dispatches;
    }
    structured_result->control_bytes =
        static_cast<std::uint32_t>(structured_control_bytes);
    structured_result->observation_bytes =
        static_cast<std::uint32_t>(structured_observation_bytes);
    return true;
  };

  if (slot->recorded && slot->cmdlist && slot->key == key) {
    slot->completion = submit_compute_commands(slot->cmdlist.get());
    if (state.diagnostics_enabled) {
      ++state.replayed;
    }
    if (statistics != nullptr) {
      statistics->record_graph_replay();
    }
    state.last_path = GraphReplayLastPath::replay;
    return finish_structured_submission();
  }

  const bool structural_patch_enabled =
      get_environ_config("TI_VULKAN_GRAPH_STRUCTURAL_PATCH", 1) != 0;
  if (structural_patch_enabled && slot->recorded && slot->cmdlist &&
      slot->structure_key == structure_key && patch_all_task_bindings() &&
      update_structured_bindings(/*patch_existing=*/true)) {
    slot->key = key;
    slot->completion = submit_compute_commands(slot->cmdlist.get());
    if (state.diagnostics_enabled) {
      ++state.replayed;
      ++state.patched;
    }
    if (statistics != nullptr) {
      statistics->record_graph_replay();
    }
    state.last_path = GraphReplayLastPath::patched_replay;
    return finish_structured_submission();
  }

  auto recorded_cmdlist = std::move(commands);
  if (has_device_range || !slot->range_dispatches.empty()) {
    slot->cmdlist.reset();
    slot->recorded = false;
    prepare_range_dispatches(*device_, prepared, *slot,
                              workspace ? workspace->global_tmps_.get() : nullptr);
  }
  if (!recorded_cmdlist) {
    recorded_cmdlist = create_command_list_checked(
        *device_->get_compute_stream(), "recording a graph");
  }
  auto *cmdlist = recorded_cmdlist.get();

  if (structured_control != nullptr || nested_control != nullptr) {
    std::unordered_set<DeviceAllocationId> pack_reads;
    for (const auto &dispatch : prepared)
      record_graph_argpack_reads(dispatch, cmdlist, &pack_reads);
    struct StructuredBufferAccess {
      DeviceAllocation allocation{kDeviceNullAllocation};
      bool read{false};
      bool write{false};
    };
    using StructuredBufferAccessMap =
        std::unordered_map<DeviceAllocationId, StructuredBufferAccess>;
    struct StructuredTask {
      PreparedDispatch *dispatch{nullptr};
      int task_index{0};
      ShaderResourceSet *resources{nullptr};
      std::uint32_t group_x{0};
      StructuredBufferAccessMap accesses;
      std::vector<std::pair<DeviceAllocation, ImageLayout>> images;
      bool global_read{false};
      bool global_write{false};
    };
    std::vector<StructuredTask> structured_tasks;
    structured_tasks.reserve(total_tasks);
    std::size_t resource_set_index = 0;
    for (auto &pd : prepared) {
      const auto &task_attribs =
          pd.kernel->ti_kernel_attribs().tasks_attribs;
      for (int task_index = 0; task_index < task_attribs.size();
           ++task_index) {
        auto *resources =
            slot->resource_sets[resource_set_index++].get();
        TI_ERROR_IF(
            !update_task_bindings(pd, task_index, resources,
                                  /*patch_existing=*/false),
            "Vulkan structured Graph descriptor preparation failed");
        const auto &attribs = task_attribs[task_index];
        const int group_x = host_launch_groups(attribs, *pd.host_ctx, device_);
        StructuredTask task;
        task.dispatch = &pd;
        task.task_index = task_index;
        task.resources = resources;
        task.group_x = static_cast<std::uint32_t>(group_x);
        bind_graph_task_images(pd, task_index, resources,
                               [&](DeviceAllocation image, ImageLayout layout) {
                                 task.images.emplace_back(image, layout);
                               });
        for (const auto &bind : attribs.buffer_binds) {
          const bool may_read =
              (bind.access &
               TaskAttributes::BufferBind::kAccessRead) != 0;
          const bool may_write = bind.may_write();
          if (!may_read && !may_write) {
            continue;
          }
          if (bind.buffer.type == BufferType::Args ||
              bind.buffer.type == BufferType::ArgPack) {
            continue;
          }
          if (state.diagnostics_enabled) {
            state.effect_reads += may_read ? 1 : 0;
            state.effect_writes += may_write ? 1 : 0;
          }
          if (bind.buffer.type == BufferType::NodeAllocatorPool) {
            task.global_read = task.global_read || may_read;
            task.global_write = task.global_write || may_write;
            continue;
          }
          DeviceAllocation allocation = kDeviceNullAllocation;
          if (bind.buffer.type == BufferType::Rets) {
            allocation = pd.host_ctx->prepared_result->allocation();
          } else if (bind.buffer.type == BufferType::ExtArr) {
            allocation = pd.any_arrays->at(bind.buffer.root_id);
          } else {
            DeviceAllocation *resolved =
                bind.buffer.type == BufferType::GlobalTmps && workspace
                    ? workspace->global_tmps_.get()
                : bind.buffer.type == BufferType::ListGen && fixed_listgen
                    ? fixed_listgen
                : bind.buffer.type == BufferType::HashOverflow && workspace
                    ? workspace->diagnostic_buffer(*pd.kernel)
                    : pd.kernel->get_buffer_bind(bind.buffer);
            if (resolved != nullptr) {
              allocation = *resolved;
            }
          }
          if (allocation == kDeviceNullAllocation) {
            task.global_read = task.global_read || may_read;
            task.global_write = task.global_write || may_write;
            continue;
          }
          auto [it, inserted] = task.accesses.try_emplace(
              allocation.alloc_id,
              StructuredBufferAccess{allocation, may_read, may_write});
          if (!inserted) {
            it->second.read = it->second.read || may_read;
            it->second.write = it->second.write || may_write;
          }
        }
        structured_tasks.push_back(std::move(task));
      }
    }
    TI_ERROR_IF(
        !update_structured_bindings(/*patch_existing=*/false),
        "Vulkan structured control descriptor preparation failed");

    const bool structured_hazard_planner_enabled =
        get_environ_config("TI_VULKAN_STRUCTURED_HAZARD_PLANNER", 1) != 0;
    StructuredBufferAccessMap pending_accesses;
    // Barriers execute even inside a false conditional region, and indirect
    // dispatch with zero groups also leaves them intact. Track the recorded
    // layout sequence, then restore the private workspace boundary at every
    // exit. This works for zero, early-exit and exhausted device loops.
    std::unordered_map<DeviceAllocationId,
                       std::pair<DeviceAllocation, ImageLayout>> image_layouts;
    const auto record_task_images = [&](const StructuredTask &task) {
      for (const auto &[image, layout] : task.images) {
        TI_ASSERT(workspace);
        const auto owned = workspace->private_images_.find(image.alloc_id);
        TI_ERROR_IF(owned == workspace->private_images_.end(),
                    "Independent Vulkan Graph requires a private managed image");
        const auto previous = image_layouts.try_emplace(
            image.alloc_id, image, owned->second.boundary).first;
        const auto before = previous->second.second;
        // GENERAL -> GENERAL needs a dependency as well: successive storage
        // dispatches can read or overwrite the previous dispatch's writes.
        if (before != layout || before == ImageLayout::shader_read_write)
          cmdlist->image_transition(image, before, layout);
        previous->second.second = layout;
      }
    };
    const auto close_image_layouts = [&] {
      for (const auto &[id, current] : image_layouts) {
        const auto boundary = workspace->private_images_.at(id).boundary;
        if (current.second != boundary ||
            current.second == ImageLayout::shader_read_write)
          cmdlist->image_transition(current.first, current.second, boundary);
      }
    };
    bool pending_global_read = false;
    bool pending_global_write = false;
    auto count_structured_barrier = [&](bool exit_boundary) {
      if (!state.diagnostics_enabled) {
        return;
      }
      if (exit_boundary) {
        ++state.exit_barriers;
      } else {
        ++state.dependency_barriers;
      }
    };
    auto flush_structured_pending = [&](bool exit_boundary) {
      if (pending_global_read || pending_global_write ||
          !pending_accesses.empty()) {
        cmdlist->memory_barrier();
        count_structured_barrier(exit_boundary);
      }
      pending_global_read = false;
      pending_global_write = false;
      pending_accesses.clear();
    };
    auto prepare_structured_task = [&](const StructuredTask &task) {
      if (!structured_hazard_planner_enabled) {
        return;
      }
      bool hazard = false;
      const bool current_has_access =
          task.global_read || task.global_write || !task.accesses.empty();
      if ((pending_global_read || pending_global_write) &&
          current_has_access) {
        const bool only_reads =
            pending_global_read && !pending_global_write &&
            !task.global_write &&
            std::all_of(task.accesses.begin(), task.accesses.end(),
                        [](const auto &item) {
                          return item.second.read &&
                                 !item.second.write;
                        });
        hazard = !only_reads;
        if (only_reads && state.diagnostics_enabled) {
          ++state.rar_elisions;
        }
      }
      if ((task.global_read || task.global_write) &&
          !pending_accesses.empty()) {
        const bool pending_only_reads =
            std::all_of(pending_accesses.begin(),
                        pending_accesses.end(), [](const auto &item) {
                          return item.second.read &&
                                 !item.second.write;
                        });
        const bool only_reads =
            task.global_read && !task.global_write &&
            pending_only_reads;
        hazard = hazard || !only_reads;
        if (only_reads && state.diagnostics_enabled) {
          ++state.rar_elisions;
        }
      }
      for (const auto &[id, current] : task.accesses) {
        auto previous = pending_accesses.find(id);
        if (previous == pending_accesses.end()) {
          continue;
        }
        const bool current_hazard =
            (previous->second.write &&
             (current.read || current.write)) ||
            (previous->second.read && current.write);
        hazard = hazard || current_hazard;
        if (!current_hazard && state.diagnostics_enabled &&
            previous->second.read && current.read) {
          ++state.rar_elisions;
        }
      }
      if (hazard) {
        flush_structured_pending(/*exit_boundary=*/false);
      } else if (state.diagnostics_enabled) {
        for (const auto &[id, access] : pending_accesses) {
          (void)access;
          if (task.accesses.find(id) == task.accesses.end()) {
            ++state.barrier_deferrals;
          }
        }
      }
    };
    auto merge_structured_task = [&](const StructuredTask &task) {
      if (!structured_hazard_planner_enabled) {
        return;
      }
      for (const auto &[id, access] : task.accesses) {
        auto [it, inserted] = pending_accesses.try_emplace(id, access);
        if (!inserted) {
          it->second.read = it->second.read || access.read;
          it->second.write = it->second.write || access.write;
        }
      }
      pending_global_read = pending_global_read || task.global_read;
      pending_global_write = pending_global_write || task.global_write;
    };
    auto dispatch_task = [&](const StructuredTask &task,
                             const DevicePtr *indirect) {
      if (task.dispatch->kernel->ti_kernel_attribs()
              .tasks_attribs[task.task_index]
              .task_type == OffloadedTaskType::listgen) {
        TI_ASSERT(fixed_listgen);
        flush_structured_pending(/*exit_boundary=*/false);
        // Scratch count resets may execute even for a gated-off dispatch.
        // Every active traversal rebuilds its own list; fixed recordings never
        // reuse a prior list, and submission invalidates ordinary residency.
        cmdlist->buffer_fill(fixed_listgen->get_ptr(0), sizeof(uint32_t), 0);
        cmdlist->buffer_barrier(fixed_listgen->get_ptr(0), sizeof(uint32_t));
      }
      prepare_structured_task(task);
      record_task_images(task);
      cmdlist->bind_pipeline(task.dispatch->kernel->bound_pipeline(
          task.task_index, *task.dispatch->host_ctx));
      RhiResult status =
          cmdlist->bind_shader_resources(task.resources);
      TI_ERROR_IF(status != RhiResult::success,
                  "Vulkan structured Graph resource binding error: "
                  "RhiResult({})",
                  status);
      status = indirect == nullptr
                   ? cmdlist->dispatch(task.group_x)
                   : cmdlist->dispatch_indirect(*indirect);
      TI_ERROR_IF(status != RhiResult::success,
                  "Vulkan structured Graph dispatch error: RhiResult({})",
                  status);
      if (structured_hazard_planner_enabled) {
        merge_structured_task(task);
      } else {
        cmdlist->memory_barrier();
        count_structured_barrier(/*exit_boundary=*/false);
      }
    };

    if (nested_structured) {
      auto dispatch_nested_controller =
          [&](Pipeline *pipeline, ShaderResourceSet *resources,
              const char *role) {
            flush_structured_pending(/*exit_boundary=*/false);
            cmdlist->bind_pipeline(pipeline);
            RhiResult status =
                cmdlist->bind_shader_resources(resources);
            TI_ERROR_IF(
                status != RhiResult::success,
                "Vulkan nested structured {} resource binding "
                "failed: RhiResult({})",
                role, status);
            status = cmdlist->dispatch(1);
            TI_ERROR_IF(
                status != RhiResult::success,
                "Vulkan nested structured {} dispatch failed: "
                "RhiResult({})",
                role, status);
            cmdlist->memory_barrier();
            count_structured_barrier(/*exit_boundary=*/false);
          };
      const std::size_t inner_control_bytes =
          nested_header_word_offset * sizeof(std::uint32_t);
      const DevicePtr outer_stable_predicate =
          slot->structured_control_buffer->get_ptr(
              nested_outer_gate_word_offset * sizeof(std::uint32_t));
      cmdlist->buffer_fill(slot->structured_control_buffer->get_ptr(),
                           structured_control_bytes, 0);
      cmdlist->buffer_transition(
          slot->structured_control_buffer->get_ptr(),
          structured_control_bytes,
          {BufferBarrierStage::Transfer,
           BufferBarrierAccess::TransferWrite,
           BufferBarrierStage::Compute |
               BufferBarrierStage::IndirectCommand,
           BufferBarrierAccess::ShaderRead |
               BufferBarrierAccess::ShaderWrite |
               BufferBarrierAccess::IndirectCommandRead});

      for (std::size_t i = 0;
           i < nested_outer_condition_task_end; ++i) {
        dispatch_task(structured_tasks[i], nullptr);
      }
      if (structured_terminal_observation)
        dispatch_nested_controller(slot->nested_outer_initial_pipeline.get(),
                                   slot->nested_outer_initial_resources.get(),
                                   "outer initial");

      for (std::uint32_t outer_iteration = 0;
           outer_iteration <
           nested_control->outer_max_iterations;
           ++outer_iteration) {
        flush_structured_pending(/*exit_boundary=*/false);
        cmdlist->buffer_transition(
            slot->structured_control_buffer->get_ptr(),
            inner_control_bytes,
            {BufferBarrierStage::Compute |
                 BufferBarrierStage::IndirectCommand |
                 BufferBarrierStage::ConditionalCommand,
             BufferBarrierAccess::ShaderRead |
                 BufferBarrierAccess::ShaderWrite |
                 BufferBarrierAccess::IndirectCommandRead |
                 BufferBarrierAccess::ConditionalCommandRead,
             BufferBarrierStage::Transfer,
             BufferBarrierAccess::TransferWrite});
        cmdlist->buffer_fill(
            slot->structured_control_buffer->get_ptr(),
            inner_control_bytes, 0);
        cmdlist->buffer_transition(
            slot->structured_control_buffer->get_ptr(),
            inner_control_bytes,
            {BufferBarrierStage::Transfer,
             BufferBarrierAccess::TransferWrite,
             BufferBarrierStage::Compute |
                 BufferBarrierStage::IndirectCommand,
             BufferBarrierAccess::ShaderRead |
                 BufferBarrierAccess::ShaderWrite |
                 BufferBarrierAccess::IndirectCommandRead});
        dispatch_nested_controller(
            slot->structured_gate_pipeline.get(),
            slot->structured_gate_resources.get(), "outer gate");
        cmdlist->buffer_transition(
            outer_stable_predicate,
            sizeof(std::uint32_t),
            {BufferBarrierStage::Compute,
             BufferBarrierAccess::ShaderWrite,
             BufferBarrierStage::ConditionalCommand,
             BufferBarrierAccess::ConditionalCommandRead});
        RhiResult status = cmdlist->begin_conditional(
            outer_stable_predicate);
        TI_ERROR_IF(
            status != RhiResult::success,
            "Vulkan nested outer conditional begin failed: "
            "RhiResult({})",
            status);

        std::size_t task_cursor = nested_outer_condition_task_end;
        for (std::size_t child = 0;
             child < nested_task_ranges.size(); ++child) {
          const auto &range = nested_task_ranges[child];
          const auto &inner = nested_control->inner_controls[child];
          for (std::size_t i = task_cursor; i < range.condition_begin; ++i) {
            dispatch_task(structured_tasks[i], nullptr);
          }
          if (structured_terminal_observation)
            dispatch_nested_controller(
                slot->nested_inner_initial_pipelines[child].get(),
                slot->nested_inner_initial_resources[child].get(),
                "inner initial");
          for (std::size_t i = range.condition_begin;
               i < range.body_begin; ++i) {
            dispatch_task(structured_tasks[i], nullptr);
          }

          const std::size_t packet_bytes =
              range.group_counts.size() * kStructuredPacketWords *
              sizeof(std::uint32_t);
          const DevicePtr packet_base =
              slot->structured_control_buffer->get_ptr(
                  range.packet_word_offset * sizeof(std::uint32_t));
          for (std::uint32_t inner_iteration = 0;
               inner_iteration < inner.inner_max_iterations;
               ++inner_iteration) {
            flush_structured_pending(/*exit_boundary=*/false);
            cmdlist->buffer_transition(
                inner.inner_predicate, sizeof(std::uint32_t),
                {BufferBarrierStage::Compute,
                 BufferBarrierAccess::ShaderWrite,
                 BufferBarrierStage::Compute,
                 BufferBarrierAccess::ShaderRead});
            cmdlist->bind_pipeline(
                slot->nested_inner_controller_pipelines[child].get());
            status = cmdlist->bind_shader_resources(
                slot->nested_inner_controller_resources[child].get());
            TI_ERROR_IF(
                status != RhiResult::success,
                "Vulkan nested inner controller resource binding "
                "failed: RhiResult({})",
                status);
            status = cmdlist->dispatch(1);
            TI_ERROR_IF(
                status != RhiResult::success,
                "Vulkan nested inner controller dispatch failed: "
                "RhiResult({})",
                status);
            cmdlist->memory_barrier();
            count_structured_barrier(/*exit_boundary=*/false);
            cmdlist->buffer_transition(
                packet_base, packet_bytes,
                {BufferBarrierStage::Compute,
                 BufferBarrierAccess::ShaderWrite,
                 BufferBarrierStage::IndirectCommand,
                 BufferBarrierAccess::IndirectCommandRead});
            for (std::size_t i = range.body_begin; i < range.end; ++i) {
              const std::size_t packet = i - range.body_begin;
              const DevicePtr indirect =
                  slot->structured_control_buffer->get_ptr(
                      (range.packet_word_offset +
                       packet * kStructuredPacketWords) *
                      sizeof(std::uint32_t));
              dispatch_task(structured_tasks[i], &indirect);
            }
            cmdlist->buffer_transition(
                packet_base, packet_bytes,
                {BufferBarrierStage::IndirectCommand,
                 BufferBarrierAccess::IndirectCommandRead,
                 BufferBarrierStage::Compute,
                 BufferBarrierAccess::ShaderRead |
                     BufferBarrierAccess::ShaderWrite});
          }

          if (structured_terminal_observation)
            dispatch_nested_controller(
                slot->nested_inner_terminal_pipelines[child].get(),
                slot->nested_inner_terminal_resources[child].get(),
                "inner terminal");
          task_cursor = range.end;
        }
        for (std::size_t i = task_cursor;
             i < structured_tasks.size(); ++i) {
          dispatch_task(structured_tasks[i], nullptr);
        }
        flush_structured_pending(/*exit_boundary=*/false);
        status = cmdlist->end_conditional();
        TI_ERROR_IF(
            status != RhiResult::success,
            "Vulkan nested outer conditional end failed: "
            "RhiResult({})",
            status);
      }

      if (structured_terminal_observation) {
        dispatch_nested_controller(slot->nested_outer_terminal_pipeline.get(),
                                   slot->nested_outer_terminal_resources.get(),
                                   "outer terminal");
        const std::size_t observation_offset =
            nested_header_word_offset * sizeof(std::uint32_t);
        cmdlist->buffer_transition(
            slot->structured_control_buffer->get_ptr(observation_offset),
            structured_observation_bytes,
            {BufferBarrierStage::Compute, BufferBarrierAccess::ShaderWrite,
             BufferBarrierStage::Transfer, BufferBarrierAccess::TransferRead});
        cmdlist->buffer_copy(
            slot->structured_observation_buffer->get_ptr(),
            slot->structured_control_buffer->get_ptr(observation_offset),
            structured_observation_bytes);
        cmdlist->buffer_transition(
            slot->structured_observation_buffer->get_ptr(),
            structured_observation_bytes,
            {BufferBarrierStage::Transfer, BufferBarrierAccess::TransferWrite,
             BufferBarrierStage::Host, BufferBarrierAccess::HostRead});
      }
      flush_structured_pending(/*exit_boundary=*/true);

      close_image_layouts();

      slot->key = std::move(key);
      slot->structure_key = std::move(structure_key);
      slot->cmdlist = std::move(recorded_cmdlist);
      slot->recorded = true;
      if (prepare_only) {
        state.last_path = GraphReplayLastPath::record;
        return true;
      }
      slot->completion = submit_compute_commands(slot->cmdlist.get());
      if (state.diagnostics_enabled) {
        ++state.recorded;
      }
      if (statistics != nullptr) {
        statistics->record_graph_capture();
        if (is_recapture) {
          statistics->record_graph_recapture();
        }
      }
      state.last_path = GraphReplayLastPath::record;
      return finish_structured_submission();
    }

    if (structured_strategy == GraphStructuredStrategy::chained) {
      cmdlist->buffer_fill(
          slot->structured_control_buffer->get_ptr(
              kStructuredPacketWords * sizeof(std::uint32_t)),
          structured_control_bytes -
              kStructuredPacketWords * sizeof(std::uint32_t),
          0);
      cmdlist->buffer_fill(slot->structured_control_buffer->get_ptr(),
                           kStructuredPacketWords * sizeof(std::uint32_t),
                           1);
    } else {
      cmdlist->buffer_fill(slot->structured_control_buffer->get_ptr(),
                           structured_control_bytes, 0);
    }
    const std::size_t structured_packet_bytes =
        structured_observation_word_offset * sizeof(std::uint32_t);
    cmdlist->buffer_transition(
        slot->structured_control_buffer->get_ptr(),
        structured_packet_bytes,
        {BufferBarrierStage::Transfer,
         BufferBarrierAccess::TransferWrite,
         structured_strategy == GraphStructuredStrategy::chained
             ? BufferBarrierStage::IndirectCommand |
                   BufferBarrierStage::Compute
             : BufferBarrierStage::Compute,
         structured_strategy == GraphStructuredStrategy::chained
             ? BufferBarrierAccess::IndirectCommandRead |
                   BufferBarrierAccess::ShaderRead |
                   BufferBarrierAccess::ShaderWrite
             : BufferBarrierAccess::ShaderRead |
                   BufferBarrierAccess::ShaderWrite});
    cmdlist->buffer_transition(
        slot->structured_control_buffer->get_ptr(structured_packet_bytes),
        structured_control_bytes - structured_packet_bytes,
        {BufferBarrierStage::Transfer,
         BufferBarrierAccess::TransferWrite,
         BufferBarrierStage::Compute,
         BufferBarrierAccess::ShaderRead |
             BufferBarrierAccess::ShaderWrite});
    if (structured_control->execute_initial_dispatches) {
      for (std::size_t i = 0; i < structured_initial_tasks; ++i) {
        dispatch_task(structured_tasks[i], nullptr);
      }
    }
    flush_structured_pending(/*exit_boundary=*/false);

    bool coarse_conditional_open = false;
    if (structured_strategy ==
        GraphStructuredStrategy::coarse_conditional) {
      cmdlist->buffer_transition(
          structured_control->predicate, sizeof(std::uint32_t),
          {BufferBarrierStage::Compute,
           BufferBarrierAccess::ShaderWrite,
           BufferBarrierStage::Compute,
           BufferBarrierAccess::ShaderRead});
      cmdlist->bind_pipeline(slot->structured_gate_pipeline.get());
      RhiResult status = cmdlist->bind_shader_resources(
          slot->structured_gate_resources.get());
      TI_ERROR_IF(status != RhiResult::success,
                  "Vulkan structured coarse gate resource binding error: "
                  "RhiResult({})",
                  status);
      status = cmdlist->dispatch(1);
      TI_ERROR_IF(status != RhiResult::success,
                  "Vulkan structured coarse gate dispatch error: "
                  "RhiResult({})",
                  status);
      const DevicePtr stable_predicate =
          slot->structured_control_buffer->get_ptr(
              (structured_observation_word_offset +
               kStructuredObservationWords) *
              sizeof(std::uint32_t));
      cmdlist->buffer_transition(
          stable_predicate, sizeof(std::uint32_t),
          {BufferBarrierStage::Compute,
           BufferBarrierAccess::ShaderWrite,
           BufferBarrierStage::ConditionalCommand,
           BufferBarrierAccess::ConditionalCommandRead});
      status = cmdlist->begin_conditional(stable_predicate);
      TI_ERROR_IF(status != RhiResult::success,
                  "Vulkan structured coarse conditional begin failed: "
                  "RhiResult({})",
                  status);
      coarse_conditional_open = true;
    }

    for (std::uint32_t iteration = 0;
         iteration < structured_control->max_iterations; ++iteration) {
      flush_structured_pending(/*exit_boundary=*/false);
      cmdlist->buffer_transition(
          structured_control->predicate, sizeof(std::uint32_t),
          {BufferBarrierStage::Compute,
           BufferBarrierAccess::ShaderWrite,
           BufferBarrierStage::Compute,
           BufferBarrierAccess::ShaderRead});
      cmdlist->bind_pipeline(
          slot->structured_controller_pipeline.get());
      RhiResult status = cmdlist->bind_shader_resources(
          slot->structured_controller_resources.get());
      TI_ERROR_IF(status != RhiResult::success,
                  "Vulkan structured controller resource binding error: "
                  "RhiResult({})",
                  status);
      if (structured_strategy == GraphStructuredStrategy::chained) {
        const std::size_t segment_words =
            (structured_group_counts.size() + 1) *
            kStructuredPacketWords;
        const DevicePtr controller_packet =
            slot->structured_control_buffer->get_ptr(
                iteration * segment_words * sizeof(std::uint32_t));
        status = cmdlist->dispatch_indirect(controller_packet);
      } else {
        status = cmdlist->dispatch(1);
      }
      TI_ERROR_IF(status != RhiResult::success,
                  "Vulkan structured controller dispatch error: RhiResult({})",
                  status);
      if (structured_strategy == GraphStructuredStrategy::conditional) {
        const DevicePtr stable_predicate =
            slot->structured_control_buffer->get_ptr(
                iteration * sizeof(std::uint32_t));
        cmdlist->buffer_transition(
            stable_predicate, sizeof(std::uint32_t),
            {BufferBarrierStage::Compute,
             BufferBarrierAccess::ShaderWrite,
             BufferBarrierStage::ConditionalCommand,
             BufferBarrierAccess::ConditionalCommandRead});
        status = cmdlist->begin_conditional(stable_predicate);
        TI_ERROR_IF(status != RhiResult::success,
                    "Vulkan conditional compute begin failed: RhiResult({})",
                    status);
        for (std::size_t packet = 0;
             packet < structured_group_counts.size(); ++packet) {
          dispatch_task(
              structured_tasks[structured_initial_tasks + packet],
              nullptr);
        }
        status = cmdlist->end_conditional();
        TI_ERROR_IF(status != RhiResult::success,
                    "Vulkan conditional compute end failed: RhiResult({})",
                    status);
      } else {
        cmdlist->buffer_transition(
            slot->structured_control_buffer->get_ptr(),
            structured_packet_bytes,
            {BufferBarrierStage::Compute,
             BufferBarrierAccess::ShaderWrite,
             BufferBarrierStage::IndirectCommand,
             BufferBarrierAccess::IndirectCommandRead});

        for (std::size_t packet = 0;
             packet < structured_group_counts.size(); ++packet) {
          const std::size_t packet_word_offset =
              structured_strategy == GraphStructuredStrategy::chained
                  ? (static_cast<std::size_t>(iteration) *
                         (structured_group_counts.size() + 1) +
                     1 + packet) *
                        kStructuredPacketWords
                  : packet * kStructuredPacketWords;
          const DevicePtr indirect =
              slot->structured_control_buffer->get_ptr(
                  packet_word_offset * sizeof(std::uint32_t));
          dispatch_task(
              structured_tasks[structured_initial_tasks + packet],
              &indirect);
        }
        cmdlist->buffer_transition(
            slot->structured_control_buffer->get_ptr(),
            structured_packet_bytes,
            {BufferBarrierStage::IndirectCommand,
             BufferBarrierAccess::IndirectCommandRead,
             structured_strategy == GraphStructuredStrategy::chained
                 ? BufferBarrierStage::IndirectCommand |
                       BufferBarrierStage::Compute
                 : BufferBarrierStage::Compute,
             structured_strategy == GraphStructuredStrategy::chained
                 ? BufferBarrierAccess::IndirectCommandRead |
                       BufferBarrierAccess::ShaderRead |
                       BufferBarrierAccess::ShaderWrite
                 : BufferBarrierAccess::ShaderRead |
                       BufferBarrierAccess::ShaderWrite});
      }
    }

    if (coarse_conditional_open) {
      const RhiResult status = cmdlist->end_conditional();
      TI_ERROR_IF(status != RhiResult::success,
                  "Vulkan structured coarse conditional end failed: "
                  "RhiResult({})",
                  status);
    }

    if (structured_terminal_observation) {
      flush_structured_pending(/*exit_boundary=*/false);
      cmdlist->bind_pipeline(slot->structured_terminal_pipeline.get());
      RhiResult terminal_status = cmdlist->bind_shader_resources(
          slot->structured_terminal_resources.get());
      TI_ERROR_IF(terminal_status != RhiResult::success,
                  "Vulkan structured terminal resource binding error: "
                  "RhiResult({})",
                  terminal_status);
      terminal_status = cmdlist->dispatch(1);
      TI_ERROR_IF(terminal_status != RhiResult::success,
                  "Vulkan structured terminal dispatch error: "
                  "RhiResult({})",
                  terminal_status);

      const std::size_t observation_offset =
          structured_observation_word_offset * sizeof(std::uint32_t);
      cmdlist->buffer_transition(
          slot->structured_control_buffer->get_ptr(observation_offset),
          structured_observation_bytes,
          {BufferBarrierStage::Compute,
           BufferBarrierAccess::ShaderWrite,
           BufferBarrierStage::Transfer,
           BufferBarrierAccess::TransferRead});
      cmdlist->buffer_copy(
          slot->structured_observation_buffer->get_ptr(),
          slot->structured_control_buffer->get_ptr(observation_offset),
          structured_observation_bytes);
      cmdlist->buffer_transition(
          slot->structured_observation_buffer->get_ptr(),
          structured_observation_bytes,
          {BufferBarrierStage::Transfer,
           BufferBarrierAccess::TransferWrite,
           BufferBarrierStage::Host,
           BufferBarrierAccess::HostRead});
    }
    flush_structured_pending(/*exit_boundary=*/true);
    if (prepare_only && !detached)
      record_graph_host_reads(device_, prepared, cmdlist);

    close_image_layouts();

    slot->key = std::move(key);
    slot->structure_key = std::move(structure_key);
    slot->cmdlist = std::move(recorded_cmdlist);
    slot->recorded = true;
    if (prepare_only) {
      state.last_path = GraphReplayLastPath::record;
      return true;
    }
    slot->completion = submit_compute_commands(slot->cmdlist.get());
    if (state.diagnostics_enabled) {
      ++state.recorded;
    }
    if (statistics != nullptr) {
      statistics->record_graph_capture();
      if (is_recapture) {
        statistics->record_graph_recapture();
      }
    }
    state.last_path = GraphReplayLastPath::record;
    return finish_structured_submission();
  }

  struct BufferAccess {
    DeviceAllocation allocation{kDeviceNullAllocation};
    bool read{false};
    bool write{false};
  };
  using BufferAccessMap =
      std::unordered_map<DeviceAllocationId, BufferAccess>;

  // Disabled until the A/B qualification gate has covered real dependency
  // chains and independent branches. The legacy path preserves eager
  // placement and write-only dependency tracking while this is zero.
  const bool hazard_planner_enabled =
      get_environ_config("TI_VULKAN_GRAPH_HAZARD_PLANNER", 0) != 0;
  BufferAccessMap pending_accesses;
  bool pending_global_read = false;
  bool pending_global_write = false;

  auto count_barrier = [&](bool exit_boundary) {
    if (!state.diagnostics_enabled) {
      return;
    }
    if (exit_boundary) {
      ++state.exit_barriers;
    } else {
      ++state.dependency_barriers;
    }
  };
  auto insert_all_pending = [&](bool exit_boundary) {
    if (pending_global_read || pending_global_write ||
        !pending_accesses.empty()) {
      // A topology-stable memory barrier remains valid when a ready replay
      // slot patches runtime descriptors to same-structure allocations.
      cmdlist->memory_barrier();
      count_barrier(exit_boundary);
    }
    pending_global_read = false;
    pending_global_write = false;
    pending_accesses.clear();
  };
  auto insert_task_dependencies =
      [&](const BufferAccessMap &current_accesses,
          bool current_global_read,
          bool current_global_write) {
        if (!hazard_planner_enabled) {
          insert_all_pending(/*exit_boundary=*/false);
          return;
        }

        const bool current_has_access =
            current_global_read || current_global_write ||
            !current_accesses.empty();
        if ((pending_global_read || pending_global_write) &&
            current_has_access) {
          const bool only_reads =
              pending_global_read && !pending_global_write &&
              !current_global_write &&
              std::all_of(current_accesses.begin(), current_accesses.end(),
                          [](const auto &item) {
                            return item.second.read && !item.second.write;
                          });
          if (only_reads) {
            if (state.diagnostics_enabled) {
              ++state.rar_elisions;
            }
          } else {
            cmdlist->memory_barrier();
            count_barrier(/*exit_boundary=*/false);
            pending_global_read = false;
            pending_global_write = false;
            pending_accesses.clear();
            return;
          }
        }

        if ((current_global_read || current_global_write) &&
            !pending_accesses.empty()) {
          const bool only_reads =
              current_global_read && !current_global_write &&
              std::all_of(pending_accesses.begin(), pending_accesses.end(),
                          [](const auto &item) {
                            return item.second.read && !item.second.write;
                          });
          if (only_reads) {
            if (state.diagnostics_enabled) {
              ++state.rar_elisions;
            }
          } else {
            cmdlist->memory_barrier();
            count_barrier(/*exit_boundary=*/false);
            pending_global_read = false;
            pending_global_write = false;
            pending_accesses.clear();
            return;
          }
        }

        if (state.diagnostics_enabled) {
          for (const auto &[id, access] : pending_accesses) {
            (void)access;
            if (current_accesses.find(id) == current_accesses.end()) {
              ++state.barrier_deferrals;
            }
          }
        }
        bool dependency_hazard = false;
        for (const auto &[id, current] : current_accesses) {
          auto previous = pending_accesses.find(id);
          if (previous == pending_accesses.end()) {
            continue;
          }
          const bool hazard =
              (previous->second.write &&
               (current.read || current.write)) ||
              (previous->second.read && current.write);
          dependency_hazard = dependency_hazard || hazard;
          if (!hazard && state.diagnostics_enabled &&
              previous->second.read && current.read) {
            ++state.rar_elisions;
          }
        }
        if (dependency_hazard) {
          cmdlist->memory_barrier();
          count_barrier(/*exit_boundary=*/false);
          pending_global_read = false;
          pending_global_write = false;
          pending_accesses.clear();
        }
      };
  auto merge_pending_access = [&](const BufferAccess &access) {
    if (access.allocation == kDeviceNullAllocation) {
      return;
    }
    auto [it, inserted] =
        pending_accesses.try_emplace(access.allocation.alloc_id, access);
    if (!inserted) {
      it->second.read = it->second.read || access.read;
      it->second.write = it->second.write || access.write;
    }
  };

  size_t resource_set_index = 0;
  for (auto &pd : prepared) {
    const auto &task_attribs = pd.kernel->ti_kernel_attribs().tasks_attribs;
    for (int task_index = 0; task_index < task_attribs.size(); ++task_index) {
      const auto &attribs = task_attribs[task_index];
      BufferAccessMap current_accesses;
      bool current_global_read = false;
      bool current_global_write = false;
      for (const auto &bind : attribs.buffer_binds) {
        const bool may_read =
            (bind.access & TaskAttributes::BufferBind::kAccessRead) != 0;
        const bool may_write = bind.may_write();
        if (!may_read && !may_write) {
          continue;
        }
        if (bind.buffer.type == BufferType::Args ||
            bind.buffer.type == BufferType::ArgPack) {
          continue;
        }
        if (state.diagnostics_enabled) {
          state.effect_reads += may_read ? 1 : 0;
          state.effect_writes += may_write ? 1 : 0;
        }
        if (bind.buffer.type == BufferType::Rets ||
            bind.buffer.type == BufferType::NodeAllocatorPool) {
          current_global_read = current_global_read || may_read;
          current_global_write = current_global_write || may_write;
          continue;
        }
        DeviceAllocation allocation = kDeviceNullAllocation;
        if (bind.buffer.type == BufferType::ExtArr) {
          allocation = pd.any_arrays->at(bind.buffer.root_id);
        } else {
          DeviceAllocation *resolved =
              pd.kernel->get_buffer_bind(bind.buffer);
          if (resolved != nullptr) {
            allocation = *resolved;
          }
        }
        if (allocation == kDeviceNullAllocation) {
          current_global_read = current_global_read || may_read;
          current_global_write = current_global_write || may_write;
          continue;
        }
        auto [it, inserted] = current_accesses.try_emplace(
            allocation.alloc_id,
            BufferAccess{allocation, may_read, may_write});
        if (!inserted) {
          it->second.read = it->second.read || may_read;
          it->second.write = it->second.write || may_write;
        }
      }
      insert_task_dependencies(current_accesses, current_global_read,
                               current_global_write);

      auto *range = slot->range_dispatches.empty()
                        ? nullptr
                        : slot->range_dispatches[resource_set_index].get();
      if (range) {
        insert_all_pending(/*exit_boundary=*/false);
        range->record_controller(*cmdlist);
      }
      ShaderResourceSet *bindings =
          slot->resource_sets[resource_set_index++].get();
      TI_ERROR_IF(
          !update_task_bindings(pd, task_index, bindings,
                                /*patch_existing=*/false),
          "Vulkan graph replay descriptor preparation failed");

      cmdlist->bind_pipeline(
          pd.kernel->bound_pipeline(task_index, *pd.host_ctx));
      RhiResult status = cmdlist->bind_shader_resources(bindings);
      TI_ERROR_IF(status != RhiResult::success,
                  "Vulkan graph resource binding error: RhiResult({})",
                  status);

      const int group_x = host_launch_groups(attribs, *pd.host_ctx, device_);
      if (pd.indirect_dispatch != kDeviceNullPtr) {
        insert_all_pending(/*exit_boundary=*/false);
      }
      status = record_graph_dispatch(
          cmdlist, range ? range->packet() : pd.indirect_dispatch, group_x);
      TI_ERROR_IF(status != RhiResult::success,
                  "Vulkan graph dispatch error: RhiResult({})", status);

      if (hazard_planner_enabled) {
        for (const auto &[id, access] : current_accesses) {
          (void)id;
          merge_pending_access(access);
        }
        pending_global_read =
            pending_global_read || current_global_read;
        pending_global_write =
            pending_global_write || current_global_write;
      } else {
        for (const auto &[id, access] : current_accesses) {
          (void)id;
          if (access.write) {
            merge_pending_access(
                BufferAccess{access.allocation, false, true});
          }
        }
        pending_global_write =
            pending_global_write || current_global_write;
      }
    }
  }
  insert_all_pending(/*exit_boundary=*/true);

  slot->key = std::move(key);
  slot->structure_key = std::move(structure_key);
  slot->cmdlist = std::move(recorded_cmdlist);
  slot->recorded = true;
  slot->completion = submit_compute_commands(slot->cmdlist.get());
  if (state.diagnostics_enabled) {
    ++state.recorded;
  }
  if (statistics != nullptr) {
    statistics->record_graph_capture();
    if (is_recapture) {
      statistics->record_graph_recapture();
    }
  }
  state.last_path = GraphReplayLastPath::record;
  return true;
}

void GfxRuntime::buffer_copy(DevicePtr dst, DevicePtr src, size_t size) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  ensure_current_cmdlist();
  insert_pending_dispatch_barriers();
  current_cmdlist_->buffer_barrier(src);
  current_cmdlist_->buffer_copy(dst, src, size);
  current_cmdlist_->buffer_barrier(dst);
}

void GfxRuntime::copy_image(DeviceAllocation dst,
                            DeviceAllocation src,
                            const ImageCopyParams &params) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  require_image_access(dst, SharedImageUse::exclusive);
  require_image_access(src, SharedImageUse::exclusive);
  ensure_current_cmdlist();
  insert_pending_dispatch_barriers();
  transition_image(dst, ImageLayout::transfer_dst);
  transition_image(src, ImageLayout::transfer_src);
  current_cmdlist_->copy_image(dst, src, ImageLayout::transfer_dst,
                               ImageLayout::transfer_src, params);
  transition_image(dst, ImageLayout::transfer_src);
}

DeviceAllocation GfxRuntime::create_image(const ImageParams &params) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  GraphicsDevice *gfx_device = dynamic_cast<GraphicsDevice *>(device_);
  TI_ERROR_IF(gfx_device == nullptr,
              "Image can only be created on a graphics device");
  DeviceAllocation image = gfx_device->create_image(params);
  track_image(image, params.initial_layout);
  image_sampler_configs_.at(image.alloc_id) = params.sampler_config;
  return image;
}

void GfxRuntime::track_image(DeviceAllocation image, ImageLayout layout) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  const auto storage_key = image_storage_key(image);
  // Re-tracking is an external layout assertion, including shader_read to
  // shader_read. Do not let raw-import aliases bypass an existing reservation.
  for (const auto &[allocation, key] : image_storage_keys_)
    if (storage_key && key == storage_key)
      require_image_access({device_, allocation}, SharedImageUse::exclusive);
  require_image_access(image, SharedImageUse::exclusive);
  const auto [storage, inserted_storage] =
      image_storage_keys_.try_emplace(image.alloc_id, storage_key);
  bool inserted_sampler = false;
  try {
    inserted_sampler = image_sampler_configs_.try_emplace(
        image.alloc_id, ImageSamplerConfig{}).second;
    set_tracked_image_layout(image.alloc_id, layout);
  } catch (...) {
    if (inserted_sampler)
      image_sampler_configs_.erase(image.alloc_id);
    if (inserted_storage)
      image_storage_keys_.erase(storage);
    throw;
  }
}
void GfxRuntime::untrack_image(DeviceAllocation image) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  // Physical retirement is also allowed after owner close. remove_image
  // checks the reader count directly and revokes every surviving permit.
  const auto managed = managed_images_.find(image.alloc_id);
  if (managed != managed_images_.end()) {
    shared_image_admission_.remove_resource(managed->second);
    managed_images_.erase(managed);
  }
  image_storage_keys_.erase(image.alloc_id);
  invalidate_graphics_command_replay_locked(image);
  last_image_layouts_.erase(image.alloc_id);
  ++image_layout_epoch_;
  image_sampler_configs_.erase(image.alloc_id);
}
void GfxRuntime::transition_image(DeviceAllocation image, ImageLayout layout) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  ImageLayout &last_layout = last_image_layouts_.at(image.alloc_id);
  require_image_access(image, layout == ImageLayout::shader_read &&
                                 last_layout == ImageLayout::shader_read
                             ? SharedImageUse::read
                             : SharedImageUse::exclusive);
  const auto attachment = [](ImageLayout value) {
    return value == ImageLayout::color_attachment ||
           value == ImageLayout::color_attachment_read ||
           value == ImageLayout::depth_attachment ||
           value == ImageLayout::depth_attachment_read;
  };
  if (attachment(last_layout) || attachment(layout)) {
    // A fixed graphics recording can leave an attachment as the next ordinary
    // compute consumer's source. Its barrier needs graphics stages; preserve
    // the existing compute -> graphics -> compute semaphore chain.
    enqueue_graphics_op_lambda([](GraphicsDevice *, CommandList *) {},
                               {{image, layout, layout}});
    // Callers may already be recording a kernel or copy into the compute list.
    // The graphics bridge flushed it, so restore a list before they continue.
    ensure_current_cmdlist();
    return;
  }
  ensure_current_cmdlist();
  insert_pending_dispatch_barriers();
  current_cmdlist_->image_transition(image, last_layout, layout);
  set_tracked_image_layout(image.alloc_id, layout);
}


std::uint64_t GfxRuntime::image_storage_key(DeviceAllocation image) const {
#ifdef TI_WITH_VULKAN
  if (auto *device = dynamic_cast<vulkan::VulkanDevice *>(device_)) {
    TI_ERROR_IF(image.device != device_ || !image.alloc_id,
                "Image belongs to another device or is closed");
    const auto native = std::get<0>(device->get_vk_image(image))->image;
    std::uint64_t key = 0;
    static_assert(sizeof(native) <= sizeof(key));
    std::memcpy(&key, &native, sizeof(native));
    return key;
  }
#endif
  return 0;
}

void GfxRuntime::register_managed_image(DeviceAllocation image,
                                        RuntimeResourceHandle handle) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  TI_ERROR_IF(image.device != device_ || !handle ||
                  !last_image_layouts_.count(image.alloc_id),
              "Managed image requires a tracked same-device registry owner");
  const auto [it, inserted] = managed_images_.emplace(image.alloc_id, handle);
  TI_ERROR_IF(!inserted, "Managed image already has a registry identity");
  try {
    shared_image_admission_.register_resource(handle);
  } catch (...) {
    managed_images_.erase(it);
    throw;
  }
}

void GfxRuntime::require_image_access(DeviceAllocation image, SharedImageUse use) {
  TI_ERROR_IF(image.device != device_, "Image belongs to another device");
  const auto found = managed_images_.find(image.alloc_id);
  if (found != managed_images_.end())
    shared_image_admission_.require_use({found->second, use});
}

void GfxRuntime::preflight_kernel_images(const CompiledTaichiKernel &kernel,
                                         const LaunchContextBuilder &context) {
  if (managed_images_.empty())
    return;
  for (const auto &task : kernel.ti_kernel_attribs().tasks_attribs)
    for (const auto &bind : task.texture_binds) {
      const auto use = bind.is_storage ? SharedImageUse::exclusive
                                       : SharedImageUse::read;
      const auto collection = context.texture_collections.find(bind.arg_id);
      if (collection != context.texture_collections.end()) {
        for (const auto image : collection->second)
          require_image_access(image, use);
      } else {
        const auto found = context.array_ptrs.find(bind.arg_id);
        TI_ERROR_IF(found == context.array_ptrs.end() || !found->second,
                    "Kernel image is unbound");
        require_image_access(*static_cast<DeviceAllocation *>(found->second), use);
      }
    }
}

void GfxRuntime::prepare_fixed_shared_images(
    const std::shared_ptr<FixedGraphWorkspace> &workspace,
    const std::vector<SharedImage> &images,
    const std::shared_ptr<RuntimeFaultDomain> &owner) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  TI_ERROR_IF(!workspace || workspace->device_ != device_ ||
                  std::atomic_load(&workspace->shared_images_) ||
                  workspace->initialization_recorded_ || !owner,
              "Shared images require a new same-device workspace");
  if (images.empty())
    return;
#ifdef TI_WITH_VULKAN
  auto *device = dynamic_cast<vulkan::VulkanDevice *>(device_);
  TI_ERROR_IF(!device, "Shared image requires Vulkan");
  std::vector<SharedImageAdmission<RuntimeCompletion>::PinnedUse> pinned;
  std::unordered_map<DeviceAllocationId, SharedImageUse> allocations;
  for (const auto &image : images) {
    const auto managed = managed_images_.find(image.allocation.alloc_id);
    TI_ERROR_IF(image.allocation.device != device_ || !image.owner ||
                    managed == managed_images_.end() || managed->second != image.handle ||
                    workspace->private_images_.count(image.allocation.alloc_id) ||
                    image.base_mip || !image.mip_count ||
                    image.base_layer || image.layer_count != 1,
                "Shared image requires its existing Texture registry lease");
    const auto native = std::get<0>(device->get_vk_image(image.allocation));
    const bool depth = native->format == VK_FORMAT_D16_UNORM ||
                       native->format == VK_FORMAT_D32_SFLOAT;
    TI_ERROR_IF(native->array_layers != 1 ||
                    native->type != VK_IMAGE_TYPE_2D || !native->allocation ||
                    !(native->usage & VK_IMAGE_USAGE_SAMPLED_BIT) ||
                    image.depth_aspect != depth ||
                    native->format == VK_FORMAT_D24_UNORM_S8_UINT,
                "Shared image requires an owned color or depth 2D image with one layer");
    // The layout tracker, readiness prefix and lease cover the allocation.
    // A sampled view may select any level, including two for mip filtering.
    TI_ERROR_IF(image.mip_count != native->mip_levels,
                "Shared image requires the complete mip chain");
    TI_ERROR_IF(image.mip_count > 1 && image.access != SharedImageUse::read,
                "Shared images with multiple mip levels require sampled-only access");
    const auto storage_key = image_storage_keys_.at(image.allocation.alloc_id);
    TI_ERROR_IF(std::count_if(image_storage_keys_.begin(), image_storage_keys_.end(),
                    [&](const auto &entry) { return entry.second == storage_key; }) != 1,
                "Shared image has raw aliases without a common owner contract");
    pinned.push_back({{image.handle, image.access}, image.owner});
    const auto [entry, inserted] = allocations.emplace(image.allocation.alloc_id, image.access);
    if (!inserted && image.access == SharedImageUse::exclusive)
      entry->second = SharedImageUse::exclusive;
  }
  auto loan = shared_image_admission_.reserve(pinned);
  if (!loan->needs_boundary().empty()) {
    // The same GFX gate encloses reservation, the sole permitted layout
    // transition and prefix publication. No general admission bypass exists.
    ensure_current_cmdlist();
    insert_pending_dispatch_barriers();
    for (const auto handle : loan->needs_boundary()) {
      const auto found = std::find_if(images.begin(), images.end(),
          [&](const auto &image) { return image.handle == handle; });
      const auto image = found->allocation;
      const auto previous = last_image_layouts_.at(image.alloc_id);
      current_cmdlist_->image_transition(image, previous, ImageLayout::shader_read);
      set_tracked_image_layout(image.alloc_id, ImageLayout::shader_read);
    }
    auto prefix = std::make_shared<RuntimeCompletion>(RuntimeCompletion::from_stream_semaphore(
        Arch::vulkan, owner->program_domain(), owner->allocate_submission_sequence(),
        record_completion_semaphore(), owner));
    // A preparation can be nested in the existing ordinary submission batch.
    // Seal that exact prefix before handing it to another queue; otherwise
    // its signal could remain host-pending while a domain waits for it.
    device_->get_compute_stream()->flush_submission_batch();
    // VulkanStreamSemaphoreObject already exposes a reusable timeline point.
    // Validate it now; two readers must never consume one binary semaphore.
    TI_ERROR_IF(!prefix->reusable_stream_dependency(Arch::vulkan, owner->program_domain(), owner),
                "Shared image readiness requires a reusable queue prefix");
    loan->publish_boundary(std::move(prefix));
  }
  workspace->shared_image_uses_ = std::move(allocations);
  std::atomic_store(&workspace->shared_images_, std::move(loan));
#else
  TI_ERROR("Shared image requires Vulkan");
#endif
}

std::vector<RuntimeCompletion>
GfxRuntime::FixedGraphWorkspace::shared_resource_dependencies() const {
  std::vector<RuntimeCompletion> result;
  const auto readers = std::atomic_load(&shared_images_);
  if (readers)
    for (const auto &dependency : readers->dependencies())
      result.push_back(*dependency);
  const auto rays = std::atomic_load(&shared_rays_);
  if (rays)
    for (const auto &dependency : rays->dependencies())
      result.push_back(*dependency);
  const auto sparse = std::atomic_load(&shared_sparse_);
  if (sparse)
    for (const auto &dependency : sparse->dependencies())
      result.push_back(*dependency);
  return result;
}

std::vector<SparseTreeAdmission::PinnedUse> GfxRuntime::bind_sparse_trees(
    const std::vector<int> &trees) const {
  std::vector<SparseTreeAdmission::PinnedUse> result;
  for (int tree : trees) {
    const auto found = sparse_tree_storage_.find(tree);
    if (found != sparse_tree_storage_.end()) {
      const auto &storage = found->second;
      result.push_back(
          {{storage->registration->handle(), SharedResourceUse::exclusive},
           storage});
    }
  }
  return result;
}

void GfxRuntime::require_sparse_tree_access(int tree) const {
  const auto found = sparse_tree_storage_.find(tree);
  if (found != sparse_tree_storage_.end())
    found->second->registration->require_use(SharedResourceUse::exclusive);
}

void GfxRuntime::prepare_fixed_shared_sparse_resources(
    const std::shared_ptr<FixedGraphWorkspace> &workspace,
    const std::vector<KernelHandle> &kernels,
    const std::shared_ptr<RuntimeFaultDomain> &owner) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  TI_ERROR_IF(!workspace || workspace->device_ != device_ ||
                  std::atomic_load(&workspace->shared_sparse_) ||
                  workspace->initialization_recorded_ || !owner ||
                  owner->backend() != Arch::vulkan ||
                  device_->backend_fault_reporter() != owner,
              "Shared SNode storage requires a new same-device workspace");
  std::vector<SparseTreeAdmission::PinnedUse> uses;
  std::vector<int> trees;
  for (const auto kernel : kernels) {
    const auto found = ti_kernels_.find(kernel.get_launch_id());
    TI_ERROR_IF(found == ti_kernels_.end(),
                "Shared SNode storage requires registered kernels");
    const auto &bound = found->second->sparse_tree_uses();
    uses.insert(uses.end(), bound.begin(), bound.end());
    for (int tree : ti_kernel_snode_tree_ids_.at(kernel.get_launch_id()))
      if (sparse_tree_storage_.count(tree))
        trees.push_back(tree);
  }
  if (uses.empty())
    return;
  std::sort(trees.begin(), trees.end());
  trees.erase(std::unique(trees.begin(), trees.end()), trees.end());
  auto loan = shared_sparse_admission_->reserve(uses);
  std::vector<FixedGraphWorkspace::PrivateHashWatch> watches;
  for (const auto &watch : hash_overflow_watches_) {
    if (!std::binary_search(trees.begin(), trees.end(), watch.root_id))
      continue;
    const auto &root = root_buffers_.at(watch.root_id);
    watches.push_back(
        {watch.root_id, watch.snode_id,
         root->get_ptr(watch.overflow_byte_offset),
         root->get_ptr(watch.active_byte_offset),
         watch.tombstone_byte_offset == static_cast<std::size_t>(-1)
             ? kDeviceNullPtr
             : root->get_ptr(watch.tombstone_byte_offset)});
  }
  std::vector<RuntimeResourceHandle> identities;
  identities.reserve(uses.size());
  for (const auto &use : uses)
    identities.push_back(use.use.resource);
  auto prefix = std::make_shared<RuntimeCompletion>(
      RuntimeCompletion::from_stream_semaphore(
          Arch::vulkan, owner->program_domain(),
          owner->allocate_submission_sequence(), record_completion_semaphore(),
          owner));
  device_->get_compute_stream()->flush_submission_batch();
  TI_ERROR_IF(!prefix->reusable_stream_dependency(
                  Arch::vulkan, owner->program_domain(), owner),
              "Shared SNode storage requires a reusable producer prefix");
  loan->publish_boundary(std::move(prefix));
  workspace->shared_sparse_tree_ids_ = std::move(trees);
  workspace->shared_sparse_identities_ = std::move(identities);
  workspace->hash_watches_ = std::move(watches);
  workspace->shared_resource_bridge_ = graph_replay_registry_;
  workspace->shared_resource_fault_ = owner;
  std::atomic_store(&workspace->shared_sparse_, std::move(loan));
}

void GfxRuntime::restore_shared_sparse_access(
    const RuntimeCompletion &prefix,
    const std::shared_ptr<RuntimeFaultDomain> &owner,
    const std::vector<int> &trees) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  restore_shared_ray_access(prefix, owner);
  // A domain may have changed either payload or active set. Invalidate the
  // ordinary resident list only when it belongs to one of the borrowed trees.
  if (resident_sparse_list_snode_id_.valid() &&
      std::binary_search(trees.begin(), trees.end(),
                         resident_sparse_list_snode_id_.tree_id))
    resident_sparse_list_snode_id_ = {};
}

void GfxRuntime::FixedGraphWorkspace::retire_shared_sparse_loans(
    const RuntimeCompletion &prefix) {
  const auto loan = std::atomic_load(&shared_sparse_);
  if (!loan)
    return;
  shared_resource_bridge_->return_sparse_access(prefix, shared_resource_fault_,
                                                shared_sparse_tree_ids_);
  // The instance calls this after exact retirement. A failed return keeps the
  // complete root/pool closure reserved, just like shared AS retirement.
  auto retired = std::atomic_exchange(
      &shared_sparse_, std::shared_ptr<SparseTreeAdmission::Loan>{});
}

std::shared_ptr<NativeRayResourceRegistration> GfxRuntime::register_ray_resource(
    const std::shared_ptr<RuntimeFaultDomain> &owner) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  TI_ERROR_IF(!owner || owner->backend() != Arch::vulkan ||
                  device_->backend_fault_reporter() != owner,
              "AS registration requires its Vulkan device owner");
  if (!ray_identities_)
    ray_identities_ = std::make_shared<NativeRayResourceRegistration::Registry>(
        owner->program_domain());
  return NativeRayResourceRegistration::create(ray_identities_, shared_ray_admission_);
}

std::vector<NativeRayAdmission::PinnedUse> GfxRuntime::bind_ray_uses(
    const std::vector<NativeResourceUse> &uses) const {
  std::vector<NativeRayAdmission::PinnedUse> result;
  result.reserve(uses.size());
  for (const auto &use : uses) {
    const auto *ray = dynamic_cast<const NativeRayResourceAccess *>(use.resource.get());
    const auto registration = ray ? ray->ray_registration() : nullptr;
    TI_ERROR_IF(!use.resource || &use.resource->device() != device_ ||
                    !registration || !registration->belongs_to(*shared_ray_admission_),
                "Shared AS requires its original same-runtime registration");
    result.push_back({{registration->handle(), use.writes ? SharedResourceUse::exclusive
                                                       : SharedResourceUse::read}, use.resource});
  }
  return result;
}

std::shared_ptr<NativeRayAdmission::Permit> GfxRuntime::prepare_ray_uses(
    const std::vector<NativeResourceUse> &uses) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  return shared_ray_admission_->prepare(bind_ray_uses(uses));
}

void GfxRuntime::require_ray_uses(const std::vector<NativeResourceUse> &uses) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  // Validate all identities before checking any access. This routine records
  // nothing; the enclosing OrdinaryScope protects check through append.
  for (const auto &use : bind_ray_uses(uses))
    shared_ray_admission_->require_use(use.use);
}

std::vector<NativeResourceUse> GfxRuntime::collect_kernel_ray_uses(
    const CompiledTaichiKernel &kernel, const LaunchContextBuilder &context) {
  std::vector<NativeResourceUse> uses;
  std::unordered_set<int> seen;
  for (const auto &task : kernel.ti_kernel_attribs().tasks_attribs)
    for (const auto &binding : task.acceleration_structure_binds) {
      const auto offset = context.args_type->get_element_offset(binding.arg_id);
      if (!seen.insert(offset).second)
        continue;
      const auto ref = std::find_if(context.acceleration_structure_ptrs.begin(),
          context.acceleration_structure_ptrs.end(),
          [offset](const auto &entry) { return entry.arg_offset == offset; });
      TI_ERROR_IF(ref == context.acceleration_structure_ptrs.end() ||
                      (!ref->native_resource && (!ref->owner || !ref->handle)),
                  "Kernel acceleration structure is unbound");
      // Native arguments retain their qualified owner in the launch/recording
      // resources. Program arguments resolve the original registered owner,
      // including every BLAS dependency; the public TLAS handle is not enough
      // to detect a loan that writes one of its referenced BLAS objects.
      auto root = ref->native_resource
                      ? std::shared_ptr<NativeResource>(ref->native_resource, [](auto *) {})
                      : ref->owner->acquire_vulkan_ray_native_resource(ref->handle);
      auto closure = collect_native_ray_uses(root);
      uses.insert(uses.end(), closure.begin(), closure.end());
    }
  return uses;
}

void GfxRuntime::preflight_kernel_ray_resources(
    const CompiledTaichiKernel &kernel, const LaunchContextBuilder &context) {
  require_ray_uses(collect_kernel_ray_uses(kernel, context));
}

void GfxRuntime::prepare_fixed_shared_ray_resources(
    const std::shared_ptr<FixedGraphWorkspace> &workspace,
    const std::vector<NativeResourceUse> &uses,
    const std::shared_ptr<RuntimeFaultDomain> &owner) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  TI_ERROR_IF(!workspace || workspace->device_ != device_ ||
                  std::atomic_load(&workspace->shared_rays_) ||
                  workspace->initialization_recorded_ || !owner,
              "Shared AS requires a new same-device workspace");
  if (uses.empty())
    return;
  auto pinned = bind_ray_uses(uses);
  std::unordered_map<const NativeRayResourceRegistration *, SharedResourceUse> accesses;
  for (const auto &use : uses) {
    const auto registration = dynamic_cast<const NativeRayResourceAccess &>(
        *use.resource).ray_registration();
    const auto access = use.writes ? SharedResourceUse::exclusive : SharedResourceUse::read;
    auto [entry, inserted] = accesses.emplace(registration.get(), access);
    if (!inserted && use.writes)
      entry->second = access;
  }
  auto loan = shared_ray_admission_->reserve(pinned);
  if (!loan->needs_boundary().empty()) {
    // Ordinary AS work is ordered through the runtime's compute/graphics
    // handoff. Publish its exact reusable tail while holding the same gate.
    auto prefix = std::make_shared<RuntimeCompletion>(RuntimeCompletion::from_stream_semaphore(
        Arch::vulkan, owner->program_domain(), owner->allocate_submission_sequence(),
        record_completion_semaphore(), owner));
    device_->get_compute_stream()->flush_submission_batch();
    TI_ERROR_IF(!prefix->reusable_stream_dependency(Arch::vulkan, owner->program_domain(), owner),
                "Shared AS requires a reusable producer prefix");
    loan->publish_boundary(std::move(prefix));
  }
  workspace->shared_ray_uses_ = std::move(accesses);
  workspace->shared_resource_bridge_ = graph_replay_registry_;
  workspace->shared_resource_fault_ = owner;
  std::atomic_store(&workspace->shared_rays_, std::move(loan));
}

bool GfxRuntime::has_fixed_shared_ray_access(
    const std::shared_ptr<FixedGraphWorkspace> &workspace,
    const NativeResourceUse &use) const {
  if (!workspace || workspace->device_ != device_ || !use.resource ||
      &use.resource->device() != device_)
    return false;
  const auto *ray = dynamic_cast<const NativeRayResourceAccess *>(use.resource.get());
  const auto registration = ray ? ray->ray_registration() : nullptr;
  if (!registration || !registration->belongs_to(*shared_ray_admission_))
    return false;
  const auto loan = std::atomic_load(&workspace->shared_rays_);
  const auto found = workspace->shared_ray_uses_.find(registration.get());
  return loan && loan->ready() && found != workspace->shared_ray_uses_.end() &&
         (!use.writes || found->second == SharedResourceUse::exclusive);
}

void GfxRuntime::restore_shared_ray_access(
    const RuntimeCompletion &prefix,
    const std::shared_ptr<RuntimeFaultDomain> &owner) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  // Owner shutdown admits no future ordinary work. Normal instance/domain
  // close establishes memory visibility for that next ordinary consumer.
  if (!prefix.valid() || owner->state() != RuntimeLifecycleState::kHealthy)
    return;
  auto dependency = prefix.reusable_stream_dependency(
      Arch::vulkan, owner->program_domain(), owner);
  TI_ERROR_IF(!dependency, "AS return requires its reusable domain prefix");
  flush_if_pending();
  std::vector<StreamSemaphore> waits{dependency};
  if (pending_graphics_completion_)
    waits.push_back(pending_graphics_completion_);
  auto returned = device_->get_compute_stream()->submit_dependency(waits);
  TI_ERROR_IF(!returned, "AS return dependency could not be submitted");
  pending_graphics_completion_.reset();
  latest_compute_completion_ = std::move(returned);
}

void GfxRuntime::FixedGraphWorkspace::retire_shared_ray_loans(
    const RuntimeCompletion &prefix) {
  const auto loan = std::atomic_load(&shared_rays_);
  if (!loan)
    return;
  if (std::any_of(shared_ray_uses_.begin(), shared_ray_uses_.end(),
                  [](const auto &use) { return use.second == SharedResourceUse::exclusive; }))
    shared_resource_bridge_->return_ray_access(prefix, shared_resource_fault_);
  // The exact producer prefix has retired before this callback. If the return
  // dependency fails, keep the complete loan instead of granting stale access.
  auto retired = std::atomic_exchange(&shared_rays_, std::shared_ptr<NativeRayAdmission::Loan>{});
}

void GfxRuntime::FixedGraphWorkspace::retire_shared_image_loans() {
  // Initialization can observe the workspace while a naked domain close
  // retires it. Release permission atomically, then destroy the loan outside
  // shared_ptr's internal synchronization; keep all storage owners unchanged.
  auto retired = std::atomic_exchange(
      &shared_images_,
      std::shared_ptr<SharedImageAdmission<RuntimeCompletion>::Loan>{});
}

void GfxRuntime::set_tracked_image_layout(DeviceAllocationId image,
                                          ImageLayout layout) {
  auto [entry, inserted] = last_image_layouts_.try_emplace(image, layout);
  if (inserted || entry->second != layout) {
    entry->second = layout;
    ++image_layout_epoch_;
  }
}

void GfxRuntime::synchronize() {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  synchronize_impl(/*check_hash_overflow=*/true);
}

void GfxRuntime::synchronize_impl(bool check_hash_overflow) {
  flush_if_pending();
  device_->get_compute_stream()->command_sync();
  if (graphics_submission_used_) {
    // Graphics may be the final producer, with no following compute consumer.
    // Retire that queue at this explicit synchronization boundary as well.
    auto *graphics_device = dynamic_cast<GraphicsDevice *>(device_);
    TI_ASSERT(graphics_device != nullptr);
    graphics_device->get_graphics_stream()->command_sync();
  }
  // The stream is idle, so every retirement-requested state can now release
  // its graph-owned command/resource objects.
  collect_ready_graph_replays(graph_replay_retirement_count_);
  // Profiler support
  if (profiler_) {
    device_->profiler_sync();
    auto sampled_records = device_->profiler_flush_sampled_time();
    for (auto &record : sampled_records) {
      profiler_->insert_record(record.first, record.second);
    }
  }
  ctx_buffers_.clear();
  // R2.a: after wait_idle, all submitted/pending pool buffers are GPU-safe.
  if (ctx_buffer_pool_enabled()) {
    recycle_pools_to_free();
  }
  ndarrays_in_use_.clear();
  argpacks_in_use_.clear();
  // Hash SNodes use a static table. Since there is no device-side grow path,
  // overflow must become a host-visible error at the sync boundary instead of
  // silently returning ambient-zero cells.
  if (check_hash_overflow) {
    check_hash_overflow_counters();
  }
  fflush(stdout);
}

StreamSemaphore GfxRuntime::submit_compute_commands(CommandList *commands) {
  auto completion = pending_graphics_completion_
                        ? device_->get_compute_stream()->submit(
                              commands, {pending_graphics_completion_})
                        : device_->get_compute_stream()->submit(commands);
  // Successful submit owns the wait reference, including inside a batch.
  // On failure leave it available to the runtime's recovery/close boundary.
  pending_graphics_completion_.reset();
  // Publish every compute path, including cached Graph replay. Otherwise a
  // later graphics operation can wait an older token and race this producer.
  latest_compute_completion_ = completion;
  return completion;
}

StreamSemaphore GfxRuntime::flush() {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  StreamSemaphore sema;
  if (current_cmdlist_) {
    insert_pending_dispatch_barriers();
    sema = submit_compute_commands(current_cmdlist_.get());
    current_cmdlist_ = nullptr;
    current_cmdlist_dispatch_count_ = 0;
    ctx_buffers_.clear();
    if (ctx_buffer_pool_enabled()) {
      flush_pending_pool_to_submitted(sema);
    }
  } else {
    auto cmdlist = create_command_list_checked(*device_->get_compute_stream(),
                                               "submitting a compute barrier");
    cmdlist->memory_barrier();
    sema = submit_compute_commands(cmdlist.get());
  }
  current_cmdlist_dispatch_count_ = 0;
  latest_compute_completion_ = sema;
  return sema;
}

StreamSemaphore GfxRuntime::flush_if_pending() {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  if (!current_cmdlist_) {
    return nullptr;
  }
  return flush();
}

bool GfxRuntime::try_submit_pending() {
  std::unique_lock<std::recursive_mutex> lock(host_api_mutex_, std::try_to_lock);
  if (!lock.owns_lock() || submission_batch_depth_ || !current_cmdlist_) {
    return false;
  }
  flush();
  return true;
}

StreamSemaphore GfxRuntime::record_completion_semaphore() {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  // Program holds its completion writer and resource boundary here. The
  // queue-tail check includes submissions from other thread-local streams,
  // unlike reusing the token returned by an earlier end_submission_batch().
  // Untracked native work or work on another queue cannot establish this
  // match and keeps the existing marker path.
  if (!current_cmdlist_ && !pending_graphics_completion_ &&
      latest_compute_completion_ &&
      device_->get_compute_stream()->is_last_submission(
          latest_compute_completion_)) {
    return latest_compute_completion_;
  }
  return flush();
}

void GfxRuntime::begin_submission_batch() {
  // RuntimeSubmissionTransaction is thread-affine. Holding the recursive host
  // API lock across its calls prevents an unrelated producer from being
  // accidentally absorbed into this stream batch.
  host_api_mutex_.lock();
  try {
    flush_if_pending();
    device_->get_compute_stream()->begin_submission_batch();
    ++submission_batch_depth_;
  } catch (...) {
    host_api_mutex_.unlock();
    throw;
  }
}

StreamSemaphore GfxRuntime::end_submission_batch() {
  TI_ASSERT(submission_batch_depth_ > 0);
  --submission_batch_depth_;
  try {
    if (current_cmdlist_ || pending_graphics_completion_) {
      flush();
    }
    StreamSemaphore completion =
        device_->get_compute_stream()->end_submission_batch();
    if (completion) {
      latest_compute_completion_ = completion;
    }
    host_api_mutex_.unlock();
    return completion;
  } catch (...) {
    host_api_mutex_.unlock();
    throw;
  }
}

StreamGpuTiming GfxRuntime::begin_gpu_timing() {
  // RuntimeSubmissionTransaction owns host_api_mutex_ across the batch. Put
  // the marker into the current command list so timing does not split a short
  // structured Graph into one command buffer per region boundary.
  ensure_current_cmdlist();
  return device_->get_compute_stream()->begin_gpu_timing_inline(
      current_cmdlist_.get());
}

void GfxRuntime::end_gpu_timing(const StreamGpuTiming &timing) {
  if (!timing) {
    return;
  }
  // A structured/native payload may have flushed the command list after the
  // begin marker. Reuse the next runtime-owned list instead of allocating a
  // marker-only command list through Stream::end_gpu_timing().
  ensure_current_cmdlist();
  device_->get_compute_stream()->end_gpu_timing_inline(timing,
                                                       current_cmdlist_.get());
}

Device *GfxRuntime::get_ti_device() const {
  return device_;
}

PipelineCache *GfxRuntime::get_backend_cache() const {
  return backend_cache_.get();
}

// G-1: Try to take a buffer from free_pool_ matching (size, usage).
// Returns nullptr if pool disabled or no match. Performs O(N) scan; pool
// capacity is bounded (default 64) so this is acceptable.
std::unique_ptr<DeviceAllocationGuard> GfxRuntime::try_take_pooled_buffer(
    size_t size,
    AllocUsage usage) {
  if (!ctx_buffer_pool_enabled()) {
    return nullptr;
  }
  for (auto it = free_pool_.begin(); it != free_pool_.end(); ++it) {
    if (it->size == size && it->usage == usage) {
      auto guard = std::move(it->guard);
      free_pool_.erase(it);
      return guard;
    }
  }
  return nullptr;
}

bool GfxRuntime::ctx_buffer_pool_enabled() const {
  return ctx_buffer_ring_enabled_;
}

size_t GfxRuntime::count_pooled_buffers(size_t size, AllocUsage usage) const {
  auto count_in = [&](const std::vector<PooledBuffer> &pool) {
    size_t count = 0;
    for (const auto &entry : pool) {
      if (entry.size == size && entry.usage == usage) {
        ++count;
      }
    }
    return count;
  };
  return count_in(pending_pool_) + count_in(submitted_pool_) +
         count_in(free_pool_);
}

std::unique_ptr<DeviceAllocationGuard> GfxRuntime::acquire_ctx_buffer(
    size_t size,
    AllocUsage usage) {
  if (!ctx_buffer_pool_enabled()) {
    return nullptr;
  }
  recycle_completed_pools_to_free();
  if (auto pooled = try_take_pooled_buffer(size, usage)) {
    return pooled;
  }
  if (ctx_buffer_ring_enabled_ &&
      count_pooled_buffers(size, usage) >= ctx_buffer_ring_size_) {
    if (current_cmdlist_) {
      flush();
    }
    recycle_completed_pools_to_free();
    if (auto pooled = try_take_pooled_buffer(size, usage)) {
      return pooled;
    }
    if (wait_for_oldest_submitted_buffer(size, usage)) {
      recycle_completed_pools_to_free();
    } else {
      // Backend does not expose a submission completion token. Fall back to
      // syncing only the compute stream; this is still narrower than the old
      // device_->wait_idle(), which also synced graphics streams.
      device_->get_compute_stream()->command_sync();
      recycle_pools_to_free();
    }
    if (auto pooled = try_take_pooled_buffer(size, usage)) {
      return pooled;
    }
  }
  return nullptr;
}

void GfxRuntime::flush_pending_pool_to_submitted(StreamSemaphore completion) {
  for (auto &entry : pending_pool_) {
    entry.completion = completion;
    submitted_pool_.push_back(std::move(entry));
  }
  pending_pool_.clear();
}

size_t GfxRuntime::recycle_completed_pools_to_free() {
  if (submitted_pool_.empty()) {
    return 0;
  }
  size_t recycled = 0;
  std::vector<PooledBuffer> still_submitted;
  still_submitted.reserve(submitted_pool_.size());
  auto move_to_free = [this, &recycled](PooledBuffer &&entry) {
    entry.completion = nullptr;
    if (free_pool_.size() >= buffer_pool_capacity_) {
      // Drop oldest free entry to bound memory; releases its DeviceAlloc.
      free_pool_.erase(free_pool_.begin());
    }
    free_pool_.push_back(std::move(entry));
    ++recycled;
  };
  for (auto &entry : submitted_pool_) {
    if (entry.completion && entry.completion->is_ready()) {
      move_to_free(std::move(entry));
    } else {
      still_submitted.push_back(std::move(entry));
    }
  }
  submitted_pool_ = std::move(still_submitted);
  return recycled;
}

bool GfxRuntime::wait_for_oldest_submitted_buffer(size_t size,
                                                  AllocUsage usage) {
  for (const auto &entry : submitted_pool_) {
    if (entry.size == size && entry.usage == usage && entry.completion) {
      return entry.completion->wait();
    }
  }
  return false;
}

void GfxRuntime::recycle_pools_to_free() {
  // Caller must guarantee GPU has finished (wait_idle / submit_synced).
  auto move_to_free = [this](std::vector<PooledBuffer> &src) {
    for (auto &entry : src) {
      entry.completion = nullptr;
      if (free_pool_.size() >= buffer_pool_capacity_) {
        // Drop oldest free entry to bound memory; releases its DeviceAlloc.
        free_pool_.erase(free_pool_.begin());
      }
      free_pool_.push_back(std::move(entry));
    }
    src.clear();
  };
  move_to_free(submitted_pool_);
  move_to_free(pending_pool_);
}

void GfxRuntime::ensure_current_cmdlist() {
  // Create new command list if current one is nullptr
  if (!current_cmdlist_) {
    current_cmdlist_pending_since_ = high_res_clock::now();
    current_cmdlist_dispatch_count_ = 0;
    current_cmdlist_ = create_command_list_checked(
        *device_->get_compute_stream(), "recording compute work");
  }
}

void GfxRuntime::clear_pending_dispatch_barriers() {
  pending_dispatch_global_barrier_ = false;
  pending_dispatch_barrier_buffers_.clear();
  pending_dispatch_barrier_buffer_ids_.clear();
}

void GfxRuntime::add_pending_dispatch_barrier(DeviceAllocation alloc) {
  if (!dispatch_cache_ || alloc == kDeviceNullAllocation) {
    return;
  }
  if (pending_dispatch_global_barrier_) {
    return;
  }
  if (pending_dispatch_barrier_buffer_ids_.insert(alloc.alloc_id).second) {
    pending_dispatch_barrier_buffers_.push_back(alloc);
  }
}

void GfxRuntime::insert_pending_dispatch_barriers() {
  if (!dispatch_cache_ || !current_cmdlist_) {
    return;
  }
  if (!pending_dispatch_global_barrier_ &&
      pending_dispatch_barrier_buffers_.empty()) {
    return;
  }
  if (pending_dispatch_global_barrier_) {
    current_cmdlist_->memory_barrier();
    clear_pending_dispatch_barriers();
    return;
  }
  for (DeviceAllocation alloc : pending_dispatch_barrier_buffers_) {
    current_cmdlist_->buffer_barrier(alloc);
  }
  clear_pending_dispatch_barriers();
}

void GfxRuntime::submit_current_cmdlist_if_timeout() {
  // If we have accumulated some work but does not require sync
  // and if the accumulated cmdlist has been pending for some time
  // launch the cmdlist to start processing.
  if (current_cmdlist_) {
    if (cmdlist_lazy_submit_enabled_ && debug_mode_) {
      flush();
      return;
    }
    if (cmdlist_lazy_submit_enabled_ &&
        cmdlist_lazy_submit_min_dispatches_ > 0 &&
        current_cmdlist_dispatch_count_ <
            cmdlist_lazy_submit_min_dispatches_) {
      return;
    }
    constexpr uint64_t max_pending_time = 2000;  // 2000us = 2ms
    auto duration = high_res_clock::now() - current_cmdlist_pending_since_;
    if (std::chrono::duration_cast<std::chrono::microseconds>(duration)
            .count() > max_pending_time) {
      flush();
    }
  }
}

void GfxRuntime::ensure_listgen_buffer_bytes(size_t requested_bytes,
                                             const char *reason) {
  requested_bytes = std::max(requested_bytes, kListGenMinBufferSize);
  requested_bytes = align_up_to(requested_bytes, sizeof(uint32_t));
  if (requested_bytes > kListGenMinBufferSize) {
    requested_bytes = align_up_to(requested_bytes, kListGenBufferAlignment);
  }

  if (listgen_buffer_ && requested_bytes <= listgen_buffer_size_) {
    return;
  }
  if (listgen_buffer_ && listgen_explicit_size_) {
    TI_ERROR(
        "Vulkan listgen buffer capacity is fixed at {:.3f} MiB by "
        "vulkan_listgen_buffer_MB, but {} requires {:.3f} MiB. Increase "
        "vulkan_listgen_buffer_MB or unset it and enable "
        "vulkan_listgen_dynamic_size.",
        listgen_buffer_size_ / 1048576.0, reason,
        requested_bytes / 1048576.0);
  }

  const bool replacing_used_buffer = listgen_buffer_ && listgen_buffer_used_;
  if (replacing_used_buffer) {
    synchronize();
  }

  auto [buf, res] = device_->allocate_memory_unique(
      {requested_bytes,
       /*host_write=*/false, /*host_read=*/false,
       /*export_sharing=*/false, AllocUsage::Storage});
  TI_ASSERT_INFO(res == RhiResult::success, "listgen allocation failed");
  listgen_buffer_ = std::move(buf);
  listgen_buffer_size_ = requested_bytes;
  listgen_capacity_entries_ =
      requested_bytes / sizeof(uint32_t) > 0
          ? requested_bytes / sizeof(uint32_t) - 1
          : 0;

  for (auto &[launch_id, kernel] : ti_kernels_) {
    (void)launch_id;
    kernel->set_listgen_buffer(listgen_buffer_.get());
  }
  if (replacing_used_buffer) {
    clear_sparse_list_cache_resident();
  }
  listgen_buffer_used_ = false;

  Stream *stream = device_->get_compute_stream();
  auto cmdlist = create_command_list_checked(
      *stream, "initializing the list generation buffer");
  cmdlist->buffer_fill(listgen_buffer_->get_ptr(0), kBufferSizeEntireSize,
                       /*data=*/0);
  stream->submit_synced(cmdlist.get());

  if (listgen_dynamic_size_ && !listgen_explicit_size_ &&
      requested_bytes > kListGenMinBufferSize) {
    TI_WARN(
        "Vulkan listgen buffer auto-sized to {:.3f} MiB for {} "
        "(capacity {} entries). Set ti.init(vulkan_listgen_buffer_MB=32) "
        "to force the legacy 32 MiB capacity.",
        requested_bytes / 1048576.0, reason, listgen_capacity_entries_);
  }
}

void GfxRuntime::ensure_listgen_capacity_entries(size_t requested_entries,
                                                 const char *reason) {
  if (requested_entries <= listgen_capacity_entries_) {
    return;
  }
  if (!listgen_dynamic_size_ || listgen_explicit_size_) {
    TI_ERROR(
        "Vulkan listgen buffer capacity {} entries ({:.3f} MiB) is smaller "
        "than {} required entries for {}. Set ti.init("
        "vulkan_listgen_buffer_MB=...) high enough or enable "
        "vulkan_listgen_dynamic_size=True for auto sizing.",
        listgen_capacity_entries_, listgen_buffer_size_ / 1048576.0,
        requested_entries, reason);
  }
  const size_t required_words =
      requested_entries + 1 + kListGenAutoSlackEntries;
  ensure_listgen_buffer_bytes(required_words * sizeof(uint32_t), reason);
}

void GfxRuntime::ensure_listgen_capacity_for_kernel(
    const CompiledTaichiKernel &kernel) {
  const size_t requested_entries =
      kernel.required_listgen_capacity_entries();
  if (requested_entries > 0) {
    ensure_listgen_capacity_entries(requested_entries, "kernel launch");
  }
}

void GfxRuntime::materialize_snode_tree_resources(
    int root_id,
    const SNodeTreeResources &resources) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  validate_snode_tree_resources(resources);
#if !defined(TI_WITH_VULKAN_POINTER)
  TI_ERROR_IF(!resources.pointer_pools.empty(),
              "This runtime was built without GFX pointer pool support.");
#endif
  if (resources.listgen_capacity_entries > 0) {
    ensure_listgen_capacity_entries(resources.listgen_capacity_entries,
                                    "SNodeTree materialization");
  }
  add_root_buffer(root_id, resources.root_size);
  try {
    auto storage = std::make_shared<SparseTreeStorage>();
    storage->listgen_entries = resources.listgen_capacity_entries;
    storage->root = root_buffers_[root_id];
    TI_ASSERT(snode_resource_trees_.emplace(root_id, resources.snode_ids).second);
    for (const auto &watch : resources.hash_watches) {
      hash_overflow_watches_.push_back(
          {root_id, watch.snode_id, watch.overflow_offset,
           watch.active_count_offset, watch.tombstone_offset});
    }
#if defined(TI_WITH_VULKAN_POINTER)
    for (const auto &pool : resources.pointer_pools) {
      const auto &contract = pool.contract;
      BumpOnlyDeviceNodeAllocator::Params p;
      p.device = device_;
      p.snode_id = contract.snode_id;
      p.pool_capacity = contract.pool_capacity;
      p.cell_payload_bytes = contract.cell_stride_bytes;
      p.watermark_offset = contract.watermark_offset;
      p.pool_data_offset = contract.pool_data_offset;
      p.has_freelist = contract.has_freelist;
      p.freelist_head_offset = contract.freelist_head_offset;
      p.freelist_links_offset = contract.freelist_links_offset;
      p.has_ambient_zone = contract.has_ambient_zone;
      p.ambient_offset = contract.ambient_offset;
      p.alloc_protocol = contract.alloc_protocol;
      p.pool_fraction = contract.pool_fraction;
      p.allocator_kind = contract.allocator_kind;
      p.chunk_log2_capacity = contract.chunk_log2_capacity;
      p.max_chunks = contract.max_chunks;
      p.chunk_descriptor_array_first_binding =
          contract.chunk_descriptor_array_first_binding;
      p.root_buffer_alloc = *get_root_buffer(root_id);
      p.use_independent_pool = contract.pool_buffer_binding_id >= 0;
      p.independent_pool_size = pool.independent_size;
      storage->allocators.emplace(contract.snode_id,
                                  create_device_node_allocator(p));
    }
#endif
    if (resources.listgen_capacity_entries ||
        !resources.pointer_pools.empty() || !resources.hash_watches.empty()) {
      storage->registration = SparseTreeRegistration::create(
          sparse_identities_, shared_sparse_admission_);
      TI_ASSERT(
          sparse_tree_storage_.emplace(root_id, std::move(storage)).second);
    }
  } catch (...) {
    // No caller can observe a partially installed tree. Allocator guards
    // unwind first; the root and its diagnostic watches retire together.
    remove_root_buffer(root_id);
    throw;
  }
}

void GfxRuntime::update_listgen_buffer_for_snode_tree(
    const CompiledSNodeStructs &compiled_structs) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  const size_t requested_entries =
      describe_snode_tree_resources(compiled_structs).listgen_capacity_entries;
  if (requested_entries > 0) {
    ensure_listgen_capacity_entries(requested_entries,
                                    "SNodeTree materialization");
  }
}

void GfxRuntime::init_nonroot_buffers() {
  {
    auto [buf, res] = device_->allocate_memory_unique(
        {kGtmpBufferSize,
         /*host_write=*/false, /*host_read=*/false,
         /*export_sharing=*/false, AllocUsage::Storage});
    TI_ASSERT_INFO(res == RhiResult::success, "gtmp allocation failed");
    global_tmps_buffer_ = std::move(buf);
  }
  {
    auto [buf, res] = device_->allocate_memory_unique(
        {kHashOverflowBufferSize,
         /*host_write=*/false, /*host_read=*/true,
         /*export_sharing=*/false, AllocUsage::Storage});
    TI_ASSERT_INFO(res == RhiResult::success,
                   "hash overflow diagnostics allocation failed");
    hash_overflow_buffer_ = std::move(buf);
  }

  if (listgen_initial_buffer_size_ > 0) {
    ensure_listgen_buffer_bytes(listgen_initial_buffer_size_, "initialization");
  }

  // Need to zero fill the buffers, otherwise there could be NaN.
  Stream *stream = device_->get_compute_stream();
  auto cmdlist =
      create_command_list_checked(*stream, "initializing global temporaries");

  initialize_global_temporaries(*cmdlist, *global_tmps_buffer_, random_seed_);
  cmdlist->buffer_fill(hash_overflow_buffer_->get_ptr(0),
                       kBufferSizeEntireSize, /*data=*/0);
  stream->submit_synced(cmdlist.get());
}

void GfxRuntime::add_root_buffer(size_t root_buffer_size) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  add_root_buffer(static_cast<int>(root_buffers_.size()), root_buffer_size);
}

std::vector<int> GfxRuntime::allocate_aot_root_buffers(
    const std::vector<size_t> &sizes) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  auto ids = snode_tree_id_registry_.reserve(sizes.size());
  std::size_t allocated = 0;
  try {
    for (; allocated < sizes.size(); ++allocated) {
      add_root_buffer(ids[allocated], sizes[allocated]);
    }
  } catch (...) {
    for (std::size_t i = 0; i < allocated; ++i)
      remove_root_buffer(ids[i]);
    snode_tree_id_registry_.release(ids);
    throw;
  }
  return ids;
}

std::vector<int> GfxRuntime::allocate_aot_snode_trees(
    const std::vector<SNodeTreeResourceSource> &sources) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  if (sources.empty())
    return {};
  SparseDiagnosticDomain domain;
  domain.source_to_runtime_tree = std::make_shared<SparseDiagnosticTreeMap>();
  for (const auto &source : sources) {
    TI_ERROR_IF(
        source.tree_id < 0 || source.resources == nullptr ||
            !domain.source_to_runtime_tree->emplace(source.tree_id, -1).second,
        "GFX SNode reconstruction requires unique valid source trees");
    validate_snode_tree_resources(*source.resources);
  }
  auto ids = snode_tree_id_registry_.reserve(sources.size());
  std::size_t allocated = 0;
  try {
    for (; allocated < sources.size(); ++allocated) {
      const auto &source = sources[allocated];
      if (source.inner_extents.empty()) {
        materialize_snode_tree_resources(ids[allocated], *source.resources);
      } else {
        // The slot table keeps its logical size and all original offsets.
        // Only the physical buffer includes the immutable grid dimensions.
        auto layout = *source.resources;
        layout.root_size += sizeof(uint32_t) * source.inner_extents.size();
        materialize_snode_tree_resources(ids[allocated], layout);
      }
      domain.source_to_runtime_tree->at(sources[allocated].tree_id) =
          ids[allocated];
    }
    auto [buffer, result] = device_->allocate_memory_unique(
        {kHashOverflowBufferSize, /*host_write=*/false, /*host_read=*/true,
         /*export_sharing=*/false, AllocUsage::Storage});
    TI_ERROR_IF(result != RhiResult::success,
                "GFX module sparse diagnostics allocation failed");
    auto *stream = device_->get_compute_stream();
    auto commands =
        create_command_list_checked(*stream, "initializing sparse diagnostics");
    commands->buffer_fill(buffer->get_ptr(), kBufferSizeEntireSize, 0);
    // Initialize the trailer in the existing cold submission. No additional
    // descriptor, launch argument or per-dispatch upload is needed.
    for (size_t i = 0; i < sources.size(); ++i) {
      auto offset = sources[i].resources->root_size;
      for (uint32_t extent : sources[i].inner_extents) {
        commands->buffer_fill(root_buffers_[ids[i]]->get_ptr(offset),
                              sizeof(uint32_t), extent);
        offset += sizeof(uint32_t);
      }
    }
    stream->submit_synced(commands.get());
    domain.buffer = std::move(buffer);
    TI_ASSERT(sparse_diagnostic_domains_.emplace(ids.front(), std::move(domain))
                  .second);
  } catch (...) {
    for (std::size_t i = 0; i < allocated; ++i)
      remove_root_buffer(ids[i]);
    snode_tree_id_registry_.release(ids);
    throw;
  }
  return ids;
}

void GfxRuntime::release_aot_resources(
    const std::vector<KernelHandle> &kernels,
    const std::vector<int> &roots) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  if (kernels.empty() && roots.empty()) {
    return;
  }
  // A failed module close cannot erase some kernels before discovering a loan
  // on a later root. Validate all roots before synchronizing or retiring any.
  for (int root : roots)
    require_sparse_tree_access(root);
  synchronize();
  for (const auto handle : kernels) {
    const int id = handle.get_launch_id();
    ti_kernels_.erase(id);
    ti_kernel_snode_tree_ids_.erase(id);
  }
  for (int id : roots) {
    remove_root_buffer(id);
  }
  snode_tree_id_registry_.release(roots);
}

void GfxRuntime::add_root_buffer(int root_id, size_t root_buffer_size) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  TI_ERROR_IF(root_id < 0 ||
                  (static_cast<std::size_t>(root_id) > root_buffers_.size() &&
                   !snode_tree_id_registry_.contains(root_id)),
              "Cannot install root buffer at invalid id {}.", root_id);
  TI_ERROR_IF(static_cast<std::size_t>(root_id) < root_buffers_.size() &&
                  root_buffers_[root_id],
              "Cannot replace live root buffer id {}.", root_id);
  if (root_buffer_size == 0) {
    root_buffer_size = 4;  // there might be empty roots
  }
  if (device_->arch() == Arch::vulkan) {
    // Roots are bound as whole storage buffers and SPIR-V uses u32 byte offsets.
    const auto max_bytes = std::min<uint64_t>(
        device_->get_storage_buffer_binding_limits().max_range,
        uint64_t{1} << 32);
    TI_ERROR_IF(root_buffer_size > max_bytes,
                "Vulkan SNode root requires {} bytes, exceeding the single "
                "storage buffer limit of {} bytes. Place independent fields "
                "in separate FieldsBuilder trees.",
                root_buffer_size, max_bytes);
  }
  auto [new_buffer, res_buffer] = device_->allocate_memory_unique(
      {root_buffer_size,
       /*host_write=*/false, /*host_read=*/false,
       /*export_sharing=*/false, AllocUsage::Storage});
  TI_ASSERT_INFO(res_buffer == RhiResult::success,
                 "Failed to allocate root buffer");
  Stream *stream = device_->get_compute_stream();
  auto cmdlist =
      create_command_list_checked(*stream, "initializing root storage");
  cmdlist->buffer_fill(new_buffer->get_ptr(0), kBufferSizeEntireSize,
                       /*data=*/0);
  stream->submit_synced(cmdlist.get());
  if (static_cast<std::size_t>(root_id) >= root_buffers_.size())
    root_buffers_.resize(static_cast<std::size_t>(root_id) + 1);
  // Legacy native callers can install roots without a Program reservation.
  snode_tree_id_registry_.try_reserve(root_id);
  root_buffers_[root_id] = std::move(new_buffer);
  // cache the root buffer size
  root_buffers_size_map_[root_buffers_[root_id].get()] = root_buffer_size;
}

void GfxRuntime::remove_root_buffer(int root_id) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  require_sparse_tree_access(root_id);
  TI_ERROR_IF(root_id < 0 ||
                  static_cast<std::size_t>(root_id) >= root_buffers_.size() ||
                  !root_buffers_[root_id],
              "Cannot remove missing root buffer id {}.", root_id);
  // Tree destruction is a cold synchronized transaction. Retire only frames
  // that reference this root before making its ID available for reuse. Any
  // already recorded parent command independently owns its retained payload.
  std::vector<std::uint64_t> dependent_recordings;
  for (const auto &[replay_key, state] : graph_replay_states_) {
    if (std::find(state.fixed_snode_tree_ids.begin(),
                  state.fixed_snode_tree_ids.end(), root_id) !=
        state.fixed_snode_tree_ids.end()) {
      dependent_recordings.push_back(replay_key);
    }
  }
  for (const auto replay_key : dependent_recordings) {
    retire_graph_replay(replay_key);
  }
  retire_sparse_tree_state(root_id);
  snode_resource_trees_.erase(root_id);
  sparse_diagnostic_domains_.erase(root_id);
  root_buffers_size_map_.erase(root_buffers_[root_id].get());
  root_buffers_[root_id].reset();
  const auto storage = sparse_tree_storage_.find(root_id);
  if (storage != sparse_tree_storage_.end()) {
    storage->second->registration->retire();
    sparse_tree_storage_.erase(storage);
  }
  hash_overflow_watches_.erase(
      std::remove_if(hash_overflow_watches_.begin(),
                     hash_overflow_watches_.end(),
                     [root_id](const HashOverflowWatch &watch) {
                       return watch.root_id == root_id;
                     }),
      hash_overflow_watches_.end());
}

DeviceAllocation *GfxRuntime::get_root_buffer(int id) const {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  require_sparse_tree_access(id);
  if (id < 0 || static_cast<size_t>(id) >= root_buffers_.size() ||
      !root_buffers_[id]) {
    TI_ERROR("root buffer id {} not found", id);
  }
  return root_buffers_[id].get();
}

size_t GfxRuntime::get_root_buffer_size(int id) const {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  if (id < 0 || static_cast<size_t>(id) >= root_buffers_.size() ||
      !root_buffers_[id]) {
    TI_ERROR("root buffer id {} not found", id);
  }
  auto it = root_buffers_size_map_.find(root_buffers_[id].get());
  if (it == root_buffers_size_map_.end()) {
    TI_ERROR("root buffer id {} not found", id);
  }
  return it->second;
}

void GfxRuntime::enqueue_compute_op_lambda(
    std::function<void(Device *device, CommandList *cmdlist)> op,
    const std::vector<ComputeOpImageRef> &image_refs) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  auto image_submission = shared_image_admission_.ordinary_scope();
  // Opaque commands conservatively require exclusive access. A transfer-src
  // copy is a layout writer even if it does not write source pixels.
  for (const auto &ref : image_refs)
    require_image_access(ref.image, SharedImageUse::exclusive);
  for (const auto &ref : image_refs) {
    TI_ASSERT(last_image_layouts_.find(ref.image.alloc_id) !=
              last_image_layouts_.end());
    transition_image(ref.image, ref.initial_layout);
  }

  ensure_current_cmdlist();
  insert_pending_dispatch_barriers();
  op(device_, current_cmdlist_.get());

  for (const auto &ref : image_refs) {
    transition_image(ref.image, ref.final_layout);
  }
}

StreamSemaphore GfxRuntime::enqueue_graphics_op_lambda(
    std::function<void(GraphicsDevice *device, CommandList *cmdlist)> op,
    const std::vector<ComputeOpImageRef> &image_refs,
    const std::vector<std::uint64_t> &replay_key) {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  TI_ERROR_IF(!op, "Runtime graphics operation must not be empty");
  auto image_submission = shared_image_admission_.ordinary_scope();
  for (const auto &ref : image_refs)
    require_image_access(ref.image, SharedImageUse::exclusive);
  auto *graphics_device = dynamic_cast<GraphicsDevice *>(device_);
  TI_ERROR_IF(graphics_device == nullptr,
              "The active runtime device does not support graphics commands");

  for (const auto &ref : image_refs) {
    TI_ERROR_IF(last_image_layouts_.find(ref.image.alloc_id) ==
                    last_image_layouts_.end(),
                "Runtime graphics operation references an untracked image");
  }

  // Publish all preceding runtime work before crossing to the graphics queue.
  // With no compute list, a preceding graphics signal can directly order this
  // graphics consumer. Each binary signal is consumed by exactly one submit.
  if (StreamSemaphore flushed = flush_if_pending()) {
    latest_compute_completion_ = std::move(flushed);
  }
  Stream *graphics_stream = graphics_device->get_graphics_stream();
  const bool replay_requested = !replay_key.empty();
  if (!replay_requested && !retained_graphics_replay_.key.empty()) {
    const bool touches_retained_image = std::any_of(
        image_refs.begin(), image_refs.end(), [&](const auto &ref) {
          return std::find(retained_graphics_replay_.images.begin(),
                           retained_graphics_replay_.images.end(), ref.image) !=
                 retained_graphics_replay_.images.end();
        });
    if (touches_retained_image) {
      invalidate_graphics_command_replay_locked();
    }
  }

  bool replay = false;
  bool record_retained = false;
  std::size_t retained_slot_index =
      RetainedGraphicsCommandReplay::kSlotCapacity;
  if (replay_requested) {
    ++retained_graphics_replay_.attempts;
    const bool exact_key = retained_graphics_replay_.key == replay_key;
    const bool layouts_stable = std::all_of(
        image_refs.begin(), image_refs.end(), [&](const auto &ref) {
          return last_image_layouts_.at(ref.image.alloc_id) == ref.final_layout;
        });
    if (!exact_key || !layouts_stable) {
      if (!retained_graphics_replay_.key.empty()) {
        if (!exact_key) {
          ++retained_graphics_replay_.binding_misses;
        }
        if (exact_key && !layouts_stable) {
          ++retained_graphics_replay_.layout_misses;
        }
        invalidate_graphics_command_replay_locked();
      }
      retained_graphics_replay_.key = replay_key;
      retained_graphics_replay_.images.clear();
      retained_graphics_replay_.images.reserve(image_refs.size());
      for (const auto &ref : image_refs) {
        retained_graphics_replay_.images.push_back(ref.image);
      }
      retained_graphics_replay_.prewarmed = true;
      ++retained_graphics_replay_.prewarms;
      if (exact_key && !layouts_stable) {
        ++retained_graphics_replay_.fallbacks;
      }
      retained_graphics_replay_.last_path = 1;
    } else if (retained_graphics_replay_.prewarmed) {
      for (std::size_t offset = 0;
           offset < RetainedGraphicsCommandReplay::kSlotCapacity; ++offset) {
        const std::size_t index =
            (retained_graphics_replay_.next_slot + offset) %
            RetainedGraphicsCommandReplay::kSlotCapacity;
        const auto &slot = retained_graphics_replay_.slots[index];
        if (slot.command_list &&
            (!slot.completion || slot.completion->is_ready())) {
          retained_slot_index = index;
          replay = true;
          break;
        }
      }
      if (!replay) {
        for (std::size_t offset = 0;
             offset < RetainedGraphicsCommandReplay::kSlotCapacity; ++offset) {
          const std::size_t index =
              (retained_graphics_replay_.next_slot + offset) %
              RetainedGraphicsCommandReplay::kSlotCapacity;
          if (!retained_graphics_replay_.slots[index].command_list) {
            retained_slot_index = index;
            record_retained = true;
            break;
          }
        }
      }
      if (replay || record_retained) {
        retained_graphics_replay_.next_slot =
            (retained_slot_index + 1) %
            RetainedGraphicsCommandReplay::kSlotCapacity;
        retained_graphics_replay_.last_path = replay ? 3 : 2;
      } else {
        ++retained_graphics_replay_.fallbacks;
        ++retained_graphics_replay_.busy_fallbacks;
        retained_graphics_replay_.last_path = 4;
      }
    }
  } else {
    retained_graphics_replay_.last_path = 0;
  }

  std::unique_ptr<CommandList> graphics_commands;
  CommandList *submitted_commands = nullptr;
  if (replay) {
    submitted_commands = retained_graphics_replay_
                             .slots[retained_slot_index]
                             .command_list.get();
  } else {
    graphics_commands = create_command_list_checked(*graphics_stream,
                                                    "recording graphics work");

    for (const auto &ref : image_refs) {
      const ImageLayout previous = last_image_layouts_.at(ref.image.alloc_id);
      if (previous != ref.initial_layout) {
        graphics_commands->image_transition(ref.image, previous,
                                            ref.initial_layout);
      }
    }

    op(graphics_device, graphics_commands.get());

    for (const auto &ref : image_refs) {
      if (ref.initial_layout != ref.final_layout) {
        graphics_commands->image_transition(ref.image, ref.initial_layout,
                                            ref.final_layout);
      }
    }

    if (record_retained) {
      auto &slot = retained_graphics_replay_.slots[retained_slot_index];
      slot.command_list = std::move(graphics_commands);
      submitted_commands = slot.command_list.get();
      retained_graphics_replay_.peak_slots = std::max<std::uint64_t>(
          retained_graphics_replay_.peak_slots,
          std::count_if(retained_graphics_replay_.slots.begin(),
                        retained_graphics_replay_.slots.end(),
                        [](const auto &candidate) {
                          return bool(candidate.command_list);
                        }));
    } else {
      submitted_commands = graphics_commands.get();
    }
  }

  // Publish a batched producer immediately before its graphics consumer, after
  // recording the latter's commands. This preserves cross-queue ordering
  // without putting host command construction into the GPU's dependency gap.
  // Neither the enclosing transaction nor device execution is waited here.
  StreamSemaphore graphics_completion;
  try {
    graphics_completion =
        submit_graphics_commands(graphics_device, submitted_commands);
  } catch (...) {
    ++retained_graphics_replay_.submit_failures;
    if (record_retained || replay) {
      invalidate_graphics_command_replay_locked();
    }
    throw;
  }
  // Recording a transition is not committing it. Publish image state only
  // after successful submission. A later compute failure retains its wait.
  for (const auto &ref : image_refs) {
    set_tracked_image_layout(ref.image.alloc_id, ref.final_layout);
  }
  ++retained_graphics_replay_.graphics_submissions;
  if (record_retained) {
    ++retained_graphics_replay_.records;
  } else if (replay) {
    ++retained_graphics_replay_.replays;
  }
  if (record_retained || replay) {
    retained_graphics_replay_.slots[retained_slot_index].completion =
        graphics_completion;
  }

  // The graphics token already owns its submitted resources. The next real
  // compute work consumes its wait through submit_compute_commands(); an
  // explicit terminal ticket still publishes a marker when needed.
  return graphics_completion;
}

StreamSemaphore GfxRuntime::submit_graphics_commands(
    GraphicsDevice *device,
    CommandList *commands,
    const StreamSemaphore *fork_predecessor) {
  // Shared by ordinary passes and complete mixed recordings. Both consume the
  // same accurate compute tail and publish a token covering every command.
  device_->get_compute_stream()->flush_submission_batch();
  std::vector<StreamSemaphore> waits;
  if (fork_predecessor) {
    if (*fork_predecessor) {
      waits.push_back(*fork_predecessor);
    }
  } else if (pending_graphics_completion_) {
    waits.push_back(pending_graphics_completion_);
  } else if (latest_compute_completion_) {
    waits.push_back(latest_compute_completion_);
  }
  auto completion = device->get_graphics_stream()->submit(commands, waits);
  graphics_submission_used_ = true;
  TI_ERROR_IF(!completion,
              "Runtime graphics submission returned no completion token");
  pending_graphics_completion_ = completion;
  if (!fork_predecessor) {
    latest_compute_completion_.reset();
  }
  return completion;
}

void GfxRuntime::invalidate_graphics_command_replay_locked(
    DeviceAllocation image) {
  if (image != kDeviceNullAllocation) {
    const bool references_image = std::find(
        retained_graphics_replay_.images.begin(),
        retained_graphics_replay_.images.end(), image) !=
                                  retained_graphics_replay_.images.end();
    if (!references_image) {
      return;
    }
  }
  if (retained_graphics_replay_.key.empty() &&
      std::none_of(retained_graphics_replay_.slots.begin(),
                   retained_graphics_replay_.slots.end(),
                   [](const auto &slot) { return bool(slot.command_list); }) &&
      !retained_graphics_replay_.prewarmed) {
    return;
  }
  for (auto &slot : retained_graphics_replay_.slots) {
    slot.command_list.reset();
    slot.completion.reset();
  }
  retained_graphics_replay_.next_slot = 0;
  retained_graphics_replay_.key.clear();
  retained_graphics_replay_.images.clear();
  retained_graphics_replay_.prewarmed = false;
  ++retained_graphics_replay_.invalidations;
}

void GfxRuntime::invalidate_graphics_command_replay() {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  invalidate_graphics_command_replay_locked();
}

std::unordered_map<std::string, std::uint64_t>
GfxRuntime::debug_graphics_command_replay_stats() const {
  std::lock_guard<std::recursive_mutex> lock(host_api_mutex_);
  const std::uint64_t slots = std::count_if(
      retained_graphics_replay_.slots.begin(),
      retained_graphics_replay_.slots.end(),
      [](const auto &slot) { return bool(slot.command_list); });
  const std::uint64_t inflight = std::count_if(
      retained_graphics_replay_.slots.begin(),
      retained_graphics_replay_.slots.end(), [](const auto &slot) {
        return slot.command_list && slot.completion &&
               !slot.completion->is_ready();
      });
  return {
      {"retained_replay_attempts", retained_graphics_replay_.attempts},
      {"retained_replay_prewarms", retained_graphics_replay_.prewarms},
      {"retained_replay_records", retained_graphics_replay_.records},
      {"retained_replay_replays", retained_graphics_replay_.replays},
      {"retained_replay_fallbacks", retained_graphics_replay_.fallbacks},
      {"retained_replay_busy_fallbacks",
       retained_graphics_replay_.busy_fallbacks},
      {"retained_replay_binding_misses",
       retained_graphics_replay_.binding_misses},
      {"retained_replay_layout_misses",
       retained_graphics_replay_.layout_misses},
      {"retained_replay_graphics_submissions",
       retained_graphics_replay_.graphics_submissions},
      {"retained_replay_bridge_submissions",
       retained_graphics_replay_.bridge_submissions},
      {"retained_replay_bridge_failures",
       retained_graphics_replay_.bridge_failures},
      {"retained_replay_submit_failures",
       retained_graphics_replay_.submit_failures},
      {"retained_replay_invalidations",
       retained_graphics_replay_.invalidations},
      {"retained_replay_slots", slots},
      {"retained_replay_slot_capacity",
       RetainedGraphicsCommandReplay::kSlotCapacity},
      {"retained_replay_peak_slots", retained_graphics_replay_.peak_slots},
      {"retained_replay_inflight_slots", inflight},
      {"retained_replay_last_path", retained_graphics_replay_.last_path},
  };
}

GfxRuntime::RegisterParams run_codegen(
    Kernel *kernel,
    Arch arch,
    const DeviceCapabilityConfig &caps,
    const std::vector<CompiledSNodeStructs> &compiled_structs,
    const CompileConfig &compile_config) {
  const auto id = Program::get_kernel_id();
  const auto taichi_kernel_name(fmt::format("{}_k{:04d}_vk", kernel->name, id));
  TI_TRACE("VK codegen for Taichi kernel={}", taichi_kernel_name);
  spirv::KernelCodegen::Params params;
  params.ti_kernel_name = taichi_kernel_name;
  params.kernel = kernel;
  params.ir_root = kernel->ir.get();
  params.compiled_structs = compiled_structs;
  params.arch = arch;
  params.caps = caps;
  params.enable_spv_opt = compile_config.external_optimization_level > 0;
  params.cas32_add_zero = compile_config.vulkan_cas32_add_zero;
  params.vulkan_stack_limit = compile_config.vulkan_stack_limit;
  params.preserve_float_roundtrips =
      params.arch == Arch::vulkan && !compile_config.fast_math;
  params.vulkan_listgen_reuse = compile_config.vulkan_listgen_reuse;
  spirv::KernelCodegen codegen(std::move(params));
  GfxRuntime::RegisterParams res;
  codegen.run(res.kernel_attribs, res.task_spirv_source_codes);
  res.num_snode_trees = compiled_structs.size();
  return res;
}

std::pair<const lang::StructType *, size_t>
GfxRuntime::get_struct_type_with_data_layout(const lang::StructType *old_ty,
                                             const std::string &layout) {
  auto [new_ty, size, align] =
      get_struct_type_with_data_layout_impl(old_ty, layout);
  return {new_ty, size};
}

std::tuple<const lang::StructType *, size_t, size_t>
GfxRuntime::get_struct_type_with_data_layout_impl(
    const lang::StructType *old_ty,
    const std::string &layout) {
  TI_TRACE("get_struct_type_with_data_layout: {}", layout);
  TI_ASSERT(layout.size() == 2);
  auto is_430 = layout[0] == '4';
  auto has_buffer_ptr = layout[1] == 'b';
  auto members = old_ty->elements();
  size_t bytes = 0;
  size_t align = 0;
  for (int i = 0; i < members.size(); i++) {
    auto &member = members[i];
    size_t member_align;
    size_t member_size;
    if (auto struct_type = member.type->cast<lang::StructType>()) {
      auto [new_ty, size, member_align_] =
          get_struct_type_with_data_layout_impl(struct_type, layout);
      members[i].type = new_ty;
      member_align = member_align_;
      member_size = size;
    } else if (auto tensor_type = member.type->cast<lang::TensorType>()) {
      size_t element_size = data_type_size_gfx(tensor_type->get_element_type());
      size_t num_elements = tensor_type->get_num_elements();
      if (!is_430) {
        if (num_elements == 2) {
          member_align = element_size * 2;
        } else {
          member_align = element_size * 4;
        }
        member_size = member_align;
      } else {
        member_align = element_size;
        member_size = tensor_type->get_num_elements() * element_size;
      }
    } else if (member.type->is<PointerType>()) {
      if (has_buffer_ptr) {
        member_size = sizeof(uint64_t);
        member_align = member_size;
      } else {
        // Use u32 as placeholder
        member_size = sizeof(uint32_t);
        member_align = member_size;
      }
    } else {
      TI_ASSERT(member.type->is<PrimitiveType>());
      member_size = data_type_size_gfx(member.type);
      member_align = member_size;
    }
    bytes = align_up(bytes, member_align);
    members[i].offset = bytes;
    bytes += member_size;
    align = std::max(align, member_align);
  }

  if (!is_430) {
    align = align_up(align, sizeof(float) * 4);
    bytes = align_up(bytes, 4 * sizeof(float));
  }
  TI_TRACE("  total_bytes={}", bytes);
  return {TypeFactory::get_instance()
              .get_struct_type(members, layout)
              ->as<lang::StructType>(),
          bytes, align};
}

}  // namespace gfx
}  // namespace taichi::lang
